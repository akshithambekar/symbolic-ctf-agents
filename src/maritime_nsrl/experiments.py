"""Reproducible PPO training, paired evaluation, and raw experiment records."""

import csv
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import importlib.metadata
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure
from .single_agent_env import MaritimeEnv
from .translation import load_spec
from .team_env import TeamArena, ArenaConfig, SharedTeamVecEnv
from .temporal import compile_ltlf
from .checkpoint_registry import verify_checkpoint
from .evaluation_metrics import summarize_evaluation_rows
from .scenarios import scenario_seed_bounds, select_manifest_cases
from .safety_reward import SafetyRewardConfig


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def sample_scenario_configs(seed, count, scenarios=("standard",), opponents=("static", "patrol", "chase"),
                            start_modes=("standard",)):
    """Return a reproducible held-out case schedule without changing arena geometry."""
    from .team_env import SCENARIOS

    if count < 1 or not scenarios or not opponents or not start_modes:
        raise ValueError("Scenario sampling needs a positive count and nonempty choices")
    unknown = set(scenarios) - set(SCENARIOS)
    if unknown:
        raise ValueError(f"Unknown scenarios: {sorted(unknown)}")
    if set(opponents) - {"static", "patrol", "chase"}:
        raise ValueError("Unknown opponent in scenario sampler")
    valid_starts = {"standard", "boundary_lower", "boundary_upper", "near_flag", "carry"}
    if set(start_modes) - valid_starts:
        raise ValueError("Unknown start mode in scenario sampler")
    rng = np.random.default_rng(seed)
    return [
        {
            "scenario": str(rng.choice(scenarios)),
            "opponent": str(rng.choice(opponents)),
            "start_mode": str(rng.choice(start_modes)),
            "seed": int(rng.integers(0, 2**31 - 1)),
        }
        for _ in range(count)
    ]


class EpisodeLog(BaseCallback):
    def __init__(self, path, episode_limit=None):
        super().__init__()
        self.path = path
        self.episode_limit = episode_limit
        self.episodes = 0

    def _on_step(self):
        if self.num_timesteps % 2048 == 0:
            print(f"{self.path.parent.name}: {self.num_timesteps} training decisions", flush=True)
        for info in self.locals["infos"]:
            if "metrics" in info:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"timesteps": self.num_timesteps, **info["metrics"]}) + "\n")
                self.episodes += 1
                if self.episode_limit and self.episodes >= self.episode_limit:
                    return False
        return True


def train(
    spec_path,
    output,
    guided=False,
    opponent="static",
    steps=16384,
    seed=0,
    horizon=240.0,
    resume=None,
    return_start_probability=0.0,
    device="cpu",
    episodes=None,
    telemetry=False,
    eval_interval=10000,
    eval_episodes=5,
    eval_seed=10000,
    collision_penalty=None,
    boundary_penalty=None,
):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device")
    previous_safety = (
        json.loads((Path(resume).parent / "config.json").read_text(encoding="utf-8"))
        if resume else {}
    )
    safety = SafetyRewardConfig(
        collision_penalty=previous_safety.get("collision_penalty", 0.0) if collision_penalty is None else collision_penalty,
        boundary_penalty=previous_safety.get("boundary_penalty", 0.0) if boundary_penalty is None else boundary_penalty,
    )
    if resume and any(getattr(safety, key) != previous_safety.get(key, 0.0)
                      for key in ("collision_penalty", "boundary_penalty")):
        raise ValueError("Resume configuration mismatch: intrinsic safety reward")
    repeat = 5
    if episodes is not None:
        # Each game step advances one simulated second, and each action repeats five times.
        steps = max(steps, episodes * int(np.ceil(horizon / repeat)))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    spec = load_spec(spec_path)
    torch.set_num_threads(1)
    gamma = 0.99
    env = MaritimeEnv(
        spec,
        guided=guided,
        opponent=opponent,
        horizon=horizon,
        repeat=repeat,
        gamma=gamma,
        return_start_probability=return_start_probability,
        **asdict(safety),
    )
    config = dict(
        guided=guided,
        opponent=opponent,
        steps=steps,
        seed=seed,
        horizon=horizon,
        gamma=gamma,
        repeat=repeat,
        dynamics="heron",
        formula=spec.formula,
        resume=str(resume) if resume else None,
        return_start_probability=return_start_probability,
        **asdict(safety),
        device=device,
        requested_episodes=episodes,
        eval_interval=eval_interval if telemetry else None,
        eval_episodes=eval_episodes if telemetry else None,
        eval_seed=eval_seed if telemetry else None,
    )
    versions = {
        name: importlib.metadata.version(name)
        for name in ["pyquaticus", "stable-baselines3", "torch", "numpy", "gymnasium", "lark"]
    }
    save_json(
        output / "config.json",
        {
            **config,
            "versions": versions,
            "python": platform.python_version(),
            "pyquaticus_commit": "475d670650ec5d49691ba707cd1054c4e45d8053",
        },
    )
    save_json(
        output / "specification.json", json.loads(Path(spec_path).read_text(encoding="utf-8"))
    )
    completed_before = 0
    writer = None
    try:
        if resume:
            previous_dir = Path(resume).parent
            old_config = json.loads((previous_dir / "config.json").read_text())
            for key in ("guided", "formula", "gamma", "repeat", "dynamics", "horizon"):
                if old_config[key] != config[key]:
                    raise ValueError(f"Resume configuration mismatch: {key}")
            model = PPO.load(resume, env=env, device=device)
            model.set_random_seed(seed)
            previous_summary = previous_dir / "training_complete.json"
            if previous_summary.is_file():
                summary = json.loads(previous_summary.read_text())
                completed_before = summary.get("total_completed_episodes", 0)
        else:
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=3e-4,
                n_steps=512,
                batch_size=64,
                n_epochs=5,
                gamma=gamma,
                ent_coef=0.01,
                policy_kwargs={"net_arch": [64, 64]},
                seed=seed,
                device=device,
                verbose=0,
            )
        model.set_logger(configure(str(output), ["csv"]))
        callbacks = [EpisodeLog(output / "episodes.jsonl", episodes)]
        if telemetry:
            from torch.utils.tensorboard import SummaryWriter
            from .training import MetricWriter, TrainingMetrics

            writer = SummaryWriter(str(output / "tensorboard"))
            model.logger.output_formats.append(MetricWriter(writer))
            callbacks.insert(0, TrainingMetrics(
                writer, lambda: MaritimeEnv(spec, guided=guided, opponent=opponent,
                    horizon=horizon, repeat=repeat, gamma=gamma,
                    return_start_probability=return_start_probability, **asdict(safety)),
                False, eval_interval, eval_episodes, eval_seed,
            ))
        if device == "cuda":
            print(f"Training on {torch.cuda.get_device_name(model.device)}", flush=True)
        episode_log = callbacks[-1]
        started = perf_counter()
        start_timesteps = model.num_timesteps if resume else 0
        model.learn(
            total_timesteps=steps, callback=CallbackList(callbacks),
            reset_num_timesteps=not bool(resume),
        )
        if device == "cuda":
            torch.cuda.synchronize(model.device)
        elapsed = perf_counter() - started
        if episodes is not None and episode_log.episodes != episodes:
            raise RuntimeError(f"Completed {episode_log.episodes} of {episodes} requested episodes")
        if telemetry:
            model.logger.dump(model.num_timesteps)
        model.save(output / "policy.zip")
        save_json(
            output / "training_complete.json",
            {
                "actual_timesteps": model.num_timesteps - start_timesteps,
                "cumulative_timesteps": model.num_timesteps,
                "completed_episodes": episode_log.episodes,
                "total_completed_episodes": completed_before + episode_log.episodes,
                "training_seconds": elapsed,
                "steps_per_second": (model.num_timesteps - start_timesteps) / elapsed,
                "device": str(model.device),
            },
        )
    finally:
        if writer is not None:
            writer.close()
        env.close()
    return output / "policy.zip"


def evaluate(
    policy,
    output,
    episodes=10,
    seed=10000,
    opponents=("static", "patrol", "chase"),
    guidance_override=None,
):
    policy, output = Path(policy), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {output}")
    config = json.loads((policy.parent / "config.json").read_text(encoding="utf-8"))
    spec = load_spec(policy.parent / "specification.json")
    guided = config["guided"] if guidance_override is None else guidance_override
    torch.set_num_threads(1)
    model = PPO.load(policy, device="cpu")
    rows, traces = [], {}
    for opponent in opponents:
        env = MaritimeEnv(
            spec,
            guided=guided,
            opponent=opponent,
            horizon=config["horizon"],
            gamma=config["gamma"],
            repeat=config["repeat"],
            dynamics=config["dynamics"],
            collision_penalty=config.get("collision_penalty", 0.0),
            boundary_penalty=config.get("boundary_penalty", 0.0),
        )
        try:
            for ep in range(episodes):
                obs, _ = env.reset(seed=seed + ep)
                trace = []
                done = False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, term, trunc, info = env.step(int(action))
                    if ep == 0:
                        trace.append(
                            {
                                "time": float(env.game.current_time),
                                "positions": env.game.state["agent_position"].tolist(),
                                "has_flag": bool(env.game.state["agent_has_flag"][0]),
                                "tagged": bool(env.game.state["agent_is_tagged"][0]),
                                "action": int(action),
                                "stage": env.guidance.monitor.stage,
                            }
                        )
                    done = term or trunc
                rows.append(
                    {
                        "training_seed": config["seed"],
                        "evaluation_seed": seed + ep,
                        "guided": guided,
                        **info["metrics"],
                    }
                )
                if ep == 0:
                    traces[opponent] = trace
        finally:
            env.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for opponent in opponents:
        group = [r for r in rows if r["opponent"] == opponent]
        times = [r["capture_time"] for r in group if r["capture_time"] is not None]
        n = len(group)
        successes = sum(r["flag_captures"] > 0 for r in group)
        p, z = successes / n, 1.96
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        summaries.append(
            {
                "opponent": opponent,
                "episodes": n,
                "capture_rate": p,
                "capture_rate_wilson95": [max(0.0, center - margin), min(1.0, center + margin)],
                "mean_capture_time_successes_only": float(np.mean(times)) if times else None,
                **{
                    f"mean_{k}": float(np.mean([r[k] for r in group]))
                    for k in [
                        "base_reward",
                        "safety_reward",
                        "guidance_reward",
                        "common_task_reward",
                        "score_difference",
                        "episode_reward",
                        "tags_received",
                        "rule_violation_steps",
                        "ltlf_satisfied",
                    ]
                },
            }
        )
    save_json(
        output.with_suffix(".summary.json"),
        {
            "policy": str(policy),
            "evaluation_seed_start": seed,
            "summaries": summaries,
            "note": "Wilson intervals describe episodes for this fixed policy, not uncertainty across training seeds.",
        },
    )
    save_json(output.with_suffix(".traces.json"), {"evaluation_seed": seed, "traces": traces})
    plot_traces(traces, output.with_suffix(".trajectories.png"))
    return summaries


def plot_traces(traces, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(traces), figsize=(5 * len(traces), 3.5), squeeze=False)
    for ax, (opponent, trace) in zip(axes[0], traces.items()):
        positions = np.asarray([s["positions"] for s in trace])
        ax.plot(positions[:, 0, 0], positions[:, 0, 1], color="#1765ae", label="learner")
        ax.plot(positions[:, 1, 0], positions[:, 1, 1], color="#bd3232", label="opponent")
        ax.scatter([20, 140], [40, 40], c=["#1765ae", "#bd3232"], marker="P", s=90, label="flags")
        ax.scatter(
            positions[0, :, 0], positions[0, :, 1], c=["#1765ae", "#bd3232"], marker="o", s=25
        )
        ax.scatter(
            positions[-1, :, 0], positions[-1, :, 1], c=["#1765ae", "#bd3232"], marker="x", s=50
        )
        carrying = np.array([s["has_flag"] for s in trace])
        ax.scatter(
            positions[carrying, 0, 0],
            positions[carrying, 0, 1],
            color="#c19000",
            s=10,
            label="carrying flag",
        )
        ax.axvline(80, color="gray", linestyle="--", linewidth=0.7)
        ax.set(
            xlim=(0, 160),
            ylim=(0, 80),
            title=opponent,
            xlabel="meters",
            ylabel="meters",
            aspect="equal",
        )
    axes[0][0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Learned policy: first held-out episode (circle = first sample, x = finish)")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_runs(run_root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(run_root)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for file in sorted(root.glob("*/episodes.jsonl")):
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        if not rows:
            continue
        window = min(20, len(rows))
        averages = np.convolve(
            [r["base_reward"] for r in rows], np.ones(window) / window, mode="valid"
        )
        axes[0].plot([r["timesteps"] for r in rows][window - 1 :], averages, label=file.parent.name)
    axes[0].set(
        xlabel="Training decisions",
        ylabel="Common task reward (rolling mean)",
        title="Learning progress",
    )
    axes[0].legend(fontsize=8)
    files = sorted(root.glob("*/evaluation.summary.json"))
    for i, file in enumerate(files):
        records = json.loads(file.read_text())["summaries"]
        width = 0.8 / max(len(files), 1)
        rates = np.array([r["capture_rate"] for r in records])
        bounds = np.array([r["capture_rate_wilson95"] for r in records])
        errors = np.maximum(0, np.stack([rates - bounds[:, 0], bounds[:, 1] - rates]))
        axes[1].bar(
            np.arange(3) + i * width, rates, width, label=file.parent.name, yerr=errors, capsize=3
        )
    offset = 0.4 - 0.4 / max(len(files), 1)
    axes[1].set(
        xticks=np.arange(3) + offset,
        xticklabels=["static", "patrol", "chase"],
        ylim=(0, 1.05),
        ylabel="Capture rate",
        title="Held-out episode seeds",
    )
    if files:
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "Evaluation pending", transform=axes[1].transAxes, ha="center")
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)


def train_team(
    spec_path,
    output,
    team_size=2,
    opponent="chase",
    scenario="standard",
    shield=False,
    steps=16384,
    seed=0,
    horizon=240.0,
    formula=None,
    reward_shaping=True,
    temporal_state=True,
    role_constraint=False,
    config_overrides=None,
    resume=None,
    episodes=None,
    telemetry=False,
    eval_interval=10000,
    eval_episodes=5,
    eval_seed=10000,
    training_distribution=None,
):
    """Train one shared PPO policy across a correlated team of blue agents."""
    from .specifications import read_artifact, compose, ROLE_CONSTRAINTS

    distribution = None
    distribution_metadata = None
    if training_distribution is not None:
        from .training_scenarios import load_training_distribution

        if scenario != "standard" or role_constraint:
            raise ValueError("Mixed training requires the standard arena and a shared policy")
        low, high = scenario_seed_bounds("held_out")
        if telemetry and not 0 <= eval_seed <= high - low - eval_episodes:
            raise ValueError("Evaluation seeds must fit in the held-out seed range")
        eval_seed += low
        distribution = load_training_distribution(training_distribution)
        distribution_metadata = distribution.metadata()
        reward_shaping = temporal_state = False

    spec_data = read_artifact(spec_path)
    if role_constraint:
        spec_data = compose(spec_data, ROLE_CONSTRAINTS)
    ltl = spec_data["ltl"]
    if formula is not None and formula != ltl:
        raise ValueError(
            "Formula overrides break provenance; compose explicit human constraints instead"
        )
    values = dict(
        team_size=team_size,
        formula=ltl,
        opponent=opponent,
        scenario=scenario,
        shield=shield,
        horizon=horizon,
        guided=(reward_shaping or temporal_state),
        reward_shaping=reward_shaping,
        temporal_state=temporal_state,
    )
    if distribution is not None:
        values["observation_state_count"] = 0
    overlap = set(values) & set(config_overrides or {})
    if overlap:
        raise ValueError(f"Config overrides duplicate fixed training fields: {sorted(overlap)}")
    if resume:
        resume = Path(resume)
        previous = json.loads((resume.parent / "config.json").read_text(encoding="utf-8"))
        if previous.get("training_distribution") != distribution_metadata:
            raise ValueError("Resume requires the original training distribution and checkpoint hashes")
        previous_spec = read_artifact(resume.parent / "specification.json")
        if previous.get("mode") != "team" or previous.get("formula") != previous_spec["ltl"]:
            raise ValueError("Resume checkpoint has invalid team specification provenance")
        previous_values = json.loads(
            (resume.parent / "arena_config.json").read_text(encoding="utf-8")
        )
        previous_config = ArenaConfig(**previous_values)
        if (
            previous.get("team_size") != previous_config.team_size
            or previous_spec["ltl"] != previous_config.formula
        ):
            raise ValueError("Resume checkpoint configuration disagrees with its saved arena")
        for key in (
            "team_size", "formula", "scenario", "shield", "horizon",
            "reward_shaping", "temporal_state",
        ):
            if getattr(previous_config, key) != values[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        if config_overrides:
            raise ValueError("Resume uses the saved arena configuration; overrides are not supported")
        config = ArenaConfig(**{**asdict(previous_config), "opponent": opponent})
    else:
        config = ArenaConfig(**values, **(config_overrides or {}))
    if distribution is not None and (
        config.probe_action or config.role_actions or config.defender_distance_feature
    ):
        raise ValueError("Mixed training requires standard waypoint actions and observations")
    if episodes is not None:
        steps = max(steps, int(np.ceil(episodes * team_size * horizon / (0.1 * config.repeat))))
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    frozen_opponents = {}
    if distribution is not None:
        from .frozen_opponent import load_frozen_opponent

        frozen_opponents = {
            entry.id: load_frozen_opponent(entry.checkpoint, team_size=team_size)
            for entry in distribution.opponents if entry.checkpoint is not None
        }
    arena = TeamArena(config, training_distribution=distribution, frozen_opponents=frozen_opponents)
    vec = SharedTeamVecEnv(arena)
    torch.set_num_threads(1)
    try:
        if resume:
            model = PPO.load(resume, env=vec, device="cpu")
            model.set_random_seed(seed)
        else:
            model = PPO(
                "MlpPolicy",
                vec,
                learning_rate=3e-4,
                n_steps=256,
                batch_size=64,
                n_epochs=5,
                gamma=config.gamma,
                ent_coef=0.01,
                policy_kwargs={"net_arch": [128, 128]},
                seed=seed,
                device="cpu",
                verbose=0,
            )
        output.mkdir(parents=True, exist_ok=False)
    except Exception:
        vec.close()
        raise
    model.set_logger(configure(str(output), ["csv"]))
    episode_log = EpisodeLog(output / "training_episode_metrics.jsonl", episodes)
    callbacks = [episode_log]
    writer = None
    if telemetry:
        from torch.utils.tensorboard import SummaryWriter
        from .training import MetricWriter, TrainingMetrics

        writer = SummaryWriter(str(output / "tensorboard"))
        model.logger.output_formats.append(MetricWriter(writer))
        callbacks.insert(0, TrainingMetrics(
            writer, lambda: TeamArena(config), True, eval_interval, eval_episodes, eval_seed,
        ))
    save_json(
        output / "config.json",
        {
            "mode": "team",
            "team_size": team_size,
            "opponent": opponent,
            "scenario": scenario,
            "shield": shield,
            "steps": steps,
            "reward_shaping": reward_shaping,
            "temporal_state": temporal_state,
            "training_distribution": distribution_metadata,
            "collision_penalty": config.collision_penalty,
            "boundary_penalty": config.boundary_penalty,
            "seed": seed,
            "eval_interval": eval_interval if telemetry else None,
            "eval_episodes": eval_episodes if telemetry else None,
            "eval_seed": eval_seed if telemetry else None,
            "horizon": horizon,
            "formula": ltl,
            "resume": str(resume) if resume else None,
            "resume_sha256": hashlib.sha256(resume.read_bytes()).hexdigest() if resume else None,
            "pyquaticus_commit": "475d670650ec5d49691ba707cd1054c4e45d8053",
        },
    )
    save_json(output / "specification.json", spec_data)
    save_json(output / "arena_config.json", asdict(config))
    ppo_config = (
        json.loads((resume.parent / "ppo_config.json").read_text(encoding="utf-8"))
        if resume
        else {
            "algorithm": "shared-policy PPO",
            "learning_rate": 3e-4,
            "n_steps": 256,
            "batch_size": 64,
            "n_epochs": 5,
            "gamma": config.gamma,
            "ent_coef": 0.01,
            "net_arch": [128, 128],
            "device": "cpu",
        }
    )
    save_json(
        output / "ppo_config.json",
        {**ppo_config, "seed": seed, "requested_agent_transitions": steps},
    )
    try:
        start_timesteps = model.num_timesteps if resume else 0
        model.learn(
            total_timesteps=steps,
            callback=CallbackList(callbacks),
            reset_num_timesteps=not bool(resume),
        )
        if telemetry:
            model.logger.dump(model.num_timesteps)
        model.save(output / "policy.zip")
        save_json(
            output / "training_budget.json",
            {
                "actual_agent_transitions": model.num_timesteps - start_timesteps,
                "cumulative_agent_transitions": model.num_timesteps,
                "actual_joint_decisions": (model.num_timesteps - start_timesteps) // team_size,
                "completed_episodes": episode_log.episodes,
            },
        )
    finally:
        if writer is not None:
            writer.close()
        vec.close()
    return output / "policy.zip"


def evaluate_team(
    policy,
    output,
    episodes=10,
    seed=10000,
    opponents=("static", "patrol", "chase"),
    scenarios=("standard",),
    trace_output=None,
    trace_stride=0,
    runtime_formula=None,
    safety_formula=None,
    policy_config=None,
    scenario_manifest=None,
    checkpoint_manifest=None,
):
    """Evaluate a frozen policy or predictor fixture against held-out scenarios.

    ``runtime_formula`` changes only the finite-trace monitor. It never triggers
    optimization or reward shaping. ``safety_formula`` is enforced by the
    optional one-step shield and remains separate from eventual mission goals.
    A fixture can be any object exposing ``predict(obs, deterministic=True)``;
    pass its baseline ArenaConfig (or dict) through ``policy_config``.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if episodes < 1 or not opponents or not scenarios:
        raise ValueError("Evaluation needs positive episodes and nonempty scenario/opponent sets")
    checkpoint = isinstance(policy, (str, Path))
    if checkpoint:
        policy = Path(policy)
        if checkpoint_manifest is not None:
            checkpoint_manifest = Path(checkpoint_manifest)
            manifest = verify_checkpoint(checkpoint_manifest)
            if (checkpoint_manifest.parent / manifest.artifact).resolve() != policy.resolve():
                raise ValueError("Checkpoint manifest refers to a different policy artifact")
        cfg = json.loads((policy.parent / "config.json").read_text())
        from .specifications import read_artifact

        spec = read_artifact(policy.parent / "specification.json")
        if spec["ltl"] != cfg["formula"]:
            raise ValueError("Saved training formula differs from specification; provenance mismatch")
        model = PPO.load(policy, device="cpu")
        arena_path = policy.parent / "arena_config.json"
        arena_values = (
            json.loads(arena_path.read_text())
            if arena_path.exists()
            else {
                "team_size": cfg["team_size"],
                "formula": cfg["formula"],
                "shield": cfg["shield"],
                "horizon": cfg["horizon"],
                "guided": cfg.get(
                    "guided", cfg.get("reward_shaping", True) or cfg.get("temporal_state", True)
                ),
                "reward_shaping": cfg.get("reward_shaping", True),
                "temporal_state": cfg.get("temporal_state", True),
            }
        )
        # Older team checkpoints encoded the original automaton state width,
        # including when the temporal features were all zeros.
        if arena_values.get("observation_state_count") is None:
            arena_values["observation_state_count"] = len(compile_ltlf(cfg["formula"]).states)
        policy_label = str(policy)
    else:
        if checkpoint_manifest is not None:
            raise ValueError("Checkpoint manifest requires a saved checkpoint path")
        if policy_config is None:
            raise ValueError("A frozen policy fixture requires policy_config")
        arena_values = (
            asdict(policy_config)
            if isinstance(policy_config, ArenaConfig)
            else dict(policy_config)
        )
        if not hasattr(policy, "predict"):
            raise TypeError(
                "Frozen policy fixtures must provide predict(observation, deterministic=True)"
            )
        model = policy
        cfg = {"formula": arena_values.get("formula", "F(captured)")}
        policy_label = type(policy).__name__
    # Compare the schedule's full base configuration against the baseline,
    # independently of runtime monitor-only changes and trace recording.
    evaluation_schedule = None
    manifest_id = None
    if scenario_manifest is not None:
        if tuple(scenarios) != ("standard",):
            raise ValueError("Scenario manifests require the standard arena geometry")
        if isinstance(scenario_manifest, (str, Path)):
            scenario_manifest = json.loads(Path(scenario_manifest).read_text(encoding="utf-8"))
        evaluation_schedule = select_manifest_cases(scenario_manifest)
        manifest_id = scenario_manifest["manifest_id"]
        base = asdict(ArenaConfig(**arena_values))
        declared = asdict(ArenaConfig(**scenario_manifest["arena_config"]))
        for config in (base, declared):
            if config["observation_state_count"] is None:
                config["observation_state_count"] = len(compile_ltlf(config["formula"]).states)
            for key in ("opponent", "start_mode", "trace_stride"):
                config.pop(key, None)
        if base != declared:
            differing = sorted(k for k in base if base[k] != declared.get(k))
            raise ValueError(f"Scenario manifest arena config does not match policy baseline: {differing}")
    if runtime_formula is not None:
        # Keep the checkpoint's input width, but make runtime LTL observational
        # only. This allows held-out constraints to be changed without updates.
        compile_ltlf(runtime_formula)
        if arena_values.get("observation_state_count") is None:
            arena_values["observation_state_count"] = len(compile_ltlf(cfg["formula"]).states)
        arena_values.update(
            formula=runtime_formula,
            guided=False,
            reward_shaping=False,
            temporal_state=False,
            curriculum_phase=0,
            probe_milestone_reward=0.0,
        )
    if safety_formula is not None:
        compile_ltlf(safety_formula)
        arena_values.update(shield=True, shield_formula=safety_formula)
    rows, traces = [], []
    if evaluation_schedule is None:
        evaluation_schedule = [
            {"scenario": scenario, "opponent": opponent, "seed": seed + ep,
             "start_mode": arena_values.get("start_mode", "standard")}
            for scenario in scenarios for opponent in opponents for ep in range(episodes)
        ]
    # Reuse arenas for identical configurations, but execute cases in manifest
    # order and reset each simulator from its explicitly recorded seed.
    arenas = {}
    try:
        for case in evaluation_schedule:
            key = (case["scenario"], case["opponent"], case["start_mode"])
            if key not in arenas:
                values = {
                    **arena_values, "scenario": key[0], "opponent": key[1],
                    "start_mode": key[2], "trace_stride": trace_stride,
                }
                arena = TeamArena(ArenaConfig(**values))
                arenas[key] = arena
                if checkpoint and (model.observation_space != arena.observation_space
                                   or model.action_space != arena.action_space):
                    raise ValueError("Checkpoint observation or action space does not match evaluation arena")
                if checkpoint_manifest is not None:
                    if (tuple(arena.observation_space.shape) != manifest.input_shape
                            or arena.action_space.n != manifest.output_size):
                        raise ValueError("Checkpoint manifest I/O shape does not match evaluation arena")
            arena = arenas[key]
            obs = arena.reset(seed=case["seed"])
            done = False
            while not done:
                actions, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = arena.step(actions)
            metrics = dict(info["metrics"])
            trajectory = metrics.pop("trajectory", None)
            identity = {"evaluation_seed": case["seed"], "scenario": key[0], "opponent": key[1],
                        "start_mode": key[2]}
            if manifest_id is not None:
                identity.update(case_id=case["case_id"], fixture_id=case["fixture_id"], split=case["split"])
            rows.append({**identity, **metrics})
            if trajectory is not None:
                traces.append({**identity, "trajectory": trajectory})
    finally:
        for arena in arenas.values():
            arena.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    grouped = summarize_evaluation_rows(rows, group_by=("scenario", "opponent", "start_mode"))
    save_json(
        output.with_suffix(".summary.json"),
        {
            "policy": policy_label,
            "runtime_formula": runtime_formula or cfg["formula"],
            "safety_formula": safety_formula,
            "optimizer_updates": 0,
            "scenario_manifest_id": manifest_id,
            "summaries": grouped,
        },
    )
    if trace_output is not None:
        trace_output = Path(trace_output)
        trace_output.parent.mkdir(parents=True, exist_ok=True)
        with trace_output.open("w", encoding="utf-8") as f:
            for record in traces:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
    return grouped
