import json
import sys
from dataclasses import asdict

import pytest
from stable_baselines3 import PPO

from maritime_nsrl.cli import main
from maritime_nsrl.experiments import save_json, train_team
from maritime_nsrl.team_env import ArenaConfig, SharedTeamVecEnv, TeamArena
from maritime_nsrl.translation import translate


def test_team_cli_trains_against_scripted_and_frozen_opponents(tmp_path, monkeypatch):
    spec = tmp_path / "spec.json"
    save_json(spec, translate("Always stay within the arena. Eventually capture the enemy flag."))
    bootstrap = tmp_path / "bootstrap"
    bootstrap.mkdir()
    arena_config = ArenaConfig(
        team_size=3, guided=False, reward_shaping=False, temporal_state=False,
        observation_state_count=0, horizon=1,
    )
    vec = SharedTeamVecEnv(TeamArena(arena_config))
    try:
        PPO("MlpPolicy", vec, n_steps=2, batch_size=6, device="cpu", seed=9).save(
            bootstrap / "policy.zip"
        )
    finally:
        vec.close()
    save_json(bootstrap / "config.json", {"mode": "team", "team_size": 3, "horizon": 1})
    save_json(bootstrap / "arena_config.json", asdict(arena_config))

    distribution = tmp_path / "distribution.json"
    settings = {
        "opponents": [
            {"id": "patrol", "scripted": "patrol", "weight": 1},
            {"id": "frozen", "checkpoint": "bootstrap/policy.zip", "weight": 1},
        ],
        "start_modes": {"standard": 1, "varied": 1},
    }
    save_json(distribution, settings)
    output = tmp_path / "mixed"
    training_config = tmp_path / "train.json"
    save_json(training_config, {
        "spec": str(spec), "output": str(output), "training_distribution": str(distribution),
        "team_size": 3, "steps": 1, "horizon": 1, "seed": 19, "no_tensorboard_server": True,
    })
    monkeypatch.setattr(sys, "argv", ["mctf", "train-team", "--config", str(training_config)])
    main()

    policy = output / "policy.zip"
    model = PPO.load(policy, device="cpu")
    assert model.observation_space.shape == (51,)
    assert model._n_updates > 0
    rows = [
        json.loads(line)
        for line in (output / "training_episode_metrics.jsonl").read_text().splitlines()
    ]
    assert {row["opponent"] for row in rows} == {"patrol", "frozen"}
    assert {row["start_mode"] for row in rows} == {"standard", "varied"}
    assert all(row["guidance_reward"] == 0 for row in rows)
    config = json.loads((output / "config.json").read_text())
    assert len(config["training_distribution"]["opponents"][1]["sha256"]) == 64
    assert config["eval_seed"] >= 1 << 30

    settings["opponents"][1]["weight"] = 2
    save_json(distribution, settings)
    with pytest.raises(ValueError, match="original training distribution"):
        train_team(
            spec, tmp_path / "resume", team_size=3, horizon=1,
            training_distribution=distribution, resume=policy,
        )
    assert not (tmp_path / "resume").exists()
