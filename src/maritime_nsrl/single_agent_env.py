"""Gymnasium 1v1 facade; PyQuaticus remains the game/physics authority."""

import copy
import warnings
import gymnasium as gym
import numpy as np
from pyquaticus import pyquaticus_v0
from .guidance import Guidance, labels_from_state
from .opponents import Opponent, SINGLE_AGENT_WAYPOINTS, steer
from .logic import atoms
from .safety_reward import SafetyRewardConfig


def single_agent_observation(game, horizon, stage=0.0, violated=False, *, team=0):
    """Build the original 19-value 1v1 policy input for either side."""
    state = game.state
    order = [team, 1 - team]
    positions = state["agent_position"][order] / game.env_size
    headings = state["agent_heading"][order]
    if team == 1:
        positions[:, 0] = 1.0 - positions[:, 0]
        headings = -headings
    radians = np.radians(headings)
    values = np.concatenate([
        positions.reshape(-1),
        np.sin(radians),
        np.cos(radians),
        state["agent_speed"][order] / np.asarray(game.max_speeds)[order],
        state["agent_has_flag"][order],
        state["agent_is_tagged"][order],
        state["agent_tagging_cooldown"][order] / game.tagging_cooldown,
        [game.current_time / horizon, stage, float(violated)],
    ])
    return np.clip(values, -2, 2).astype(np.float32)


class MaritimeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        spec,
        guided=False,
        opponent="static",
        horizon=240.0,
        gamma=0.99,
        repeat=5,
        dynamics="heron",
        return_start_probability=0.0,
        collision_penalty=0.0,
        boundary_penalty=0.0,
    ):
        super().__init__()
        self.spec, self.guided, self.opponent_kind = spec, guided, opponent
        self.safety_reward_config = SafetyRewardConfig(
            collision_penalty=collision_penalty, boundary_penalty=boundary_penalty
        )
        self.horizon, self.gamma, self.repeat = horizon, gamma, repeat
        if not 0 <= return_start_probability <= 1:
            raise ValueError("Curriculum probability must be in [0,1]")
        self.return_start_probability = return_start_probability
        if repeat < 1 or horizon <= 0:
            raise ValueError("Positive horizon and repeat required")
        grounded = {"in_bounds", "tagged", "has_flag", "captured", "home"}
        requested = set(spec.goals).union(*(atoms(rule) for rule in spec.safety))
        if requested - grounded:
            raise ValueError(
                f"1v1 cannot ground these propositions: {sorted(requested - grounded)}"
            )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in divide",
                category=RuntimeWarning,
                module=r"pyquaticus\.utils\.utils",
            )
            self.game = pyquaticus_v0.PyQuaticusEnv(
                team_size=1,
                action_space="continuous",
                config_dict={
                    "max_time": horizon,
                    "max_score": 1,
                    "tau": 0.1,
                    "sim_speedup_factor": 10,
                    "dynamics": dynamics,
                    "tagging_cooldown": 30.0,
                    "suppress_numpy_warnings": False,
                },
            )
        # Upstream BaseUSV.reset() resets thrust/rudder but retains PID history.
        # Restore pristine controllers so evaluation does not depend on prior episodes.
        self.initial_controllers = {
            k: copy.deepcopy(v._pid_controllers)
            for k, v in self.game.players.items()
            if hasattr(v, "_pid_controllers")
        }
        # Identical motor primitives for baseline and guided PPO; no goal-based selection.
        self.waypoints = [None if point is None else np.array(point) for point in SINGLE_AGENT_WAYPOINTS]
        self.action_space = gym.spaces.Discrete(len(self.waypoints))
        self.observation_space = gym.spaces.Box(-2.0, 2.0, shape=(19,), dtype=np.float32)
        self.finished = True

    def observation(self):
        monitor = self.guidance.monitor
        return single_agent_observation(
            self.game,
            self.horizon,
            stage=monitor.stage / max(len(self.spec.goals), 1) if self.guided else 0.0,
            violated=self.guided and monitor.violated,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        game_seed = int(self.np_random.integers(0, 2**31 - 1))
        jitter = self.np_random.uniform(-6, 6)
        return_start = (
            self.return_start_probability > 0
            and self.np_random.random() < self.return_start_probability
        )
        scenario = options.get("scenario")
        init = scenario.get("init_dict") if scenario else {
            "agent_position": [[110.0 if return_start else 35.0, 40.0 + jitter], [120.0, 67.0]],
            "agent_heading": [-90.0 if return_start else 90.0, 180.0],
            "agent_speed": [0.0, 0.0],
        }
        if return_start:
            init["agent_has_flag"] = np.array([True, False])
        for key, controllers in self.initial_controllers.items():
            self.game.players[key]._pid_controllers = copy.deepcopy(controllers)
        # Parallel-line geometry in upstream reset divides by zero before masking.
        # Keep all other numerical warnings visible and avoid changing np.seterr globally.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="divide by zero encountered in divide",
                category=RuntimeWarning,
                module=r"pyquaticus\.utils\.utils",
            )
            self.game.reset(seed=game_seed, options={"init_dict": init})
        self.opponent = scenario.get("opponent_controller") if scenario else None
        if self.opponent is None:
            self.opponent = Opponent(self.opponent_kind)
        self.step_observer = scenario.get("step_observer") if scenario else None
        self.guidance = Guidance(self.spec, gamma=self.gamma)
        self.guidance.monitor.update(labels_from_state(self.game))
        self.metrics = dict(
            episode_reward=0.0,
            base_reward=0.0,
            safety_reward=0.0,
            safety_collision_involvements=0,
            safety_boundary_observations=0,
            guidance_reward=0.0,
            flag_captures=0,
            opponent_captures=0,
            flag_pickups=0,
            capture_time=None,
            tags_made=0,
            tags_received=0,
            tagged_events=0,
            rule_violation_steps=0,
            out_of_bounds_steps=0,
            steps=0,
            curriculum_return_start=bool(return_start),
        )
        self.finished = False
        return self.observation(), {"curriculum_return_start": bool(return_start)}

    def step(self, action):
        if self.finished:
            raise RuntimeError("Reset before stepping a completed episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        phi_before = self.guidance.potential(self.game)
        base, safety, milestones, violations = 0.0, 0.0, 0, 0
        terminated = truncated = False
        for _ in range(self.repeat):
            state = self.game.state
            captures, grabs, tags = (
                state["captures"].copy(),
                state["grabs"].copy(),
                state["tags"].copy(),
            )
            was_tagged = bool(state["agent_is_tagged"][0])
            collision_count = int(state["agent_collisions"][0])
            _, _, terms, truncs, _ = self.game.step(
                {
                    "agent_0": steer(self.game, 0, self.waypoints[int(action)]),
                    "agent_1": self.opponent.action(self.game),
                }
            )
            state = self.game.state
            if self.step_observer is not None:
                self.step_observer(self.game)
            scored = int(state["captures"][0] - captures[0])
            grabbed = int(state["grabs"][0] - grabs[0])
            tagged_event = int(bool(state["agent_is_tagged"][0]) and not was_tagged)
            collision_involvements = max(0, int(state["agent_collisions"][0]) - collision_count)
            outside = int(bool(state["agent_oob"][0]))
            safety += self.safety_reward_config.penalty(
                collision_involvements=collision_involvements,
                out_of_bounds_observations=outside,
            )
            self.metrics["safety_collision_involvements"] += collision_involvements
            self.metrics["safety_boundary_observations"] += outside
            # Common task reward: captures, pickups, time cost, and entering tagged state.
            base += 20.0 * scored + 2.0 * grabbed - 2.0 * tagged_event - 0.01
            new_goals, violated = self.guidance.monitor.update(
                labels_from_state(self.game, previous_captures=captures[0])
            )
            milestones += new_goals
            violations += int(violated)
            metrics = self.metrics
            metrics["flag_captures"] += scored
            metrics["opponent_captures"] += int(state["captures"][1] - captures[1])
            metrics["flag_pickups"] += grabbed
            metrics["tags_made"] += int(state["tags"][0] - tags[0])
            metrics["tags_received"] += int(state["tags"][1] - tags[1])
            metrics["tagged_events"] += tagged_event
            metrics["out_of_bounds_steps"] += int(state["agent_oob"][0])
            if scored and metrics["capture_time"] is None:
                metrics["capture_time"] = float(self.game.current_time)
            terminated = bool(terms["agent_0"])
            truncated = bool(truncs["agent_0"])
            if terminated or truncated:
                break
        self.finished = terminated or truncated
        # A time limit is a finite task deadline, so both kinds of ending have Phi=0.
        phi_after = 0.0 if self.finished else self.guidance.potential(self.game)
        shaped = (
            self.guidance.reward(phi_before, phi_after, milestones, False)
            - self.guidance.violation_penalty * violations
        )
        extra = shaped if self.guided else 0.0
        total = base + safety + extra
        self.metrics["steps"] += 1
        self.metrics["episode_reward"] += total
        self.metrics["base_reward"] += base
        self.metrics["safety_reward"] += safety
        self.metrics["guidance_reward"] += extra
        self.metrics["rule_violation_steps"] = self.guidance.monitor.violation_steps
        info = {"base_reward": base, "safety_reward": safety, "guidance_reward": extra}
        if self.finished:
            info["metrics"] = {
                **self.metrics,
                "common_task_reward": self.metrics["base_reward"],
                "score_difference": self.metrics["flag_captures"] - self.metrics["opponent_captures"],
                "ltlf_satisfied": self.guidance.monitor.satisfied,
                "mission_completed": self.guidance.monitor.stage == len(self.spec.goals),
                "duration_seconds": float(self.game.current_time),
                "opponent": self.opponent_kind,
            }
        # Deadline is part of this finite-horizon MDP (time is observed). Returning
        # termination prevents SB3 from bootstrapping beyond the task's deadline.
        info["environment_time_limit"] = truncated
        return self.observation(), total, self.finished, False, info

    def close(self):
        self.game.close()
