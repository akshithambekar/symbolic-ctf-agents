"""Deterministic red-side projection of saved PPO team policies."""

import json
from pathlib import Path

import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO

from .opponents import SINGLE_AGENT_WAYPOINTS, steer
from .single_agent_env import single_agent_observation
from .temporal import compile_ltlf


class FrozenOpponent:
    """A read-only policy adapter that projects blue PPO inputs onto red."""

    def __init__(self, model, team_size, action_count, *, horizon=240.0, temporal_padding=0):
        self.model = model
        self.team_size = team_size
        self.action_count = action_count
        self.legacy = action_count == len(SINGLE_AGENT_WAYPOINTS)
        self.horizon = float(horizon)
        self.temporal_padding = int(temporal_padding)

    def _observation(self, arena):
        if not self.legacy:
            return arena.observe_for_team(
                1, horizon=self.horizon, temporal_state_count=self.temporal_padding
            )
        return single_agent_observation(arena.game, self.horizon, team=1)

    def decide(self, arena):
        """Select one deterministic discrete action per red agent."""
        obs = self._observation(arena)
        actions, _ = self.model.predict(obs, deterministic=True)
        actions = np.asarray(actions).reshape(-1)
        if len(actions) != self.team_size:
            raise ValueError("Frozen policy returned the wrong number of actions")
        if np.any(actions < 0) or np.any(actions >= self.action_count):
            raise ValueError("Frozen policy returned an action outside its interface")
        return tuple(int(action) for action in actions)

    def actions(self, arena, decision):
        """Project a decision to PyQuaticus continuous controls for one tick."""
        decision = tuple(int(action) for action in decision)
        if len(decision) != self.team_size:
            raise ValueError("One discrete action per red agent is required")
        result = {}
        for local_index, action in enumerate(decision):
            if not 0 <= action < self.action_count:
                raise ValueError(f"Action {action} is outside the checkpoint interface")
            if self.legacy:
                waypoint = SINGLE_AGENT_WAYPOINTS[action]
                target = None if waypoint is None else (arena.size[0] - waypoint[0], waypoint[1])
            else:
                target = arena.target_for_team(local_index, action, team=1)
            result[f"agent_{self.team_size + local_index}"] = steer(
                arena.game, self.team_size + local_index, target
            )
        return result


def load_frozen_opponent(checkpoint: Path, *, team_size: int) -> FrozenOpponent:
    """Load a compatible standard team or legacy unguided 1v1 PPO checkpoint."""
    checkpoint = Path(checkpoint)
    if team_size not in (1, 2, 3):
        raise ValueError("Supported team sizes are 1, 2, or 3")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    config = _read_config(checkpoint.with_name("config.json"))

    model = PPO.load(checkpoint, device="cpu")
    if not isinstance(model.observation_space, spaces.Box):
        raise ValueError("Frozen opponent requires a vector observation space")
    if not isinstance(model.action_space, spaces.Discrete) or model.action_space.start != 0:
        raise ValueError("Frozen opponent requires a zero-based discrete action space")
    obs_shape = model.observation_space.shape
    action_count = model.action_space.n
    horizon = float(config.get("horizon", config.get("horizon_simulation_seconds", 240.0)))
    temporal_padding = 0
    if action_count == len(SINGLE_AGENT_WAYPOINTS):
        if team_size != 1:
            raise ValueError("Legacy 7-action checkpoints support only 1v1")
        if config.get("guided", False):
            raise ValueError("Legacy checkpoint must be unguided")
        if obs_shape != (19,):
            raise ValueError(f"Unsupported legacy observation shape: {obs_shape}")
    elif action_count == 8:
        if config.get("mode") != "team" or config.get("team_size") != team_size:
            raise ValueError("Team checkpoint team_size or mode does not match")
        arena_config = _read_config(checkpoint.with_name("arena_config.json"))
        if arena_config.get("team_size") != team_size:
            raise ValueError("Arena sidecar team_size does not match the checkpoint")
        if config.get("scenario", "standard") != "standard" or arena_config.get(
            "scenario", "standard"
        ) != "standard":
            raise ValueError("Frozen opponents require standard arena geometry")
        if (
            (arena_config.get("guided", True) and arena_config.get("temporal_state", True))
            or arena_config.get("probe_action", False)
            or arena_config.get("role_actions", False)
            or arena_config.get("defender_distance_feature", False)
        ):
            raise ValueError("Checkpoint uses formula-dependent or nonstandard observations")
        expected_width = 16 * team_size + 3
        raw_padding = arena_config.get("observation_state_count")
        if raw_padding is None:
            raw_padding = len(compile_ltlf(arena_config.get("formula", "G(in_bounds)")).states)
        if isinstance(raw_padding, bool) or not isinstance(raw_padding, int) or raw_padding < 0:
            raise ValueError("Arena sidecar has invalid observation_state_count")
        temporal_padding = raw_padding
        expected = (expected_width + temporal_padding,)
        if obs_shape != expected:
            raise ValueError(f"Unsupported team observation shape {obs_shape}; expected {expected}")
        horizon = float(arena_config.get("horizon", config.get("horizon", 240.0)))
    else:
        raise ValueError(f"Unsupported discrete action count: {action_count}")
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Checkpoint horizon must be finite and positive")
    return FrozenOpponent(
        model, team_size, action_count, horizon=horizon,
        temporal_padding=temporal_padding,
    )


def _read_config(path):
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read checkpoint config {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint config must contain a JSON object: {path}")
    return config
