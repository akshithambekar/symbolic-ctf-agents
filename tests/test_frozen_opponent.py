import json

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO

from maritime_nsrl.frozen_opponent import FrozenOpponent, load_frozen_opponent
from maritime_nsrl.opponents import steer
from maritime_nsrl.team_env import ArenaConfig, TeamArena


def _mirror_state(arena):
    game = arena.game
    width = arena.size[0]
    blue = game.state["agent_position"][: arena.n].copy()
    game.state["agent_position"][arena.n :, 0] = width - blue[:, 0]
    game.state["agent_position"][arena.n :, 1] = blue[:, 1]
    headings = game.state["agent_heading"][: arena.n].copy()
    game.state["agent_heading"][arena.n :] = -headings
    for key in ("agent_speed", "agent_has_flag", "agent_is_tagged", "agent_tagging_cooldown"):
        game.state[key][arena.n :] = game.state[key][: arena.n]
    homes = game.state["flag_home"].copy()
    game.state["flag_home"][0] = [width - homes[1, 0], homes[1, 1]]
    game.state["flag_home"][1] = [width - homes[0, 0], homes[0, 1]]


def test_red_observation_and_action_projection_are_symmetric():
    arena = TeamArena(ArenaConfig(team_size=2, guided=False, temporal_state=False))
    try:
        arena.reset(seed=17)
        _mirror_state(arena)
        np.testing.assert_allclose(
            arena.observe_for_team(0), arena.observe_for_team(1), atol=1e-6
        )

        decision = (0, 6)
        projected = FrozenOpponent(None, 2, 8).actions(arena, decision)
        for index, action in enumerate(decision):
            blue_target = arena.target_for_team(index, action, team=0)
            red_target = arena.target_for_team(index, action, team=1)
            if blue_target is not None:
                np.testing.assert_allclose(red_target, [arena.size[0] - blue_target[0], blue_target[1]])
            assert f"agent_{2 + index}" in projected
            assert projected[f"agent_{2 + index}"].shape == (2,)
            blue_action = steer(arena.game, index, blue_target)
            red_action = projected[f"agent_{2 + index}"]
            np.testing.assert_allclose(red_action[0], blue_action[0], atol=1e-5)
            reflected_rudder_error = (red_action[1] + blue_action[1] + 180) % 360 - 180
            assert abs(reflected_rudder_error) < 1e-5
    finally:
        arena.close()


def _save_policy(path, obs_width, actions):
    class ProbeEnv(gym.Env):
        observation_space = gym.spaces.Box(-2, 2, shape=(obs_width,), dtype=np.float32)
        action_space = gym.spaces.Discrete(actions)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(obs_width, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(obs_width, dtype=np.float32), 0.0, False, False, {}

    model = PPO("MlpPolicy", ProbeEnv(), n_steps=8, batch_size=8, n_epochs=1, device="cpu")
    model.save(path)


def test_loads_real_sb3_legacy_checkpoint_and_selects_deterministically(tmp_path):
    checkpoint = tmp_path / "policy.zip"
    _save_policy(checkpoint, 19, 7)
    (tmp_path / "config.json").write_text(
        json.dumps({"guided": False, "return_start_probability": 0.5})
    )
    controller = load_frozen_opponent(checkpoint, team_size=1)
    arena = TeamArena(ArenaConfig(team_size=1, guided=False, temporal_state=False))
    try:
        arena.reset(seed=8)
        decision = controller.decide(arena)
        assert len(decision) == 1 and 0 <= decision[0] < 7
        assert controller.decide(arena) == decision
        assert set(controller.actions(arena, decision)) == {"agent_1"}
    finally:
        arena.close()


def test_rejects_mismatched_or_feature_dependent_checkpoints(tmp_path):
    checkpoint = tmp_path / "policy.zip"
    _save_policy(checkpoint, 35, 8)
    (tmp_path / "config.json").write_text(json.dumps({"mode": "team", "team_size": 2}))
    (tmp_path / "arena_config.json").write_text(
        json.dumps({"guided": True, "team_size": 2})
    )
    with pytest.raises(ValueError, match="team_size or mode"):
        load_frozen_opponent(checkpoint, team_size=1)
    with pytest.raises(ValueError, match="formula-dependent"):
        load_frozen_opponent(checkpoint, team_size=2)
