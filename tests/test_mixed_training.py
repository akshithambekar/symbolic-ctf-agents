import json

import numpy as np
import pytest

from maritime_nsrl.team_env import ArenaConfig, TeamArena
from maritime_nsrl.training_scenarios import load_training_distribution


def write_distribution(path, opponents, start_modes):
    path.write_text(json.dumps({"opponents": opponents, "start_modes": start_modes}))
    return path


def test_standard_team_start_falls_back_when_jitter_overlaps():
    arena = TeamArena(ArenaConfig(team_size=3))
    try:
        arena.reset(seed=1)
        assert arena.game.state["agent_position"][:3, 1].tolist() == [24.0, 40.0, 56.0]
    finally:
        arena.close()


def test_training_resets_reproduce_legal_varied_starts(tmp_path):
    path = write_distribution(
        tmp_path / "distribution.json",
        [
            {"id": "stationary", "scripted": "static", "weight": 1},
            {"id": "moving", "scripted": "patrol", "weight": 1},
        ],
        {"varied": 1},
    )
    distribution = load_training_distribution(path)
    arena = TeamArena(ArenaConfig(team_size=3), training_distribution=distribution)

    def run():
        episodes = []
        for index in range(8):
            arena.reset(seed=419 if index == 0 else None)
            positions = arena.game.state["agent_position"]
            headings = arena.game.state["agent_heading"]
            assert np.all(positions[:3, 0] < 80)
            assert np.all(positions[3:, 0] > 80)
            assert not np.any(arena.game.state["agent_oob"])
            assert not np.any(arena.game.state["agent_collisions"])
            episodes.append((arena.episode, positions.tolist(), headings.tolist()))
        return episodes

    try:
        first = run()
        assert run() == first
        assert {episode.opponent.id for episode, _, _ in first} == {"stationary", "moving"}
        assert len({tuple(headings) for _, _, headings in first}) == len(first)
    finally:
        arena.close()


def test_frozen_opponent_decides_once_per_joint_step(tmp_path):
    class FrozenController:
        decisions = 0
        steps = 0

        def decide(self, arena):
            self.decisions += 1
            return 7

        def actions(self, arena, decision):
            assert decision == 7
            self.steps += 1
            return {"agent_1": np.array([0.0, 0.0], dtype=np.float32)}

    (tmp_path / "policy.zip").write_bytes(b"fixture")
    path = write_distribution(
        tmp_path / "distribution.json",
        [{"id": "frozen", "checkpoint": "policy.zip", "weight": 1}],
        {"standard": 1},
    )
    distribution = load_training_distribution(path)
    controller = FrozenController()
    config = ArenaConfig(horizon=4, repeat=3)
    with pytest.raises(ValueError, match="Frozen controllers"):
        TeamArena(config, training_distribution=distribution)
    arena = TeamArena(
        config, training_distribution=distribution, frozen_opponents={"frozen": controller}
    )
    try:
        arena.reset(seed=81)
        _, _, done, _ = arena.step([7])
        assert not done
        assert controller.decisions == 1 and controller.steps == 3
        _, _, done, info = arena.step([7])
        assert done
        assert controller.decisions == 2 and controller.steps > 3
        assert info["metrics"]["opponent"] == "frozen"
        assert info["metrics"]["opponent_kind"] == "checkpoint"
        assert info["metrics"]["start_mode"] == "standard"
        assert info["metrics"]["episode_seed"] == arena.episode.seed
        assert info["metrics"]["simulator_seed"] == arena.simulator_seed
    finally:
        arena.close()
