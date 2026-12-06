import pytest

from maritime_nsrl.logic import validate
from maritime_nsrl.single_agent_env import MaritimeEnv
from maritime_nsrl.team_env import ArenaConfig, TeamArena


def _inject_safety_observations(monkeypatch, game):
    """Inject physical event counters into a single simulated observation."""
    original_step = game.step

    def step(actions):
        result = original_step(actions)
        game.state["agent_collisions"][0] += 2
        game.state["agent_oob"][0] = True
        return result

    monkeypatch.setattr(game, "step", step)


@pytest.mark.parametrize("formula", ["G(in_bounds)", "F(captured)"])
def test_team_safety_reward_is_independent_of_runtime_formula(monkeypatch, formula):
    arena = TeamArena(ArenaConfig(
        team_size=1, horizon=1, repeat=1, formula=formula,
        guided=False, reward_shaping=False, temporal_state=False,
        opponent="static", collision_penalty=3.0, boundary_penalty=4.0,
    ))
    try:
        arena.reset(seed=13)
        _inject_safety_observations(monkeypatch, arena.game)
        _, rewards, done, info = arena.step([7])
        assert done
        metrics = info["metrics"]
        assert metrics["safety_collision_involvements"] == 2
        assert metrics["safety_boundary_observations"] == 1
        assert metrics["safety_reward"] == -10.0
        assert metrics["guidance_reward"] == 0.0
        assert rewards[0] == pytest.approx(metrics["base_reward"] - 10.0)
        assert metrics["episode_reward"] == pytest.approx(metrics["base_reward"] - 10.0)
    finally:
        arena.close()


def test_single_agent_reports_intrinsic_penalty_separately(monkeypatch):
    env = MaritimeEnv(validate("G(in_bounds) & F(captured)"), horizon=1, repeat=1,
                      collision_penalty=3.0, boundary_penalty=4.0)
    try:
        env.reset(seed=13)
        _inject_safety_observations(monkeypatch, env.game)
        _, reward, terminated, truncated, info = env.step(6)
        assert terminated or truncated
        metrics = info["metrics"]
        assert info["safety_reward"] == metrics["safety_reward"] == -10.0
        assert reward == pytest.approx(metrics["base_reward"] - 10.0)
        assert metrics["guidance_reward"] == 0.0
    finally:
        env.close()
