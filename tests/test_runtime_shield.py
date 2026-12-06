import pytest

from maritime_nsrl.shield import PredictiveShield
from maritime_nsrl.team_env import ArenaConfig, TeamArena


class TinyGame:
    def __init__(self, unsafe=False):
        self.unsafe = unsafe
        self.steps = 0

    def step(self, actions):
        self.steps += 1
        self.unsafe = actions[0] == "unsafe"
        return actions


def test_shield_compiles_only_grounded_global_safety_rules():
    PredictiveShield("G(in_bounds) & G(!tagged)", {"in_bounds", "tagged"})
    for formula in (
        "F(captured)",
        "G(in_bounds) & F(captured)",
        "G(tagged -> F(captured))",
        "G(in_bounds U captured)",
        "G(made_up)",
    ):
        with pytest.raises(ValueError):
            PredictiveShield(formula, {"in_bounds", "tagged", "captured"})


def test_shield_substitutes_only_when_preview_violates_safety_and_commits_preview():
    game = TinyGame()
    shield = PredictiveShield("G(in_bounds)", {"in_bounds"})
    shield.initialize({"in_bounds"})

    committed, result, index = shield.transition(
        game,
        [["unsafe"], ["safe"]],
        lambda preview: set() if preview.unsafe else {"in_bounds"},
    )

    assert index == 1
    assert result == ["safe"]
    assert committed.steps == 1
    assert not committed.unsafe
    assert game.steps == 0  # previews never mutate the source game
    assert shield.interventions == 1
    assert shield.predictions == 2


def test_shield_deadlocks_without_committing_when_all_previews_break_invariant():
    game = TinyGame()
    shield = PredictiveShield("G(in_bounds)", {"in_bounds"})
    shield.initialize({"in_bounds"})

    committed, result, index = shield.transition(
        game, [["unsafe"], ["also-unsafe"]], lambda _: set()
    )

    assert (committed, result, index) == (None, None, None)
    assert game.steps == 0
    assert shield.deadlocks == 1
    assert shield.predictions == 2


def test_team_arena_rejects_ungrounded_or_eventuality_shield_contracts():
    with pytest.raises(ValueError, match="ungrounded"):
        TeamArena(ArenaConfig(team_size=1, formula="G(defender_behind_center)"))
    with pytest.raises(ValueError, match="ungrounded"):
        TeamArena(ArenaConfig(team_size=1, shield=True, shield_formula="G(defender_behind_center)"))
    with pytest.raises(ValueError):
        TeamArena(ArenaConfig(team_size=1, shield=True, shield_formula="F(captured)"))
