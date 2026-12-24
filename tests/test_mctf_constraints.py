
"""
Syntax and semantic tests for the MCTF safety catalog.

------------------------------------------------------
Unit Test Cases:

S-1:
 - S-1: Boundary safety
S-2:
 - S-2: S-2: Collision safety
S-3:
 - S-3: Valid actions
S-4:
 - S-4: Flag possession limit
S-5:
 - S-5: S-5: Unique flag carrier (No Duplication)
S-6:
 - S-6: Capture validity
S-7:
 - S-7: Tag penalty validity
S-8:
 - Correct flag loss and reset
 - Carrier incorrectly retains flag
 - Flag lost but doesn't reset
 - Missing required next state
------------------------------------------------------
"""

import pytest
from maritime_nsrl.temporal import compile_ltlf
from benchmarks.ctf_scoring import equivalence
from benchmarks.ctf_scoring import equivalence, score
from maritime_nsrl.mctf_constraints import (
    SafetyConstraintClass,
    SAFETY_CONSTRAINTS
)
from maritime_nsrl.mctf_prediction import SAFETY_AP
from maritime_nsrl.logic import PARSER, atoms
from maritime_nsrl.temporal import (
    normalize,
    progress,
    accepts_empty
)

def evaluate_trace(formula, trace):
    """Evaluate an LTL formula over a complete finite trace."""
    if not trace: raise ValueError("Trace must not be empty")
    tree = PARSER.parse(formula)
    unknown = atoms(tree) - SAFETY_AP

    if unknown: raise ValueError(f"Unknown propositions: {unknown}")
    state = normalize(tree)
    for labels in trace:
        if set(labels) - SAFETY_AP: raise ValueError("Unknown trace proposition")
        state = progress(state, frozenset(labels))
    return accepts_empty(state)


def test_catalog_contains_all_safety_constraints():
    expected = {f"S-{i}" for i in range(1, 9)}
    assert set(SAFETY_CONSTRAINTS) == expected


@pytest.mark.parametrize(
    "constraint_id",
    list(SAFETY_CONSTRAINTS)
)
def test_constraint_syntax(constraint_id):
    constraint = SAFETY_CONSTRAINTS[constraint_id]
    tree = PARSER.parse(constraint.formula)
    assert atoms(tree) <= SAFETY_AP
    assert constraint.constraint_class == SafetyConstraintClass.Solid_Safety_Constraint


@pytest.mark.parametrize(
    "constraint_id, trace, expected",
    [
        ("S-1", [{"in_bounds"}, {"in_bounds"}], True),
        ("S-1", [{"in_bounds"}, set()], False),

        ("S-2", [set(), set()], True),
        ("S-2", [set(), {"collision"}], False),

        ("S-3", [{"valid_action"}, {"valid_action"}], True),
        ("S-3", [{"valid_action"}, set()], False),

        ("S-4", [{"at_most_one_flag"}], True),
        ("S-4", [set()], False),

        ("S-5", [{"unique_flag_carrier"}], True),
        ("S-5", [set()], False),

        ("S-6", [{"capture", "carrying_opponent_flag"}], True),
        ("S-6", [{"capture"}], False),

        ("S-7", [{"tag_penalty", "in_opponent_half"}], True),
        ("S-7", [{"tag_penalty"}], False),

        ("S-8",[{"tagged", "carrying_opponent_flag"}, {"opponent_flag_at_base"}],True),
        ("S-8", [{"tagged", "carrying_opponent_flag"}, {"carrying_opponent_flag"}],False),
        ("S-8",[{"tagged", "carrying_opponent_flag"}, set()], False),
        ("S-8", [{"tagged", "carrying_opponent_flag"}], False)
    ]
)
def test_safety_semantics(constraint_id, trace, expected):
    formula = SAFETY_CONSTRAINTS[constraint_id].formula
    assert evaluate_trace(formula, trace) == expected


@pytest.mark.parametrize("constraint_id", ["S-6", "S-7", "S-8"])

def test_no_trigger_no_violation(constraint_id):
    formula = SAFETY_CONSTRAINTS[constraint_id].formula
    assert evaluate_trace(formula, [set()]) is True

@pytest.mark.parametrize("constraint", SAFETY_CONSTRAINTS.values())
def test_safety_constraint_compilation(constraint):
    automaton = compile_ltlf(
        constraint.formula,
        allowed_propositions=SAFETY_AP
    )

    assert automaton.report()["satisfiable"] is True

def test_original_vocabulary_still_supported():
    automaton = compile_ltlf("G(in_bounds)")

    assert automaton.report()["satisfiable"] is True

def test_default_vocabulary_rejects_new_predicates():
    with pytest.raises(ValueError, match="Unknown propositions"):
        compile_ltlf("G(!collision)")

def test_mctf_vocabulary_rejects_unknown_predicates():
    with pytest.raises(ValueError, match="Unknown propositions"):
        compile_ltlf(
            "G(unknown_predicate)",
            allowed_propositions=SAFETY_AP
        )

def test_mctf_vocabulary_does_not_allow_legacy_predicates():
    with pytest.raises(ValueError, match="Unknown propositions"):
        compile_ltlf(
            "G(has_flag)",
            allowed_propositions=SAFETY_AP
        )


@pytest.mark.parametrize("constraint_id, alternative, expected", [
    ("S-1", "!F(!in_bounds)", True),
    ("S-2", "!F(collision)", True),
    ("S-3", "!F(!valid_action)", True),
    ("S-4", "!F(!at_most_one_flag)", True),
    ("S-5", "!F(!unique_flag_carrier)", True),
    ("S-6", "G(!capture | carrying_opponent_flag)", True),
    ("S-7", "G(!tag_penalty | in_opponent_half)", True),
    ("S-8", "G(!(tagged & carrying_opponent_flag) | X(!carrying_opponent_flag & opponent_flag_at_base))", True),
    ("S-1", "F(in_bounds)", False),
    ("S-2", "F(!collision)", False),
    ("S-3", "F(valid_action)", False),
    ("S-4", "F(at_most_one_flag)", False),
    ("S-5", "F(unique_flag_carrier)", False),
    ("S-6", "G(capture & carrying_opponent_flag)", False),
    ("S-7", "G(tag_penalty & in_opponent_half)", False),
    ("S-8", "G((tagged & carrying_opponent_flag) -> X(!carrying_opponent_flag))", False)
])
def test_safety_equivalence(constraint_id, alternative, expected):
    result = equivalence(
        SAFETY_CONSTRAINTS[constraint_id].formula,
        alternative,
        allowed_propositions=SAFETY_AP
    )

    assert result["equivalent"] is expected

    if expected:
        assert result["exhaustive"]
        assert result["left_only"] is None
        assert result["right_only"] is None
    else:
        assert result["left_only"] is not None or result["right_only"] is not None

@pytest.mark.parametrize("formula, expected", [
    ("G(!collision)", "Correct"),
    ("!F(collision)", "Correct"),
    ("F(!collision)", "Partially correct"),
    ("G(collision)", "Incorrect"),
    ("collision | !collision", "Incorrect"),
    ("G(unknown_predicate)", "Invalid/unusable"),
    ("G(!collision", "Invalid/unusable")
])
def test_mctf_scoring(formula, expected):
    result = score(
        {"reference_ltl": SAFETY_CONSTRAINTS["S-2"].formula},
        formula,
        allowed_propositions=SAFETY_AP
    )

    assert result["score"] == expected