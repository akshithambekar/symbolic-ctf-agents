import pytest

from maritime_nsrl.trace_monitor import evaluate


def monitor(*steps, candidates=None):
    rows = [{"step": i, "props": labels.split()} for i, labels in enumerate(steps)]
    return {r["rule"]: r for r in evaluate(rows, candidates)}


@pytest.mark.parametrize(
    "rule,steps,failure",
    [
        ("R1", ["", "carrying covered", ""], None),
        ("R1", ["", "carrying", "carrying covered"], 1),
        ("R2", ["", ""], None),
        ("R2", ["", "collision", ""], 1),
        ("R3", ["home", "enter_enemy", "grab", "home"], None),
        ("R3", ["enter_enemy", "home", "enter_enemy", "grab"], 1),
        ("R3", ["enter_enemy", "grab", "home", "enter_enemy", ""], 4),
        ("R4", ["invade", "intercepted", "stolen"], None),
        ("R4", ["invade", "stolen", "intercepted"], 1),
        ("R4", ["invade", "intercepted stolen"], 1),
        ("R4", ["invade", "retreat", "invade", "intercepted"], 1),
        ("R4", ["invade", ""], 1),
    ],
)
def test_reference_on_triggered_trace(rule, steps, failure):
    result = monitor(*steps)[rule]
    assert result["active"]
    assert result["reference"] == ("pass" if failure is None else "fail")
    assert result["reference_failure_step"] == failure


def test_inactive_reference_is_separate_from_missing_or_rejected_candidates():
    results = monitor("home", candidates={"R1": None, "R5": None, "R6": "G(home)"})
    assert results["R1"]["candidate"] == "reject"
    assert results["R1"]["agreement"] is False
    for rule in ("R3", "R4"):
        assert results[rule]["reference"] == "pass"
        assert not results[rule]["active"]
        assert results[rule]["candidate"] == "missing"
        assert results[rule]["agreement"] is None
    assert results["R5"]["reference"] == "reject"
    assert results["R5"]["agreement"] is True
    assert results["R6"]["agreement"] is False
    assert results["R6"]["candidate"] == "translated"


def test_comparison_uses_the_same_trace():
    results = monitor(
        "enter_enemy", "home", "enter_enemy", "grab",
        candidates={"R2": "G(!collision)", "R3": "F(grab)", "R4": "G(intercepted)"},
    )
    assert results["R2"]["agreement"] is True
    assert results["R3"]["agreement"] is False
    assert results["R3"]["candidate"] == "pass"
    assert results["R4"]["candidate_failure_step"] == 0


@pytest.mark.parametrize("candidate", ["", "(", "G(near_base)", 0])
def test_invalid_candidate_is_not_a_rejection(candidate):
    row = monitor("home", candidates={"R5": candidate})["R5"]
    assert row["candidate"] == "invalid"
    assert row["agreement"] is None
    assert row["diagnostic"]


def test_reject_invalid_inputs():
    with pytest.raises(ValueError, match="empty"):
        evaluate([])
    with pytest.raises(ValueError, match="step"):
        evaluate([{"step": 1, "props": []}])
    with pytest.raises(ValueError, match="propositions"):
        monitor("typo")
    with pytest.raises(ValueError, match="rule IDs"):
        monitor("home", candidates={"R7": None})


def test_agreement_on_one_trace_does_not_establish_equivalence():
    result = monitor("carrying covered", candidates={
        "R1": "G(!carrying | covered)", "R2": "F(!collision)"
    })
    assert result["R1"]["equivalent"] is True
    assert result["R2"]["agreement"] is True
    assert result["R2"]["equivalent"] is False
