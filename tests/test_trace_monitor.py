import pytest

from maritime_nsrl.trace_monitor import evaluate


def monitor(*steps, candidates=None):
    rows = [{"step": i, "props": labels.split()} for i, labels in enumerate(steps)]
    return {r["rule"]: r for r in evaluate(rows, candidates)}


@pytest.mark.parametrize(
    "rule,steps,failure",
    [
        ("R1", ["in_field", "in_field"], None),
        ("R1", ["in_field", "", "in_field"], 1),
        ("R2", ["", ""], None),
        ("R2", ["", "collision", ""], 1),
        ("R3", ["home", "grab", "", "home"], None),
        ("R3", ["home", ""], 1),
        ("R3", ["grab home"], 0),
        ("R3", ["home", "grab"], 1),
        ("R3", ["grab home", "home"], None),
        ("R4", ["carrier_tagged_blue flag_lost_blue flag_at_base_blue"], None),
        ("R4", ["carrier_tagged_red flag_lost_red flag_at_base_red"], None),
        ("R4", ["carrier_tagged_blue flag_lost_blue", "flag_at_base_blue"], 0),
        ("R4", ["carrier_tagged_blue flag_at_base_blue"], 0),
        ("R4", ["carrier_tagged_blue flag_lost_red flag_at_base_red"], 0),
        ("R4", ["carrier_tagged_blue carrier_tagged_red flag_lost_blue flag_at_base_blue"], 0),
        ("R4", ["carrier_tagged_blue carrier_tagged_red flag_lost_blue flag_at_base_blue "
                "flag_lost_red flag_at_base_red"], None),
    ],
)
def test_reference(rule, steps, failure):
    result = monitor(*steps)[rule]
    assert result["reference"] == ("pass" if failure is None else "fail")
    assert result["reference_failure_step"] == failure


def test_inactive_reference_is_separate_from_missing_or_rejected_candidates():
    results = monitor("in_field", candidates={"R1": None, "R5": None, "R6": "G(home)"})
    assert results["R1"]["candidate"] == "reject"
    assert results["R1"]["agreement"] is False
    assert results["R3"]["active"]
    assert not results["R4"]["active"]
    assert results["R4"]["reference"] == "pass"
    assert results["R4"]["candidate"] == "missing"
    assert results["R5"]["agreement"] is True
    assert results["R6"]["agreement"] is False
    assert results["R6"]["candidate"] == "translated"


def test_comparison_uses_the_same_trace():
    results = monitor("home", "grab", "home", candidates={
        "R2": "G(!collision)", "R3": "F(grab)", "R4": "G(carrier_tagged_blue)"
    })
    assert results["R2"]["agreement"] is True
    assert results["R3"]["agreement"] is True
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
    result = monitor("in_field", candidates={"R1": "G(!(!in_field))", "R2": "F(!collision)"})
    assert result["R1"]["equivalent"] is True
    assert result["R2"]["agreement"] is True
    assert result["R2"]["equivalent"] is False


def test_tagged_carriers_bind_to_their_own_flags():
    from maritime_nsrl.trace_io import extract

    base = [[0, 0], [100, 0]]
    initial = {
        "step": 0, "config": {"radii": [1] * 6, "bases": base},
        "agent_position": [[10 * i, 10] for i in range(6)],
        "agent_on_sides": [True] * 6, "agent_oob": [False] * 6,
        "agent_has_flag": [False] * 6, "after_pickup": [False] * 6,
        "agent_made_tag": [None] * 6, "agent_collisions": [0] * 6,
        "grabs": [0, 0], "captures": [0, 0], "tags": [0, 0],
        "flag_position": base,
    }
    tagged = {
        **initial, "step": 1, "after_pickup": [True, False, False, True, False, False],
        "agent_made_tag": [3, None, None, 0, None, None],
        "grabs": [1, 1], "tags": [1, 1], "flag_position": [[1, 0], [100, 0]],
    }
    trace = list(extract([initial, tagged]))
    assert "flag_lost_blue" not in trace[0]["props"]
    assert "flag_at_base_blue" in trace[1]["props"]
    assert "flag_at_base_red" not in trace[1]["props"]
    assert trace[1]["resets"] == [1]
    assert evaluate(trace)[3]["reference"] == "fail"
