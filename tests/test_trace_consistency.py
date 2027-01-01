import json

import pytest

from maritime_nsrl.trace_consistency import load_trials, score, summarize, validity
from maritime_nsrl.trace_monitor import REFERENCES


def trial_rows():
    return [
        dict(trial=t, rule=rule, status="rejected" if formula is None else "translated",
             formula=formula, attempts=[dict(response="", status=200, latency_s=1.5,
                                             cost_usd=None, provider=None)])
        for t in range(1, 11) for rule, formula in REFERENCES.items()
    ]


def test_complete_unique_trials(tmp_path):
    path = tmp_path / "trials.jsonl"
    rows = trial_rows()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert len(load_trials(path)) == 60
    path.write_text("".join(json.dumps(row) + "\n" for row in rows[:-1]))
    with pytest.raises(ValueError, match="60"):
        load_trials(path)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows + rows[:1]))
    with pytest.raises(ValueError, match="Duplicate"):
        load_trials(path)


def test_validity_separates_syntax_and_vocabulary():
    assert validity(None) == (None, None)
    assert validity("G(") == (False, None)
    assert validity("G(unknown)") == (True, False)
    assert validity("G(in_field)") == (True, True)


def test_scoring_excludes_inactive_and_errors():
    trials = {(r["trial"], r["rule"]): r for r in trial_rows()}
    trials[1, "R1"].update(status="error", formula=None)
    trials[1, "R2"].update(status="rejected", formula=None)
    episodes = {"quiet": [dict(step=0, props=["in_field"])]}
    rows = score(trials, episodes)
    lookup = {(r["trial"], r["rule"]): r for r in rows}
    assert lookup[1, "R1"]["compared"] == 0
    assert lookup[1, "R1"]["rejection_correct"] is None
    assert lookup[1, "R2"]["rejection_correct"] is None
    assert json.loads(lookup[1, "R2"]["differing_episodes"]) == []
    assert lookup[1, "R4"]["active"] == 0
    assert lookup[1, "R4"]["compared"] == 0
    assert lookup[1, "R5"]["rejection_correct"] is True
    summary = summarize([r for r in rows if r["rule"] == "R1"])
    assert summary["exact_formula_modal_count"] == 9
    assert summary["equivalent"] == 9
    assert summary["unknown_cost_attempts"] == 10
    assert summary["latency_s"] == 15


def test_pairwise_consistency_compares_meaning_within_each_rule():
    trials = {(r["trial"], r["rule"]): r for r in trial_rows()}
    trials[1, "R1"]["formula"] = "!F(!in_field)"
    trials[2, "R1"]["formula"] = "F(in_field)"
    rows = score(trials, {"quiet": [dict(step=0, props=["in_field"])]})
    summary = summarize(rows)
    assert summary["exact_formula_modal_count"] == 38
    assert summary["equivalent_pairs"] == 171
    assert summary["different_pairs"] == 9
    assert summary["inconclusive_pairs"] == 0
