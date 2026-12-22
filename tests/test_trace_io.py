import json

import pytest

from maritime_nsrl.trace_io import extract, load_trace, record
from maritime_nsrl.trace_monitor import evaluate
from maritime_nsrl.trace_scenarios import SCENARIOS


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_real_scenario(tmp_path, scenario):
    path = tmp_path / "episode.jsonl"
    record(path, scenario, 42, 90)
    raw = load_trace(path)
    assert len(raw) == 91
    trace = list(extract(raw))
    rule, expected = SCENARIOS[scenario]
    if rule == "boundary":
        assert any(2 in step["exits"] for step in trace)
    elif rule == "R5":
        assert all(row["agent_on_sides"][1] for row in raw)
    elif rule == "R6":
        assert sum(target == 0 for step in trace for _, target in step["tags"]) >= 2
    else:
        result = next(r for r in evaluate(trace) if r["rule"] == rule)
        assert result["active"]
        assert result["reference"] == ("pass" if expected else "fail")
    if scenario == "stolen":
        assert any(step["tags"] and step["resets"] == [0] for step in trace)
    if scenario == "grab":
        assert any(step["captures"] == [0] for step in trace)
    if scenario == "collision":
        assert any(row["agent_collisions"][1] for row in raw)


def test_reproducible_and_rejects_corrupt_trace(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for path in (a, b):
        record(path, "grab", 42, 3)
    assert a.read_bytes() == b.read_bytes()
    rows = load_trace(a)
    b.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="incomplete"):
        load_trace(b)
    del rows[1]["actions"]["agent_0"]
    b.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="agent IDs"):
        load_trace(b)


@pytest.mark.parametrize("counter", ["agent_collisions", "tags", "grabs", "captures"])
def test_cross_check_observed_events(tmp_path, counter):
    path = tmp_path / "trace.jsonl"
    record(path, "separated", 42, 2)
    rows = load_trace(path)
    rows[-1][counter][0] += 1
    with pytest.raises(ValueError, match="step 2"):
        list(extract(rows))
