import csv
import json

import pytest

from maritime_nsrl.trace_experiment import GLOSSARY, main
from maritime_nsrl.trace_monitor import PROPOSITIONS


def test_replay_with_control_formulas(tmp_path):
    run = tmp_path / "run"
    main([str(run), "--scenarios", "retreat"])
    assert set(GLOSSARY) == PROPOSITIONS
    out = tmp_path / "control"
    controls = tmp_path / "controls.json"
    controls.write_text(json.dumps({"R3": "F(home)", "R5": None, "R6": "G(home)"}))
    main([str(out), "--replay", str(run), "--candidates", str(controls)])
    assert (out / "retreat-42.jsonl").read_bytes() == (
        run / "report" / "retreat-42.jsonl"
    ).read_bytes()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["rules"]["R3"] == {
        "passed": 0, "failed": 1, "inactive": 0,
        "compared": 1, "agreed": 0, "equivalent": False,
    }
    with (out / "rejections.csv").open() as stream:
        assert [r["agreement"] for r in csv.DictReader(stream)] == ["True", "False"]
    with pytest.raises(SystemExit):
        main([str(run)])


def test_inactive_target_fails_scenario_check(tmp_path):
    with pytest.raises(SystemExit, match="coverage"):
        main([str(tmp_path / "short"), "--scenarios", "coverage", "--horizon", "3"])
