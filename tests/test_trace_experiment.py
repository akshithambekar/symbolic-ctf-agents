import csv
import json

import pytest

from maritime_nsrl.trace_calibrate import calibrate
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
    with (out / "audit.csv").open() as stream:
        audit = list(csv.DictReader(stream))
    assert [(r["rule"], r["episode"]) for r in audit] == [
        ("R1", ""), ("R2", ""), ("R3", ""), ("R3", "retreat-42"), ("R4", ""), ("R6", "")
    ]
    calibrate(run, tmp_path / "controls.csv")
    with (tmp_path / "controls.csv").open() as stream:
        controls = list(csv.DictReader(stream))
    assert len(controls) == 12
    for row in controls:
        assert row["equivalent"] == str(row["control"] == "rewrite")
        if row["control"] == "rewrite":
            assert row["agreement"] == "True"
    with pytest.raises(SystemExit):
        main([str(run)])


def test_inactive_target_fails_scenario_check(tmp_path):
    with pytest.raises(SystemExit, match="boundary"):
        main([str(tmp_path / "short"), "--scenarios", "boundary", "--horizon", "3"])


def test_rejects_old_suite(tmp_path):
    source = tmp_path / "old"
    source.mkdir()
    (source / "manifest.json").write_text(json.dumps({"episodes": {"old": {}}}))
    with pytest.raises(ValueError, match="incompatible trace suite"):
        main([str(tmp_path / "report"), "--replay", str(source)])
