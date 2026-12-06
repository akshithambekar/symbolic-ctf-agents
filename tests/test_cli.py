import json
import sys

import pytest

from maritime_nsrl.cli import main


def test_translate_validate_and_protect_existing_spec(tmp_path, monkeypatch, capsys):
    instruction = tmp_path / "strategy.txt"
    instruction.write_text(
        "Always stay within the arena. Pick up the enemy flag and then capture it."
    )
    output = tmp_path / "spec.json"
    monkeypatch.setattr(
        sys, "argv", ["mctf", "translate", str(instruction), "--output", str(output)]
    )
    main()
    saved = output.read_bytes()
    assert json.loads(saved)["ltl"] == "G(in_bounds) & F(has_flag & F(captured))"
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["mctf", "validate", str(output)])
    main()
    assert json.loads(capsys.readouterr().out)["supported_fragment"]
    monkeypatch.setattr(
        sys, "argv", ["mctf", "translate", str(instruction), "--output", str(output)]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert output.read_bytes() == saved


def test_invalid_training_budget_creates_no_run(tmp_path, monkeypatch):
    output = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        ["mctf", "train", "--spec", "unused.json", "--output", str(output), "--steps", "0"],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("flag,value", [("--collision-penalty", "-1"), ("--boundary-penalty", "nan")])
def test_invalid_intrinsic_safety_coefficient_creates_no_run(tmp_path, monkeypatch, flag, value):
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["mctf", "train-team", "--spec", "unused.json",
                                     "--output", str(output), flag, value])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("legacy, expected", [(False, ("standard",)), (True, ("standard", "wide", "narrow"))])
def test_team_evaluation_defaults_to_fixed_geometry(tmp_path, monkeypatch, legacy, expected):
    from maritime_nsrl import cli

    options = {}

    def evaluate_stub(*args, **kwargs):
        options.update(kwargs)
        return []

    monkeypatch.setattr(cli, "evaluate_team", evaluate_stub)
    argv = ["mctf", "evaluate-team", "checkpoint.zip", "--output", str(tmp_path / "metrics.csv")]
    if legacy:
        argv.append("--legacy-geometries")
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert options["scenarios"] == expected


def test_cli_scenario_manifest_is_replayable(tmp_path, monkeypatch):
    from maritime_nsrl.scenarios import validate_scenario_manifest

    output = tmp_path / "manifest.json"
    monkeypatch.setattr(sys, "argv", ["mctf", "scenario-manifest", "--output", str(output),
                                     "--count", "3", "--seed", "42"])
    main()
    manifest = json.loads(output.read_text())
    validate_scenario_manifest(manifest)
    assert len(manifest["cases"]) == 3
    assert manifest["split"] == "held_out"
    assert manifest["geometry"] == {"scenario": "standard", "width_m": 160.0, "height_m": 80.0}
