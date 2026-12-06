from maritime_nsrl.experiments import evaluate_team, sample_scenario_configs
from maritime_nsrl.team_env import ArenaConfig
from maritime_nsrl.temporal import compile_ltlf
from maritime_nsrl.scenarios import create_scenario_manifest
import csv
import json


class FixedPolicy:
    def predict(self, observation, deterministic=True):
        assert deterministic
        return [7], None


def test_scenario_sampler_is_seeded_and_keeps_named_geometry():
    first = sample_scenario_configs(42, 8)
    second = sample_scenario_configs(42, 8)
    assert first == second
    assert all(row["scenario"] in {"standard", "wide", "narrow"} for row in first)
    assert all(isinstance(row["seed"], int) for row in first)


def test_frozen_fixture_evaluates_runtime_formula_without_shaping(tmp_path):
    output = tmp_path / "metrics.csv"
    summaries = evaluate_team(
        FixedPolicy(),
        output,
        episodes=1,
        seed=31,
        opponents=("static",),
        scenarios=("standard",),
        runtime_formula="G(in_bounds)",
        policy_config=ArenaConfig(
            team_size=1,
            horizon=5,
            formula="F(captured)",
            guided=True,
            reward_shaping=True,
            temporal_state=False,
            observation_state_count=5,
        ),
    )
    assert output.exists()
    assert len(summaries) == 1
    assert summaries[0]["scenario"] == "standard"
    assert summaries[0]["opponent"] == "static"
    assert summaries[0]["mean_guidance_reward"] == 0
    with output.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["guidance_reward"]) == 0
    saved_summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert saved_summary["optimizer_updates"] == 0
    assert saved_summary["safety_formula"] is None


def test_frozen_fixture_pins_original_formula_width_implicitly(tmp_path):
    class ShapeCheckingPolicy:
        def predict(self, observation, deterministic=True):
            assert observation.shape == (1, 16 + 3 + len(compile_ltlf("F(captured)").states))
            return [7], None

    evaluate_team(
        ShapeCheckingPolicy(), tmp_path / "metrics.csv", episodes=1,
        opponents=("static",), scenarios=("standard",),
        runtime_formula="G(in_bounds)",
        policy_config=ArenaConfig(team_size=1, horizon=5, formula="F(captured)"),
    )


def test_manifest_replay_preserves_identity_and_seed(tmp_path):
    baseline = ArenaConfig(team_size=1, horizon=5, formula="F(captured)")
    manifest = create_scenario_manifest(10, 2, arena_config=baseline, opponents=("static",))
    output = tmp_path / "manifest-evaluation.csv"
    result = evaluate_team(FixedPolicy(), output, policy_config=baseline, scenario_manifest=manifest)
    assert result[0]["episodes"] == 2
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["case_id"] for r in rows] == [c["case_id"] for c in manifest["cases"]]
    assert [int(r["evaluation_seed"]) for r in rows] == [c["seed"] for c in manifest["cases"]]
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["scenario_manifest_id"] == manifest["manifest_id"]
