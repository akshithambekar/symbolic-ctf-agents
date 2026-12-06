import copy
import hashlib
import json

import pytest

from maritime_nsrl.scenarios import (
    STANDARD_GEOMETRY,
    create_development_and_held_out_manifests,
    create_scenario_manifest,
    select_manifest_cases,
    validate_benchmark_config,
    validate_scenario_manifest,
)
from maritime_nsrl.team_env import ArenaConfig


def test_manifest_is_deterministic_and_records_standard_geometry():
    first = create_scenario_manifest(42, 8, split="held_out")
    second = create_scenario_manifest(42, 8, split="held_out")

    assert first == second
    assert first["geometry"] == {"scenario": "standard", **STANDARD_GEOMETRY}
    assert first["arena_config"]["scenario"] == "standard"
    assert [case["index"] for case in first["cases"]] == list(range(8))
    assert len({case["fixture_id"] for case in first["cases"]}) == 8
    validate_scenario_manifest(first)


def test_development_and_held_out_seed_namespaces_are_disjoint():
    development, held_out = create_development_and_held_out_manifests(
        123, 12, 10, opponents=("static",), start_modes=("standard",)
    )
    development_seeds = {case["seed"] for case in development["cases"]}
    held_out_seeds = {case["seed"] for case in held_out["cases"]}

    assert development["split"] == "development"
    assert held_out["split"] == "held_out"
    assert development_seeds.isdisjoint(held_out_seeds)
    assert all(seed < 1 << 30 for seed in development_seeds)
    assert all(1 << 30 <= seed < 1 << 31 for seed in held_out_seeds)
    assert create_scenario_manifest(
        123, 12, split="development", opponents=("static",), start_modes=("standard",)
    ) == development


def test_fixture_identity_changes_with_arena_config_and_case_selection_is_ordered():
    default = create_scenario_manifest(9, 4, opponents=("patrol",))
    altered = create_scenario_manifest(
        9, 4, opponents=("patrol",), arena_config=ArenaConfig(horizon=120)
    )
    requested = [default["cases"][2]["case_id"], default["cases"][0]["case_id"]]

    assert default["manifest_id"] != altered["manifest_id"]
    assert default["cases"][0]["fixture_id"] != altered["cases"][0]["fixture_id"]
    assert [case["index"] for case in select_manifest_cases(default, case_ids=requested)] == [0, 2]
    assert len(select_manifest_cases(default)) == 4


@pytest.mark.parametrize(
    "config",
    [
        {"scenario": "wide"},
        {"team_size": 4},
        {"opponent": "unknown"},
        {"start_mode": "random_geometry"},
        {"opponent_speed": 0},
        {"horizon": 0},
        {"repeat": 0},
        {"boundary_start_margin": 40},
        {"collision_penalty": -1},
        {"boundary_penalty": -1},
        {"unrecognized": True},
    ],
)
def test_benchmark_config_rejects_nonstandard_or_invalid_values(config):
    with pytest.raises(ValueError):
        validate_benchmark_config(config)


def test_manifest_validation_rejects_tampering_and_selection_rejects_unknown_ids():
    manifest = create_scenario_manifest(5, 3)
    edited = copy.deepcopy(manifest)
    edited["cases"][0]["seed"] += 1

    with pytest.raises(ValueError, match="fixture_id|manifest_id"):
        validate_scenario_manifest(edited)
    with pytest.raises(ValueError, match="Unknown case_id"):
        select_manifest_cases(manifest, case_ids=("held_out-99999",))


def test_manifest_rejects_bad_sampling_arguments():
    with pytest.raises(ValueError, match="split"):
        create_scenario_manifest(0, 1, split="test")
    with pytest.raises(ValueError, match="count"):
        create_scenario_manifest(0, 0)
    with pytest.raises(ValueError, match="duplicate"):
        create_scenario_manifest(0, 2, opponents=("static", "static"))


def test_manifest_predating_optional_safety_rewards_remains_valid():
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()

    manifest = create_scenario_manifest(9, 2)
    manifest["arena_config"].pop("collision_penalty")
    manifest["arena_config"].pop("boundary_penalty")
    for case in manifest["cases"]:
        case.pop("fixture_id")
        case["fixture_id"] = digest({"suite_id": manifest["suite_id"],
                                     "arena_config": manifest["arena_config"], **case})
    manifest.pop("manifest_id")
    manifest["manifest_id"] = digest(manifest)
    validate_scenario_manifest(manifest)
