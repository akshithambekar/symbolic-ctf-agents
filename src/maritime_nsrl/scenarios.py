"""Deterministic, fixed-geometry scenario manifests for simulator benchmarks.

This module describes repeatable simulator fixtures. It does not implement
controllers or alter environment dynamics. The older ``sample_scenario_configs``
helper remains available for research runs that intentionally use legacy arena
presets.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, fields
from typing import Any, Iterable, Mapping

import numpy as np

from .team_env import ArenaConfig, SCENARIOS
from .safety_reward import SafetyRewardConfig


MANIFEST_SCHEMA_VERSION = 1
STANDARD_SCENARIO = "standard"
STANDARD_GEOMETRY = {"width_m": 160.0, "height_m": 80.0}
_OPPONENTS = frozenset({"static", "patrol", "chase"})
_START_MODES = frozenset(
    {"standard", "boundary_lower", "boundary_upper", "near_flag", "carry"}
)
# Keep episode seeds in the simulator's established signed 32-bit seed range,
# with a disjoint namespace for development and held-out cases.
_SEED_MIDPOINT = 1 << 30
_SEED_LIMIT = 1 << 31


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _config_values(config: ArenaConfig | Mapping[str, Any] | None) -> dict[str, Any]:
    if config is None:
        values = asdict(ArenaConfig())
    elif isinstance(config, ArenaConfig):
        values = asdict(config)
    elif isinstance(config, Mapping):
        valid_fields = {field.name for field in fields(ArenaConfig)}
        unknown = set(config) - valid_fields
        if unknown:
            raise ValueError(f"Unknown ArenaConfig fields: {sorted(unknown)}")
        values = {**asdict(ArenaConfig()), **dict(config)}
    else:
        raise TypeError("arena_config must be an ArenaConfig, mapping, or None")

    # Reject non-JSON values and normalize numpy scalar inputs without silently
    # dropping configuration fields from the fixture identity.
    try:
        json_values = json.loads(json.dumps(values, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("ArenaConfig must contain finite JSON-compatible values") from exc
    return json_values


def validate_benchmark_config(
    config: ArenaConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a normalized ArenaConfig mapping constrained to standard geometry.

    The checks mirror the public arena config domains relevant to a reproducible
    benchmark. Standard MCTF field dimensions are fixed at 160 by 80 metres.
    Other ArenaConfig fields are retained exactly so they remain part of fixture
    identity and legacy options remain representable.
    """
    values = _config_values(config)
    SafetyRewardConfig(values["collision_penalty"], values["boundary_penalty"])
    if values["scenario"] != STANDARD_SCENARIO:
        raise ValueError("Benchmark manifests require the fixed standard 160 x 80 m field")
    if values["team_size"] not in (1, 2, 3):
        raise ValueError("team_size must be 1, 2, or 3")
    if values["opponent"] not in _OPPONENTS:
        raise ValueError("opponent must be static, patrol, or chase")
    if values["start_mode"] not in _START_MODES:
        raise ValueError("Unknown ArenaConfig start_mode")
    if not isinstance(values["repeat"], int) or isinstance(values["repeat"], bool) or values["repeat"] < 1:
        raise ValueError("repeat must be a positive integer")
    if not isinstance(values["max_score"], int) or isinstance(values["max_score"], bool) or values["max_score"] < 1:
        raise ValueError("max_score must be a positive integer")
    for key, minimum in (("horizon", 0), ("tagging_cooldown", 0)):
        if not isinstance(values[key], (int, float)) or isinstance(values[key], bool):
            raise ValueError(f"{key} must be a finite number")
        if not math.isfinite(values[key]) or values[key] < minimum:
            raise ValueError(f"{key} must be finite and at least {minimum}")
    if values["horizon"] <= 0:
        raise ValueError("horizon must be positive")
    if not isinstance(values["opponent_speed"], (int, float)) or isinstance(values["opponent_speed"], bool):
        raise ValueError("opponent_speed must be a finite number")
    if not math.isfinite(values["opponent_speed"]) or not 0 < values["opponent_speed"] <= 1:
        raise ValueError("opponent_speed must be in (0, 1]")
    margin = values["boundary_start_margin"]
    if not isinstance(margin, (int, float)) or isinstance(margin, bool):
        raise ValueError("boundary_start_margin must be a finite number")
    if not math.isfinite(margin) or not 0 < margin < STANDARD_GEOMETRY["height_m"] / 2:
        raise ValueError("boundary_start_margin must be inside the standard field")
    speed = values["boundary_start_speed"]
    if not isinstance(speed, (int, float)) or isinstance(speed, bool):
        raise ValueError("boundary_start_speed must be a finite number")
    if not math.isfinite(speed) or speed < 0:
        raise ValueError("boundary_start_speed must be nonnegative and finite")
    if values["curriculum_phase"] not in range(7):
        raise ValueError("curriculum_phase must be in 0..6")
    if values["observation_state_count"] is not None and (
        not isinstance(values["observation_state_count"], int)
        or isinstance(values["observation_state_count"], bool)
        or values["observation_state_count"] < 0
    ):
        raise ValueError("observation_state_count must be a nonnegative integer or None")
    if not math.isfinite(values["probe_milestone_reward"]) or values["probe_milestone_reward"] < 0:
        raise ValueError("probe_milestone_reward must be finite and nonnegative")
    return values


def scenario_seed_bounds(split: str) -> tuple[int, int]:
    if split == "development":
        return 0, _SEED_MIDPOINT
    if split == "held_out":
        return _SEED_MIDPOINT, _SEED_LIMIT
    raise ValueError("split must be 'development' or 'held_out'")


def _normalize_choices(values: Iterable[str], allowed: frozenset[str], label: str) -> tuple[str, ...]:
    choices = tuple(values)
    if not choices:
        raise ValueError(f"{label} choices cannot be empty")
    if len(set(choices)) != len(choices):
        raise ValueError(f"{label} choices cannot contain duplicates")
    invalid = set(choices) - allowed
    if invalid:
        raise ValueError(f"Unknown {label}: {sorted(invalid)}")
    return choices


def create_scenario_manifest(
    seed: int,
    count: int,
    *,
    split: str = "held_out",
    suite_id: str = "mctf-fixed-standard-v1",
    arena_config: ArenaConfig | Mapping[str, Any] | None = None,
    opponents: Iterable[str] = ("static", "patrol", "chase"),
    start_modes: Iterable[str] = ("standard",),
) -> dict[str, Any]:
    """Create a deterministic manifest with one replayable record per episode.

    Development and held-out case seeds occupy disjoint 31-bit ranges even when
    they are generated from the same root seed. Schedule randomness and episode
    seeds are derived from independent child streams.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < _SEED_LIMIT:
        raise ValueError(f"seed must be an integer in [0, {_SEED_LIMIT})")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")
    if not isinstance(suite_id, str) or not suite_id.strip():
        raise ValueError("suite_id must be a nonempty string")
    low, high = scenario_seed_bounds(split)
    if count > high - low:
        raise ValueError("count exceeds the number of unique seeds available for this split")
    config = validate_benchmark_config(arena_config)
    opponents = _normalize_choices(opponents, _OPPONENTS, "opponent")
    start_modes = _normalize_choices(start_modes, _START_MODES, "start mode")
    if config["start_mode"] != "standard" and start_modes == ("standard",):
        # Preserve an explicitly configured legacy start distribution when the
        # caller uses defaults, while keeping the case-level setting visible.
        start_modes = (config["start_mode"],)

    schedule_rng, case_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    schedule = [
        {
            "opponent": str(schedule_rng.choice(opponents)),
            "start_mode": str(schedule_rng.choice(start_modes)),
        }
        for _ in range(count)
    ]
    episode_seeds = case_rng.choice(high - low, size=count, replace=False) + low
    # Config-level opponent/start values are defaults; manifest case values are
    # explicit and override them at evaluation time.
    base_config = {**config, "scenario": STANDARD_SCENARIO}
    cases = []
    for index, (settings, episode_seed) in enumerate(zip(schedule, episode_seeds)):
        case = {
            "case_id": f"{split}-{index:05d}",
            "index": index,
            "split": split,
            "seed": int(episode_seed),
            "scenario": STANDARD_SCENARIO,
            "opponent": settings["opponent"],
            "start_mode": settings["start_mode"],
        }
        case["fixture_id"] = _digest({"suite_id": suite_id, "arena_config": base_config, **case})
        cases.append(case)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "suite_id": suite_id,
        "split": split,
        "root_seed": seed,
        "geometry": {"scenario": STANDARD_SCENARIO, **STANDARD_GEOMETRY},
        "arena_config": base_config,
        "cases": cases,
    }
    manifest["manifest_id"] = _digest(manifest)
    validate_scenario_manifest(manifest)
    return manifest


def create_development_and_held_out_manifests(
    seed: int,
    development_count: int,
    held_out_count: int,
    **kwargs: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create two manifests from one root seed with provably disjoint case seeds."""
    if development_count + held_out_count > _SEED_MIDPOINT:
        raise ValueError("Combined episode count exceeds the available disjoint seed space")
    development = create_scenario_manifest(
        seed, development_count, split="development", **kwargs
    )
    held_out = create_scenario_manifest(seed, held_out_count, split="held_out", **kwargs)
    return development, held_out


def validate_scenario_manifest(manifest: Mapping[str, Any]) -> None:
    """Raise ValueError if a manifest is malformed or any recorded digest differs."""
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping")
    required = {
        "schema_version", "suite_id", "split", "root_seed", "geometry",
        "arena_config", "cases", "manifest_id",
    }
    if set(manifest) != required:
        raise ValueError(f"Manifest keys must be exactly {sorted(required)}")
    if manifest["schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise ValueError("Unsupported scenario manifest schema_version")
    if not isinstance(manifest["suite_id"], str) or not manifest["suite_id"].strip():
        raise ValueError("Manifest suite_id must be nonempty")
    low, high = scenario_seed_bounds(manifest["split"])
    if not isinstance(manifest["root_seed"], int) or isinstance(manifest["root_seed"], bool):
        raise ValueError("Manifest root_seed must be an integer")
    if not 0 <= manifest["root_seed"] < _SEED_LIMIT:
        raise ValueError("Manifest root_seed is outside supported range")
    if manifest["geometry"] != {"scenario": STANDARD_SCENARIO, **STANDARD_GEOMETRY}:
        raise ValueError("Manifest geometry must match the fixed standard field")
    config = validate_benchmark_config(manifest["arena_config"])
    # Older manifests predate optional safety coefficients. Their omitted
    # fields have zero weight; validate without invalidating stored digests.
    stored_config = dict(manifest["arena_config"])
    with_legacy_defaults = {"collision_penalty": 0.0, "boundary_penalty": 0.0, **stored_config}
    if config != with_legacy_defaults:
        raise ValueError("Manifest arena_config must be normalized")
    cases = manifest["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("Manifest cases must be a nonempty list")
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise ValueError("Every manifest case must be a mapping")
        expected_keys = {"case_id", "index", "split", "seed", "scenario", "opponent", "start_mode", "fixture_id"}
        if set(case) != expected_keys:
            raise ValueError(f"Manifest case keys must be exactly {sorted(expected_keys)}")
        if case["index"] != index or case["split"] != manifest["split"]:
            raise ValueError("Manifest case ordering or split label is inconsistent")
        if case["case_id"] != f"{manifest['split']}-{index:05d}":
            raise ValueError("Manifest case_id is inconsistent with index")
        if not isinstance(case["seed"], int) or isinstance(case["seed"], bool) or not low <= case["seed"] < high:
            raise ValueError("Manifest case seed is outside its split's seed namespace")
        if case["seed"] in seen_seeds:
            raise ValueError("Manifest contains duplicate episode seeds")
        seen_seeds.add(case["seed"])
        if case["scenario"] != STANDARD_SCENARIO:
            raise ValueError("Manifest case uses nonstandard geometry")
        if case["opponent"] not in _OPPONENTS or case["start_mode"] not in _START_MODES:
            raise ValueError("Manifest case has an unsupported opponent or start_mode")
        expected_fixture = _digest(
            {"suite_id": manifest["suite_id"], "arena_config": stored_config,
             **{key: value for key, value in case.items() if key != "fixture_id"}}
        )
        if case["fixture_id"] != expected_fixture:
            raise ValueError("Manifest fixture_id does not match its case contents")
        if case["case_id"] in seen_ids:
            raise ValueError("Manifest contains duplicate case_id values")
        seen_ids.add(case["case_id"])
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_id"}
    if manifest["manifest_id"] != _digest(unsigned):
        raise ValueError("Manifest manifest_id does not match its contents")


def select_manifest_cases(
    manifest: Mapping[str, Any],
    *,
    case_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Select cases in manifest order after validating all manifest integrity."""
    validate_scenario_manifest(manifest)
    if case_ids is None:
        return [dict(case) for case in manifest["cases"]]
    requested = tuple(case_ids)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("case_ids must be a nonempty unique collection")
    available = {case["case_id"] for case in manifest["cases"]}
    unknown = set(requested) - available
    if unknown:
        raise ValueError(f"Unknown case_id values: {sorted(unknown)}")
    requested_set = set(requested)
    return [dict(case) for case in manifest["cases"] if case["case_id"] in requested_set]
