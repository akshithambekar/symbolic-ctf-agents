import hashlib
import json

import numpy as np
import pytest

from maritime_nsrl.training_scenarios import load_training_distribution


def _write_distribution(tmp_path, value):
    path = tmp_path / "training.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_sampling_is_reproducible_weighted_and_uses_development_seeds(tmp_path):
    config = {
        "opponents": [
            {"id": "static", "scripted": "static", "weight": 1},
            {"id": "patrol", "scripted": "patrol", "weight": 3},
        ],
        "start_modes": {"standard": 1, "varied": 2},
    }
    distribution = load_training_distribution(_write_distribution(tmp_path, config))
    first_rng = np.random.default_rng(27)
    second_rng = np.random.default_rng(27)

    first = [distribution.sample(first_rng) for _ in range(30)]
    second = [distribution.sample(second_rng) for _ in range(30)]

    assert first == second
    assert {episode.opponent.id for episode in first} == {"static", "patrol"}
    assert {episode.start_mode for episode in first} == {"standard", "varied"}
    assert all(0 <= episode.seed < 1 << 30 for episode in first)


def test_checkpoint_paths_resolve_and_metadata_records_hash(tmp_path):
    checkpoint = tmp_path / "policy.zip"
    checkpoint.write_bytes(b"checkpoint bytes")
    checkpoint.with_name("config.json").write_bytes(b"{}")
    path = _write_distribution(tmp_path, {
        "opponents": [{"id": "learned", "checkpoint": "policy.zip", "weight": 2}],
        "start_modes": {"standard": 1},
    })

    distribution = load_training_distribution(path)
    opponent = distribution.opponents[0]
    metadata = distribution.metadata()

    assert opponent.checkpoint == checkpoint.resolve()
    assert metadata["opponents"] == [{
        "id": "learned",
        "weight": 2.0,
        "checkpoint": str(checkpoint.resolve()),
        "sha256": hashlib.sha256(b"checkpoint bytes").hexdigest(),
        "sidecar_hashes": {"config.json": hashlib.sha256(b"{}").hexdigest()},
    }]
    json.dumps(metadata, allow_nan=False)


@pytest.mark.parametrize("config", [
    [],
    {},
    {"opponents": [], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "a", "scripted": "unknown", "weight": 1}], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "a", "scripted": "static", "checkpoint": "x", "weight": 1}], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "a", "weight": 1}], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "", "scripted": "static", "weight": 1}], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "a", "scripted": "static", "weight": 0}], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "a", "scripted": "static", "weight": True}], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "a", "scripted": "static", "weight": 1}, {"id": "a", "scripted": "chase", "weight": 1}], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "a", "scripted": "static", "weight": 1}], "start_modes": {}},
    {"opponents": [{"id": "a", "scripted": "static", "weight": 1}], "start_modes": {"carry": 1}},
    {"opponents": [{"id": "a", "scripted": "static", "weight": 1}], "start_modes": {"standard": float("nan")}},
    {"opponents": [{"id": "a", "checkpoint": "missing.zip", "weight": 1}], "start_modes": {"standard": 1}},
    {"opponents": [{"id": "a", "scripted": "static", "weight": 1}], "start_modes": {"standard": 1}, "extra": 0},
])
def test_invalid_configs_are_rejected_cleanly(tmp_path, config):
    with pytest.raises(ValueError):
        load_training_distribution(_write_distribution(tmp_path, config))


def test_non_json_and_unreadable_distribution_is_reported(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match="Unable to read"):
        load_training_distribution(path)


def test_sample_requires_numpy_generator(tmp_path):
    distribution = load_training_distribution(_write_distribution(tmp_path, {
        "opponents": [{"id": "a", "scripted": "static", "weight": 1}],
        "start_modes": {"standard": 1},
    }))

    with pytest.raises(TypeError, match="Generator"):
        distribution.sample(3)
