import hashlib
import json

import pytest

from maritime_nsrl.checkpoint_registry import (
    CheckpointManifest,
    EvaluationCase,
    FixtureRegistry,
    load_checkpoint_manifest,
    verify_checkpoint,
)


def _manifest(tmp_path, artifact_bytes=b"opaque checkpoint bytes"):
    artifact = tmp_path / "policy.bin"
    artifact.write_bytes(artifact_bytes)
    values = {
        "schema_version": 1,
        "checkpoint_id": "frozen-v1",
        "artifact": artifact.name,
        "sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "input_shape": [22],
        "output_size": 8,
        "observation_schema": "team-observation-v1",
        "action_schema": "team-actions-v1",
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    return path, values


def test_manifest_verifies_hash_and_input_output_contract(tmp_path):
    path, _ = _manifest(tmp_path)
    manifest = verify_checkpoint(
        path,
        expected_input_shape=(22,),
        expected_output_size=8,
        expected_observation_schema="team-observation-v1",
        expected_action_schema="team-actions-v1",
    )
    assert manifest == load_checkpoint_manifest(path)
    assert manifest.input_shape == (22,)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"expected_input_shape": (23,)}, "input shape mismatch"),
        ({"expected_output_size": 9}, "output size mismatch"),
        ({"expected_observation_schema": "other"}, "observation schema mismatch"),
        ({"expected_action_schema": "other"}, "action schema mismatch"),
    ],
)
def test_manifest_rejects_io_incompatibility(tmp_path, kwargs, message):
    path, _ = _manifest(tmp_path)
    with pytest.raises(ValueError, match=message):
        verify_checkpoint(path, **kwargs)


def test_manifest_rejects_changed_artifact_and_unsafe_path(tmp_path):
    path, values = _manifest(tmp_path)
    (tmp_path / "policy.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_checkpoint(path)

    values["artifact"] = "../outside.bin"
    path.write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(ValueError, match="relative path"):
        load_checkpoint_manifest(path)


def test_manifest_rejects_unknown_fields_and_bad_shapes(tmp_path):
    path, values = _manifest(tmp_path)
    values["network"] = "untrusted metadata"
    path.write_text(json.dumps(values), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields"):
        load_checkpoint_manifest(path)
    del values["network"]
    values["input_shape"] = [22, 0]
    with pytest.raises(ValueError, match="positive integers"):
        CheckpointManifest.from_mapping(values)


def test_fixture_registration_is_immutable_and_bound_to_checkpoint_contract(tmp_path):
    path, _ = _manifest(tmp_path)
    checkpoint = verify_checkpoint(path)
    schedule = [
        EvaluationCase("standard", "static", 410),
        EvaluationCase("wide", "patrol", 411),
    ]
    registry = FixtureRegistry()
    fixture = registry.register(
        "heldout-v1", checkpoint, schedule,
        expected_input_shape=(22,), expected_output_size=8,
    )
    schedule.append(EvaluationCase("narrow", "chase", 412))
    assert len(fixture.cases) == 2
    assert registry.register(
        "heldout-v1", checkpoint, fixture.cases
    ) is fixture
    assert registry.get("heldout-v1").fixture_sha256 == fixture.fixture_sha256
    assert len(registry) == 1
    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            "heldout-v1", checkpoint,
            [EvaluationCase("narrow", "chase", 412)],
        )
    with pytest.raises(ValueError, match="incompatible"):
        registry.register(
            "heldout-v2", checkpoint, [EvaluationCase("standard", "static", 410)],
            expected_output_size=9,
        )


def test_evaluation_case_validates_fixture_inputs():
    with pytest.raises(ValueError, match="Unknown evaluation scenario"):
        EvaluationCase("unseen", "static", 0)
    with pytest.raises(ValueError, match="nonnegative"):
        EvaluationCase("standard", "static", -1)
