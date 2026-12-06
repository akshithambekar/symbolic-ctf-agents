"""Offline metadata and immutable fixture registry for frozen evaluation.

This module deliberately treats checkpoint files as opaque bytes.  It reads a
small JSON manifest and computes a digest; it never deserializes a model.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


MANIFEST_SCHEMA_VERSION = 1
KNOWN_SCENARIOS = frozenset({"standard", "wide", "narrow"})
KNOWN_OPPONENTS = frozenset({"static", "patrol", "chase"})


@dataclass(frozen=True)
class CheckpointManifest:
    """Validated, metadata-only description of one frozen checkpoint."""

    checkpoint_id: str
    artifact: str
    sha256: str
    input_shape: tuple[int, ...]
    output_size: int
    observation_schema: str
    action_schema: str
    schema_version: int = MANIFEST_SCHEMA_VERSION

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CheckpointManifest":
        required = {
            "schema_version", "checkpoint_id", "artifact", "sha256",
            "input_shape", "output_size", "observation_schema", "action_schema",
        }
        if not isinstance(value, Mapping):
            raise ValueError("Checkpoint manifest must be a JSON object")
        missing = required - set(value)
        extra = set(value) - required
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing fields: {sorted(missing)}")
            if extra:
                details.append(f"unknown fields: {sorted(extra)}")
            raise ValueError("Invalid checkpoint manifest (" + "; ".join(details) + ")")
        version = value["schema_version"]
        if type(version) is not int or version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported checkpoint manifest schema_version: {version!r}")
        checkpoint_id = _nonempty_string(value["checkpoint_id"], "checkpoint_id")
        artifact = _nonempty_string(value["artifact"], "artifact")
        artifact_path = Path(artifact)
        if artifact_path.is_absolute() or ".." in artifact_path.parts:
            raise ValueError("Manifest artifact must be a relative path inside its manifest directory")
        digest = _nonempty_string(value["sha256"], "sha256").lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("sha256 must be a 64-character hexadecimal digest")
        shape_value = value["input_shape"]
        if not isinstance(shape_value, (list, tuple)) or not shape_value:
            raise ValueError("input_shape must be a nonempty sequence of positive integers")
        if any(type(dim) is not int or dim <= 0 for dim in shape_value):
            raise ValueError("input_shape must contain only positive integers")
        output_size = value["output_size"]
        if type(output_size) is not int or output_size <= 0:
            raise ValueError("output_size must be a positive integer")
        return cls(
            checkpoint_id=checkpoint_id,
            artifact=artifact,
            sha256=digest,
            input_shape=tuple(shape_value),
            output_size=output_size,
            observation_schema=_nonempty_string(value["observation_schema"], "observation_schema"),
            action_schema=_nonempty_string(value["action_schema"], "action_schema"),
            schema_version=version,
        )


def load_checkpoint_manifest(path: str | Path) -> CheckpointManifest:
    """Read and validate a JSON manifest without loading its model artifact."""
    path = Path(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read checkpoint manifest {path}: {exc}") from exc
    return CheckpointManifest.from_mapping(value)


def verify_checkpoint(
    manifest_path: str | Path,
    *,
    expected_input_shape: tuple[int, ...] | list[int] | None = None,
    expected_output_size: int | None = None,
    expected_observation_schema: str | None = None,
    expected_action_schema: str | None = None,
) -> CheckpointManifest:
    """Validate manifest, artifact digest, and optional model I/O contract.

    The artifact is only read as bytes for SHA-256 calculation.  A resolved
    path check prevents a symlink from escaping the manifest directory.
    """
    manifest_path = Path(manifest_path)
    manifest = load_checkpoint_manifest(manifest_path)
    root = manifest_path.parent.resolve()
    artifact = (root / manifest.artifact).resolve()
    if artifact != root and root not in artifact.parents:
        raise ValueError("Checkpoint artifact resolves outside the manifest directory")
    if not artifact.is_file():
        raise ValueError(f"Checkpoint artifact does not exist: {artifact}")
    digest = checkpoint_sha256(artifact)
    if digest != manifest.sha256:
        raise ValueError("Checkpoint SHA-256 does not match its manifest")
    if expected_input_shape is not None and tuple(expected_input_shape) != manifest.input_shape:
        raise ValueError(
            f"Checkpoint input shape mismatch: manifest {manifest.input_shape}, "
            f"expected {tuple(expected_input_shape)}"
        )
    if expected_output_size is not None and expected_output_size != manifest.output_size:
        raise ValueError(
            f"Checkpoint output size mismatch: manifest {manifest.output_size}, "
            f"expected {expected_output_size}"
        )
    if (expected_observation_schema is not None
            and expected_observation_schema != manifest.observation_schema):
        raise ValueError("Checkpoint observation schema mismatch")
    if expected_action_schema is not None and expected_action_schema != manifest.action_schema:
        raise ValueError("Checkpoint action schema mismatch")
    return manifest


@dataclass(frozen=True)
class EvaluationCase:
    """One fixed held-out environment case."""

    scenario: str
    opponent: str
    seed: int

    def __post_init__(self) -> None:
        if self.scenario not in KNOWN_SCENARIOS:
            raise ValueError(f"Unknown evaluation scenario: {self.scenario}")
        if self.opponent not in KNOWN_OPPONENTS:
            raise ValueError(f"Unknown evaluation opponent: {self.opponent}")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Evaluation seed must be a nonnegative integer")


@dataclass(frozen=True)
class FrozenEvaluationFixture:
    """Immutable registration of a held-out schedule and checkpoint contract."""

    fixture_id: str
    checkpoint_id: str
    input_shape: tuple[int, ...]
    output_size: int
    cases: tuple[EvaluationCase, ...]
    fixture_sha256: str


class FixtureRegistry:
    """In-memory registry that rejects changes to an existing fixture ID."""

    def __init__(self) -> None:
        self._fixtures: dict[str, FrozenEvaluationFixture] = {}

    def register(
        self,
        fixture_id: str,
        checkpoint: CheckpointManifest,
        cases: tuple[EvaluationCase, ...] | list[EvaluationCase],
        *,
        expected_input_shape: tuple[int, ...] | list[int] | None = None,
        expected_output_size: int | None = None,
    ) -> FrozenEvaluationFixture:
        """Register or retrieve an identical fixture, never mutate a fixture."""
        fixture_id = _nonempty_string(fixture_id, "fixture_id")
        if not isinstance(checkpoint, CheckpointManifest):
            raise TypeError("checkpoint must be a validated CheckpointManifest")
        if expected_input_shape is not None and tuple(expected_input_shape) != checkpoint.input_shape:
            raise ValueError("Fixture input shape is incompatible with checkpoint")
        if expected_output_size is not None and expected_output_size != checkpoint.output_size:
            raise ValueError("Fixture output size is incompatible with checkpoint")
        immutable_cases = tuple(cases)
        if not immutable_cases or any(not isinstance(case, EvaluationCase) for case in immutable_cases):
            raise ValueError("Fixture needs one or more EvaluationCase values")
        if len(set(immutable_cases)) != len(immutable_cases):
            raise ValueError("Fixture case schedule contains duplicates")
        payload = {
            "fixture_id": fixture_id,
            "checkpoint_id": checkpoint.checkpoint_id,
            "checkpoint_sha256": checkpoint.sha256,
            "input_shape": list(checkpoint.input_shape),
            "output_size": checkpoint.output_size,
            "cases": [
                {"scenario": case.scenario, "opponent": case.opponent, "seed": case.seed}
                for case in immutable_cases
            ],
        }
        fixture_digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        fixture = FrozenEvaluationFixture(
            fixture_id, checkpoint.checkpoint_id, checkpoint.input_shape,
            checkpoint.output_size, immutable_cases, fixture_digest,
        )
        previous = self._fixtures.get(fixture_id)
        if previous is not None:
            if previous != fixture:
                raise ValueError(f"Frozen fixture {fixture_id!r} is already registered with different contents")
            return previous
        self._fixtures[fixture_id] = fixture
        return fixture

    def get(self, fixture_id: str) -> FrozenEvaluationFixture:
        try:
            return self._fixtures[fixture_id]
        except KeyError as exc:
            raise KeyError(f"Unknown evaluation fixture: {fixture_id}") from exc

    def __len__(self) -> int:
        return len(self._fixtures)


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
