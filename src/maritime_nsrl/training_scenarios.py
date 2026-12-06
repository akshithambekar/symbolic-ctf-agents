"""Weighted, replayable episode sampling for development training runs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .checkpoint_registry import checkpoint_sha256
from .scenarios import scenario_seed_bounds


_SCRIPTED = frozenset({"static", "patrol", "chase"})
_START_MODES = frozenset({"standard", "varied"})


@dataclass(frozen=True)
class TrainingOpponent:
    """One weighted scripted or frozen-policy opponent."""

    id: str
    scripted: str | None
    checkpoint: Path | None
    weight: float
    checkpoint_sha256: str | None = None
    sidecar_hashes: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class TrainingEpisode:
    """Sampled episode settings with an explicit replay seed."""

    opponent: TrainingOpponent
    start_mode: str
    seed: int


@dataclass(frozen=True)
class TrainingDistribution:
    """Validated immutable sampling configuration."""

    opponents: tuple[TrainingOpponent, ...]
    start_modes: tuple[tuple[str, float], ...]

    def sample(self, rng: np.random.Generator) -> TrainingEpisode:
        """Draw an episode using only the caller-owned random generator."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        opponent_weights = [entry.weight for entry in self.opponents]
        opponent_index = rng.choice(len(self.opponents), p=_probabilities(opponent_weights))
        opponent = self.opponents[int(opponent_index)]
        modes, weights = zip(*self.start_modes)
        start_mode = str(rng.choice(modes, p=_probabilities(weights)))
        low, high = scenario_seed_bounds("development")
        seed = int(rng.integers(low, high))
        return TrainingEpisode(opponent, start_mode, seed)

    def metadata(self) -> dict[str, Any]:
        """Return JSON-compatible normalized configuration and checkpoint digests."""
        opponents = []
        for entry in self.opponents:
            item: dict[str, Any] = {"id": entry.id, "weight": entry.weight}
            if entry.scripted is not None:
                item["scripted"] = entry.scripted
            else:
                item["checkpoint"] = str(entry.checkpoint)
                item["sha256"] = entry.checkpoint_sha256
                item["sidecar_hashes"] = dict(entry.sidecar_hashes)
            opponents.append(item)
        return {
            "opponents": opponents,
            "start_modes": {mode: weight for mode, weight in self.start_modes},
        }


def load_training_distribution(path: Path) -> TrainingDistribution:
    """Load and validate a weighted training distribution from a JSON file."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read training distribution {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("Training distribution must be a JSON object")
    _keys(raw, {"opponents", "start_modes"}, "training distribution")

    entries = raw["opponents"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("opponents must be a nonempty array")
    opponents: list[TrainingOpponent] = []
    seen_ids: set[str] = set()
    for index, value in enumerate(entries):
        label = f"opponents[{index}]"
        if not isinstance(value, Mapping):
            raise ValueError(f"{label} must be an object")
        if ("scripted" in value) == ("checkpoint" in value):
            raise ValueError(f"{label} must have exactly one of scripted or checkpoint")
        digest = None
        sidecar_hashes = ()
        if "scripted" in value:
            _keys(value, {"id", "scripted", "weight"}, label)
            scripted = _nonempty_string(value.get("scripted"), f"{label}.scripted")
            if scripted not in _SCRIPTED:
                raise ValueError(f"{label}.scripted must be static, patrol, or chase")
            checkpoint = None
        else:
            _keys(value, {"id", "checkpoint", "weight"}, label)
            checkpoint_value = _nonempty_string(value.get("checkpoint"), f"{label}.checkpoint")
            checkpoint = (path.parent / Path(checkpoint_value)).resolve()
            if not checkpoint.is_file():
                raise ValueError(f"{label}.checkpoint must resolve to a local regular file: {checkpoint}")
            digest = checkpoint_sha256(checkpoint)
            sidecars = (checkpoint.with_name(name) for name in ("config.json", "arena_config.json"))
            sidecar_hashes = tuple(
                (sidecar.name, checkpoint_sha256(sidecar)) for sidecar in sidecars if sidecar.is_file()
            )
            scripted = None
        identifier = _nonempty_string(value.get("id"), f"{label}.id")
        if identifier in seen_ids:
            raise ValueError(f"Duplicate opponent id: {identifier}")
        seen_ids.add(identifier)
        weight = _weight(value.get("weight"), f"{label}.weight")
        opponents.append(TrainingOpponent(identifier, scripted, checkpoint, weight, digest, sidecar_hashes))
    _validate_weight_total([entry.weight for entry in opponents], "opponent weights")

    starts = raw["start_modes"]
    if not isinstance(starts, Mapping) or not starts:
        raise ValueError("start_modes must be a nonempty object")
    _keys(starts, _START_MODES, "start_modes", require_all=False)
    start_modes = tuple(
        (mode, _weight(starts[mode], f"start_modes.{mode}"))
        for mode in sorted(starts)
    )
    _validate_weight_total([weight for _, weight in start_modes], "start mode weights")
    return TrainingDistribution(tuple(opponents), start_modes)


def _keys(value: Mapping[str, Any], allowed: set[str] | frozenset[str], label: str,
          *, require_all: bool = True) -> None:
    missing = allowed - set(value) if require_all else set()
    extra = set(value) - allowed
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing fields: {sorted(missing)}")
        if extra:
            details.append(f"unknown fields: {sorted(extra)}")
        raise ValueError(f"Invalid {label} ({'; '.join(details)})")


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _weight(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a positive finite number") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return result


def _validate_weight_total(weights: list[float], label: str) -> None:
    try:
        total = math.fsum(weights)
    except OverflowError as exc:
        raise ValueError(f"{label} must have a finite total") from exc
    if not math.isfinite(total):
        raise ValueError(f"{label} must have a finite total")


def _probabilities(weights: list[float] | tuple[float, ...]) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    return values / math.fsum(weights)
