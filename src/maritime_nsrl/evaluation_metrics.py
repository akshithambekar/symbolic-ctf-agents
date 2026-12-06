"""Reporting-only aggregation for frozen evaluation episode records.

Raw game outcomes, reward diagnostics, and constraint/shield measurements are
kept in separate sections.  These summaries are descriptive and must not be
fed back as an optimization reward.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


OUTCOME_FIELDS = (
    "captures",
    "opponent_captures",
    "pickups",
    "collisions",
    "out_of_bounds_steps",
    "tags_received",
)
REWARD_FIELDS = (
    "episode_reward",
    "total_reward",
    "base_reward",
    "common_task_reward",
    "safety_reward",
    "guidance_reward",
)
CONSTRAINT_FIELDS = (
    "shield_interventions",
    "shield_deadlocks",
    "shield_predictions",
    "rule_violation_steps",
    "temporal_failure_steps",
    "constraint_violations",
)


def summarize_evaluation_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    group_by: Sequence[str] = ("scenario", "opponent"),
) -> list[dict[str, Any]]:
    """Aggregate frozen episode rows, retaining legacy summary field names.

    Each returned group contains ``outcomes``, ``reward_diagnostics``, and
    ``constraints`` maps.  Flat ``mean_*`` aliases are included for the
    existing evaluation summary format.  Missing optional metrics are omitted
    instead of being treated as zero.
    """
    group_by = tuple(group_by)
    if len(set(group_by)) != len(group_by) or any(not key for key in group_by):
        raise ValueError("group_by must contain distinct, nonempty field names")
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"Evaluation row {index} must be a mapping")
        missing = [key for key in group_by if key not in row]
        if missing:
            raise ValueError(f"Evaluation row {index} is missing group fields: {missing}")
        groups[tuple(row[key] for key in group_by)].append(row)

    summaries = []
    for key_values, episodes in groups.items():
        summary: dict[str, Any] = dict(zip(group_by, key_values))
        summary["episodes"] = len(episodes)
        outcomes: dict[str, float] = {}
        rewards: dict[str, float] = {}
        official_score: dict[str, float] = {}
        constraints: dict[str, float] = {}
        for field in OUTCOME_FIELDS:
            value = _mean(episodes, field)
            if value is not None:
                outcomes[field] = value
        for field in REWARD_FIELDS:
            value = _mean(episodes, field)
            if value is not None:
                rewards[field] = value
        for field in CONSTRAINT_FIELDS:
            value = _mean(episodes, field)
            if value is not None:
                constraints[field] = value

        if any("ltlf_satisfied" in row for row in episodes):
            outcomes["mission_satisfaction_rate"] = _boolean_rate(episodes, "ltlf_satisfied")
        if "captures" in outcomes:
            outcomes["capture_rate"] = _boolean_rate(
                episodes, "captures", predicate=lambda value: value > 0
            )
        # A descriptive competition-style score difference, never a training signal.
        paired = [row for row in episodes if "captures" in row and "opponent_captures" in row]
        if paired:
            outcomes["score_difference"] = sum(
                row["captures"] - row["opponent_captures"] for row in paired
            ) / len(paired)

        # Keep game score reporting separate from reward diagnostics. These
        # counters are the official result of play; they are never folded into
        # the policy's reward totals.
        for field in ("captures", "opponent_captures", "score_difference"):
            if field in outcomes:
                official_score[field] = outcomes[field]
        if any("constraint_satisfied" in row for row in episodes):
            constraints["constraint_satisfaction_rate"] = _boolean_rate(
                episodes, "constraint_satisfied"
            )
        if any("safety_satisfied" in row for row in episodes):
            constraints["safety_satisfaction_rate"] = _boolean_rate(
                episodes, "safety_satisfied"
            )

        summary["outcomes"] = outcomes
        summary["reward_diagnostics"] = rewards
        summary["official_score"] = official_score
        summary["constraints"] = constraints

        # ``episode_reward`` is the observed total returned by the environment.
        # The alias makes the component/total distinction explicit while
        # preserving the established episode_reward and mean_reward keys.
        if "episode_reward" in rewards:
            rewards["total_reward"] = rewards["episode_reward"]
        elif "total_reward" in rewards:
            # Accept newer frozen rows that spell the aggregate explicitly.
            rewards["episode_reward"] = rewards["total_reward"]

        # Keep the public keys used by evaluate_team summaries.
        if "capture_rate" in outcomes:
            summary["capture_rate"] = outcomes["capture_rate"]
        if "mission_satisfaction_rate" in outcomes:
            summary["mission_satisfaction_rate"] = outcomes["mission_satisfaction_rate"]
        for field, value in outcomes.items():
            if field in OUTCOME_FIELDS or field == "score_difference":
                summary[f"mean_{field}"] = value
        for field, value in rewards.items():
            if field in ("episode_reward", "total_reward"):
                summary["mean_reward"] = value
            summary[f"mean_{field}"] = value
        for field, value in constraints.items():
            summary[f"mean_{field}"] = value
        summaries.append(summary)
    return summaries


def _mean(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    values = []
    for row in rows:
        if field not in row:
            continue
        value = row[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Metric {field!r} must be numeric")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"Metric {field!r} must be finite")
        values.append(value)
    return sum(values) / len(values) if values else None


def _boolean_rate(
    rows: Sequence[Mapping[str, Any]], field: str, *, predicate=None
) -> float:
    values = []
    for row in rows:
        if field not in row:
            continue
        value = row[field]
        if predicate is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Metric {field!r} must be numeric")
            values.append(bool(predicate(value)))
        elif isinstance(value, bool):
            values.append(value)
        else:
            raise ValueError(f"Metric {field!r} must be boolean")
    return sum(values) / len(values) if values else 0.0
