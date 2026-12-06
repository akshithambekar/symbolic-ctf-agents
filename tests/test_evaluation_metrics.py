import pytest

from maritime_nsrl.evaluation_metrics import summarize_evaluation_rows


def test_summary_separates_raw_outcomes_reward_and_constraint_reporting():
    rows = [
        {
            "scenario": "standard",
            "opponent": "static",
            "captures": 1,
            "opponent_captures": 0,
            "pickups": 2,
            "collisions": 0,
            "out_of_bounds_steps": 0,
            "ltlf_satisfied": True,
            "episode_reward": 18.0,
            "common_task_reward": 20.0,
            "guidance_reward": -2.0,
            "shield_interventions": 1,
            "shield_deadlocks": 0,
        },
        {
            "scenario": "standard",
            "opponent": "static",
            "captures": 0,
            "opponent_captures": 1,
            "pickups": 1,
            "collisions": 2,
            "out_of_bounds_steps": 3,
            "ltlf_satisfied": False,
            "episode_reward": -4.0,
            "common_task_reward": -1.0,
            "guidance_reward": -3.0,
            "shield_interventions": 3,
            "shield_deadlocks": 1,
            "constraint_violations": 2,
            "constraint_satisfied": False,
        },
    ]
    summary = summarize_evaluation_rows(rows)[0]
    assert summary["capture_rate"] == 0.5
    assert summary["mission_satisfaction_rate"] == 0.5
    assert summary["mean_captures"] == 0.5
    assert summary["mean_opponent_captures"] == 0.5
    assert summary["mean_score_difference"] == 0.0
    assert summary["mean_reward"] == 7.0
    assert summary["mean_common_task_reward"] == 9.5
    assert summary["mean_guidance_reward"] == -2.5
    assert summary["mean_shield_interventions"] == 2.0
    assert summary["mean_shield_deadlocks"] == 0.5
    assert summary["outcomes"]["captures"] == 0.5
    assert summary["reward_diagnostics"]["episode_reward"] == 7.0
    assert summary["constraints"]["shield_interventions"] == 2.0
    assert "episode_reward" not in summary["outcomes"]
    assert "guidance_reward" not in summary["outcomes"]


def test_grouping_handles_multiple_scenarios_and_omitted_metrics():
    rows = [
        {"scenario": "standard", "opponent": "static", "captures": 1},
        {"scenario": "wide", "opponent": "static", "captures": 0},
    ]
    results = summarize_evaluation_rows(rows)
    assert len(results) == 2
    assert results[0]["capture_rate"] == 1.0
    assert results[1]["capture_rate"] == 0.0
    assert "reward_diagnostics" in results[0]
    assert results[0]["reward_diagnostics"] == {}


def test_reward_components_and_official_score_are_reported_separately():
    summary = summarize_evaluation_rows(
        [
            {
                "scenario": "standard",
                "opponent": "static",
                "captures": 2,
                "opponent_captures": 1,
                "base_reward": 10.0,
                "safety_reward": 3.0,
                "guidance_reward": -2.0,
                "episode_reward": 11.0,
            },
            {
                "scenario": "standard",
                "opponent": "static",
                "captures": 0,
                "opponent_captures": 1,
                "base_reward": -4.0,
                "safety_reward": 1.0,
                "guidance_reward": 2.0,
                "episode_reward": -2.0,
            },
        ]
    )[0]

    assert summary["reward_diagnostics"] == {
        "episode_reward": 4.5,
        "total_reward": 4.5,
        "base_reward": 3.0,
        "safety_reward": 2.0,
        "guidance_reward": 0.0,
    }
    assert summary["mean_reward"] == summary["mean_total_reward"] == 4.5
    assert summary["official_score"] == {
        "captures": 1.0,
        "opponent_captures": 1.0,
        "score_difference": 0.0,
    }
    assert "captures" not in summary["reward_diagnostics"]


def test_legacy_rows_without_safety_or_explicit_total_keep_legacy_aliases():
    summary = summarize_evaluation_rows(
        [
            {
                "scenario": "standard",
                "opponent": "static",
                "episode_reward": 5.0,
                "common_task_reward": 8.0,
                "guidance_reward": -3.0,
            }
        ]
    )[0]

    assert summary["mean_reward"] == 5.0
    assert summary["mean_episode_reward"] == 5.0
    assert summary["mean_total_reward"] == 5.0
    assert summary["mean_common_task_reward"] == 8.0
    assert summary["mean_guidance_reward"] == -3.0
    assert "safety_reward" not in summary["reward_diagnostics"]
    assert summary["official_score"] == {}


def test_explicit_total_reward_is_accepted_when_legacy_episode_reward_is_absent():
    summary = summarize_evaluation_rows(
        [{"scenario": "standard", "opponent": "static", "total_reward": 7.0}]
    )[0]
    assert summary["mean_reward"] == 7.0
    assert summary["mean_episode_reward"] == 7.0
    assert summary["mean_total_reward"] == 7.0


def test_metrics_reject_missing_group_fields_nonfinite_and_wrong_boolean_types():
    with pytest.raises(ValueError, match="missing group fields"):
        summarize_evaluation_rows([{"captures": 0}])
    with pytest.raises(ValueError, match="finite"):
        summarize_evaluation_rows([
            {"scenario": "standard", "opponent": "static", "guidance_reward": float("nan")}
        ])
    with pytest.raises(ValueError, match="must be boolean"):
        summarize_evaluation_rows([
            {"scenario": "standard", "opponent": "static", "ltlf_satisfied": 1}
        ])


def test_empty_input_returns_no_groups():
    assert summarize_evaluation_rows([]) == []
