import pytest

from tools.audit_gt_oracle import aggregate, selected_gt_trajectories


def _row(trajectory_id, position, *, dagger=False):
    metadata = {"trajectory_id": trajectory_id, "trajectory_position": position}
    if dagger:
        metadata["dagger"] = {"iteration": 1}
    return {"metadata": metadata}


def test_selected_gt_trajectories_excludes_dagger_rows():
    cache = {"train": [
        _row("t0", 0), _row("t0", 1), _row("t0", 2),
        _row("t0", 1, dagger=True),
    ]}

    result = selected_gt_trajectories(cache, expected_steps=3)

    assert len(result) == 1
    assert [index for index, _ in result[0][1]] == [0, 1, 2]


def test_selected_gt_trajectories_rejects_incomplete_sequence():
    cache = {"train": [_row("t0", 0), _row("t0", 2)]}

    with pytest.raises(ValueError, match="expected positions"):
        selected_gt_trajectories(cache, expected_steps=3)


def test_selected_gt_trajectories_accepts_mixed_complete_lengths():
    cache = {"train": [
        _row("two", 0), _row("two", 1),
        _row("three", 0), _row("three", 1), _row("three", 2),
    ]}

    selected = selected_gt_trajectories(cache, expected_steps=0)

    assert [(trajectory_id, len(rows)) for trajectory_id, rows in selected] == [
        ("three", 3), ("two", 2),
    ]


def test_aggregate_separates_execution_and_quality_failures():
    records = [
        {"trajectory_id": "t0", "position": 0, "operation": "Cut",
         "compiled": True, "executed": False, "solid_valid": False,
         "strict_success": False, "failure_stage": "kernel_execution",
         "failure_reason": "cut_has_no_target_body", "quality_rejections": []},
        {"trajectory_id": "t0", "position": 1, "operation": "Cut",
         "compiled": True, "executed": True, "solid_valid": True,
         "strict_success": False, "failure_stage": "quality_metrics",
         "failure_reason": "quality:point_fscore_2pct",
         "quality_rejections": ["point_fscore_2pct"]},
        {"trajectory_id": "t0", "position": 2, "operation": "Join",
         "compiled": True, "executed": True, "solid_valid": True,
         "strict_success": True, "failure_stage": None,
         "failure_reason": "none", "quality_rejections": []},
    ]

    result = aggregate(records, expected_steps=3)

    assert result["compiled"] == 3
    assert result["executed"] == 2
    assert result["strict_success"] == 1
    assert result["fully_executable_trajectories"] == 0
    assert result["fully_strict_trajectories"] == 0
    assert result["failure_reason_counts"]["cut_has_no_target_body"] == 1
    assert result["quality_rejection_counts"]["point_fscore_2pct"] == 1


def test_aggregate_mixed_lengths_requires_each_complete_group():
    records = [
        {"trajectory_id": trajectory_id, "position": position, "operation": "Cut",
         "compiled": True, "executed": True, "solid_valid": True,
         "strict_success": True, "failure_stage": None,
         "failure_reason": "none", "quality_rejections": []}
        for trajectory_id, length in (("two", 2), ("three", 3))
        for position in range(length)
    ]

    result = aggregate(records, expected_steps=0)

    assert result["fully_strict_trajectories"] == 2
    assert result["trajectory_length_histogram"] == {"2": 1, "3": 1}
