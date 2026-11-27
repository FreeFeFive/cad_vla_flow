"""CPU checks for geometric gaps and the audit's subset denominators."""

import copy

import numpy as np
import pytest

from tools.audit_rollout_pointcloud_gap import (
    directional_metrics,
    load_surface,
    pointcloud_metrics,
    summarize,
    tag_previous_strict,
)


def test_gt_surface_rejects_immediate_next_target_as_current(tmp_path):
    current_step = tmp_path / "recorded_current.step"
    target_step = tmp_path / "recorded_next_target.step"
    path = tmp_path / "target_cloud.npz"
    points = np.array([[0., 0., 0.], [1., 2., 3.]])
    np.savez(path, points=points, step_path=str(target_step))

    with pytest.raises(ValueError, match="STEP provenance mismatch"):
        load_surface(path, str(current_step))
    assert np.array_equal(load_surface(path, str(target_step)), points)


def test_surface_without_step_provenance_is_unavailable(tmp_path):
    path = tmp_path / "unidentified_cloud.npz"
    np.savez(path, points=np.zeros((3, 3)))

    with pytest.raises(ValueError, match="no STEP provenance"):
        load_surface(path, str(tmp_path / "current.step"))


def _points(xs):
    return np.column_stack((xs, np.zeros(len(xs)), np.zeros(len(xs))))


def test_permuted_identical_clouds_have_zero_gap_and_unit_fscores():
    left = np.array([[0.0, 0.0, 0.0], [2.0, -3.0, 1.0], [-4.0, 0.5, 8.0]])
    right = left[[2, 0, 1]]

    result = pointcloud_metrics(left, right, scale_mm=10.0)

    for metric in (
        "chamfer_mm", "chamfer_normalized", "p95_mm", "p95_normalized",
        "left_to_right_mean_mm", "right_to_left_mean_mm",
    ):
        assert result[metric] == pytest.approx(0.0)
    for metric in ("fscore_0p5mm", "fscore_1mm", "fscore_2pct"):
        assert result[metric] == pytest.approx(1.0)
    assert directional_metrics(left, right, scale_mm=10.0) == pytest.approx(
        {"mean_mm": 0.0, "mean_normalized": 0.0,
         "p95_mm": 0.0, "p95_normalized": 0.0}
    )


def test_constant_translation_uses_unsquared_euclidean_millimeters():
    left = _points([0.0, 10.0])
    right = left + np.array([0.0, 3.0, 4.0])

    result = pointcloud_metrics(left, right, scale_mm=100.0)
    directional = directional_metrics(left, right, scale_mm=100.0)

    assert result["chamfer_mm"] == pytest.approx(5.0)
    assert result["chamfer_normalized"] == pytest.approx(0.05)
    assert result["p95_mm"] == pytest.approx(5.0)
    assert result["p95_normalized"] == pytest.approx(0.05)
    assert result["left_to_right_mean_mm"] == pytest.approx(5.0)
    assert result["right_to_left_mean_mm"] == pytest.approx(5.0)
    assert directional == pytest.approx(
        {"mean_mm": 5.0, "mean_normalized": 0.05,
         "p95_mm": 5.0, "p95_normalized": 0.05}
    )
    assert result["fscore_0p5mm"] == 0.0
    assert result["fscore_1mm"] == 0.0
    assert result["fscore_2pct"] == 0.0


def test_chamfer_balances_directions_and_p95_pools_neighbor_distances():
    left, right = _points([0.0, 10.0]), _points([0.0])

    result = pointcloud_metrics(left, right, scale_mm=10.0)
    forward = directional_metrics(left, right, scale_mm=10.0)
    reverse = directional_metrics(right, left, scale_mm=10.0)

    # The directional distances are [0, 10] and [0].  Each direction has
    # equal weight in Chamfer; the p95 uses all three distances together.
    assert forward == pytest.approx(
        {"mean_mm": 5.0, "mean_normalized": 0.5,
         "p95_mm": 9.5, "p95_normalized": 0.95}
    )
    assert reverse == pytest.approx(
        {"mean_mm": 0.0, "mean_normalized": 0.0,
         "p95_mm": 0.0, "p95_normalized": 0.0}
    )
    assert result["chamfer_mm"] == pytest.approx(2.5)
    assert result["chamfer_normalized"] == pytest.approx(0.25)
    assert result["p95_mm"] == pytest.approx(9.0)
    assert result["p95_normalized"] == pytest.approx(0.9)
    assert result["left_to_right_mean_mm"] == pytest.approx(5.0)
    assert result["right_to_left_mean_mm"] == pytest.approx(0.0)

    swapped = pointcloud_metrics(right, left, scale_mm=10.0)
    for metric in (
        "chamfer_mm", "chamfer_normalized", "p95_mm", "p95_normalized",
        "fscore_0p5mm", "fscore_1mm", "fscore_2pct",
    ):
        assert swapped[metric] == pytest.approx(result[metric])
    assert swapped["left_to_right_mean_mm"] == result["right_to_left_mean_mm"]
    assert swapped["right_to_left_mean_mm"] == result["left_to_right_mean_mm"]


def test_normalization_changes_with_scale_but_physical_gap_does_not():
    left, right = _points([0.0]), _points([0.2])

    small = pointcloud_metrics(left, right, scale_mm=5.0)
    large = pointcloud_metrics(left, right, scale_mm=20.0)

    assert small["chamfer_mm"] == large["chamfer_mm"] == pytest.approx(0.2)
    assert small["p95_mm"] == large["p95_mm"] == pytest.approx(0.2)
    assert small["chamfer_normalized"] == pytest.approx(0.04)
    assert large["chamfer_normalized"] == pytest.approx(0.01)
    assert small["p95_normalized"] == pytest.approx(0.04)
    assert large["p95_normalized"] == pytest.approx(0.01)
    assert small["fscore_2pct"] == 0.0
    assert large["fscore_2pct"] == 1.0
    assert small["fscore_0p5mm"] == large["fscore_0p5mm"] == 1.0

    scaled = directional_metrics(left * 4.0, right * 4.0, scale_mm=20.0)
    original = directional_metrics(left, right, scale_mm=5.0)
    assert scaled["mean_mm"] == pytest.approx(4.0 * original["mean_mm"])
    assert scaled["p95_mm"] == pytest.approx(4.0 * original["p95_mm"])
    assert scaled["mean_normalized"] == pytest.approx(original["mean_normalized"])
    assert scaled["p95_normalized"] == pytest.approx(original["p95_normalized"])


def test_fscores_use_harmonic_mean_of_directional_coverage_fractions():
    left = _points([0.0, 10.0, 20.0, 30.0])
    right = _points([0.25, 10.75])

    result = pointcloud_metrics(left, right, scale_mm=50.0)

    # At 0.5 mm precision=1/4 and recall=1/2.  At 1 mm (also 2% of
    # this scale), precision=1/2 and recall=1.
    assert result["fscore_0p5mm"] == pytest.approx(1.0 / 3.0)
    assert result["fscore_1mm"] == pytest.approx(2.0 / 3.0)
    assert result["fscore_2pct"] == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize(
    ("distance_mm", "scale_mm", "metric"),
    [(0.5, 10.0, "fscore_0p5mm"),
     (1.0, 10.0, "fscore_1mm"),
     (0.5, 25.0, "fscore_2pct")],
)
def test_fscore_threshold_includes_points_on_boundary(distance_mm, scale_mm, metric):
    result = pointcloud_metrics(_points([0.0]), _points([distance_mm]), scale_mm)

    assert result[metric] == 1.0


@pytest.mark.parametrize("metric_fn", [pointcloud_metrics, directional_metrics])
@pytest.mark.parametrize("invalid_side", ["left", "right"])
@pytest.mark.parametrize(
    "invalid_cloud",
    [np.empty((0, 3)), np.array([1.0, 2.0, 3.0]), np.zeros((2, 2)),
     np.zeros((2, 4)), np.zeros((1, 1, 3)),
     np.array([[float("nan"), 0.0, 0.0]]),
     np.array([[0.0, float("inf"), 0.0]]),
     np.array([[0.0, 0.0, -float("inf")]])],
)
def test_metrics_reject_invalid_clouds(metric_fn, invalid_side, invalid_cloud):
    valid = _points([0.0, 1.0])
    left, right = ((invalid_cloud, valid) if invalid_side == "left"
                   else (valid, invalid_cloud))

    with pytest.raises(ValueError):
        metric_fn(left, right, scale_mm=10.0)


@pytest.mark.parametrize("metric_fn", [pointcloud_metrics, directional_metrics])
@pytest.mark.parametrize("scale_mm", [0.0, -1.0, float("nan"), float("inf")])
def test_metrics_reject_nonpositive_or_nonfinite_scale(metric_fn, scale_mm):
    with pytest.raises(ValueError):
        metric_fn(_points([0.0]), _points([0.0]), scale_mm=scale_mm)


def _step(trajectory_id, view_id, position, strict_success):
    return {"trajectory_id": trajectory_id, "view_id": view_id,
            "position": position, "strict_success": strict_success,
            "metadata": {"preserved": True}}


def test_previous_strict_uses_exact_predecessor_in_same_trajectory_and_view():
    steps = [
        _step("a", 0, 2, True),
        _step("a", 0, 0, True),
        _step("a", 1, 1, True),
        _step("b", 0, 1, False),
        _step("a", 0, 1, False),
        _step("a", 1, 0, False),
        _step("b", 0, 0, True),
        _step("missing", 0, 2, True),
    ]
    original = copy.deepcopy(steps)

    tagged = tag_previous_strict(steps)

    assert [step["previous_strict_success"] for step in tagged] == [
        False, None, False, True, True, None, None, None,
    ]
    assert [step["strict_success"] for step in tagged] == [
        step["strict_success"] for step in original
    ]
    assert [(s["trajectory_id"], s["view_id"], s["position"]) for s in tagged] == [
        (s["trajectory_id"], s["view_id"], s["position"]) for s in original
    ]
    assert steps == original
    assert tagged is not steps
    assert all(tag is not source for tag, source in zip(tagged, steps))
    assert all(tag["metadata"] == source["metadata"] for tag, source in zip(tagged, steps))


def test_previous_strict_marks_invalid_flags_and_missing_predecessor_as_unknown():
    steps = [
        _step("a", 0, 0, 1),
        _step("a", 0, 1, True),
        _step("b", 0, 0, "true"),
        _step("b", 0, 1, True),
        _step("c", 0, 0, None),
        _step("c", 0, 1, True),
        _step("gap", 0, 0, True),
        _step("gap", 0, 2, False),
    ]

    tagged = tag_previous_strict(steps)

    assert [step["previous_strict_success"] for step in tagged] == [
        None, None, None, None, None, None, None, None,
    ]


def _record(position, strict_success, previous_strict_success, *, value=None,
            sparse_value=None, error_code=None):
    record = {"position": position, "strict_success": strict_success,
              "previous_strict_success": previous_strict_success,
              "status": "ERROR" if error_code else "OK", "metrics": {}}
    if value is not None:
        record["metrics"]["dense"] = {"chamfer_mm": value}
    if sparse_value is not None:
        record["metrics"]["sparse"] = {"chamfer_mm": sparse_value}
    if error_code:
        record["error_code"] = error_code
    return record


def test_summary_keeps_error_denominators_and_metric_specific_counts():
    records = [
        _record(0, False, None, value=1.0, sparse_value=10.0),
        _record(1, True, False, value=3.0),
        _record(2, False, True, error_code="prediction_cloud_missing"),
        _record(0, True, None, value=9.0),
        _record(1, False, True, value=7.0, sparse_value=20.0),
        _record(2, False, False, error_code="scale_missing"),
    ]

    result = summarize(records)

    all_rows = result["all"]
    assert (all_rows["total"], all_rows["available"], all_rows["missing"]) == (6, 4, 2)
    assert all_rows["missing_by_reason"] == {
        "prediction_cloud_missing": 1, "scale_missing": 1,
    }
    assert all_rows["metrics"]["dense.chamfer_mm"] == pytest.approx(
        {"count": 4, "mean": 5.0, "median": 5.0, "p95": 8.7}
    )
    assert all_rows["metrics"]["sparse.chamfer_mm"] == pytest.approx(
        {"count": 2, "mean": 15.0, "median": 15.0, "p95": 19.5}
    )

    first, middle = result["first"], result["middle"]
    assert (first["total"], first["available"], first["missing"]) == (2, 2, 0)
    assert first["metrics"]["dense.chamfer_mm"]["mean"] == pytest.approx(5.0)
    assert (middle["total"], middle["available"], middle["missing"]) == (4, 2, 2)
    assert middle["metrics"]["dense.chamfer_mm"]["mean"] == pytest.approx(5.0)

    previous_strict = result["previous_strict_success"]
    assert (previous_strict["total"], previous_strict["available"],
            previous_strict["missing"]) == (2, 1, 1)
    assert previous_strict["metrics"]["dense.chamfer_mm"]["mean"] == pytest.approx(7.0)
    assert previous_strict["missing_by_reason"] == {"prediction_cloud_missing": 1}

    by_position = result["by_position"]
    assert set(by_position) == {"0", "1", "2"}
    assert by_position["0"]["total"] == 2
    assert by_position["1"]["metrics"]["dense.chamfer_mm"]["count"] == 2
    assert (by_position["2"]["total"], by_position["2"]["available"],
            by_position["2"]["missing"]) == (2, 0, 2)
    assert by_position["2"]["metrics"] == {}

    by_strict = result["by_strict"]
    assert (by_strict["true"]["total"], by_strict["true"]["available"],
            by_strict["true"]["missing"]) == (2, 2, 0)
    assert by_strict["true"]["metrics"]["dense.chamfer_mm"]["mean"] == pytest.approx(6.0)
    assert (by_strict["false"]["total"], by_strict["false"]["available"],
            by_strict["false"]["missing"]) == (4, 2, 2)
    assert by_strict["false"]["metrics"]["dense.chamfer_mm"]["mean"] == pytest.approx(4.0)


def test_summary_empty_input_preserves_zero_denominators():
    result = summarize([])

    for name in ("all", "first", "middle", "previous_strict_success"):
        assert result[name]["total"] == 0
        assert result[name]["available"] == 0
        assert result[name]["missing"] == 0
        assert result[name]["metrics"] == {}
        assert result[name]["missing_by_reason"] == {}
    assert result["by_position"] == {}
