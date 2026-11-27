"""Known failures, missing evidence, and fixed-plan strict aggregation."""
import copy
import math

import pytest

from external_baselines.strict_assessment import aggregate_method, classify_step
from minimal_cad.cad_validation import DEFAULT_THRESHOLDS


def saved_step(position=0):
    return {"position": position, "executed": True, "solid_valid": True,
        "output_step": "original/result.step", "execution": {"metrics": {
            "point_chamfer_norm": 0.01, "point_fscore_2pct": 0.95,
            # Transient scalars must not authorize a serialized geometry pass.
            "volume_rel_error": 0, "area_rel_error": 0,
            "kernel_metric_available": True, "kernel_symmetric_difference_rel_change": 0}}}


def measurement():
    return {"serialized_result_valid": True, "serialized_result_body_count": 1,
        "serialized_target_body_count": 1, "serialized_volume_rel_error": 0.1,
        "serialized_area_rel_error": 0.1, "kernel_metric_available": True,
        "kernel_symmetric_difference_rel_change": 0.1}


def test_only_saved_points_passing_requires_measurement():
    value = classify_step(saved_step())
    assert value["strict_success"] is None
    assert value["status"] == "needs_measurement" and value["requires_measurement"]
    assert value["checks"]["volume_rel_error"] is None
    assert value["checks"]["kernel_metric_available"] is None
    assert not value["failure_checks"]


@pytest.mark.parametrize("field", ["point_chamfer_norm", "point_fscore_2pct"])
def test_missing_point_metric_remains_unknown_even_after_booleans(field):
    step = saved_step()
    del step["execution"]["metrics"][field]
    for measured in (None, measurement()):
        value = classify_step(step, measured)
        assert value["strict_success"] is None and value["status"] == "unavailable"
        assert value["checks"][field] is None
        assert not value["requires_measurement"]


@pytest.mark.parametrize("field,value", [
    ("point_chamfer_norm", 0.051), ("point_fscore_2pct", 0.749),
    ("point_chamfer_norm", math.nan), ("point_fscore_2pct", math.inf)])
def test_known_point_failure_short_circuits_measurement(field, value):
    step = saved_step()
    step["execution"]["metrics"][field] = value
    value = classify_step(step)
    assert value["strict_success"] is False and value["status"] == "fail"
    assert field in value["failure_checks"] and not value["requires_measurement"]


@pytest.mark.parametrize("field", ["executed", "solid_valid", "output_step"])
def test_execution_failure_is_known_without_quality_measurements(field):
    step = saved_step()
    step[field] = None if field == "output_step" else False
    step["execution"]["metrics"] = {}
    result = classify_step(step)
    assert result["strict_success"] is False and field in result["failure_checks"]
    assert not result["requires_measurement"]


def test_inclusive_historical_boundaries_pass_and_inputs_are_unchanged():
    step, measured = saved_step(), measurement()
    step["execution"]["metrics"].update(point_chamfer_norm=0.05, point_fscore_2pct=0.75)
    measured.update(serialized_volume_rel_error=0.25, serialized_area_rel_error=0.25,
                    kernel_symmetric_difference_rel_change=0.35)
    original_step, original_measured = copy.deepcopy(step), copy.deepcopy(measured)
    result = classify_step(step, measured)
    assert result["strict_success"] is True and result["status"] == "pass"
    assert all(value is True for value in result["checks"].values())
    assert result["thresholds"] == DEFAULT_THRESHOLDS
    assert step == original_step and measured == original_measured


@pytest.mark.parametrize("change,failure", [
    ({"serialized_result_valid": False}, "serialized_result_valid"),
    ({"serialized_result_body_count": 0}, "serialized_result_valid"),
    ({"serialized_result_body_count": 2}, "body_count_match"),
    ({"serialized_volume_rel_error": 0.251}, "volume_rel_error"),
    ({"serialized_area_rel_error": 0.251}, "area_rel_error"),
    ({"kernel_symmetric_difference_rel_change": 0.351}, "kernel_symmetric_difference_rel_change"),
])
def test_reimported_geometry_and_isolated_kernel_decide(change, failure):
    measured = {**measurement(), **change}
    value = classify_step(saved_step(), measured)
    assert value["strict_success"] is False and failure in value["failure_checks"]


def test_unavailable_kernel_cannot_use_unverified_scalar_but_other_failure_decides():
    measured = {**measurement(), "kernel_metric_available": False,
                "kernel_symmetric_difference_rel_change": 0}
    result = classify_step(saved_step(), measured)
    assert result["strict_success"] is None and result["status"] == "unavailable"
    assert result["checks"]["kernel_symmetric_difference_rel_change"] is None
    measured["serialized_area_rel_error"] = 0.5
    assert classify_step(saved_step(), measured)["strict_success"] is False


def test_internal_ext_and_observation_cloud_metrics_do_not_replace_outer_points():
    step = saved_step()
    step["execution"]["metrics"] = {}
    step["execution"]["internal_steps"] = [{"metrics": saved_step()["execution"]["metrics"]}]
    step.update(point_chamfer_norm=0, point_fscore_2pct=1)
    result = classify_step(step, measurement())
    assert result["strict_success"] is None
    assert result["checks"]["point_chamfer_norm"] is None


def report_with_two_three_step_trajectories():
    return {"plan": [{"trajectory_id": name, "view_id": 0, "declared_steps": 3,
                      "planned_steps": 3} for name in ("a", "b")],
        "trajectories": [{"trajectory_id": name, "view_id": 0,
                           "steps": [saved_step(i) for i in range(3)]} for name in ("a", "b")]}


def test_unknown_step_and_trajectory_rates_are_bounded_without_reduced_denominators():
    report = report_with_two_three_step_trajectories()
    assessments = {(name, 0, i): classify_step(saved_step(i), measurement())
                   for name in ("a", "b") for i in range(3)}
    assessments[("b", 0, 1)] = classify_step(saved_step(1), {})
    result = aggregate_method(report, assessments)
    assert result["planned_trajectory_instances"] == 2 and result["planned_steps"] == 6
    assert result["strict_steps"] == 5 and result["strict_unknown_steps"] == 1
    assert result["strict_step_rate"] is None and result["strict_rate"] is None
    assert result["strict_step_rate_lower_bound"] == 5 / 6
    assert result["strict_step_rate_upper_bound"] == 1
    assert result["strict_trajectory_rate_lower_bound"] == 0.5
    assert result["strict_trajectory_rate_upper_bound"] == 1
    assert [row["strict_completed"] for row in result["trajectories"]] == [True, None]


def test_complete_trajectory_requires_every_step_not_just_final_match():
    report = report_with_two_three_step_trajectories()
    assessments = {(name, 0, i): {"strict_success": True} for name in ("a", "b") for i in range(3)}
    assessments[("a", 0, 0)] = {"strict_success": False}
    result = aggregate_method(report, assessments)
    assert result["strict_trajectory_instances"] == 1 and result["strict_rate"] == 0.5


def test_early_stop_suffixes_and_missing_trajectory_remain_known_failures():
    report = report_with_two_three_step_trajectories()
    report["trajectories"] = report["trajectories"][:1]
    report["trajectories"][0]["steps"] = report["trajectories"][0]["steps"][:1]
    result = aggregate_method(report, {("a", 0, 0): {"strict_success": True}})
    assert result["planned_steps"] == 6 and result["attempted_steps"] == 1
    assert result["strict_steps"] == 1 and result["strict_failed_steps"] == 5
    assert result["unattempted_steps"] == 5 and result["strict_step_rate"] == 1 / 6
    assert result["strict_rate"] == 0 and result["strict_trajectory_instances_failed"] == 2


def test_known_failed_trajectory_can_have_unknown_step_without_unknown_trajectory_rate():
    report = report_with_two_three_step_trajectories()
    assessments = {(name, 0, i): {"strict_success": False} for name in ("a", "b") for i in range(3)}
    assessments[("a", 0, 1)] = {"strict_success": None}
    result = aggregate_method(report, assessments)
    assert result["strict_step_rate"] is None
    assert result["strict_rate"] == 0


def test_assessment_cannot_override_original_execution_failure():
    report = report_with_two_three_step_trajectories()
    report["trajectories"][0]["steps"][0]["solid_valid"] = False
    assessments = {(name, 0, i): {"strict_success": True} for name in ("a", "b") for i in range(3)}
    result = aggregate_method(report, assessments)
    assert result["strict_steps"] == 5 and result["strict_trajectory_instances"] == 1
    assert result["failure_checks"]["solid_valid"] == 1


def test_full_720_1877_plan_keeps_denominator_after_first_step_failures():
    report = {"plan": [], "trajectories": []}
    for index in range(720):
        length = 3 if index < 437 else 2
        identity = f"trajectory_{index}"
        report["plan"].append({"trajectory_id": identity, "declared_steps": length, "planned_steps": length})
        report["trajectories"].append({"trajectory_id": identity,
            "steps": [{"position": 0, "executed": False, "solid_valid": False}]})
    result = aggregate_method(report, {})
    assert result["planned_trajectory_instances"] == 720 and result["planned_steps"] == 1877
    assert result["attempted_steps"] == 720 and result["unattempted_steps"] == 1157
    assert result["strict_failed_steps"] == 1877 and result["strict_step_rate"] == 0
    assert result["strict_rate"] == 0 and result["strict_trajectory_instances_failed"] == 720


def test_truncated_plan_and_duplicate_positions_are_rejected():
    report = report_with_two_three_step_trajectories()
    report["plan"][0]["planned_steps"] = 2
    with pytest.raises(ValueError, match="truncated"):
        aggregate_method(report, {})
    report = report_with_two_three_step_trajectories()
    report["trajectories"][0]["steps"].append(saved_step(0))
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_method(report, {})
