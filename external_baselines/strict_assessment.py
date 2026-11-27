"""Supplement saved native rollouts with the historical Ours CAD predicate.

Point metrics retain the saved renderer's transient Boolean measurements.
Volume, area, solid validity, and body counts require an independent reread of
the emitted STEP; the kernel metric must come from isolated Boolean checking.
Missing measurements remain unknown. No prediction, rollout, or GT is changed.
"""
from __future__ import annotations

from collections import Counter
import math
from typing import Any, Mapping

from minimal_cad.cad_validation import DEFAULT_THRESHOLDS


StepKey = tuple[str, int, int]


def _flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _number_check(value: Any, low: float, high: float) -> bool | None:
    if value is None:
        return None
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and low <= value <= high)


def _count(value: Any) -> int | None:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value < 0 or value != int(value)):
        return None
    return int(value)


def _and(values) -> bool | None:
    values = list(values)
    if any(value is False for value in values):
        return False
    return True if all(value is True for value in values) else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def classify_step(step: Mapping[str, Any], measured: Mapping[str, Any] | None = None,
                  thresholds: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Classify one outer edit, retaining unknown metrics as tri-state checks.

    ``measured`` uses the existing serialized_result_* / serialized_target_*
    names and isolated kernel_metric_available / kernel_symmetric_difference_*
    names. Point metrics always come from the original outer execution receipt,
    never an intermediate EXT or a new observation-cloud diagnostic.
    """
    bounds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    execution = _mapping(step.get("execution"))
    saved = _mapping(execution.get("metrics", step.get("metrics")))
    measured_metrics = _mapping(measured)
    executed = _flag(step.get("executed", execution.get("executed")))
    solid_valid = _flag(step.get("solid_valid", execution.get("solid_valid")))
    output = step.get("output_step", execution.get("output_step"))
    checks: dict[str, bool | None] = {
        "executed": executed,
        "solid_valid": solid_valid,
        "output_step": bool(output),
        "point_chamfer_norm": _number_check(saved.get("point_chamfer_norm"), 0,
                                             bounds["max_point_chamfer_norm"]),
        "point_fscore_2pct": _number_check(saved.get("point_fscore_2pct"),
                                            bounds["min_point_fscore_2pct"], 1),
    }
    result_count = measured_metrics.get("serialized_result_body_count")
    target_count = measured_metrics.get("serialized_target_body_count")
    parsed_result_count, parsed_target_count = _count(result_count), _count(target_count)
    positive_body = (None if result_count is None else
                     parsed_result_count is not None and parsed_result_count > 0)
    checks["serialized_result_valid"] = _and((
        _flag(measured_metrics.get("serialized_result_valid")), positive_body))
    for metric, serialized_name, bound in (
        ("volume_rel_error", "serialized_volume_rel_error", "max_volume_rel_error"),
        ("area_rel_error", "serialized_area_rel_error", "max_area_rel_error"),
    ):
        # The fallback is for measurement workers using promoted public names;
        # saved transient volume/area are intentionally never read here.
        value = measured_metrics.get(serialized_name, measured_metrics.get(metric))
        checks[metric] = _number_check(value, 0, bounds[bound])
    checks["body_count_match"] = (None if result_count is None or target_count is None else
        parsed_result_count is not None and parsed_target_count is not None
        and parsed_result_count == parsed_target_count)
    # Unavailable kernel evidence is unknown, even if an unverified raw scalar
    # happens to be present. A different known quality failure still decides.
    kernel_available = measured_metrics.get("kernel_metric_available") is True
    checks["kernel_metric_available"] = True if kernel_available else None
    checks["kernel_symmetric_difference_rel_change"] = (
        _number_check(measured_metrics.get("kernel_symmetric_difference_rel_change"),
                      0, bounds["max_kernel_symmetric_difference_rel_change"])
        if kernel_available else None)
    failures = [name for name, value in checks.items() if value is False]
    unknown = [name for name, value in checks.items() if value is None]
    needs_measurement = (not failures and measured is None
        and all(checks[name] is True for name in (
            "executed", "solid_valid", "output_step", "point_chamfer_norm", "point_fscore_2pct")))
    success = False if failures else None if unknown else True
    return {
        "strict_success": success,
        "status": ("fail" if failures else "pass" if success else
                   "needs_measurement" if needs_measurement else "unavailable"),
        "checks": checks,
        "requires_measurement": needs_measurement,
        "failure_checks": failures,
        "unknown_checks": unknown,
        "thresholds": bounds,
        "point_metric_scope": "saved_outer_renderer_transient_boolean",
        "serialized_metric_scope": "independent_output_target_current_STEP_reread",
    }


def _identity(value: Mapping[str, Any]) -> tuple[str, int]:
    return str(value["trajectory_id"]), int(value.get("view_id", 0))


def _rates(passed: int, unknown: int, denominator: int) -> dict[str, float | None]:
    lower = passed / denominator if denominator else 0.0
    upper = (passed + unknown) / denominator if denominator else 0.0
    return {"rate": None if unknown else lower, "lower_bound": lower, "upper_bound": upper}


def aggregate_method(report: Mapping[str, Any], assessments: Mapping[StepKey, Mapping[str, Any]]) -> dict[str, Any]:
    """Use the complete declared plan, including all failed early-stop suffixes.

    A trajectory passes only if every declared outer step was executed with a
    valid solid and every strict assessment passes. Missing quality evidence
    can leave an execution-complete trajectory unknown; missing rollout steps
    are known failures rather than a smaller denominator.
    """
    plans: dict[tuple[str, int], int] = {}
    for plan in report["plan"]:
        key = _identity(plan)
        planned = int(plan["planned_steps"])
        declared = int(plan.get("declared_steps", planned))
        if planned != declared:
            raise ValueError(f"truncated trajectory plan: {key}: {planned} != {declared}")
        if key in plans or planned <= 0:
            raise ValueError(f"duplicate or empty trajectory plan: {key}")
        plans[key] = planned
    trajectories = {}
    attempted_keys: set[StepKey] = set()
    for trajectory in report.get("trajectories", []):
        key = _identity(trajectory)
        if key not in plans or key in trajectories:
            raise ValueError(f"unplanned or duplicate trajectory receipt: {key}")
        steps = {}
        for step in trajectory.get("steps", []):
            position = int(step["position"])
            if position in steps or not 0 <= position < plans[key]:
                raise ValueError(f"duplicate or out-of-plan step: {key}, {position}")
            steps[position] = step
            attempted_keys.add((*key, position))
        trajectories[key] = steps
    extra_assessments = set(assessments) - attempted_keys
    if extra_assessments:
        raise ValueError(f"assessment has no original attempted step: {sorted(extra_assessments)[:3]}")

    totals = Counter()
    failure_checks = Counter()
    records = []
    for key, planned in plans.items():
        steps = trajectories.get(key, {})
        counts = Counter()
        verdicts = []
        for position in range(planned):
            step = steps.get(position)
            if step is None:
                verdict = False
                counts["unattempted"] += 1
                failure_checks["not_attempted"] += 1
            else:
                counts["attempted"] += 1
                assessment = assessments.get((*key, position))
                if assessment is None:
                    assessment = classify_step(step)
                verdict = assessment["strict_success"]
                if verdict is not True and verdict is not False and verdict is not None:
                    raise ValueError(f"strict verdict must be bool or None: {key}, {position}")
                # An injected/stale quality pass cannot promote execution failure.
                if step.get("executed") is not True or step.get("solid_valid") is not True:
                    verdict = False
                if verdict is False:
                    failures = assessment.get("failure_checks", [])
                    failure_checks.update(failures)
                    if step.get("executed") is not True and "executed" not in failures:
                        failure_checks["executed"] += 1
                    if step.get("solid_valid") is not True and "solid_valid" not in failures:
                        failure_checks["solid_valid"] += 1
            verdicts.append(verdict)
            counts["pass" if verdict is True else "fail" if verdict is False else "unknown"] += 1
        execution_completed = len(steps) == planned and all(
            step.get("executed") is True and step.get("solid_valid") is True for step in steps.values())
        strict_completed = _and(verdicts) if execution_completed else False
        totals.update(counts)
        totals["execution_completed_trajectories"] += int(execution_completed)
        totals["strict_pass_trajectories" if strict_completed is True else
               "strict_fail_trajectories" if strict_completed is False else
               "strict_unknown_trajectories"] += 1
        records.append({
            "trajectory_id": key[0], "view_id": key[1], "planned_steps": planned,
            "attempted_steps": counts["attempted"], "unattempted_steps": counts["unattempted"],
            "execution_completed": execution_completed, "strict_completed": strict_completed,
            "strict_steps": counts["pass"], "strict_failed_steps": counts["fail"],
            "strict_unknown_steps": counts["unknown"],
        })

    planned_steps, planned_trajectories = sum(plans.values()), len(plans)
    step_rates = _rates(totals["pass"], totals["unknown"], planned_steps)
    trajectory_rates = _rates(totals["strict_pass_trajectories"],
                              totals["strict_unknown_trajectories"], planned_trajectories)
    return {
        "planned_trajectory_instances": planned_trajectories, "planned_steps": planned_steps,
        "attempted_steps": totals["attempted"], "unattempted_steps": totals["unattempted"],
        "execution_completed_trajectory_instances": totals["execution_completed_trajectories"],
        "execution_completed_trajectories": totals["execution_completed_trajectories"],
        "strict_steps": totals["pass"], "strict_failed_steps": totals["fail"],
        "strict_unknown_steps": totals["unknown"],
        "strict_assessed_attempted_steps": totals["attempted"] - totals["unknown"],
        "strict_trajectory_instances": totals["strict_pass_trajectories"],
        "strict_completed_trajectories": totals["strict_pass_trajectories"],
        "strict_trajectory_instances_failed": totals["strict_fail_trajectories"],
        "strict_trajectory_instances_unknown": totals["strict_unknown_trajectories"],
        "unknown_trajectories": totals["strict_unknown_trajectories"],
        "strict_geometry_status": "partially_assessed" if totals["unknown"] else "assessed",
        "strict_step_rate": step_rates["rate"],
        "strict_step_rate_lower_bound": step_rates["lower_bound"],
        "strict_step_rate_upper_bound": step_rates["upper_bound"],
        "strict_rate": trajectory_rates["rate"],
        "strict_trajectory_rate": trajectory_rates["rate"],
        "strict_trajectory_rate_lower_bound": trajectory_rates["lower_bound"],
        "strict_trajectory_rate_upper_bound": trajectory_rates["upper_bound"],
        "failure_checks": dict(failure_checks), "trajectories": records,
    }
