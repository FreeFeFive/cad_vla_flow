"""Deterministic panels and explicit denominators for an observation audit.

This module only handles compact JSON records. It does not load model weights,
training tensors, or geometry, and support indices are never compared here.
"""
from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter
from collections.abc import Mapping


_ANCHORS = ("train_00001", "train_00006", "train_00000", "train_00077")
_STRATA = tuple(
    f"{first}_{second}"
    for first in ("S1strict", "S1nonstrict")
    for second in ("S2strict", "S2qualityfail", "S2execfail", "S2unmapped")
)
_COMPACT_KEYS = (
    "trajectory_id", "trajectory_number", "position", "split", "row",
    "canonical_step_index", "sample_id", "source_sample_id", "observation_source",
    "current_step", "target_step", "metric_target_available", "metric_target_error",
    "metrics", "task_metrics", "predicted_operation", "gt_operation", "operation_correct",
    "inference_completed", "compiled", "executed", "solid_valid", "strict_success",
    "error", "case_path", "language_text",
)
_DISCRETE_KEYS = (
    "operation", "pointer", "extent", "direction", "topology",
    "profile_codes_with_topology", "profile_codes_slot_exact", "distance_code",
    "feature_skeleton", "skeleton", "whole_action_discrete", "profile_count",
    "loop_count", "curve_count", "curve_type", "loop_is_outer", "curve_normal_sign",
)
_KERNEL_CHECKS = {"kernel_metric_available", "kernel_symmetric_difference_rel_change"}


def _metrics(record: Mapping) -> Mapping | None:
    for key in ("metrics", "task_metrics"):
        value = record.get(key)
        if isinstance(value, Mapping) and value:
            return value
    return None


def _compact(record: Mapping) -> dict:
    result = {key: copy.deepcopy(record[key]) for key in _COMPACT_KEYS if key in record}
    cad = record.get("cad")
    if isinstance(cad, Mapping):
        result["cad"] = {key: copy.deepcopy(cad[key]) for key in (
            "stage", "failure_stage", "quality_rejections", "quality", "error",
        ) if key in cad}
    else:
        result["cad"] = None
    return result


def _stratum(first: Mapping, second: Mapping) -> str:
    prefix = "S1strict" if first.get("strict_success") is True else "S1nonstrict"
    if second.get("strict_success") is True:
        suffix = "S2strict"
    elif second.get("metric_target_available") is False or _metrics(second) is None:
        suffix = "S2unmapped"
    elif second.get("solid_valid") is not True:
        suffix = "S2execfail"
    else:
        suffix = "S2qualityfail"
    return f"{prefix}_{suffix}"


def select_panel(summary: Mapping, limit: int) -> list[dict]:
    """Pick up to 32 trajectories with a first-step solid and a second record.

    Four diagnostic anchors precede balanced rounds across the eight strata.
    A stable hash orders each stratum, avoiding dependence on JSON row order or
    a preference for the earliest dataset rows. Exhausted strata are skipped.
    First-step failures remain outside this paired panel and must be counted
    separately by the caller; they are never substituted with GT observations.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 32:
        raise ValueError("limit must be an integer from 1 to 32")
    grouped: dict[str, dict[int, Mapping]] = {}
    for row in summary.get("steps", []):
        position = row.get("position")
        trajectory = row.get("trajectory_id")
        if position not in (0, 1) or not isinstance(trajectory, str):
            continue
        positions = grouped.setdefault(trajectory, {})
        if position in positions:
            raise ValueError(f"duplicate position {position} for {trajectory}")
        positions[position] = row
    available = {}
    for trajectory, positions in grouped.items():
        first, second = positions.get(0), positions.get(1)
        if first is None or second is None or first.get("solid_valid") is not True:
            continue
        available[trajectory] = {
            "trajectory_id": trajectory, "stratum": _stratum(first, second),
            "first": _compact(first), "second": _compact(second),
        }
    selected = [available[key] for key in _ANCHORS if key in available][:limit]
    selected_ids = {row["trajectory_id"] for row in selected}
    counts = Counter(row["stratum"] for row in selected)
    pools = {stratum: [] for stratum in _STRATA}
    for trajectory in sorted(available, key=lambda key: (
            hashlib.sha256(f"threeway.v1:{key}".encode()).hexdigest(), key)):
        if trajectory not in selected_ids:
            row = available[trajectory]
            pools[row["stratum"]].append(row)
    while len(selected) < limit:
        remaining = [stratum for stratum in _STRATA if pools[stratum]]
        if not remaining:
            break
        stratum = min(remaining, key=lambda key: counts[key])
        selected.append(pools[stratum].pop(0))
        counts[stratum] += 1
    return selected


def practical_success(record: Mapping) -> bool:
    """Retain CAD quality checks except the two kernel-difference checks."""
    if record.get("executed") is not True or record.get("solid_valid") is not True:
        return False
    cad = record.get("cad")
    quality = cad.get("quality") if isinstance(cad, Mapping) else None
    checks = quality.get("checks") if isinstance(quality, Mapping) else None
    if not isinstance(checks, Mapping):
        return False
    retained = [value for key, value in checks.items() if key not in _KERNEL_CHECKS]
    return bool(retained) and all(value is True for value in retained)


def _rate(values: list[bool | None], attempted: int) -> dict:
    comparable = [value for value in values if isinstance(value, bool)]
    correct = sum(value is True for value in comparable)
    return {
        "correct": correct, "denominator": len(comparable),
        "accuracy": correct / len(comparable) if comparable else None,
        "attempted": attempted,
        "accuracy_over_attempted": correct / attempted if attempted else None,
    }


def _discrete(record: Mapping) -> dict:
    metrics = _metrics(record) or {}
    value = metrics.get("discrete")
    result = dict(value) if isinstance(value, Mapping) else {}
    # Operation labels remain comparable even when the support cannot be remapped.
    if isinstance(record.get("operation_correct"), bool):
        result["operation"] = record["operation_correct"]
    return result


def _finite_error(value) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= 0)


def _parameters(record: Mapping, threshold: float) -> dict[str, bool | None]:
    metrics = _metrics(record) or {}
    discrete = _discrete(record)
    physical = metrics.get("physical") or {}
    tolerance = metrics.get("tolerance") or {}
    same_frame = tolerance.get("same_support_frame") is True
    profile_error = physical.get("profile_final_max_error_mm")
    distance_error = physical.get("distance_final_error_mm")
    profile = (profile_error <= threshold if same_frame and discrete.get("topology") is True
               and _finite_error(profile_error) else None)
    distance = (distance_error <= threshold if same_frame
                and discrete.get("extent") is True and discrete.get("direction") is True
                and _finite_error(distance_error) else None)
    joint = (profile and distance if profile is not None and distance is not None
             and discrete.get("operation") is True else None)
    return {"profile": profile, "distance": distance, "joint": joint}


def summarize(records: list[dict]) -> dict:
    """Report conditional accuracy and success over every attempted arm row.

    Unknown or geometrically incomparable actions are retained in ``attempted``
    and the unavailable list. Their absent values are never credited as correct.
    Parameter rates use maximum active-coordinate error, with matching frame and
    topology for profiles, frame/extent/direction for distance, and operation as
    an additional joint gate. These action checks are independent of CAD success.
    """
    unknown = {record.get("arm") for record in records} - {"A", "B", "C"}
    if unknown:
        raise ValueError("each record must have arm A, B, or C")
    result = {}
    for arm in ("A", "B", "C"):
        subset = [record for record in records if record["arm"] == arm]
        attempted = len(subset)
        comparable = sum(_metrics(row) is not None for row in subset)
        stats = {
            "attempted": attempted, "metrics_comparable": comparable,
            "metrics_unavailable": attempted - comparable,
            "executed": sum(row.get("executed") is True for row in subset),
            "solid_valid": sum(row.get("solid_valid") is True for row in subset),
            "strict": sum(row.get("strict_success") is True for row in subset),
            "practical": sum(practical_success(row) for row in subset),
        }
        for key in ("executed", "solid_valid", "strict", "practical"):
            stats[key + "_rate"] = stats[key] / attempted if attempted else None
        decisions = [_discrete(row) for row in subset]
        names = sorted(set(_DISCRETE_KEYS).union(*(row.keys() for row in decisions)))
        stats["discrete"] = {
            name: _rate([row.get(name) for row in decisions], attempted) for name in names
        }
        tolerances = [(_metrics(row) or {}).get("tolerance") or {} for row in subset]
        tolerance_names = sorted(set().union(*(row.keys() for row in tolerances)))
        stats["tolerance"] = {
            name: _rate([row.get(name) for row in tolerances], attempted)
            for name in tolerance_names if name != "same_support_frame"
        }
        same_frame = [row.get("same_support_frame") for row in tolerances]
        stats["same_support_frame"] = {
            "true": sum(value is True for value in same_frame),
            "false": sum(value is False for value in same_frame),
            "unavailable": sum(not isinstance(value, bool) for value in same_frame),
        }
        stats["parameters"] = {}
        for threshold in (0.5, 1.0, 2.0, 3.0):
            values = [_parameters(row, threshold) for row in subset]
            stats["parameters"][str(threshold)] = {
                name: _rate([row[name] for row in values], attempted)
                for name in ("profile", "distance", "joint")
            }
        stats["incomparable"] = [
            {"trajectory_id": row.get("trajectory_id"),
             "reason": row.get("metric_target_error") or row.get("error")}
            for row in subset if _metrics(row) is None
        ]
        stats["errors"] = [
            {"trajectory_id": row.get("trajectory_id"), "error": row["error"]}
            for row in subset if row.get("error")
        ]
        result[arm] = stats
    return {"by_arm": result}
