#!/usr/bin/env python3
"""Summarise exhaustive single-step search coverage without hiding failures."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "cad_vla_flow.search_boundary_phase1_profile_fsq_tolerant_summary.v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument(
        "--profile-fsq-mean-abs-bin-tolerance", type=float, default=3.0
    )
    return parser.parse_args()


def finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def action(candidate: dict[str, Any]) -> dict[str, Any]:
    value = candidate.get("action_schema")
    return value if isinstance(value, dict) else {}


def distance_code(value: dict[str, Any]) -> int | None:
    direct = value.get("ordered_fsq_code")
    if direct is None:
        direct = (((value.get("parameters") or {}).get("ordered_fsq") or {}).get("code"))
    if isinstance(direct, bool) or not isinstance(direct, (int, float)):
        return None
    return int(direct)


def signed_distance(value: dict[str, Any]) -> float | None:
    direct = value.get("signed_distance_mm")
    if direct is None:
        direct = (value.get("parameters") or {}).get("signed_distance_mm")
    return finite(direct)


def operation_matches(target: dict[str, Any], predicted: dict[str, Any]) -> bool:
    return target.get("operation") == predicted.get("operation")


def pointer_matches(target: dict[str, Any], predicted: dict[str, Any]) -> bool:
    return target.get("pointer") == predicted.get("pointer")


def skeleton_matches(target: dict[str, Any], predicted: dict[str, Any]) -> bool:
    return operation_matches(target, predicted) and pointer_matches(target, predicted)


def parameter_parents_match(
    target: dict[str, Any], predicted: dict[str, Any]
) -> bool:
    return skeleton_matches(target, predicted) and all((
        target.get("extent_type") == predicted.get("extent_type"),
        target.get("direction") == predicted.get("direction"),
    ))


def discrete_action_matches(
    target: dict[str, Any], predicted: dict[str, Any]
) -> bool:
    return parameter_parents_match(target, predicted) and (
        distance_code(target) == distance_code(predicted)
    )


def body_contract(candidate: dict[str, Any]) -> tuple[bool, bool]:
    metrics = ((candidate.get("execution") or {}).get("metrics") or {})
    result = finite(metrics.get("result_body_count"))
    target = finite(metrics.get("target_body_count"))
    available = result is not None and target is not None
    return available, bool(available and int(result) == int(target))


def quality_pass(candidate: dict[str, Any]) -> bool:
    return candidate.get("next_step_quality_pass") is True


def strict_pass(candidate: dict[str, Any]) -> bool:
    return quality_pass(candidate) and body_contract(candidate)[1]


def _nonnegative_count(value: object) -> int | None:
    """Reject malformed counts instead of truncating them or treating them as zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (
        not math.isfinite(value) or not value.is_integer()
    ):
        return None
    return int(value) if value >= 0 else None


def _nonzero_curve_counts(value: object) -> dict[str, int] | None:
    """Compare sparse target counts with dense compiler counts, preserving errors."""
    if not isinstance(value, dict):
        return None
    result: dict[str, int] = {}
    for curve_type, raw_count in value.items():
        count = _nonnegative_count(raw_count)
        if not isinstance(curve_type, str) or not curve_type or count is None:
            return None
        if count:
            result[curve_type] = count
    return result


def profile_structure_matches(
    target_statistics: dict[str, Any], candidate: dict[str, Any]
) -> bool | None:
    if not target_statistics:
        return None
    diagnostics = candidate.get("profile_diagnostics")
    if not isinstance(diagnostics, dict):
        return False
    scalar_pairs = (
        ("profile_count", "profile_count"),
        ("loop_count", "loop_count"),
        ("outer_loop_count", "outer_loop_count"),
        ("inner_loop_count", "inner_loop_count"),
        ("curve_count", "curve_count"),
    )
    for target_key, predicted_key in scalar_pairs:
        if target_key in target_statistics:
            target_count = _nonnegative_count(target_statistics[target_key])
            predicted_count = _nonnegative_count(diagnostics.get(predicted_key))
            if target_count is None or predicted_count is None or target_count != predicted_count:
                return False
    if "curve_types" in target_statistics:
        target_types = _nonzero_curve_counts(target_statistics["curve_types"])
        predicted_types = _nonzero_curve_counts(diagnostics.get("curve_type_counts"))
        if target_types is None or predicted_types is None or target_types != predicted_types:
            return False
    return True


def ordered_executed(candidates: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    executed = [candidate for candidate in candidates if "execution" in candidate]
    return sorted(
        executed,
        key=lambda candidate: (
            int(candidate.get("pre_execution_rank", 10**9)),
            -float(candidate.get("pre_execution_score") or -(10**9)),
        ),
    )


def any_candidate(
    candidates: Iterable[dict[str, Any]], predicate: Any
) -> bool:
    return any(predicate(candidate) for candidate in candidates)


def first_rank(candidates: list[dict[str, Any]], predicate: Any) -> int | None:
    return next(
        (rank for rank, candidate in enumerate(candidates, start=1) if predicate(candidate)),
        None,
    )


def rate(count: int, total: int) -> dict[str, Any]:
    return {"count": count, "total": total, "rate": count / total if total else None}


def _stage_has_tolerant_prefix(
    stage: dict[str, Any],
    *,
    profile_fsq_tolerance: float,
    retained: bool,
) -> bool:
    """Read the R17 flag, or derive the same row-level fact from an R16 report."""

    explicit = (
        "tolerant_prefixes_retained"
        if retained
        else "tolerant_prefixes_generated"
    )
    if explicit in stage:
        return int(stage.get(explicit, 0)) > 0

    name = str(stage.get("stage", ""))
    if name in {"skeleton", "profile_topology"}:
        fallback = (
            "exact_discrete_prefixes_retained"
            if retained
            else "exact_discrete_prefixes_generated"
        )
        return int(stage.get(fallback, 0)) > 0

    error = list(stage.get("best_oracle_error") or [])
    if len(error) < 4:
        return False
    if not all(float(error[index]) == 0.0 for index in (0, 1, 2)):
        return False
    code_error = float(error[3])
    if not math.isfinite(code_error) or code_error > profile_fsq_tolerance:
        return False
    if len(error) >= 6 and float(error[4]) != 0.0:
        return False
    if len(error) >= 8 and not all(
        float(error[index]) == 0.0 for index in (6, 7)
    ):
        return False
    return True


def row_summary(
    selected: dict[str, Any],
    report: dict[str, Any],
    *,
    profile_fsq_tolerance: float = 3.0,
) -> dict[str, Any]:
    candidates = list(report.get("candidates") or [])
    executed = ordered_executed(candidates)
    target = dict(report.get("target_action_schema") or {})
    target_statistics = dict(report.get("target_profile_statistics") or {})

    def predicted(candidate: dict[str, Any]) -> dict[str, Any]:
        return action(candidate)

    operation_covered = any_candidate(
        candidates, lambda candidate: operation_matches(target, predicted(candidate))
    )
    pointer_covered = any_candidate(
        candidates, lambda candidate: pointer_matches(target, predicted(candidate))
    )
    skeleton_covered = any_candidate(
        candidates, lambda candidate: skeleton_matches(target, predicted(candidate))
    )
    profile_structure_known = bool(target_statistics)
    profile_structure_covered = any_candidate(
        candidates,
        lambda candidate: (
            skeleton_matches(target, predicted(candidate))
            and profile_structure_matches(target_statistics, candidate) is True
        ),
    ) if profile_structure_known else None
    parameter_parents_covered = any_candidate(
        candidates,
        lambda candidate: parameter_parents_match(target, predicted(candidate)),
    )
    discrete_action_covered = any_candidate(
        candidates,
        lambda candidate: discrete_action_matches(target, predicted(candidate)),
    )
    compiled_discrete_action = any_candidate(
        candidates,
        lambda candidate: (
            discrete_action_matches(target, predicted(candidate))
            and "compiled_action" in candidate
        ),
    )
    quality_covered = any_candidate(executed, quality_pass)
    strict_covered = any_candidate(executed, strict_pass)

    distance_coverage = {}
    target_code = distance_code(target)
    for tolerance in (0, 1, 2, 4):
        distance_coverage[str(tolerance)] = any_candidate(
            candidates,
            lambda candidate, tolerance=tolerance: (
                parameter_parents_match(target, predicted(candidate))
                and target_code is not None
                and distance_code(predicted(candidate)) is not None
                and abs(distance_code(predicted(candidate)) - target_code) <= tolerance
            ),
        )

    distance_mm_coverage = {}
    target_mm = signed_distance(target)
    for tolerance in (0.5, 1.0, 2.0):
        distance_mm_coverage[str(tolerance)] = any_candidate(
            candidates,
            lambda candidate, tolerance=tolerance: (
                parameter_parents_match(target, predicted(candidate))
                and target_mm is not None
                and signed_distance(predicted(candidate)) is not None
                and abs(signed_distance(predicted(candidate)) - target_mm) <= tolerance
            ),
        )

    nested_eval = dict(report.get("nested_module_evaluation") or {})
    nested_search = dict(
        ((report.get("candidate_search") or {}).get("nested_module_topk") or {})
    )
    serial_stage_reports = list(nested_search.get("serial_stage_reports") or [])
    serial_by_name = {
        str(value.get("stage")): value for value in serial_stage_reports
    }
    topology_stage = serial_by_name.get("profile_topology") or {}
    profile_fsq_stage = serial_by_name.get("profile_geometry_fsq") or {}
    topology_hard_covered = int(
        topology_stage.get("exact_discrete_prefixes_generated", 0)
    ) > 0
    fsq_error = list(profile_fsq_stage.get("best_oracle_error") or [])
    fsq_hard_covered = bool(
        len(fsq_error) >= 4
        and float(fsq_error[0]) == 0.0
        and float(fsq_error[1]) == 0.0
        and float(fsq_error[2]) == 0.0
    )
    fsq_mean_abs_bin_error = (
        float(fsq_error[3]) if fsq_hard_covered else None
    )
    fsq_tolerant_covered = bool(
        fsq_hard_covered
        and fsq_mean_abs_bin_error is not None
        and math.isfinite(fsq_mean_abs_bin_error)
        and fsq_mean_abs_bin_error <= profile_fsq_tolerance
    )
    configured_k = tuple(
        sorted({
            int(value)
            for value in (
                nested_search.get("coverage_k_values")
                or nested_eval.get("pass_at_k_after_neural_ranking", {}).keys()
                or (1, 4, 8, 16, 32, 64, len(executed))
            )
            if int(value) > 0
        })
    )
    coverage_at_k: dict[str, Any] = {}
    for k in configured_k:
        prefix = executed[:k]
        coverage_at_k[str(k)] = {
            "requested_k": k,
            "evaluated_candidates": len(prefix),
            "full_k_available": len(executed) >= k,
            "quality_pass": any_candidate(prefix, quality_pass),
            "strict_pass": any_candidate(prefix, strict_pass),
            "discrete_action_exact": any_candidate(
                prefix,
                lambda candidate: discrete_action_matches(target, predicted(candidate)),
            ),
        }

    if strict_covered:
        bottleneck = "success"
    elif not operation_covered:
        bottleneck = "operation_candidate_missing"
    elif not pointer_covered:
        bottleneck = "pointer_candidate_missing"
    elif not skeleton_covered:
        bottleneck = "operation_pointer_pair_missing"
    elif not topology_hard_covered:
        bottleneck = "profile_topology_hard_constraint_missing"
    elif not fsq_hard_covered:
        bottleneck = "profile_active_mask_hard_constraint_missing"
    elif not fsq_tolerant_covered:
        bottleneck = "profile_fsq_mean_bin_error_above_tolerance"
    elif not parameter_parents_covered:
        bottleneck = "extent_or_direction_candidate_missing"
    elif not discrete_action_covered:
        bottleneck = "distance_fsq_candidate_missing"
    elif not compiled_discrete_action:
        bottleneck = "compilation_failure_after_discrete_match"
    else:
        bottleneck = "continuous_profile_distance_or_execution"

    return {
        "split": str(selected["split"]),
        "row_index": int(selected["row_index"]),
        "source_dataset": selected.get("source_dataset", "unspecified"),
        "operation": selected.get("operation", "unspecified"),
        "report_status": report.get("status"),
        "candidate_counts": {
            "materialized": len(candidates),
            "compiled": sum("compiled_action" in candidate for candidate in candidates),
            "executed": len(executed),
            "solid_valid": sum(
                (candidate.get("execution") or {}).get("solid_valid") is True
                for candidate in executed
            ),
            "quality_pass": sum(quality_pass(candidate) for candidate in executed),
            "strict_pass": sum(strict_pass(candidate) for candidate in executed),
        },
        "stage_oracle": {
            "operation": operation_covered,
            "pointer_independent": pointer_covered,
            "operation_pointer_pair": skeleton_covered,
            "profile_topology_exact_given_skeleton": topology_hard_covered,
            "profile_active_mask_exact_given_topology": fsq_hard_covered,
            "profile_fsq_within_tolerance_given_hard_constraints": (
                fsq_tolerant_covered
            ),
            "profile_fsq_mean_abs_bin_tolerance": profile_fsq_tolerance,
            "profile_fsq_best_mean_abs_bin_error": fsq_mean_abs_bin_error,
            "profile_structure_known": profile_structure_known,
            "profile_structure_given_skeleton": profile_structure_covered,
            "extent_direction_given_skeleton": parameter_parents_covered,
            "distance_fsq_given_parents": distance_coverage,
            "discrete_action_exact": discrete_action_covered,
            "compiled_discrete_action_exact": compiled_discrete_action,
            "signed_distance_given_parents_within_mm": distance_mm_coverage,
            "quality_pass": quality_covered,
            "strict_pass": strict_covered,
        },
        "first_rank": {
            "quality_pass": first_rank(executed, quality_pass),
            "strict_pass": first_rank(executed, strict_pass),
            "discrete_action_exact": first_rank(
                executed,
                lambda candidate: discrete_action_matches(target, predicted(candidate)),
            ),
        },
        "coverage_at_k": coverage_at_k,
        "serial_stage_reports": serial_stage_reports,
        "diagnosed_boundary": bottleneck,
    }


def build_summary(
    panel: dict[str, Any],
    rollout_root: Path,
    *,
    profile_fsq_tolerance: float = 3.0,
) -> dict[str, Any]:
    if not math.isfinite(profile_fsq_tolerance) or profile_fsq_tolerance < 0.0:
        raise ValueError("profile FSQ tolerance must be finite and nonnegative")
    selected_rows = list(panel.get("selected_rows") or [])
    rows = []
    missing_reports = []
    for selected in selected_rows:
        split = str(selected["split"])
        row_index = int(selected["row_index"])
        path = rollout_root / split / f"row_{row_index:06d}" / "profile_flow_rollout.json"
        if not path.is_file():
            missing_reports.append(path.as_posix())
            continue
        rows.append(row_summary(
            selected,
            json.loads(path.read_text(encoding="utf-8")),
            profile_fsq_tolerance=profile_fsq_tolerance,
        ))

    if missing_reports:
        raise RuntimeError(
            f"missing {len(missing_reports)} rollout reports; first={missing_reports[0]}"
        )
    if len(rows) != len(selected_rows):
        raise RuntimeError(f"summarised {len(rows)} rows, expected {len(selected_rows)}")

    total = len(rows)
    boolean_fields = (
        "operation",
        "pointer_independent",
        "operation_pointer_pair",
        "profile_topology_exact_given_skeleton",
        "profile_active_mask_exact_given_topology",
        "profile_fsq_within_tolerance_given_hard_constraints",
        "extent_direction_given_skeleton",
        "discrete_action_exact",
        "compiled_discrete_action_exact",
        "quality_pass",
        "strict_pass",
    )
    stage_summary = {
        field: rate(sum(bool(row["stage_oracle"][field]) for row in rows), total)
        for field in boolean_fields
    }
    known_profile_rows = [
        row for row in rows if row["stage_oracle"]["profile_structure_known"]
    ]
    stage_summary["profile_structure_given_skeleton"] = rate(
        sum(
            row["stage_oracle"]["profile_structure_given_skeleton"] is True
            for row in known_profile_rows
        ),
        len(known_profile_rows),
    )
    stage_summary["distance_fsq_given_parents"] = {
        tolerance: rate(
            sum(
                bool(row["stage_oracle"]["distance_fsq_given_parents"][tolerance])
                for row in rows
            ),
            total,
        )
        for tolerance in ("0", "1", "2", "4")
    }
    stage_summary["signed_distance_given_parents_within_mm"] = {
        tolerance: rate(
            sum(
                bool(
                    row["stage_oracle"]["signed_distance_given_parents_within_mm"][
                        tolerance
                    ]
                )
                for row in rows
            ),
            total,
        )
        for tolerance in ("0.5", "1.0", "2.0")
    }
    fsq_errors = [
        float(row["stage_oracle"]["profile_fsq_best_mean_abs_bin_error"])
        for row in rows
        if row["stage_oracle"]["profile_fsq_best_mean_abs_bin_error"] is not None
    ]
    stage_summary["profile_fsq_tolerant_contract"] = {
        "topology": "exact_hard_constraint",
        "active_mask": "exact_hard_constraint",
        "mean_abs_bin_error_max": profile_fsq_tolerance,
        "eligible_rows": len(fsq_errors),
        "mean_abs_bin_error": (
            statistics.fmean(fsq_errors) if fsq_errors else None
        ),
        "median_abs_bin_error": (
            statistics.median(fsq_errors) if fsq_errors else None
        ),
        "maximum_abs_bin_error": max(fsq_errors) if fsq_errors else None,
        "coverage_by_mean_abs_bin_tolerance": {
            str(tolerance): rate(
                sum(error <= tolerance for error in fsq_errors),
                len(fsq_errors),
            )
            for tolerance in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
        },
    }

    all_k = sorted({int(k) for row in rows for k in row["coverage_at_k"]})
    coverage_at_k = {}
    for k in all_k:
        values = [row["coverage_at_k"].get(str(k)) for row in rows]
        values = [value for value in values if value is not None]
        coverage_at_k[str(k)] = {
            "rows": len(values),
            "rows_with_full_k": sum(value["full_k_available"] for value in values),
            "mean_evaluated_candidates": (
                statistics.fmean(value["evaluated_candidates"] for value in values)
                if values else None
            ),
            "quality_pass": rate(
                sum(value["quality_pass"] for value in values), len(values)
            ),
            "strict_pass": rate(
                sum(value["strict_pass"] for value in values), len(values)
            ),
            "discrete_action_exact": rate(
                sum(value["discrete_action_exact"] for value in values), len(values)
            ),
        }

    bottlenecks = Counter(row["diagnosed_boundary"] for row in rows)
    strict_ranks = [
        row["first_rank"]["strict_pass"]
        for row in rows
        if row["first_rank"]["strict_pass"] is not None
    ]
    serial_stage_names = []
    for row in rows:
        for value in row["serial_stage_reports"]:
            name = str(value.get("stage"))
            if name and name not in serial_stage_names:
                serial_stage_names.append(name)
    serial_stage_summary: dict[str, Any] = {}
    for name in serial_stage_names:
        values = [
            value
            for row in rows
            for value in row["serial_stage_reports"]
            if str(value.get("stage")) == name
        ]
        serial_stage_summary[name] = {
            "rows": len(values),
            "mean_generated_candidates": (
                statistics.fmean(
                    int(value["generated_candidates"]) for value in values
                )
                if values else None
            ),
            "mean_retained_candidates": (
                statistics.fmean(
                    int(value["retained_candidates"]) for value in values
                )
                if values else None
            ),
            "rows_with_exact_discrete_prefix_before_prune": sum(
                int(value.get("exact_discrete_prefixes_generated", 0)) > 0
                for value in values
            ),
            "rows_with_exact_discrete_prefix_after_prune": sum(
                int(value.get("exact_discrete_prefixes_retained", 0)) > 0
                for value in values
            ),
            "rows_with_tolerant_prefix_before_prune": sum(
                _stage_has_tolerant_prefix(
                    value, profile_fsq_tolerance=profile_fsq_tolerance,
                    retained=False,
                )
                for value in values
            ),
            "rows_with_tolerant_prefix_after_prune": sum(
                _stage_has_tolerant_prefix(
                    value, profile_fsq_tolerance=profile_fsq_tolerance,
                    retained=True,
                )
                for value in values
            ),
        }
    return {
        "schema": SCHEMA,
        "status": "PASS",
        "technical_completion": True,
        "report_count": total,
        "expected_report_count": len(selected_rows),
        "semantics": {
            "purpose": "measure candidate-set oracle coverage before training a value model",
            "stage_oracle": "GT-distance selector retains a fixed Top-8 after each module; diagnostic only",
            "strict_pass": "real FreeCAD quality pass plus exact result/target body count",
            "selection": "no candidate is accepted from a proxy alone; real FreeCAD execution is authoritative",
            "profile_structure": "counts and curve-type multiset only; not continuous profile geometry equality",
            "profile_fsq_acceptance": {
                "topology": "exact hard constraint",
                "active_mask": "exact hard constraint",
                "mean_abs_bin_error_max": profile_fsq_tolerance,
                "exact_code_match_retained_as_audit_only": True,
                "final_success": "real FreeCAD strict quality remains authoritative",
            },
        },
        "stage_oracle": stage_summary,
        "serial_top8_stage_survival": serial_stage_summary,
        "coverage_at_k_after_existing_neural_ranking": coverage_at_k,
        "totals": {
            key: sum(row["candidate_counts"][key] for row in rows)
            for key in (
                "materialized",
                "compiled",
                "executed",
                "solid_valid",
                "quality_pass",
                "strict_pass",
            )
        },
        "first_strict_pass_rank": {
            "available": len(strict_ranks),
            "mean": statistics.fmean(strict_ranks) if strict_ranks else None,
            "median": statistics.median(strict_ranks) if strict_ranks else None,
            "values": strict_ranks,
        },
        "diagnosed_boundary_counts": dict(sorted(bottlenecks.items())),
        "rows": rows,
    }


def format_ratio(value: dict[str, Any]) -> str:
    if value["rate"] is None:
        return f"0/{value['total']}"
    return f"{100.0 * value['rate']:.2f}% ({value['count']}/{value['total']})"


def render_markdown(summary: dict[str, Any]) -> str:
    stage = summary["stage_oracle"]
    fsq_contract = stage["profile_fsq_tolerant_contract"]
    fsq_tolerance = fsq_contract["mean_abs_bin_error_max"]
    lines = [
        "# CAD-VLA-FLOW Search Boundary Phase 1",
        "",
        f"Reports: {summary['report_count']}/{summary['expected_report_count']}",
        "",
        "## Stage oracle coverage",
        "",
        "| Boundary | Coverage |",
        "|---|---:|",
        f"| Operation candidate | {format_ratio(stage['operation'])} |",
        f"| Pointer candidate (independent) | {format_ratio(stage['pointer_independent'])} |",
        f"| Operation + Pointer pair | {format_ratio(stage['operation_pointer_pair'])} |",
        f"| Profile topology exact (hard) | {format_ratio(stage['profile_topology_exact_given_skeleton'])} |",
        f"| Profile active mask exact (hard) | {format_ratio(stage['profile_active_mask_exact_given_topology'])} |",
        f"| Profile FSQ mean error <= {fsq_tolerance:g} bins | {format_ratio(stage['profile_fsq_within_tolerance_given_hard_constraints'])} |",
        f"| Final decoded Profile structure audit | {format_ratio(stage['profile_structure_given_skeleton'])} |",
        f"| Extent + Direction given Skeleton | {format_ratio(stage['extent_direction_given_skeleton'])} |",
        f"| Exact Distance FSQ given parents | {format_ratio(stage['distance_fsq_given_parents']['0'])} |",
        f"| Exact discrete Action | {format_ratio(stage['discrete_action_exact'])} |",
        f"| Compiled exact discrete Action | {format_ratio(stage['compiled_discrete_action_exact'])} |",
        f"| Real FreeCAD quality pass | {format_ratio(stage['quality_pass'])} |",
        f"| Real FreeCAD strict pass | {format_ratio(stage['strict_pass'])} |",
        "",
        "## Strict oracle after existing neural ranking",
        "",
        "| K | Full-K rows | Strict Pass@K | Exact Discrete@K |",
        "|---:|---:|---:|---:|",
    ]
    for key, value in summary["coverage_at_k_after_existing_neural_ranking"].items():
        lines.append(
            f"| {key} | {value['rows_with_full_k']}/{value['rows']} | "
            f"{format_ratio(value['strict_pass'])} | "
            f"{format_ratio(value['discrete_action_exact'])} |"
        )
    serial_stages = summary.get("serial_top8_stage_survival") or {}
    if serial_stages:
        lines.extend((
            "",
            "## Serial Top-8 stage survival",
            "",
            "| Stage | Mean expanded | Mean retained | Exact prefix before/after | Tolerant prefix before/after |",
            "|---|---:|---:|---:|---:|",
        ))
        for name, value in serial_stages.items():
            lines.append(
                f"| {name} | {value['mean_generated_candidates']:.1f} | "
                f"{value['mean_retained_candidates']:.1f} | "
                f"{value['rows_with_exact_discrete_prefix_before_prune']}/"
                f"{value['rows_with_exact_discrete_prefix_after_prune']} | "
                f"{value['rows_with_tolerant_prefix_before_prune']}/"
                f"{value['rows_with_tolerant_prefix_after_prune']} |"
            )
    lines.extend((
        "",
        "## Profile FSQ tolerant contract",
        "",
        "```json",
        json.dumps(fsq_contract, ensure_ascii=False, indent=2),
        "```",
    ))
    lines.extend((
        "",
        "## Diagnosed first missing boundary",
        "",
        "```json",
        json.dumps(summary["diagnosed_boundary_counts"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Candidate totals",
        "",
        "```json",
        json.dumps(summary["totals"], ensure_ascii=False, indent=2),
        "```",
        "",
        "This is an oracle-coverage experiment, not a deployable selector. A learned value model is justified only when strict oracle coverage is materially higher than Selected@1.",
        "",
    ))
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if (
        not math.isfinite(args.profile_fsq_mean_abs_bin_tolerance)
        or args.profile_fsq_mean_abs_bin_tolerance < 0.0
    ):
        raise ValueError(
            "profile FSQ mean absolute bin tolerance must be finite and nonnegative"
        )
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    summary = build_summary(
        panel,
        args.rollout_root,
        profile_fsq_tolerance=args.profile_fsq_mean_abs_bin_tolerance,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.output_md.write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "reports": summary["report_count"],
        "strict_oracle_rows": summary["stage_oracle"]["strict_pass"]["count"],
        "summary": args.output_json.resolve().as_posix(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
