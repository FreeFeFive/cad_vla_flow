#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Callable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def distance_code(action: dict[str, Any] | None) -> int | None:
    action = action or {}
    value = action.get("ordered_fsq_code")
    if value is None:
        value = (((action.get("parameters") or {}).get("ordered_fsq") or {}).get("code"))
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def signed_distance(action: dict[str, Any] | None) -> float | None:
    action = action or {}
    value = action.get("signed_distance_mm")
    if value is None:
        value = (action.get("parameters") or {}).get("signed_distance_mm")
    return finite(value)


def exact_action(target: dict[str, Any], predicted: dict[str, Any] | None) -> bool:
    predicted = predicted or {}
    return all((
        target.get("operation") == predicted.get("operation"),
        target.get("pointer") == predicted.get("pointer"),
        target.get("extent_type") == predicted.get("extent_type"),
        target.get("direction") == predicted.get("direction"),
        distance_code(target) == distance_code(predicted),
    ))


def discrete_distance_parents_match(
    target: dict[str, Any], predicted: dict[str, Any] | None
) -> bool:
    predicted = predicted or {}
    return all((
        target.get("operation") == predicted.get("operation"),
        target.get("pointer") == predicted.get("pointer"),
        target.get("extent_type") == predicted.get("extent_type"),
        target.get("direction") == predicted.get("direction"),
    ))


def body_contract(candidate: dict[str, Any]) -> tuple[bool, bool]:
    metrics = ((candidate.get("execution") or {}).get("metrics") or {})
    result = finite(metrics.get("result_body_count"))
    target = finite(metrics.get("target_body_count"))
    available = result is not None and target is not None
    return available, bool(available and int(result) == int(target))


def ordered_executed(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [candidate for candidate in candidates if "execution" in candidate]
    return sorted(
        selected,
        key=lambda candidate: (
            int(candidate.get("pre_execution_rank", 10**9)),
            -float(candidate.get("pre_execution_score") or -10**9),
        ),
    )


def any_at_k(
    candidates: list[dict[str, Any]],
    k: int,
    predicate: Callable[[dict[str, Any]], bool],
) -> bool:
    return any(predicate(candidate) for candidate in candidates[:k])


def main() -> None:
    args = parse_args()
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    selected_rows = panel["selected_rows"]
    rows: list[dict[str, Any]] = []
    failures: Counter[str] = Counter()
    candidate_errors: Counter[str] = Counter()

    for selected in selected_rows:
        split = str(selected["split"])
        row_index = int(selected["row_index"])
        path = (
            args.rollout_root
            / split
            / f"row_{row_index:06d}"
            / "profile_flow_rollout.json"
        )
        report = json.loads(path.read_text(encoding="utf-8"))
        candidates = list(report.get("candidates") or [])
        executed = ordered_executed(candidates)
        target = dict(report.get("target_action_schema") or {})
        search = dict(report.get("candidate_search") or {})
        geals = dict(search.get("geals") or {})
        nested = dict(search.get("nested_module_topk") or {})
        full_effect = dict(search.get("full_effect_clustering") or {})
        nested_pass_at_k = (
            (report.get("nested_module_evaluation") or {}).get(
                "pass_at_k_after_neural_ranking"
            )
            or {}
        )
        thresholds = tuple(
            int(value)
            for value in (
                nested_pass_at_k.keys()
                or ((report.get("geals_evaluation") or {}).get("pass_at_k") or {}).keys()
                or ("1", "4", "8", "12", "32", "36")
            )
        )
        thresholds = tuple(sorted(set(thresholds)))

        def quality(candidate: dict[str, Any]) -> bool:
            return candidate.get("next_step_quality_pass") is True

        def strict(candidate: dict[str, Any]) -> bool:
            return quality(candidate) and body_contract(candidate)[1]
        target_code = distance_code(target)
        target_distance = signed_distance(target)

        coverage: dict[str, Any] = {}
        for k in thresholds:
            subset = executed[:k]
            coverage[str(k)] = {
                "requested_k": k,
                "evaluated_candidates": len(subset),
                "full_k_available": len(executed) >= k,
                "quality_pass": any_at_k(executed, k, quality),
                "strict_quality_pass": any_at_k(executed, k, strict),
                "exact_action": any_at_k(
                    executed, k,
                    lambda candidate: exact_action(target, candidate.get("action_schema")),
                ),
                "distance_fsq_within": {
                    str(tolerance): any_at_k(
                        executed,
                        k,
                        lambda candidate, tolerance=tolerance: (
                            discrete_distance_parents_match(
                                target, candidate.get("action_schema")
                            )
                            and
                            target_code is not None
                            and distance_code(candidate.get("action_schema")) is not None
                            and abs(distance_code(candidate.get("action_schema")) - target_code)
                            <= tolerance
                        ),
                    )
                    for tolerance in (1, 2, 4)
                },
                "signed_distance_within_mm": {
                    str(tolerance): any_at_k(
                        executed,
                        k,
                        lambda candidate, tolerance=tolerance: (
                            discrete_distance_parents_match(
                                target, candidate.get("action_schema")
                            )
                            and
                            target_distance is not None
                            and signed_distance(candidate.get("action_schema")) is not None
                            and abs(
                                signed_distance(candidate.get("action_schema"))
                                - target_distance
                            ) <= tolerance
                        ),
                    )
                    for tolerance in (0.5, 1.0, 2.0)
                },
            }

        first_quality_rank = next(
            (rank for rank, candidate in enumerate(executed, start=1) if quality(candidate)),
            None,
        )
        for candidate in executed:
            failures.update(candidate.get("next_step_quality_failures") or [])
            if candidate.get("error"):
                candidate_errors[str(candidate["error"]).split(":", 1)[0]] += 1

        rows.append({
            "split": split,
            "row_index": row_index,
            "source_dataset": selected.get("source_dataset", "unspecified"),
            "report_status": report.get("status"),
            "neural_candidates": len(candidates),
            "compiled_candidates": sum("compiled_action" in value for value in candidates),
            "executed_candidates": len(executed),
            "solid_candidates": sum(
                (value.get("execution") or {}).get("solid_valid") is True
                for value in executed
            ),
            "quality_pass_candidates": sum(quality(value) for value in executed),
            "strict_quality_pass_candidates": sum(strict(value) for value in executed),
            "neural_exact_action": any(
                exact_action(target, value.get("action_schema")) for value in candidates
            ),
            "first_quality_rank": first_quality_rank,
            "policy_skeleton_k": geals.get("policy_skeleton_k"),
            "generation_skeleton_k": geals.get("adaptive_skeleton_k"),
            "retained_skeleton_k": geals.get("retained_skeleton_k"),
            "skeleton_effect_audit_selected": (
                (geals.get("skeleton_effect_clustering") or {}).get(
                    "audit_selected_candidates"
                )
            ),
            "full_effect_audit_selected": full_effect.get("audit_selected_candidates"),
            "nested_module_topk": nested,
            "coverage": coverage,
        })

    all_k = sorted({int(k) for row in rows for k in row["coverage"]})
    coverage_summary: dict[str, Any] = {}
    for k in all_k:
        values = [row["coverage"][str(k)] for row in rows]
        total = len(values)

        def counted(name: str) -> dict[str, Any]:
            count = sum(bool(value[name]) for value in values)
            return {"count": count, "total": total, "rate": count / total if total else None}

        coverage_summary[str(k)] = {
            "rows": total,
            "rows_with_full_k": sum(value["full_k_available"] for value in values),
            "mean_evaluated_candidates": statistics.fmean(
                value["evaluated_candidates"] for value in values
            ) if values else None,
            "quality_pass": counted("quality_pass"),
            "strict_quality_pass": counted("strict_quality_pass"),
            "exact_action": counted("exact_action"),
            "distance_fsq_within": {
                tolerance: {
                    "count": sum(
                        value["distance_fsq_within"][tolerance] for value in values
                    ),
                    "total": total,
                }
                for tolerance in ("1", "2", "4")
            },
            "signed_distance_within_mm": {
                tolerance: {
                    "count": sum(
                        value["signed_distance_within_mm"][tolerance]
                        for value in values
                    ),
                    "total": total,
                }
                for tolerance in ("0.5", "1.0", "2.0")
            },
        }

    first_ranks = [row["first_quality_rank"] for row in rows if row["first_quality_rank"]]
    payload = {
        "schema": "cad_vla_flow.nested_or_recall_closed_loop_summary.v1",
        "status": "PASS",
        "report_count": len(rows),
        "expected_report_count": len(selected_rows),
        "semantics": {
            "quality_pass_at_k": "at least one of the first K pre-execution-ranked, actually executed candidates passes the geometric gate",
            "strict_quality_pass_at_k": "quality pass plus exact result/target body count",
            "exact_action_at_k": "diagnostic five-slot label equality; execution equivalence remains authoritative",
            "distance_tolerance_at_k": "operation, pointer, extent, and direction must match before FSQ-bin or millimeter tolerance is counted",
            "effect_prior": "audit/ranking only; learned effect similarity cannot delete candidates",
            "nested_module_search": "every child set is conditioned on its concrete parent and every materialized Cartesian leaf is executed if compilable",
        },
        "coverage_at_k": coverage_summary,
        "totals": {
            "neural_candidates": sum(row["neural_candidates"] for row in rows),
            "compiled_candidates": sum(row["compiled_candidates"] for row in rows),
            "executed_candidates": sum(row["executed_candidates"] for row in rows),
            "solid_candidates": sum(row["solid_candidates"] for row in rows),
            "quality_pass_candidates": sum(row["quality_pass_candidates"] for row in rows),
            "strict_quality_pass_candidates": sum(
                row["strict_quality_pass_candidates"] for row in rows
            ),
            "rows_with_neural_exact_action": sum(row["neural_exact_action"] for row in rows),
        },
        "first_quality_rank": {
            "available": len(first_ranks),
            "mean": statistics.fmean(first_ranks) if first_ranks else None,
            "median": statistics.median(first_ranks) if first_ranks else None,
            "values": first_ranks,
        },
        "quality_failure_counts": dict(sorted(failures.items())),
        "candidate_error_counts": dict(sorted(candidate_errors.items())),
        "rows": rows,
    }
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    def ratio(value: dict[str, Any]) -> str:
        return f"{100.0 * value['rate']:.2f}% ({value['count']}/{value['total']})"

    lines = [
        "# CAD-VLA-FLOW Nested/Recall Closed-loop Summary",
        "",
        f"Reports: {len(rows)}/{len(selected_rows)}",
        "",
        "| K | Full-K rows | Quality Pass@K | Strict Pass@K | Exact Action@K | Parent+FSQ +/-1 | Parent+distance +/-1 mm |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in all_k:
        value = coverage_summary[str(k)]
        lines.append(
            f"| {k} | {value['rows_with_full_k']}/{value['rows']} | "
            f"{ratio(value['quality_pass'])} | {ratio(value['strict_quality_pass'])} | "
            f"{ratio(value['exact_action'])} | "
            f"{value['distance_fsq_within']['1']['count']}/{value['rows']} | "
            f"{value['signed_distance_within_mm']['1.0']['count']}/{value['rows']} |"
        )
    lines.extend((
        "",
        "Effect Prior and Full Verifier effect similarity are audit/ranking signals only in this evaluation; they do not remove candidates.",
        "Execution-equivalent geometric success is authoritative. Exact Action is diagnostic only.",
        "",
        "## Totals",
        "",
        "```json",
        json.dumps(payload["totals"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Failures",
        "",
        "```json",
        json.dumps(payload["quality_failure_counts"], ensure_ascii=False, indent=2),
        "```",
        "",
    ))
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "reports": len(rows),
        "summary": args.output_json.resolve().as_posix(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
