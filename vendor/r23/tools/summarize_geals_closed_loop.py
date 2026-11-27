#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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


def distance_code(action: dict[str, Any] | None) -> object:
    if not action:
        return None
    if action.get("ordered_fsq_code") is not None:
        return action.get("ordered_fsq_code")
    return (((action.get("parameters") or {}).get("ordered_fsq") or {}).get("code"))


def action_parts(target: dict[str, Any], predicted: dict[str, Any] | None) -> dict[str, bool]:
    predicted = predicted or {}
    parts = {
        "operation": target.get("operation") == predicted.get("operation"),
        "pointer": target.get("pointer") == predicted.get("pointer"),
        "extent": target.get("extent_type") == predicted.get("extent_type"),
        "direction": target.get("direction") == predicted.get("direction"),
        "distance_fsq": distance_code(target) == distance_code(predicted),
    }
    parts["action_exact"] = all(parts.values())
    return parts


def body_audit(candidate: dict[str, Any]) -> tuple[bool, bool]:
    execution = candidate.get("execution") or {}
    metrics = execution.get("metrics") or {}
    result_count = finite(metrics.get("result_body_count"))
    target_count = finite(metrics.get("target_body_count"))
    available = result_count is not None and target_count is not None
    return available, bool(available and int(result_count) == int(target_count))


def source_name(row: dict[str, Any]) -> str:
    for key in ("source_dataset", "dataset_source", "dataset"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unspecified"


def metric(candidate: dict[str, Any], name: str) -> float | None:
    return finite((((candidate.get("execution") or {}).get("metrics") or {}).get(name)))


def candidate_contract(
    report: dict[str, Any],
    candidates: object,
    *,
    report_path: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Validate a variable GEALS candidate set against its report contract."""

    if not isinstance(candidates, list) or not candidates:
        raise RuntimeError(f"expected at least one candidate: {report_path}")
    if not all(isinstance(candidate, dict) for candidate in candidates):
        raise RuntimeError(f"candidate records must be mappings: {report_path}")
    search = report.get("candidate_search")
    if not isinstance(search, dict):
        raise RuntimeError(f"missing candidate_search contract: {report_path}")
    reported_count = search.get("candidate_count")
    if (
        isinstance(reported_count, bool)
        or not isinstance(reported_count, int)
        or reported_count < 1
        or reported_count != len(candidates)
    ):
        raise RuntimeError(
            "candidate_search.candidate_count differs from materialized "
            f"candidates: reported={reported_count!r}, "
            f"materialized={len(candidates)}, report={report_path}"
        )
    execute_budget = search.get("freecad_execute_budget")
    if (
        isinstance(execute_budget, bool)
        or not isinstance(execute_budget, int)
        or execute_budget < 1
    ):
        raise RuntimeError(
            f"invalid candidate_search.freecad_execute_budget: {report_path}"
        )
    return candidates, execute_budget


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    boolean_names = (
        "pre_top1_compiled", "pre_top1_executed", "pre_top1_solid_valid",
        "pre_top1_quality_pass", "pre_top1_body_contract_available",
        "pre_top1_body_exact", "pre_top1_strict_quality_pass",
        "pre_top1_operation_correct", "pre_top1_pointer_correct",
        "pre_top1_extent_correct", "pre_top1_direction_correct",
        "pre_top1_distance_fsq_correct", "pre_top1_action_exact",
        "oracle_at8_quality_pass", "oracle_at8_strict_quality_pass",
        "oracle_at8_action_exact",
    )
    result: dict[str, Any] = {"rows": count}
    for name in boolean_names:
        passed = sum(bool(row.get(name)) for row in rows)
        result[name] = {"count": passed, "total": count, "rate": passed / count if count else None}
    candidate_total = sum(int(row["candidate_count"]) for row in rows)
    candidate_budget_total = sum(int(row["candidate_budget"]) for row in rows)
    candidate_distribution = Counter(
        int(row["candidate_count"]) for row in rows
    )
    executed_candidate_total = sum(
        int(row["executed_candidates"]) for row in rows
    )
    result["candidate_materialization"] = {
        "generated_count": candidate_total,
        "execute_budget": candidate_budget_total,
        "generation_to_execute_budget_ratio": (
            candidate_total / candidate_budget_total
            if candidate_budget_total
            else None
        ),
        "executed_count": executed_candidate_total,
        "execution_budget_utilization": (
            executed_candidate_total / candidate_budget_total
            if candidate_budget_total
            else None
        ),
        "rows_generated_above_execute_budget": sum(
            int(row["candidate_count"]) > int(row["candidate_budget"])
            for row in rows
        ),
        "generated_count_distribution": {
            str(key): candidate_distribution[key]
            for key in sorted(candidate_distribution)
        },
    }
    for name in ("compiled_candidates", "executed_candidates", "solid_valid_candidates", "quality_pass_candidates", "strict_quality_pass_candidates"):
        passed = sum(int(row[name]) for row in rows)
        result[name] = {"count": passed, "total": candidate_total, "rate": passed / candidate_total if candidate_total else None}
    for name in (
        "point_chamfer_norm", "point_fscore_2pct", "volume_rel_error",
        "area_rel_error", "kernel_volume_iou", "kernel_symmetric_difference_rel_change",
    ):
        values = [row["pre_top1_metrics"].get(name) for row in rows]
        values = [float(value) for value in values if finite(value) is not None]
        result[f"pre_top1_{name}"] = {
            "available": len(values),
            "mean": statistics.fmean(values) if values else None,
            "median": statistics.median(values) if values else None,
        }
    failures: Counter[str] = Counter()
    for row in rows:
        failures.update(row.get("pre_top1_quality_failures") or [])
    result["pre_top1_quality_failure_counts"] = dict(sorted(failures.items()))
    return result


def main() -> None:
    args = parse_args()
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    expected = panel["selected_rows"]
    rows: list[dict[str, Any]] = []
    for selected in expected:
        split = selected["split"]
        index = int(selected["row_index"])
        row_dir = args.rollout_root / split / f"row_{index:06d}"
        report_path = row_dir / "profile_flow_rollout.json"
        if not report_path.is_file():
            raise RuntimeError(f"missing rollout report: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("schema") != "cad_vla_flow.causal_profile_flow_rollout.v9":
            raise RuntimeError(f"unexpected rollout schema: {report_path}")
        candidates, candidate_budget = candidate_contract(
            report,
            report.get("candidates"),
            report_path=report_path,
        )
        scored = [candidate for candidate in candidates if finite(candidate.get("pre_execution_score")) is not None]
        pre_top1 = max(scored, key=lambda candidate: float(candidate["pre_execution_score"])) if scored else {}
        target = report.get("target_action_schema") or {}
        top1_parts = action_parts(target, pre_top1.get("action_schema"))
        body_available, body_exact = body_audit(pre_top1)
        top1_quality = pre_top1.get("next_step_quality_pass") is True
        strict_top1_quality = top1_quality and body_available and body_exact

        executed_candidates_for_oracle = [
            candidate
            for candidate in candidates
            if (candidate.get("execution") or {}).get("executed") is True
        ]
        if len(executed_candidates_for_oracle) > candidate_budget:
            raise RuntimeError(
                "executed candidate count exceeds the declared budget: "
                f"executed={len(executed_candidates_for_oracle)}, "
                f"budget={candidate_budget}, report={report_path}"
            )
        candidate_parts = [
            action_parts(target, candidate.get("action_schema"))
            for candidate in executed_candidates_for_oracle
        ]
        strict_flags = []
        for candidate in candidates:
            available, exact = body_audit(candidate)
            strict_flags.append(candidate.get("next_step_quality_pass") is True and available and exact)
        row = {
            "split": split,
            "row_index": index,
            "source_dataset": selected.get("source_dataset") or source_name(
                json.loads((row_dir / "source_row.json").read_text(encoding="utf-8"))
            ),
            "operation": selected.get("operation"),
            "sample_id": report.get("sample_id"),
            "candidate_count": len(candidates),
            "candidate_budget": candidate_budget,
            "compiled_candidates": sum("compiled_action" in candidate for candidate in candidates),
            "executed_candidates": sum((candidate.get("execution") or {}).get("executed") is True for candidate in candidates),
            "solid_valid_candidates": sum((candidate.get("execution") or {}).get("solid_valid") is True for candidate in candidates),
            "quality_pass_candidates": sum(candidate.get("next_step_quality_pass") is True for candidate in candidates),
            "strict_quality_pass_candidates": sum(strict_flags),
            "pre_top1_candidate_id": pre_top1.get("candidate_id"),
            "post_execution_oracle_selected_id": report.get("selected_candidate_id"),
            "pre_top1_compiled": "compiled_action" in pre_top1,
            "pre_top1_executed": (pre_top1.get("execution") or {}).get("executed") is True,
            "pre_top1_solid_valid": (pre_top1.get("execution") or {}).get("solid_valid") is True,
            "pre_top1_quality_pass": top1_quality,
            "pre_top1_quality_failures": pre_top1.get("next_step_quality_failures") or [],
            "pre_top1_body_contract_available": body_available,
            "pre_top1_body_exact": body_exact,
            "pre_top1_strict_quality_pass": strict_top1_quality,
            "pre_top1_operation_correct": top1_parts["operation"],
            "pre_top1_pointer_correct": top1_parts["pointer"],
            "pre_top1_extent_correct": top1_parts["extent"],
            "pre_top1_direction_correct": top1_parts["direction"],
            "pre_top1_distance_fsq_correct": top1_parts["distance_fsq"],
            "pre_top1_action_exact": top1_parts["action_exact"],
            "oracle_at8_quality_pass": any(candidate.get("next_step_quality_pass") is True for candidate in candidates),
            "oracle_at8_strict_quality_pass": any(strict_flags),
            "oracle_at8_action_exact": any(parts["action_exact"] for parts in candidate_parts),
            "pre_top1_metrics": {name: metric(pre_top1, name) for name in (
                "point_chamfer_norm", "point_fscore_2pct", "volume_rel_error",
                "area_rel_error", "kernel_volume_iou", "kernel_symmetric_difference_rel_change",
                "result_body_count", "target_body_count",
            )},
        }
        rows.append(row)

    payload = {
        "schema": "cad_vla_flow.q64_best1100_closed_loop_summary.v1",
        "status": "PASS",
        "report_count": len(rows),
        "expected_report_count": len(expected),
        "semantics": {
            "pre_top1": "highest learned pre_execution_score before FreeCAD; deployable ranking proxy",
            "oracle_at8": "best existence among candidates actually executed under the configured budget of eight; diagnostic upper bound",
            "strict_quality": "existing geometric quality PASS plus mandatory exact serialized result/target body count",
            "formal_topology": "not available in rollout.v9; body-count is a topology proxy, not formal BRep graph equivalence",
        },
        "overall": aggregate(rows),
        "by_split": {split: aggregate([row for row in rows if row["split"] == split]) for split in sorted({row["split"] for row in rows})},
        "by_source": {source: aggregate([row for row in rows if row["source_dataset"] == source]) for source in sorted({row["source_dataset"] for row in rows})},
        "rows": rows,
    }
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    overall = payload["overall"]
    def percent(name: str) -> str:
        value = overall[name]["rate"]
        return "N/A" if value is None else f"{100.0 * value:.2f}% ({overall[name]['count']}/{overall[name]['total']})"
    lines = [
        "# Q64 best.pt@1100 real FreeCAD closed-loop panel",
        "",
        f"- Rows: {len(rows)} (val/test only)",
        "- Candidate generation is adaptive; every materialized compilable candidate selected by the report contract is executed.",
        (
            "- Generated candidates / execute budget / executed candidates: "
            f"{overall['candidate_materialization']['generated_count']}/"
            f"{overall['candidate_materialization']['execute_budget']}/"
            f"{overall['candidate_materialization']['executed_count']} "
            "(generated distribution="
            f"{overall['candidate_materialization']['generated_count_distribution']})."
        ),
        f"- Pre-execution Top-1 strict quality PASS: {percent('pre_top1_strict_quality_pass')}",
        f"- Oracle@8 strict quality PASS: {percent('oracle_at8_strict_quality_pass')}",
        f"- Pre-execution Top-1 original quality PASS: {percent('pre_top1_quality_pass')}",
        f"- Oracle@8 original quality PASS: {percent('oracle_at8_quality_pass')}",
        f"- Pre-execution Top-1 exact five discrete slots: {percent('pre_top1_action_exact')}",
        f"- Oracle@8 exact five discrete slots: {percent('oracle_at8_action_exact')}",
        f"- Pre-execution Top-1 exact body count: {percent('pre_top1_body_exact')}",
        "",
        "`pre_top1` uses only the learned pre-execution score. `oracle@8` means best among candidates actually executed within the budget of eight; it uses GT execution metrics and is an upper bound, not deployable selection accuracy.",
        "Formal BRep graph equivalence is not emitted by rollout.v9; exact body count is reported as a stricter topology proxy.",
        "",
        "## By split",
        "",
        "```json",
        json.dumps(payload["by_split"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## By source",
        "",
        "```json",
        json.dumps(payload["by_source"], ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "PASS", "reports": len(rows), "summary": args.output_json.as_posix()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
