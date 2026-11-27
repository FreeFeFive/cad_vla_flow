#!/usr/bin/env python3
"""Replay exact cached GT actions against the current FreeCAD executor.

This is an executor-contract audit, not a model evaluation.  Every transition
starts from its recorded GT current STEP so one failure cannot hide later
transition compatibility.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.cad_validation import execute_prediction
from minimal_cad.data import configure_legacy
from minimal_cad.io import atomic_json, digest, source_hashes


DEFAULT_FREECAD = "/usr/lib/freecad/bin/freecadcmd-python3"


def plain(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): plain(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(child) for child in value]
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freecad-cmd", default=DEFAULT_FREECAD)
    parser.add_argument("--max-trajectories", type=int, default=0,
                        help="smoke-only complete-trajectory cap; 0 audits every trajectory")
    parser.add_argument("--expected-steps", type=int, default=3)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    if args.max_trajectories < 0 or args.expected_steps < 0:
        parser.error("max-trajectories and expected-steps must be nonnegative")
    return args


def selected_gt_trajectories(cache: dict, expected_steps: int,
                             max_trajectories: int = 0) -> list[tuple[str, list[tuple[int, dict]]]]:
    """Return base GT rows only, excluding policy-state DAgger additions."""
    grouped: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, row in enumerate(cache["train"]):
        metadata = row.get("metadata") or {}
        if metadata.get("dagger"):
            continue
        trajectory_id = metadata.get("trajectory_id")
        position = metadata.get("trajectory_position")
        if trajectory_id is None or position is None:
            continue
        grouped[str(trajectory_id)].append((index, row))

    result = []
    for trajectory_id, rows in sorted(grouped.items()):
        rows.sort(key=lambda item: int(item[1]["metadata"]["trajectory_position"]))
        positions = [int(row["metadata"]["trajectory_position"]) for _, row in rows]
        trajectory_steps = expected_steps or len(rows)
        if (trajectory_steps < 2 or len(rows) != trajectory_steps
                or positions != list(range(trajectory_steps))):
            raise ValueError(
                f"{trajectory_id}: expected positions 0..{trajectory_steps - 1}, got {positions}"
            )
        result.append((trajectory_id, rows))
    if not result:
        raise ValueError("cache contains no base GT trajectories")
    if max_trajectories:
        result = result[:max_trajectories]
    return result


def _error_label(result: dict) -> str:
    execution = result.get("execution") or {}
    error = result.get("error") or execution.get("error")
    if error:
        return str(error)
    rejections = result.get("quality_rejections") or []
    if rejections:
        return "quality:" + ",".join(sorted(str(value) for value in rejections))
    return "none"


def _rates(records: list[dict]) -> dict[str, Any]:
    total = len(records)
    return {
        "total": total,
        "compiled": sum(row["compiled"] for row in records),
        "executed": sum(row["executed"] for row in records),
        "solid_valid": sum(row["solid_valid"] for row in records),
        "strict_success": sum(row["strict_success"] for row in records),
        "compile_rate": sum(row["compiled"] for row in records) / total if total else None,
        "execution_rate": sum(row["executed"] for row in records) / total if total else None,
        "strict_success_rate": sum(row["strict_success"] for row in records) / total if total else None,
    }


def aggregate(records: list[dict], expected_steps: int) -> dict:
    by_position = {}
    maximum_steps = expected_steps or max(
        (int(row["position"]) + 1 for row in records), default=0
    )
    for position in range(maximum_steps):
        by_position[str(position + 1)] = _rates(
            [row for row in records if row["position"] == position]
        )
    operations = sorted({row["operation"] for row in records})
    by_operation = {
        operation: _rates([row for row in records if row["operation"] == operation])
        for operation in operations
    }
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        grouped[row["trajectory_id"]].append(row)
    complete_execution = 0
    complete_strict = 0
    length_histogram = Counter()
    for rows in grouped.values():
        trajectory_steps = expected_steps or len(rows)
        positions = sorted(int(row["position"]) for row in rows)
        complete_shape = (
            trajectory_steps >= 2
            and len(rows) == trajectory_steps
            and positions == list(range(trajectory_steps))
        )
        if complete_shape:
            length_histogram[str(trajectory_steps)] += 1
        complete_execution += int(
            complete_shape and all(row["executed"] and row["solid_valid"] for row in rows)
        )
        complete_strict += int(
            complete_shape and all(row["strict_success"] for row in rows)
        )
    return {
        **_rates(records),
        "trajectory_count": len(grouped),
        "trajectory_length_histogram": dict(sorted(length_histogram.items())),
        "fully_executable_trajectories": complete_execution,
        "fully_strict_trajectories": complete_strict,
        "by_step_position": by_position,
        "by_operation": by_operation,
        "failure_stage_counts": dict(sorted(Counter(
            str(row.get("failure_stage") or "none") for row in records
            if not row["strict_success"]
        ).items())),
        "failure_reason_counts": dict(sorted(Counter(
            row["failure_reason"] for row in records if not row["strict_success"]
        ).items())),
        "quality_rejection_counts": dict(sorted(Counter(
            rejection
            for row in records
            for rejection in row["quality_rejections"]
        ).items())),
    }


def markdown(summary: dict) -> str:
    aggregate_value = summary["aggregate"]
    lines = [
        "# Exact GT Oracle executor-contract audit", "",
        "No checkpoint or Actor output is used. Each transition starts from its recorded GT current STEP.",
        "Therefore this report measures dataset/executor compatibility, not model accuracy.", "",
        "| Scope | Total | Compiled | Executed | Solid | Strict |", "|---|---:|---:|---:|---:|---:|",
        (f"| All transitions | {aggregate_value['total']} | {aggregate_value['compiled']} | "
         f"{aggregate_value['executed']} | {aggregate_value['solid_valid']} | "
         f"{aggregate_value['strict_success']} |"),
    ]
    for position, row in aggregate_value["by_step_position"].items():
        lines.append(
            f"| Step {position} | {row['total']} | {row['compiled']} | {row['executed']} | "
            f"{row['solid_valid']} | {row['strict_success']} |"
        )
    lines += ["", "## Operations", "",
              "| Operation | Total | Executed | Strict |", "|---|---:|---:|---:|"]
    for operation, row in aggregate_value["by_operation"].items():
        lines.append(f"| {operation} | {row['total']} | {row['executed']} | {row['strict_success']} |")
    lines += ["", "## Failure reasons", ""]
    for reason, count in aggregate_value["failure_reason_counts"].items():
        lines.append(f"- `{reason}`: {count}")
    lines += ["", (f"Fully executable trajectories: {aggregate_value['fully_executable_trajectories']}"
                    f"/{aggregate_value['trajectory_count']}"),
              (f"Fully strict trajectories: {aggregate_value['fully_strict_trajectories']}"
               f"/{aggregate_value['trajectory_count']}")]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    configure_legacy()
    for path in (args.cache, Path(args.freecad_cmd)):
        if not path.is_file():
            raise FileNotFoundError(path)

    cache = torch.load(args.cache, map_location="cpu", weights_only=False, mmap=True)
    trajectories = selected_gt_trajectories(
        cache, args.expected_steps, args.max_trajectories,
    )
    planned = sum(len(rows) for _, rows in trajectories)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    records = []
    atomic_json(args.output_dir / "progress.json", {
        "status": "RUNNING", "pid": os.getpid(), "planned_transitions": planned,
        "processed_transitions": 0,
    })
    try:
        for trajectory_number, (trajectory_id, rows) in enumerate(trajectories):
            for index, row in rows:
                metadata = row["metadata"]
                position = int(metadata["trajectory_position"])
                operation_index = int(row["targets"]["operation"])
                operation = str(cache["spec"]["operations"][operation_index])
                case_dir = args.output_dir / trajectory_id / f"step_{position:02d}_train_{index:04d}"
                result = execute_prediction(
                    row, plain(row["targets"]), case_dir / "cad",
                    {"spec": cache["spec"], "cad_validation": {
                        "freecad_cmd": args.freecad_cmd, "oracle_contract": True,
                    }},
                )
                execution = result.get("execution") or {}
                record = {
                    "trajectory_id": trajectory_id,
                    "trajectory_number": trajectory_number,
                    "position": position,
                    "source_row": index,
                    "sample_id": metadata.get("source_sample_id", metadata.get("sample_id")),
                    "operation": operation,
                    "operation_index": operation_index,
                    "pointer": int(row["targets"]["pointer"]),
                    "direction": int(row["targets"]["direction"]),
                    "distance_mm": float(row["targets"]["distance_mm"]),
                    "current_step": str(metadata["current_step"]),
                    "target_step": str(metadata["target_step"]),
                    "compiled": result.get("stage") in ("compiled", "executed"),
                    "executed": execution.get("executed") is True,
                    "solid_valid": execution.get("solid_valid") is True,
                    "strict_success": result.get("success") is True,
                    "failure_stage": result.get("failure_stage"),
                    "failure_reason": _error_label(result),
                    "quality_rejections": list(result.get("quality_rejections") or []),
                    "result_path": str((case_dir / "cad" / "result.json").resolve()),
                }
                records.append(record)
                atomic_json(case_dir / "case.json", record)
                atomic_json(args.output_dir / "progress.json", {
                    "status": "RUNNING", "pid": os.getpid(),
                    "planned_transitions": planned,
                    "processed_transitions": len(records),
                    "strict_success": sum(item["strict_success"] for item in records),
                    "last": record,
                })
                print(json.dumps({key: record[key] for key in (
                    "trajectory_id", "position", "operation", "compiled", "executed",
                    "solid_valid", "strict_success", "failure_reason",
                )}, ensure_ascii=False), flush=True)

        summary = {
            "schema": "cad_autonomous.exact_gt_oracle_audit.v1",
            "status": "COMPLETE",
            "scope": "independent_recorded_GT_state_and_exact_GT_action_not_model_accuracy",
            "checkpoint_used": False,
            "actor_inference_used": False,
            "flow_sampling_used": False,
            "each_transition_starts_from_recorded_gt_current_step": True,
            "cache": str(args.cache.resolve()),
            "cache_sha256": digest(args.cache),
            "freecad_cmd": str(Path(args.freecad_cmd).resolve()),
            "expected_steps": args.expected_steps,
            "trajectory_length_policy": (
                "fixed" if args.expected_steps else "mixed_inferred_from_complete_cache_groups"
            ),
            "aggregate": aggregate(records, args.expected_steps),
            "records": records,
            "elapsed_seconds": time.monotonic() - started,
            "sources": source_hashes(ROOT),
        }
        atomic_json(args.output_dir / "summary.json", summary)
        (args.output_dir / "REPORT_ZH.md").write_text(markdown(summary), encoding="utf-8")
        atomic_json(args.output_dir / "progress.json", {
            "status": "COMPLETE", "planned_transitions": planned,
            "processed_transitions": len(records),
            "strict_success": summary["aggregate"]["strict_success"],
            "elapsed_seconds": summary["elapsed_seconds"],
        })
        print("GT_ORACLE_AUDIT_COMPLETE=" + str(args.output_dir), flush=True)
    except BaseException as error:
        atomic_json(args.output_dir / "progress.json", {
            "status": "FAILED", "pid": os.getpid(),
            "planned_transitions": planned, "processed_transitions": len(records),
            "error": repr(error), "elapsed_seconds": time.monotonic() - started,
        })
        raise


if __name__ == "__main__":
    main()
