#!/usr/bin/env python3
"""Aggregate completed capacity-data grid cells into JSON, TSV and Markdown."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


METRICS = {
    "operation_top1": "val/acc_skeleton_operation",
    "pointer_top1": "val/acc_skeleton_pointer",
    "pair_recall_at4": "val/recall_skeleton_pair_at4",
    "pair_recall_at8": "val/recall_skeleton_pair_at8",
    "pair_recall_at12": "val/recall_skeleton_pair_at12",
    "profile_fsq_top1": "val/acc_profile_geometry_fsq_code",
    "profile_fsq_top3": "val/acc_profile_geometry_fsq_top3",
    "profile_fsq_top8": "val/acc_profile_geometry_fsq_top8",
    "profile_fsq_within4": "val/acc_profile_geometry_fsq_within_4",
    "profile_residual_endpoint": "val/loss_profile_geometry_rollout_endpoint",
    "distance_fsq_top1": "val/parameter_distance_fsq_accuracy",
    "distance_fsq_top3": "val/parameter_distance_fsq_top3_accuracy",
    "distance_fsq_top8": "val/parameter_distance_fsq_top8_accuracy",
    "distance_fsq_within4": "val/parameter_distance_fsq_within_4",
    "distance_residual_endpoint": "val/loss_distance_endpoint",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    return parser.parse_args()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def main() -> None:
    args = parse_args()
    plan = json.loads(args.plan.resolve().read_text(encoding="utf-8"))
    root = Path(plan["suite_root"])
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for job in plan["jobs"]:
        run_dir = Path(job["run_dir"])
        exit_path = run_dir / ".train_exit_code"
        exit_code = int(exit_path.read_text().strip()) if exit_path.is_file() else None
        summary_path = run_dir / "training_summary.json"
        best_path = run_dir / "best_validation.json"
        if exit_code != 0 or not summary_path.is_file() or not best_path.is_file():
            failures.append(str(job["cell"]))
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        best = json.loads(best_path.read_text(encoding="utf-8"))
        values = best.get("metrics") or {}
        record: dict[str, Any] = {
            "cell": job["cell"],
            "model_scale": job["model_scale"],
            "data_rows": int(job["data_rows"]),
            "replicate": int(job["replicate"]),
            "seed": int(job["seed"]),
            "epochs": int(job["epochs"]),
            "steps": int(summary["steps"]),
            "best_step": int(summary["best_joint_step"]),
            "best_joint_score": finite(summary["best_joint_score"]),
            "total_parameters": int(summary["total_parameters"]),
            "trainable_parameters": int(summary["baseline_trainable_parameters"]),
            "frozen_parameters": int(summary["frozen_parameters"]),
            "run_dir": run_dir.as_posix(),
        }
        for label, metric in METRICS.items():
            record[label] = finite(values.get(metric))
        recall_values = [
            record.get("pair_recall_at8"), record.get("profile_fsq_top8"),
            record.get("distance_fsq_top8"),
        ]
        recall_values = [value for value in recall_values if value is not None]
        record["screening_recall_score"] = (
            mean(recall_values) if recall_values else None
        )
        rows.append(record)

    grouped: list[dict[str, Any]] = []
    for model_name in plan["models"]:
        for data_size in plan["data_sizes"]:
            members = [
                row for row in rows
                if row["model_scale"] == model_name
                and row["data_rows"] == int(data_size)
            ]
            if not members:
                continue
            aggregate: dict[str, Any] = {
                "model_scale": model_name,
                "data_rows": int(data_size),
                "replicates": len(members),
                "total_parameters": members[0]["total_parameters"],
                "trainable_parameters": members[0]["trainable_parameters"],
            }
            for key in list(METRICS) + ["best_joint_score", "screening_recall_score"]:
                values = [member[key] for member in members if member.get(key) is not None]
                aggregate[f"{key}_mean"] = mean(values) if values else None
                aggregate[f"{key}_std"] = pstdev(values) if len(values) > 1 else None
            grouped.append(aggregate)

    result = {
        "schema": "cad_vla_flow.capacity_data_grid_summary.v1",
        "status": "PASS" if not failures and len(rows) == len(plan["jobs"]) else "FAIL",
        "technical_completion": not failures and len(rows) == len(plan["jobs"]),
        "scientific_conclusion_ready": int(plan["replicates"]) >= 3,
        "single_seed_screening_only": int(plan["replicates"]) < 3,
        "dataset_admission_sha256": plan["dataset_admission_sha256"],
        "models": plan["models"],
        "data_sizes": plan["data_sizes"],
        "replicates": plan["replicates"],
        "failed_cells": failures,
        "cells": rows,
        "aggregates": grouped,
    }
    atomic_json(root / "capacity_data_grid_summary.json", result)
    atomic_json(root / "FINAL_STATUS.json", {
        "schema": "cad_vla_flow.capacity_data_grid_status.v1",
        "status": result["status"],
        "technical_completion": result["technical_completion"],
        "scientific_conclusion_ready": result["scientific_conclusion_ready"],
        "completed_cells": len(rows),
        "expected_cells": len(plan["jobs"]),
        "failed_cells": failures,
    })

    tsv_path = root / "capacity_data_grid_summary.tsv"
    fields = [
        "cell", "model_scale", "data_rows", "replicate", "steps", "best_step",
        "total_parameters", "trainable_parameters", "operation_top1", "pointer_top1",
        "pair_recall_at8", "profile_fsq_top1", "profile_fsq_top8",
        "profile_fsq_within4", "profile_residual_endpoint", "distance_fsq_top1",
        "distance_fsq_top8", "distance_fsq_within4", "distance_residual_endpoint",
        "best_joint_score", "screening_recall_score", "run_dir",
    ]
    with tsv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# CAD-VLA-FLOW Capacity x Data Grid",
        "",
        f"Technical completion: **{result['status']}**",
        "",
        "All cells use Q256, frozen Sonata, the same full validation split, and from-scratch initialization.",
        "Exposure, recall-set, GEALS, and self-recovery losses are disabled to isolate core capacity.",
        "",
        "| Model | Rows | Total M | Trainable M | Op@1 | Pointer@1 | Pair R@8 | Profile FSQ@8 | Distance FSQ@8 | Profile endpoint | Distance endpoint |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def pct(value: Any) -> str:
        return "-" if value is None else f"{100.0 * float(value):.2f}%"
    def number(value: Any) -> str:
        return "-" if value is None else f"{float(value):.4f}"
    for row in grouped:
        lines.append(
            "| {model} | {data} | {total:.2f} | {trainable:.2f} | {op} | {pointer} | {pair} | {profile} | {distance} | {profile_ep} | {distance_ep} |".format(
                model=row["model_scale"], data=row["data_rows"],
                total=row["total_parameters"] / 1e6,
                trainable=row["trainable_parameters"] / 1e6,
                op=pct(row.get("operation_top1_mean")),
                pointer=pct(row.get("pointer_top1_mean")),
                pair=pct(row.get("pair_recall_at8_mean")),
                profile=pct(row.get("profile_fsq_top8_mean")),
                distance=pct(row.get("distance_fsq_top8_mean")),
                profile_ep=number(row.get("profile_residual_endpoint_mean")),
                distance_ep=number(row.get("distance_residual_endpoint_mean")),
            )
        )
    lines.extend([
        "",
        "## Interpretation Rule",
        "",
        "- Data helps, capacity does not: prioritize more/diverse data.",
        "- Capacity helps at fixed data: the current network is under-capacity.",
        "- Large only helps with more data: capacity and data are jointly limiting.",
        "- Neither helps: inspect supervision, conditioning, and optimization before scaling.",
        "",
        "One replicate is a screening grid. Use three replicates before making a scientific claim.",
    ])
    (root / "capacity_data_grid_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": result["status"], "completed_cells": len(rows),
        "expected_cells": len(plan["jobs"]), "failed_cells": failures,
        "summary": (root / "capacity_data_grid_summary.md").as_posix(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
