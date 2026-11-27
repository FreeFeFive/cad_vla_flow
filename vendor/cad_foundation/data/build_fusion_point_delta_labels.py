"""Attach dense current/next point-change supervision to Fusion macro rows."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.point_delta import (
    build_change_supervision,
    build_goal_action_mask,
    load_surface_points,
    save_change_supervision,
)


@dataclass(frozen=True)
class LabelJob:
    row_index: int
    row: dict[str, Any]
    output_path: str
    overwrite: bool
    spacing_multiplier: float
    relative_distance_floor: float
    normal_angle_degrees: float


def _label_one(job: LabelJob) -> tuple[int, dict[str, Any], dict[str, Any]]:
    row = dict(job.row)
    output_path = Path(job.output_path)
    existed_before = output_path.exists()
    cached_has_goal = False
    if output_path.exists() and not job.overwrite:
        with np.load(output_path, allow_pickle=False) as archive:
            cached_has_goal = "goal_added_mask" in archive.files
            metrics = {
                "scale": float(archive["scale"]),
                "distance_tolerance": float(archive["distance_tolerance"]),
                "normal_threshold": float(archive["normal_threshold"]),
                "current_removed_count": int(np.asarray(archive["current_removed_mask"]).sum()),
                "next_added_count": int(np.asarray(archive["next_added_mask"]).sum()),
                "goal_added_count": int(
                    np.asarray(archive["goal_added_mask"]).sum()
                ) if cached_has_goal else 0,
                "goal_added_confidence": float(
                    archive["goal_added_confidence"]
                ) if "goal_added_confidence" in archive.files else 0.0,
                "current_points": int(np.asarray(archive["current_removed_mask"]).shape[0]),
                "next_points": int(np.asarray(archive["next_added_mask"]).shape[0]),
                "status": "cached",
            }
    if job.overwrite or not output_path.exists() or not cached_has_goal:
        current_path = Path(row["current"]["surface_point_path"])
        next_path = Path(row["next"]["surface_point_path"])
        goal_path = Path(row["goal"]["surface_point_path"])
        current = load_surface_points(current_path)
        next_state = load_surface_points(next_path)
        goal = load_surface_points(goal_path)
        arrays, metrics = build_change_supervision(
            current,
            next_state,
            goal_points=goal["points"],
            spacing_multiplier=job.spacing_multiplier,
            relative_distance_floor=job.relative_distance_floor,
            normal_angle_degrees=job.normal_angle_degrees,
        )
        goal_added, goal_confidence = build_goal_action_mask(
            goal,
            next_state,
            arrays["next_added_mask"],
            tolerance=float(metrics["distance_tolerance"]),
            normal_threshold=float(metrics["normal_threshold"]),
        )
        arrays["goal_added_mask"] = goal_added
        arrays["goal_added_confidence"] = np.asarray(
            goal_confidence,
            dtype=np.float32,
        )
        metrics["goal_added_count"] = int(goal_added.sum())
        metrics["goal_added_confidence"] = float(goal_confidence)
        save_change_supervision(output_path, arrays, metrics)
        metrics["status"] = (
            "upgraded"
            if existed_before and not job.overwrite and not cached_has_goal
            else "ok"
        )

    current_points = max(int(metrics.get("current_points", 0)), 1)
    next_points = max(int(metrics.get("next_points", 0)), 1)
    metrics["current_removed_fraction"] = (
        int(metrics.get("current_removed_count", 0)) / current_points
    )
    metrics["next_added_fraction"] = int(metrics.get("next_added_count", 0)) / next_points
    operation = str((row.get("macro_action") or {}).get("operation") or "")
    quality_flags = []
    if metrics["current_removed_count"] == 0 and metrics["next_added_count"] == 0:
        quality_flags.append("empty_change")
    if "Cut" in operation and metrics["next_added_count"] == 0:
        quality_flags.append("cut_without_exposed_surface")
    if any(name in operation for name in ("Join", "NewBody")) and metrics["next_added_count"] == 0:
        quality_flags.append("additive_without_added_surface")
    if metrics["current_removed_fraction"] > 0.95 and metrics["next_added_fraction"] > 0.95:
        quality_flags.append("possible_coordinate_mismatch")
    metrics["quality_flags"] = quality_flags
    row["change_supervision_path"] = output_path.resolve().as_posix()
    row["change_supervision"] = {
        "schema": "cad_vla.point_delta.v1",
        **metrics,
    }
    return job.row_index, row, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--spacing-multiplier", type=float, default=1.75)
    parser.add_argument("--relative-distance-floor", type=float, default=2.5e-4)
    parser.add_argument("--normal-angle-degrees", type=float, default=35.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    rows = []
    missing_assets = []
    for index, row in enumerate(iter_jsonl(args.manifest.resolve())):
        if args.limit > 0 and len(rows) >= args.limit:
            break
        required = [
            Path(str((row.get(role) or {}).get("surface_point_path") or ""))
            for role in ("current", "next", "goal")
        ]
        absent = [path for path in required if not path.exists()]
        if absent:
            missing_assets.append({
                "sample_id": row.get("sample_id"),
                "paths": [path.as_posix() for path in absent],
            })
            if args.strict:
                raise FileNotFoundError(
                    f"{row.get('sample_id')} is missing surface assets: "
                    + ", ".join(path.as_posix() for path in absent)
                )
            continue
        rows.append((index, row))

    args.label_root.mkdir(parents=True, exist_ok=True)
    jobs = [
        LabelJob(
            row_index=index,
            row=row,
            output_path=(args.label_root / f"{row['sample_id']}.npz").resolve().as_posix(),
            overwrite=bool(args.overwrite),
            spacing_multiplier=float(args.spacing_multiplier),
            relative_distance_floor=float(args.relative_distance_floor),
            normal_angle_degrees=float(args.normal_angle_degrees),
        )
        for index, row in rows
    ]

    if int(args.workers) <= 1:
        results = [_label_one(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
            results = list(executor.map(_label_one, jobs, chunksize=8))
    results.sort(key=lambda item: item[0])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    flags = Counter()
    statuses = Counter()
    operations = Counter()
    removed_fractions = []
    added_fractions = []
    with temporary.open("w", encoding="utf-8") as stream:
        for _, row, metrics in results:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            statuses[str(metrics.get("status"))] += 1
            operations[str((row.get("macro_action") or {}).get("operation"))] += 1
            flags.update(metrics.get("quality_flags") or [])
            removed_fractions.append(float(metrics["current_removed_fraction"]))
            added_fractions.append(float(metrics["next_added_fraction"]))
    temporary.replace(args.out)

    def quantiles(values: list[float]) -> dict[str, float]:
        if not values:
            return {}
        array = np.asarray(values, dtype=np.float64)
        return {
            "p05": float(np.quantile(array, 0.05)),
            "p50": float(np.quantile(array, 0.50)),
            "p95": float(np.quantile(array, 0.95)),
        }

    summary = {
        "schema": "cad_vla.point_delta_build_summary.v1",
        "source_manifest": args.manifest.resolve().as_posix(),
        "output_manifest": args.out.resolve().as_posix(),
        "input_rows_seen": len(rows) + len(missing_assets),
        "output_rows": len(results),
        "missing_assets": len(missing_assets),
        "missing_asset_examples": missing_assets[:20],
        "status": dict(statuses),
        "operations": dict(operations),
        "quality_flags": dict(flags),
        "current_removed_fraction": quantiles(removed_fractions),
        "next_added_fraction": quantiles(added_fractions),
        "parameters": {
            "spacing_multiplier": float(args.spacing_multiplier),
            "relative_distance_floor": float(args.relative_distance_floor),
            "normal_angle_degrees": float(args.normal_angle_degrees),
        },
    }
    summary_path = args.summary or args.out.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.strict and (missing_assets or flags.get("possible_coordinate_mismatch", 0)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
