#!/usr/bin/env python3
"""Find checkpoint-seen four-step trajectories with real material changes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest
from tools.prepare_multistep32 import (DEFAULT_TEMPLATE_CACHE, PARENT, PARENT_TRAIN,
                                       _eligible, _loads, _material_change_mm3)


def _continuous(window: list[dict]) -> bool:
    steps = [int(row.get("step_index") or 0) for row in window]
    if any(right != left + 1 for left, right in zip(steps, steps[1:])):
        return False
    return all(
        str(left["original_next"]["step_path"]) == str(right["current"]["step_path"])
        for left, right in zip(window, window[1:])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template-cache", type=Path, default=DEFAULT_TEMPLATE_CACHE)
    parser.add_argument(
        "--scope", choices=("checkpoint-seen", "all-designs"),
        default="checkpoint-seen",
        help="restrict to designs in the template train split, or audit every source design",
    )
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--min-material-change-mm3", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--exclude-design", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not 2 <= args.steps <= 8 or not 1 <= args.limit <= 200:
        raise ValueError("steps must be 2..8 and limit 1..200")
    if not math.isfinite(args.min_material_change_mm3) or args.min_material_change_mm3 <= 0:
        raise ValueError("minimum material change must be finite and positive")

    seen = None
    if args.scope == "checkpoint-seen":
        template = torch.load(args.template_cache, map_location="cpu", weights_only=False, mmap=True)
        seen = {str(row["metadata"]["design_id"]) for row in template["train"]}
        seen -= set(args.exclude_design)
    grouped: dict[str, list[dict]] = {}
    scanned = 0
    admitted = 0
    with PARENT_TRAIN.open("rb") as stream:
        for line in stream:
            row = _loads(line)
            scanned += 1
            design = str(row["design_id"])
            if design in args.exclude_design or not _eligible(row):
                continue
            if seen is not None and design not in seen:
                continue
            grouped.setdefault(design, []).append(row)
            admitted += 1

    candidates = []
    consecutive_windows = 0
    state_continuous_windows = 0
    material_windows = 0
    for design, rows in grouped.items():
        rows.sort(key=lambda row: (int(row.get("step_index") or 0), str(row["sample_id"])))
        for offset in range(len(rows) - args.steps + 1):
            window = rows[offset:offset + args.steps]
            steps = [int(row.get("step_index") or 0) for row in window]
            if any(right != left + 1 for left, right in zip(steps, steps[1:])):
                continue
            consecutive_windows += 1
            if not _continuous(window):
                continue
            state_continuous_windows += 1
            changes = [_material_change_mm3(row) for row in window]
            if any(not math.isfinite(value) or value < args.min_material_change_mm3
                   for value in changes):
                continue
            material_windows += 1
            operations = [row["macro_action"]["operation"] for row in window]
            curves = [sorted(row["profile_target_statistics"]["curve_types"]) for row in window]
            candidates.append({
                "design_id": design,
                "start_step": int(window[0].get("step_index") or 0),
                "end_step": int(window[-1].get("step_index") or 0),
                "sample_ids": [str(row["sample_id"]) for row in window],
                "operations": operations,
                "curve_types": curves,
                "material_change_mm3": changes,
                "minimum_change_mm3": min(changes),
                "total_change_mm3": sum(changes),
                "operation_diversity": len(set(operations)),
                "curve_type_diversity": len({curve for values in curves for curve in values}),
            })
    candidates.sort(key=lambda row: (
        row["operation_diversity"], row["curve_type_diversity"],
        row["minimum_change_mm3"], row["total_change_mm3"],
    ), reverse=True)
    selected = candidates[:args.limit]
    report = {
        "schema": "cad_autonomous.multistep_candidate_audit.v1",
        "status": "COMPLETE",
        "source_manifest": str(PARENT_TRAIN),
        "source_manifest_sha256": digest(PARENT_TRAIN),
        "scope": args.scope,
        "template_cache": (str(args.template_cache.resolve())
                           if args.scope == "checkpoint-seen" else None),
        "template_cache_sha256": (digest(args.template_cache)
                                  if args.scope == "checkpoint-seen" else None),
        "checkpoint_seen_design_count": len(seen) if seen is not None else None,
        "rows_scanned": scanned,
        "eligible_seen_rows": admitted,
        "consecutive_windows": consecutive_windows,
        "state_continuous_windows": state_continuous_windows,
        "material_windows": material_windows,
        "candidate_count": len(candidates),
        "returned_count": len(selected),
        "steps": args.steps,
        "minimum_material_change_mm3": args.min_material_change_mm3,
        "excluded_designs": sorted(args.exclude_design),
        "candidates": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    print(json.dumps({key: report[key] for key in (
        "status", "rows_scanned", "eligible_seen_rows", "consecutive_windows",
        "state_continuous_windows", "material_windows", "candidate_count", "returned_count"
    )}, ensure_ascii=False), flush=True)
    for row in selected:
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
