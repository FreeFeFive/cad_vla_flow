"""Attach next-state/effect supervision to a CAD-VLA manifest.

Ground-truth CAD histories are executable positive transitions.  This utility
adds geometry-progress labels once, offline, so the candidate value/effect head
does not perform expensive point-cloud matching in every training worker.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from cad_foundation.vla.io import deterministic_sample, iter_jsonl, load_point_cloud, resolve_path


def _chamfer(source: np.ndarray, target: np.ndarray, chunk: int = 128) -> float:
    if source.shape[0] == 0 or target.shape[0] == 0:
        return 1.0

    def directed(left: np.ndarray, right: np.ndarray) -> float:
        values: list[np.ndarray] = []
        for start in range(0, left.shape[0], chunk):
            block = left[start:start + chunk]
            squared = ((block[:, None, :] - right[None, :, :]) ** 2).sum(axis=-1)
            values.append(np.sqrt(np.maximum(squared.min(axis=1), 0.0)))
        return float(np.concatenate(values).mean())

    return 0.5 * (directed(source, target) + directed(target, source))


def _bbox_distance(source: np.ndarray, target: np.ndarray, scale: float) -> float:
    if source.shape[0] == 0 or target.shape[0] == 0:
        return 1.0
    source_box = np.concatenate([source.min(axis=0), source.max(axis=0)])
    target_box = np.concatenate([target.min(axis=0), target.max(axis=0)])
    return float(np.linalg.norm(source_box - target_box) / max(scale, 1.0e-8))


def augment_row(row: dict[str, Any], roots: list[Path], num_points: int) -> dict[str, Any]:
    current_path = resolve_path((row.get("current") or {}).get("point_path"), roots)
    next_path = resolve_path((row.get("next") or {}).get("point_path"), roots)
    goal_path = resolve_path((row.get("goal") or {}).get("point_path"), roots)
    if goal_path is None or not goal_path.exists() or next_path is None or not next_path.exists():
        row["effect_target"] = {
            "execution_success": 0.0,
            "constraint_satisfaction": 0.0,
            "program_cost": len(row.get("target_sequence") or []) / 100.0,
            "score": -5.0,
            "source": "missing_next_or_goal_asset",
        }
        return row
    goal = load_point_cloud(goal_path)
    next_points = load_point_cloud(next_path)
    current = load_point_cloud(current_path) if current_path is not None and current_path.exists() else np.empty((0, 3), np.float32)
    goal_sample, _ = deterministic_sample(goal, num_points, f"{row.get('sample_id')}:effect:goal")
    next_sample, _ = deterministic_sample(next_points, num_points, f"{row.get('sample_id')}:effect:next")
    current_sample, _ = deterministic_sample(current, num_points, f"{row.get('sample_id')}:effect:current")
    low = goal_sample.min(axis=0)
    high = goal_sample.max(axis=0)
    scale = max(float(np.linalg.norm(high - low)), 1.0e-8)
    current_distance = _chamfer(current_sample, goal_sample) / scale if current.shape[0] else 1.0
    next_distance = _chamfer(next_sample, goal_sample) / scale
    bbox_distance = _bbox_distance(next_sample, goal_sample, scale)
    improvement = current_distance - next_distance
    program_cost = len(row.get("target_sequence") or []) / 100.0
    score = 2.0 + 4.0 * improvement - 4.0 * next_distance - bbox_distance - 0.05 * program_cost
    if not math.isfinite(score):
        score = -5.0
    row["effect_target"] = {
        "execution_success": 1.0,
        "goal_improvement": float(improvement),
        "goal_distance_before": float(current_distance),
        "goal_distance_after": float(next_distance),
        "bbox_distance_after": float(bbox_distance),
        "constraint_satisfaction": 1.0,
        "program_cost": float(program_cost),
        "score": float(score),
        "source": "demonstration_next_state_geometry",
    }
    return row


def _batches(rows, size: int):
    iterator = iter(rows)
    while True:
        batch = list(islice(iterator, size))
        if not batch:
            return
        yield batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Add offline effect/value targets to CAD-VLA rows")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append", default=[])
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--batch-rows",
        type=int,
        default=256,
        help="Maximum rows held in memory while augmenting a large manifest.",
    )
    args = parser.parse_args()
    roots = [args.manifest.parent, Path.cwd(), *[path.resolve() for path in args.root]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    rows_written = 0
    with_effect_target = 0
    with ThreadPoolExecutor(max_workers=max(int(args.workers), 1)) as pool:
        with temporary.open("w", encoding="utf-8") as stream:
            for batch in _batches(iter_jsonl(args.manifest), max(int(args.batch_rows), 1)):
                augmented = pool.map(
                    lambda row: augment_row(row, roots, int(args.num_points)),
                    batch,
                )
                for row in augmented:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    rows_written += 1
                    with_effect_target += int(bool(row.get("effect_target")))
    os.replace(temporary, args.out)
    print(json.dumps({
        "manifest": args.manifest.resolve().as_posix(),
        "out": args.out.resolve().as_posix(),
        "rows": rows_written,
        "with_effect_target": with_effect_target,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
