#!/usr/bin/env python3
"""Filter an autonomous cache to trajectories of one declared length."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest, source_hashes


def row_trajectory_id(row: dict) -> str | None:
    metadata = row.get("metadata") or {}
    dagger = metadata.get("dagger") or {}
    audit = dagger.get("oracle_audit") or {}
    value = audit.get("trajectory_id", metadata.get("trajectory_id"))
    return str(value) if value is not None else None


def select_rows(source: dict, selection: dict, length: int,
                max_trajectories: int = 0) -> tuple[list[dict], dict]:
    if selection.get("status") != "COMPLETE" or "trajectories" not in selection:
        raise ValueError("selection must be a completed multi-trajectory receipt")
    trajectories = [row for row in selection["trajectories"] if int(row["length"]) == length]
    if max_trajectories:
        trajectories = trajectories[:max_trajectories]
    if not trajectories:
        raise ValueError(f"selection contains no length-{length} trajectories")
    trajectory_ids = {str(row["trajectory_id"]) for row in trajectories}
    expected_base_ids = {
        str(item["sample_id"])
        for trajectory in trajectories
        for item in trajectory["rows"]
    }
    rows = [row for row in source["train"] if row_trajectory_id(row) in trajectory_ids]
    base_rows = [row for row in rows if not (row.get("metadata") or {}).get("dagger")]
    actual_base_ids = {
        str((row.get("metadata") or {}).get("source_sample_id")) for row in base_rows
    }
    if actual_base_ids != expected_base_ids or len(base_rows) != len(expected_base_ids):
        raise ValueError("cache base rows do not exactly match the selected trajectories")
    dagger_rows = [row for row in rows if (row.get("metadata") or {}).get("dagger")]
    dagger_positions: dict[str, int] = {}
    for row in dagger_rows:
        audit = row["metadata"]["dagger"]["oracle_audit"]
        position = str(int(audit["position"]) + 1)
        dagger_positions[position] = dagger_positions.get(position, 0) + 1
    report = {
        "trajectory_length": length,
        "trajectory_count": len(trajectories),
        "base_transition_count": len(base_rows),
        "dagger_state_count": len(dagger_rows),
        "dagger_state_count_by_step": dagger_positions,
        "train_count": len(rows),
        "val_count": len(rows),
        "validation_scope": "same_selected_rows_memorization_not_generalization",
    }
    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trajectory-length", type=int, default=3)
    parser.add_argument("--max-trajectories", type=int, default=0,
                        help="smoke-only complete-trajectory cap; 0 keeps every match")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    if args.trajectory_length < 2:
        parser.error("trajectory-length must be at least 2")
    if args.max_trajectories < 0:
        parser.error("max-trajectories must be nonnegative")
    for path in (args.source_cache, args.selection):
        if not path.is_file():
            raise FileNotFoundError(path)

    source = torch.load(args.source_cache, map_location="cpu", weights_only=False, mmap=True)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    rows, counts = select_rows(
        source, selection, args.trajectory_length, args.max_trajectories)
    payload = copy.copy(source)
    payload["train"] = rows
    payload["val"] = rows
    payload["trajectory_subset_provenance"] = {
        "schema": "cad_autonomous.trajectory_cache_subset.v1",
        **counts,
        "source_cache": str(args.source_cache.resolve()),
        "source_cache_sha256": digest(args.source_cache),
        "selection": str(args.selection.resolve()),
        "selection_sha256": digest(args.selection),
        "sources": source_hashes(ROOT),
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    destination = args.output_dir / "cache.pt"
    temporary = args.output_dir / "cache.pt.tmp"
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    report = {
        "status": "COMPLETE",
        **payload["trajectory_subset_provenance"],
        "cache": str(destination.resolve()),
        "cache_sha256": digest(destination),
        "cache_bytes": destination.stat().st_size,
    }
    atomic_json(args.output_dir / "cache_report.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
