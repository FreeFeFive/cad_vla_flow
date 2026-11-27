#!/usr/bin/env python3
"""Strictly tensorize uncached Zero2CAD rows and emit a filtered selection."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import load_cache
from minimal_cad.io import atomic_json, digest, source_hashes
from tools.prepare_zero2cad_full import _build_targets_row, _datasets, _read_rows


SCHEMA = "cad_autonomous.zero2cad_tensorized_selection.v1"


def reusable_ids(path: Path) -> set[str]:
    cache = load_cache(path, train_limit=10000, val_limit=500)
    return {
        str((row.get("metadata") or {}).get("source_sample_id")
            or (row.get("metadata") or {}).get("sample_id"))
        for split in ("train", "val")
        for row in cache[split]
    }


def quarantine_record(index: int, row: Mapping[str, Any], error: Exception) -> dict[str, Any]:
    return {
        "index": index,
        "sample_id": str(row.get("sample_id") or ""),
        "design_id": str(row.get("design_id") or ""),
        "error_type": type(error).__name__,
        "error": str(error),
        "source_row": dict(row),
    }


def write_rows(path: Path, rows: list[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--reuse-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    for name in ("selection.json", "source_config.json", "subset.json", "spec.json",
                 "train.jsonl", "val.jsonl", "pointercad_brep_index.json"):
        if not (args.selection_dir / name).is_file():
            raise FileNotFoundError(args.selection_dir / name)
    if not args.reuse_cache.is_file():
        raise FileNotFoundError(args.reuse_cache)

    selection = json.loads((args.selection_dir / "selection.json").read_text(encoding="utf-8"))
    if selection.get("status") != "SELECTED":
        raise ValueError("source Zero2CAD selection is incomplete")
    spec = json.loads((args.selection_dir / "spec.json").read_text(encoding="utf-8"))
    source_rows = {split: _read_rows(args.selection_dir / f"{split}.jsonl")
                   for split in ("train", "val")}
    reusable = reusable_ids(args.reuse_cache)
    _, _, _, split_datasets = _datasets(args.selection_dir)

    admitted: dict[str, list[dict]] = {"train": [], "val": []}
    quarantined = []
    error_counts: Counter[str] = Counter()
    checked = reused = 0
    started = time.monotonic()
    for split in ("train", "val"):
        dataset = split_datasets[split]
        for index, row in enumerate(source_rows[split]):
            sample_id = str(row["sample_id"])
            if sample_id in reusable:
                admitted[split].append(row)
                reused += 1
            else:
                checked += 1
                try:
                    original, _, target_row = _build_targets_row(dataset, index, spec)
                    if str(original["sample_id"]) != sample_id:
                        raise ValueError("dataset and selection sample identity differ")
                    if str(target_row["metadata"]["source_sample_id"]) != sample_id:
                        raise ValueError("target encoding changed sample identity")
                    admitted[split].append(row)
                except Exception as error:
                    quarantined.append({
                        "split": split,
                        **quarantine_record(index, row, error),
                    })
                    error_counts[type(error).__name__] += 1
            completed = index + 1
            if completed % 100 == 0 or completed == len(source_rows[split]):
                print(json.dumps({
                    "event": "zero2cad_tensorization_audit",
                    "split": split,
                    "completed": completed,
                    "total": len(source_rows[split]),
                    "admitted": len(admitted[split]),
                    "quarantined": sum(value["split"] == split for value in quarantined),
                }), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    output_paths = {split: args.output_dir / f"{split}.jsonl" for split in ("train", "val")}
    for split, path in output_paths.items():
        write_rows(path, admitted[split])
    write_rows(args.output_dir / "quarantine.jsonl", quarantined)

    pointer_index = args.selection_dir / "pointercad_brep_index.json"
    config = json.loads((args.selection_dir / "source_config.json").read_text(encoding="utf-8"))
    config["data"].update({
        "train_manifest": str(output_paths["train"].resolve()),
        "val_manifest": str(output_paths["val"].resolve()),
        "max_train_rows": len(admitted["train"]),
        "max_val_rows": len(admitted["val"]),
        "pointercad_brep_index": str(pointer_index.resolve()),
        "smoke_subset_receipt": str((args.output_dir / "subset.json").resolve()),
    })
    atomic_json(args.output_dir / "source_config.json", config)

    subset = json.loads((args.selection_dir / "subset.json").read_text(encoding="utf-8"))
    for split in ("train", "val"):
        subset["selected"][split].update({
            "path": str(output_paths[split].resolve()),
            "rows": len(admitted[split]),
            "sha256": digest(output_paths[split]),
            "sample_ids": [str(row["sample_id"]) for row in admitted[split]],
        })
    subset["cache_indices"]["pointercad_brep_index"]["path"] = str(pointer_index.resolve())
    atomic_json(args.output_dir / "subset.json", subset)

    output_selection = copy.deepcopy(selection)
    output_selection.update({
        "schema": SCHEMA,
        "counts": {split: len(admitted[split]) for split in ("train", "val")},
        "design_counts": {
            split: len({str(row["design_id"]) for row in admitted[split]})
            for split in ("train", "val")
        },
        "tensorization_audit": {
            "source_counts": {split: len(source_rows[split]) for split in ("train", "val")},
            "reused_rows": reused,
            "new_rows_checked": checked,
            "quarantined_rows": len(quarantined),
            "error_counts": dict(sorted(error_counts.items())),
            "surrogate_substitution_used": False,
        },
    })
    atomic_json(args.output_dir / "selection.json", output_selection)
    atomic_json(args.output_dir / "spec.json", spec)
    report = {
        "schema": SCHEMA,
        "status": "PASS",
        "source_selection": str(args.selection_dir.resolve()),
        "source_selection_sha256": digest(args.selection_dir / "selection.json"),
        "reuse_cache": str(args.reuse_cache.resolve()),
        "reuse_cache_sha256": digest(args.reuse_cache),
        "source_counts": {split: len(source_rows[split]) for split in ("train", "val")},
        "admitted_counts": {split: len(admitted[split]) for split in ("train", "val")},
        "reused_rows": reused,
        "new_rows_checked": checked,
        "quarantined_rows": len(quarantined),
        "error_counts": dict(sorted(error_counts.items())),
        "elapsed_seconds": time.monotonic() - started,
        "sources": source_hashes(ROOT),
    }
    atomic_json(args.output_dir / "tensorization_report.json", report)
    print(f"ZERO2CAD_TENSORIZATION_AUDIT_COMPLETE={args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
