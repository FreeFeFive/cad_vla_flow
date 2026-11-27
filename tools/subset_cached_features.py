#!/usr/bin/env python3
"""Create a bounded cache while preserving an existing subset as a prefix."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def selected_indices(source_count: int, base: list[int], target: int) -> list[int]:
    if len(base) > target:
        raise ValueError(f"existing subset has {len(base)} rows, target is {target}")
    if len(set(base)) != len(base) or any(i < 0 or i >= source_count for i in base):
        raise ValueError("existing subset indices are not unique and in range")
    extra = [i for i in range(source_count) if i not in set(base)]
    return base + extra[: target - len(base)]


def sample_id(row: dict) -> str:
    metadata = row.get("metadata", {})
    return str(metadata.get("sample_id", metadata.get("source_sample_id", "")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=448)
    parser.add_argument("--val-count", type=int, default=64)
    args = parser.parse_args()
    if args.output_cache.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_cache}")
    if args.train_count < 1 or args.val_count < 1:
        raise ValueError("target counts must be positive")

    source = torch.load(args.source_cache, map_location="cpu", weights_only=False, mmap=True)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if source.get("schema") not in ("cad_vla_flow.frozen_cache.v3", "cad_vla_flow.frozen_cache.v2",
                                     "cad_sketch.frozen_c_cache.v1"):
        raise ValueError(f"unexpected cache schema: {source.get('schema')}")

    chosen = {}
    for split, target in (("train", args.train_count), ("val", args.val_count)):
        base = [int(index) for index in selection["source_indices"][split]]
        indices = selected_indices(len(source[split]), base, target)
        rows = [source[split][index] for index in indices]
        expected = [str(row["sample_id"]) for row in selection["rows"][split]]
        actual = [sample_id(row) for row in rows[: len(expected)]]
        if expected != actual:
            raise ValueError(f"{split} prefix does not match the existing 128-row selection")
        chosen[split] = rows

    output = dict(source)
    output["train"] = chosen["train"]
    output["val"] = chosen["val"]
    output["subset_provenance"] = {
        "schema": "cad_autonomous.cache_subset.v1",
        "source_cache": str(args.source_cache.resolve()),
        "source_cache_sha256": digest(args.source_cache),
        "selection": str(args.selection.resolve()),
        "selection_sha256": digest(args.selection),
        "preserved_prefix": {"train": len(selection["rows"]["train"]),
                              "val": len(selection["rows"]["val"])},
        "indices": {
            "train": [int(index) for index in selection["source_indices"]["train"]],
            "val": [int(index) for index in selection["source_indices"]["val"]],
        },
        "counts": {"train": args.train_count, "val": args.val_count},
    }
    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_cache.with_suffix(args.output_cache.suffix + ".tmp")
    torch.save(output, temporary)
    os.replace(temporary, args.output_cache)
    report = dict(status="COMPLETE", train_count=len(chosen["train"]),
                  val_count=len(chosen["val"]), sha256=digest(args.output_cache),
                  source_cache=str(args.source_cache.resolve()),
                  selection=str(args.selection.resolve()),
                  preserved_prefix={"train": len(selection["rows"]["train"]),
                                    "val": len(selection["rows"]["val"])})
    report_path = args.output_cache.with_name("cache_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
