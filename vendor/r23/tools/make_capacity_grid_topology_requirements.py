#!/usr/bin/env python3
"""Materialize the exact train/val rows whose BRep topology the grid will read."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

try:
    from make_capacity_data_grid import nested_order
except ModuleNotFoundError:  # package-style unit tests
    from tools.make_capacity_data_grid import nested_order


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--data-sizes", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-metadata", type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"non-object row in {path}:{line_number}")
        rows.append(value)
    return rows


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sample_id(row: dict[str, Any]) -> str:
    value = row.get("sample_id") or row.get("transition_id")
    if not isinstance(value, str) or not value:
        raise ValueError("canonical row has no sample_id")
    return value


def main() -> None:
    args = parse_args()
    sizes = sorted(set(int(value) for value in args.data_sizes))
    if not sizes or sizes[0] <= 0:
        raise ValueError("data sizes must be positive")
    root = args.dataset_root.resolve()
    train_rows = read_jsonl(root / "train.canonical.jsonl")
    val_rows = read_jsonl(root / "val.canonical.jsonl")
    maximum = sizes[-1]
    if maximum > len(train_rows):
        raise ValueError("largest requested subset exceeds train split")
    train_indices = nested_order(train_rows, int(args.seed))[:maximum]
    selected_train = [train_rows[index] for index in train_indices]
    required = selected_train + val_rows
    identifiers = [sample_id(row) for row in required]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("topology requirements contain duplicate sample ids")
    manifest_text = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in required
    )
    atomic_text(args.output_manifest.resolve(), manifest_text)
    manifest_sha = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    ids_sha = hashlib.sha256(
        json.dumps(identifiers, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema": "cad_vla_flow.capacity_grid_topology_requirements.v1",
        "status": "PASS",
        "dataset_root": root.as_posix(),
        "selection_policy": "nested_source_operation_round_robin_v1",
        "seed": int(args.seed),
        "data_sizes": sizes,
        "maximum_train_rows": maximum,
        "validation_rows": len(val_rows),
        "required_rows": len(required),
        "required_sample_ids": identifiers,
        "required_sample_ids_sha256": ids_sha,
        "manifest": args.output_manifest.resolve().as_posix(),
        "manifest_sha256": manifest_sha,
    }
    atomic_text(
        args.output_metadata.resolve(),
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    print(json.dumps({
        "status": "PASS",
        "maximum_train_rows": maximum,
        "validation_rows": len(val_rows),
        "required_rows": len(required),
        "manifest": args.output_manifest.resolve().as_posix(),
        "metadata": args.output_metadata.resolve().as_posix(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
