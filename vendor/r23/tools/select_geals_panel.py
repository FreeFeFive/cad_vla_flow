#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-tsv", type=Path, required=True)
    parser.add_argument("--rows-per-split", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260816)
    return parser.parse_args()


def source_name(row: dict[str, Any]) -> str:
    for key in ("source_dataset", "dataset_source", "dataset"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    provenance = row.get("source_provenance")
    if isinstance(provenance, dict):
        value = provenance.get("dataset")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unspecified"


def operation_name(row: dict[str, Any]) -> str:
    for key in ("target_action", "macro_action", "strict_action", "action_schema", "action"):
        value = row.get(key)
        if isinstance(value, dict):
            operation = value.get("operation")
            if isinstance(operation, str) and operation.strip():
                return operation.strip()
    operation = row.get("operation")
    return operation.strip() if isinstance(operation, str) and operation.strip() else "unspecified"


def stable_key(seed: int, split: str, index: int, row: dict[str, Any]) -> str:
    identity = row.get("transition_id") or row.get("sample_id") or row.get("design_id") or index
    return hashlib.sha256(f"{seed}\0{split}\0{identity}\0{index}".encode()).hexdigest()


def choose(rows: list[dict[str, Any]], split: str, count: int, seed: int) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        buckets[source_name(row)][operation_name(row)].append(index)
    for source, operations in buckets.items():
        for operation, indices in operations.items():
            indices.sort(key=lambda index: stable_key(seed, split, index, rows[index]))

    source_order = sorted(buckets)
    operation_cursor = {source: 0 for source in source_order}
    selected: list[int] = []
    selected_set: set[int] = set()
    while len(selected) < min(count, len(rows)):
        made_progress = False
        for source in source_order:
            operations = sorted(buckets[source])
            if not operations:
                continue
            for offset in range(len(operations)):
                cursor = (operation_cursor[source] + offset) % len(operations)
                operation = operations[cursor]
                available = buckets[source][operation]
                while available and available[0] in selected_set:
                    available.pop(0)
                if not available:
                    continue
                index = available.pop(0)
                selected.append(index)
                selected_set.add(index)
                operation_cursor[source] = (cursor + 1) % len(operations)
                made_progress = True
                break
            if len(selected) >= min(count, len(rows)):
                break
        if not made_progress:
            break

    return [{
        "split": split,
        "row_index": index,
        "source_dataset": source_name(rows[index]),
        "operation": operation_name(rows[index]),
        "sample_id": str(rows[index].get("transition_id") or rows[index].get("sample_id") or index),
    } for index in selected]


def main() -> None:
    args = parse_args()
    if args.rows_per_split <= 0:
        raise ValueError("rows-per-split must be positive")
    selected: list[dict[str, Any]] = []
    available: dict[str, int] = {}
    for split in ("val", "test"):
        path = args.dataset_root.resolve() / f"{split}.canonical.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        available[split] = len(rows)
        selected.extend(choose(rows, split, args.rows_per_split, args.seed))
    expected = 2 * args.rows_per_split
    if len(selected) != expected:
        raise RuntimeError(f"selected {len(selected)} rows, expected {expected}")

    payload = {
        "schema": "cad_vla_flow.q64_best1100_closed_loop_panel.v1",
        "status": "PASS",
        "selection": "deterministic source-balanced, then operation-round-robin",
        "seed": args.seed,
        "rows_per_split": args.rows_per_split,
        "available_rows": available,
        "selected_rows": selected,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["split\trow_index\tsource_dataset\toperation\tsample_id"]
    for item in selected:
        values = [str(item[key]).replace("\t", " ").replace("\n", " ") for key in (
            "split", "row_index", "source_dataset", "operation", "sample_id"
        )]
        lines.append("\t".join(values))
    args.output_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "selected": len(selected)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
