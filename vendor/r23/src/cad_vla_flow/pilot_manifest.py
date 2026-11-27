"""Fail-closed JSONL utilities for the design-isolated multi-part pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA = "cad_vla_flow.pilot_manifest_audit.v1"


def _read_rows(path: Path) -> list[dict[str, Any]]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: row is not an object")
            transition_id = str(row.get("transition_id") or row.get("sample_id") or "")
            if not transition_id:
                raise ValueError(f"{path}:{line_number}: transition/sample id is missing")
            if transition_id in seen:
                raise ValueError(f"{path}: duplicate transition id {transition_id!r}")
            seen.add(transition_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"manifest contains no rows: {path}")
    return rows


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(
                    json.dumps(
                        dict(row),
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _design_id(row: Mapping[str, Any]) -> str:
    for key in ("pilot_design_id", "design_id", "document_id", "fusion_design_id"):
        value = row.get(key)
        if value is not None and str(value):
            return str(value)
    raise ValueError(
        "pilot row has no explicit pilot_design_id; refusing a split audit based "
        "on a transition-id heuristic"
    )


def shard_manifest(
    source: Path,
    output_dir: Path,
    *,
    rows_per_shard: int,
    prefix: str,
) -> list[Path]:
    if rows_per_shard <= 0:
        raise ValueError("rows_per_shard must be positive")
    rows = _read_rows(source)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob(f"{prefix}_*.jsonl"))
    if existing:
        raise FileExistsError(
            f"shard output is not empty; refusing to mix runs: {existing[0]}"
        )
    paths: list[Path] = []
    for index, start in enumerate(range(0, len(rows), rows_per_shard)):
        path = output_dir / f"{prefix}_{index:04d}.jsonl"
        _atomic_jsonl(path, rows[start : start + rows_per_shard])
        paths.append(path)
    return paths


def merge_manifests(
    sources: Iterable[Path],
    destination: Path,
    *,
    expected_rows: int,
) -> int:
    source_paths = [Path(path).resolve() for path in sources]
    if not source_paths:
        raise ValueError("no shard manifests were supplied")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source in source_paths:
        for row in _read_rows(source):
            transition_id = str(row.get("transition_id") or row.get("sample_id"))
            if transition_id in seen:
                raise ValueError(
                    f"transition {transition_id!r} occurs in more than one shard"
                )
            seen.add(transition_id)
            rows.append(row)
    if len(rows) != expected_rows:
        raise ValueError(
            f"merged manifest row count differs: actual={len(rows)}, expected={expected_rows}"
        )
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite committed manifest: {destination}")
    _atomic_jsonl(destination, rows)
    return len(rows)


def audit_splits(
    manifests: Mapping[str, Path],
    expected_rows: Mapping[str, int],
    *,
    max_per_design: int,
    expected_designs: Mapping[str, int] | None = None,
    exact_per_design: int | None = None,
) -> dict[str, Any]:
    if max_per_design <= 0:
        raise ValueError("max_per_design must be positive")
    if exact_per_design is not None:
        if exact_per_design <= 0:
            raise ValueError("exact_per_design must be positive")
        if exact_per_design > max_per_design:
            raise ValueError("exact_per_design cannot exceed max_per_design")
    report: dict[str, Any] = {"schema": SCHEMA, "status": "PASS", "splits": {}}
    split_designs: dict[str, set[str]] = {}
    all_transitions: set[str] = set()
    for split in ("train", "val", "test"):
        rows = _read_rows(manifests[split])
        if len(rows) != expected_rows[split]:
            raise ValueError(
                f"{split} row count differs: actual={len(rows)}, expected={expected_rows[split]}"
            )
        counts: dict[str, int] = {}
        operations: dict[str, int] = {}
        for row in rows:
            transition_id = str(row.get("transition_id") or row.get("sample_id"))
            if transition_id in all_transitions:
                raise ValueError(f"transition leaks across splits: {transition_id}")
            all_transitions.add(transition_id)
            design = _design_id(row)
            counts[design] = counts.get(design, 0) + 1
            operation = str(
                row.get("pilot_operation")
                or (row.get("action") or {}).get("operation")
                or (row.get("target") or {}).get("operation")
                or "unknown"
            )
            operations[operation] = operations.get(operation, 0) + 1
        excessive = {key: value for key, value in counts.items() if value > max_per_design}
        if excessive:
            raise ValueError(f"{split} exceeds max_per_design: {excessive}")
        if expected_designs is not None:
            expected_design_count = int(expected_designs[split])
            if len(counts) != expected_design_count:
                raise ValueError(
                    f"{split} design count differs: actual={len(counts)}, "
                    f"expected={expected_design_count}"
                )
        if exact_per_design is not None:
            inexact = {
                key: value
                for key, value in counts.items()
                if value != exact_per_design
            }
            if inexact:
                raise ValueError(
                    f"{split} does not have exactly {exact_per_design} "
                    f"transition(s) per design: {inexact}"
                )
        split_designs[split] = set(counts)
        report["splits"][split] = {
            "manifest": manifests[split].resolve().as_posix(),
            "row_count": len(rows),
            "design_count": len(counts),
            "max_transitions_per_design": max(counts.values()),
            "exact_transitions_per_design": exact_per_design,
            "operation_counts": dict(sorted(operations.items())),
        }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(split_designs[left] & split_designs[right])
        if overlap:
            raise ValueError(f"design leakage between {left}/{right}: {overlap}")
    report["total_rows"] = len(all_transitions)
    report["total_designs"] = sum(len(value) for value in split_designs.values())
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    shard = subparsers.add_parser("shard")
    shard.add_argument("--input", type=Path, required=True)
    shard.add_argument("--output-dir", type=Path, required=True)
    shard.add_argument("--rows-per-shard", type=int, default=8)
    shard.add_argument("--prefix", default="shard")

    merge = subparsers.add_parser("merge")
    merge.add_argument("--input-dir", type=Path, required=True)
    merge.add_argument("--pattern", default="*.surrogate.jsonl")
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--expected-rows", type=int, required=True)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--train", type=Path, required=True)
    audit.add_argument("--val", type=Path, required=True)
    audit.add_argument("--test", type=Path, required=True)
    audit.add_argument("--expected-train", type=int, default=24)
    audit.add_argument("--expected-val", type=int, default=8)
    audit.add_argument("--expected-test", type=int, default=8)
    audit.add_argument("--expected-train-designs", type=int)
    audit.add_argument("--expected-val-designs", type=int)
    audit.add_argument("--expected-test-designs", type=int)
    audit.add_argument("--max-per-design", type=int, default=1)
    audit.add_argument("--exact-per-design", type=int, default=1)
    audit.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "shard":
        paths = shard_manifest(
            args.input,
            args.output_dir,
            rows_per_shard=args.rows_per_shard,
            prefix=args.prefix,
        )
        print(json.dumps({"status": "PASS", "shards": [p.as_posix() for p in paths]}))
        return
    if args.command == "merge":
        sources = sorted(args.input_dir.glob(args.pattern))
        count = merge_manifests(
            sources, args.output, expected_rows=args.expected_rows
        )
        print(json.dumps({"status": "PASS", "rows": count, "output": args.output.as_posix()}))
        return
    expected_design_values = (
        args.expected_train_designs,
        args.expected_val_designs,
        args.expected_test_designs,
    )
    if any(value is not None for value in expected_design_values) and not all(
        value is not None for value in expected_design_values
    ):
        raise ValueError(
            "expected train/val/test design counts must be provided together"
        )
    report = audit_splits(
        {"train": args.train, "val": args.val, "test": args.test},
        {
            "train": args.expected_train,
            "val": args.expected_val,
            "test": args.expected_test,
        },
        max_per_design=args.max_per_design,
        expected_designs=(
            {
                "train": args.expected_train_designs,
                "val": args.expected_val_designs,
                "test": args.expected_test_designs,
            }
            if all(value is not None for value in expected_design_values)
            else None
        ),
        exact_per_design=args.exact_per_design,
    )
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite split audit: {args.output}")
    _atomic_jsonl(args.output, [report])
    print(json.dumps({"status": "PASS", "report": args.output.as_posix()}))


if __name__ == "__main__":
    main()
