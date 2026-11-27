"""Build a balanced scalar corpus for the multi-domain joint typed-FSQ v7."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable

import numpy as np

from cad_foundation.models.joint_typed_fsq import (
    JOINT_FSQ_VERSION,
    default_joint_group_names,
    group_specs,
    joint_group_name,
    stable_field_bucket,
)
from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.quantization import TypedScalarQuantizer
from cad_foundation.vla.schema import SequenceToken, TokenKind, geometry_slot_parts


class Reservoir:
    def __init__(self, capacity: int, rng: random.Random) -> None:
        self.capacity = int(capacity)
        self.rng = rng
        self.values = np.empty(self.capacity, dtype=np.float32)
        self.fields = np.empty(self.capacity, dtype=np.int64)
        self.size = 0
        self.seen = 0

    def add(self, value: float, field_id: int) -> None:
        self.seen += 1
        if self.size < self.capacity:
            index = self.size
            self.size += 1
        else:
            index = self.rng.randrange(self.seen)
            if index >= self.capacity:
                return
        self.values[index] = float(value)
        self.fields[index] = int(field_id)


def _binding(value: str) -> tuple[str, Path]:
    source, separator, path = str(value).partition("=")
    if not separator or not source or not path:
        raise argparse.ArgumentTypeError("manifest bindings must use SOURCE=/path/to/manifest.jsonl")
    return source.strip().lower(), Path(path).expanduser().resolve()


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "_", value.lower()).strip("_")


def iter_scalar_targets(row: dict[str, Any]) -> Iterable[tuple[str, str, float, float | None]]:
    sequence = [SequenceToken.from_json(item) for item in row.get("target_sequence") or []]
    pending_field: str | None = None
    pending_group: str | None = None
    for token in sequence:
        if token.kind is TokenKind.STATIC:
            parts = geometry_slot_parts(token.value)
            if parts is not None:
                pending_group, pending_field = parts
            else:
                pending_group = pending_field = None
            continue
        if token.kind is not TokenKind.GEOMETRY:
            pending_group = pending_field = None
            continue
        raw = token.raw if isinstance(token.raw, dict) else {}
        value = raw.get("value")
        if value is None:
            pending_group = pending_field = None
            continue
        numeric = float(value)
        if not math.isfinite(numeric):
            pending_group = pending_field = None
            continue
        group = str(token.aux or pending_group or "GENERIC")
        field = str(pending_field or raw.get("field") or "unknown")
        scale = raw.get("scale")
        yield group, field, numeric, float(scale) if scale is not None else None
        pending_group = pending_field = None


def build_split(
    *,
    bindings: list[tuple[str, Path]],
    split: str,
    out_dir: Path,
    capacity: int,
    field_hash_buckets: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(int(seed))
    quantizer = TypedScalarQuantizer()
    reservoirs: dict[tuple[str, str], Reservoir] = {}
    counters: Counter[str] = Counter()
    for fallback_source, manifest in bindings:
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        for row in iter_jsonl(manifest):
            source = str(row.get("dataset") or fallback_source).lower()
            counters[f"rows/{source}"] += 1
            for base_group, field, value, scale in iter_scalar_targets(row):
                try:
                    joint_group = joint_group_name(base_group, field)
                    normalized = quantizer.normalize(value, base_group, scale=scale)
                except (KeyError, ValueError, OverflowError):
                    counters[f"skipped/{source}/{base_group}"] += 1
                    continue
                key = (source, joint_group)
                bucket = reservoirs.setdefault(key, Reservoir(capacity, rng))
                bucket.add(normalized, stable_field_bucket(field, field_hash_buckets))
                counters[f"accepted/{source}/{joint_group}"] += 1

    entries: list[dict[str, Any]] = []
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for (source, group), bucket in sorted(reservoirs.items()):
        if bucket.size == 0:
            continue
        stem = f"{_safe_name(source)}__{_safe_name(group)}"
        values_path = split_dir / f"{stem}.values.npy"
        fields_path = split_dir / f"{stem}.fields.npy"
        np.save(values_path, bucket.values[: bucket.size])
        np.save(fields_path, bucket.fields[: bucket.size])
        entries.append(
            {
                "split": split,
                "source": source,
                "group": group,
                "values": values_path.relative_to(out_dir).as_posix(),
                "fields": fields_path.relative_to(out_dir).as_posix(),
                "samples": bucket.size,
                "seen": bucket.seen,
            }
        )
    return entries, dict(counters)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced Fusion/Zero joint-FSQ scalar corpus")
    parser.add_argument("--train-manifest", action="append", type=_binding, required=True)
    parser.add_argument("--val-manifest", action="append", type=_binding, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-train-per-source-group", type=int, default=250_000)
    parser.add_argument("--max-val-per-source-group", type=int, default=25_000)
    parser.add_argument("--field-hash-buckets", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260720)
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_entries, train_stats = build_split(
        bindings=args.train_manifest,
        split="train",
        out_dir=out_dir,
        capacity=args.max_train_per_source_group,
        field_hash_buckets=args.field_hash_buckets,
        seed=args.seed,
    )
    val_entries, val_stats = build_split(
        bindings=args.val_manifest,
        split="val",
        out_dir=out_dir,
        capacity=args.max_val_per_source_group,
        field_hash_buckets=args.field_hash_buckets,
        seed=args.seed + 1,
    )
    group_names = list(default_joint_group_names())
    metadata = {
        "schema": f"{JOINT_FSQ_VERSION}.corpus.v1",
        "field_hash_buckets": args.field_hash_buckets,
        "group_names": group_names,
        "group_specs": {name: spec.to_json() for name, spec in group_specs(group_names, 1000).items()},
        "entries": train_entries + val_entries,
        "stats": {"train": train_stats, "val": val_stats},
    }
    index = out_dir / "index.json"
    index.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"index": str(index), "train_buckets": len(train_entries), "val_buckets": len(val_entries)}, indent=2))


if __name__ == "__main__":
    main()
