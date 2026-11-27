"""Deterministically partition CAD-VLA rows by episode without leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cad_foundation.vla.builders_common import manifest_stats
from cad_foundation.vla.io import iter_jsonl, write_json, write_jsonl


def bucket(episode_id: str, seed: int) -> float:
    digest = hashlib.sha1(f"{seed}:{episode_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a CAD-VLA manifest by episode ID")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-out", type=Path, required=True)
    parser.add_argument("--val-out", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    val_ratio = max(0.0, min(1.0, float(args.val_ratio)))
    train_rows = []
    val_rows = []
    for row in iter_jsonl(args.manifest.resolve()):
        episode = str(row.get("episode_id") or row.get("sample_id"))
        target = val_rows if bucket(episode, args.seed) < val_ratio else train_rows
        copied = dict(row)
        copied["split"] = "val" if target is val_rows else "train"
        target.append(copied)
    write_jsonl(args.train_out.resolve(), train_rows)
    write_jsonl(args.val_out.resolve(), val_rows)
    payload = {
        "train": manifest_stats(train_rows),
        "val": manifest_stats(val_rows),
        "seed": args.seed,
        "val_ratio": val_ratio,
    }
    if args.summary:
        write_json(args.summary.resolve(), payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
