"""Merge completed Zero-to-CAD export shard manifests without loading them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil


def merge_kind(manifest_dir: Path, split: str, kind: str, num_shards: int) -> tuple[Path, int]:
    inputs = [
        manifest_dir / f"zero_to_cad_{split}_{kind}_shard_{index:05d}_of_{num_shards:05d}.jsonl"
        for index in range(num_shards)
    ]
    missing = [path for path in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Cannot merge {split}/{kind}; missing {len(missing)} shard files, first={missing[0]}"
        )
    output = manifest_dir / f"zero_to_cad_{split}_{kind}.jsonl"
    count = 0
    with output.open("wb") as destination:
        for path in inputs:
            with path.open("rb") as source:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
            with path.open("r", encoding="utf-8") as source:
                count += sum(1 for line in source if line.strip())
    return output, count


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Zero-to-CAD trajectory export shards.")
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--splits", type=str, default="train,val,test")
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    if args.num_shards <= 1:
        raise SystemExit("No merge is needed when num-shards <= 1")
    summary: dict[str, dict[str, object]] = {}
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        normalized = "val" if split.lower() in {"validation", "valid", "val"} else split.lower()
        summary[normalized] = {}
        for kind in ("traces", "states", "failures"):
            output, count = merge_kind(args.manifest_dir.resolve(), normalized, kind, args.num_shards)
            summary[normalized][kind] = {"path": output.as_posix(), "rows": count}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
