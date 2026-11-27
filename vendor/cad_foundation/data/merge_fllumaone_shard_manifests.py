"""Merge per-shard FllumaOne manifests into canonical train/val/test files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def count_jsonl(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def merge_kind(manifest_dir: Path, split: str, kind: str, num_shards: int, out_path: Path) -> dict[str, int | str]:
    inputs = [
        manifest_dir / f"fllumaone_{split}_{kind}_shard{index:04d}_of_{num_shards:04d}.jsonl"
        for index in range(num_shards)
    ]
    missing = [path.as_posix() for path in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing shard manifests for {split}/{kind}: {missing[:5]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with out_path.open("w", encoding="utf-8") as out_f:
        for path in inputs:
            with path.open("r", encoding="utf-8") as in_f:
                for line in in_f:
                    if line.strip():
                        out_f.write(line)
                        rows += 1
    return {"out": out_path.as_posix(), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=Path("/data1/LFM_data/fllumaone_fusion_format/manifests"))
    parser.add_argument("--splits", type=str, default="train,val,test")
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    payload: dict[str, dict[str, dict[str, int | str]]] = {}
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        payload[split] = {}
        for kind in ("states", "transitions"):
            out_path = args.manifest_dir / f"fllumaone_{split}_{kind}.jsonl"
            payload[split][kind] = merge_kind(args.manifest_dir, split, kind, args.num_shards, out_path)

    summary_path = args.manifest_dir / "fllumaone_merged_manifest_summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"saved_summary={summary_path}")


if __name__ == "__main__":
    main()
