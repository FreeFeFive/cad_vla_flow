#!/usr/bin/env python3
"""Create a fresh bounded cache with frozen R20-C operation/pointer priors removed."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minimal_cad.io import digest, atomic_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing ablation root: {args.output_root}")
    source = torch.load(args.input, map_location="cpu", weights_only=False, mmap=True)
    train, val = source.get("train", []), source.get("val", [])
    if not 1 <= len(train) <= 32 or not 1 <= len(val) <= 4:
        raise ValueError("bounded ablation requires train<=32 and val<=4")
    payload = copy.deepcopy(source)
    removed = 0
    for row in (*payload["train"], *payload["val"]):
        for key in ("base_operation_logits", "base_pointer_logits"):
            removed += int(row["features"].pop(key, None) is not None)
    cache_dir = args.output_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=False)
    cache_path = cache_dir / "cache.pt"
    with cache_path.open("xb") as stream:
        torch.save(payload, stream)
    report = {
        "schema": "cad_sketch.no_r20c_prior_cache.v1",
        "status": "COMPLETE",
        "input_cache": str(args.input.resolve()),
        "input_cache_sha256": digest(args.input),
        "cache_path": str(cache_path.resolve()),
        "cache_sha256": digest(cache_path),
        "train_rows": len(train), "val_rows": len(val),
        "removed_fields": ["base_operation_logits", "base_pointer_logits"],
        "removed_field_instances": removed,
        "rl_enabled": False,
        "r20c_prior_enabled": False,
    }
    atomic_json(cache_dir / "cache_report.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
