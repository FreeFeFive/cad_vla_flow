#!/usr/bin/env python3
"""Add fixed family-style language tokens to a bounded single-step cache.

The source cache is preserved unchanged and only training text forms the
language vocabulary. Tensor payloads are shared in memory while serializing the
new cache so large runs do not require a full deep copy.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.language import (
    FIXED_SCALE_MAX_TOKENS,
    encode_fixed_scale_text,
    fixed_scale_contract,
    fixed_text_for_row,
)


def build(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing fixed-language cache: {output}")
    source_cache = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    train_count = len(source_cache.get("train", []))
    val_count = len(source_cache.get("val", []))
    if not (1 <= train_count <= 10000 and 1 <= val_count <= 127
            and train_count + val_count <= 10127):
        raise ValueError("fixed language builder requires train<=10000 and val<=127")
    result = dict(source_cache)
    result["spec"] = copy.deepcopy(source_cache["spec"])

    rows = list(source_cache["train"]) + list(source_cache["val"])
    texts = [fixed_text_for_row(row) for row in rows]
    language = fixed_scale_contract(texts[:train_count], FIXED_SCALE_MAX_TOKENS)
    language["vocab_source"] = "train_rows_only"
    model_config = result["spec"]["model_config"]
    model_config.update(
        use_language=True,
        language_vocab_size=len(language["vocab"]),
        language_max_tokens=FIXED_SCALE_MAX_TOKENS,
        language_layers=1,
    )
    result["spec"]["model_config"] = model_config
    result["spec"]["language_contract"] = language

    cursor = 0
    for split in ("train", "val"):
        updated_rows = []
        for row in source_cache[split]:
            text = texts[cursor]
            cursor += 1
            ids, mask = encode_fixed_scale_text(text, language["vocab"], FIXED_SCALE_MAX_TOKENS)
            updated = dict(row)
            updated["features"] = dict(row["features"])
            updated["features"]["language_token_ids"] = torch.tensor(ids, dtype=torch.long)
            updated["features"]["language_token_mask"] = torch.tensor(mask, dtype=torch.bool)
            updated["metadata"] = dict(row["metadata"])
            updated["metadata"]["language_text"] = text
            updated["metadata"]["language_contract"] = language
            updated_rows.append(updated)
            if cursor == 1 or cursor % 100 == 0 or cursor == len(rows):
                print(json.dumps({"event": "language_cached", "completed": cursor,
                                  "total": len(rows)}), flush=True)
        result[split] = updated_rows

    output.mkdir(parents=True, exist_ok=False)
    cache_path = output / "cache.pt"
    torch.save(result, cache_path)
    atomic_json(output / "cache_report.json", {
        "schema": "cad_autonomous.language_fixed_scale_cache.v1",
        "status": "COMPLETE",
        "source_cache": str(source.resolve()),
        "source_cache_sha256": digest(source),
        "cache": str(cache_path.resolve()),
        "cache_sha256": digest(cache_path),
        "train_count": len(result["train"]),
        "val_count": len(result["val"]),
        "language_contract": language,
        "target_and_observation_contract_unchanged": True,
        "text_distribution": {text: texts.count(text) for text in sorted(set(texts))},
        "sources": source_hashes(ROOT),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.source_cache, args.output_dir)


if __name__ == "__main__":
    main()
