#!/usr/bin/env python3
"""Build an independent 32/4 cache with varied natural-language CAD instructions.

The observations and all supervised targets are copied byte-for-byte from the
source cache. Only the optional language fields and model language contract are
added, so this is an isolated language-conditioning experiment.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.language import FREE_MAX_TOKENS, encode_free_text, free_contract, free_text_for_row


def build(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing free-language smoke: {output}")
    source_cache = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    result = copy.deepcopy(source_cache)
    result["spec"] = copy.deepcopy(source_cache["spec"])

    all_rows = list(result["train"]) + list(result["val"])
    texts = [free_text_for_row(row, variant=int(row["metadata"].get("row_index", i)))
             for i, row in enumerate(all_rows)]
    # Keep validation-only numeric tokens out of the vocabulary. Their text is
    # still present as the supplied instruction, but an unseen number maps to
    # <unk> instead of leaking a validation token identity through the cache
    # contract.
    language = free_contract(texts[:len(result["train"])], FREE_MAX_TOKENS)
    language["vocab_source"] = "train_rows_only"
    model_config = result["spec"]["model_config"]
    model_config.update(
        use_language=True,
        language_vocab_size=len(language["vocab"]),
        language_max_tokens=FREE_MAX_TOKENS,
        language_layers=1,
    )
    result["spec"]["model_config"] = model_config
    result["spec"]["language_contract"] = language

    cursor = 0
    for split in ("train", "val"):
        for row in result[split]:
            text = texts[cursor]
            cursor += 1
            ids, mask = encode_free_text(text, language["vocab"], FREE_MAX_TOKENS)
            row["features"] = dict(row["features"])
            row["features"]["language_token_ids"] = torch.tensor(ids, dtype=torch.long)
            row["features"]["language_token_mask"] = torch.tensor(mask, dtype=torch.bool)
            row["metadata"] = dict(row["metadata"])
            row["metadata"]["language_text"] = text
            row["metadata"]["language_contract"] = language

    output.mkdir(parents=True, exist_ok=False)
    cache_path = output / "cache.pt"
    torch.save(result, cache_path)
    atomic_json(output / "cache_report.json", {
        "schema": "cad_autonomous.language_free_smoke_cache.v1",
        "status": "COMPLETE",
        "source_cache": str(source.resolve()),
        "source_cache_sha256": digest(source),
        "cache": str(cache_path.resolve()),
        "cache_sha256": digest(cache_path),
        "train_count": len(result["train"]),
        "val_count": len(result["val"]),
        "language_contract": language,
        "target_and_observation_contract_unchanged": True,
        "text_examples": texts[:6],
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
