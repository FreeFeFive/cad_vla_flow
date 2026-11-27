#!/usr/bin/env python3
"""Create an independent language-conditioned copy of the 32/4 cache."""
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
from minimal_cad.language import MAX_TOKENS, contract, encode_text, text_for_family, VOCAB


def build(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing language smoke: {output}")
    source_cache = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    result = copy.deepcopy(source_cache)
    result["spec"] = copy.deepcopy(source_cache["spec"])
    model_config = result["spec"]["model_config"]
    model_config.update(
        use_language=True,
        language_vocab_size=len(VOCAB),
        language_max_tokens=MAX_TOKENS,
        language_layers=1,
    )
    result["spec"]["model_config"] = model_config
    result["spec"]["language_contract"] = contract(MAX_TOKENS)
    for split in ("train", "val"):
        for row in result[split]:
            metadata = row["metadata"]
            text = text_for_family(metadata.get("sketch_family"))
            ids, mask = encode_text(text, MAX_TOKENS)
            row["features"] = dict(row["features"])
            row["features"]["language_token_ids"] = torch.tensor(ids, dtype=torch.long)
            row["features"]["language_token_mask"] = torch.tensor(mask, dtype=torch.bool)
            metadata["language_text"] = text
            metadata["language_contract"] = contract(MAX_TOKENS)
    output.mkdir(parents=True, exist_ok=False)
    cache_path = output / "cache.pt"
    torch.save(result, cache_path)
    atomic_json(output / "cache_report.json", {
        "schema": "cad_autonomous.language_smoke_cache.v1",
        "status": "COMPLETE",
        "source_cache": str(source.resolve()),
        "source_cache_sha256": digest(source),
        "cache": str(cache_path.resolve()),
        "cache_sha256": digest(cache_path),
        "train_count": len(result["train"]),
        "val_count": len(result["val"]),
        "language_contract": contract(MAX_TOKENS),
        "target_and_observation_contract_unchanged": True,
        "sources": source_hashes(ROOT),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.source_cache, args.output_dir)


if __name__ == "__main__":
    main()
