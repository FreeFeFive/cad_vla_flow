#!/usr/bin/env python3
"""Bind the fixed-language contract to an already admitted same-part cache.

This is a cache conversion only.  It does not regenerate geometry, alter
targets, or train a model.  The source samepart cache contains the
FreeCAD-admitted counterfactual observations; this builder only adds the
language tensors required by the fixed-language 512 checkpoint and copies the
checkpoint's model spec, retaining the source panel provenance separately.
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
from minimal_cad.language import encode_fixed_scale_text, fixed_text_for_row


def _with_language(row: dict, language: dict) -> dict:
    result = dict(row)
    features = dict(row["features"])
    metadata = dict(row["metadata"])
    text = fixed_text_for_row(row)
    ids, mask = encode_fixed_scale_text(
        text, language["vocab"], int(language["max_tokens"])
    )
    features["language_token_ids"] = torch.tensor(ids, dtype=torch.long)
    features["language_token_mask"] = torch.tensor(mask, dtype=torch.bool)
    metadata["language_text"] = text
    metadata["language_contract"] = copy.deepcopy(language)
    result["features"] = features
    result["metadata"] = metadata
    return result


def build(source_cache: Path, contract_cache: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_dir}")
    source = torch.load(source_cache, map_location="cpu", weights_only=False)
    contract = torch.load(contract_cache, map_location="cpu", weights_only=False)
    if len(source.get("train", [])) != 96 or len(source.get("val", [])) != 16:
        raise ValueError("expected the admitted samepart128 cache with 96 train / 16 val rows")
    language = contract.get("spec", {}).get("language_contract")
    if not language:
        raise ValueError("contract cache has no language_contract")
    model_config = contract["spec"].get("model_config", {})
    if not model_config.get("use_language"):
        raise ValueError("contract cache is not language-enabled")

    result = {
        "schema": "cad_autonomous.language_fixed_scale_seen_part_cache.v1",
        "spec": copy.deepcopy(contract["spec"]),
        "initialization": copy.deepcopy(source.get("initialization")),
        "provenance": copy.deepcopy(source.get("provenance")),
        "source_cache": str(source_cache.resolve()),
        "source_cache_sha256": digest(source_cache),
        "contract_cache": str(contract_cache.resolve()),
        "contract_cache_sha256": digest(contract_cache),
        "train": [],
        "val": [],
    }
    # Keep the same-part panel marker out of the learned model contract.  The
    # evaluator explicitly ignores this provenance-only field when checking a
    # checkpoint/cache contract mismatch.
    result["spec"]["samepart_panel"] = copy.deepcopy(
        source.get("spec", {}).get("samepart_panel", source.get("provenance"))
    )
    for split in ("train", "val"):
        result[split] = [_with_language(row, language) for row in source[split]]

    output_dir.mkdir(parents=True, exist_ok=False)
    cache_path = output_dir / "cache.pt"
    torch.save(result, cache_path)
    text_distribution = {}
    for row in result["train"] + result["val"]:
        text = row["metadata"]["language_text"]
        text_distribution[text] = text_distribution.get(text, 0) + 1
    atomic_json(output_dir / "cache_report.json", {
        "schema": result["schema"],
        "status": "COMPLETE",
        "cache": str(cache_path.resolve()),
        "cache_sha256": digest(cache_path),
        "source_cache": str(source_cache.resolve()),
        "source_cache_sha256": digest(source_cache),
        "contract_cache": str(contract_cache.resolve()),
        "contract_cache_sha256": digest(contract_cache),
        "train_count": len(result["train"]),
        "val_count": len(result["val"]),
        "validation_scope": "previously_observed_same_part_counterfactual",
        "training_updates": 0,
        "geometry_and_targets_unchanged": True,
        "target_generation": "inherited_from_freecad_admitted_samepart128",
        "language_contract": language,
        "text_distribution": text_distribution,
        "sources": source_hashes(ROOT),
    })
    print({
        "status": "COMPLETE",
        "cache": str(cache_path),
        "train": len(result["train"]),
        "val": len(result["val"]),
        "validation_scope": "previously_observed_same_part_counterfactual",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--contract-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.source_cache, args.contract_cache, args.output_dir)


if __name__ == "__main__":
    main()
