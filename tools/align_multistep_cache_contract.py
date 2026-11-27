#!/usr/bin/env python3
"""Re-encode a sharded multi-step cache with the canonical training contract."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.language import encode_fixed_scale_text, fixed_text_for_row
from minimal_cad.sharded_cache import INDEX_SCHEMA
from tools.cache_fusion360_native_multistep_sharded import write_shard


SCHEMA = "cad_autonomous.aligned_multistep_cache.v1"
LANGUAGE_MODEL_KEYS = {
    "use_language", "language_vocab_size", "language_max_tokens", "language_layers",
}


def geometry_contract(spec: Mapping[str, Any]) -> dict[str, Any]:
    model = copy.deepcopy(dict(spec.get("model_config") or {}))
    for key in LANGUAGE_MODEL_KEYS:
        model.pop(key, None)
    return {
        "model_config": model,
        "capacity": copy.deepcopy(spec.get("capacity")),
        "capacity_schema": spec.get("capacity_schema"),
        "profile_contract": copy.deepcopy(spec.get("profile_contract")),
        "distance_contract": copy.deepcopy(spec.get("distance_contract")),
        "parameter_execution_contract": copy.deepcopy(spec.get("parameter_execution_contract")),
    }


def resolve_shard(index_path: Path, descriptor: Mapping[str, Any]) -> Path:
    path = Path(str(descriptor["path"]))
    return path.resolve() if path.is_absolute() else (index_path.parent / path).resolve()


def aligned_row(row: Mapping[str, Any], language: Mapping[str, Any]) -> dict[str, Any]:
    updated = {
        "features": dict(row["features"]),
        "targets": dict(row["targets"]),
        "metadata": copy.deepcopy(dict(row["metadata"])),
    }
    text = fixed_text_for_row(updated)
    ids, mask = encode_fixed_scale_text(
        text, list(language["vocab"]), int(language["max_tokens"]),
    )
    updated["features"]["language_token_ids"] = torch.tensor(ids, dtype=torch.long)
    updated["features"]["language_token_mask"] = torch.tensor(mask, dtype=torch.bool)
    updated["metadata"]["language_text"] = text
    updated["metadata"]["language_contract"] = copy.deepcopy(dict(language))
    source_row = updated["metadata"].get("source_row") or {}
    if "canonical_step_index" not in updated["metadata"]:
        value = source_row.get("step_index")
        if value is None:
            raise ValueError("multi-step row lacks canonical step index provenance")
        updated["metadata"]["canonical_step_index"] = int(value)
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", type=Path, required=True)
    parser.add_argument("--contract-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    for path in (args.source_index, args.contract_index):
        if not path.is_file():
            raise FileNotFoundError(path)
    source = json.loads(args.source_index.read_text(encoding="utf-8"))
    canonical = json.loads(args.contract_index.read_text(encoding="utf-8"))
    if any(payload.get("schema") != INDEX_SCHEMA or payload.get("status") != "COMPLETE"
           for payload in (source, canonical)):
        raise ValueError("both inputs must be complete sharded caches")
    if geometry_contract(source["spec"]) != geometry_contract(canonical["spec"]):
        raise ValueError("source and canonical geometry/model contracts differ")
    language = canonical["spec"].get("language_contract") or {}
    if language.get("schema") != "cad_autonomous.language_condition.fixed_scale.v1":
        raise ValueError("canonical cache has no fixed-language contract")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    split_reports = {}
    for split in ("train", "val"):
        output_descriptors = []
        completed = 0
        source_descriptors = source["splits"][split]["shards"]
        for descriptor in source_descriptors:
            path = resolve_shard(args.source_index, descriptor)
            if not path.is_file() or path.stat().st_size != int(descriptor["size_bytes"]):
                raise ValueError(f"source shard changed: {path}")
            if digest(path) != descriptor["sha256"]:
                raise ValueError(f"source shard hash changed: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            rows = payload.get("rows") or []
            if len(rows) != int(descriptor["rows"]):
                raise ValueError(f"source shard row count differs: {path}")
            converted = [aligned_row(row, language) for row in rows]
            output_descriptors.append(write_shard(
                args.output_dir, split, len(output_descriptors), converted,
            ))
            completed += len(converted)
            print(json.dumps({
                "event": "aligned_shard",
                "split": split,
                "shard": len(output_descriptors),
                "completed": completed,
                "total": int(source["splits"][split]["rows"]),
            }), flush=True)
        if completed != int(source["splits"][split]["rows"]):
            raise ValueError(f"aligned {split} row count differs")
        split_reports[split] = {
            "rows": completed,
            "reused_geometry_rows": completed,
            "language_reencoded_rows": completed,
            "shards": output_descriptors,
        }

    result = {
        "schema": INDEX_SCHEMA,
        "status": "COMPLETE",
        "source_schema": SCHEMA,
        "spec": copy.deepcopy(canonical["spec"]),
        "initialization": copy.deepcopy(source.get("initialization")),
        "native_next_preserved": bool(source.get("native_next_preserved")),
        "surrogate_substitution_used": bool(source.get("surrogate_substitution_used")),
        "source_index": str(args.source_index.resolve()),
        "source_index_sha256": digest(args.source_index),
        "canonical_contract_index": str(args.contract_index.resolve()),
        "canonical_contract_index_sha256": digest(args.contract_index),
        "language_contract": copy.deepcopy(language),
        "splits": split_reports,
        "elapsed_seconds": time.monotonic() - started,
        "sources": source_hashes(ROOT),
    }
    index_path = args.output_dir / "cache_index.json"
    atomic_json(index_path, result)
    atomic_json(args.output_dir / "cache_report.json", {
        key: value for key, value in result.items()
        if key not in {"spec", "initialization", "splits", "sources"}
    } | {
        "split_counts": {
            split: {key: value for key, value in report.items() if key != "shards"}
            for split, report in split_reports.items()
        },
        "index_sha256": digest(index_path),
    })
    print(f"ALIGNED_MULTISTEP_CACHE_COMPLETE={index_path}", flush=True)


if __name__ == "__main__":
    main()
