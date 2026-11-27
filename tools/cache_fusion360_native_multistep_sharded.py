#!/usr/bin/env python3
"""Build scalable frozen-feature shards for native Fusion360 trajectories."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    configure_legacy,
    frozen_features,
    load_cache,
    load_frozen_c,
    targets_and_metadata,
)
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.language import encode_fixed_scale_text, fixed_text_for_row
from minimal_cad.sharded_cache import INDEX_SCHEMA, SHARD_SCHEMA, file_sha256
from tools.cache_fusion360_native_multistep import datasets, trajectory_lookup
from tools.prepare_autonomous_cache import REMOVED_FEATURES


REPORT_SCHEMA = "cad_autonomous.fusion360_native_multistep_sharded_cache.v1"


def source_id(row: Mapping[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    value = metadata.get("source_sample_id") or metadata.get("sample_id")
    if not value:
        raise ValueError("cached row is missing source sample identity")
    return str(value).split("::", 1)[0]


def contract_view(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: copy.deepcopy(spec.get(key))
        for key in (
            "capacity",
            "capacity_schema",
            "model_config",
            "profile_contract",
            "distance_contract",
            "language_contract",
        )
    }


def load_reusable_features(
    paths: list[Path], template_spec: Mapping[str, Any]
) -> dict[str, dict[str, torch.Tensor]]:
    reusable: dict[str, dict[str, torch.Tensor]] = {}
    expected = contract_view(template_spec)
    for path in paths:
        if path.suffix == ".json":
            cache = load_cache(path, train_limit=0, val_limit=0)
        else:
            cache = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if contract_view(cache.get("spec") or {}) != expected:
            raise ValueError(f"reuse cache contract differs from template: {path}")
        for split in ("train", "val"):
            for row in cache.get(split, []):
                sample_id = source_id(row)
                features = row.get("features")
                if not isinstance(features, Mapping):
                    raise ValueError(f"reuse cache row has no features: {sample_id}")
                if sample_id in reusable:
                    continue
                reusable[sample_id] = {
                    key: value for key, value in features.items() if isinstance(value, torch.Tensor)
                }
    return reusable


def write_shard(
    output_dir: Path,
    split: str,
    shard_index: int,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    directory = output_dir / "shards" / split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"shard_{shard_index:05d}.pt"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite shard: {path}")
    with path.open("xb") as stream:
        torch.save({"schema": SHARD_SCHEMA, "split": split, "rows": rows}, stream)
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "rows": len(rows),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "first_sample_id": str(rows[0]["metadata"]["sample_id"]),
        "last_sample_id": str(rows[-1]["metadata"]["sample_id"]),
    }


def prepare_row(
    *,
    item: Mapping[str, Any],
    source_row: Mapping[str, Any],
    split: str,
    index: int,
    profile_contract: Mapping[str, Any],
    declared: Mapping[str, tuple[str, int]],
    language: Mapping[str, Any],
    features: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    targets, metadata = targets_and_metadata(
        item,
        source_row,
        profile_contract=profile_contract,
        split=split,
        index=index,
    )
    sample_id = str(metadata["sample_id"])
    declaration = declared.get(sample_id)
    if split == "train" and declaration is None:
        raise KeyError(f"{sample_id}: missing training trajectory declaration")
    trajectory_id, position = (
        declaration
        if declaration is not None
        else (f"external_validation::{sample_id}", 0)
    )
    updated_features = {
        key: value.detach().cpu().clone()
        for key, value in features.items()
        if isinstance(value, torch.Tensor) and key not in REMOVED_FEATURES
    }
    metadata.update({
        "source_sample_id": sample_id,
        "trajectory_id": trajectory_id,
        "trajectory_position": position,
        "canonical_step_index": int(source_row.get("step_index") or position),
        "trajectory_declared": declaration is not None,
        "comparison_target": "native_recorded_immediate_next_with_final_goal",
    })
    provisional = {
        "features": updated_features,
        "targets": targets,
        "metadata": metadata,
    }
    text = fixed_text_for_row(provisional)
    token_ids, token_mask = encode_fixed_scale_text(
        text,
        list(language["vocab"]),
        int(language["max_tokens"]),
    )
    updated_features["language_token_ids"] = torch.tensor(token_ids, dtype=torch.long)
    updated_features["language_token_mask"] = torch.tensor(token_mask, dtype=torch.bool)
    metadata["language_text"] = text
    metadata["language_contract"] = copy.deepcopy(dict(language))
    return {"features": updated_features, "targets": targets, "metadata": metadata}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensorization-dir", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--template-cache", type=Path, required=True)
    parser.add_argument("--reuse-cache", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1, 3), default=0)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--preflight-rows", type=int, default=8)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    if args.shard_size < 1 or min(args.train_limit, args.val_limit) < 0:
        raise ValueError("positive shard size and nonnegative limits required")
    if args.preflight_rows < 1:
        raise ValueError("preflight rows must be positive")

    config_path = args.tensorization_dir / "source_config.json"
    tensor_report_path = args.tensorization_dir / "tensorization_report.json"
    trajectory_path = args.selection_dir / "trajectories.jsonl"
    required = (config_path, tensor_report_path, trajectory_path, args.template_cache)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    tensor_report = json.loads(tensor_report_path.read_text(encoding="utf-8"))
    if tensor_report.get("status") != "PASS" or not tensor_report.get("native_next_preserved"):
        raise ValueError("native tensorization did not pass")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    available = {
        split: int(config["data"][f"max_{split}_rows"])
        for split in ("train", "val")
    }
    selected = {
        "train": min(available["train"], args.train_limit) if args.train_limit else available["train"],
        "val": min(available["val"], args.val_limit) if args.val_limit else available["val"],
    }
    if min(selected.values()) < 1:
        raise ValueError("both cache splits must be nonempty")
    config["data"].update({
        "max_train_rows": selected["train"],
        "max_val_rows": selected["val"],
    })

    template = torch.load(args.template_cache, map_location="cpu", weights_only=False, mmap=True)
    spec = copy.deepcopy(template.get("spec") or {})
    if int((spec.get("model_config") or {}).get("architecture_version") or 0) != 3:
        raise ValueError("template cache is not autonomous architecture v3")
    language = spec.get("language_contract")
    if not isinstance(language, Mapping) or language.get("schema") != (
        "cad_autonomous.language_condition.fixed_scale.v1"
    ):
        raise ValueError("template cache lacks the fixed-language contract")
    reusable = load_reusable_features(args.reuse_cache, spec)

    configure_legacy()
    _, split_datasets = datasets(config)
    declared = trajectory_lookup(trajectory_path)
    for index in range(selected["train"]):
        sample_id = str(split_datasets["train"].base.rows[index].get("sample_id") or "")
        if sample_id not in declared:
            raise KeyError(f"{sample_id}: missing trajectory declaration")
    missing = {
        split: [
            index
            for index in range(selected[split])
            if str(split_datasets[split].base.rows[index].get("sample_id") or "") not in reusable
        ]
        for split in ("train", "val")
    }

    physical_gpu = str(args.physical_gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu or not torch.cuda.is_available():
        raise RuntimeError(f"explicit physical GPU{physical_gpu} CUDA access required")
    original_config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    receipt = json.loads(
        Path(original_config["data"]["smoke_subset_receipt"]).read_text(encoding="utf-8")
    )
    source_vocab = __import__(
        "cad_foundation.vla.point_delta_dataset",
        fromlist=["FusionPointDeltaVocabulary"],
    ).FusionPointDeltaVocabulary.load(Path(original_config["paths"]["vocab"]))
    profile_contract = config["model"]["profile_flow"]["geometry_fsq"]
    device = torch.device("cuda:0")
    started = time.monotonic()

    lock_path = Path(f"/tmp/cad_vla_minimal_gpu{physical_gpu}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frontend, initialization = load_frozen_c(
            DEFAULT_CHECKPOINT,
            original_config,
            receipt,
            source_vocab,
            device,
        )
        args.output_dir.mkdir(parents=True, exist_ok=False)

        preflight = []
        for split in ("train", "val"):
            for index in missing[split]:
                item = split_datasets[split][index]
                source_row = split_datasets[split].base.rows[index]
                row = prepare_row(
                    item=item,
                    source_row=source_row,
                    split=split,
                    index=index,
                    profile_contract=profile_contract,
                    declared=declared,
                    language=language,
                    features=frozen_features(frontend, item, device),
                )
                preflight.append({
                    "split": split,
                    "index": index,
                    "sample_id": row["metadata"]["sample_id"],
                    "memory_shape": list(row["features"]["memory"].shape),
                    "pointer_keys_shape": list(row["features"]["pointer_keys"].shape),
                    "target_state_source": row["metadata"]["target_state_source"],
                })
                if len(preflight) == args.preflight_rows:
                    break
            if len(preflight) == args.preflight_rows:
                break
        atomic_json(args.output_dir / "preflight.json", {
            "schema": REPORT_SCHEMA,
            "status": "PASS",
            "requested_rows": args.preflight_rows,
            "evaluated_rows": len(preflight),
            "selected_rows": selected,
            "reusable_rows": {
                split: selected[split] - len(missing[split]) for split in ("train", "val")
            },
            "missing_rows": {split: len(missing[split]) for split in ("train", "val")},
            "rows": preflight,
        })
        if args.preflight_only:
            atomic_json(args.output_dir / "cache_report.json", {
                "schema": REPORT_SCHEMA,
                "status": "PREFLIGHT_COMPLETE",
                "selected_rows": selected,
                "missing_rows": {split: len(missing[split]) for split in ("train", "val")},
                "elapsed_seconds": time.monotonic() - started,
            })
            print(f"FUSION360_SHARDED_CACHE_PREFLIGHT_COMPLETE={args.output_dir}", flush=True)
            return

        split_reports: dict[str, dict[str, Any]] = {}
        for split in ("train", "val"):
            descriptors = []
            shard_rows = []
            reused_count = built_count = 0
            dataset = split_datasets[split]
            for index in range(selected[split]):
                item = dataset[index]
                source_row = dataset.base.rows[index]
                sample_id = str(source_row.get("sample_id") or "")
                source_features = reusable.get(sample_id)
                if source_features is None:
                    source_features = frozen_features(frontend, item, device)
                    built_count += 1
                else:
                    reused_count += 1
                row = prepare_row(
                    item=item,
                    source_row=source_row,
                    split=split,
                    index=index,
                    profile_contract=profile_contract,
                    declared=declared,
                    language=language,
                    features=source_features,
                )
                shard_rows.append(row)
                if len(shard_rows) == args.shard_size or index + 1 == selected[split]:
                    descriptors.append(write_shard(
                        args.output_dir,
                        split,
                        len(descriptors),
                        shard_rows,
                    ))
                    shard_rows = []
                    print(json.dumps({
                        "event": "shard_complete",
                        "split": split,
                        "shard": len(descriptors),
                        "completed": index + 1,
                        "total": selected[split],
                        "reused": reused_count,
                        "built": built_count,
                    }), flush=True)
            split_reports[split] = {
                "rows": selected[split],
                "reused_rows": reused_count,
                "new_frontend_rows": built_count,
                "shards": descriptors,
            }

    index_payload = {
        "schema": INDEX_SCHEMA,
        "status": "COMPLETE",
        "source_schema": REPORT_SCHEMA,
        "spec": spec,
        "initialization": initialization,
        "selection": str((args.selection_dir / "selection.json").resolve()),
        "selection_sha256": digest(args.selection_dir / "selection.json"),
        "tensorization_report": str(tensor_report_path.resolve()),
        "tensorization_report_sha256": digest(tensor_report_path),
        "trajectories_sha256": digest(trajectory_path),
        "native_next_preserved": True,
        "surrogate_substitution_used": False,
        "reuse_caches": [str(path.resolve()) for path in args.reuse_cache],
        "splits": split_reports,
        "elapsed_seconds": time.monotonic() - started,
        "sources": source_hashes(ROOT),
    }
    index_path = args.output_dir / "cache_index.json"
    atomic_json(index_path, index_payload)
    atomic_json(args.output_dir / "cache_report.json", {
        key: value for key, value in index_payload.items()
        if key not in {"spec", "initialization", "splits", "sources"}
    } | {
        "split_counts": {
            split: {key: value for key, value in report.items() if key != "shards"}
            for split, report in split_reports.items()
        },
        "index_sha256": digest(index_path),
    })
    print(f"FUSION360_SHARDED_CACHE_COMPLETE={index_path}", flush=True)


if __name__ == "__main__":
    main()
