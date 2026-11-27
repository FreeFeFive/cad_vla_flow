#!/usr/bin/env python3
"""Build a bounded frozen-front-end cache for native Fusion360 trajectories."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import (
    CAPACITY,
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    SCHEMA,
    configure_legacy,
    frozen_features,
    load_frozen_c,
    targets_and_metadata,
)
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.language import encode_fixed_scale_text, fixed_text_for_row
from tools.prepare_autonomous_cache import REMOVED_FEATURES


def datasets(config: dict):
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ, ParameterExecutionContract
    from cad_vla_flow.train import _dataset

    vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
    distance = OrderedMagnitudeFSQ.from_dict(config["model"]["ordered_magnitude_fsq"])
    execution = ParameterExecutionContract.from_config(
        config["model"]["parameter_execution_contract"],
        vocabulary_operations=vocab.operations,
        vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance.bin_count,
    )
    output = {}
    for split in ("train", "val"):
        count = int(config["data"][f"max_{split}_rows"])
        data = dict(config["data"], max_val_rows=count)
        output[split] = _dataset(
            Path(data[f"{split}_manifest"]),
            vocab,
            data,
            distance,
            execution,
            training=False,
        )
        if len(output[split]) != count:
            raise ValueError(f"{split} dataset length differs: {len(output[split])} != {count}")
    return vocab, output


def trajectory_lookup(path: Path) -> dict[str, tuple[str, int]]:
    output: dict[str, tuple[str, int]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            trajectory = json.loads(line)
            for transition in trajectory["transitions"]:
                sample_id = str(transition["sample_id"])
                if sample_id in output:
                    raise ValueError(f"duplicate trajectory transition: {sample_id}")
                output[sample_id] = (
                    str(trajectory["trajectory_id"]),
                    int(transition["position"]),
                )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensorization-dir", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--template-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1, 3), default=0)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    config_path = args.tensorization_dir / "source_config.json"
    tensor_report_path = args.tensorization_dir / "tensorization_report.json"
    trajectory_path = args.selection_dir / "trajectories.jsonl"
    for path in (config_path, tensor_report_path, trajectory_path, args.template_cache):
        if not path.is_file():
            raise FileNotFoundError(path)
    tensor_report = json.loads(tensor_report_path.read_text(encoding="utf-8"))
    if tensor_report.get("status") != "PASS" or not tensor_report.get("native_next_preserved"):
        raise ValueError("native tensorization did not pass")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    train_count = int(config["data"]["max_train_rows"])
    val_count = int(config["data"]["max_val_rows"])
    if not 1 <= train_count <= 32 or not 1 <= val_count <= 4:
        raise ValueError("bounded cache requires train<=32 and val<=4")
    template = torch.load(args.template_cache, map_location="cpu", weights_only=False, mmap=True)
    spec = copy.deepcopy(template.get("spec") or {})
    if int((spec.get("model_config") or {}).get("architecture_version") or 0) != 3:
        raise ValueError("template cache is not autonomous architecture v3")
    language = spec.get("language_contract")
    if not isinstance(language, dict) or language.get("schema") != "cad_autonomous.language_condition.fixed_scale.v1":
        raise ValueError("template cache lacks the fixed-language contract")

    physical_gpu = str(args.physical_gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu or not torch.cuda.is_available():
        raise RuntimeError(f"explicit physical GPU{physical_gpu} CUDA access required")
    configure_legacy()
    vocab, split_datasets = datasets(config)
    original_config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    receipt = json.loads(
        Path(original_config["data"]["smoke_subset_receipt"]).read_text(encoding="utf-8")
    )
    source_vocab = __import__(
        "cad_foundation.vla.point_delta_dataset",
        fromlist=["FusionPointDeltaVocabulary"],
    ).FusionPointDeltaVocabulary.load(Path(original_config["paths"]["vocab"]))
    declared = trajectory_lookup(trajectory_path)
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
        cached: dict[str, list[dict]] = {"train": [], "val": []}
        audits = []
        for split in ("train", "val"):
            dataset = split_datasets[split]
            for index in range(len(dataset)):
                item = dataset[index]
                source_row = dataset.base.rows[index]
                features = frozen_features(frontend, item, device)
                for key in REMOVED_FEATURES:
                    features.pop(key, None)
                targets, metadata = targets_and_metadata(
                    item,
                    source_row,
                    profile_contract=profile_contract,
                    split=split,
                    index=index,
                )
                sample_id = str(metadata["sample_id"])
                if sample_id not in declared:
                    raise KeyError(f"{sample_id}: missing trajectory declaration")
                trajectory_id, position = declared[sample_id]
                metadata.update({
                    "source_sample_id": sample_id,
                    "trajectory_id": trajectory_id,
                    "trajectory_position": position,
                    "comparison_target": "native_recorded_immediate_next_with_final_goal",
                })
                provisional = {"features": features, "targets": targets, "metadata": metadata}
                text = fixed_text_for_row(provisional)
                token_ids, token_mask = encode_fixed_scale_text(
                    text,
                    language["vocab"],
                    int(language["max_tokens"]),
                )
                features["language_token_ids"] = torch.tensor(token_ids, dtype=torch.long)
                features["language_token_mask"] = torch.tensor(token_mask, dtype=torch.bool)
                metadata["language_text"] = text
                metadata["language_contract"] = copy.deepcopy(language)
                cached[split].append({
                    "features": features,
                    "targets": targets,
                    "metadata": metadata,
                })
                audits.append({
                    "split": split,
                    "index": index,
                    "sample_id": sample_id,
                    "trajectory_id": trajectory_id,
                    "trajectory_position": position,
                    "target_state_source": metadata["target_state_source"],
                    "memory_shape": list(features["memory"].shape),
                    "pointer_keys_shape": list(features["pointer_keys"].shape),
                })
                print(json.dumps({
                    "event": "frozen_frontend",
                    "split": split,
                    "completed": index + 1,
                    "total": len(dataset),
                }), flush=True)

        result = {
            "schema": SCHEMA,
            "spec": spec,
            "train": cached["train"],
            "val": cached["val"],
            "initialization": initialization,
            "provenance": {
                "schema": "cad_autonomous.fusion360_native_multistep_cache.v1",
                "native_next_preserved": True,
                "surrogate_substitution_used": False,
                "capacity": copy.deepcopy(CAPACITY),
                "tensorization_report": str(tensor_report_path.resolve()),
                "tensorization_report_sha256": digest(tensor_report_path),
                "selection": str((args.selection_dir / "selection.json").resolve()),
                "selection_sha256": digest(args.selection_dir / "selection.json"),
                "trajectories_sha256": digest(trajectory_path),
                "rows": audits,
            },
        }
        args.output_dir.mkdir(parents=True, exist_ok=False)
        cache_path = args.output_dir / "cache.pt"
        with cache_path.open("xb") as stream:
            torch.save(result, stream)
        atomic_json(args.output_dir / "cache_report.json", {
            "schema": "cad_autonomous.fusion360_native_multistep_cache.v1",
            "status": "PASS",
            "train_count": len(cached["train"]),
            "val_count": len(cached["val"]),
            "native_next_preserved": True,
            "surrogate_substitution_used": False,
            "all_frozen_frontend_rows_built": True,
            "cache": str(cache_path.resolve()),
            "cache_sha256": digest(cache_path),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            "elapsed_seconds": time.monotonic() - started,
            "sources": source_hashes(ROOT),
        })
    print(f"CACHE_COMPLETE={cache_path}", flush=True)


if __name__ == "__main__":
    main()
