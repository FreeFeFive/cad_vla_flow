#!/usr/bin/env python3
"""Validate a bounded native Fusion360 multi-step split for model ingestion."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import CAPACITY, configure_legacy, targets_and_metadata
from minimal_cad.io import atomic_json, digest, source_hashes


SCHEMA = "cad_autonomous.fusion360_native_multistep_tensorization.v1"


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as stream:
        return sum(bool(line.strip()) for line in stream)


def dataset_for(
    manifest: Path,
    *,
    count: int,
    config: dict[str, Any],
    vocab: Any,
    distance: Any,
    execution: Any,
):
    from cad_vla_flow.train import _dataset

    data = copy.deepcopy(config["data"])
    data.update({
        "profile_capacity": copy.deepcopy(CAPACITY),
        "max_val_rows": count,
        "require_profile_target": True,
        "require_surrogate_supervision_ready": False,
    })
    result = _dataset(
        manifest,
        vocab,
        data,
        distance,
        execution,
        training=False,
    )
    if len(result) != count:
        raise ValueError(f"dataset length differs for {manifest}: {len(result)} != {count}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--pointer-index", type=Path, required=True)
    parser.add_argument("--template-config", type=Path, required=True)
    parser.add_argument("--legacy-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-scaled", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    required = (
        args.selection_dir / "selection.json",
        args.selection_dir / "trajectories.jsonl",
        args.train_manifest,
        args.val_manifest,
        args.pointer_index,
        args.template_config,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    configure_legacy(args.legacy_source)
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ, ParameterExecutionContract

    config = json.loads(args.template_config.read_text(encoding="utf-8"))
    train_count = count_jsonl(args.train_manifest)
    val_count = count_jsonl(args.val_manifest)
    if args.allow_scaled:
        if train_count < 1 or val_count < 1:
            raise ValueError("scaled validation requires nonempty train and val manifests")
    elif not 1 <= train_count <= 32 or not 1 <= val_count <= 4:
        raise ValueError("bounded validation requires train<=32 and val<=4, both positive")
    config["data"].update({
        "train_manifest": str(args.train_manifest.resolve()),
        "val_manifest": str(args.val_manifest.resolve()),
        "pointercad_brep_index": str(args.pointer_index.resolve()),
        "profile_capacity": copy.deepcopy(CAPACITY),
        "max_train_rows": train_count,
        "max_val_rows": val_count,
        "require_profile_target": True,
        "require_surrogate_supervision_ready": False,
    })
    config["data"].pop("test_manifest", None)
    config["data"].pop("smoke_subset_receipt", None)
    vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
    distance = OrderedMagnitudeFSQ.from_dict(config["model"]["ordered_magnitude_fsq"])
    execution = ParameterExecutionContract.from_config(
        config["model"]["parameter_execution_contract"],
        vocabulary_operations=vocab.operations,
        vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance.bin_count,
    )
    profile_contract = config["model"]["profile_flow"]["geometry_fsq"]
    manifests = {"train": args.train_manifest.resolve(), "val": args.val_manifest.resolve()}
    expected = {"train": train_count, "val": val_count}
    audited: list[dict[str, Any]] = []
    operation_counts: Counter[str] = Counter()
    pointer_counts: Counter[str] = Counter()
    maximum_profile_roundtrip_mm = 0.0
    maximum_distance_roundtrip_mm = 0.0
    for split in ("train", "val"):
        dataset = dataset_for(
            manifests[split],
            count=expected[split],
            config=config,
            vocab=vocab,
            distance=distance,
            execution=execution,
        )
        for index in range(len(dataset)):
            item = dataset[index]
            row = dataset.base.rows[index]
            targets, metadata = targets_and_metadata(
                item,
                row,
                profile_contract=profile_contract,
                split=split,
                index=index,
            )
            if metadata["target_state_source"] != "native_recorded_next":
                raise ValueError(f"{metadata['sample_id']}: native target was substituted")
            if metadata["target_step"] != item["next_step_path"]:
                raise ValueError(f"{metadata['sample_id']}: target STEP is not native next")
            operation_id = int(targets["operation"])
            operation_counts[str(vocab.operations[operation_id])] += 1
            pointer_target = int(targets["pointer"])
            pointer_entity = metadata["entities"][pointer_target]
            pointer_counts[str(pointer_entity.get("entity_type") or "unknown")] += 1
            profile_error = float(metadata["profile_quantizer_roundtrip_max_mm"])
            distance_error = float(metadata["distance_quantizer_roundtrip_mm"])
            maximum_profile_roundtrip_mm = max(maximum_profile_roundtrip_mm, profile_error)
            maximum_distance_roundtrip_mm = max(maximum_distance_roundtrip_mm, distance_error)
            audited.append({
                "split": split,
                "index": index,
                "sample_id": metadata["sample_id"],
                "design_id": metadata["design_id"],
                "current_step": metadata["current_step"],
                "target_step": metadata["target_step"],
                "goal_step": metadata["goal_step"],
                "target_state_source": metadata["target_state_source"],
                "operation": str(vocab.operations[operation_id]),
                "pointer_target": pointer_target,
                "pointer_entity_type": str(pointer_entity.get("entity_type") or "unknown"),
                "profile_quantizer_roundtrip_max_mm": profile_error,
                "distance_quantizer_roundtrip_mm": distance_error,
            })

    args.output_dir.mkdir(parents=True, exist_ok=False)
    source_config = args.output_dir / "source_config.json"
    atomic_json(source_config, config)
    report = {
        "schema": SCHEMA,
        "status": "PASS",
        "scope": (
            "scaled_native_fusion360_multistep"
            if args.allow_scaled
            else "bounded_native_fusion360_multistep"
        ),
        "train_count": train_count,
        "val_count": val_count,
        "all_rows_tensorized": True,
        "native_next_preserved": True,
        "surrogate_substitution_used": False,
        "capacity": copy.deepcopy(CAPACITY),
        "operation_distribution": dict(sorted(operation_counts.items())),
        "pointer_entity_distribution": dict(sorted(pointer_counts.items())),
        "maximum_profile_quantizer_roundtrip_mm": maximum_profile_roundtrip_mm,
        "maximum_distance_quantizer_roundtrip_mm": maximum_distance_roundtrip_mm,
        "selection": str((args.selection_dir / "selection.json").resolve()),
        "selection_sha256": digest(args.selection_dir / "selection.json"),
        "trajectories_sha256": digest(args.selection_dir / "trajectories.jsonl"),
        "train_manifest": str(args.train_manifest.resolve()),
        "train_manifest_sha256": digest(args.train_manifest),
        "val_manifest": str(args.val_manifest.resolve()),
        "val_manifest_sha256": digest(args.val_manifest),
        "pointer_index": str(args.pointer_index.resolve()),
        "pointer_index_sha256": digest(args.pointer_index),
        "template_config": str(args.template_config.resolve()),
        "template_config_sha256": digest(args.template_config),
        "source_config": str(source_config.resolve()),
        "source_config_sha256": digest(source_config),
        "rows": audited,
        "remaining_validation": [
            "frozen_R20C_Sonata_feature_cache",
            "real_CAD_GT_oracle_execution",
        ],
        "sources": source_hashes(ROOT),
    }
    atomic_json(args.output_dir / "tensorization_report.json", report)
    print(json.dumps({
        "status": report["status"],
        "train_count": train_count,
        "val_count": val_count,
        "operation_distribution": report["operation_distribution"],
        "pointer_entity_distribution": report["pointer_entity_distribution"],
        "maximum_profile_quantizer_roundtrip_mm": maximum_profile_roundtrip_mm,
        "maximum_distance_quantizer_roundtrip_mm": maximum_distance_roundtrip_mm,
        "output_dir": str(args.output_dir.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
