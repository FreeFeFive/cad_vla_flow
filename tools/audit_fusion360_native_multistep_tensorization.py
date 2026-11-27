#!/usr/bin/env python3
"""Isolate native Fusion360 rows that fail strict dataset tensorization.

This is an admission stage, not a relaxed loader.  Every source row is passed
through the production dataset and target encoder.  Rows that raise are
quarantined verbatim and must be removed before trajectories are reconstructed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import configure_legacy, targets_and_metadata
from minimal_cad.io import atomic_json, digest, source_hashes
from tools.validate_fusion360_native_multistep import count_jsonl, dataset_for


SCHEMA = "cad_autonomous.fusion360_native_multistep_tensor_admission.v1"
QUARANTINE_SCHEMA = "cad_autonomous.fusion360_native_multistep_tensor_quarantine.v1"


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n")


def quarantine_record(index: int, row: Mapping[str, Any], error: Exception) -> dict[str, Any]:
    return {
        "schema": QUARANTINE_SCHEMA,
        "index": index,
        "sample_id": str(row.get("sample_id") or ""),
        "design_id": str(row.get("design_id") or ""),
        "step_index": row.get("step_index"),
        "error_type": type(error).__name__,
        "error": str(error),
        "source_row": dict(row),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--pointer-index", type=Path, required=True)
    parser.add_argument("--template-config", type=Path, required=True)
    parser.add_argument("--legacy-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    for path in (args.train_manifest, args.pointer_index, args.template_config):
        if not path.is_file():
            raise FileNotFoundError(path)

    configure_legacy(args.legacy_source)
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ, ParameterExecutionContract

    config = json.loads(args.template_config.read_text(encoding="utf-8"))
    count = count_jsonl(args.train_manifest)
    config["data"].update({
        "train_manifest": str(args.train_manifest.resolve()),
        "pointercad_brep_index": str(args.pointer_index.resolve()),
        "max_train_rows": count,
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
    dataset = dataset_for(
        args.train_manifest.resolve(),
        count=count,
        config=config,
        vocab=vocab,
        distance=distance,
        execution=execution,
    )
    profile_contract = config["model"]["profile_flow"]["geometry_fsq"]

    admitted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    error_counts: Counter[str] = Counter()
    audits: list[dict[str, Any]] = []
    for index, source_row in enumerate(dataset.base.rows):
        try:
            item = dataset[index]
            _, metadata = targets_and_metadata(
                item,
                source_row,
                profile_contract=profile_contract,
                split="train",
                index=index,
            )
            if metadata["target_state_source"] != "native_recorded_next":
                raise ValueError("native target was substituted")
            if metadata["target_step"] != item["next_step_path"]:
                raise ValueError("target STEP is not native next")
            admitted.append(source_row)
            audits.append({
                "index": index,
                "sample_id": str(metadata["sample_id"]),
                "target_state_source": metadata["target_state_source"],
                "profile_quantizer_roundtrip_max_mm": float(
                    metadata["profile_quantizer_roundtrip_max_mm"]
                ),
                "distance_quantizer_roundtrip_mm": float(
                    metadata["distance_quantizer_roundtrip_mm"]
                ),
            })
        except Exception as error:
            quarantined.append(quarantine_record(index, source_row, error))
            error_counts[type(error).__name__] += 1
        if (index + 1) % 25 == 0 or index + 1 == count:
            print(json.dumps({
                "event": "tensor_admission",
                "completed": index + 1,
                "total": count,
                "admitted": len(admitted),
                "quarantined": len(quarantined),
            }), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    admitted_path = args.output_dir / "admitted.prepared.jsonl"
    quarantine_path = args.output_dir / "quarantine.jsonl"
    write_jsonl(admitted_path, admitted)
    write_jsonl(quarantine_path, quarantined)
    report = {
        "schema": SCHEMA,
        "status": "PASS" if not quarantined else "PARTIAL",
        "training_ready": False,
        "required_next_stage": "reconstruct_continuous_trajectories_from_admitted_rows",
        "input_rows": count,
        "admitted_rows": len(admitted),
        "quarantined_rows": len(quarantined),
        "error_counts": dict(sorted(error_counts.items())),
        "native_next_preserved_for_all_admitted_rows": True,
        "surrogate_substitution_used": False,
        "source_manifest": str(args.train_manifest.resolve()),
        "source_manifest_sha256": digest(args.train_manifest),
        "pointer_index": str(args.pointer_index.resolve()),
        "pointer_index_sha256": digest(args.pointer_index),
        "admitted_manifest": str(admitted_path.resolve()),
        "admitted_manifest_sha256": digest(admitted_path),
        "quarantine_manifest": str(quarantine_path.resolve()),
        "quarantine_manifest_sha256": digest(quarantine_path),
        "audits": audits,
        "sources": source_hashes(ROOT),
    }
    atomic_json(args.output_dir / "report.json", report)
    print(json.dumps({
        key: value for key, value in report.items() if key not in {"audits", "sources"}
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
