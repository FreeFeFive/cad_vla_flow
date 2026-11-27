#!/usr/bin/env python3
"""Select every admitted Zero2CAD single-step row and build feature shards."""
from __future__ import annotations

import argparse
from collections import OrderedDict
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
    load_cache,
    load_frozen_c,
)
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.language import (
    FIXED_SCALE_MAX_TOKENS,
    _FIXED_SCALE_TEXT,
    TEXT_BY_FAMILY,
    encode_fixed_scale_text,
    fixed_scale_contract,
    fixed_text_for_row,
)
from minimal_cad.probe_inputs import (
    encode_probe_targets,
    rebuild_probe_observation,
)
from minimal_cad.sharded_cache import INDEX_SCHEMA, SHARD_SCHEMA, file_sha256
from tools.prepare_autonomous_cache import REMOVED_FEATURES
from tools.prepare_scale1000 import BREP, PARENT, TEMPLATE, eligibility


SELECTION_SCHEMA = "cad_autonomous.zero2cad_full_selection.v1"


def _read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def round_robin_all(rows: list[dict]) -> list[dict]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for row in rows:
        groups.setdefault(str(row["design_id"]), []).append(row)
    selected = []
    depth = max((len(values) for values in groups.values()), default=0)
    for index in range(depth):
        selected.extend(values[index] for values in groups.values() if index < len(values))
    return selected


def select(args) -> None:
    from cad_vla_flow import canonical_dataset as canonical
    from cad_vla_flow.smoke_subset import selected_index

    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = json.loads(DEFAULT_CONFIG.read_text())
    admission_path = PARENT / "canonical_dataset_admission.json"
    admission = json.loads(admission_path.read_text())
    receipt = {
        "schema": "cad_vla_flow.bounded_smoke_subset.v1",
        "scope": SELECTION_SCHEMA,
        "full_dataset_revalidated": False,
        "test_opened": False,
        "parent_admission_path": str(admission_path),
        "parent_admission_sha256": digest(admission_path),
        "parent_manifest_claims": admission["manifests"],
        "selected": {},
        "cache_indices": {},
    }
    selected = {}
    excluded = []
    sample_ids = set()
    for split in ("train", "val"):
        parent = PARENT / f"{split}.canonical.jsonl"
        accepted = []
        with parent.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                reason = None
                if row.get("source_dataset") != "zero_to_cad":
                    reason = "not_zero_to_cad"
                elif row.get("source_split") != split:
                    reason = "official_split_mismatch"
                else:
                    reason = eligibility(row)
                if row.get("sample_id") in sample_ids:
                    reason = "duplicate_sample"
                if reason:
                    excluded.append({
                        "split": split,
                        "line": line_number,
                        "sample_id": row.get("sample_id"),
                        "reason": reason,
                    })
                    continue
                accepted.append(row)
                sample_ids.add(row["sample_id"])
        if split == "train":
            accepted = round_robin_all(accepted)
        if not accepted:
            raise ValueError(f"no eligible Zero2CAD rows in official {split} split")
        materialized = [
            canonical._materialise_asset_paths(row, manifest_base=PARENT)
            for row in accepted
        ]
        path = args.output_dir / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in materialized:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        selected[split] = materialized
        receipt["selected"][split] = {
            "source_path": str(parent),
            "path": str(path.resolve()),
            "rows": len(materialized),
            "sha256": digest(path),
            "sample_ids": [row["sample_id"] for row in materialized],
        }
        config["data"][f"{split}_manifest"] = str(path.resolve())

    index, scanned = selected_index(BREP, sample_ids)
    index_path = args.output_dir / "pointercad_brep_index.json"
    atomic_json(index_path, index)
    receipt["cache_indices"]["pointercad_brep_index"] = {
        "source_path": str(BREP),
        "path": str(index_path.resolve()),
        "rows": len(index["entries"]),
        "metadata_entries_scanned": scanned,
        "sha256": digest(index_path),
    }
    receipt_path = args.output_dir / "subset.json"
    atomic_json(receipt_path, receipt)
    config["data"].update({
        "pointercad_brep_index": str(index_path.resolve()),
        "smoke_subset_receipt": str(receipt_path.resolve()),
        "profile_capacity": CAPACITY,
        "max_train_rows": len(selected["train"]),
        "max_val_rows": len(selected["val"]),
    })
    config["data"].pop("test_manifest", None)
    # The inherited validator names every independently materialised train/val
    # subset "smoke" even though it imposes no row-count cap.  Keep its exact
    # admission tag; the separate selection schema records the full scope.
    config["dense1088_run"].update(
        preset="smoke", data_scope="cad_vla_flow.bounded_smoke_subset.v1"
    )
    atomic_json(args.output_dir / "source_config.json", config)
    canonical._validate_embedded_digest(
        admission, "admission_payload_sha256", label="Zero2CAD parent admission"
    )
    if admission.get("status") != "PASS":
        raise ValueError("Zero2CAD parent canonical admission is not PASS")
    parent_manifest_hashes = {}
    for split in ("train", "val"):
        parent = PARENT / f"{split}.canonical.jsonl"
        claim = admission["manifests"][split]
        if parent.resolve() != Path(claim["manifest_path"]).resolve():
            raise ValueError(f"{split} parent path differs from canonical admission")
        actual = digest(parent)
        if actual != claim["manifest_sha256"]:
            raise ValueError(f"{split} parent manifest differs from canonical admission")
        parent_manifest_hashes[split] = actual
    proof = {
        "schema": "cad_autonomous.zero2cad_parent_admission_proof.v1",
        "status": "PASS",
        "parent_admission_sha256": digest(admission_path),
        "parent_manifest_sha256": parent_manifest_hashes,
        "selected_manifest_sha256": {
            split: receipt["selected"][split]["sha256"] for split in ("train", "val")
        },
        "pointercad_subset_sha256": digest(index_path),
        "validation_scope": (
            "parent_admission_internal_digest_and_complete_parent_manifest_hashes; "
            "selected_rows_were_streamed_from_those_exact_manifests"
        ),
        "per_job_asset_rehash": False,
    }

    template = load_cache(TEMPLATE)
    spec = copy.deepcopy(template["spec"])
    spec["experiment_scope"] = "zero2cad_official_single_step_all_currently_admitted_rows"
    spec["dataset_source"] = "zero_to_cad"
    atomic_json(args.output_dir / "spec.json", spec)
    counts = {split: len(rows) for split, rows in selected.items()}
    report = {
        "schema": SELECTION_SCHEMA,
        "status": "SELECTED",
        "counts": counts,
        "design_counts": {
            split: len({row["design_id"] for row in rows})
            for split, rows in selected.items()
        },
        "train_order": "round_robin_all_transitions_by_design",
        "official_split_preserved": True,
        "test_opened": False,
        "canonical_validation": proof,
        "excluded_counts": {
            reason: sum(item["reason"] == reason for item in excluded)
            for reason in sorted({item["reason"] for item in excluded})
        },
        "excluded": excluded,
        "capacity": CAPACITY,
        "executor_scope": ["JoinFeatureOperation", "CutFeatureOperation", "OneSideFeatureExtentType"],
        "non_extrude_policy": "quarantine_not_relabel",
        "sources": source_hashes(ROOT),
    }
    atomic_json(args.output_dir / "selection.json", report)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("excluded", "canonical_validation", "sources")}), flush=True)


def _datasets(directory: Path):
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ, ParameterExecutionContract
    from cad_vla_flow.train import _dataset

    config = json.loads((directory / "source_config.json").read_text())
    receipt = json.loads((directory / "subset.json").read_text())
    vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
    distance = OrderedMagnitudeFSQ.from_dict(config["model"]["ordered_magnitude_fsq"])
    execution = ParameterExecutionContract.from_config(
        config["model"]["parameter_execution_contract"],
        vocabulary_operations=vocab.operations,
        vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance.bin_count,
    )
    datasets = {
        split: _dataset(
            Path(config["data"][f"{split}_manifest"]),
            vocab,
            dict(config["data"], max_val_rows=config["data"][f"max_{split}_rows"]),
            distance,
            execution,
            training=False,
        )
        for split in ("train", "val")
    }
    return config, receipt, vocab, datasets


def _build_targets_row(dataset, index: int, spec: dict) -> tuple[dict, dict, dict]:
    original = dataset[index]
    surrogate = original["surrogate_supervision"]
    observation, metadata = rebuild_probe_observation(
        dataset,
        index,
        surrogate["surrogate_surface_path"],
        surrogate["surrogate_step_path"],
        condition_id="one_edit_next",
        source_row_limit=len(dataset),
    )
    descriptor = {
        "profile_schema_json": original["profile_schema_json"],
        "pointer": int(original["pointer_target"]),
        "operation": int(original["operation_target"]),
        "extent": int(original["extent_target"]),
        "signed_distance_mm": float(original["signed_distance_mm"]),
    }
    targets = encode_probe_targets(observation, metadata, descriptor, spec)
    metadata.update({
        "profile_schema_json": original["profile_schema_json"],
        "source_profile_path": original["profile_target_path"],
        "comparison_target": "sealed_surrogate_next_geometry",
        "source_sample_id": original["sample_id"],
    })
    return original, observation, {"targets": targets, "metadata": metadata}


def _build_row(dataset, index: int, spec: dict, model, device: torch.device) -> dict:
    _, observation, target_row = _build_targets_row(dataset, index, spec)
    features = frozen_features(model, observation, device)
    for key in REMOVED_FEATURES:
        features.pop(key, None)
    return {"features": features, **target_row}


def _add_fixed_language(row: dict, language: dict) -> dict:
    updated = dict(row)
    updated["features"] = dict(row["features"])
    updated["metadata"] = dict(row["metadata"])
    text = fixed_text_for_row(row)
    ids, mask = encode_fixed_scale_text(text, language["vocab"], FIXED_SCALE_MAX_TOKENS)
    updated["features"]["language_token_ids"] = torch.tensor(ids, dtype=torch.long)
    updated["features"]["language_token_mask"] = torch.tensor(mask, dtype=torch.bool)
    updated["metadata"]["language_text"] = text
    updated["metadata"]["language_contract"] = language
    return updated


def _row_source_id(row: dict) -> str:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("cached row is missing metadata")
    sample_id = metadata.get("source_sample_id") or metadata.get("sample_id")
    if not sample_id:
        raise ValueError("cached row metadata is missing sample identity")
    return str(sample_id).split("::", 1)[0]


def _tensor_summary(row: dict) -> dict:
    summary = {}
    for section in ("features", "targets"):
        values = row.get(section)
        if not isinstance(values, dict) or not values:
            raise ValueError(f"cached row has no {section}")
        tensors = {}
        for key, value in values.items():
            if not isinstance(value, torch.Tensor):
                continue
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                raise ValueError(f"nonfinite tensor in {section}.{key}")
            tensors[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if not tensors:
            raise ValueError(f"cached row has no tensor-valued {section}")
        summary[section] = tensors
    return summary


def _preflight_missing_rows(
    selected_rows: dict[str, list[dict]],
    missing: dict[str, list[int]],
    datasets: dict,
    spec: dict,
    model,
    device: torch.device,
    language: dict | None,
    limit: int,
) -> dict:
    samples = []
    for split in ("train", "val"):
        for index in missing[split]:
            source_row = selected_rows[split][index]
            row = _build_row(datasets[split], index, spec, model, device)
            if _row_source_id(row) != source_row["sample_id"]:
                raise ValueError(
                    "sample identity changed during missing-row preflight: "
                    f"{source_row['sample_id']}"
                )
            if language is not None:
                row = _add_fixed_language(row, language)
                if "language_token_ids" not in row["features"]:
                    raise ValueError("fixed-language preflight did not add language tokens")
            samples.append({
                "split": split,
                "manifest_index": index,
                "sample_id": source_row["sample_id"],
                "tensors": _tensor_summary(row),
            })
            if len(samples) == limit:
                break
        if len(samples) == limit:
            break
    expected = min(limit, sum(len(indices) for indices in missing.values()))
    if len(samples) != expected:
        raise RuntimeError(
            f"missing-row preflight evaluated {len(samples)} rows; expected {expected}"
        )
    return {
        "schema": "cad_autonomous.zero2cad_missing_frontend_preflight.v1",
        "status": "PASS",
        "requested_rows": limit,
        "evaluated_rows": len(samples),
        "missing_rows": {split: len(missing[split]) for split in ("train", "val")},
        "fixed_language": language is not None,
        "samples": samples,
    }


def _write_shard(output: Path, split: str, shard_index: int, rows: list[dict]) -> dict:
    directory = output / "shards" / split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"shard_{shard_index:05d}.pt"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite shard: {path}")
    with path.open("xb") as stream:
        torch.save({"schema": SHARD_SCHEMA, "split": split, "rows": rows}, stream)
    return {
        "path": path.relative_to(output).as_posix(),
        "rows": len(rows),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "first_sample_id": rows[0]["metadata"]["sample_id"],
        "last_sample_id": rows[-1]["metadata"]["sample_id"],
    }


def cache(args) -> None:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite cache output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    selection = json.loads((args.input_dir / "selection.json").read_text())
    if selection.get("status") != "SELECTED":
        raise ValueError("Zero2CAD full selection is incomplete")
    spec = json.loads((args.input_dir / "spec.json").read_text())
    language = None
    if args.fixed_language:
        language = fixed_scale_contract(
            list(_FIXED_SCALE_TEXT.values()) + list(TEXT_BY_FAMILY.values()),
            FIXED_SCALE_MAX_TOKENS,
        )
        language["vocab_source"] = "fixed_contract_not_validation_rows"
        spec["model_config"].update({
            "use_language": True,
            "language_vocab_size": len(language["vocab"]),
            "language_max_tokens": FIXED_SCALE_MAX_TOKENS,
            "language_layers": 1,
        })
        spec["language_contract"] = language

    reuse = load_cache(args.reuse_cache, train_limit=10000, val_limit=127)
    reusable = {
        str(row["metadata"].get("source_sample_id") or row["metadata"]["sample_id"]): row
        for split in ("train", "val")
        for row in reuse[split]
    }
    manifest_rows = {
        split: _read_rows(args.input_dir / f"{split}.jsonl")
        for split in ("train", "val")
    }
    limits = {"train": args.train_limit, "val": args.val_limit}
    selected_rows = {
        split: rows[:limits[split]] if limits[split] else rows
        for split, rows in manifest_rows.items()
    }
    missing = {
        split: [index for index, row in enumerate(rows) if row["sample_id"] not in reusable]
        for split, rows in selected_rows.items()
    }
    need_frontend = any(missing.values())
    print(json.dumps({
        "event": "reuse_plan",
        "selected": {split: len(rows) for split, rows in selected_rows.items()},
        "reusable": {
            split: len(selected_rows[split]) - len(missing[split])
            for split in ("train", "val")
        },
        "new_frontend": {split: len(missing[split]) for split in ("train", "val")},
    }), flush=True)
    config = receipt = vocab = datasets = model = initialization = None
    device = torch.device("cpu")
    lock = None
    if need_frontend:
        physical_gpu = str(args.physical_gpu)
        if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu or not torch.cuda.is_available():
            raise RuntimeError(f"missing rows require explicit physical GPU{physical_gpu}")
        lock = Path(f"/tmp/cad_vla_minimal_gpu{physical_gpu}.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config, receipt, vocab, datasets = _datasets(args.input_dir)
        source_config = json.loads(DEFAULT_CONFIG.read_text())
        source_receipt = json.loads(Path(source_config["data"]["smoke_subset_receipt"]).read_text())
        source_vocab = __import__(
            "cad_foundation.vla.point_delta_dataset", fromlist=["FusionPointDeltaVocabulary"]
        ).FusionPointDeltaVocabulary.load(Path(source_config["paths"]["vocab"]))
        device = torch.device("cuda:0")
        model, initialization = load_frozen_c(
            DEFAULT_CHECKPOINT, source_config, source_receipt, source_vocab, device
        )
    else:
        initialization = reuse.get("initialization")

    started = time.monotonic()
    split_reports = {}
    try:
        if need_frontend:
            preflight = _preflight_missing_rows(
                selected_rows, missing, datasets, spec, model, device,
                language, args.preflight_rows,
            )
        else:
            preflight = {
                "schema": "cad_autonomous.zero2cad_missing_frontend_preflight.v1",
                "status": "PASS",
                "requested_rows": args.preflight_rows,
                "evaluated_rows": 0,
                "missing_rows": {split: 0 for split in ("train", "val")},
                "fixed_language": language is not None,
                "samples": [],
            }
        atomic_json(args.output_dir / "missing_frontend_preflight.json", preflight)
        print(json.dumps({key: value for key, value in preflight.items()
                          if key != "samples"}), flush=True)
        if args.preflight_only:
            atomic_json(args.output_dir / "cache_report.json", {
                "schema": "cad_autonomous.zero2cad_cache_preflight_only.v1",
                "status": "COMPLETE",
                "selection": str((args.input_dir / "selection.json").resolve()),
                "selection_sha256": digest(args.input_dir / "selection.json"),
                "reuse_cache": str(args.reuse_cache.resolve()),
                "reuse_cache_sha256": digest(args.reuse_cache),
                "selected_rows": {
                    split: len(selected_rows[split]) for split in ("train", "val")
                },
                "preflight": preflight,
                "elapsed_seconds": time.monotonic() - started,
            })
            print(f"MISSING_FRONTEND_PREFLIGHT_COMPLETE={args.output_dir}", flush=True)
            return
        for split in ("train", "val"):
            descriptors = []
            shard_rows = []
            reused_count = built_count = 0
            for index, source_row in enumerate(selected_rows[split]):
                sample_id = source_row["sample_id"]
                row = reusable.get(sample_id)
                if row is not None:
                    row = {
                        "features": dict(row["features"]),
                        "targets": dict(row["targets"]),
                        "metadata": copy.deepcopy(row["metadata"]),
                    }
                    reused_count += 1
                else:
                    assert datasets is not None and model is not None
                    row = _build_row(datasets[split], index, spec, model, device)
                    built_count += 1
                row_source_id = _row_source_id(row)
                if row_source_id != sample_id:
                    raise ValueError(f"sample identity changed while caching: {sample_id}")
                if language is not None:
                    row = _add_fixed_language(row, language)
                shard_rows.append(row)
                if len(shard_rows) == args.shard_size or index + 1 == len(selected_rows[split]):
                    descriptor = _write_shard(
                        args.output_dir, split, len(descriptors), shard_rows
                    )
                    descriptors.append(descriptor)
                    print(json.dumps({
                        "event": "shard_complete",
                        "split": split,
                        "shard": len(descriptors),
                        "completed": index + 1,
                        "total": len(selected_rows[split]),
                        "reused": reused_count,
                        "built": built_count,
                    }), flush=True)
                    shard_rows = []
            split_reports[split] = {
                "rows": len(selected_rows[split]),
                "reused_rows": reused_count,
                "new_frontend_rows": built_count,
                "shards": descriptors,
            }
    finally:
        if lock is not None:
            lock.close()

    index_payload = {
        "schema": INDEX_SCHEMA,
        "status": "COMPLETE",
        "source_schema": SCHEMA,
        "spec": spec,
        "initialization": initialization,
        "selection": str((args.input_dir / "selection.json").resolve()),
        "selection_sha256": digest(args.input_dir / "selection.json"),
        "reuse_cache": str(args.reuse_cache.resolve()),
        "reuse_cache_sha256": digest(args.reuse_cache),
        "fixed_language": bool(language),
        "language_contract": language,
        "splits": split_reports,
        "elapsed_seconds": time.monotonic() - started,
        "sources": source_hashes(ROOT),
    }
    atomic_json(args.output_dir / "cache_index.json", index_payload)
    atomic_json(args.output_dir / "cache_report.json", {
        key: value for key, value in index_payload.items()
        if key not in ("spec", "initialization", "splits", "sources")
    } | {
        "split_counts": {
            split: {key: value for key, value in report.items() if key != "shards"}
            for split, report in split_reports.items()
        },
        "index_sha256": digest(args.output_dir / "cache_index.json"),
    })
    print(f"SHARDED_CACHE_COMPLETE={args.output_dir / 'cache_index.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "cache"))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-cache", type=Path)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1, 3), default=0)
    parser.add_argument("--fixed-language", action="store_true")
    parser.add_argument("--preflight-rows", type=int, default=8,
                        help="new frontend rows to build before any feature shard is written")
    parser.add_argument("--preflight-only", action="store_true",
                        help="validate missing frontend rows without building feature shards")
    args = parser.parse_args()
    if (args.shard_size < 1 or args.train_limit < 0 or args.val_limit < 0
            or args.preflight_rows < 1):
        raise ValueError("positive shard size and nonnegative limits required")
    configure_legacy()
    if args.phase == "select":
        select(args)
    else:
        if args.input_dir is None or args.reuse_cache is None:
            raise ValueError("cache phase requires --input-dir and --reuse-cache")
        cache(args)


if __name__ == "__main__":
    main()
