#!/usr/bin/env python3
"""Build a bounded seen-design multi-step cache for supervised post-training.

The experiment keeps the existing one-step policy architecture. Each row is
one transition from a longer trajectory, conditioned on the trajectory's
final goal. The selector supports either a strict eight-action same-design
holdout or a four-action exact-train memorization check. Seven other seen
designs contribute four auxiliary train rows each. The resulting cache is
exactly train=32, val=4.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import (CAPACITY, DEFAULT_CHECKPOINT, DEFAULT_CONFIG, SCHEMA,
                              configure_legacy, frozen_features, load_frozen_c)
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.language import encode_fixed_scale_text, fixed_text_for_row
from minimal_cad.probe_inputs import encode_probe_targets, rebuild_probe_observation
from tools.prepare_autonomous_cache import REMOVED_FEATURES


PARENT = Path(
    "/data1/LFM_data/cad_vla_flow_runs/"
    "cad_flow_canonical_fusion_zero2cad_full_20260810_155949/dataset"
)
PARENT_TRAIN = PARENT / "train.canonical.jsonl"
BREP_INDEX = Path(
    "/data1/LFM_data/cad_vla_flow_runs/"
    "cad_flow_pointercad_brep_r12_full_20260906_203210/pointercad_brep_index.json"
)
DEFAULT_TEMPLATE_CACHE = Path(
    "/home/amax/LFM/cad_vla_flow_runs/"
    "cad_autonomous_real512_language_fixed_20260923_v1/cache/cache.pt"
)

# These designs are part of the latest fixed-language train split. The first
# has a long consecutive executable run; the others supply auxiliary rows.
# Together they include Cut, Line, Circle, and mixed Line/Circle trajectories.
PREFERRED_DESIGNS = (
    "zero2cad_design_b9244eafc120bb482bbc6667",
    "zero2cad_design_52e1ee6c4f933b60f81a8274",
    "zero2cad_design_d6c8500b7a8190a2440d9f3d",
    "zero2cad_design_3c52138dbacd40fcaa826633",
    "zero2cad_design_de476fd5f6fdd9586d776e48",
    "zero2cad_design_26148ef976d6614887ad667e",
    "zero2cad_design_60eb33b9ee37c9c1738fd12b",
    "zero2cad_design_ac341015d2653748427bff8a",
)
STRICT_TRAJECTORY_DESIGN = PREFERRED_DESIGNS[0]
MEMORIZATION_TRAJECTORY_DESIGN = "115629_40d61053_0000"


def _loads(line: bytes) -> dict:
    try:
        import orjson
    except ImportError:
        return json.loads(line)
    return orjson.loads(line)


def _eligible(row: dict) -> bool:
    stats = row["profile_target_statistics"]
    limits = (
        ("profile_count", "max_profiles"),
        ("maximum_loops_per_profile", "max_loops"),
        ("maximum_curves_per_loop", "max_curves"),
    )
    if any(int(stats[name]) > int(CAPACITY[key]) for name, key in limits):
        return False
    if set(stats["curve_types"]) - {"Line3D", "Circle3D", "Arc3D"}:
        return False
    macro = row["macro_action"]
    return (macro["operation"] in {"JoinFeatureOperation", "CutFeatureOperation"}
            and macro["extent_type"] == "OneSideFeatureExtentType")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _consecutive_runs(rows: list[dict]) -> list[list[dict]]:
    runs: list[list[dict]] = []
    current: list[dict] = []
    for row in rows:
        step = int(row.get("step_index") or 0)
        if current and step != int(current[-1].get("step_index") or 0) + 1:
            runs.append(current)
            current = []
        current.append(row)
    if current:
        runs.append(current)
    return runs


def _material_change_mm3(row: dict) -> float:
    metrics = (row.get("surrogate_supervision", {}).get("execution", {}).get("metrics", {}))
    value = metrics.get("kernel_target_change_volume")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) and result >= 0 else float("nan")


def _select_strict_chain(rows: list[dict], length: int, start_step: int | None) -> list[dict]:
    candidates = []
    for run in _consecutive_runs(rows):
        for offset in range(len(run) - length + 1):
            window = run[offset:offset + length]
            if start_step is None or int(window[0].get("step_index") or 0) == start_step:
                candidates.append(window)
    if not candidates:
        qualifier = "" if start_step is None else f" from step {start_step}"
        raise ValueError(f"no {length}-action consecutive trajectory exists{qualifier}")
    return max(candidates, key=lambda window: (
        min(_material_change_mm3(row) for row in window),
        sum(_material_change_mm3(row) for row in window),
        -int(window[0].get("step_index") or 0),
    ))


def select(args: argparse.Namespace) -> None:
    from cad_vla_flow import canonical_dataset as canonical
    from cad_vla_flow.smoke_subset import selected_index

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    template = torch.load(args.template_cache, map_location="cpu", weights_only=False, mmap=True)
    if len(template.get("train", [])) != 448 or len(template.get("val", [])) != 64:
        raise ValueError("template must be the fixed-language real512 cache")
    seen_designs = {str(row["metadata"]["design_id"]) for row in template["train"]}
    if args.strict_design is not None and args.selection_policy != "seen4_memorization":
        raise ValueError("--strict-design is supported only for seen4_memorization")
    if args.strict_start_step is not None and args.selection_policy != "seen4_memorization":
        raise ValueError("--strict-start-step is supported only for seen4_memorization")
    strict_design = (args.strict_design or MEMORIZATION_TRAJECTORY_DESIGN
                     if args.selection_policy == "seen4_memorization" else STRICT_TRAJECTORY_DESIGN)
    if args.selection_policy == "seen4_memorization":
        auxiliaries = tuple(design for design in PREFERRED_DESIGNS if design != strict_design)[:7]
        designs = (strict_design,) + auxiliaries
    else:
        designs = PREFERRED_DESIGNS
    # In memorization mode the explicit strict design is added to this run's
    # train split, so it need not have appeared in the source checkpoint.
    # Auxiliary designs remain checkpoint-seen to keep the other 28 rows fixed.
    required_checkpoint_seen = (
        set(auxiliaries) if args.selection_policy == "seen4_memorization" else set(designs)
    )
    missing_seen = required_checkpoint_seen - seen_designs
    if missing_seen:
        raise ValueError(f"preferred designs are not in template train: {sorted(missing_seen)}")

    grouped = {design: [] for design in designs}
    scanned = 0
    with PARENT_TRAIN.open("rb") as stream:
        for line in stream:
            row = _loads(line)
            scanned += 1
            design = str(row["design_id"])
            if design in grouped and _eligible(row):
                grouped[design].append(
                    canonical._materialise_asset_paths(row, manifest_base=PARENT)
                )

    for design, rows in grouped.items():
        rows.sort(key=lambda row: (int(row.get("step_index") or 0), str(row["sample_id"])))
        if len(rows) < 4:
            raise ValueError(f"{design} has only {len(rows)} eligible transitions")

    required_chain = 4 if args.selection_policy == "seen4_memorization" else 8
    strict_chain = _select_strict_chain(
        grouped[strict_design], required_chain, args.strict_start_step,
    )
    material_changes = [_material_change_mm3(row) for row in strict_chain]
    if any(not math.isfinite(value) or value < args.min_material_change_mm3
           for value in material_changes):
        raise ValueError(
            "strict trajectory contains an unavailable or undersized material change: "
            f"{material_changes} < {args.min_material_change_mm3}"
        )
    if args.selection_policy == "seen4_memorization":
        strict_train, val_rows = strict_chain, list(strict_chain)
    else:
        strict_train, val_rows = strict_chain[:4], strict_chain[4:8]
    auxiliary_rows = [row for design in designs if design != strict_design
                      for row in grouped[design][:4]]
    train_rows = strict_train + auxiliary_rows
    if len(train_rows) != 32 or len(val_rows) != 4:
        raise AssertionError("multi-step selection must be train=32, val=4")
    overlap = {row["sample_id"] for row in train_rows} & {row["sample_id"] for row in val_rows}
    if args.selection_policy == "seen4_memorization":
        if overlap != {row["sample_id"] for row in val_rows}:
            raise ValueError("memorization validation must replay the strict four train transitions")
    elif overlap:
        raise ValueError("holdout train and val transitions overlap")
    if not {row["design_id"] for row in val_rows} <= {row["design_id"] for row in train_rows}:
        raise ValueError("validation must use train-seen designs")

    _write_jsonl(args.output_dir / "train.jsonl", train_rows)
    _write_jsonl(args.output_dir / "val.jsonl", val_rows)
    sample_ids = {str(row["sample_id"]) for row in train_rows + val_rows}
    pointer_index, pointer_scanned = selected_index(BREP_INDEX, sample_ids)
    atomic_json(args.output_dir / "pointercad_brep_index.json", pointer_index)

    source_config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    source_config["data"].update({
        "train_manifest": str((args.output_dir / "train.jsonl").resolve()),
        "val_manifest": str((args.output_dir / "val.jsonl").resolve()),
        "pointercad_brep_index": str((args.output_dir / "pointercad_brep_index.json").resolve()),
        "profile_capacity": copy.deepcopy(CAPACITY),
        "max_train_rows": 32,
        "max_val_rows": 4,
    })
    source_config["data"].pop("test_manifest", None)
    atomic_json(args.output_dir / "source_config.json", source_config)

    selected_by_design = {
        strict_design: strict_chain,
        **{design: grouped[design][:4] for design in designs if design != strict_design},
    }
    val_ids = {str(row["sample_id"]) for row in val_rows}
    trajectory_rows = {}
    for design, selected in selected_by_design.items():
        trajectory_rows[design] = [{
            "split": ("train" if args.selection_policy == "seen4_memorization"
                      else "val" if str(row["sample_id"]) in val_ids else "train"),
            "trajectory_position": index,
            "step_index": int(row.get("step_index") or 0),
            "sample_id": row["sample_id"],
            "operation": row["macro_action"]["operation"],
            "curve_types": row["profile_target_statistics"]["curve_types"],
            "current_step": row["current"]["step_path"],
            "immediate_next_step": row["surrogate_supervision"]["surrogate_step_path"],
            "original_next_step": row["original_next"]["step_path"],
            "final_goal_step": row["goal"]["step_path"],
        } for index, row in enumerate(selected)]
    report = {
        "schema": "cad_autonomous.seen_multistep32_selection.v3",
        "status": "COMPLETE",
        "source_manifest": str(PARENT_TRAIN),
        "source_manifest_sha256": digest(PARENT_TRAIN),
        "template_cache": str(args.template_cache.resolve()),
        "template_cache_sha256": digest(args.template_cache),
        "source_rows_scanned": scanned,
        "pointer_index_rows_scanned": pointer_scanned,
        "train_count": 32,
        "val_count": 4,
        "train_design_count": 8,
        "val_design_count": 1,
        "val_designs_are_train_seen": True,
        "checkpoint_seen_designs": strict_design in seen_designs,
        "strict_design_in_source_checkpoint": strict_design in seen_designs,
        "auxiliary_designs_in_source_checkpoint": True,
        "selection_policy": args.selection_policy,
        "strict_trajectory_design": strict_design,
        "strict_trajectory_train_steps": [int(row["step_index"]) for row in strict_train],
        "strict_trajectory_val_steps": [int(row["step_index"]) for row in val_rows],
        "strict_trajectory_consecutive": True,
        "strict_trajectory_material_change_mm3": material_changes,
        "minimum_material_change_mm3": args.min_material_change_mm3,
        "auxiliary_train_rows": 28,
        "validation_transition_overlap_with_train": args.selection_policy == "seen4_memorization",
        "validation_scope": ("exact_train_transition_memorization"
                             if args.selection_policy == "seen4_memorization"
                             else "same_design_later_transition"),
        "goal_policy": "every_transition_observes_the_design_final_goal",
        "target_policy": "supervision_and_CAD_acceptance_use_immediate_surrogate_next",
        "language_policy": "same_target_conditioned_fixed_family_text_as_source_checkpoint",
        "trajectory_rows": trajectory_rows,
        "sources": source_hashes(ROOT),
    }
    atomic_json(args.output_dir / "selection.json", report)
    print(f"SELECTION_COMPLETE={args.output_dir}", flush=True)


def _datasets(directory: Path):
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ, ParameterExecutionContract
    from cad_vla_flow.train import _dataset

    config = json.loads((directory / "source_config.json").read_text(encoding="utf-8"))
    vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
    distance = OrderedMagnitudeFSQ.from_dict(config["model"]["ordered_magnitude_fsq"])
    execution = ParameterExecutionContract.from_config(
        config["model"]["parameter_execution_contract"],
        vocabulary_operations=vocab.operations,
        vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance.bin_count,
    )
    datasets = {}
    for split, count in (("train", 32), ("val", 4)):
        data = dict(config["data"], max_val_rows=count)
        datasets[split] = _dataset(Path(data[f"{split}_manifest"]), vocab, data,
                                   distance, execution, training=False)
        if len(datasets[split]) != count:
            raise ValueError(f"{split} dataset count differs: {len(datasets[split])} != {count}")
    return config, vocab, datasets


def prepare(args: argparse.Namespace) -> None:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    _, _, datasets = _datasets(args.input_dir)
    template = torch.load(args.template_cache, map_location="cpu", weights_only=False, mmap=True)
    spec = copy.deepcopy(template["spec"])
    language = spec.get("language_contract") or {}
    if language.get("schema") != "cad_autonomous.language_condition.fixed_scale.v1":
        raise ValueError("template does not contain the expected fixed-language contract")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    selection = json.loads((args.input_dir / "selection.json").read_text(encoding="utf-8"))
    positions = {
        str(row["sample_id"]): int(row["trajectory_position"])
        for rows in selection["trajectory_rows"].values() for row in rows
    }
    audits = []
    started = time.monotonic()
    for split, dataset in datasets.items():
        split_dir = args.output_dir / split
        split_dir.mkdir()
        for index in range(len(dataset)):
            original = dataset[index]
            observation, metadata = rebuild_probe_observation(
                dataset, index, original["goal_surface_path"], original["goal_step_path"],
                condition_id=f"seen_multistep_{split}_{index:02d}",
                source_row_limit=32 if split == "train" else 4,
            )
            descriptor = {
                "profile_schema_json": original["profile_schema_json"],
                "pointer": int(original["pointer_target"]),
                "operation": int(original["operation_target"]),
                "extent": int(original["extent_target"]),
                "signed_distance_mm": float(original["signed_distance_mm"]),
            }
            targets = encode_probe_targets(observation, metadata, descriptor, spec)
            surrogate = original["surrogate_supervision"]
            row = dataset.base.rows[index]
            metadata.update({
                "split": split,
                "row_index": index,
                "trajectory_position": positions[str(original["sample_id"])],
                "canonical_step_index": int(row.get("step_index") or 0),
                "profile_schema_json": copy.deepcopy(original["profile_schema_json"]),
                "source_profile_path": original["profile_target_path"],
                "source_sample_id": original["sample_id"],
                "target_step": surrogate["surrogate_step_path"],
                "target_point_path": surrogate["surrogate_surface_path"],
                "goal_step": original["goal_step_path"],
                "goal_point_path": original["goal_surface_path"],
                "original_next_step": original["next_step_path"],
                "comparison_target": "immediate_surrogate_next_with_final_goal_observation",
            })
            provisional = {"targets": targets, "metadata": metadata}
            language_text = fixed_text_for_row(provisional)
            token_ids, token_mask = encode_fixed_scale_text(
                language_text, language["vocab"], int(language["max_tokens"])
            )
            metadata["language_text"] = language_text
            metadata["language_contract"] = copy.deepcopy(language)
            value = {
                "observation": observation,
                "targets": targets,
                "metadata": metadata,
                "language_token_ids": torch.tensor(token_ids, dtype=torch.long),
                "language_token_mask": torch.tensor(token_mask, dtype=torch.bool),
            }
            with (split_dir / f"{index:04d}.pt").open("xb") as stream:
                torch.save(value, stream)
            audit = {
                "split": split,
                "row": index,
                "design_id": metadata["design_id"],
                "sample_id": metadata["sample_id"],
                "trajectory_position": metadata["trajectory_position"],
                "canonical_step_index": metadata["canonical_step_index"],
                "operation": spec["operations"][int(targets["operation"])],
                "distance_mm": float(targets["distance_mm"]),
                "language_text": language_text,
                "current_step": metadata["current_step"],
                "target_step": metadata["target_step"],
                "goal_step": metadata["goal_step"],
            }
            audits.append(audit)
            print(json.dumps({"event": "prepared", **audit}, ensure_ascii=False), flush=True)
    atomic_json(args.output_dir / "spec.json", spec)
    atomic_json(args.output_dir / "prepared.json", {
        "schema": "cad_autonomous.seen_multistep32_prepared.v2",
        "status": "COMPLETE",
        "train_count": 32,
        "val_count": 4,
        "rows": audits,
        "source_selection": str(args.input_dir.resolve()),
        "source_selection_sha256": digest(args.input_dir / "selection.json"),
        "spec_sha256": digest(args.output_dir / "spec.json"),
        "elapsed_seconds": time.monotonic() - started,
        "sources": source_hashes(ROOT),
    })
    print(f"PREPARE_COMPLETE={args.output_dir}", flush=True)


def cache(args: argparse.Namespace) -> None:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to build frozen Sonata/R20-C features")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in {"0", "3", "GPU-9bcacdb0-d674-c6e1-1a75-c02ce4b674b0"}:
        raise ValueError("set CUDA_VISIBLE_DEVICES to physical GPU 0 or 3")
    lock_path = Path("/tmp/cad_vla_minimal_gpu0.lock" if visible == "0"
                     else "/tmp/cad_vla_minimal_gpu3.lock")
    proof = json.loads((args.input_dir / "prepared.json").read_text(encoding="utf-8"))
    if proof.get("status") != "COMPLETE" or proof.get("train_count") != 32 or proof.get("val_count") != 4:
        raise ValueError("prepared receipt is incomplete")
    spec = json.loads((args.input_dir / "spec.json").read_text(encoding="utf-8"))
    if digest(args.input_dir / "spec.json") != proof["spec_sha256"]:
        raise ValueError("prepared spec changed")

    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        receipt = json.loads(Path(config["data"]["smoke_subset_receipt"]).read_text(encoding="utf-8"))
        from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
        vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
        model, initialization = load_frozen_c(
            DEFAULT_CHECKPOINT, config, receipt, vocab, torch.device("cuda:0")
        )
        result = {
            "schema": SCHEMA,
            "spec": spec,
            "train": [],
            "val": [],
            "initialization": initialization,
            "provenance": proof,
        }
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for audit in proof["rows"]:
            split, index = audit["split"], int(audit["row"])
            item = torch.load(args.input_dir / split / f"{index:04d}.pt",
                              map_location="cpu", weights_only=False)
            features = frozen_features(model, item["observation"], torch.device("cuda:0"))
            for key in REMOVED_FEATURES:
                features.pop(key, None)
            features["language_token_ids"] = item["language_token_ids"]
            features["language_token_mask"] = item["language_token_mask"]
            result[split].append({
                "features": features,
                "targets": item["targets"],
                "metadata": item["metadata"],
            })
            print(json.dumps({"event": "cached", "split": split, "row": index}), flush=True)
        if len(result["train"]) != 32 or len(result["val"]) != 4:
            raise AssertionError("cache count contract changed")
        cache_path = args.output_dir / "cache.pt"
        with cache_path.open("xb") as stream:
            torch.save(result, stream)
        atomic_json(args.output_dir / "cache_report.json", {
            "schema": "cad_autonomous.seen_multistep32_cache.v1",
            "status": "COMPLETE",
            "train_count": 32,
            "val_count": 4,
            "seen_design_validation": True,
            "cache": str(cache_path.resolve()),
            "cache_sha256": digest(cache_path),
            "source_prepared": str(args.input_dir.resolve()),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            "sources": source_hashes(ROOT),
        })
    print(f"CACHE_COMPLETE={args.output_dir / 'cache.pt'}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "prepare", "cache"))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--template-cache", type=Path, default=DEFAULT_TEMPLATE_CACHE)
    parser.add_argument("--selection-policy",
                        choices=("strict8_holdout", "seen4_memorization"),
                        default="strict8_holdout")
    parser.add_argument(
        "--strict-design",
        help="explicit four-step train design for seen4_memorization; it may be new to the source checkpoint",
    )
    parser.add_argument("--strict-start-step", type=int,
                        help="first canonical step of the four-action memorization chain")
    parser.add_argument("--min-material-change-mm3", type=float, default=0.0,
                        help="reject strict steps with smaller audited target volume change")
    args = parser.parse_args()
    if args.phase != "select" and args.input_dir is None:
        parser.error("--input-dir is required for prepare/cache")
    if not math.isfinite(args.min_material_change_mm3) or args.min_material_change_mm3 < 0:
        parser.error("--min-material-change-mm3 must be finite and nonnegative")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20260924)
    configure_legacy()
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
