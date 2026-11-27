#!/usr/bin/env python3
"""Build a bounded seen-part multi-step memorization dataset.

Every selected transition is in the canonical train split.  The selector first
keeps every state-continuous trajectory already present in the current 10k
single-step train manifest, then fills the requested budget with unused
transitions from the same train-seen designs.  Per-transition provenance keeps
those two scopes separate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Iterable

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import (CAPACITY, DEFAULT_CHECKPOINT, DEFAULT_CONFIG, SCHEMA,
                              configure_legacy, frozen_features, load_frozen_c)
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.language import encode_fixed_scale_text, fixed_text_for_row
from minimal_cad.probe_inputs import encode_probe_targets, rebuild_probe_observation
from tools.prepare_autonomous_cache import REMOVED_FEATURES
from tools.prepare_multistep32 import _eligible, _loads, _material_change_mm3
from tools.prepare_scale1000 import BREP, PARENT


DEFAULT_SINGLE_STEP_SELECTION = Path(
    "/data1/LFM_data/cad_vla_flow_runs/"
    "cad_autonomous_real10000_language_fixed_single_step_20260924_v1/selection"
)
DEFAULT_SINGLE_STEP_CONTRACT = Path(
    "/data1/LFM_data/"
    "cad_autonomous_real10000_language_fixed_single_step_20260926_50000_24000_refine_v1/"
    "final.pt"
)


def design_key(row: dict) -> tuple[str, str]:
    return str(row.get("source_dataset") or ""), str(row["design_id"])


def source_matches(row: dict, source_dataset: str | None) -> bool:
    return source_dataset is None or str(row.get("source_dataset") or "") == source_dataset


def state_continuous(left: dict, right: dict) -> bool:
    return (
        design_key(left) == design_key(right)
        and int(right.get("step_index") or 0) == int(left.get("step_index") or 0) + 1
        and str(left["original_next"]["step_path"]) == str(right["current"]["step_path"])
        and str(left["goal"]["step_path"]) == str(right["goal"]["step_path"])
    )


def material_change_eligible(row: dict, minimum_mm3: float) -> bool:
    value = _material_change_mm3(row)
    return math.isfinite(value) and value >= minimum_mm3


def continuous_runs(
    rows: Iterable[dict],
    minimum: int = 2,
    min_material_change_mm3: float = 0.0,
) -> list[list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[design_key(row)].append(row)
    result = []
    for values in grouped.values():
        values.sort(key=lambda row: (int(row.get("step_index") or 0), str(row["sample_id"])))
        current: list[dict] = []
        for row in values:
            if not material_change_eligible(row, min_material_change_mm3):
                if len(current) >= minimum:
                    result.append(current)
                current = []
                continue
            if current and not state_continuous(current[-1], row):
                if len(current) >= minimum:
                    result.append(current)
                current = []
            current.append(row)
        if len(current) >= minimum:
            result.append(current)
    return result


def partition_run(
    run: list[dict],
    maximum_steps: int = 3,
    exact_steps: int | None = None,
) -> list[list[dict]]:
    """Partition one run into disjoint 2/3-step trajectories without singletons."""
    if exact_steps is not None:
        if exact_steps < 2:
            raise ValueError("exact trajectory length must be at least 2")
        return [run[offset:offset + exact_steps]
                for offset in range(0, len(run) - exact_steps + 1, exact_steps)]
    if maximum_steps != 3:
        raise ValueError("only 3-step trajectory capacity is supported")
    chunks = []
    cursor = 0
    remaining = len(run)
    while remaining >= 2:
        size = 2 if remaining in (2, 4) else 3
        chunks.append(run[cursor:cursor + size])
        cursor += size
        remaining -= size
    return chunks


def _chunk_score(chunk: list[dict], exact_ids: set[str]) -> tuple:
    changes = [_material_change_mm3(row) for row in chunk]
    finite = [value for value in changes if math.isfinite(value)]
    operations = {row["macro_action"]["operation"] for row in chunk}
    curves = {name for row in chunk for name in row["profile_target_statistics"]["curve_types"]}
    return (
        sum(str(row["sample_id"]) in exact_ids for row in chunk),
        len(operations), len(curves), min(finite) if finite else -1.0,
        sum(finite), -int(chunk[0].get("step_index") or 0),
        design_key(chunk[0]),
    )


def choose_chunks(chunks: list[list[dict]], count: int, exact_ids: set[str]) -> list[list[dict]]:
    """Choose disjoint 2/3-step chunks whose transition count is exactly count."""
    by_size = {2: [], 3: []}
    for chunk in chunks:
        if len(chunk) in by_size:
            by_size[len(chunk)].append(chunk)
    for size in by_size:
        by_size[size].sort(key=lambda value: _chunk_score(value, exact_ids), reverse=True)

    solution = None
    for threes in range(min(len(by_size[3]), count // 3), -1, -1):
        remainder = count - 3 * threes
        if remainder >= 0 and remainder % 2 == 0 and remainder // 2 <= len(by_size[2]):
            solution = threes, remainder // 2
            break
    if solution is None:
        raise ValueError(
            f"cannot compose {count} transitions from "
            f"{len(by_size[3])} three-step and {len(by_size[2])} two-step trajectories"
        )
    threes, twos = solution
    return by_size[3][:threes] + by_size[2][:twos]


def choose_fixed_chunks(
    chunks: list[list[dict]],
    count: int,
    exact_ids: set[str],
    trajectory_length: int,
    use_all_available: bool = False,
) -> list[list[dict]]:
    if trajectory_length < 2:
        raise ValueError("trajectory length must be at least 2")
    matching = [chunk for chunk in chunks if len(chunk) == trajectory_length]
    matching.sort(key=lambda value: _chunk_score(value, exact_ids), reverse=True)
    available = len(matching) * trajectory_length
    if count % trajectory_length:
        raise ValueError(
            f"transition count {count} is not divisible by trajectory length {trajectory_length}"
        )
    if available < count:
        if not use_all_available:
            raise ValueError(
                f"requested {count} transitions but only {available} are available in "
                f"disjoint {trajectory_length}-step trajectories; pass --use-all-available "
                "to materialize the actual capacity"
            )
        count = available
    return matching[:count // trajectory_length]


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                rows.append(_loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def select(args: argparse.Namespace) -> None:
    from cad_vla_flow import canonical_dataset as canonical
    from cad_vla_flow.smoke_subset import selected_index

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    source_manifest = args.single_step_selection / "train.jsonl"
    source_receipt = args.single_step_selection / "subset.json"
    for path in (source_manifest, source_receipt, args.template_contract):
        if not path.is_file():
            raise FileNotFoundError(path)

    receipt = json.loads(source_receipt.read_text(encoding="utf-8"))
    train_claim = receipt["selected"]["train"]
    if (int(train_claim["rows"]) != 10000
            or digest(source_manifest) != train_claim["sha256"]):
        raise ValueError("single-step train manifest differs from its 10k receipt")

    exact_rows = [
        row for row in read_jsonl(source_manifest)
        if source_matches(row, args.source_dataset) and _eligible(row)
    ]
    exact_ids = {str(row["sample_id"]) for row in exact_rows}
    seen_designs = {design_key(row) for row in exact_rows}
    exact_admitted = [
        row for row in exact_rows
        if material_change_eligible(row, args.min_material_change_mm3)
    ]
    exact_chunks = [
        chunk
        for run in continuous_runs(
            exact_rows,
            minimum=args.trajectory_length or 2,
            min_material_change_mm3=args.min_material_change_mm3,
        )
        for chunk in partition_run(run, exact_steps=args.trajectory_length or None)
    ]
    exact_available = sum(len(chunk) for chunk in exact_chunks)
    exact_budget = min(exact_available, args.transition_count)
    if args.all_canonical_designs:
        # Build trajectories from the complete canonical source in one pass.
        # The old 10k membership remains metadata only; preselecting its chunks
        # can split a longer run at the seen/unseen boundary.
        selected = []
    elif args.use_all_available:
        selected = list(exact_chunks)
    elif args.trajectory_length:
        exact_budget -= exact_budget % args.trajectory_length
        selected = choose_fixed_chunks(
            exact_chunks, exact_budget, exact_ids, args.trajectory_length,
        ) if exact_budget else []
    else:
        while exact_budget and exact_budget != 2 and exact_budget % 2 == 1:
            exact_budget -= 1
        selected = choose_chunks(exact_chunks, exact_budget, exact_ids) if exact_budget else []
    used = {str(row["sample_id"]) for chunk in selected for row in chunk}

    grouped_parent: dict[tuple[str, str], list[dict]] = defaultdict(list)
    scanned = 0
    with (PARENT / "train.canonical.jsonl").open("rb") as stream:
        for line in stream:
            row = _loads(line)
            scanned += 1
            if (source_matches(row, args.source_dataset)
                    and (args.all_canonical_designs or design_key(row) in seen_designs)
                    and _eligible(row)):
                grouped_parent[design_key(row)].append(row)

    supplemental_chunks = []
    for run in continuous_runs(
        (row for values in grouped_parent.values() for row in values),
        minimum=args.trajectory_length or 2,
        min_material_change_mm3=args.min_material_change_mm3,
    ):
        segment = []
        for row in run:
            if str(row["sample_id"]) in used:
                supplemental_chunks.extend(partition_run(
                    segment, exact_steps=args.trajectory_length or None,
                ))
                segment = []
            else:
                segment.append(row)
        supplemental_chunks.extend(partition_run(
            segment, exact_steps=args.trajectory_length or None,
        ))

    remaining = args.transition_count - sum(len(chunk) for chunk in selected)
    if args.use_all_available:
        selected.extend(supplemental_chunks)
    elif args.trajectory_length:
        selected.extend(choose_fixed_chunks(
            supplemental_chunks, remaining, exact_ids, args.trajectory_length,
            use_all_available=args.use_all_available,
        ))
    else:
        selected.extend(choose_chunks(supplemental_chunks, remaining, exact_ids))
    flat = [row for chunk in selected for row in chunk]
    if (not args.use_all_available and len(flat) != args.transition_count
            or len({row["sample_id"] for row in flat}) != len(flat)):
        raise AssertionError("multi-step selection count or uniqueness contract failed")
    if not flat:
        raise ValueError("no trajectories satisfy the requested selection contract")
    if args.source_dataset and any(
            not source_matches(row, args.source_dataset) for row in flat):
        raise AssertionError("source-isolated selection contains another dataset")
    if args.trajectory_length and any(len(chunk) != args.trajectory_length for chunk in selected):
        raise AssertionError("fixed-length selection emitted a trajectory of the wrong length")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    materialized = {
        str(row["sample_id"]): canonical._materialise_asset_paths(row, manifest_base=PARENT)
        for row in flat
    }
    selected_rows = [materialized[str(row["sample_id"])] for row in flat]
    write_jsonl(args.output_dir / "train.jsonl", selected_rows)
    write_jsonl(args.output_dir / "val.jsonl", selected_rows)

    sample_ids = set(materialized)
    pointer_index, pointer_scanned = selected_index(BREP, sample_ids)
    atomic_json(args.output_dir / "pointercad_brep_index.json", pointer_index)

    source_config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    source_config["data"].update({
        "train_manifest": str((args.output_dir / "train.jsonl").resolve()),
        "val_manifest": str((args.output_dir / "val.jsonl").resolve()),
        "pointercad_brep_index": str((args.output_dir / "pointercad_brep_index.json").resolve()),
        "profile_capacity": copy.deepcopy(CAPACITY),
        "max_train_rows": len(flat),
        "max_val_rows": len(flat),
    })
    source_config["data"].pop("test_manifest", None)
    atomic_json(args.output_dir / "source_config.json", source_config)

    template = torch.load(args.template_contract, map_location="cpu", weights_only=False, mmap=True)
    if "spec" not in template:
        raise ValueError("template contract does not contain a model spec")
    spec = copy.deepcopy(template["spec"])
    atomic_json(args.output_dir / "spec.json", spec)

    trajectories = []
    checkpoint_seen_count = 0
    for index, chunk in enumerate(selected):
        rows = []
        for position, row in enumerate(chunk):
            sample_id = str(row["sample_id"])
            checkpoint_seen = sample_id in exact_ids
            checkpoint_seen_count += int(checkpoint_seen)
            rows.append({
                "position": position,
                "sample_id": sample_id,
                "step_index": int(row.get("step_index") or 0),
                "single_step_checkpoint_seen": checkpoint_seen,
                "operation": row["macro_action"]["operation"],
                "curve_types": sorted(row["profile_target_statistics"]["curve_types"]),
                "material_change_mm3": _material_change_mm3(row),
                "current_step": row["current"]["step_path"],
                "immediate_next_step": row["surrogate_supervision"]["surrogate_step_path"],
                "original_next_step": row["original_next"]["step_path"],
                "final_goal_step": row["goal"]["step_path"],
            })
        trajectories.append({
            "trajectory_id": f"trajectory_{index:04d}",
            "source_dataset": design_key(chunk[0])[0],
            "design_id": design_key(chunk[0])[1],
            "length": len(chunk),
            "rows": rows,
        })

    report = {
        "schema": "cad_autonomous.seen_multistep500_selection.v1",
        "status": "COMPLETE",
        "requested_transition_count": args.transition_count,
        "transition_count": len(flat),
        "available_transition_count": exact_available + sum(map(len, supplemental_chunks)),
        "trajectory_count": len(trajectories),
        "trajectory_length_histogram": {
            str(length): sum(row["length"] == length for row in trajectories)
            for length in sorted({row["length"] for row in trajectories})
        },
        "single_step_checkpoint_seen_count": checkpoint_seen_count,
        "single_step_checkpoint_seen_rate": checkpoint_seen_count / len(flat),
        "trajectory_length": args.trajectory_length or "mixed_2_or_3",
        "minimum_material_change_mm3": args.min_material_change_mm3,
        "source_selection_eligible_rows": len(exact_rows),
        "source_selection_material_admitted_rows": len(exact_admitted),
        "source_selection_material_filtered_rows": len(exact_rows) - len(exact_admitted),
        "source_dataset_filter": args.source_dataset,
        "source_dataset_isolated": args.source_dataset is not None,
        "all_canonical_designs": bool(args.all_canonical_designs),
        "use_all_available": args.use_all_available,
        "same_train_design_count": len({(row["source_dataset"], row["design_id"])
                                         for row in trajectories}),
        "all_rows_from_canonical_train": True,
        "all_rows_used_for_multistep_finetuning": True,
        "validation_replays_finetuning_rows": True,
        "validation_scope": "exact_multistep_memorization_not_generalization",
        "goal_policy": "fixed_design_final_goal_at_every_transition",
        "target_policy": "immediate_surrogate_next_action",
        "trajectory_state_policy": "recorded_GT_current_states_with_exact_state_continuity",
        "closed_loop_policy": "not_applied_during_dataset_construction",
        "source_rows_scanned": scanned,
        "pointer_index_rows_scanned": pointer_scanned,
        "source_single_step_selection": str(args.single_step_selection.resolve()),
        "source_single_step_manifest_sha256": digest(source_manifest),
        "template_contract": str(args.template_contract.resolve()),
        "template_contract_sha256": digest(args.template_contract),
        "trajectories": trajectories,
        "sources": source_hashes(ROOT),
    }
    atomic_json(args.output_dir / "selection.json", report)
    print(json.dumps({key: report[key] for key in (
        "status", "transition_count", "trajectory_count", "trajectory_length_histogram",
        "single_step_checkpoint_seen_count", "single_step_checkpoint_seen_rate",
        "same_train_design_count",
    )}, ensure_ascii=False), flush=True)


def dataset_for(directory: Path):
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
    count = int(config["data"]["max_train_rows"])
    data = dict(config["data"], max_val_rows=count)
    dataset = _dataset(Path(data["train_manifest"]), vocab, data,
                       distance, execution, training=False)
    if len(dataset) != count:
        raise ValueError(f"dataset count differs: {len(dataset)} != {count}")
    return dataset


def prepare(args: argparse.Namespace) -> None:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    dataset = dataset_for(args.input_dir)
    spec = json.loads((args.input_dir / "spec.json").read_text(encoding="utf-8"))
    selection = json.loads((args.input_dir / "selection.json").read_text(encoding="utf-8"))
    declared = {
        row["sample_id"]: (trajectory["trajectory_id"], row["position"],
                           row["single_step_checkpoint_seen"])
        for trajectory in selection["trajectories"] for row in trajectory["rows"]
    }
    language = spec.get("language_contract") or {}
    if language.get("schema") != "cad_autonomous.language_condition.fixed_scale.v1":
        raise ValueError("template does not contain the fixed-language contract")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows_dir = args.output_dir / "rows"
    rows_dir.mkdir()
    audits = []
    started = time.monotonic()
    for index in range(len(dataset)):
        original = dataset[index]
        observation, metadata = rebuild_probe_observation(
            dataset, index, original["goal_surface_path"], original["goal_step_path"],
            condition_id=f"seen_multistep500_{index:04d}", source_row_limit=len(dataset),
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
        source_sample_id = str(original["sample_id"])
        trajectory_id, position, checkpoint_seen = declared[source_sample_id]
        metadata.update({
            "split": "train_and_memorization_val",
            "row_index": index,
            "trajectory_id": trajectory_id,
            "trajectory_position": position,
            "canonical_step_index": int(dataset.base.rows[index].get("step_index") or 0),
            "profile_schema_json": copy.deepcopy(original["profile_schema_json"]),
            "source_profile_path": original["profile_target_path"],
            "source_sample_id": source_sample_id,
            "single_step_checkpoint_seen": bool(checkpoint_seen),
            "target_step": surrogate["surrogate_step_path"],
            "target_point_path": surrogate["surrogate_surface_path"],
            "goal_step": original["goal_step_path"],
            "goal_point_path": original["goal_surface_path"],
            "original_next_step": original["next_step_path"],
            "comparison_target": "immediate_surrogate_next_with_fixed_final_goal",
        })
        provisional = {"targets": targets, "metadata": metadata}
        language_text = fixed_text_for_row(provisional)
        token_ids, token_mask = encode_fixed_scale_text(
            language_text, language["vocab"], int(language["max_tokens"]),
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
        with (rows_dir / f"{index:04d}.pt").open("xb") as stream:
            torch.save(value, stream)
        audits.append({
            "row": index,
            "trajectory_id": trajectory_id,
            "trajectory_position": position,
            "sample_id": metadata["sample_id"],
            "source_sample_id": source_sample_id,
            "single_step_checkpoint_seen": bool(checkpoint_seen),
            "canonical_step_index": metadata["canonical_step_index"],
            "current_step": metadata["current_step"],
            "target_step": metadata["target_step"],
            "goal_step": metadata["goal_step"],
        })
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(dataset):
            print(json.dumps({"event": "prepared", "completed": index + 1,
                              "total": len(dataset)}, ensure_ascii=False), flush=True)

    atomic_json(args.output_dir / "spec.json", spec)
    atomic_json(args.output_dir / "prepared.json", {
        "schema": "cad_autonomous.seen_multistep500_prepared.v1",
        "status": "COMPLETE",
        "transition_count": len(audits),
        "train_count": len(audits),
        "val_count": len(audits),
        "validation_replays_finetuning_rows": True,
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
    physical_gpu = str(args.physical_gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu or not torch.cuda.is_available():
        raise RuntimeError(f"explicit physical GPU{physical_gpu} CUDA access required")
    proof = json.loads((args.input_dir / "prepared.json").read_text(encoding="utf-8"))
    if proof.get("status") != "COMPLETE" or digest(args.input_dir / "spec.json") != proof["spec_sha256"]:
        raise ValueError("prepared inputs are incomplete or changed")

    lock_path = Path(f"/tmp/cad_vla_minimal_gpu{physical_gpu}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        receipt = json.loads(Path(config["data"]["smoke_subset_receipt"]).read_text(encoding="utf-8"))
        from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
        vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
        frontend, initialization = load_frozen_c(
            DEFAULT_CHECKPOINT, config, receipt, vocab, torch.device("cuda:0"),
        )
        cached_rows = []
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for audit in proof["rows"]:
            index = int(audit["row"])
            item = torch.load(args.input_dir / "rows" / f"{index:04d}.pt",
                              map_location="cpu", weights_only=False)
            features = frozen_features(frontend, item["observation"], torch.device("cuda:0"))
            for key in REMOVED_FEATURES:
                features.pop(key, None)
            features["language_token_ids"] = item["language_token_ids"]
            features["language_token_mask"] = item["language_token_mask"]
            cached_rows.append({
                "features": features,
                "targets": item["targets"],
                "metadata": item["metadata"],
            })
            if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(proof["rows"]):
                print(json.dumps({"event": "cached", "completed": index + 1,
                                  "total": len(proof["rows"])}), flush=True)
        result = {
            "schema": SCHEMA,
            "spec": json.loads((args.input_dir / "spec.json").read_text(encoding="utf-8")),
            "train": cached_rows,
            "val": list(cached_rows),
            "initialization": initialization,
            "provenance": proof,
        }
        cache_path = args.output_dir / "cache.pt"
        with cache_path.open("xb") as stream:
            torch.save(result, stream)
        atomic_json(args.output_dir / "cache_report.json", {
            "schema": "cad_autonomous.seen_multistep500_cache.v1",
            "status": "COMPLETE",
            "train_count": len(cached_rows),
            "val_count": len(cached_rows),
            "validation_replays_finetuning_rows": True,
            "cache": str(cache_path.resolve()),
            "cache_sha256": digest(cache_path),
            "source_prepared": str(args.input_dir.resolve()),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            "sources": source_hashes(ROOT),
        })
    print(f"CACHE_COMPLETE={cache_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "prepare", "cache"))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--single-step-selection", type=Path,
                        default=DEFAULT_SINGLE_STEP_SELECTION)
    parser.add_argument("--template-contract", type=Path, default=DEFAULT_SINGLE_STEP_CONTRACT)
    parser.add_argument("--transition-count", type=int, default=500)
    parser.add_argument("--trajectory-length", type=int, choices=(2, 3), default=0,
                        help="0 preserves mixed 2/3-step mode; use 3 for strict three-step data")
    parser.add_argument("--min-material-change-mm3", type=float, default=0.0)
    parser.add_argument("--use-all-available", action="store_true",
                        help="build every available disjoint trajectory, including mixed 2/3-step mode")
    parser.add_argument("--source-dataset", choices=("fusion360_gallery", "zero_to_cad"),
                        help="isolate selection to one canonical source dataset")
    parser.add_argument("--all-canonical-designs", action="store_true",
                        help="allow canonical-train designs absent from the old 10k selection")
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1, 3), default=0)
    args = parser.parse_args()
    if args.phase != "select" and args.input_dir is None:
        parser.error("--input-dir is required for prepare/cache")
    if args.all_canonical_designs and args.phase != "select":
        parser.error("--all-canonical-designs applies only to selection")
    if not 2 <= args.transition_count <= 500:
        parser.error("transition-count must be in [2, 500]")
    if (not math.isfinite(args.min_material_change_mm3)
            or args.min_material_change_mm3 < 0):
        parser.error("min-material-change-mm3 must be finite and nonnegative")
    if args.trajectory_length and args.transition_count % args.trajectory_length:
        parser.error("transition-count must be divisible by trajectory-length")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20260927)
    configure_legacy()
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
