#!/usr/bin/env python3
"""Materialize observation templates required by executed-state rollouts."""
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

from minimal_cad.data import OBSERVATION_FIELDS, configure_legacy, targets_and_metadata
from minimal_cad.io import atomic_json, digest, source_hashes
from tools.cache_fusion360_native_multistep import datasets, trajectory_lookup


SCHEMA = "cad_autonomous.fusion360_rollout_templates.v1"
CONTRACT_FIELDS = (
    "operation_executable_mask",
    "extent_executable_mask",
    "extent_direction_compatibility",
    "extent_distance_valid",
)


def observation_template(item: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "current_points", "current_normals", "goal_points", "goal_normals",
        "point_mask", "entity_features", "entity_mask", "pointer_mask",
        "pointercad_face_grids", "pointercad_face_mask", "pointercad_edge_grids",
        "pointercad_edge_faces", "pointercad_edge_mask", "pointercad_edge_reverse_index",
    } | set(CONTRACT_FIELDS) | {
        "normalization_center",
        "normalization_scale",
    }
    missing = sorted(field for field in required if field not in item)
    if missing:
        raise KeyError(f"rollout observation is missing fields: {missing}")
    fields = required | {field for field in OBSERVATION_FIELDS if field in item}
    result: dict[str, Any] = {"schema": "minimal_cad.rollout_template_observation.v1"}
    for field in sorted(fields):
        value = item[field]
        result[field] = value.detach().cpu().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensorization-dir", type=Path, required=True)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=0)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    if args.train_limit < 0:
        parser.error("train-limit must be nonnegative")

    config_path = args.tensorization_dir / "source_config.json"
    tensor_report_path = args.tensorization_dir / "tensorization_report.json"
    selection_path = args.selection_dir / "selection.json"
    trajectory_path = args.selection_dir / "trajectories.jsonl"
    for path in (config_path, tensor_report_path, selection_path, trajectory_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    tensor_report = json.loads(tensor_report_path.read_text(encoding="utf-8"))
    if (tensor_report.get("status") != "PASS"
            or not tensor_report.get("native_next_preserved")
            or tensor_report.get("surrogate_substitution_used")):
        raise ValueError("native tensorization contract did not pass")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    available = int(config["data"]["max_train_rows"])
    selected = min(available, args.train_limit) if args.train_limit else available
    config["data"]["max_train_rows"] = selected
    # Dataset construction requires a nonempty validation split, but rollout
    # templates are emitted only for declared training trajectories.
    config["data"]["max_val_rows"] = min(int(config["data"]["max_val_rows"]), 1)

    configure_legacy()
    _, split_datasets = datasets(config)
    dataset = split_datasets["train"]
    declared = trajectory_lookup(trajectory_path)
    profile_contract = config["model"]["profile_flow"]["geometry_fsq"]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows_dir = args.output_dir / "rows"
    rows_dir.mkdir()
    audits = []
    started = time.monotonic()
    for index in range(selected):
        item = dataset[index]
        source_row = dataset.base.rows[index]
        targets, metadata = targets_and_metadata(
            item,
            source_row,
            profile_contract=profile_contract,
            split="train",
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
        payload = {
            "observation": observation_template(item),
            "targets": targets,
            "metadata": metadata,
        }
        path = rows_dir / f"{index:04d}.pt"
        with path.open("xb") as stream:
            torch.save(payload, stream)
        audits.append({
            "row": index,
            "sample_id": sample_id,
            "trajectory_id": trajectory_id,
            "trajectory_position": position,
            "current_step": metadata["current_step"],
            "target_step": metadata["target_step"],
            "goal_step": metadata["goal_step"],
            "target_state_source": metadata["target_state_source"],
            "template_size_bytes": path.stat().st_size,
        })
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == selected:
            print(json.dumps({
                "event": "rollout_template",
                "completed": index + 1,
                "total": selected,
            }), flush=True)

    report = {
        "schema": SCHEMA,
        "status": "COMPLETE",
        "train_count": selected,
        "declared_trajectory_transition_count": len(declared),
        "native_next_preserved": True,
        "surrogate_substitution_used": False,
        "tensorization_report": str(tensor_report_path.resolve()),
        "tensorization_report_sha256": digest(tensor_report_path),
        "selection": str(selection_path.resolve()),
        "selection_sha256": digest(selection_path),
        "trajectories": str(trajectory_path.resolve()),
        "trajectories_sha256": digest(trajectory_path),
        "elapsed_seconds": time.monotonic() - started,
        "rows": audits,
        "sources": source_hashes(ROOT),
    }
    atomic_json(args.output_dir / "templates_report.json", report)
    print(f"ROLLOUT_TEMPLATES_COMPLETE={args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
