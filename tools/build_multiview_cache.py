#!/usr/bin/env python3
"""Build disjoint, append-only frozen-feature shards for five-view adaptation."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import configure_legacy, frozen_features, load_cache
from minimal_cad.dagger import assert_row_contract, exact_pointer_frame_target
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.multiview import SAMPLING_SCHEMA, view_tasks
from minimal_cad.probe_inputs import rebuild_rollout_observation
from minimal_cad.sharded_cache import INDEX_SCHEMA
from tools.cache_fusion360_native_multistep_sharded import write_shard
from tools.prepare_autonomous_cache import REMOVED_FEATURES

REPORT_SCHEMA = "cad_autonomous.multiview_frozen_cache.v1"


def canonical_targets(observation, metadata, source_row, spec):
    """Copy UVs only if the rebuilt pointer has exactly the canonical frame."""
    from cad_vla_flow.dataset import support_plane_from_entity
    from tools.run_multistep_closed_loop import remap_rollout_target

    pointer = int(source_row["targets"]["pointer"])
    original = source_row["metadata"]["profile_pointer_plane"]
    same_frame = False
    if pointer < len(metadata["entities"]) and bool(observation["pointer_mask"][pointer]):
        actual = support_plane_from_entity(metadata["entities"][pointer]).to_dict()
        same_frame = all(np.allclose(actual[key], original[key], atol=1e-6, rtol=0)
                         for key in ("origin", "axis_u", "axis_v", "normal"))
    if same_frame and float(observation["normalization_scale"]) == float(source_row["features"]["scale"]):
        copied = {key: value.clone() for key, value in source_row["targets"].items()}
        return exact_pointer_frame_target(copied, pointer), "canonical_exact_frame_copy"
    return remap_rollout_target(observation, metadata, source_row, spec), "reencoded_in_rebuilt_frame"


def canonical_brep_index(prepared_dir: Path):
    report_path = prepared_dir / "templates_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "COMPLETE":
        raise ValueError("canonical observation templates are incomplete")
    tensor_report = Path(report["tensorization_report"])
    if digest(tensor_report) != report["tensorization_report_sha256"]:
        raise ValueError("canonical template tensorization report hash differs")
    config_path = tensor_report.parent / "source_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    index_path = Path(config["data"]["pointercad_brep_index"]).resolve()
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("status") not in {"COMPLETE", "PASS"}:
        raise ValueError("canonical BRep index is incomplete")
    return index_path, index


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--views", type=int, default=5)
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1, 2, 3), required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--train-limit", type=int, default=4,
                        help="canonical transitions before multiplying views; 0 explicitly selects all")
    parser.add_argument("--val-limit", type=int, default=4,
                        help="seen training views used for validation per worker")
    parser.add_argument("--shard-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261015)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir exists; refusing to overwrite")
    if (args.views < 1 or args.train_limit < 0 or args.val_limit < 1 or args.shard_size < 1
            or args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards):
        parser.error("invalid view, row, shard or worker limits")
    return args


def main():
    args = parse_args()
    configure_legacy()
    from tools.run_multistep_closed_loop import load_frontend, prepared_row_path

    physical = str(args.physical_gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical or not torch.cuda.is_available():
        raise RuntimeError(f"requires CUDA_VISIBLE_DEVICES={physical} with available CUDA")
    source = load_cache(args.source_cache, train_limit=args.train_limit, val_limit=1)
    count = len(source["train"])
    tasks = list(view_tasks(count, args.views, args.shard_index, args.num_shards))
    if not tasks:
        raise ValueError("worker was assigned no views")
    brep_index_path, brep_index = canonical_brep_index(args.prepared_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = []
    for transition, view in tasks:
        metadata = source["train"][transition]["metadata"]
        manifest.append({"transition_index": transition, "transition_id": metadata["source_sample_id"],
                         "trajectory_id": metadata["trajectory_id"], "view_id": view})
    atomic_json(args.output_dir / "expected_tasks.json", {
        "schema": REPORT_SCHEMA, "canonical_transitions": count, "views": args.views,
        "shard_index": args.shard_index, "num_shards": args.num_shards, "tasks": manifest,
    })
    atomic_json(args.output_dir / "status.json", {"status": "PREPARING", "pid": os.getpid(),
                                                 "total": len(tasks)})
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    descriptors, rows, val_rows, receipts = [], [], [], []
    with Path(f"/tmp/cad_vla_minimal_gpu{physical}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device("cuda:0")
        frontend, frontend_receipt = load_frontend(device)
        last_transition, template = None, None
        with torch.inference_mode():
            for ordinal, (transition, view) in enumerate(tasks):
                source_row = source["train"][transition]
                meta = source_row["metadata"]
                source_id = str(meta["source_sample_id"])
                if transition != last_transition:
                    template = torch.load(prepared_row_path(args.prepared_dir, "train", transition, source_row),
                                          map_location="cpu", weights_only=False)
                    if template["metadata"]["source_sample_id"] != source_id:
                        raise ValueError("template and canonical cache identities differ")
                    last_transition = transition
                entry = brep_index["entries"][source_id]
                brep = (brep_index_path.parent / entry["path"]).resolve()
                if digest(Path(meta["current_step"])) != entry["current_step_sha256"]:
                    raise ValueError("BRep asset current STEP identity differs")
                protocol = {"schema": SAMPLING_SCHEMA, "stage": "canonical", "round_id": 0,
                            "trajectory_id": str(meta["trajectory_id"]),
                            "position": int(meta["trajectory_position"]), "view_id": view,
                            "seed": args.seed, "raw_points": 16384}
                sample_id = f"canonical::{source_id}::view_{view:02d}"
                observation, metadata = rebuild_rollout_observation(
                    template["observation"], meta, meta["current_point_path"], meta["current_step"],
                    brep, rollout_sample_id=sample_id, sampling_protocol=protocol)
                targets, label_policy = canonical_targets(observation, metadata, source_row, source["spec"])
                features = frozen_features(frontend, observation, device)
                for key in REMOVED_FEATURES:
                    features.pop(key, None)
                for key in ("language_token_ids", "language_token_mask"):
                    features[key] = source_row["features"][key].clone()
                metadata.update({"sample_id": sample_id, "split": "train",
                                 "state_id": f"canonical::{source_id}", "view_id": view,
                                 "transition_id": source_id, "transition_index": transition,
                                 "canonical_transition_index": transition, "label_policy": label_policy})
                metadata["closed_loop_observation_contract"]["current_state_source"] = "canonical_recorded_state"
                row = {"features": features, "targets": targets, "metadata": metadata}
                assert_row_contract(source_row, row)
                rows.append(row)
                if len(val_rows) < args.val_limit:
                    val_rows.append(row)
                receipts.append({**manifest[ordinal], "sample_id": sample_id, "label_policy": label_policy,
                                 "sampling": metadata["multiview_sampling"]})
                if len(rows) == args.shard_size or ordinal + 1 == len(tasks):
                    descriptors.append(write_shard(args.output_dir, "train", len(descriptors), rows))
                    rows = []
                status = {"status": "FEATURE_CACHING", "processed": ordinal + 1,
                          "total": len(tasks), "elapsed_seconds": time.monotonic() - started}
                atomic_json(args.output_dir / "status.json", status)
                print(json.dumps(status), flush=True)
    val_descriptor = write_shard(args.output_dir, "val", 0, val_rows)
    provenance = {"schema": REPORT_SCHEMA, "sampling_schema": SAMPLING_SCHEMA,
                  "source_cache": str(args.source_cache.resolve()), "source_cache_sha256": digest(args.source_cache),
                  "prepared_dir": str(args.prepared_dir.resolve()), "views": args.views,
                  "stage": "canonical", "round_id": 0, "seed": args.seed, "raw_points": 16384,
                  "canonical_transitions": count, "expected_global_observations": count * args.views,
                  "worker_observations": len(tasks), "shard_index": args.shard_index,
                  "num_shards": args.num_shards, "validation_scope": "same_training_views_not_generalization",
                  "expected_tasks": "expected_tasks.json", "sampling_receipts": "sampling_receipts.json"}
    atomic_json(args.output_dir / "sampling_receipts.json", {"schema": REPORT_SCHEMA, "rows": receipts})
    payload = {"schema": INDEX_SCHEMA, "status": "COMPLETE", "spec": copy.deepcopy(source["spec"]),
               "initialization": source.get("initialization"), "frontend_receipt": frontend_receipt,
               "multiview": provenance, "splits": {
                   "train": {"rows": len(tasks), "shards": descriptors},
                   "val": {"rows": len(val_rows), "shards": [val_descriptor]}},
               "sources": source_hashes(ROOT), "elapsed_seconds": time.monotonic() - started}
    atomic_json(args.output_dir / "cache_index.json", payload)
    atomic_json(args.output_dir / "status.json", {"status": "COMPLETE", "processed": len(tasks),
                                                 "elapsed_seconds": time.monotonic() - started})
    print(f"MULTIVIEW_CACHE_COMPLETE={args.output_dir / 'cache_index.json'}", flush=True)


if __name__ == "__main__":
    main()
