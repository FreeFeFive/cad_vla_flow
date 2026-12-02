#!/usr/bin/env python3
"""Re-encode paired imitation rows with pre/post-Sonata sampling."""
from __future__ import annotations

import argparse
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

from minimal_cad.data import DEFAULT_CONFIG, configure_legacy, frozen_features, load_cache, sample_encoded_indices
from minimal_cad.io import atomic_json, digest
from minimal_cad.probe_inputs import _surface
from minimal_cad.runtime import gpu_lock_path
from minimal_cad.sharded_cache import INDEX_SCHEMA
from tools.cache_fusion360_native_multistep_sharded import write_shard
from tools.run_multistep_closed_loop import load_frontend


def source_rows(source, train_count, val_count, seed, *, split_by_design):
    if not split_by_design:
        if len(source["train"]) != train_count or len(source["val"]) != val_count:
            raise ValueError("Source cache contains fewer rows than requested")
        return {split: source[split] for split in ("train", "val")}
    groups = {}
    for index, row in enumerate(source["train"]):
        groups.setdefault(row["metadata"]["design_id"], []).append(index)
    rng = np.random.default_rng(seed)
    designs = list(rng.permutation(sorted(groups)))
    val = []
    while designs and len(val) < val_count:
        val.extend(groups[designs.pop()])
    train = [index for design in designs for index in groups[design]]
    if len(train) < train_count or len(val) < val_count:
        raise ValueError("Source contains too few design-disjoint rows")
    selected = {
        "train": sorted(rng.choice(train, size=train_count, replace=False).tolist()),
        "val": sorted(val[:val_count]),
    }
    return {split: [source["train"][index] for index in indices]
            for split, indices in selected.items()}


def observations(row, data, brep_index=None):
    from cad_foundation.vla.point_delta import point_cloud_scale
    from cad_foundation.vla.point_delta_dataset import _sample_indices, _stable_seed
    from cad_vla_flow.dataset import pointercad_brep_tensors

    meta = row["metadata"]
    paths = [meta["current_point_path"], meta["goal_point_path"]]
    if brep_index is None:
        proof = meta["probe_observation_contract"]
        assets = proof["asset_sha256"]
        brep, = (path for path in assets if path.endswith(".npz") and path not in paths)
        for path in (*paths, brep):
            if digest(path) != assets[path]:
                raise ValueError(f"Source asset changed: {path}")
        seed = _stable_seed(proof["sampling_seed_sample_id"], proof["sampling_seed"], 0)
    else:
        entry = brep_index[meta["source_sample_id"]]
        if digest(meta["current_step"]) != entry["current_step_sha256"]:
            raise ValueError(f"Current STEP differs from BRep asset for {meta['sample_id']}")
        brep = Path(data["pointercad_brep_index"]).parent / entry["path"]
        seed = _stable_seed(meta["source_sample_id"], data["seed"], 0)
    current, goal = (_surface(Path(path)) for path in paths)
    center = 0.5 * (goal["points"].min(axis=0) + goal["points"].max(axis=0))
    scale = point_cloud_scale(goal["points"])
    if center.tolist() != meta["normalization_center"] or np.float32(scale) != meta["scale_mm"]:
        raise ValueError(f"Cloud frame differs from targets for {meta['sample_id']}")
    item = {key: row["features"][key] for key in ("entity_features", "entity_mask", "pointer_mask")}
    item.update(
        normalization_scale=row["features"]["scale"],
        operation_executable_mask=torch.tensor([False, False, True, True, False]),
        extent_executable_mask=torch.tensor([False, True, False, False]),
        extent_direction_compatibility=torch.tensor(
            [[False] * 4, [False, True, True, False], [False] * 4, [False] * 4]
        ),
    )
    grids = pointercad_brep_tensors(
        Path(brep), meta["entities"], center=center, scale=float(np.float32(scale)),
        max_entities=len(item["entity_mask"]), max_edges=data["pointercad_max_edges"],
    )
    for key, value in zip(("face_grids", "face_mask", "edge_grids", "edge_faces",
                           "edge_mask", "edge_reverse_index"), grids):
        item[f"pointercad_{key}"] = torch.from_numpy(value)
    rng = np.random.default_rng(seed)
    baseline = dict(item, point_mask=torch.ones(512, dtype=torch.bool))
    for prefix, cloud in (("current", current), ("goal", goal)):
        points, normals = cloud["points"], cloud["normals"]
        indices = _sample_indices(len(points), 512, rng=rng)
        baseline[f"{prefix}_points"] = torch.from_numpy(((points[indices] - center) / scale).astype(np.float32))
        baseline[f"{prefix}_normals"] = torch.from_numpy(normals[indices])
        item[f"{prefix}_points"] = torch.from_numpy(((points - center) / scale).astype(np.float32))
        item[f"{prefix}_normals"] = torch.from_numpy(normals)
        item[f"{prefix}_point_mask"] = torch.ones(len(points), dtype=torch.bool)
    item["point_mask"] = item["current_point_mask"]
    return baseline, item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--native-config", type=Path,
                        help="Native Fusion360 source_config.json.")
    parser.add_argument("--preserve-splits", action="store_true",
                        help="Use the original train and validation order for historical replication.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, required=True)
    parser.add_argument("--val-rows", type=int, required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--shard-size", type=int, default=32)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--method", choices=("random", "fps"), default="random")
    args = parser.parse_args()
    if min(args.train_rows, args.val_rows, args.shard_size, *args.counts) < 1:
        parser.error("Row limits, shard size and point counts must be positive")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu not in ("0", "1") or not torch.cuda.is_available():
        parser.error("Expose one available GPU via CUDA_VISIBLE_DEVICES=0 or 1")
    counts = sorted(set(args.counts))
    suffix = "" if args.method == "random" else f"-{args.method}"
    variants = {f"post{count}{suffix}": count for count in counts}
    if not args.skip_baseline:
        variants = {"pre512": None, **variants}
    configure_legacy()
    from cad_foundation.vla.point_delta_dataset import _stable_seed

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    split_by_design = args.native_config is not None and not args.preserve_splits
    source = load_cache(args.source_cache, train_limit=0 if split_by_design else args.train_rows,
                        val_limit=1 if split_by_design else args.val_rows)
    rows = source_rows(source, args.train_rows, args.val_rows, args.seed,
                       split_by_design=split_by_design)
    data = json.loads((args.native_config or DEFAULT_CONFIG).read_text())["data"]
    brep_index = None
    if args.native_config:
        brep_index = json.loads(Path(data["pointercad_brep_index"]).read_text())["entries"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    elapsed = dict.fromkeys(variants, 0.0)
    peak = dict.fromkeys(variants, 0)
    shards = {variant: {} for variant in variants}
    raw_counts = {"current": [], "goal": []}
    legacy_max_diff = 0.0
    sampling_seconds = 0.0
    with gpu_lock_path(gpu).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frontend, receipt = load_frontend(device)
        for split in ("train", "val"):
            pending = {variant: [] for variant in variants}
            for variant in variants:
                shards[variant][split] = []
            for index, row in enumerate(rows[split]):
                baseline, full = observations(row, data, brep_index)
                for prefix in raw_counts:
                    raw_counts[prefix].append(len(full[f"{prefix}_points"]))
                seed = _stable_seed(row["metadata"]["sample_id"], args.seed, 0)
                before = time.monotonic()
                sampled = sample_encoded_indices(full, counts[-1], seed, method=args.method)
                sampling_seconds += time.monotonic() - before
                for variant, count in variants.items():
                    selected = None if count is None else tuple(indices[:count] for indices in sampled)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = time.monotonic()
                    features = frozen_features(frontend, baseline if count is None else full,
                                               device, encoded_point_indices=selected)
                    torch.cuda.synchronize()
                    elapsed[variant] += time.monotonic() - before
                    peak[variant] = max(peak[variant], torch.cuda.max_memory_allocated())
                    for key in ("entities", "pointer_keys"):
                        torch.testing.assert_close(features[key], row["features"][key], atol=3e-4, rtol=3e-4)
                    if count is None:
                        torch.testing.assert_close(features["memory_mask"], row["features"]["memory_mask"])
                        diff = (features["memory"] - row["features"]["memory"]).abs().max()
                        legacy_max_diff = max(legacy_max_diff, float(diff))
                    updated = dict(row["features"])
                    updated.update({key: features[key] for key in updated if key in features})
                    pending[variant].append({**row, "features": updated,
                                             "metadata": dict(row["metadata"], split=split)})
                    if len(pending[variant]) == args.shard_size or index + 1 == len(rows[split]):
                        descriptors = shards[variant][split]
                        descriptors.append(write_shard(args.output_dir / variant, split,
                                                       len(descriptors), pending[variant]))
                        pending[variant] = []
                if (index + 1) % args.shard_size == 0 or index + 1 == len(rows[split]):
                    print(f"{split}: {index + 1}/{len(rows[split])} ({time.monotonic() - started:.1f}s)",
                          flush=True)
    provenance = {
        "source_cache": str(args.source_cache.resolve()),
        "source_cache_sha256": digest(args.source_cache),
        "frontend_sha256": receipt["checkpoint_sha256"],
        "sonata_sha256": receipt["sonata_checkpoint_sha256"],
        "gpu": int(gpu),
        "train_rows": args.train_rows,
        "val_rows": args.val_rows,
        "train_designs": len({row["metadata"]["design_id"] for row in rows["train"]}),
        "val_designs": len({row["metadata"]["design_id"] for row in rows["val"]}),
        "validation_split": "native_grouped_by_design" if split_by_design else "source_validation",
        "raw_points": {key: {"min": min(values), "median": float(np.median(values)), "max": max(values)}
                       for key, values in raw_counts.items()},
        "legacy_cached_memory_max_abs_diff": legacy_max_diff if not args.skip_baseline else None,
        "frontend_seconds": elapsed,
        "frontend_peak_allocated_bytes": peak,
        "post_sampling_seconds_for_max_count": sampling_seconds,
        "total_seconds": time.monotonic() - started,
    }
    for variant, count in variants.items():
        spec = dict(source["spec"])
        if count is not None:
            spec["post_sonata_sampling"] = {"count": count, "seed": args.seed, "method": args.method}
        splits = {split: {"rows": len(rows[split]), "shards": descriptors}
                  for split, descriptors in shards[variant].items()}
        atomic_json(args.output_dir / variant / "cache_index.json", {
            "schema": INDEX_SCHEMA, "status": "COMPLETE", "spec": spec,
            "splits": splits, "provenance": dict(provenance, variant=variant),
        })
    atomic_json(args.output_dir / "cache_comparison.json", provenance)


if __name__ == "__main__":
    main()
