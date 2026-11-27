#!/usr/bin/env python3
"""CPU census of autonomous-current versus recorded-GT-current point clouds.

Reads summary.json, touched frozen-cache shards, observation templates, and
surface NPZ files. Does not load checkpoints, final_metrics, or run inference.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# NN queries alone may use up to four threads; BLAS/Torch stay single threaded.
for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np
from scipy.spatial import cKDTree
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from minimal_cad.multiview import sample_multiview_indices

SCHEMA = "cad_autonomous.current_pointcloud_gap.v1"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def cloud(value: Any) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or not len(result) or not np.isfinite(result).all():
        raise ValueError("point cloud must contain finite nonempty N x 3 coordinates")
    return result


def valid_scale(scale_mm: float) -> float:
    result = float(scale_mm)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("goal normalization scale must be finite and positive")
    return result


def directional_metrics(source, target, scale_mm, workers=1) -> dict[str, float]:
    scale = valid_scale(scale_mm)
    left, right = cloud(source), cloud(target)
    distances = cKDTree(right).query(left, k=1, workers=workers)[0]
    mean = float(distances.mean())
    p95 = float(np.quantile(distances, .95))
    return {"mean_mm": mean, "mean_normalized": mean / scale,
            "p95_mm": p95, "p95_normalized": p95 / scale}


def pointcloud_metrics(left, right, scale_mm, workers=1) -> dict[str, float]:
    """Half-sum unsquared Euclidean NN means; no point-index correspondence."""
    scale = valid_scale(scale_mm)
    a, b = cloud(left), cloud(right)
    ab = cKDTree(b).query(a, k=1, workers=workers)[0]
    ba = cKDTree(a).query(b, k=1, workers=workers)[0]
    chamfer = float(.5 * (ab.mean() + ba.mean()))
    pooled_p95 = float(np.quantile(np.concatenate((ab, ba)), .95))
    result = {"chamfer_mm": chamfer, "chamfer_normalized": chamfer / scale,
              "p95_mm": pooled_p95, "p95_normalized": pooled_p95 / scale,
              "left_to_right_mean_mm": float(ab.mean()), "right_to_left_mean_mm": float(ba.mean()),
              "left_to_right_mean_normalized": float(ab.mean()) / scale,
              "right_to_left_mean_normalized": float(ba.mean()) / scale,
              "left_to_right_p95_mm": float(np.quantile(ab, .95)),
              "right_to_left_p95_mm": float(np.quantile(ba, .95))}
    for key, threshold in (("0p5mm", .5), ("1mm", 1.), ("2pct", .02 * scale)):
        precision, recall = float(np.mean(ab <= threshold)), float(np.mean(ba <= threshold))
        result["precision_" + key] = precision
        result["recall_" + key] = recall
        result["fscore_" + key] = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return result


def tag_previous_strict(steps: list[dict]) -> list[dict]:
    """Require the actual immediately preceding position in the same view."""
    lookup = {(s["trajectory_id"], int(s.get("view_id", 0)), int(s["position"])): s for s in steps}
    if len(lookup) != len(steps):
        raise ValueError("duplicate trajectory/view/position in summaries")
    result = []
    for step in steps:
        position = int(step["position"])
        previous = lookup.get((step["trajectory_id"], int(step.get("view_id", 0)), position - 1))
        flag = previous.get("strict_success") if previous is not None and position > 0 else None
        result.append({**step, "previous_strict_success": flag if isinstance(flag, bool) else None})
    return result


def flatten(values: dict, prefix="") -> dict[str, float]:
    result = {}
    for key, value in values.items():
        name = prefix + key
        if isinstance(value, dict):
            result.update(flatten(value, name + "."))
        elif isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
            result[name] = float(value)
    return result


def group_summary(records: list[dict]) -> dict:
    available = [r for r in records if r.get("status") == "OK"]
    measured = defaultdict(list)
    for record in records:
        for key, value in flatten(record.get("metrics", {})).items():
            measured[key].append(value)
    return {"total": len(records), "available": len(available), "missing": len(records) - len(available),
            "missing_by_reason": dict(Counter(r.get("error_code", "unknown") for r in records
                                             if r.get("status") != "OK")),
            "metrics": {key: {"count": len(values), "mean": float(np.mean(values)),
                              "median": float(np.median(values)), "p95": float(np.quantile(values, .95))}
                        for key, values in sorted(measured.items())}}


def summarize(records: list[dict]) -> dict:
    def subset(predicate):
        return group_summary([r for r in records if predicate(r)])
    return {"all": group_summary(records),
            "first": subset(lambda r: r["position"] == 0),
            "middle": subset(lambda r: r["position"] > 0),
            "previous_strict_success": subset(lambda r: r.get("previous_strict_success") is True),
            "by_position": {str(p): subset(lambda r: r["position"] == p)
                            for p in sorted({r["position"] for r in records})},
            "by_strict": {name: subset(lambda r, flag=flag: r.get("strict_success") is flag)
                          for name, flag in (("true", True), ("false", False), ("unknown", None))}}


def load_surface(path: Path, expected_step: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if "step_path" not in data:
            raise ValueError(f"surface has no STEP provenance: {path}")
        if Path(str(data["step_path"].item())).resolve() != Path(expected_step).resolve():
            raise ValueError(f"surface STEP provenance mismatch: {path}")
        return cloud(data["points"])


def load_selected_metadata(index_path: Path, steps: list[dict], provenance: dict) -> dict:
    """Hash and mmap each touched shard once; retain only small row metadata."""
    index = json.loads(index_path.read_text())
    if index.get("status") != "COMPLETE":
        raise ValueError("cache index is incomplete")
    requested = {(s["split"], int(s["row"])) for s in steps}
    result = {}
    for split in sorted({s[0] for s in requested}):
        cursor = 0
        for descriptor in index["splits"][split]["shards"]:
            count = int(descriptor["rows"])
            hits = sorted(i for sp, i in requested if sp == split and cursor <= i < cursor + count)
            if hits:
                path = Path(descriptor["path"])
                path = path if path.is_absolute() else index_path.parent / path
                actual_hash = digest(path)
                if path.stat().st_size != descriptor["size_bytes"] or actual_hash != descriptor["sha256"]:
                    raise ValueError(f"cache shard provenance mismatch: {path}")
                provenance["cache_shards"].append({"path": str(path), "sha256": actual_hash,
                                                     "size_bytes": path.stat().st_size, "selected_rows": len(hits)})
                payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
                for index_value in hits:
                    row = payload["rows"][index_value - cursor]
                    metadata = row["metadata"]
                    keys = ("sample_id", "source_sample_id", "current_step", "target_step", "goal_step",
                            "current_point_path", "target_point_path", "goal_point_path", "row_index", "scale_mm")
                    result[(split, index_value)] = {k: metadata.get(k) for k in keys}
                    result[(split, index_value)]["feature_scale_mm"] = float(row["features"]["scale"])
                del payload
            cursor += count
    if set(result) != requested:
        raise ValueError("one or more requested cache rows are unavailable")
    return result


def audit_case(step: dict, metadata: dict, prepared: Path, hashes: dict, workers: int) -> dict:
    case = {key: step.get(key) for key in ("trajectory_id", "view_id", "position", "split", "row",
                                         "sample_id", "source_sample_id", "strict_success", "previous_strict_success",
                                         "current_step", "target_step", "case_path", "source_summary")}
    case.update(status="ERROR", metrics={})
    stage = "template"
    def receipt(path: Path):
        key = str(path.resolve())
        if key not in hashes:
            hashes[key] = {"sha256": digest(path), "size_bytes": path.stat().st_size}
        return {"path": key, **hashes[key]}
    try:
        template_path = prepared / "rows" / f"{int(metadata['row_index']):04d}.pt"
        if not template_path.is_file():
            template_path = prepared / step["split"] / f"{int(step['row']):04d}.pt"
        case["template"] = receipt(template_path)
        template = torch.load(template_path, map_location="cpu", weights_only=False, mmap=True)
        tm, obs = template["metadata"], template["observation"]
        for key in ("sample_id", "source_sample_id", "current_step", "goal_step", "current_point_path", "goal_point_path"):
            if metadata[key] != tm.get(key):
                raise ValueError(f"cache/template metadata disagree for {key}")
        if step["sample_id"] != metadata["sample_id"]:
            raise ValueError("summary and cache sample identities disagree")
        scale = valid_scale(float(obs["normalization_scale"]))
        center = np.asarray(obs["normalization_center"], dtype=np.float64)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("invalid fixed canonical goal center")
        if not np.isclose(scale, metadata["feature_scale_mm"], rtol=1e-7, atol=1e-7):
            raise ValueError("cache feature scale differs from template goal scale")
        gt_path = Path(metadata["current_point_path"])
        autonomous_path = Path(step["case_path"]).parent / "current.surface.npz"
        case.update(scale_mm=scale, fixed_goal_center_mm=center.tolist(),
                    gt_current_step=metadata["current_step"], gt_current_point_path=str(gt_path),
                    autonomous_current_point_path=str(autonomous_path), goal_step=metadata["goal_step"],
                    comparison_target="recorded_current_state_at_same_transition_not_immediate_next_target")
        stage = "gt_current_surface"
        case["gt_surface"] = receipt(gt_path)
        gt_dense = load_surface(gt_path, metadata["current_step"])
        stage = "autonomous_current_surface"
        case["autonomous_surface"] = receipt(autonomous_path)
        auto_dense = load_surface(autonomous_path, step["current_step"])
        stage = "sampling_protocol"
        protocol = step.get("sampling_protocol")
        if not isinstance(protocol, dict):
            raise ValueError("missing original multiview sampling protocol")
        raw_count = int(protocol["raw_points"])
        if len(gt_dense) != raw_count or len(auto_dense) != raw_count:
            raise ValueError("dense current populations disagree with sampling protocol")
        goal_path = Path(metadata["goal_point_path"])
        case["goal_surface"] = receipt(goal_path)
        goal_dense = load_surface(goal_path, metadata["goal_step"])
        goal_center = .5 * (goal_dense.min(0) + goal_dense.max(0))
        goal_scale = np.float32(np.linalg.norm(goal_dense.max(0) - goal_dense.min(0)))
        if not np.array_equal(center.astype(np.float32), goal_center.astype(np.float32)) or np.float32(scale) != goal_scale:
            raise ValueError("template frame differs from full canonical goal bounding box")
        indices, _, proof = sample_multiview_indices(len(auto_dense), len(goal_dense), 512, protocol)
        original_receipt = step.get("sampling_receipt")
        if not isinstance(original_receipt, dict):
            raise ValueError("missing original sampling receipt")
        for key in ("current_indices_sha256", "goal_indices_sha256", "seeds"):
            if proof[key] != original_receipt.get(key):
                raise ValueError(f"sampling replay differs from original receipt: {key}")
        other_protocol = {**protocol, "seed": int(protocol.get("seed", 20261015)) + 1}
        other_indices, _, other_proof = sample_multiview_indices(len(gt_dense), len(goal_dense), 512, other_protocol)
        # Match float32 normalization in rebuild_rollout_observation exactly.
        auto_f32 = auto_dense.astype(np.float32)
        center_f32 = center.astype(np.float32)
        auto_512_norm = ((auto_f32[indices] - center_f32) / scale).astype(np.float32)
        auto_512_mm = auto_512_norm.astype(np.float64) * scale + center
        gt_512_norm = cloud(np.asarray(obs["current_points"]))
        if len(gt_512_norm) != 512:
            raise ValueError("GT template current cloud is not 512 points")
        if "point_mask" in obs and not bool(torch.as_tensor(obs["point_mask"]).all()):
            raise ValueError("GT template has masked input points")
        gt_512_mm = gt_512_norm * scale + center
        case.update(populations={"autonomous_dense": len(auto_dense), "gt_dense": len(gt_dense),
                                 "autonomous_input": len(auto_512_mm), "gt_template_input": len(gt_512_mm)},
                    sampling_receipt_verified=True, replay_sampling_receipt=proof,
                    baseline_independent_receipt=other_proof)
        stage = "nearest_neighbors"
        case["metrics"] = {
            "dense": pointcloud_metrics(auto_dense, gt_dense, scale, workers),
            "sampled512": pointcloud_metrics(auto_512_mm, gt_512_mm, scale, workers),
            "sampling_baseline512": pointcloud_metrics(gt_dense[indices], gt_dense[other_indices], scale, workers),
            "autonomous512_to_gt_dense": directional_metrics(auto_512_mm, gt_dense, scale, workers),
            "gt_template512_to_gt_dense": directional_metrics(gt_512_mm, gt_dense, scale, workers),
            "gt_resample512_to_gt_dense": directional_metrics(gt_dense[indices], gt_dense, scale, workers)}
        case.update(status="OK", error_code=None)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        case.update(error_code=stage + ":" + type(exc).__name__, error=str(exc))
    return case


DEFINITIONS = {
    "coordinates": "All comparisons use physical millimeters; normalized distance = mm / the fixed full-final-goal bounding-box diagonal from the GT template. No cloud registration or per-cloud rescaling.",
    "chamfer": "0.5*(mean NN(left->right)+mean NN(right->left)); Euclidean unsquared NN distance, not indexwise MSE.",
    "p95": "95th percentile of pooled two-direction NN distances; directional p95 also retained.",
    "fscore": "precision=mean(left->right <= threshold), recall=mean(right->left <= threshold), F=2PR/(P+R); thresholds 0.5 mm, 1 mm, and 0.02*fixed goal scale.",
    "dense": "Saved autonomous current.surface.npz versus metadata.current_point_path from the same cache row; STEP provenance checked. Both 16384 points. Never uses target_point_path for current GT.",
    "sampled512": "Autonomous 512 replayed with original multiview protocol and checked against original sampling receipt, versus template observation.current_points (512), transformed into the same physical frame.",
    "sampling_baseline512": "Two independent 512 subsets of the identical GT dense cloud, using original multiview protocol and protocol seed+1. Baseline includes finite random coverage but no geometry change.",
    "one_way": "autonomous512_to_gt_dense and gt_template512_to_gt_dense measure input points' distance to dense recorded GT, reducing sparse-to-sparse coverage effects; these are not point-to-exact-CAD-surface distances.",
    "groups": "first=position 0; middle=all attempted positions >0; previous_strict_success=actual immediate predecessor strict_success true, not all earlier steps; by_position is zero-based. by_strict refers to current prediction strict_success.",
    "aggregation": "Each attempted transition has equal weight. Mean, median and p95 summarize per-case metrics. Metric count is explicit; missing cases are never filled with zero. No inference about unattempted transitions.",
    "limits": "Dense point-to-point distance still includes 16384-point sampling error. The same-GT512 baseline is diagnostic, not a subtractable unbiased correction. This observational audit does not isolate network causality.",
}


def report(summary: dict) -> str:
    lines = ["# 自主当前点云与记录的 GT 当前点云差距", "", f"状态：{summary['status']}；尝试步 {summary['selected_attempts']}/{summary['input_attempts']}；可比较 {summary['groups']['all']['available']}；缺失 {summary['groups']['all']['missing']}。", "", "所有 GT 都取同一 transition 的 current_point_path；目标下一步点云不参与当前状态比较。位置按零开始。", "", "| 分组 | 尝试/可比 | dense Chamfer mm | dense normalized | 512 Chamfer mm | 同GT采样基线 mm | 自主512→GT dense mm |", "|---|---:|---:|---:|---:|---:|---:|"]
    groups = summary["groups"]
    selected = [(k, groups[k]) for k in ("all", "first", "middle", "previous_strict_success")]
    selected += [("position_" + k, v) for k, v in groups["by_position"].items()]
    selected += [("strict_" + k, v) for k, v in groups["by_strict"].items()]
    for name, group in selected:
        values = []
        for key in ("dense.chamfer_mm", "dense.chamfer_normalized", "sampled512.chamfer_mm", "sampling_baseline512.chamfer_mm", "autonomous512_to_gt_dense.mean_mm"):
            metric = group["metrics"].get(key)
            values.append(f"{metric['mean']:.6g}" if metric else "NA")
        lines.append(f"| {name} | {group['total']}/{group['available']} | " + " | ".join(values) + " |")
    lines += ["", "表中为逐case指标的均值；median/p95、三个F-score阈值、两方向指标与每项count见 summary.json。", "", "缺失计数：`" + json.dumps(groups["all"]["missing_by_reason"], ensure_ascii=False) + "`", "", "## 定义与限制", ""]
    lines += [f"- **{key}**: {value}" for key, value in DEFINITIONS.items()]
    lines += ["", "逐case路径、文件hash、固定尺度、采样receipt、严格状态在 cases.jsonl；汇总输入和源码hash在 provenance.json。", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 = all attempts; positive = reduced smoke")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--expected-attempts", type=int, default=1469)
    args = parser.parse_args()
    if args.limit < 0 or not 1 <= args.workers <= 4:
        parser.error("limit must be nonnegative and workers must be in [1,4]")
    if args.output_dir.exists():
        parser.error("output directory exists; refusing overwrite")
    torch.set_num_threads(1)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    started = time.monotonic()
    config_path = args.run_dir / "config.json"
    config = json.loads(config_path.read_text())
    prepared = Path(config["arguments"]["prepared_dir"])
    summary_paths = [args.run_dir / f"round03_autonomous_gpu{i}" / "summary.json" for i in (0, 1)]
    summaries = [json.loads(path.read_text()) for path in summary_paths]
    for value in summaries:
        if value.get("status") != "COMPLETE" or len(value["steps"]) != value["attempted_steps"]:
            raise ValueError("rollout summary incomplete or attempt count inconsistent")
    if len({s["cache"] for s in summaries}) != 1:
        raise ValueError("workers do not use the same original cache")
    cache_path = Path(summaries[0]["cache"])
    all_steps = tag_previous_strict([{**step, "source_summary": str(path)}
                                    for path, value in zip(summary_paths, summaries) for step in value["steps"]])
    if len(all_steps) != args.expected_attempts:
        raise ValueError(f"expected {args.expected_attempts} attempts, found {len(all_steps)}")
    steps = all_steps[:args.limit] if args.limit else all_steps
    args.output_dir.mkdir(parents=True, exist_ok=False)
    provenance = {"schema": SCHEMA, "command": sys.argv, "run_dir": str(args.run_dir),
                  "config": {"path": str(config_path), "sha256": digest(config_path)},
                  "summaries": [{"path": str(p), "sha256": digest(p)} for p in summary_paths],
                  "cache_index": {"path": str(cache_path), "sha256": digest(cache_path)},
                  "prepared_dir": str(prepared), "cache_shards": [],
                  "sources": {str(p): digest(p) for p in (Path(__file__), ROOT / "minimal_cad/multiview.py",
                              ROOT / "minimal_cad/probe_inputs.py", ROOT.parent / "cad_foundation/vla/point_delta_dataset.py")},
                  "python": sys.executable, "numpy": np.__version__, "torch": torch.__version__,
                  "nearest_neighbor_workers": args.workers, "torch_threads": 1, "gpu_used": False,
                  "checkpoint_loaded": False, "definitions": DEFINITIONS}
    atomic_json(args.output_dir / "provenance.json", provenance)
    print(json.dumps({"event": "preflight", "input_attempts": len(all_steps), "selected": len(steps),
                      "cache": str(cache_path), "prepared_dir": str(prepared)}), flush=True)
    metadata = load_selected_metadata(cache_path, steps, provenance)
    atomic_json(args.output_dir / "provenance.json", provenance)
    records, hashes = [], {}
    with (args.output_dir / "cases.jsonl").open("x") as stream:
        for ordinal, step in enumerate(steps, 1):
            case = audit_case(step, metadata[(step["split"], int(step["row"]))], prepared, hashes, args.workers)
            records.append(case)
            stream.write(json.dumps(case, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if ordinal == 1 or ordinal % 25 == 0 or ordinal == len(steps):
                progress = {"event": "progress", "processed": ordinal, "total": len(steps),
                            "available": sum(r["status"] == "OK" for r in records),
                            "elapsed_seconds": time.monotonic() - started}
                atomic_json(args.output_dir / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    groups = summarize(records)
    summary = {"schema": SCHEMA, "status": "COMPLETE", "input_attempts": len(all_steps),
               "selected_attempts": len(steps), "limit": args.limit, "groups": groups,
               "elapsed_seconds": time.monotonic() - started, "definitions": DEFINITIONS,
               "files_sha256": {"cases.jsonl": digest(args.output_dir / "cases.jsonl")},
               "checks": {"input_attempt_count": True, "unique_trajectory_view_position": True,
                          "all_cases_accounted_for": len(records) == len(steps),
                          "sampling_replay_verified_cases": sum(r.get("sampling_receipt_verified", False) for r in records),
                          "source_cache_shards_hashed_once": len(provenance["cache_shards"]),
                          "missing_cases_reported": groups["all"]["missing"], "gpu_used": False}}
    atomic_json(args.output_dir / "summary.json", summary)
    (args.output_dir / "report.md").write_text(report(summary))
    print(json.dumps({"event": "complete", "status": summary["status"], "available": groups["all"]["available"],
                      "missing": groups["all"]["missing"], "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
