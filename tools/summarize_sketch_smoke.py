#!/usr/bin/env python3
"""Summarize one completed bounded sketch run, preserving every CAD verdict."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import load_cache
from minimal_cad.io import atomic_json, digest, source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--cad-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cache = load_cache(args.cache)
    config = json.loads((args.train_dir / "config.json").read_text())
    modules = json.loads((args.train_dir / "final_metrics.json").read_text())
    status = json.loads((args.train_dir / "status.json").read_text())
    cad = json.loads((args.cad_dir / "summary.json").read_text())
    launch = json.loads((args.cad_dir / "launch.json").read_text())
    if status["status"] != "COMPLETE" or cad["status"] != "COMPLETE":
        raise ValueError("Training and real CAD must both have completed")
    if (cad["oracle"] or cad["candidates_per_task"] != 1
            or config["cache_sha256"] != digest(args.cache) or config["spec"] != cache["spec"]):
        raise ValueError("Require autonomous Top1 CAD and identical cache/contracts")
    if (launch["cache_sha256"] != config["cache_sha256"]
            or launch["report_sha256"] != digest(args.train_dir / "final_metrics.json")
            or launch["config_sha256"] != digest(args.train_dir / "config.json")
            or launch["oracle"] or launch["selection"] != "saved_free_inference_top1"):
        raise ValueError("CAD must execute these exact saved predictions and training configuration")
    if len(cad["records"]) != len(cache["train"]) + len(cache["val"]):
        raise ValueError("Every declared train/val row must have a CAD result")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for entry in cad["records"]:
        split, index = entry["split"], entry["row"]
        row = cache[split][index]
        sample = modules[split]["predictions"][index]
        if entry["sample_id"] != row["metadata"]["sample_id"] or sample["sample_id"] != entry["sample_id"]:
            raise ValueError("CAD, saved prediction and label identity mismatch")
        target = row["targets"]
        prediction = sample["prediction"]
        folder = args.output_dir / "step_cases" / f"{split}_{index:02d}"
        folder.mkdir(parents=True, exist_ok=False)
        shutil.copy2(entry["current_step"], folder / "当前.step")
        shutil.copy2(entry["target_step"], folder / "目标.step")
        has_prediction = bool(entry["predicted_step"] and Path(entry["predicted_step"]).is_file())
        if has_prediction:
            shutil.copy2(entry["predicted_step"], folder / "预测.step")
        execution_path = args.cad_dir / split / f"row_{index:04d}" / "candidate_00" / "result.json"
        execution = json.loads(execution_path.read_text())
        kernel = (execution.get("execution") or {}).get("metrics", {})
        records.append({**entry,
            "condition": row["metadata"].get("condition_id", entry["sample_id"]),
            "target_structure": {name: target[name].tolist() for name in (
                "operation", "pointer", "extent", "direction", "profile_count", "loop_count",
                "curve_count", "curve_type", "loop_is_outer", "distance_code", "distance_mm")},
            "prediction_structure": {name: prediction[name] for name in (
                "operation", "pointer", "extent", "direction", "profile_count", "loop_count",
                "curve_count", "curve_type", "loop_is_outer", "distance_code", "distance_mm")},
            "modules": modules[split]["free"]["per_task"][index],
            "geometry_slot_diagnostic": modules[split]["free_geometry"]["per_task"][index],
            "gt_parent_modules": modules[split]["gt_parent_diagnostic"]["per_task"][index],
            "gt_code_flow_diagnostic": modules[split].get("gt_code_flow_diagnostic", {}).get("per_task", [None] * len(cache[split]))[index],
            "kernel_geometry": {key: kernel.get(key) for key in (
                "point_chamfer_norm", "point_fscore_2pct", "kernel_symmetric_difference_rel_change",
                "kernel_symmetric_difference_volume", "kernel_volume_iou", "serialized_volume_rel_error")},
            "step_folder": str(folder.resolve()), "prediction_step_available": has_prediction})
    freezes = {stage: json.loads((args.train_dir / f"{stage}_freeze_receipt.json").read_text())
               for stage in ("discrete", "flow") if (args.train_dir / f"{stage}_freeze_receipt.json").exists()}
    atomic_json(args.output_dir / "summary.json", {
        "schema": "cad_sketch.smoke_summary.v1", "status": "COMPLETE",
        "technical_completion": True, "training_stage_gates_passed": status["stage_gates_passed"],
        "cad_metrics": cad["metrics"], "update_counts": modules["update_counts"],
        "module_metrics": {split: {key: {a: b for a, b in value.items() if a != "per_task"}
                                  for key, value in modules[split].items() if isinstance(value, dict)}
                           for split in ("train", "val")},
        "records": records, "freeze_receipts": freezes,
        "scope": f"one_seen_current_synthetic_sketch_train{len(cache['train'])}_val{len(cache['val'])}_not_dataset_generalization",
        "train_count": len(cache["train"]), "val_count": len(cache["val"]),
        "rl_trained": False, "oracle_in_free_inference": False,
        "sources": source_hashes(ROOT),
        "inputs": {str(path.resolve()): digest(path) for path in (
            args.cache, args.train_dir / "config.json", args.train_dir / "final_metrics.json", args.cad_dir / "summary.json")}})
    print(json.dumps({"status": "COMPLETE", "cad_metrics": cad["metrics"],
                      "output": str(args.output_dir.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
