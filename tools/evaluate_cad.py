#!/usr/bin/env python3
"""Execute saved autonomous top-1 predictions without reloading a GPU model."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import configure_legacy, load_cache
from minimal_cad.io import atomic_json, digest, source_hashes


def execute_job(job):
    from minimal_cad.cad_validation import execute_prediction
    split, index, row, prediction, output_dir, config = job
    result = execute_prediction(row, prediction,
        output_dir / split / f"row_{index:04d}" / "candidate_00", config)
    return split, index, row, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="defaults to adjacent training config.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["val"])
    parser.add_argument("--max-per-split", type=int, default=8)
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--val-limit", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--workers", type=int, default=1,
                        help="1..4 independent CAD subprocesses, each with its own output directory")
    parser.add_argument("--freecad-cmd", default="/usr/lib/freecad/bin/freecadcmd-python3")
    args = parser.parse_args()
    if not 1 <= args.max_per_split <= 1000:
        raise ValueError("CAD evaluation max-per-split must be within 1..1000")
    if not 1 <= args.workers <= 4:
        raise ValueError('CAD workers must be within 1..4')
    configure_legacy()
    # Import before starting worker threads; compilation does not access any
    # trainable model or targets, and kernels run in separate FreeCAD processes.
    from minimal_cad.cad_validation import execute_prediction

    cache = load_cache(args.cache, train_limit=args.train_limit, val_limit=args.val_limit)
    report_path = args.run_dir / "final_metrics.json"
    report = json.loads(report_path.read_text())
    config_path = args.config or args.run_dir / "config.json"
    config = json.loads(config_path.read_text())
    if config["cache_sha256"] != digest(args.cache) or config["spec"] != cache["spec"]:
        raise ValueError("predictions and cache must share the exact training inputs/contracts")
    config["cad_validation"] = {"timeout": args.timeout, "freecad_cmd": args.freecad_cmd}
    splits = tuple(dict.fromkeys(args.splits))
    work = []
    for split in splits:
        limit = min(args.max_per_split, args.train_limit if split == "train" else args.val_limit)
        rows = cache[split][:limit]
        predictions = report[split]["predictions"]
        if len(predictions) != len(cache[split]):
            raise ValueError("prediction count differs from the recorded bounded split")
        for index, row in enumerate(rows):
            predicted = predictions[index]
            if predicted["sample_id"] != row["metadata"]["sample_id"]:
                raise ValueError("prediction/cache sample order mismatch")
            execution_row = {'metadata': row['metadata'],
                             'features': {'pointer_mask': row['features']['pointer_mask']}}
            work.append((split, index, execution_row, predicted["prediction"], args.output_dir, config))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output_dir / "launch.json", {
        "schema": "minimal_cad.saved_top1_execution.v1", "cache": str(args.cache.resolve()),
        "cache_sha256": config["cache_sha256"], "report": str(report_path.resolve()),
        "report_sha256": digest(report_path), "config_sha256": digest(config_path),
        "sources": source_hashes(ROOT), "task_count": len(work), "candidates_per_task": 1,
        "oracle": False, "selection": "saved_free_inference_top1", "gpu_model_loaded": False,
        "workers": args.workers})
    summaries = []
    pool = ThreadPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        results = pool.map(execute_job, work) if pool else map(execute_job, work)
        for split, index, row, result in results:
            execution = result.get("execution") or {}
            entry = {"split": split, "row": index, "sample_id": row["metadata"]["sample_id"],
                "stage": result["stage"], "compiled": result["stage"] in ("compiled", "executed"),
                "executed": bool(execution.get("executed")),
                "solid_valid": bool(execution.get("solid_valid")), "success": result["success"],
                "current_step": row["metadata"]["current_step"], "target_step": row["metadata"]["target_step"],
                "predicted_step": execution.get("output_step"), "error": result.get("error") or execution.get("error"),
                "quality_rejections": [key for key, passed in (result.get("quality", {}).get("checks", {})).items()
                                       if not passed]}
            tolerance = report[split].get('tolerance')
            if tolerance is not None:
                task_tolerance = tolerance['per_task'][index]
                entry['parameter_tolerance'] = task_tolerance
                entry['physical_error_mm'] = report[split]['free_geometry']['per_task'][index]
                entry['executable_within_parameter_tolerance'] = bool(
                    entry['executed'] and entry['solid_valid']
                    and task_tolerance['action_parameters_within_tolerance'])
            summaries.append(entry)
            atomic_json(args.output_dir / "progress.json", {"status": "RUNNING", "completed": len(summaries),
                                                          "tasks": len(work), "records": summaries})
            print(json.dumps(entry, ensure_ascii=False), flush=True)
        per_split = {}
        for split in splits:
            entries = [entry for entry in summaries if entry["split"] == split]
            per_split[split] = {"tasks": len(entries), **{name + "_count": sum(e[name] for e in entries)
                for name in ("compiled", "executed", "solid_valid", "success")}}
            if report[split].get('tolerance') is not None:
                per_split[split]['executable_within_parameter_tolerance_count'] = sum(
                    e['executable_within_parameter_tolerance'] for e in entries)
                per_split[split]['profile_tolerance_mm'] = report[split]['tolerance']['profile_tolerance_mm']
                per_split[split]['distance_tolerance_mm'] = report[split]['tolerance']['distance_tolerance_mm']
        atomic_json(args.output_dir / "summary.json", {"status": "COMPLETE", "oracle": False,
            "candidates_per_task": 1, "metrics": per_split, "records": summaries,
            "quality_scope": "original_strict_CAD_and_separate_parameter_tolerance; not_surface_distance_certification"})
    except BaseException as error:
        atomic_json(args.output_dir / "failure.json", {"status": "FAILED", "error": repr(error),
                                                       "completed": len(summaries), "records": summaries})
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
