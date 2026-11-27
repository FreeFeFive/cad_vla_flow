#!/usr/bin/env python3
"""Evaluate ReACT-style CD, primitive F1, and invalid rate.

The ReACT paper specifies 8,192 uniformly sampled surface points, bidirectional
nearest-neighbour CD, Hungarian loop pairing, occurrence-count extrusion F1,
and invalid B-Rep rate.  It does not publish the loop-pair cost or the dataset
normalisation transform in the paper body.  This evaluator therefore records
both raw-mm and target-bounding-box-normalised CD, and uses an explicit
primitive-count L1 cost for Hungarian loop matching.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Mapping

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import torch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
LEGACY = ROOT.parent / "CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src"
for path in (ROOT, WORKSPACE, LEGACY):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from minimal_cad.io import atomic_json, digest, source_hashes
from cad_vla_flow.surrogate_supervision import FreeCADSurfaceRenderer, SurfaceSamplingConfig


PAPER = ROOT.parent / "CAD/05319-AAAI26.DingY-CV.pdf"
CURVE_TYPES = {1: "line", 2: "circle", 3: "arc"}


def _integer(value) -> int:
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def action_loops(action: Mapping) -> list[Counter]:
    """Return active loop primitive histograms from a serialized action."""
    loops: list[Counter] = []
    profile_count = max(0, _integer(action.get("profile_count", 0)))
    loop_count = action.get("loop_count", [])
    curve_count = action.get("curve_count", [])
    curve_type = action.get("curve_type", [])
    for profile_index in range(min(profile_count, len(loop_count))):
        active_loops = max(0, _integer(loop_count[profile_index]))
        for loop_index in range(min(active_loops, len(curve_count[profile_index]))):
            active_curves = max(0, _integer(curve_count[profile_index][loop_index]))
            counts = Counter()
            values = curve_type[profile_index][loop_index]
            for curve_index in range(min(active_curves, len(values))):
                kind = CURVE_TYPES.get(_integer(values[curve_index]))
                if kind is not None:
                    counts[kind] += 1
            loops.append(counts)
    return loops


def pair_loop_counts(predicted: list[Counter], target: list[Counter]) -> dict[str, dict[str, int]]:
    """Pair loops by Hungarian count-L1 cost and return TP/FP/FN by type."""
    totals = {name: {"tp": 0, "fp": 0, "fn": 0} for name in CURVE_TYPES.values()}
    if predicted and target:
        cost = np.zeros((len(predicted), len(target)), dtype=np.float64)
        for pi, pred in enumerate(predicted):
            for ti, truth in enumerate(target):
                cost[pi, ti] = sum(abs(pred[name] - truth[name]) for name in totals)
        pred_indices, target_indices = linear_sum_assignment(cost)
        paired_pred = set(int(value) for value in pred_indices)
        paired_target = set(int(value) for value in target_indices)
        for pi, ti in zip(pred_indices, target_indices):
            for name in totals:
                common = min(predicted[int(pi)][name], target[int(ti)][name])
                totals[name]["tp"] += common
                totals[name]["fp"] += predicted[int(pi)][name] - common
                totals[name]["fn"] += target[int(ti)][name] - common
    else:
        paired_pred, paired_target = set(), set()
    for index, loop in enumerate(predicted):
        if index not in paired_pred:
            for name in totals:
                totals[name]["fp"] += loop[name]
    for index, loop in enumerate(target):
        if index not in paired_target:
            for name in totals:
                totals[name]["fn"] += loop[name]
    return totals


def merge_counts(destination: dict, source: Mapping) -> None:
    for name in destination:
        for key in ("tp", "fp", "fn"):
            destination[name][key] += int(source[name][key])


def f1(counts: Mapping[str, int]) -> float | None:
    denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
    return None if denominator == 0 else 2.0 * counts["tp"] / denominator


def bidirectional_cd(predicted: np.ndarray, target: np.ndarray) -> tuple[float, float, float, float]:
    """Return standard summed CD, direction-mean CD, bbox diagonal, and normalized sum."""
    if predicted.ndim != 2 or target.ndim != 2 or predicted.shape[1:] != (3,) or target.shape[1:] != (3,):
        raise ValueError("surface points must have shape [N,3]")
    if predicted.shape[0] == 0 or target.shape[0] == 0:
        raise ValueError("surface point arrays must be nonempty")
    pred_to_target = cKDTree(target).query(predicted, k=1, workers=1)[0]
    target_to_pred = cKDTree(predicted).query(target, k=1, workers=1)[0]
    cd_sum_mm = float(pred_to_target.mean()) + float(target_to_pred.mean())
    cd_direction_mean_mm = 0.5 * cd_sum_mm
    target_diag = float(np.linalg.norm(target.max(axis=0) - target.min(axis=0)))
    if not math.isfinite(target_diag) or target_diag <= 1.0e-12:
        raise ValueError("target surface has invalid bounding-box diagonal")
    return cd_sum_mm, cd_direction_mean_mm, target_diag, cd_sum_mm / target_diag


def _sha(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def load_seen_variation_cases(run_dir: Path) -> tuple[list[dict], dict]:
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cases = summary.get("cases", [])
    if not cases:
        raise ValueError("input summary has no cases")
    return cases, {
        "input_run": str(run_dir.resolve()),
        "input_summary": str(summary_path.resolve()),
        "input_summary_sha256": digest(summary_path),
        "scope": summary.get("scope"),
    }


def load_saved_cad_cases(cad_summary_path: Path, cache_path: Path,
                         prediction_report_path: Path, split: str) -> tuple[list[dict], dict]:
    cad_summary = json.loads(cad_summary_path.read_text(encoding="utf-8"))
    prediction_report = json.loads(prediction_report_path.read_text(encoding="utf-8"))
    cache = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    rows = cache.get(split, [])
    predictions = prediction_report.get(split, {}).get("predictions", [])
    records = [record for record in cad_summary.get("records", []) if record.get("split") == split]
    if not rows or len(predictions) != len(rows) or not records:
        raise ValueError("cache, prediction report, and CAD summary have incompatible split sizes")
    cases = []
    seen_rows = set()
    for record in records:
        row_index = int(record["row"])
        if row_index in seen_rows or not 0 <= row_index < len(rows):
            raise ValueError(f"invalid or duplicate CAD row index: {row_index}")
        seen_rows.add(row_index)
        row = rows[row_index]
        predicted = predictions[row_index]
        if predicted["sample_id"] != record["sample_id"] or predicted["sample_id"] != row["metadata"]["sample_id"]:
            raise ValueError(f"sample identity mismatch at {split} row {row_index}")
        cases.append({
            "case_id": f"{split}_row_{row_index:04d}",
            "kind": f"{split}_unseen_design",
            "prediction": predicted["prediction"],
            "ground_truth_action": row["targets"],
            "target_step": record["target_step"],
            "cad": {
                "executed": bool(record.get("executed")),
                "solid_valid": bool(record.get("solid_valid")),
                "predicted_step": record.get("predicted_step"),
            },
        })
    if len(seen_rows) != len(records):
        raise ValueError("CAD summary contains repeated records")
    return cases, {
        "input_run": str(cad_summary_path.parent.resolve()),
        "input_summary": str(cad_summary_path.resolve()),
        "input_summary_sha256": digest(cad_summary_path),
        "cache": str(cache_path.resolve()),
        "cache_sha256": digest(cache_path),
        "prediction_report": str(prediction_report_path.resolve()),
        "prediction_report_sha256": digest(prediction_report_path),
        "split": split,
        "scope": f"saved_top1_{split}_design_disjoint_evaluation",
    }


def evaluate(cases: list[dict], inputs: dict, output_dir: Path, freecad_cmd: str) -> None:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output: {output_dir}")
    if not cases:
        raise ValueError("evaluation has no cases")
    output_dir.mkdir(parents=True, exist_ok=False)
    samples_dir = output_dir / "surface_samples_8192"
    samples_dir.mkdir()
    renderer = FreeCADSurfaceRenderer(
        freecad_cmd=freecad_cmd,
        config=SurfaceSamplingConfig(
            num_points=8192, deflection=0.1, min_points_per_face=1, seed=20260924
        ),
    )
    primitive_counts = {name: {"tp": 0, "fp": 0, "fn": 0} for name in CURVE_TYPES.values()}
    extrusion = {"tp": 0, "fp": 0, "fn": 0}
    records = []
    for index, case in enumerate(cases):
        case_id = str(case["case_id"])
        valid = bool(case.get("cad", {}).get("executed") and case.get("cad", {}).get("solid_valid"))
        pred_action = case["prediction"]
        target_action = case["ground_truth_action"]
        matched = pair_loop_counts(action_loops(pred_action), action_loops(target_action))
        merge_counts(primitive_counts, matched)
        # This repository's task contract always emits one action per record.
        predicted_extrusions = 1 if pred_action else 0
        target_extrusions = 1 if target_action else 0
        common = min(predicted_extrusions, target_extrusions)
        extrusion["tp"] += common
        extrusion["fp"] += predicted_extrusions - common
        extrusion["fn"] += target_extrusions - common
        record = {
            "case_id": case_id,
            "kind": case.get("kind"),
            "valid_brep": valid,
            "primitive_counts": matched,
        }
        if valid:
            predicted_step = Path(case["cad"]["predicted_step"])
            target_step = Path(case["target_step"])
            if not predicted_step.is_file() or not target_step.is_file():
                raise FileNotFoundError(f"missing STEP input for {case_id}")
            case_dir = samples_dir / case_id
            predicted_points_path = case_dir / "predicted.npz"
            target_points_path = case_dir / "target.npz"
            renderer.render(
                predicted_step, predicted_points_path,
                sample_id=f"{case_id}:react:predicted", work_dir=case_dir / "predicted_worker",
            )
            renderer.render(
                target_step, target_points_path,
                sample_id=f"{case_id}:react:target", work_dir=case_dir / "target_worker",
            )
            predicted_points = np.load(predicted_points_path)["points"].astype(np.float64)
            target_points = np.load(target_points_path)["points"].astype(np.float64)
            if predicted_points.shape != (8192, 3) or target_points.shape != (8192, 3):
                raise ValueError(f"{case_id}: surface sampler did not return 8192 points")
            cd_sum_mm, cd_direction_mean_mm, target_diag_mm, cd_normalized = bidirectional_cd(
                predicted_points, target_points
            )
            record.update({
                "cd_bidirectional_sum_mm": cd_sum_mm,
                "cd_direction_mean_mm": cd_direction_mean_mm,
                "target_bbox_diag_mm": target_diag_mm,
                "cd_bidirectional_sum_target_bbox_normalized": cd_normalized,
                "cd_x1e3": 1000.0 * cd_normalized,
                "cd_direction_mean_x1e3": 500.0 * cd_normalized,
                "predicted_step_sha256": _sha(predicted_step),
                "target_step_sha256": _sha(target_step),
            })
        records.append(record)
        atomic_json(output_dir / "progress.json", {
            "status": "RUNNING", "completed": index + 1, "total": len(cases), "records": records,
        })
        print(json.dumps({
            "event": "case_scored", "case_id": case_id, "valid_brep": valid,
            "cd_x1e3": record.get("cd_x1e3"),
        }), flush=True)

    valid_records = [record for record in records if record["valid_brep"]]
    cd_values = np.asarray([record["cd_x1e3"] for record in valid_records], dtype=np.float64)
    raw_values = np.asarray([record["cd_bidirectional_sum_mm"] for record in valid_records], dtype=np.float64)
    direction_mean_values = np.asarray(
        [record["cd_direction_mean_x1e3"] for record in valid_records], dtype=np.float64
    )
    primitive_report = {}
    for name, counts in {**primitive_counts, "extrusion": extrusion}.items():
        primitive_report[name] = {**counts, "support": counts["tp"] + counts["fn"], "f1": f1(counts)}
    sketch_total = {key: sum(primitive_counts[name][key] for name in primitive_counts)
                    for key in ("tp", "fp", "fn")}
    primitive_report["sketch_micro"] = {
        **sketch_total, "support": sketch_total["tp"] + sketch_total["fn"], "f1": f1(sketch_total)
    }
    report = {
        "schema": "cad_autonomous.react_paper_metrics.v1",
        "status": "COMPLETE",
        "paper": str(PAPER.resolve()),
        "paper_sha256": digest(PAPER),
        **inputs,
        "case_count": len(records),
        "valid_brep_count": len(valid_records),
        "invalid_brep_count": len(records) - len(valid_records),
        "invalid_rate": (len(records) - len(valid_records)) / len(records),
        "cd": {
            "sample_points_per_shape": 8192,
            "primary_bidirectional_reduction": "mean_pred_to_gt_nn+mean_gt_to_pred_nn",
            "valid_brep_only": True,
            "bidirectional_sum_raw_mm_mean": float(raw_values.mean()) if len(raw_values) else None,
            "bidirectional_sum_raw_mm_median": float(np.median(raw_values)) if len(raw_values) else None,
            "bidirectional_sum_target_bbox_normalized_x1e3_mean": float(cd_values.mean()) if len(cd_values) else None,
            "bidirectional_sum_target_bbox_normalized_x1e3_median": float(np.median(cd_values)) if len(cd_values) else None,
            "direction_mean_target_bbox_normalized_x1e3_mean": (
                float(direction_mean_values.mean()) if len(direction_mean_values) else None
            ),
            "direction_mean_target_bbox_normalized_x1e3_median": (
                float(np.median(direction_mean_values)) if len(direction_mean_values) else None
            ),
        },
        "primitive_f1": primitive_report,
        "protocol_notes": {
            "kernel": "FreeCAD wrapper over OpenCascade; paper reports PythonOCC over OpenCascade",
            "loop_pairing": "Hungarian assignment using L1 distance between Line/Arc/Circle count vectors",
            "loop_pairing_author_official": False,
            "normalization": "target STEP surface bounding-box diagonal; raw-mm CD also reported",
            "paper_body_normalization_formula_available": False,
            "paper_body_bidirectional_reduction_formula_available": False,
            "cd_dual_reporting": "primary standard sum and alternative half-sum are both retained",
            "task_difference": "one observed-current to one next sketch-extrude action, not full from-zero CAD reconstruction",
            "extrusion_f1_warning": "one extrusion is fixed by this task contract, so occurrence-count F1 is non-discriminative",
            "strict_cad_success_is_not_invalid_rate": True,
        },
        "records": records,
        "sources": source_hashes(ROOT),
    }
    atomic_json(output_dir / "report.json", report)
    atomic_json(output_dir / "status.json", {"status": "COMPLETE", "case_count": len(records)})
    print(json.dumps({
        "status": "COMPLETE", "case_count": len(records), "invalid_rate": report["invalid_rate"],
        "cd": report["cd"], "primitive_f1": primitive_report,
    }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        help="seen-variation run containing summary.json")
    parser.add_argument("--cad-summary", type=Path,
                        help="saved top-1 CAD execution summary for a cache split")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--prediction-report", type=Path)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freecad-cmd", default="/usr/lib/freecad/bin/freecadcmd-python3")
    args = parser.parse_args()
    if args.run_dir is not None:
        if any(value is not None for value in (args.cad_summary, args.cache, args.prediction_report)):
            parser.error("--run-dir cannot be combined with saved-CAD inputs")
        cases, inputs = load_seen_variation_cases(args.run_dir)
    else:
        if any(value is None for value in (args.cad_summary, args.cache, args.prediction_report)):
            parser.error("provide --run-dir or all of --cad-summary/--cache/--prediction-report")
        cases, inputs = load_saved_cad_cases(
            args.cad_summary, args.cache, args.prediction_report, args.split
        )
    evaluate(cases, inputs, args.output_dir, args.freecad_cmd)


if __name__ == "__main__":
    main()
