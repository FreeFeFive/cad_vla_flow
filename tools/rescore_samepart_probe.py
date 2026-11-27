#!/usr/bin/env python3
"""Rescore saved frozen predictions in world coordinates; CPU only, no CAD run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import configure_legacy
configure_legacy()
from minimal_cad.io import atomic_json, digest
from minimal_cad.probe_metrics import reexpress_unchanged_action
from minimal_cad.probe_physical_metrics import PHYSICAL_SCORING_SCHEMA, physical_circle_action_metrics
from minimal_cad.quantizer import Quantizers


def batched(action):
    return {name: torch.as_tensor(value).unsqueeze(0) for name, value in action.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    inference = args.inference_dir.resolve()
    input_summary = inference / "summary.json"
    cache_path = inference / "probe_cache.pt"
    saved = json.loads(input_summary.read_text(encoding="utf-8"))
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if (saved.get("status") != "COMPLETE" or saved.get("conditions") != 4
            or saved.get("train_updates") != 0 or cache.get("condition_count") != 4
            or cache.get("train_count") != 0 or cache.get("schema") != "minimal_cad.samepart_probe_cache.v1"):
        raise ValueError("Require completed frozen inference with exactly four conditions")
    cases, records = saved["cases"], cache["records"]
    if len(cases) != 4 or len(records) != 4 or cases[0]["variation"]["kind"] != "baseline":
        raise ValueError("Unexpected same-part condition order/count")
    spec = cache["spec"]
    quantizers = Quantizers(spec["profile_contract"], spec["distance_contract"])
    baseline = batched(cases[0]["prediction"])
    source_scale = float(records[0]["metadata"]["scale_mm"])
    results = []
    for case, record in zip(cases, records):
        if (case["case_id"] != record["metadata"]["condition_id"]
                or case["target_step"] != record["metadata"]["target_step"]
                or case["current_step"] != record["metadata"]["current_step"]):
            raise ValueError("Saved prediction/target order or source identity mismatch")
        prediction = batched(case["prediction"])
        control = reexpress_unchanged_action(baseline, source_scale,
            record["metadata"]["scale_mm"], quantizers)
        physical = physical_circle_action_metrics(prediction, record["targets"], record["metadata"])
        control_physical = physical_circle_action_metrics(control, record["targets"], record["metadata"])
        old_control = case["unchanged_baseline_control"]
        case_without_ambiguous_success = {key: value for key, value in case.items()
                                         if key not in ("strict_success", "unchanged_baseline_control")}
        control_without_ambiguous_success = {key: value for key, value in old_control.items()
                                            if key != "strict_success"}
        results.append({**case_without_ambiguous_success,
            "canonical_action_match": case["action"]["strict_action_match"],
            "canonical_strict_success": case["strict_success"],
            "physical_action": physical,
            "physical_strict_success": physical["physical_action_match"] and bool(case["cad"]["legacy_cad_success"]),
            "unchanged_baseline_control": {**control_without_ambiguous_success,
                "canonical_action_match": old_control["action"]["strict_action_match"],
                "canonical_strict_success": old_control["strict_success"],
                "physical_action": control_physical,
                "physical_strict_success": control_physical["physical_action_match"] and bool(old_control["cad"]["legacy_cad_success"])}})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output_dir / "summary.json", {
        "schema": PHYSICAL_SCORING_SCHEMA, "status": "COMPLETE", "cases": results,
        "conditions": 4, "new_training_rows": 0, "train_updates": 0,
        "model_inference_rerun": False, "cad_execution_rerun": False,
        "strict_tolerance_mm": .1, "support_plane_tolerance_mm": .001, "normal_tolerance": 1e-6,
        "physical_strict_success_count": sum(r["physical_strict_success"] for r in results),
        "canonical_strict_success_count": saved["strict_success_count"],
        "legacy_success_count": saved["legacy_success_count"],
        "quality_scope": "one_seen_current_part_four_goals_not_dataset_generalization_rate",
        "scoring_definition": "operation_and_extent_and_single_outer_circle_and_equivalent_support_plane_and_world_center_radius_extrusion_vector_within_0.1mm_and_existing_real_CAD_checks",
        "scoring_change_reason": "Coordinate-frame equivalence was identified by code audit before model outputs were inspected; numeric tolerance is unchanged.",
        "canonical_fields_preserved": True,
        "sources": {str(path): digest(path) for path in (
            Path(__file__).resolve(), ROOT / "minimal_cad/probe_physical_metrics.py",
            ROOT / "minimal_cad/probe_metrics.py", ROOT / "minimal_cad/quantizer.py")},
        "inputs": {str(path): digest(path) for path in (input_summary, cache_path)}})
    print(json.dumps({"status": "COMPLETE", "output": str(args.output_dir.resolve()),
                      "physical_strict_success_count": sum(r["physical_strict_success"] for r in results),
                      "conditions": 4}), flush=True)


if __name__ == "__main__":
    main()
