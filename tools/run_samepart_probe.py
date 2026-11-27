#!/usr/bin/env python3
"""Four frozen-policy goals for one existing part; no fitting or reranking."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import (
    DEFAULT_CHECKPOINT, collate_rows, configure_legacy, frozen_features,
    load_cache, load_frozen_c, load_source,
)
configure_legacy()
from minimal_cad.cad_validation import execute_prediction
from minimal_cad.io import atomic_checkpoint, atomic_json, digest, source_hashes, tensor_digest
from minimal_cad.model import MinimalCADModel, ModelConfig
from minimal_cad.probe_inputs import assert_baseline_observation_matches, encode_probe_targets, rebuild_probe_observation
from minimal_cad.probe_metrics import circle_action_metrics, reexpress_unchanged_action
from train import evaluate, serialize_prediction


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--targets-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--preflight-only", action="store_true")
    return p.parse_args()


def one_prediction(predictions, index):
    return {key: value[index:index+1].detach().cpu() for key, value in predictions.items()}


def cad_entry(result):
    execution = result.get("execution") or {}
    return {"compiled": result["stage"] in ("compiled", "executed"),
            "executed": execution.get("executed", False), "solid_valid": execution.get("solid_valid", False),
            "legacy_cad_success": result["success"], "predicted_step": execution.get("output_step"),
            "error": result.get("error") or execution.get("error"),
            "kernel_metrics": execution.get("metrics", {}),
            "quality_rejections": [k for k, passed in result.get("quality", {}).get("checks", {}).items() if not passed]}


def main():
    args = arguments()
    torch.set_num_threads(4)
    torch.manual_seed(20260914)
    np.random.seed(20260914)
    torch.set_float32_matmul_precision("high")
    cache = load_cache(args.cache)
    spec = cache["spec"]
    manifest = json.loads(args.targets_manifest.read_text())
    cases = manifest["cases"]
    if len(cases) != 4 or {c["variation"]["kind"] for c in cases} != {"baseline", "distance", "profile", "support"}:
        raise ValueError("Probe must contain exactly four predeclared conditions, never more than val4")
    if cases[0]["variation"]["kind"] != "baseline" or len({c["case_id"] for c in cases}) != 4:
        raise ValueError("Unique conditions with baseline first are required")
    if manifest["geometry_exact_source_proof"]["symmetric_difference_mm3"] > 1e-5:
        raise ValueError("Historical goal is not the single-action target; baseline is confounded")
    index = int(manifest["source_row_index"])
    if not 0 <= index < len(cache["train"]):
        raise ValueError("Source row is outside the bounded training cache")
    original = cache["train"][index]
    config, receipt, _, _, _, datasets = load_source(
        spec["source_config"], train_limit=index+1, val_limit=1)
    dataset = datasets["train"]
    original_item = dataset[index]
    if original_item["sample_id"] != original["metadata"]["sample_id"]:
        raise ValueError("Probe source differs from the trained sample")
    baseline_item, _ = rebuild_probe_observation(dataset, index,
        original["metadata"]["goal_point_path"], original["metadata"]["goal_step"], condition_id="original_input_check")
    parity = assert_baseline_observation_matches(original_item, baseline_item)
    original_current_hash = digest(original["metadata"]["current_step"])
    records, observations = [], []
    for case in cases:
        if (case.get("oracle_target_construction") is not True or case.get("model_accuracy") is not False
                or case["sample_id"] != original["metadata"]["sample_id"]):
            raise ValueError("Every goal requires explicit non-model target-generation evidence")
        for path, claim in ((case["goal_step"], case["target_sha256"]),
                            (case["goal_point_path"], case["surface_sha256"])):
            if digest(path) != claim:
                raise ValueError("Target asset hash mismatch")
        if case["source_current_sha256"] != original_current_hash:
            raise ValueError("The four conditions must keep the exact same current STEP")
        if case["inspection"]["comparisons"]["target__current"]["symmetric_difference_mm3"] <= 1e-5:
            raise ValueError("A requested change has no physical effect")
        item, metadata = rebuild_probe_observation(dataset, index, case["goal_point_path"],
                                                   case["goal_step"], condition_id=case["case_id"])
        targets = encode_probe_targets(item, metadata, case, spec)
        records.append({"features": {}, "targets": targets, "metadata": metadata})
        observations.append(item)
    checkpoint_hash = digest(args.checkpoint)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if payload["cache_sha256"] != digest(args.cache) or payload["spec"] != spec:
        raise ValueError("Frozen model and source cache are not the recorded training pair")
    current_sources = source_hashes(ROOT)
    for name in ("minimal_cad/model.py", "minimal_cad/quantizer.py", "minimal_cad/data.py"):
        if payload["sources"][name] != current_sources[name]:
            raise ValueError("Trained core source has changed: " + name)
    for name, expected in spec["source_hashes"].items():
        if digest(name) != expected:
            raise ValueError("Frozen feature dependency source has changed: " + name)
    if digest(DEFAULT_CHECKPOINT) != cache["initialization"]["checkpoint_sha256"]:
        raise ValueError("Frozen C weights differ from the source training cache")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    run = args.output_dir
    atomic_json(run / "input_preflight.json", {
        "status": "PASS", "original_observation_parity": parity, "conditions": len(cases),
        "current_sha256": original_current_hash, "source_sample_id": original["metadata"]["sample_id"],
        "source_row_index": index, "new_training_rows": 0, "inference_conditions": 4,
        "checkpoints_updated": False, "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": digest(args.targets_manifest), "sources": current_sources,
        "strict_action_tolerance_mm": 0.1, "strict_center_uses_euclidean_uv_distance": True,
        "selection": "autonomous_top1_with_separate_unchanged_baseline_control",
        "original_goal_parity_is_input_adapter_test_not_an_extra_model_candidate": True,
        "normalization_scales_mm": [r["metadata"]["scale_mm"] for r in records],
        "observation_provenance": [r["metadata"]["probe_observation_contract"] for r in records]})
    if args.preflight_only:
        print("PREFLIGHT_PASS=" + str(run), flush=True)
        return
    if args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") not in (
        "3", "GPU-9bcacdb0-d674-c6e1-1a75-c02ce4b674b0"):
        raise ValueError("Frozen inference uses physical GPU3 via CUDA_VISIBLE_DEVICES")
    start = time.monotonic()
    atomic_json(run / "status.json", {"status": "INFERENCE", "pid": os.getpid()})
    try:
        with Path("/tmp/cad_vla_minimal_gpu3.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            frontend, initialization = load_frozen_c(DEFAULT_CHECKPOINT, config, receipt, dataset.vocab, torch.device(args.device))
            for name in ("checkpoint_sha256", "sonata_checkpoint_sha256"):
                if initialization[name] != cache["initialization"][name]:
                    raise ValueError("Frozen frontend identity changed: " + name)
            with torch.inference_mode():
                for record, observation in zip(records, observations):
                    record["features"] = frozen_features(frontend, observation, torch.device(args.device))
            del frontend
            torch.cuda.empty_cache()
            model = MinimalCADModel(ModelConfig(**payload["model_config"]),
                spec["profile_contract"], spec["distance_contract"]).to(args.device)
            model.load_state_dict(payload["model"], strict=True)
            model.eval().requires_grad_(False)
            before = tensor_digest(model)
            batch = collate_rows(records, device=args.device)
            with torch.inference_mode():
                free_output = model(batch["features"])
                predictions = model.sample_flow(free_output)
                for value in predictions.values():
                    if not torch.isfinite(value).all():
                        raise ValueError("Nonfinite free inference output")
                diagnostics = evaluate(model, batch, with_flow=True, save_predictions=True)
            after = tensor_digest(model)
            if before != after or any(p.grad is not None or p.requires_grad for p in model.parameters()):
                raise RuntimeError("Frozen model was not immutable")
            if digest(args.checkpoint) != checkpoint_hash:
                raise RuntimeError("Original checkpoint file changed")
            atomic_json(run / "freeze_receipt.json", {
                "state_before": before, "state_after": after, "unchanged": True,
                "checkpoint_sha256_before": checkpoint_hash, "checkpoint_sha256_after": digest(args.checkpoint),
                "optimizer_created": False, "gradient_updates": 0, "model_training": model.training,
                "free_inference_uses_teacher": False, "free_flow_uses_gt_codes": False,
                "diagnostics_oracle_fields_are_separately_labeled": True, "frontend": initialization})
            final_cpu = [one_prediction(predictions, i) for i in range(4)]
            controls = [reexpress_unchanged_action(final_cpu[0], records[0]["metadata"]["scale_mm"],
                        r["metadata"]["scale_mm"], model.quantizers) for r in records]
            del model, batch, free_output, predictions
            torch.cuda.empty_cache()
        atomic_json(run / "module_metrics.json", diagnostics)
        atomic_checkpoint(run / "probe_cache.pt", {
            "schema": "minimal_cad.samepart_probe_cache.v1", "records": records, "spec": spec,
            "condition_count": 4, "train_count": 0, "training_cache_sha256": digest(args.cache)})
        output_entries = []
        for i, (record, case, prediction, control) in enumerate(zip(records, cases, final_cpu, controls)):
            target_batch = collate_rows([record])["targets"]
            main_metrics = circle_action_metrics(prediction, target_batch, record["metadata"]["scale_mm"])
            control_metrics = circle_action_metrics(control, target_batch, record["metadata"]["scale_mm"])
            main = execute_prediction(record, prediction, run / "cad" / case["case_id"] / "model", {"spec": spec})
            control_result = main if i == 0 else execute_prediction(record, control,
                run / "cad" / case["case_id"] / "unchanged_baseline_control", {"spec": spec})
            entry = {"case_id": case["case_id"], "variation": case["variation"],
                "action": main_metrics, "cad": cad_entry(main),
                "strict_success": main_metrics["strict_action_match"] and main["success"],
                "unchanged_baseline_control": {"action": control_metrics, "cad": cad_entry(control_result),
                    "strict_success": control_metrics["strict_action_match"] and control_result["success"],
                    "not_a_second_candidate_for_selection": True},
                "prediction": serialize_prediction(prediction, 0),
                "current_step": record["metadata"]["current_step"], "target_step": record["metadata"]["target_step"]}
            output_entries.append(entry)
            folder = run / "step_cases" / case["case_id"]
            folder.mkdir(parents=True, exist_ok=False)
            for original_path, name in ((entry["current_step"], "当前状态.step"),
                                        (entry["target_step"], "目标.step"),
                                        (entry["cad"]["predicted_step"], "预测.step")):
                if original_path:
                    shutil.copy2(original_path, folder / name)
            atomic_json(run / "progress.json", {"status": "CAD_EVALUATION", "completed": i+1, "cases": output_entries})
            print(json.dumps({"case_id": case["case_id"], "action": main_metrics,
                              "strict_success": entry["strict_success"], "legacy_success": main["success"],
                              "unchanged_baseline_legacy_success": control_result["success"]}, ensure_ascii=False), flush=True)
        atomic_json(run / "summary.json", {"status": "COMPLETE", "cases": output_entries,
            "source_row_index": index, "source_sample_id": original["metadata"]["sample_id"],
            "train_updates": 0, "conditions": 4, "strict_tolerance_mm": 0.1,
            "strict_success_count": sum(e["strict_success"] for e in output_entries),
            "legacy_success_count": sum(e["cad"]["legacy_cad_success"] for e in output_entries),
            "quality_scope": "one_seen_current_part_four_goals_not_dataset_generalization_rate",
            "elapsed_seconds": time.monotonic()-start})
        atomic_json(run / "status.json", {"status": "COMPLETE", "cases": 4, "train_updates": 0})
    except BaseException as error:
        atomic_json(run / "status.json", {"status": "FAILED", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
