#!/usr/bin/env python3
"""Compare fixed observed validation cases after expanding training coverage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from minimal_cad.data import load_cache
from minimal_cad.io import atomic_json, digest

CORE_SOURCES = ("minimal_cad/model.py", "minimal_cad/quantizer.py",
                "minimal_cad/metrics.py", "tools/train.py")
CAD_SOURCES = ("minimal_cad/cad_validation.py", "minimal_cad/sketch_executor.py",
               "minimal_cad/sketch_kernel.py", "minimal_cad/sketch_kernel_metrics.py",
               "minimal_cad/sketch_geometry.py", "tools/evaluate_cad.py")
SAME_ARGUMENTS = ("seed", "hidden_dim", "heads", "num_layers", "hierarchy_layers", "ode_steps",
                  "stage1_steps", "stage2_steps", "stage1_lr", "stage2_lr",
                  "stage2_final_lr_ratio", "eval_every", "initialize_from", "force_stage2")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_run(root, train_name, cad_name):
    train_dir, cad_dir = root / train_name, root / cad_name
    config = read_json(train_dir / "config.json")
    status = read_json(train_dir / "status.json")
    modules = read_json(train_dir / "final_metrics.json")
    cad = read_json(cad_dir / "summary.json")
    launch = read_json(cad_dir / "launch.json")
    cache_path = root / "cache" / "cache.pt"
    cache = load_cache(cache_path)
    if status["status"] != "COMPLETE" or cad["status"] != "COMPLETE":
        raise ValueError("Both training and CAD evaluation must be complete")
    if (launch["oracle"] or launch["selection"] != "saved_free_inference_top1"
            or launch["candidates_per_task"] != 1
            or launch["report_sha256"] != digest(train_dir / "final_metrics.json")
            or launch["config_sha256"] != digest(train_dir / "config.json")
            or launch["cache_sha256"] != digest(cache_path)
            or config["cache_sha256"] != launch["cache_sha256"]
            or config["spec"] != cache["spec"]):
        raise ValueError("Reference/expanded cache, saved prediction and CAD binding mismatch")
    index = {(row["split"], row["row"]): row for row in cad["records"]}
    expected = {(split, i) for split in ("train", "val") for i in range(len(cache[split]))}
    if set(index) != expected or len(cad["records"]) != len(expected):
        raise ValueError("Missing or duplicate CAD rows")
    for split, i in expected:
        sample_id = cache[split][i]["metadata"]["sample_id"]
        if modules[split]["predictions"][i]["sample_id"] != sample_id or index[(split, i)]["sample_id"] != sample_id:
            raise ValueError("Module/CAD sample order differs from the cache")
    return {"config": config, "status": status, "modules": modules, "cad": cad,
            "launch": launch, "cache": cache, "index": index, "train_dir": train_dir, "cad_dir": cad_dir}


def validate_comparison(reference, expanded):
    for value, counts in ((reference, (8, 4)), (expanded, (32, 4))):
        if tuple(len(value["cache"][split]) for split in ("train", "val")) != counts:
            raise ValueError("This comparison requires the declared 8/4 and 32/4 panels")
    a, b = reference["config"], expanded["config"]
    if a["model_config"] != b["model_config"]:
        raise ValueError("Model architecture changed between the panels")
    for name in SAME_ARGUMENTS:
        if a["arguments"].get(name) != b["arguments"].get(name):
            raise ValueError(f"Training rule changed: {name}")
    for name in CORE_SOURCES:
        if a["sources"][name] != b["sources"][name]:
            raise ValueError(f"Trainable core/loss source changed: {name}")
    for name in CAD_SOURCES:
        if reference["launch"]["sources"][name] != expanded["launch"]["sources"][name]:
            raise ValueError(f"CAD executor/evaluator changed: {name}")
    for name in ("profile_contract", "distance_contract", "capacity"):
        if reference["cache"]["spec"][name] != expanded["cache"]["spec"][name]:
            raise ValueError(f"Quantization/capacity changed: {name}")
    for name in ("checkpoint_sha256", "sonata_checkpoint_sha256"):
        if reference["cache"]["initialization"][name] != expanded["cache"]["initialization"][name]:
            raise ValueError(f"Frozen frontend changed: {name}")
    claims = []
    for split in ("train", "val"):
        for i, old in enumerate(reference["cache"][split]):
            new = expanded["cache"][split][i]
            if old["metadata"]["sample_id"] != new["metadata"]["sample_id"]:
                raise ValueError("Retained sample identity changed")
            for group in ("features", "targets"):
                if old[group].keys() != new[group].keys() or any(
                        not torch.equal(old[group][key], new[group][key]) for key in old[group]):
                    raise ValueError(f"Retained {split} row {i} {group} changed")
            for key in ("current_step", "target_step", "goal_point_path"):
                if digest(old["metadata"][key]) != digest(new["metadata"][key]):
                    raise ValueError(f"Retained observation asset changed: {key}")
            claims.append({"split": split, "row": i, "sample_id": old["metadata"]["sample_id"],
                           "features_targets_bitwise_equal": True, "geometry_assets_sha256_equal": True})
    return claims


def group_result(run, split, indices):
    metrics = run["modules"][split]
    rows = [metrics["free"]["per_task"][i] for i in indices]
    cad_rows = [run["index"][(split, i)] for i in indices]
    geometry = [metrics["free_geometry"]["per_task"][i] for i in indices]
    return {"tasks": len(indices),
        "module_correct_counts": {key: sum(bool(row[key]) for row in rows) for key in rows[0]},
        "cad_counts": {key: sum(bool(row[key]) for row in cad_rows)
                       for key in ("compiled", "executed", "solid_valid", "success")},
        "geometry_task_mean_mm": {key: sum(row[key] for row in geometry) / len(geometry) for key in geometry[0]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--expanded-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(4)
    reference = load_run(args.reference_run, "train_v2", "cad_v3")
    expanded = load_run(args.expanded_run, "train_v1", "cad_v1")
    claims = validate_comparison(reference, expanded)
    paired = []
    for i in range(4):
        item = {"row": i, "sample_id": reference["cache"]["val"][i]["metadata"]["sample_id"]}
        for name, run in (("reference", reference), ("expanded", expanded)):
            item[name] = {"modules": run["modules"]["val"]["free"]["per_task"][i],
                "geometry": run["modules"]["val"]["free_geometry"]["per_task"][i],
                "cad": run["index"][("val", i)]}
        paired.append(item)
    report = {"schema": "cad_sketch.expanded_coverage_comparison.v1", "status": "COMPLETE",
        "scope": "one_seen_part_one_plane_known_fixed_validation_not_new_part_generalization",
        "comparison_contract_passed": True, "retained_input_checks": claims,
        "reference": {"train8": group_result(reference, "train", list(range(8))),
                      "val4": group_result(reference, "val", list(range(4)))},
        "expanded": {"retained_train8": group_result(expanded, "train", list(range(8))),
                     "added_train24": group_result(expanded, "train", list(range(8, 32))),
                     "train32": group_result(expanded, "train", list(range(32))),
                     "val4": group_result(expanded, "val", list(range(4)))},
        "validation_pairs": paired,
        "training_status": {"reference": reference["status"], "expanded": expanded["status"]},
        "class_weights": "same_formula_recomputed_from_each_training_panel",
        "measured_resources": read_json(expanded["train_dir"] / "resource_usage.json"),
        "input_hashes": {str(path.resolve()): digest(path) for run in (reference, expanded)
                         for path in (run["train_dir"] / "config.json", run["train_dir"] / "final_metrics.json",
                                      run["cad_dir"] / "launch.json", run["cad_dir"] / "summary.json")}}
    atomic_json(args.output, report)
    print(json.dumps({"status": "COMPLETE", "reference_val": report["reference"]["val4"]["cad_counts"],
                      "expanded_val": report["expanded"]["val4"]["cad_counts"], "output": str(args.output)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
