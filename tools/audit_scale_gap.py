#!/usr/bin/env python3
"""Read existing 32/4 and 900/100 evidence; do not train or change predictions."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from minimal_cad.data import load_cache
from minimal_cad.io import atomic_json, digest
from minimal_cad.model import MinimalCADModel, ModelConfig
from tools.scale128_compare import audit_rows, PARENT, RUN


def read(path):
    return json.loads(path.read_text())


def data_identity(rows):
    current_paths = {row["metadata"]["current_step"] for row in rows}
    current_hashes = {digest(path) for path in current_paths}
    return {"rows": len(rows), "design_ids": len({row["metadata"]["design_id"] for row in rows}),
        "distinct_current_step_paths": len(current_paths), "distinct_current_step_sha256": len(current_hashes),
        "target_pointer_indices": dict(Counter(int(row["targets"]["pointer"]) for row in rows)),
        "gt_support_kinds": dict(Counter(row["metadata"]["entities"][int(row["targets"]["pointer"])]["entity_type"] for row in rows)),
        "operations": dict(Counter(int(row["targets"]["operation"]) for row in rows)),
        "directions": dict(Counter(int(row["targets"]["direction"]) for row in rows)),
        "gt_profile_counts": dict(Counter(int(row["targets"]["profile_count"]) for row in rows))}


def distances(report):
    result = {}
    for label, fields in (("correct_code", ("distance_code",)),
                           ("correct_code_direction_extent", ("distance_code", "direction", "extent"))):
        selected = [i for i, item in enumerate(report["free"]["per_task"]) if all(item[key] for key in fields)]
        errors = [report["free_geometry"]["per_task"][i] for i in selected]
        result[label] = {"count": len(errors),
            "final_distance_mae_mm": sum(row["distance_final_error_mm"] for row in errors) / len(errors) if errors else None,
            "flow_worsened": sum(row["distance_final_error_mm"] > row["distance_coarse_error_mm"] + 1e-5 for row in errors)}
    return result


def parameter_matches(report, rows):
    # The old 32/4 report predates per-case maximum-error fields. Recompute
    # from its saved free predictions and the unchanged GT, without inference.
    passed = 0
    for index, (prediction, row) in enumerate(zip(report["predictions"], rows)):
        target, pred = row["targets"], prediction["prediction"]
        active = target["profile_active_mask"].bool()
        error = (torch.tensor(pred["profile_values"]) - target["profile_values"]).abs() * row["features"]["scale"]
        profile_ok = bool(error[active].max() <= .5)
        distance_ok = abs(float(pred["distance_mm"]) - float(target["distance_mm"])) <= .5
        same_frame = pred["pointer"] == int(target["pointer"])
        structure = all(report["free"]["per_task"][index][key] for key in ("operation", "extent", "direction", "topology"))
        passed += bool(profile_ok and distance_ok and same_frame and structure)
    return passed


def main():
    torch.set_num_threads(4)
    small = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_train32_20260916_v1"
    evidence = {}
    for name, run, cache_file, counts in (("samepart32", small, "cache/cache.pt", (32, 4)),
                                         ("real1000", PARENT, "cache1000/cache.pt", (900, 100))):
        cache = load_cache(run / cache_file, train_limit=counts[0], val_limit=counts[1])
        metrics = read(run / "train_v1/final_metrics.json")
        config = read(run / "train_v1/config.json")
        cad = read(run / "cad_v1/summary.json")
        model = MinimalCADModel(ModelConfig(**config["model_config"]),
            cache["spec"]["profile_contract"], cache["spec"]["distance_contract"])
        identity = {split: data_identity(cache[split]) for split in ("train", "val")}
        shared = {row["metadata"]["design_id"] for row in cache["train"]} & {
            row["metadata"]["design_id"] for row in cache["val"]}
        evidence[name] = {"run": str(run), "identity": identity,
            "train_val_shared_design_ids": sorted(shared),
            "physical_domains": {split: audit_rows(cache[split], model) for split in ("train", "val")},
            "arguments": config["arguments"], "model_config": config["model_config"],
            "updates": metrics["update_counts"],
            "metrics": {split: {
                "free": {key: metrics[split]["free"][key] for key in (
                    "operation_accuracy", "pointer_accuracy", "topology_exact", "profile_module_exact",
                    "profile_fsq_slot_accuracy", "distance_fsq_accuracy", "complete_discrete_exact")},
                "gt_parent": {key: metrics[split]["gt_parent_diagnostic"][key] for key in (
                    "pointer_accuracy", "profile_module_exact", "profile_fsq_slot_accuracy", "distance_fsq_accuracy")},
                "free_geometry": {key: value for key, value in metrics[split]["free_geometry"].items() if key != "per_task"},
                "gt_code_geometry": {key: value for key, value in metrics[split]["gt_code_flow_diagnostic"].items() if key != "per_task"},
                "distance_conditioned": distances(metrics[split]),
                "parameter_tolerance_0_5": parameter_matches(metrics[split], cache[split]),
                "actual_cad": {key: sum(bool(case[key]) for case in cad["records"] if case["split"] == split)
                               for key in ("compiled", "executed", "solid_valid", "success")}}
                for split in ("train", "val")}}
    output = RUN / "architecture_audit_v1"
    output.mkdir(exist_ok=False)
    atomic_json(output / "evidence.json", evidence)
    compact = {name: {"identity": item["identity"], "shared_designs": item["train_val_shared_design_ids"],
        "physical_domains": item["physical_domains"], "metrics": item["metrics"]} for name, item in evidence.items()}
    print(json.dumps(compact, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
