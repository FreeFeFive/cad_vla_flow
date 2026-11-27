#!/usr/bin/env python3
"""Prepare a fixed 112/16 subset and compare models on identical held-out cases."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from minimal_cad.data import load_cache
from minimal_cad.debug_report import bin_bounds
from minimal_cad.io import atomic_json, digest
from minimal_cad.model import MinimalCADModel, ModelConfig

PARENT = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real1000_20260917_v1"
RUN = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real128_20260919_v1"
SELECTION_SEED = 20260919


def read_json(path):
    return json.loads(Path(path).read_text())


def design(row):
    return row["source_dataset"], row["design_id"]


def choose_indices(manifests):
    """Selection uses identities and a fixed seed, never model outcomes."""
    rng = random.Random(SELECTION_SEED)
    train = sorted(rng.sample(range(len(manifests["train"])), 112))
    previously_used = {design(row) for row in manifests["val"][:32]}
    candidates = [i for i, row in enumerate(manifests["val"]) if design(row) not in previously_used]
    rng.shuffle(candidates)
    selected, seen = [], set()
    for index in candidates:
        key = design(manifests["val"][index])
        if key not in seen:
            selected.append(index)
            seen.add(key)
        if len(selected) == 16:
            break
    if len(selected) != 16:
        raise ValueError("Insufficient distinct validation designs outside historical frontend selection")
    val = sorted(selected)
    if {design(manifests["train"][i]) for i in train} & {design(manifests["val"][i]) for i in val}:
        raise ValueError("Train/validation design overlap")
    return {"train": train, "val": val}


def clone_row(row):
    # Clone only selected tensors; serialized subset must not retain big mmap storages.
    return {"metadata": dict(row["metadata"]), **{
        group: {key: value.clone() for key, value in row[group].items()}
        for group in ("features", "targets")}}


def distribution(values):
    tensor = torch.as_tensor(values, dtype=torch.float64)
    return {"count": tensor.numel(), "min": float(tensor.min()),
            "median": float(tensor.quantile(.5)), "p90": float(tensor.quantile(.9)),
            "max": float(tensor.max())}


def audit_rows(rows, model):
    profile_widths, distance_widths, scales = [], [], []
    for row in rows:
        target = {key: value.unsqueeze(0) for key, value in row["targets"].items()}
        scale = row["features"]["scale"].reshape(1)
        bounds = bin_bounds(model, target, target, scale)
        mask = target["profile_active_mask"].bool()
        profile_widths.extend((bounds["profile"]["high_mm"] - bounds["profile"]["low_mm"])[mask].tolist())
        distance_widths.extend((bounds["distance"]["high_mm"] - bounds["distance"]["low_mm"]).tolist())
        scales.append(float(scale[0]))
    return {"scale_mm": distribution(scales), "gt_profile_bin_width_mm": distribution(profile_widths),
            "gt_distance_bin_width_mm": distribution(distance_widths),
            "distance_codes_present": sorted({int(row["targets"]["distance_code"]) for row in rows}),
            "profile_codes_present": sorted({int(code) for row in rows for code in
                row["targets"]["profile_codes"][row["targets"]["profile_active_mask"].bool()].tolist()})}


def prepare():
    if RUN.exists():
        raise FileExistsError(f"Refusing existing experiment: {RUN}")
    manifests = {}
    for split in ("train", "val"):
        with (PARENT / "selection" / f"{split}.jsonl").open() as stream:
            manifests[split] = [json.loads(line) for line in stream]
    indices = choose_indices(manifests)
    source_path = PARENT / "cache1000/cache.pt"
    source = load_cache(source_path, train_limit=900, val_limit=100)
    expected = read_json(PARENT / "train_v1/config.json")
    if digest(source_path) != expected["cache_sha256"] or source["spec"] != expected["spec"]:
        raise ValueError("Original cache differs from the trained experiment")
    selected = {split: [clone_row(source[split][i]) for i in indices[split]] for split in indices}
    for split, rows in selected.items():
        for i, row in zip(indices[split], rows):
            if row["metadata"]["sample_id"] != manifests[split][i]["sample_id"] + "::one_edit_next":
                raise ValueError("Manifest/cache identity mismatch")
    selection = {"status": "COMPLETE", "seed": SELECTION_SEED,
        "source_run": str(PARENT), "source_cache_sha256": expected["cache_sha256"],
        "source_indices": indices, "train_count": 112, "val_count": 16,
        "selection_uses_predictions_or_metrics": False, "train_val_design_disjoint": True,
        "val_designs_previously_used_for_frontend_selection": 0,
        "rows": {split: [{"subset_row": j, "source_row": i,
            "sample_id": source[split][i]["metadata"]["sample_id"],
            "source_dataset": manifests[split][i]["source_dataset"],
            "design_id": manifests[split][i]["design_id"]} for j, i in enumerate(indices[split])]
            for split in indices},
        "source_counts": {split: dict(Counter(manifests[split][i]["source_dataset"] for i in indices[split]))
                          for split in indices},
        "scope": "same_real_part_task_and_architecture; fixed_update_budgets_and_original_early_stop_rules"}
    payload = {"schema": source["schema"], "spec": source["spec"],
               "initialization": source["initialization"], "provenance": selection, **selected}
    torch.set_num_threads(4)
    model = MinimalCADModel(ModelConfig(**expected["model_config"]),
                            source["spec"]["profile_contract"], source["spec"]["distance_contract"])
    audit = {split: audit_rows(selected[split], model) for split in indices}
    RUN.mkdir(parents=True, exist_ok=False)
    (RUN / "cache128").mkdir()
    with (RUN / "cache128/cache.pt").open("xb") as stream:
        torch.save(payload, stream)
    small = dict(payload, train=selected["train"][:2], val=selected["val"][:2],
                 provenance={"scope": "smoke_only", "train_count": 2, "val_count": 2,
                             "parent_selection": str(RUN / "selection.json")})
    (RUN / "cache_dry4").mkdir()
    with (RUN / "cache_dry4/cache.pt").open("xb") as stream:
        torch.save(small, stream)
    # Reload and compare every selected tensor, including features and targets.
    saved = load_cache(RUN / "cache128/cache.pt", train_limit=112, val_limit=16)
    checked = 0
    for split, rows in selected.items():
        for actual, wanted in zip(saved[split], rows):
            for group in ("features", "targets"):
                for key in wanted[group]:
                    torch.testing.assert_close(actual[group][key], wanted[group][key], rtol=0, atol=0)
                    checked += 1
    selection["verified_tensor_count"] = checked
    selection["subset_cache_sha256"] = digest(RUN / "cache128/cache.pt")
    atomic_json(RUN / "selection.json", selection)
    atomic_json(RUN / "data_audit.json", audit)
    print(json.dumps({"status": "COMPLETE", "source_counts": selection["source_counts"],
                      "verified_tensors": checked, "audit": audit}, ensure_ascii=False), flush=True)


def case_records(training, cad, split, indices, selected_rows, source_indices, method):
    lookup = {(case["split"], case["sample_id"]): case for case in cad["records"]}
    if len(lookup) != len(cad["records"]):
        raise ValueError("Duplicate CAD records")
    report = training[split]
    records = []
    for subset_row, (index, row) in enumerate(zip(indices, selected_rows)):
        sample_id = row["metadata"]["sample_id"]
        if report["predictions"][index]["sample_id"] != sample_id:
            raise ValueError("Comparison rows differ")
        execution = lookup[(split, sample_id)]
        diagnostic = report["gt_code_flow_diagnostic"]["per_task"][index]
        records.append({"method": method, "split": split, "row": subset_row,
            "source_row": source_indices[subset_row], "sample_id": sample_id,
            "profile_active_slots": int(row["targets"]["profile_active_mask"].sum()),
            **report["free"]["per_task"][index], **report["free_geometry"]["per_task"][index],
            **report["tolerance"]["per_task"][index],
            "gt_parent_profile_discrete": report["gt_parent_diagnostic"]["per_task"][index]["profile_codes_with_topology"],
            "gt_code_profile_mae_mm": diagnostic["profile_final_mae_mm"],
            "gt_code_distance_error_mm": diagnostic["distance_final_error_mm"],
            **{key: execution[key] for key in ("compiled", "executed", "solid_valid", "success",
                                               "executable_within_parameter_tolerance")}})
    return records


def summarize(records):
    flags = ("operation", "pointer", "topology", "profile_codes_with_topology", "distance_code",
        "whole_action_discrete", "profile_module_within_tolerance", "distance_module_within_tolerance",
        "action_parameters_within_tolerance", "compiled", "executed", "solid_valid", "success",
        "executable_within_parameter_tolerance", "gt_parent_profile_discrete")
    slots = sum(row["profile_active_slots"] for row in records)
    errors = {}
    for key in ("profile_coarse_mae_mm", "profile_final_mae_mm", "gt_code_profile_mae_mm"):
        errors[key] = sum(row[key] * row["profile_active_slots"] for row in records) / slots
    for key in ("distance_coarse_error_mm", "distance_final_error_mm", "gt_code_distance_error_mm"):
        errors[key] = sum(row[key] for row in records) / len(records)
    errors["profile_final_max_error_mm"] = max(row["profile_final_max_error_mm"] for row in records)
    errors["distance_final_max_error_mm"] = max(row["distance_final_error_mm"] for row in records)
    return {"tasks": len(records), "counts": {key: sum(bool(row[key]) for row in records) for key in flags},
            "errors": errors, "profile_error_aggregation": "GT_active_scalar_weighted_not_average_of_task_means"}


def report():
    selection = read_json(RUN / "selection.json")
    cache = load_cache(RUN / "cache128/cache.pt", train_limit=112, val_limit=16)
    new = read_json(RUN / "train_v1/final_metrics.json")
    old = read_json(PARENT / "train_v1/final_metrics.json")
    new_cad, old_cad = read_json(RUN / "cad_v1/summary.json"), read_json(PARENT / "cad_v1/summary.json")
    if new_cad["status"] != "COMPLETE" or len(new_cad["records"]) != 128:
        raise ValueError("All 128 new CAD attempts must finish before reporting")
    for root in (RUN, PARENT):
        if read_json(root / "train_v1/status.json")["status"] != "COMPLETE":
            raise ValueError("Training is incomplete")
    records, groups = [], {}
    for split in ("train", "val"):
        for method, training, cad, indices in (
            ("trained900", old, old_cad, selection["source_indices"][split]),
            ("trained112", new, new_cad, list(range(len(cache[split]))))):
            rows = case_records(training, cad, split, indices, cache[split], selection["source_indices"][split], method)
            groups[f"{method}_{split}"] = summarize(rows)
            records.extend(rows)
    output = RUN / "comparison_v1"
    output.mkdir(exist_ok=False)
    result = {"status": "COMPLETE", "groups": groups, "selection": selection,
        "new_stages": new["stages"], "old_stages": old["stages"],
        "new_updates": new["update_counts"], "old_updates": old["update_counts"],
        "new_elapsed_seconds": new["elapsed_seconds"], "new_gates_passed": new["stage_gates_passed"],
        "limitations": ["single seed and 16 held-out designs; not statistical proof of a data-size effect",
            "fixed update budgets/stopping rules; smaller data sees more epochs and different training-derived class weights",
            "all selected cases are within the old eligible-prefix single-profile/single-loop task",
            "Profile errors are GT-slot aligned, not surface distance; GT diagnostics are not autonomous results"],
        "input_sha256": {str(path): digest(path) for path in (
            RUN / "train_v1/final.pt", RUN / "train_v1/final_metrics.json", RUN / "cad_v1/summary.json",
            PARENT / "train_v1/final_metrics.json", PARENT / "cad_v1/summary.json")}}
    atomic_json(output / "summary.json", result)
    with (output / "cases.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    table = ["# 128 条真实数据对照实验", "", "新模型 train112/val16；旧模型 train900/val100。"
        "下表的两个模型评估在完全相同的 16 个验证案例上，均不属于历史 R20-C 选型零件。", "",
        "| 指标 | 旧模型（训练900） | 新模型（训练112） |", "|---|---:|---:|"]
    old_group, new_group = groups["trained900_val"], groups["trained112_val"]
    for key, label in (("operation", "Operation"), ("pointer", "Pointer（等价面）"),
        ("topology", "Topology"), ("profile_codes_with_topology", "Profile 离散整体"),
        ("distance_code", "Distance FSQ"), ("whole_action_discrete", "完整离散动作"),
        ("action_parameters_within_tolerance", "完整参数 ≤0.5 mm"), ("executed", "真实执行"),
        ("executable_within_parameter_tolerance", "执行且参数 ≤0.5 mm"), ("success", "旧严格 CAD 几何成功")):
        table.append(f'| {label} | {old_group["counts"][key]}/16 | {new_group["counts"][key]}/16 |')
    for key in old_group["errors"]:
        table.append(f'| {key} | {old_group["errors"][key]:.6f} | {new_group["errors"][key]:.6f} |')
    table += ["", "训练集对照（同一批112条，旧模型训练时也见过这些案例）：", "",
              "| 指标 | 旧模型 | 新模型 |", "|---|---:|---:|"]
    for key in ("whole_action_discrete", "action_parameters_within_tolerance", "executed", "success"):
        table.append(f'| {key} | {groups["trained900_train"]["counts"][key]}/112 | '
                     f'{groups["trained112_train"]["counts"][key]}/112 |')
    table += ["", f'新模型更新次数：{new["update_counts"]}；旧模型：{old["update_counts"]}。',
              f'新模型训练质量门槛：{new["stage_gates_passed"]}。', "", *result["limitations"], "",
              "单案例结果和匹配关系见 cases.csv；完整数据选择、误差分解与训练阶段状态见 summary.json。"]
    (output / "RESULTS_ZH.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "groups": groups}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "report"))
    args = parser.parse_args()
    prepare() if args.phase == "prepare" else report()
