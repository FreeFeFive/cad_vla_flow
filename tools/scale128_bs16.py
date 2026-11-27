#!/usr/bin/env python3
"""BS16/LR0.0006 repeat of the fixed 112/16 experiment, with no model changes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from minimal_cad.data import configure_legacy, load_cache
configure_legacy()
from minimal_cad.io import atomic_json, digest, source_hashes
from tools.scale128_compare import RUN as BASELINE, case_records, clone_row, summarize

RUN = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real128_bs16_lr0p0006_20260919_v1"
CACHE = BASELINE / "cache128/cache.pt"


def read(path):
    return json.loads(path.read_text())


def prepare():
    if RUN.exists():
        raise FileExistsError(f"Refusing existing experiment: {RUN}")
    config = read(BASELINE / "train_v1/config.json")
    if digest(CACHE) != config["cache_sha256"]:
        raise ValueError("Baseline input cache changed")
    for name, expected in config["sources"].items():
        if name.startswith("minimal_cad/") or name == "tools/train.py":
            if digest(ROOT / name) != expected:
                raise ValueError(f"Baseline model/training implementation changed: {name}")
    cache = load_cache(CACHE, train_limit=112, val_limit=16)
    if len(cache["train"]) != 112 or len(cache["val"]) != 16 or cache["spec"] != config["spec"]:
        raise ValueError("112/16 baseline input contract differs")
    selection = read(BASELINE / "selection.json")
    for split in ("train", "val"):
        if [row["metadata"]["sample_id"] for row in cache[split]] != [
                row["sample_id"] for row in selection["rows"][split]]:
            raise ValueError("Sample identities or order changed")
    RUN.mkdir(parents=True, exist_ok=False)
    small = {key: cache[key] for key in ("schema", "spec", "initialization")}
    small.update(train=[clone_row(row) for row in cache["train"][:16]],
                 val=[clone_row(row) for row in cache["val"][:2]],
                 provenance={"scope": "BS16_smoke_only", "parent_cache_sha256": config["cache_sha256"]})
    (RUN / "cache_dry18").mkdir()
    with (RUN / "cache_dry18/cache.pt").open("xb") as stream:
        torch.save(small, stream)
    receipt = {"status": "PREPARED", "baseline": str(BASELINE), "cache": str(CACHE),
        "cache_sha256": config["cache_sha256"], "same_samples_and_targets": True,
        "train_count": 112, "val_count": 16, "batch_size": 16,
        "stage1_lr": 0.0006, "stage2_lr": 0.0006, "stage2_final_lr": 0.000006,
        "stage1_steps_budget": 10000, "stage2_steps_budget": 4000, "eval_every": 500,
        "seed": 20260917, "initialization": "from_scratch_same_seed_as_baseline",
        "model_and_trainer_sha256_match_baseline": True, "selection": selection,
        "sources": source_hashes(ROOT),
        "limitations": ["BS and LR change together; single seed; same 16 validation cases reused",
            "same update budgets and early stopping; sample exposures increase with batch size",
            "known GT/executor inconsistencies retained for this requested hyperparameter comparison",
            "parameter tolerance is not CAD surface-distance certification"]}
    atomic_json(RUN / "experiment.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "cache_sha256", "train_count", "val_count",
          "batch_size", "stage1_lr", "stage2_lr", "model_and_trainer_sha256_match_baseline")}), flush=True)


def report():
    receipt = read(RUN / "experiment.json")
    cache = load_cache(CACHE, train_limit=112, val_limit=16)
    cache_hash = digest(CACHE)
    if cache_hash != receipt["cache_sha256"]:
        raise ValueError("Experiment cache changed")
    results, groups, records, configs, statuses = {}, {}, [], {}, {}
    for label, root in (("bs8_lr0p0003", BASELINE), ("bs16_lr0p0006", RUN)):
        status, config = read(root / "train_v1/status.json"), read(root / "train_v1/config.json")
        training, cad = read(root / "train_v1/final_metrics.json"), read(root / "cad_v1/summary.json")
        if status["status"] != "COMPLETE" or cad["status"] != "COMPLETE" or len(cad["records"]) != 128:
            raise ValueError("Both training and all 128 CAD attempts must finish")
        if config["cache_sha256"] != cache_hash or config["spec"] != cache["spec"]:
            raise ValueError("Different input contracts")
        configs[label], statuses[label] = config, status
        results[label] = {"update_counts": training["update_counts"],
            "stage_gates_passed": training["stage_gates_passed"], "elapsed_seconds": training["elapsed_seconds"],
            "sample_exposures_per_train_case": {stage: steps * config["arguments"]["batch_size"] / 112
                for stage, steps in training["update_counts"].items()}}
        for split in ("train", "val"):
            indices = list(range(len(cache[split])))
            cases = case_records(training, cad, split, indices, cache[split],
                                 receipt["selection"]["source_indices"][split], label)
            group = summarize(cases)
            group["heads"] = {section: {key: training[split][section][key] for key in (
                "profile_bin_mae", "profile_fsq_slot_accuracy", "profile_codes_scalar_top8",
                "distance_bin_mae", "distance_fsq_accuracy", "distance_code_scalar_top8")}
                for section in ("free", "gt_parent_diagnostic")}
            groups[f"{label}_{split}"] = group
            records.extend(cases)
    old, new = configs["bs8_lr0p0003"], configs["bs16_lr0p0006"]
    changes = {key: {"before": old["arguments"][key], "after": new["arguments"][key]}
               for key in old["arguments"] if old["arguments"][key] != new["arguments"][key]}
    if set(changes) != {"run_dir", "batch_size", "stage1_lr", "stage2_lr"}:
        raise ValueError(f"Unexpected experiment changes: {changes}")
    if old["model_config"] != new["model_config"]:
        raise ValueError("Model configuration differs")
    output = RUN / "comparison_v1"
    output.mkdir(exist_ok=False)
    atomic_json(output / "summary.json", {"status": "COMPLETE", "groups": groups, "runs": results,
        "stages": statuses, "configuration_changes": changes, "limitations": receipt["limitations"],
        "input_sha256": {str(path): digest(path) for root in (RUN, BASELINE) for path in (
            root / "train_v1/final.pt", root / "train_v1/final_metrics.json", root / "cad_v1/summary.json")}})
    with (output / "cases.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ["# 128条 BS16 / LR0.0006 对照", "",
        "两个模型使用完全相同的train112/val16、观察、GT、架构和seed，从头训练。", "",
        "| 验证指标 | BS8 / LR0.0003 | BS16 / LR0.0006 |", "|---|---:|---:|"]
    a, b = groups["bs8_lr0p0003_val"], groups["bs16_lr0p0006_val"]
    for key, label in (("operation", "Operation"), ("pointer", "Pointer"), ("topology", "拓扑"),
        ("profile_codes_with_topology", "Profile离散整体"), ("distance_code", "Distance FSQ"),
        ("whole_action_discrete", "完整离散动作"), ("executed", "真实CAD执行"),
        ("solid_valid", "有效实体"), ("success", "严格CAD几何成功"),
        ("action_parameters_within_tolerance", "完整参数≤0.5 mm")):
        lines.append(f'| {label} | {a["counts"][key]}/16 | {b["counts"][key]}/16 |')
    for section, label in (("free", "自主推理"), ("gt_parent_diagnostic", "GT父级诊断")):
        for key in ("profile_bin_mae", "profile_fsq_slot_accuracy", "profile_codes_scalar_top8", "distance_bin_mae"):
            lines.append(f'| {label} {key} | {a["heads"][section][key]:.6f} | {b["heads"][section][key]:.6f} |')
    for key in a["errors"]:
        lines.append(f'| {key}（mm） | {a["errors"][key]:.6f} | {b["errors"][key]:.6f} |')
    lines += ["", "训练集（同一112条）：", "", "| 指标 | BS8 / LR0.0003 | BS16 / LR0.0006 |", "|---|---:|---:|"]
    a, b = groups["bs8_lr0p0003_train"], groups["bs16_lr0p0006_train"]
    for key in ("whole_action_discrete", "action_parameters_within_tolerance", "executed", "success"):
        lines.append(f'| {key} | {a["counts"][key]}/112 | {b["counts"][key]}/112 |')
    lines += ["", "运行状态、实际更新次数和每例参与更新次数：", "", "```json",
              json.dumps(results, indent=2, ensure_ascii=False), "```", "",
              "本次同时改变BS与学习率；保持更新预算会改变样本重复次数，不能单独归因于其中一个超参数。",
              "保留已知GT/执行语义问题用于同条件对照。参数误差为GT槽位对齐，不是曲面距离；GT诊断不是自主成绩。",
              "16条验证集及单seed不足以证明稳定泛化提升。逐例结果见cases.csv。"]
    (output / "RESULTS_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "groups": groups, "runs": results}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "report"))
    args = parser.parse_args()
    prepare() if args.phase == "prepare" else report()
