#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a warm-started R11 self-recovery smoke config."
    )
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--warm-start-checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-train-rows", type=int, default=128)
    parser.add_argument("--max-val-rows", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2.0e-5)
    return parser.parse_args()


def load_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("source config root must be a mapping")
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_config(
    source: dict[str, Any],
    *,
    warm_start_checkpoint: Path,
    run_dir: Path,
    max_train_rows: int,
    max_val_rows: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, Any]:
    if max_train_rows < batch_size or max_val_rows <= 0 or batch_size <= 0:
        raise ValueError("R11 smoke row/batch counts are invalid")
    if learning_rate <= 0.0:
        raise ValueError("R11 smoke learning rate must be positive")
    checkpoint = warm_start_checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    config = copy.deepcopy(source)
    project = config.setdefault("project", {})
    project.update({
        "name": "cad_vla_flow_self_recovery_r11_smoke128",
        "training_policy": "clean_anchored_self_recovery_smoke.v1",
    })
    variant = project.setdefault("architecture_variant", {})
    variant.update({
        "candidate_training": "set_coverage_plus_residual_best_of_k_v1",
        "candidate_diversity": "tolerance_set_logit_gap_and_residual_spacing_v1",
        "warm_start": "full_r9_model_weights_optimizer_reset",
        "freecad_training_role": "offline_labels_only_non_differentiable",
        "exposure_training": "clean_plus_semantically_gated_self_path_v1",
        "flow_recovery": "self_predicted_drift_to_gt_endpoint_v1",
        "branch_recovery": "four_level_earliest_causal_backtrack_v1",
    })
    config.setdefault("paths", {})["run_dir"] = run_dir.resolve().as_posix()
    data = config.setdefault("data", {})
    data.update({
        "max_train_rows": int(max_train_rows),
        "max_val_rows": int(max_val_rows),
        "num_workers": 1,
    })

    training = config.setdefault("training", {})
    training.update({
        "batch_size": int(batch_size),
        "max_train_steps": 400,
        "log_every_steps": 1,
        "eval_every_steps": 40,
        "save_every_steps": 80,
        "initial_checkpoint": None,
        "skeleton_pretrained_checkpoint": None,
        "model_warm_start_checkpoint": checkpoint.as_posix(),
        "profile_curriculum": {
            "schema": "cad_vla_flow.profile_fsq_curriculum.v2",
            "joint_bootstrap_steps": 40,
            "profile_fsq_focus_steps": 80,
            "profile_focus_steps": 80,
            "joint_finetune_steps": 200,
            "joint_bootstrap_lr_scale": 1.0,
            "profile_fsq_focus_lr_scale": 0.75,
            "profile_focus_lr_scale": 0.75,
            "joint_finetune_lr_scale": 0.5,
            "restore_best_profile_before_joint": True,
            "restore_best_fsq_before_profile": True,
        },
        "profile_fsq_training": {
            **dict(training.get("profile_fsq_training") or {}),
            "schema": "cad_vla_flow.profile_fsq_training.v1",
            "enabled": True,
            "tolerance_bins": 2,
            "tolerance_nll_weight": 0.25,
            "tolerance_boundary_weight": 0.10,
            "diversity_weight": 0.05,
            "diversity_candidates": 3,
            "diversity_max_logit_gap": 1.5,
        },
        "exposure_robustness": {
            **dict(training.get("exposure_robustness") or {}),
            "schema": "cad_vla_flow.exposure_robustness.v1",
            "enabled": True,
            "start_step": 120,
            "ramp_steps": 200,
            "student_update_interval": 2,
            "max_skeleton_student_probability": 0.30,
            "max_profile_student_probability": 0.20,
            "max_parameter_parent_probability": 0.25,
            "max_categorical_corruption_probability": 0.06,
            "max_context_noise_std": 0.02,
            "verifier_ranking_weight": 0.35,
            "verifier_ranking_margin": 0.02,
        },
        "dagger_replay": {"enabled": False},
        "best_validation_metric": {
            "val/loss_skeleton_action": 1.0,
            "val/loss_parameter": 1.0,
            "val/loss_distance_endpoint": 1.0,
            "val/loss_profile_topology": 1.0,
            "val/loss_profile_geometry_fsq_code": 1.0,
            "val/loss_profile_geometry_fsq_tolerance_set_nll": 0.5,
            "val/loss_profile_geometry_clean_endpoint": 1.0,
            "val/loss_profile_geometry_rollout_endpoint": 1.0,
            "val/loss_profile_geometry_residual_best_of_k": 2.0,
            "val/loss_distance_residual_best_of_k": 2.0,
            "val/parameter_distance_fsq_tolerance_set_nll": 0.5,
        },
    })

    optimizer = config.setdefault("optimizer", {})
    optimizer.update({
        "lr": float(learning_rate),
        "weight_decay": 0.02,
        "warmup_steps": 20,
        "pretrained_parameter_groups": {
            "schema": "cad_vla_flow.pretrained_parameter_groups.v1",
            "enabled": False,
            "pretrained_name_policy": "direct_skeleton_pretrain_whitelist",
            "fresh_lr_scale": 1.0,
            "pretrained_lr_scale": 1.0,
            "pretrained_freeze_steps": 0,
        },
    })

    loss = config.setdefault("loss", {})
    distance_fsq = dict(loss.get("distance_fsq_training") or {})
    distance_fsq.update({
        "tolerance_bins": 2,
        "tolerance_nll_weight": 0.25,
        "tolerance_boundary_weight": 0.10,
        "diversity_weight": 0.05,
        "diversity_candidates": 3,
        "diversity_max_logit_gap": 1.5,
    })
    loss["distance_fsq_training"] = distance_fsq
    loss["recall_set_training"] = {
        "schema": "cad_vla_flow.recall_set_training.v1",
        "enabled": True,
        "update_interval": 2,
        "profile_residual_branches": 3,
        "distance_residual_branches": 3,
        "residual_rollout_steps": 4,
        "best_of_k_temperature": 0.10,
        "profile_best_of_k_weight": 0.15,
        "distance_best_of_k_weight": 0.15,
        "residual_diversity_weight": 0.02,
        "residual_diversity_margin": 0.04,
        "equivalent_pointer_diversity_weight": 0.05,
        "equivalent_pointer_max_logit_gap": 1.5,
    }
    loss["self_recovery"] = {
        "schema": "cad_vla_flow.self_recovery.v1",
        "enabled": True,
        "update_interval": 2,
        "max_self_path_weight": 0.35,
        "profile_anti_drift_weight": 0.12,
        "distance_anti_drift_weight": 0.12,
        "anti_drift_step_fraction": 0.20,
        "recovery_head_weight": 0.25,
        "require_equivalent_skeleton": True,
    }
    geals_training = dict(loss.get("geals_training") or {})
    geals_training.update({
        "schema": "cad_vla_flow.geals_training.v1",
        "enabled": True,
        "topk_boundary": 12,
        "margin": 0.05,
        "pointer_topk_weight": 0.20,
        "pair_topk_weight": 0.25,
    })
    loss["geals_training"] = geals_training

    inference = config.setdefault("inference", {})
    inference.update({"candidate_count": 36, "execute_top_k": 36})
    geals = inference.setdefault("geals", {})
    geals.update({
        "schema": "cad_vla_flow.geals_search.v1",
        "enabled": True,
        "recall_first": True,
        "hard_skeleton_effect_pruning": False,
        "hard_full_effect_pruning": False,
        "minimum_skeleton_k": 12,
        "skeleton_max_k": 12,
        "global_neural_beam_width": 36,
        "execute_budget": 36,
        "coverage_k_values": [1, 4, 8, 12, 32, 36],
    })
    return config


def main() -> None:
    args = parse_args()
    config = build_config(
        load_mapping(args.source_config.resolve()),
        warm_start_checkpoint=args.warm_start_checkpoint,
        run_dir=args.run_dir,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    atomic_json(args.output.resolve(), config)
    print(json.dumps({
        "status": "PASS",
        "schema": "cad_vla_flow.self_recovery_r11_smoke_config.v1",
        "config": args.output.resolve().as_posix(),
        "run_dir": args.run_dir.resolve().as_posix(),
        "warm_start_checkpoint": args.warm_start_checkpoint.resolve().as_posix(),
        "train_rows": args.max_train_rows,
        "val_rows": args.max_val_rows,
        "steps": 400,
        "batch_size": args.batch_size,
        "optimizer_reset": True,
        "training_step_reset": True,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
