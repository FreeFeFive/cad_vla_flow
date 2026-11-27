"""Build a signed-dataset config for the isolated Pointer-CAD all-Q64 experiment."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

from cad_vla_flow.canonical_dataset import validate_admission_contract
from cad_vla_flow.profile_fsq_quantizer_migration import (
    PROFILE_FSQ_MIGRATION_SCHEMA,
)
from cad_vla_flow.optimizer_policy import (
    PRETRAINED_NAME_POLICY,
    PRETRAINED_PARAMETER_GROUPS_SCHEMA,
)


SKELETON_TRANSFORMER_BASE = {
    "architecture": "transformer_base_direct",
    "model_dim": 512,
    "num_layers": 6,
    "num_heads": 8,
    "feedforward_dim": 2048,
    "dropout": 0.1,
    "initialization": "independent_xavier_v1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pointercad-brep-index", type=Path, required=True)
    parser.add_argument("--minimum-rows", type=int, default=3000)
    parser.add_argument("--require-source", action="append", default=[])
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-val-rows", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--joint-bootstrap-steps", type=int, default=1200)
    parser.add_argument("--profile-fsq-focus-steps", type=int, default=800)
    parser.add_argument("--profile-focus-steps", type=int, default=400)
    parser.add_argument("--joint-finetune-steps", type=int, default=2600)
    parser.add_argument("--eval-every-steps", type=int, default=100)
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--skeleton-learning-rate", type=float, default=3.0e-5)
    parser.add_argument("--skeleton-freeze-steps", type=int, default=300)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--student-update-interval", type=int, default=2)
    parser.add_argument("--skeleton-pretrained-checkpoint", type=Path)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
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


def source_name(row: dict[str, Any]) -> str:
    for key in ("source_dataset", "dataset_source", "dataset"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    provenance = row.get("source_provenance")
    if isinstance(provenance, dict):
        value = provenance.get("dataset")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unspecified"


def inspect_dataset(
    dataset_root: Path,
    *,
    minimum_rows: int,
    required_sources: list[str],
) -> dict[str, Any]:
    root = dataset_root.resolve()
    admission = root / "canonical_dataset_admission.json"
    paths = {
        split: root / f"{split}.canonical.jsonl"
        for split in ("train", "val", "test")
    }
    validate_admission_contract(
        admission, paths["train"], paths["val"], paths["test"]
    )
    admission_payload = json.loads(admission.read_text(encoding="utf-8"))
    rows_by_split: dict[str, int] = {}
    sources_by_split: dict[str, dict[str, int]] = {}
    all_sources: collections.Counter[str] = collections.Counter()
    for split, path in paths.items():
        count = 0
        sources: collections.Counter[str] = collections.Counter()
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"non-object row in {path}:{line_number}")
                count += 1
                sources[source_name(row)] += 1
        expected = ((admission_payload.get("manifests") or {}).get(split) or {}).get(
            "rows"
        )
        if count <= 0 or count != expected:
            raise ValueError(
                f"{split} rows differ from Admission: actual={count}, "
                f"expected={expected}"
            )
        rows_by_split[split] = count
        sources_by_split[split] = dict(sorted(sources.items()))
        all_sources.update(sources)
    total = sum(rows_by_split.values())
    if total < int(minimum_rows):
        raise ValueError(f"dataset rows={total}, minimum={minimum_rows}")
    missing = sorted(set(required_sources) - set(all_sources))
    if missing:
        raise ValueError(f"required source datasets are missing: {missing}")
    return {
        "root": root,
        "admission": admission,
        "paths": paths,
        "admission_sha256": file_sha256(admission),
        "rows_by_split": rows_by_split,
        "sources_by_split": sources_by_split,
        "sources": dict(sorted(all_sources.items())),
        "total_rows": total,
    }


def _positive(values: list[int], *, label: str) -> None:
    if any(int(value) <= 0 for value in values):
        raise ValueError(f"{label} values must be positive")


def main() -> None:
    args = parse_args()
    _positive(
        [
            args.batch_size,
            args.joint_bootstrap_steps,
            args.profile_fsq_focus_steps,
            args.profile_focus_steps,
            args.joint_finetune_steps,
            args.eval_every_steps,
            args.save_every_steps,
            args.student_update_interval,
        ],
        label="training",
    )
    if args.warmup_steps < 0:
        raise ValueError("warmup steps cannot be negative")
    if args.max_train_rows < 0 or args.max_val_rows < 0:
        raise ValueError("train/val row limits cannot be negative")
    if 0 < args.max_train_rows < args.batch_size:
        raise ValueError("max train rows cannot be smaller than batch size")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise ValueError("learning rate must be finite and positive")
    if (
        not math.isfinite(args.skeleton_learning_rate)
        or args.skeleton_learning_rate <= 0.0
        or args.skeleton_learning_rate > args.learning_rate
    ):
        raise ValueError(
            "Skeleton learning rate must be positive and no larger than base LR"
        )
    if args.skeleton_freeze_steps < 0:
        raise ValueError("Skeleton freeze steps cannot be negative")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0.0:
        raise ValueError("weight decay must be finite and nonnegative")

    dataset = inspect_dataset(
        args.dataset_root,
        minimum_rows=args.minimum_rows,
        required_sources=[str(value) for value in args.require_source],
    )
    pointercad_index = args.pointercad_brep_index.resolve()
    if not pointercad_index.is_file():
        raise FileNotFoundError(
            f"Pointer-CAD BRep index is missing: {pointercad_index}"
        )
    skeleton_checkpoint = args.skeleton_pretrained_checkpoint
    if skeleton_checkpoint is not None:
        skeleton_checkpoint = skeleton_checkpoint.resolve()
        if not skeleton_checkpoint.is_file():
            raise FileNotFoundError(
                f"Skeleton pretrained checkpoint is missing: {skeleton_checkpoint}"
            )
    config = yaml.safe_load(args.base_config.resolve().read_text(encoding="utf-8"))
    model = config["model"]
    if int(model["ordered_magnitude_fsq"]["bin_count"]) != 64:
        raise ValueError("ordered distance-magnitude FSQ must use 64 bins")
    if int(model["profile_flow"]["geometry_fsq"]["bin_count"]) != 64:
        raise ValueError("Profile Geometry FSQ must use 64 bins")
    if dict(model.get("skeleton_flow") or {}) != SKELETON_TRANSFORMER_BASE:
        raise ValueError("base config is not the exact Skeleton Transformer-Base")

    total_steps = sum(
        (
            args.joint_bootstrap_steps,
            args.profile_fsq_focus_steps,
            args.profile_focus_steps,
            args.joint_finetune_steps,
        )
    )
    config["project"].update(
        {
            "name": "cad_vla_all_fsq_q64_pointercad_faithful_r13",
            "training_policy": (
                "direct_skeleton_pretrained_all_q64_full_curriculum.v1"
            ),
            "architecture_variant": {
                "schema": "cad_vla_flow.pointercad_all_q64_variant.v1",
                "profile_geometry_fsq_bins": 64,
                "distance_magnitude_fsq_bins": 64,
                "skeleton_flow": SKELETON_TRANSFORMER_BASE,
                "initialization": (
                    "controlled_skeleton_pretrain_warm_start"
                    if skeleton_checkpoint is not None
                    else "fresh_heads_with_frozen_sonata_checkpoint"
                ),
                "skeleton_generation": "one_shot_no_ctmc",
                "pointer_candidate_encoder": "pointercad_uvnet_edge_gnn_v1",
                "pointer_supervision": "pointercad_multi_positive_bce_v1",
                "candidate_search": "geals_adaptive_lazy_beam_v1",
            },
        }
    )
    config["paths"]["run_dir"] = args.run_dir.resolve().as_posix()
    config["data"].update(
        {
            "train_manifest": dataset["paths"]["train"].as_posix(),
            "val_manifest": dataset["paths"]["val"].as_posix(),
            "test_manifest": dataset["paths"]["test"].as_posix(),
            "canonical_dataset_admission": dataset["admission"].as_posix(),
            "max_train_rows": int(args.max_train_rows),
            "max_val_rows": int(args.max_val_rows),
            "num_workers": 1,
            "pointercad_brep_index": pointercad_index.as_posix(),
            "pointercad_max_edges": 1000,
            "require_pointercad_brep": True,
            "require_pointer_brep_topology": False,
        }
    )
    config["optimizer"].update(
        {
            "lr": float(args.learning_rate),
            "weight_decay": float(args.weight_decay),
            "warmup_steps": int(args.warmup_steps),
            "pretrained_parameter_groups": {
                "schema": PRETRAINED_PARAMETER_GROUPS_SCHEMA,
                "enabled": skeleton_checkpoint is not None,
                "pretrained_name_policy": PRETRAINED_NAME_POLICY,
                "fresh_lr_scale": 1.0,
                "pretrained_lr_scale": (
                    float(args.skeleton_learning_rate)
                    / float(args.learning_rate)
                ),
                "pretrained_freeze_steps": int(args.skeleton_freeze_steps),
            },
        }
    )
    config["loss"]["distance_fsq_training"] = {
        "ordinal_loss_weight": 1.0,
        "class_balance_power": 0.5,
        "class_balance_max_weight": 6.0,
        "loss_weight": 2.0,
        "topk_boundary": 8,
        "topk_margin": 0.05,
        "topk_margin_weight": 0.1,
    }
    config["loss"]["geals_training"] = {
        "schema": "cad_vla_flow.geals_training.v1",
        "enabled": True,
        "topk_boundary": 8,
        "margin": 0.05,
        "pointer_topk_weight": 0.15,
        "pair_topk_weight": 0.2,
    }
    config["training"].update(
        {
            "batch_size": int(args.batch_size),
            "max_train_steps": total_steps,
            "log_every_steps": 1,
            "eval_every_steps": int(args.eval_every_steps),
            "val_max_batches": 0,
            "save_every_steps": int(args.save_every_steps),
            "tensorboard": {"enabled": True, "required": False},
            "initial_checkpoint": None,
            "skeleton_pretrained_checkpoint": (
                None
                if skeleton_checkpoint is None
                else skeleton_checkpoint.as_posix()
            ),
            "profile_curriculum": {
                "schema": "cad_vla_flow.profile_fsq_curriculum.v2",
                "joint_bootstrap_steps": int(args.joint_bootstrap_steps),
                "profile_fsq_focus_steps": int(args.profile_fsq_focus_steps),
                "profile_focus_steps": int(args.profile_focus_steps),
                "joint_finetune_steps": int(args.joint_finetune_steps),
                "joint_bootstrap_lr_scale": 1.0,
                "profile_fsq_focus_lr_scale": 0.5,
                "profile_focus_lr_scale": 0.5,
                "joint_finetune_lr_scale": 0.75,
                "restore_best_profile_before_joint": True,
                "restore_best_fsq_before_profile": True,
            },
            "profile_fsq_training": {
                "schema": "cad_vla_flow.profile_fsq_training.v1",
                "enabled": True,
                "ordinal_loss_weight": 1.0,
                "class_balance_power": 0.5,
                "class_balance_max_weight": 6.0,
                "source_balance_enabled": True,
                "source_balance_power": 0.75,
                "source_balance_max_weight": 8.0,
                "focus_geometry_fsq_weight": 4.0,
                "profile_geometry_fsq_weight": 2.0,
                "joint_geometry_fsq_weight": 2.0,
                "topk_boundary": 8,
                "topk_margin": 0.05,
                "topk_margin_weight": 0.1,
            },
            "profile_fsq_quantizer_migration": {
                "schema": PROFILE_FSQ_MIGRATION_SCHEMA,
                "enabled": False,
                "source_bin_count": 64,
                "target_bin_count": 64,
                "policy": "none",
            },
            "exposure_robustness": {
                "schema": "cad_vla_flow.exposure_robustness.v1",
                "enabled": True,
                "start_step": int(args.joint_bootstrap_steps)
                + int(args.profile_fsq_focus_steps),
                "ramp_steps": max(
                    int(args.profile_focus_steps),
                    min(800, int(args.joint_finetune_steps)),
                ),
                "student_update_interval": int(args.student_update_interval),
                "max_skeleton_student_probability": 0.3,
                "max_profile_student_probability": 0.2,
                "max_parameter_parent_probability": 0.25,
                "max_categorical_corruption_probability": 0.06,
                "max_context_noise_std": 0.02,
                "verifier_ranking_weight": 0.25,
                "verifier_ranking_margin": 0.02,
                "student_sampling": {
                    "skeleton_steps": 1,
                    "profile_topology_steps": 4,
                    "profile_geometry_fsq_steps": 6,
                    "profile_geometry_residual_steps": 4,
                    "parameter_steps": 6,
                    "distance_steps": 4,
                    "temperature": 0.8,
                },
            },
            "dagger_replay": {"enabled": False},
        }
    )
    config.setdefault("inference", {}).update(
        {
            "candidate_count": 16,
            "execute_top_k": 8,
            "geals": {
                "schema": "cad_vla_flow.geals_search.v1",
                "enabled": True,
                "adaptive_k_choices": [1, 4, 8, 12],
                "entropy_thresholds": [0.18, 0.42, 0.68],
                "skeleton_max_k": 12,
                "skeleton_beam_width": 8,
                "profile_samples_per_skeleton": 12,
                "profile_fsq_max_k": 12,
                "parameter_samples_per_profile": 4,
                "distance_residual_samples": 2,
                "global_neural_beam_width": 32,
                "execute_budget": 8,
                "skeleton_effect_distance_threshold": 0.025,
                "full_effect_distance_threshold": 0.015,
                "minimum_diverse_candidates": 4,
                "effect_score_weight": 5.0,
            },
            "structured_search": {
                "enabled": False,
                "skeleton_beam_width": 8,
                "descendants_per_skeleton": 2,
                "profile_fsq_topk": True,
                "profile_fsq_beam_width": 4,
            },
        }
    )

    output = args.output.resolve()
    atomic_json(output, config)
    admitted_train_rows = int(dataset["rows_by_split"]["train"])
    effective_train_rows = (
        min(admitted_train_rows, int(args.max_train_rows))
        if int(args.max_train_rows) > 0
        else admitted_train_rows
    )
    admitted_val_rows = int(dataset["rows_by_split"]["val"])
    effective_val_rows = (
        min(admitted_val_rows, int(args.max_val_rows))
        if int(args.max_val_rows) > 0
        else admitted_val_rows
    )
    summary = {
        "status": "PASS",
        "config": output.as_posix(),
        "run_dir": args.run_dir.resolve().as_posix(),
        "dataset_root": dataset["root"].as_posix(),
        "admission_sha256": dataset["admission_sha256"],
        "rows": dataset["total_rows"],
        "split_rows": dataset["rows_by_split"],
        "effective_rows": {
            "train": effective_train_rows,
            "val": effective_val_rows,
        },
        "source_distribution": dataset["sources"],
        "source_distribution_by_split": dataset["sources_by_split"],
        "architecture": config["project"]["architecture_variant"],
        "optimizer": config["optimizer"],
        "steps": {
            "joint_bootstrap": int(args.joint_bootstrap_steps),
            "profile_fsq_focus": int(args.profile_fsq_focus_steps),
            "profile_focus": int(args.profile_focus_steps),
            "joint_finetune": int(args.joint_finetune_steps),
            "total": total_steps,
        },
        "approximate_train_epochs": (
            total_steps * int(args.batch_size) / effective_train_rows
        ),
        "scientific_scale_ready": effective_train_rows >= 100_000,
        "resource_policy": {
            "data_workers": 1,
            "nice": 10,
            "ionice": "class2/n7",
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
