"""Build the signed-dataset config for exact Skeleton Transformer pretraining."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from cad_vla_flow.skeleton_pretrain_contract import (
    SKELETON_PRETRAIN_POLICY_SCHEMA,
)
from make_config_q256_transformer_base import (
    SKELETON_TRANSFORMER_BASE,
    atomic_json,
    inspect_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pointercad-brep-index", type=Path, required=True)
    parser.add_argument("--minimum-rows", type=int, default=3000)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-val-rows", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--minimum-steps", type=int, default=2000)
    parser.add_argument("--early-stopping-evaluations", type=int, default=12)
    parser.add_argument("--eval-every-steps", type=int, default=100)
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive = (
        args.batch_size,
        args.steps,
        args.eval_every_steps,
        args.save_every_steps,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("Skeleton training sizes and steps must be positive")
    if args.minimum_steps < 0 or args.minimum_steps > args.steps:
        raise ValueError("Skeleton minimum steps are invalid")
    if args.early_stopping_evaluations < 0 or args.warmup_steps < 0:
        raise ValueError("Skeleton patience/warmup values are invalid")
    if 0 < args.max_train_rows < args.batch_size:
        raise ValueError("max train rows cannot be smaller than batch size")

    dataset = inspect_dataset(
        args.dataset_root,
        minimum_rows=args.minimum_rows,
        required_sources=[],
    )
    pointercad_index = args.pointercad_brep_index.resolve()
    if not pointercad_index.is_file():
        raise FileNotFoundError(
            f"Pointer-CAD BRep index is missing: {pointercad_index}"
        )
    config = yaml.safe_load(
        args.base_config.resolve().read_text(encoding="utf-8")
    )
    model = config["model"]
    if dict(model.get("skeleton_flow") or {}) != SKELETON_TRANSFORMER_BASE:
        raise ValueError("base config is not the exact Skeleton Transformer-Base")
    config["project"].update(
        {
            "name": "cad_vla_q256_pointercad_faithful_skeleton_pretrain_r12",
            "training_policy": "pointercad_faithful_direct_skeleton_pretrain.v1",
            "architecture_variant": {
                "schema": "cad_vla_flow.q256_skeleton_pretrain_variant.v1",
                "profile_geometry_fsq_bins": 256,
                "distance_magnitude_fsq_bins": 256,
                "skeleton_flow": SKELETON_TRANSFORMER_BASE,
                "pretrain_scope": [
                    "surface_adapter",
                    "geometry_condition_encoder",
                    "pointer_brep_encoder",
                    "skeleton_flow",
                ],
                "frozen_backbone": "sonata",
                "skeleton_generation": "one_shot_no_ctmc",
                "pointer_candidate_encoder": "pointercad_uvnet_edge_gnn_v1",
                "pointer_supervision": "pointercad_multi_positive_bce_v1",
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
        }
    )
    config["training"].update(
        {
            "batch_size": int(args.batch_size),
            "max_train_steps": int(args.steps),
            "log_every_steps": 10,
            "eval_every_steps": int(args.eval_every_steps),
            "val_max_batches": 0,
            "save_every_steps": int(args.save_every_steps),
            "tensorboard": {"enabled": True, "required": False},
            "initial_checkpoint": None,
            "skeleton_pretrained_checkpoint": None,
            "skeleton_pretrain": {
                "schema": SKELETON_PRETRAIN_POLICY_SCHEMA,
                "steps": int(args.steps),
                "operation_weight": 1.0,
                "pointer_weight": 1.5,
                "topk_boundary": 8,
                "topk_margin": 0.05,
                "pointer_topk_weight": 0.15,
                "pair_topk_weight": 0.2,
                "minimum_steps": int(args.minimum_steps),
                "early_stopping_evaluations": int(
                    args.early_stopping_evaluations
                ),
                "source_balance_power": 0.75,
                "source_balance_max_weight": 8.0,
            },
        }
    )
    atomic_json(args.output.resolve(), config)
    print(
        json.dumps(
            {
                "status": "PASS",
                "config": args.output.resolve().as_posix(),
                "run_dir": args.run_dir.resolve().as_posix(),
                "dataset_root": dataset["root"].as_posix(),
                "admission_sha256": dataset["admission_sha256"],
                "rows": dataset["total_rows"],
                "split_rows": dataset["rows_by_split"],
                "selected_train_rows": args.max_train_rows or dataset["rows_by_split"]["train"],
                "selected_val_rows": args.max_val_rows or dataset["rows_by_split"]["val"],
                "pointercad_brep_index": pointercad_index.as_posix(),
                "steps": args.steps,
                "batch_size": args.batch_size,
                "approximate_train_epochs": (
                    args.steps
                    * args.batch_size
                    / (args.max_train_rows or dataset["rows_by_split"]["train"])
                ),
                "skeleton_flow": SKELETON_TRANSFORMER_BASE,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
