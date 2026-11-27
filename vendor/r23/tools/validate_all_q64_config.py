"""Fail-closed preflight for the isolated Pointer-CAD all-Q64 config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from cad_vla_flow.profile_fsq_quantizer_migration import (
    normalise_profile_fsq_migration,
)
from cad_vla_flow.optimizer_policy import (
    normalise_pretrained_parameter_groups,
)


EXPECTED_SKELETON = {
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
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("config root must be a mapping")
    return value


def validate(config: dict[str, Any]) -> dict[str, Any]:
    model = config.get("model") or {}
    profile = model.get("profile_flow") or {}
    profile_fsq = profile.get("geometry_fsq") or {}
    distance_fsq = model.get("ordered_magnitude_fsq") or {}
    skeleton = model.get("skeleton_flow") or {}
    pointer_brep = model.get("pointer_brep_encoder") or {}
    if int(profile_fsq.get("bin_count", 0)) != 64:
        raise ValueError("Profile Geometry FSQ is not Q64")
    if int(distance_fsq.get("bin_count", 0)) != 64:
        raise ValueError("distance magnitude FSQ is not Q64")
    if dict(skeleton) != EXPECTED_SKELETON:
        raise ValueError("Skeleton Flow is not the exact Transformer-Base contract")
    if int((config.get("inference") or {}).get("action_flow_steps", 0)) != 1:
        raise ValueError("Direct Skeleton inference must use exactly one pass")
    if not bool(pointer_brep.get("enabled", False)):
        raise ValueError("pointer BRep graph encoder is disabled")
    if pointer_brep.get("architecture") != "pointercad_uvnet_edge_gnn_v1":
        raise ValueError("Pointer-CAD candidate encoder architecture differs")
    if pointer_brep.get("loss") != "pointercad_multi_positive_bce":
        raise ValueError("Pointer-CAD pointer objective differs")
    pointercad_value = str(
        (config.get("data") or {}).get("pointercad_brep_index") or ""
    )
    if not pointercad_value:
        raise ValueError("Pointer-CAD BRep index is not configured")
    pointercad_index = Path(pointercad_value)
    if "${" not in pointercad_value and not pointercad_index.is_file():
        raise FileNotFoundError("Pointer-CAD BRep index is missing")
    training = config.get("training") or {}
    if training.get("initial_checkpoint") is not None:
        raise ValueError("All-Q64 R13 must start without a legacy full checkpoint")
    skeleton_checkpoint = training.get("skeleton_pretrained_checkpoint")
    if skeleton_checkpoint is not None:
        if not isinstance(skeleton_checkpoint, str) or not skeleton_checkpoint:
            raise ValueError("Skeleton pretrained checkpoint path is invalid")
        if not Path(skeleton_checkpoint).is_file():
            raise FileNotFoundError(
                f"Skeleton pretrained checkpoint is missing: {skeleton_checkpoint}"
            )
    optimizer_groups = normalise_pretrained_parameter_groups(
        config.get("optimizer") or {}
    )
    if skeleton_checkpoint is not None and not optimizer_groups["enabled"]:
        raise ValueError("Skeleton warm-start requires pretrained optimizer groups")
    if skeleton_checkpoint is None and optimizer_groups["enabled"]:
        raise ValueError("pretrained optimizer groups require Skeleton warm-start")
    migration = normalise_profile_fsq_migration(training)
    if migration.get("enabled") is not False:
        raise ValueError("All-Q64 R13 must disable FSQ migration")
    if int(migration.get("source_bin_count", 0)) != 64:
        raise ValueError("All-Q64 R13 migration source contract must be Q64")
    if int(migration.get("target_bin_count", 0)) != 64:
        raise ValueError("All-Q64 R13 migration target contract must be Q64")
    distance_training = (config.get("loss") or {}).get("distance_fsq_training")
    if not isinstance(distance_training, dict):
        raise ValueError("distance FSQ ordered/class-balanced objective is missing")
    for key in (
        "ordinal_loss_weight",
        "class_balance_power",
        "class_balance_max_weight",
        "loss_weight",
    ):
        if key not in distance_training:
            raise ValueError(f"distance FSQ objective is missing {key}")
    architecture = ((config.get("project") or {}).get("architecture_variant"))
    if not isinstance(architecture, dict):
        raise ValueError("project architecture variant binding is missing")
    return {
        "status": "PASS",
        "schema": "cad_vla_flow.pointercad_all_q64_preflight.v1",
        "profile_geometry_fsq_bins": 64,
        "distance_magnitude_fsq_bins": 64,
        "skeleton_flow": EXPECTED_SKELETON,
        "skeleton_generation": "one_shot_no_ctmc",
        "initial_checkpoint": None,
        "skeleton_pretrained_checkpoint": skeleton_checkpoint,
        "training_steps": int(training.get("max_train_steps", 0)),
        "batch_size": int(training.get("batch_size", 0)),
        "optimizer": config.get("optimizer"),
        "optimizer_parameter_groups": optimizer_groups,
        "distance_fsq_training": distance_training,
        "pointer_brep_encoder": pointer_brep,
        "pointercad_brep_index": pointercad_index.as_posix(),
    }


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            validate(load_config(args.config.resolve())),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
