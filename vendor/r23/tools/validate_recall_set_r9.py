#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from cad_vla_flow.profile_fsq_training import normalise_profile_fsq_training
from cad_vla_flow.recall_set_training import normalise_recall_set_training


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config root must be a mapping")
    return value


def validate(config: dict[str, Any]) -> dict[str, Any]:
    training = config.get("training") or {}
    loss = config.get("loss") or {}
    inference = config.get("inference") or {}
    geals = inference.get("geals") or {}
    warm_start = training.get("model_warm_start_checkpoint")
    if not isinstance(warm_start, str) or not Path(warm_start).is_file():
        raise FileNotFoundError(f"R9 model warm-start is missing: {warm_start}")
    if training.get("initial_checkpoint") is not None:
        raise ValueError("R9 cannot use legacy initial_checkpoint")
    if training.get("skeleton_pretrained_checkpoint") is not None:
        raise ValueError("R9 cannot combine model and Skeleton warm-starts")
    if int(training.get("max_train_steps", 0)) != 400:
        raise ValueError("R9 smoke must use exactly 400 steps")
    if int(training.get("batch_size", 0)) != 8:
        raise ValueError("R9 smoke must use batch size 8")
    data = config.get("data") or {}
    if int(data.get("max_train_rows", 0)) != 128:
        raise ValueError("R9 smoke must use 128 training rows")
    if int(data.get("max_val_rows", 0)) != 32:
        raise ValueError("R9 smoke must use 32 validation rows")

    recall = normalise_recall_set_training(loss.get("recall_set_training"))
    if not recall["enabled"]:
        raise ValueError("R9 recall-set training is disabled")
    profile = normalise_profile_fsq_training(training)
    distance = loss.get("distance_fsq_training") or {}
    for label, value in (("Profile", profile), ("distance", distance)):
        if int(value.get("tolerance_bins", 0)) != 2:
            raise ValueError(f"{label} FSQ tolerance must be +/-2 bins")
        if float(value.get("diversity_weight", 0.0)) <= 0.0:
            raise ValueError(f"{label} FSQ diversity objective is disabled")
    if not bool(geals.get("recall_first", False)):
        raise ValueError("R9 inference is not recall-first")
    if bool(geals.get("hard_skeleton_effect_pruning", True)):
        raise ValueError("R9 Skeleton learned hard pruning is enabled")
    if bool(geals.get("hard_full_effect_pruning", True)):
        raise ValueError("R9 full-effect learned hard pruning is enabled")
    if int(geals.get("minimum_skeleton_k", 0)) != 12:
        raise ValueError("R9 minimum Skeleton K must be 12")
    if int(geals.get("global_neural_beam_width", 0)) != 36:
        raise ValueError("R9 neural candidate budget must be 36")
    if int(geals.get("execute_budget", 0)) != 36:
        raise ValueError("R9 FreeCAD execution budget must be 36")
    return {
        "status": "PASS",
        "schema": "cad_vla_flow.recall_set_r9_preflight.v1",
        "warm_start_checkpoint": warm_start,
        "train_rows": 128,
        "val_rows": 32,
        "steps": 400,
        "batch_size": 8,
        "recall_set_training": recall,
        "profile_fsq_tolerance_bins": profile["tolerance_bins"],
        "distance_fsq_tolerance_bins": int(distance["tolerance_bins"]),
        "inference_candidates": 36,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(
        validate(load_config(args.config.resolve())),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ))


if __name__ == "__main__":
    main()
