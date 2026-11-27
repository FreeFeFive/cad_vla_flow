#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from cad_vla_flow.self_recovery import normalise_self_recovery
from validate_recall_set_r9 import validate as validate_recall_set


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config root must be a mapping")
    return value


def validate(config: dict[str, Any]) -> dict[str, Any]:
    recall_audit = validate_recall_set(config)
    project = config.get("project") or {}
    if project.get("name") != "cad_vla_flow_self_recovery_r11_smoke128":
        raise ValueError("config is not the R11 smoke variant")
    recovery = normalise_self_recovery(
        (config.get("loss") or {}).get("self_recovery")
    )
    if not recovery.get("enabled", False):
        raise ValueError("R11 self-recovery training is disabled")
    for key in (
        "max_self_path_weight",
        "profile_anti_drift_weight",
        "distance_anti_drift_weight",
        "recovery_head_weight",
    ):
        if float(recovery.get(key, 0.0)) <= 0.0:
            raise ValueError(f"R11 {key} must be enabled")
    if not bool(recovery.get("require_equivalent_skeleton", False)):
        raise ValueError("R11 semantic parent gate is disabled")
    return {
        "status": "PASS",
        "schema": "cad_vla_flow.self_recovery_r11_preflight.v1",
        "warm_start_checkpoint": recall_audit["warm_start_checkpoint"],
        "train_rows": recall_audit["train_rows"],
        "val_rows": recall_audit["val_rows"],
        "steps": recall_audit["steps"],
        "batch_size": recall_audit["batch_size"],
        "self_recovery": recovery,
        "inference_candidates": recall_audit["inference_candidates"],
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
