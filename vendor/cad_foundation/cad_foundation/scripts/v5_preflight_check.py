#!/usr/bin/env python3
"""Cheap server-side checks before launching an expensive V5 run."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cad_foundation.training.train_inverse_dynamics_head import load_config  # noqa: E402


FORBIDDEN_LEARNED_PATHS = (
    ROOT / "src/cad_foundation/models",
    ROOT / "src/cad_foundation/training/train_inverse_dynamics_head.py",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)

    errors: list[str] = []
    curriculum = config.get("curriculum") or {}
    if str(curriculum.get("unit", "")).lower() != "optimizer_step":
        errors.append("curriculum.unit must be optimizer_step")
    stages = curriculum.get("stages") or []
    if not stages:
        errors.append("curriculum.stages is empty")
    max_steps = int((config.get("training") or {}).get("max_train_steps", 0))
    for stage in stages:
        bounds = stage.get("steps") or []
        if len(bounds) != 2:
            errors.append(f"stage {stage.get('name')} does not have two step bounds")
            continue
        if bounds[0] is not None and int(bounds[0]) >= max_steps:
            errors.append(f"stage {stage.get('name')} starts after max_train_steps")

    model_cfg = config.get("model") or {}
    data_cfg = config.get("data") or {}
    if bool(model_cfg.get("use_metadata", False)):
        errors.append("V5 autonomous config must keep model.use_metadata=false")
    if str(data_cfg.get("metadata_profile", "")) == "legacy_oracle":
        errors.append("legacy_oracle metadata is forbidden for the default autonomous run")

    loss_cfg = config.get("losses") or {}
    if float((loss_cfg.get("heads") or {}).get("action_type", 1.0)) != 0.0:
        errors.append("action_type singleton head must have zero weight for the current manifest")

    for path in FORBIDDEN_LEARNED_PATHS:
        files = [path] if path.is_file() else sorted(path.rglob("*.py"))
        for file_path in files:
            text = file_path.read_text(encoding="utf-8")
            # Documentation may mention the name; executable calls are forbidden.
            if "torch.nan_to_num(" in text:
                errors.append(f"learned path still calls torch.nan_to_num: {file_path.relative_to(ROOT)}")

    if errors:
        print("V5 preflight failed:")
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(2)

    print("V5 preflight passed")
    print(f"  config: {config_path}")
    print(f"  max_train_steps: {max_steps}")
    print("  stages:")
    for stage in stages:
        print(f"    - {stage.get('name')}: {stage.get('steps')}")
    print(f"  metadata_profile: {data_cfg.get('metadata_profile')}")
    print(f"  use_metadata: {model_cfg.get('use_metadata')}")


if __name__ == "__main__":
    main()
