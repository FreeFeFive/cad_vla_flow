"""Fail-closed validation for the standalone Skeleton pretraining config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from cad_vla_flow.skeleton_pretrain_contract import (
    SKELETON_PRETRAIN_POLICY_SCHEMA,
)
from make_config_q256_transformer_base import SKELETON_TRANSFORMER_BASE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    model = config.get("model") or {}
    training = config.get("training") or {}
    policy = training.get("skeleton_pretrain") or {}
    data = config.get("data") or {}
    pointer_brep = model.get("pointer_brep_encoder") or {}
    if dict(model.get("skeleton_flow") or {}) != SKELETON_TRANSFORMER_BASE:
        raise ValueError("Skeleton architecture contract differs")
    if int((config.get("inference") or {}).get("action_flow_steps", 0)) != 1:
        raise ValueError("Direct Skeleton inference must be one-shot")
    if int((model.get("ordered_magnitude_fsq") or {}).get("bin_count", 0)) != 256:
        raise ValueError("distance FSQ must remain Q256")
    if int(((model.get("profile_flow") or {}).get("geometry_fsq") or {}).get("bin_count", 0)) != 256:
        raise ValueError("Profile FSQ must remain Q256")
    if policy.get("schema") != SKELETON_PRETRAIN_POLICY_SCHEMA:
        raise ValueError("Skeleton pretraining policy schema differs")
    if training.get("initial_checkpoint") is not None:
        raise ValueError("standalone Skeleton pretraining must start fresh")
    if training.get("skeleton_pretrained_checkpoint") is not None:
        raise ValueError("standalone Skeleton pretraining cannot warm-start itself")
    if not bool(pointer_brep.get("enabled", False)):
        raise ValueError("pointer BRep graph encoder is disabled")
    if pointer_brep.get("architecture") != "pointercad_uvnet_edge_gnn_v1":
        raise ValueError("Pointer-CAD candidate encoder architecture differs")
    if pointer_brep.get("loss") != "pointercad_multi_positive_bce":
        raise ValueError("Pointer-CAD pointer loss differs")
    pointercad_index = Path(str(data.get("pointercad_brep_index") or ""))
    if not pointercad_index.is_file():
        raise FileNotFoundError("Pointer-CAD BRep index is missing")
    if not bool(data.get("require_pointercad_brep", False)):
        raise ValueError("Pointer-CAD BRep cache is not fail-closed")
    print(
        json.dumps(
            {
                "status": "PASS",
                "schema": "cad_vla_flow.direct_skeleton_pretrain_preflight.v1",
                "skeleton_flow": SKELETON_TRANSFORMER_BASE,
                "policy": policy,
                "batch_size": training.get("batch_size"),
                "optimizer": config.get("optimizer"),
                "pointer_brep_encoder": pointer_brep,
                "pointercad_brep_index": pointercad_index.as_posix(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
