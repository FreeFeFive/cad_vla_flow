"""Validate a Skeleton pretrain checkpoint before full curriculum launch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from cad_foundation.training.train_cad_vla import load_config, resolve_path
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

from cad_vla_flow.action_contract import ActionSpace
from cad_vla_flow.parameter_contract import Direction

from cad_vla_flow.skeleton_pretrain_contract import (
    SKELETON_PRETRAIN_CHECKPOINT_SCHEMA,
    assert_skeleton_warm_start_action_space,
    assert_skeleton_warm_start_model_config,
)


EXPECTED_FULL_ADMISSION_SHA256 = (
    "8b4de1f519574b4a281023abc1c6a41788834b18ffcdc26a308603e16594f32d"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    checkpoint_path = args.checkpoint.resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("schema") != SKELETON_PRETRAIN_CHECKPOINT_SCHEMA:
        raise ValueError("Skeleton checkpoint schema differs")
    quantizer_transitions = assert_skeleton_warm_start_model_config(
        payload.get("model_config") or {}, config.get("model") or {}
    )
    vocab = FusionPointDeltaVocabulary.load(
        resolve_path(config["paths"]["vocab"], config_path)
    )
    target_action_space = ActionSpace(
        operation_count=len(vocab.operations),
        max_entities=int(config["data"].get("max_entities", 64)),
        extent_count=len(vocab.extent_types),
        direction_count=len(Direction),
        parameter_codebook_size=int(
            config["model"]["ordered_magnitude_fsq"]["bin_count"]
        ),
    )
    action_space_transitions = assert_skeleton_warm_start_action_space(
        payload.get("action_space") or {}, target_action_space.__dict__
    )
    if action_space_transitions["parameter_codebook_size"] != (
        quantizer_transitions["ordered_magnitude_fsq.bin_count"]
    ):
        raise ValueError(
            "Skeleton ActionSpace transition differs from the "
            "ordered-magnitude FSQ model transition"
        )
    configured = (config.get("training") or {}).get(
        "skeleton_pretrained_checkpoint"
    )
    if configured != checkpoint_path.as_posix():
        raise ValueError("full config is not bound to the requested checkpoint")
    if not isinstance(payload.get("selected_state_contract"), dict):
        raise ValueError("Skeleton selected-state contract is missing")
    if payload.get("dataset_admission_file_sha256") != (
        EXPECTED_FULL_ADMISSION_SHA256
    ):
        raise ValueError("Skeleton checkpoint is not bound to the full Admission")
    print(
        json.dumps(
            {
                "status": "PASS",
                "schema": "cad_vla_flow.direct_skeleton_warmstart_preflight.v1",
                "checkpoint": checkpoint_path.as_posix(),
                "checkpoint_sha256": sha256(checkpoint_path),
                "checkpoint_step": payload.get("step"),
                "dataset_admission_file_sha256": payload.get(
                    "dataset_admission_file_sha256"
                ),
                "selected_state_sha256": payload["selected_state_contract"].get(
                    "sha256"
                ),
                "quantizer_transitions": quantizer_transitions,
                "action_space_transitions": action_space_transitions,
                "optimizer_restored": False,
                "full_training_step_restored": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
