#!/usr/bin/env python3
"""Validate the interrupted Q256 scratch curriculum before resuming it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from cad_vla_flow.profile_fsq_quantizer_migration import (
    normalise_profile_fsq_migration,
    profile_fsq_migration_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path, required=True)
    parser.add_argument("--best-fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-step", type=int, default=144)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def q256_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    model = require_mapping(config.get("model"), "model")
    profile = require_mapping(model.get("profile_flow"), "model.profile_flow")
    geometry = require_mapping(
        profile.get("geometry_fsq"), "model.profile_flow.geometry_fsq"
    )
    distance = require_mapping(
        model.get("ordered_magnitude_fsq"), "model.ordered_magnitude_fsq"
    )
    skeleton = require_mapping(model.get("skeleton_flow"), "model.skeleton_flow")
    result = {
        "profile_geometry_fsq_bins": int(geometry.get("bin_count", 0)),
        "distance_magnitude_fsq_bins": int(distance.get("bin_count", 0)),
        "skeleton_flow": {
            "architecture": skeleton.get("architecture"),
            "model_dim": int(skeleton.get("model_dim", 0)),
            "num_layers": int(skeleton.get("num_layers", 0)),
            "num_heads": int(skeleton.get("num_heads", 0)),
            "feedforward_dim": int(skeleton.get("feedforward_dim", 0)),
        },
    }
    if result["profile_geometry_fsq_bins"] != 256:
        raise ValueError("Profile Geometry FSQ is not Q256")
    if result["distance_magnitude_fsq_bins"] != 256:
        raise ValueError("distance magnitude FSQ is not Q256")
    if result["skeleton_flow"] != {
        "architecture": "transformer_base",
        "model_dim": 512,
        "num_layers": 6,
        "num_heads": 8,
        "feedforward_dim": 2048,
    }:
        raise ValueError("Skeleton Flow is not the Transformer-Base contract")
    return result


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    resume_path = args.resume_checkpoint.resolve()
    best_fsq_path = args.best_fsq_checkpoint.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    for path in (config_path, resume_path, best_fsq_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    if (run_dir / "training_summary.json").is_file():
        raise ValueError("training_summary.json already exists; run is not resumable")

    config = require_mapping(
        json.loads(config_path.read_text(encoding="utf-8")), "config"
    )
    architecture = q256_contract(config)
    training = require_mapping(config.get("training"), "training")
    if training.get("initial_checkpoint") is not None:
        raise ValueError("Q256 scratch resume unexpectedly has an initial checkpoint")
    migration = normalise_profile_fsq_migration(training)
    migration_digest = profile_fsq_migration_sha256(migration)

    payload = require_mapping(
        torch.load(resume_path, map_location="cpu", weights_only=False),
        "resume checkpoint",
    )
    step = int(payload.get("step", -1))
    if step != args.expected_step:
        raise ValueError(
            f"resume checkpoint step {step} != expected {args.expected_step}"
        )
    metadata = require_mapping(
        payload.get("profile_curriculum"), "checkpoint profile_curriculum"
    )
    if metadata.get("deployment_ready") is not False:
        raise ValueError("resume checkpoint must be a curriculum training state")
    if metadata.get("profile_fsq_quantizer_migration") != migration:
        raise ValueError("checkpoint/current Profile FSQ migration contracts differ")
    if metadata.get("profile_fsq_quantizer_migration_sha256") != migration_digest:
        raise ValueError("checkpoint Profile FSQ migration digest differs")
    if metadata.get("fsq_best_restored") is not False:
        raise ValueError("step-144 checkpoint unexpectedly restored best FSQ already")
    if metadata.get("next_phase") != "profile_focus":
        raise ValueError("step-144 checkpoint does not enter profile_focus")

    best_payload = require_mapping(
        torch.load(best_fsq_path, map_location="cpu", weights_only=False),
        "best Profile FSQ checkpoint",
    )
    best_step = int(best_payload.get("step", -1))
    if not 80 <= best_step <= step:
        raise ValueError("best Profile FSQ checkpoint step is outside its phase")

    print(
        json.dumps(
            {
                "schema": "cad_vla_flow.q256_step144_resume_preflight.v1",
                "status": "PASS",
                "run_dir": run_dir.as_posix(),
                "resume_checkpoint": resume_path.as_posix(),
                "resume_checkpoint_sha256": file_sha256(resume_path),
                "resume_step": step,
                "next_phase": metadata.get("next_phase"),
                "best_profile_fsq_checkpoint": best_fsq_path.as_posix(),
                "best_profile_fsq_checkpoint_sha256": file_sha256(best_fsq_path),
                "best_profile_fsq_step": best_step,
                "remaining_steps": int(training.get("max_train_steps", 320)) - step,
                **architecture,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
