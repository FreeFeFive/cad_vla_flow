"""Validate a stopped Q64 curriculum run before an in-place resume."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from cad_foundation.training.train_cad_vla import load_config
from cad_vla_flow.profile_curriculum_support import (
    PHASE_FSQ,
    TRAINING_STATE_CHECKPOINT_SCHEMA,
    normalise_schedule,
    phase_for_completed_step,
    total_steps,
)
from cad_vla_flow.profile_geometry_contract import (
    assert_runtime_profile_geometry_fsq_contract_matches,
    validate_runtime_profile_geometry_fsq_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path, required=True)
    parser.add_argument("--best-fsq-checkpoint", type=Path, required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_packaged_train_binding(package_root: Path) -> dict[str, str]:
    trainer_path = package_root / "src/cad_vla_flow/train_profile_curriculum.py"
    production_path = package_root / "src/cad_vla_flow/train.py"
    tree = ast.parse(trainer_path.read_text(encoding="utf-8"))
    expected = next(
        (
            node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "EXPECTED_R4_TRAIN_SHA256"
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ),
        None,
    )
    actual = file_sha256(production_path)
    if expected != actual:
        raise ValueError(
            "packaged curriculum/production train SHA256 binding differs: "
            f"actual={actual}, expected={expected}"
        )
    return {
        "production_train": production_path.as_posix(),
        "production_train_sha256": actual,
    }


def metadata(payload: Mapping[str, Any], *, label: str) -> Mapping[str, Any]:
    value = payload.get("profile_curriculum")
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} has no Profile curriculum metadata")
    if value.get("deployment_ready") is not False:
        raise ValueError(f"{label} must be a curriculum training-state checkpoint")
    return value


def validate_checkpoint(
    payload: Mapping[str, Any],
    *,
    expected_fsq: Mapping[str, Any],
    label: str,
) -> Mapping[str, Any]:
    if payload.get("schema") != TRAINING_STATE_CHECKPOINT_SCHEMA:
        raise ValueError(f"{label} has the wrong training-state schema")
    assert_runtime_profile_geometry_fsq_contract_matches(
        payload.get("profile_geometry_fsq_contract"),
        payload.get("profile_geometry_fsq_contract_sha256"),
        expected_config=expected_fsq,
        label=label,
    )
    model_config = payload.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError(f"{label} model_config is missing")
    model_profile = model_config.get("profile_flow")
    if not isinstance(model_profile, Mapping):
        raise ValueError(f"{label} Profile model config is missing")
    model_fsq = model_profile.get("geometry_fsq")
    if not isinstance(model_fsq, Mapping):
        raise ValueError(f"{label} model FSQ config is missing")
    if validate_runtime_profile_geometry_fsq_config(model_fsq) != dict(expected_fsq):
        raise ValueError(f"{label} model FSQ differs from the Q64 config")
    value = metadata(payload, label=label)
    migration = value.get("profile_fsq_quantizer_migration")
    if not isinstance(migration, Mapping):
        raise ValueError(f"{label} has no Q128-to-Q64 migration contract")
    if (
        int(migration.get("source_bin_count", 0)) != 128
        or int(migration.get("target_bin_count", 0)) != 64
    ):
        raise ValueError(f"{label} is not the controlled Q128-to-Q64 run")
    return value


def main() -> None:
    args = parse_args()
    package_root = Path(__file__).resolve().parents[1]
    train_binding = validate_packaged_train_binding(package_root)
    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    resume_path = args.resume_checkpoint.resolve()
    best_fsq_path = args.best_fsq_checkpoint.resolve()
    if config_path.parent != run_dir:
        raise ValueError("resume config must be stored inside run_dir")
    config = load_config(config_path)
    resolved_path = run_dir / "config_resolved.json"
    if json.loads(resolved_path.read_text(encoding="utf-8")) != config:
        raise ValueError("resume config differs from config_resolved.json")
    model = config["model"]
    expected_fsq = validate_runtime_profile_geometry_fsq_config(
        model["profile_flow"]["geometry_fsq"]
    )
    if int(expected_fsq["bin_count"]) != 64:
        raise ValueError("resume run is not Profile Geometry FSQ Q64")
    if int(model["ordered_magnitude_fsq"]["bin_count"]) != 128:
        raise ValueError("resume run changed the Distance FSQ")

    schedule = normalise_schedule(config["training"])
    maximum_steps = total_steps(schedule)
    latest = torch.load(resume_path, map_location="cpu", weights_only=False)
    best_fsq = torch.load(best_fsq_path, map_location="cpu", weights_only=False)
    latest_metadata = validate_checkpoint(
        latest,
        expected_fsq=expected_fsq,
        label="latest checkpoint",
    )
    validate_checkpoint(
        best_fsq,
        expected_fsq=expected_fsq,
        label="best FSQ checkpoint",
    )
    step = int(latest.get("step", -1))
    best_step = int(best_fsq.get("step", -1))
    if not 0 < step < maximum_steps:
        raise ValueError("latest checkpoint step is not resumable")
    if not 0 < best_step <= step:
        raise ValueError("best FSQ checkpoint step lies outside completed training")
    phase = phase_for_completed_step(schedule, step)
    if phase.name != "profile_focus":
        raise ValueError(
            "HOTFIX1 expects a resume exactly at the Profile-focus boundary"
        )
    best = latest_metadata.get("best")
    if not isinstance(best, Mapping) or best.get(PHASE_FSQ) is None:
        raise ValueError("latest checkpoint does not bind a best Profile FSQ state")
    if (run_dir / "training_summary.json").exists():
        raise ValueError("run already has a final training summary")

    print(
        json.dumps(
            {
                "status": "PASS",
                "schema": "cad_vla_flow.profile_fsq_q64_resume_preflight.v1",
                "run_dir": run_dir.as_posix(),
                "resume_checkpoint": resume_path.as_posix(),
                "resume_checkpoint_sha256": file_sha256(resume_path),
                "resume_step": step,
                "next_phase": phase.name,
                "best_profile_fsq_checkpoint": best_fsq_path.as_posix(),
                "best_profile_fsq_checkpoint_sha256": file_sha256(best_fsq_path),
                "best_profile_fsq_step": best_step,
                "total_steps": maximum_steps,
                "remaining_steps": maximum_steps - step,
                "profile_geometry_fsq_bins": 64,
                "distance_fsq_bins": 128,
                **train_binding,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
