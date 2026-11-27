"""Create the Profile Geometry FSQ Q64 R3 config for a signed Admission."""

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
    PROFILE_FSQ_MIGRATION_POLICY,
    PROFILE_FSQ_MIGRATION_SCHEMA,
)


EXPECTED_BASE_CONFIG_SHA256 = (
    "773fe43c76f8438880e84cc892ca94c7300d6e77edd5961d623a513784156405"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-rows", type=int, default=3000)
    parser.add_argument("--require-source", action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--joint-bootstrap-steps", type=int, default=600)
    parser.add_argument("--profile-fsq-focus-steps", type=int, default=300)
    parser.add_argument("--profile-focus-steps", type=int, default=300)
    parser.add_argument("--joint-finetune-steps", type=int, default=1100)
    parser.add_argument("--eval-every-steps", type=int, default=100)
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--dagger-replay-manifest", type=Path)
    parser.add_argument("--dagger-hard-row-weight", type=float, default=3.0)
    parser.add_argument("--dagger-maximum-fraction", type=float, default=0.5)
    parser.add_argument("--student-update-interval", type=int, default=2)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--q128-baseline-checkpoint", type=Path, required=True)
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
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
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
    dataset_root: Path, *, minimum_rows: int, required_sources: list[str]
) -> dict[str, Any]:
    root = dataset_root.resolve()
    admission = root / "canonical_dataset_admission.json"
    paths = {split: root / f"{split}.canonical.jsonl" for split in ("train", "val", "test")}
    validate_admission_contract(
        admission, paths["train"], paths["val"], paths["test"]
    )

    admission_payload = json.loads(admission.read_text(encoding="utf-8"))
    rows_by_split: dict[str, int] = {}
    sources_by_split: dict[str, dict[str, int]] = {}
    total = 0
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
        if count <= 0:
            raise ValueError(f"signed partial dataset has an empty {split} split")
        expected = ((admission_payload.get("manifests") or {}).get(split) or {}).get(
            "rows"
        )
        if count != expected:
            raise ValueError(
                f"{split} row count differs from Admission: actual={count}, expected={expected}"
            )
        rows_by_split[split] = count
        sources_by_split[split] = dict(sorted(sources.items()))
        total += count
        all_sources.update(sources)
    if total < minimum_rows:
        raise ValueError(f"partial dataset rows={total}, minimum={minimum_rows}")
    missing = sorted(set(required_sources) - set(all_sources))
    if missing:
        raise ValueError(f"required source datasets are missing: {missing}")
    return {
        "dataset_root": root,
        "admission": admission,
        "paths": paths,
        "admission_sha256": file_sha256(admission),
        "rows_by_split": rows_by_split,
        "sources_by_split": sources_by_split,
        "sources": dict(sorted(all_sources.items())),
        "total_rows": total,
    }


def main() -> None:
    args = parse_args()
    base = args.base_config.resolve()
    if file_sha256(base) != EXPECTED_BASE_CONFIG_SHA256:
        raise ValueError(f"unexpected R4 base config bytes: {base}")
    if min(
        args.batch_size,
        args.joint_bootstrap_steps,
        args.profile_fsq_focus_steps,
        args.profile_focus_steps,
        args.joint_finetune_steps,
        args.eval_every_steps,
        args.save_every_steps,
        args.student_update_interval,
    ) <= 0:
        raise ValueError("batch, phase, evaluation, and save values must be positive")
    if not math.isfinite(args.dagger_hard_row_weight) or args.dagger_hard_row_weight < 1.0:
        raise ValueError("dagger-hard-row-weight must be finite and at least 1")
    if (
        not math.isfinite(args.dagger_maximum_fraction)
        or not 0.0 < args.dagger_maximum_fraction <= 1.0
    ):
        raise ValueError("dagger-maximum-fraction must be in (0,1]")

    dataset = inspect_dataset(
        args.dataset_root,
        minimum_rows=int(args.minimum_rows),
        required_sources=[str(x) for x in args.require_source],
    )
    total_steps = (
        int(args.joint_bootstrap_steps)
        + int(args.profile_fsq_focus_steps)
        + int(args.profile_focus_steps)
        + int(args.joint_finetune_steps)
    )
    config = yaml.safe_load(base.read_text(encoding="utf-8"))
    if int(config["model"]["ordered_magnitude_fsq"]["bin_count"]) != 128:
        raise ValueError("Q64 experiment must keep distance FSQ at 128 bins")
    if int(config["model"]["profile_flow"]["geometry_fsq"]["bin_count"]) != 64:
        raise ValueError("Q64 experiment requires Profile Geometry FSQ=64")
    config["project"]["name"] = "cad_vla_profile_fsq_q64_r3"
    config["project"]["training_policy"] = (
        "q128_to_q64_bootstrap_fsq_focus_profile_focus_exposure_joint.v3"
    )
    q128_baseline = args.q128_baseline_checkpoint.resolve()
    if not q128_baseline.is_file():
        raise FileNotFoundError(q128_baseline)
    config["project"]["q64_ablation"] = {
        "schema": "cad_vla_flow.profile_fsq_q64_ablation.v1",
        "source_bins": 128,
        "target_bins": 64,
        "distance_fsq_bins": 128,
        "q128_baseline_checkpoint": q128_baseline.as_posix(),
        "q128_baseline_checkpoint_sha256": file_sha256(q128_baseline),
        "comparison_policy": "same_admission_initial_checkpoint_schedule_seed",
    }
    config["paths"]["run_dir"] = args.run_dir.resolve().as_posix()
    config["data"].update(
        {
            "train_manifest": dataset["paths"]["train"].as_posix(),
            "val_manifest": dataset["paths"]["val"].as_posix(),
            "test_manifest": dataset["paths"]["test"].as_posix(),
            "canonical_dataset_admission": dataset["admission"].as_posix(),
            "max_train_rows": 0,
            "max_val_rows": 0,
            "num_workers": 1,
        }
    )
    config["training"].update(
        {
            "batch_size": int(args.batch_size),
            "max_train_steps": total_steps,
            "log_every_steps": 1,
            "eval_every_steps": int(args.eval_every_steps),
            "val_max_batches": 0,
            "save_every_steps": int(args.save_every_steps),
            "tensorboard": {"enabled": True, "required": False},
            "initial_checkpoint": (
                args.init_checkpoint.resolve().as_posix()
                if args.init_checkpoint is not None
                else None
            ),
            "profile_curriculum": {
                "schema": "cad_vla_flow.profile_fsq_curriculum.v2",
                "joint_bootstrap_steps": int(args.joint_bootstrap_steps),
                "profile_fsq_focus_steps": int(
                    args.profile_fsq_focus_steps
                ),
                "profile_focus_steps": int(args.profile_focus_steps),
                "joint_finetune_steps": int(args.joint_finetune_steps),
                "joint_bootstrap_lr_scale": 1.0,
                "profile_fsq_focus_lr_scale": 0.5,
                "profile_focus_lr_scale": 0.5,
                "joint_finetune_lr_scale": 1.0,
                "restore_best_profile_before_joint": True,
                "restore_best_fsq_before_profile": True,
            },
            "profile_fsq_training": {
                "schema": "cad_vla_flow.profile_fsq_training.v1",
                "enabled": True,
                "ordinal_loss_weight": 0.5,
                "class_balance_power": 0.5,
                "class_balance_max_weight": 4.0,
                "source_balance_enabled": True,
                "source_balance_power": 0.5,
                "source_balance_max_weight": 3.0,
                "focus_geometry_fsq_weight": 4.0,
                "profile_geometry_fsq_weight": 2.0,
                "joint_geometry_fsq_weight": 2.0,
            },
            "profile_fsq_quantizer_migration": {
                "schema": PROFILE_FSQ_MIGRATION_SCHEMA,
                "enabled": True,
                "source_bin_count": 128,
                "target_bin_count": 64,
                "policy": PROFILE_FSQ_MIGRATION_POLICY,
            },
            "exposure_robustness": {
                "schema": "cad_vla_flow.exposure_robustness.v1",
                "enabled": True,
                "start_step": (
                    int(args.joint_bootstrap_steps)
                    + int(args.profile_fsq_focus_steps)
                ),
                "ramp_steps": int(args.profile_focus_steps) + 400,
                "student_update_interval": int(args.student_update_interval),
                "max_skeleton_student_probability": 0.35,
                "max_profile_student_probability": 0.25,
                "max_parameter_parent_probability": 0.25,
                "max_categorical_corruption_probability": 0.08,
                "max_context_noise_std": 0.03,
                "verifier_ranking_weight": 0.25,
                "verifier_ranking_margin": 0.02,
                "student_sampling": {
                    "skeleton_steps": 4,
                    "profile_topology_steps": 4,
                    "profile_geometry_fsq_steps": 4,
                    "profile_geometry_residual_steps": 4,
                    "parameter_steps": 4,
                    "distance_steps": 4,
                    "temperature": 0.8,
                },
            },
            "dagger_replay": {
                "enabled": args.dagger_replay_manifest is not None,
                "manifest": (
                    args.dagger_replay_manifest.resolve().as_posix()
                    if args.dagger_replay_manifest is not None
                    else None
                ),
                "hard_row_weight": float(args.dagger_hard_row_weight),
                "maximum_replay_fraction": float(
                    args.dagger_maximum_fraction
                ),
            },
        }
    )
    config.setdefault("inference", {}).update(
        {
            "candidate_count": 8,
            "structured_search": {
                "enabled": True,
                "skeleton_beam_width": 4,
                "descendants_per_skeleton": 2,
                "profile_fsq_topk": True,
                "profile_fsq_beam_width": 2,
            },
        }
    )
    output = args.output.resolve()
    atomic_json(output, config)
    train_rows = int(dataset["rows_by_split"]["train"])
    summary = {
        "status": "PASS",
        "config": output.as_posix(),
        "run_dir": args.run_dir.resolve().as_posix(),
        "dataset_root": dataset["dataset_root"].as_posix(),
        "admission_sha256": dataset["admission_sha256"],
        "rows": dataset["total_rows"],
        "split_rows": dataset["rows_by_split"],
        "source_distribution": dataset["sources"],
        "source_distribution_by_split": dataset["sources_by_split"],
        "steps": {
            "joint_bootstrap": int(args.joint_bootstrap_steps),
            "profile_fsq_focus": int(args.profile_fsq_focus_steps),
            "profile_focus": int(args.profile_focus_steps),
            "joint_finetune": int(args.joint_finetune_steps),
            "total": total_steps,
        },
        "approximate_train_epochs": (
            total_steps * int(args.batch_size) / train_rows
            if train_rows
            else math.nan
        ),
        "resource_policy": {"data_workers": 1, "nice": 10, "ionice": "class2/n7"},
        "exposure_robustness": config["training"]["exposure_robustness"],
        "profile_fsq_training": config["training"]["profile_fsq_training"],
        "profile_fsq_quantizer_migration": config["training"][
            "profile_fsq_quantizer_migration"
        ],
        "dagger_replay": config["training"]["dagger_replay"],
        "structured_search": config["inference"]["structured_search"],
        "q64_ablation": config["project"]["q64_ablation"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
