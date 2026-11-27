#!/usr/bin/env python3
"""Build a nested data-scale by model-capacity training grid."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


MODEL_SCALES = {
    "small": {
        "hidden_dim": 128,
        "num_heads": 4,
        "skeleton_model_dim": 256,
        "skeleton_layers": 4,
        "skeleton_heads": 8,
        "skeleton_ffn": 1024,
    },
    "base": {
        "hidden_dim": 192,
        "num_heads": 6,
        "skeleton_model_dim": 512,
        "skeleton_layers": 6,
        "skeleton_heads": 8,
        "skeleton_ffn": 2048,
    },
    "large": {
        "hidden_dim": 256,
        "num_heads": 8,
        "skeleton_model_dim": 768,
        "skeleton_layers": 8,
        "skeleton_heads": 12,
        "skeleton_ffn": 3072,
    },
}
SUBSET_SCHEMA = "cad_vla_flow.capacity_data_subset.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--topology-index", type=Path, required=True)
    parser.add_argument("--suite-root", type=Path, required=True)
    parser.add_argument("--output-plan", type=Path, required=True)
    parser.add_argument("--data-sizes", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--models", nargs="+", default=["small", "base", "large"])
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=7.5e-5)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--expected-admission-sha256")
    return parser.parse_args()


def load_mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"mapping expected in {path}")
    return value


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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def operation_name(row: dict[str, Any]) -> str:
    for key in ("target_action", "macro_action", "strict_action", "action_schema", "action"):
        value = row.get(key)
        if isinstance(value, dict):
            operation = value.get("operation")
            if isinstance(operation, str) and operation.strip():
                return operation.strip()
    operation = row.get("operation")
    return operation.strip() if isinstance(operation, str) and operation.strip() else "unspecified"


def stable_key(seed: int, index: int, row: dict[str, Any]) -> str:
    identity = row.get("transition_id") or row.get("sample_id") or row.get("design_id") or index
    return hashlib.sha256(f"{seed}\0{identity}\0{index}".encode()).hexdigest()


def nested_order(rows: list[dict[str, Any]], seed: int) -> list[int]:
    buckets: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        buckets[source_name(row)][operation_name(row)].append(index)
    for operations in buckets.values():
        for indices in operations.values():
            indices.sort(key=lambda index: stable_key(seed, index, rows[index]))

    source_order = sorted(buckets)
    operation_cursor = {source: 0 for source in source_order}
    result: list[int] = []
    while len(result) < len(rows):
        made_progress = False
        for source in source_order:
            operations = sorted(buckets[source])
            for offset in range(len(operations)):
                cursor = (operation_cursor[source] + offset) % len(operations)
                operation = operations[cursor]
                if not buckets[source][operation]:
                    continue
                result.append(buckets[source][operation].pop(0))
                operation_cursor[source] = (cursor + 1) % len(operations)
                made_progress = True
                break
        if not made_progress:
            break
    if len(result) != len(rows) or len(set(result)) != len(rows):
        raise RuntimeError("nested subset ordering did not cover the train manifest")
    return result


def strata(rows: list[dict[str, Any]], indices: list[int]) -> dict[str, int]:
    counts = Counter(
        f"{source_name(rows[index])}|{operation_name(rows[index])}"
        for index in indices
    )
    return dict(sorted(counts.items()))


def configure_model(config: dict[str, Any], scale_name: str) -> None:
    scale = MODEL_SCALES[scale_name]
    model = config["model"]
    model["hidden_dim"] = scale["hidden_dim"]
    model["num_heads"] = scale["num_heads"]
    model["profile_flow"]["hidden_dim"] = scale["hidden_dim"]
    model["profile_flow"]["heads"] = scale["num_heads"]
    skeleton = model["skeleton_flow"]
    skeleton.update({
        "architecture": "transformer_base_direct",
        "model_dim": scale["skeleton_model_dim"],
        "num_layers": scale["skeleton_layers"],
        "num_heads": scale["skeleton_heads"],
        "feedforward_dim": scale["skeleton_ffn"],
        "dropout": 0.1,
        "initialization": "independent_xavier_v1",
        "experimental_capacity_scale": scale_name != "base",
    })
    if int(model["profile_flow"]["geometry_fsq"]["bin_count"]) != 256:
        raise ValueError("Profile Geometry FSQ must remain Q256")
    if int(model["ordered_magnitude_fsq"]["bin_count"]) != 256:
        raise ValueError("distance magnitude FSQ must remain Q256")


def build_config(
    base: dict[str, Any], *, dataset_root: Path, topology_index: Path,
    run_dir: Path, model_name: str, indices: list[int], subset_strata: dict[str, int],
    seed: int, epochs: int, batch_size: int, learning_rate: float,
) -> tuple[dict[str, Any], int]:
    config = copy.deepcopy(base)
    configure_model(config, model_name)
    data_rows = len(indices)
    batches = data_rows // batch_size
    if batches <= 0 or data_rows % batch_size:
        raise ValueError("data sizes must be positive multiples of batch size")
    phase_epochs = (2, 2, 2, epochs - 6)
    if phase_epochs[-1] <= 0:
        raise ValueError("capacity grid requires at least seven epochs")
    phase_steps = [value * batches for value in phase_epochs]
    total_steps = sum(phase_steps)

    config["project"].update({
        "name": f"cad_vla_flow_capacity_grid_{model_name}_n{data_rows}",
        "training_policy": "capacity_by_nested_data_grid.v1",
        "architecture_variant": {
            "schema": "cad_vla_flow.capacity_data_grid.v1",
            "model_scale": model_name,
            "effective_train_rows": data_rows,
            "epochs": epochs,
            "core_teacher_forced_capacity_diagnostic": True,
            "exposure_and_self_recovery_disabled": True,
        },
    })
    config["paths"]["run_dir"] = run_dir.resolve().as_posix()
    config["data"].update({
        "train_manifest": (dataset_root / "train.canonical.jsonl").as_posix(),
        "val_manifest": (dataset_root / "val.canonical.jsonl").as_posix(),
        "test_manifest": (dataset_root / "test.canonical.jsonl").as_posix(),
        "canonical_dataset_admission": (
            dataset_root / "canonical_dataset_admission.json"
        ).as_posix(),
        "pointer_brep_topology_index": topology_index.as_posix(),
        "max_train_rows": 0,
        "max_val_rows": 0,
        "num_workers": 1,
    })
    encoded = json.dumps(indices, separators=(",", ":")).encode("ascii")
    training = config["training"]
    training.update({
        "seed": seed,
        "validation_seed": 20260825,
        "batch_size": batch_size,
        "max_train_steps": total_steps,
        "log_every_steps": max(1, batches // 20),
        "eval_every_steps": batches,
        "val_max_batches": 0,
        "save_every_steps": batches,
        "tensorboard": {"enabled": True, "required": False},
        "initial_checkpoint": None,
        "skeleton_pretrained_checkpoint": None,
        "model_warm_start_checkpoint": None,
        "capacity_data_subset": {
            "schema": SUBSET_SCHEMA,
            "enabled": True,
            "effective_rows": data_rows,
            "indices": indices,
            "indices_sha256": hashlib.sha256(encoded).hexdigest(),
            "selection_policy": "nested_source_operation_round_robin_v1",
            "seed": 20260824,
            "strata": subset_strata,
        },
        "profile_fsq_training": {
            "schema": "cad_vla_flow.profile_fsq_training.v1",
            "enabled": True,
            "ordinal_loss_weight": 1.0,
            "class_balance_power": 0.5,
            "class_balance_max_weight": 6.0,
            "source_balance_enabled": True,
            "source_balance_power": 0.75,
            "source_balance_max_weight": 8.0,
            "focus_geometry_fsq_weight": 4.0,
            "profile_geometry_fsq_weight": 2.0,
            "joint_geometry_fsq_weight": 2.0,
            "topk_boundary": 8,
            "topk_margin": 0.05,
            "topk_margin_weight": 0.1,
        },
        "profile_fsq_quantizer_migration": {
            "schema": "cad_vla_flow.profile_fsq_bin_migration.v1",
            "enabled": False,
            "source_bin_count": 256,
            "target_bin_count": 256,
            "policy": "none",
        },
        "profile_curriculum": {
            "schema": "cad_vla_flow.profile_fsq_curriculum.v2",
            "joint_bootstrap_steps": phase_steps[0],
            "profile_fsq_focus_steps": phase_steps[1],
            "profile_focus_steps": phase_steps[2],
            "joint_finetune_steps": phase_steps[3],
            "joint_bootstrap_lr_scale": 1.0,
            "profile_fsq_focus_lr_scale": 0.75,
            "profile_focus_lr_scale": 0.75,
            "joint_finetune_lr_scale": 0.5,
            "restore_best_profile_before_joint": True,
            "restore_best_fsq_before_profile": True,
        },
        "exposure_robustness": {
            **dict(training.get("exposure_robustness") or {}),
            "schema": "cad_vla_flow.exposure_robustness.v1",
            "enabled": False,
        },
        "dagger_replay": {"enabled": False},
    })
    optimizer = config["optimizer"]
    optimizer.update({
        "lr": learning_rate,
        "weight_decay": 0.02,
        "warmup_steps": batches,
        "pretrained_parameter_groups": {
            "schema": "cad_vla_flow.pretrained_parameter_groups.v1",
            "enabled": False,
            "pretrained_name_policy": "direct_skeleton_pretrain_whitelist",
            "fresh_lr_scale": 1.0,
            "pretrained_lr_scale": 1.0,
            "pretrained_freeze_steps": 0,
        },
    })
    loss = config["loss"]
    distance_fsq = dict(loss.get("distance_fsq_training") or {})
    distance_fsq.update({
        "ordinal_loss_weight": 1.0,
        "class_balance_power": 0.5,
        "class_balance_max_weight": 6.0,
        "loss_weight": 2.0,
        "topk_boundary": 8,
        "topk_margin": 0.05,
        "topk_margin_weight": 0.1,
    })
    loss["distance_fsq_training"] = distance_fsq
    loss["recall_set_training"] = {
        **dict(loss.get("recall_set_training") or {}),
        "schema": "cad_vla_flow.recall_set_training.v1",
        "enabled": False,
    }
    loss["self_recovery"] = {
        **dict(loss.get("self_recovery") or {}),
        "schema": "cad_vla_flow.self_recovery.v1",
        "enabled": False,
    }
    loss["geals_training"] = {
        **dict(loss.get("geals_training") or {}),
        "schema": "cad_vla_flow.geals_training.v1",
        "enabled": False,
    }
    return config, total_steps


def main() -> None:
    args = parse_args()
    if args.replicates <= 0 or args.epochs < 7 or args.batch_size <= 0:
        raise ValueError("invalid grid training dimensions")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise ValueError("learning rate must be finite and positive")
    models = [str(value).lower() for value in args.models]
    if len(set(models)) != len(models) or any(value not in MODEL_SCALES for value in models):
        raise ValueError("models must be unique members of small/base/large")
    sizes = sorted(set(int(value) for value in args.data_sizes))
    if not sizes or sizes[0] < args.batch_size or any(value % args.batch_size for value in sizes):
        raise ValueError("data sizes must be unique batch-size multiples")

    dataset_root = args.dataset_root.resolve()
    topology_index = args.topology_index.resolve()
    suite_root = args.suite_root.resolve()
    admission = dataset_root / "canonical_dataset_admission.json"
    for path in (
        admission, topology_index,
        dataset_root / "train.canonical.jsonl",
        dataset_root / "val.canonical.jsonl",
        dataset_root / "test.canonical.jsonl",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    admission_sha = file_sha256(admission)
    if args.expected_admission_sha256 and admission_sha != args.expected_admission_sha256:
        raise ValueError("dataset Admission SHA256 differs from the requested contract")

    rows = [
        json.loads(line)
        for line in (dataset_root / "train.canonical.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    if sizes[-1] > len(rows):
        raise ValueError("largest data size exceeds the train manifest")
    order = nested_order(rows, args.seed)
    base = load_mapping(args.base_config.resolve())
    jobs: list[dict[str, Any]] = []
    suite_root.mkdir(parents=True, exist_ok=True)
    if (suite_root / "grid_plan.json").exists() or (suite_root / "runs").exists():
        raise FileExistsError("capacity-data suite already contains a grid plan or runs")
    for replicate in range(args.replicates):
        for data_size in sizes:
            indices = order[:data_size]
            subset_strata = strata(rows, indices)
            for model_name in models:
                cell = f"{model_name}_n{data_size}_r{replicate + 1}"
                run_dir = suite_root / "runs" / cell
                run_dir.mkdir(parents=True, exist_ok=False)
                config_path = run_dir / "config_capacity_grid.json"
                config, total_steps = build_config(
                    base,
                    dataset_root=dataset_root,
                    topology_index=topology_index,
                    run_dir=run_dir,
                    model_name=model_name,
                    indices=indices,
                    subset_strata=subset_strata,
                    seed=args.seed + replicate,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                )
                atomic_json(config_path, config)
                jobs.append({
                    "index": len(jobs),
                    "cell": cell,
                    "model_scale": model_name,
                    "model_contract": MODEL_SCALES[model_name],
                    "data_rows": data_size,
                    "replicate": replicate + 1,
                    "seed": args.seed + replicate,
                    "epochs": args.epochs,
                    "steps": total_steps,
                    "run_dir": run_dir.as_posix(),
                    "config": config_path.as_posix(),
                    "log": (suite_root / "logs" / f"{cell}.log").as_posix(),
                    "subset_sha256": config["training"]["capacity_data_subset"]["indices_sha256"],
                    "strata": subset_strata,
                })
    capacity_cost = {"small": 1.0, "base": 1.7, "large": 2.6}
    worker_loads = [0.0, 0.0]
    for job in sorted(
        jobs,
        key=lambda value: (
            int(value["steps"]) * capacity_cost[str(value["model_scale"])]
        ),
        reverse=True,
    ):
        worker_rank = min(range(2), key=lambda rank: worker_loads[rank])
        estimated_cost = (
            int(job["steps"]) * capacity_cost[str(job["model_scale"])]
        )
        job["worker_rank"] = worker_rank
        job["estimated_cost"] = estimated_cost
        worker_loads[worker_rank] += estimated_cost
    plan = {
        "schema": "cad_vla_flow.capacity_data_grid_plan.v1",
        "status": "READY",
        "suite_root": suite_root.as_posix(),
        "dataset_root": dataset_root.as_posix(),
        "dataset_admission_sha256": admission_sha,
        "topology_index": topology_index.as_posix(),
        "selection_policy": "nested_source_operation_round_robin_v1",
        "models": models,
        "data_sizes": sizes,
        "replicates": args.replicates,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_manifest_rows": len(rows),
        "jobs": jobs,
        "worker_assignment": {
            "policy": "greedy_largest_estimated_cost_first_v1",
            "workers": 2,
            "estimated_loads": worker_loads,
        },
    }
    atomic_json(args.output_plan.resolve(), plan)
    atomic_json(suite_root / "grid_plan.json", plan)
    print(json.dumps({
        "status": "PASS",
        "suite_root": suite_root.as_posix(),
        "jobs": len(jobs),
        "models": models,
        "data_sizes": sizes,
        "replicates": args.replicates,
        "steps_total": sum(job["steps"] for job in jobs),
        "admission_sha256": admission_sha,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
