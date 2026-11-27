"""Pretrain the one-shot Q256 Transformer-Base Skeleton predictor."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from cad_foundation.training.train_cad_vla import load_config, resolve_path
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

from cad_vla_flow import train as production_train
from cad_vla_flow.action_contract import ActionSpace
from cad_vla_flow.canonical_dataset import validate_admission_contract
from cad_vla_flow.check_profile_capacity import validate_configured_capacity
from cad_vla_flow.dataset import flow_matching_collate
from cad_vla_flow.dataset_contract import (
    assert_dataset_contract_set,
    build_dataset_contract_set,
)
from cad_vla_flow.parameter_contract import Direction
from cad_vla_flow.profile_fsq_training import (
    authoritative_dataset_rows,
    source_balanced_weights,
)
from cad_vla_flow.skeleton_pretrain_contract import (
    SKELETON_PRETRAIN_CHECKPOINT_SCHEMA,
    SKELETON_PRETRAIN_POLICY_SCHEMA,
    configure_trainability,
    selected_state_contract,
    selected_state_dict,
    validate_and_load_selected_state,
)
SUMMARY_SCHEMA = "cad_vla_flow.direct_skeleton_pretrain_summary.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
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


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        stream.flush()


def _make_train_loader(
    dataset: Any,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    seed: int,
    epoch: int,
    sample_weights: torch.Tensor,
) -> DataLoader:
    dataset.set_epoch(epoch)
    generator = torch.Generator()
    generator.manual_seed(int(seed) + 1_000_003 * int(epoch))
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=flow_matching_collate,
        drop_last=True,
        persistent_workers=False,
    )


def _tensorboard_writer(run_dir: Path, training: Mapping[str, Any]):
    cfg = training.get("tensorboard") or {}
    if not bool(cfg.get("enabled", True)):
        return None, "disabled"
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:  # pragma: no cover - server dependency
        if bool(cfg.get("required", False)):
            raise RuntimeError("TensorBoard is required but unavailable") from exc
        return None, f"unavailable:{type(exc).__name__}:{exc}"
    return SummaryWriter(log_dir=str(run_dir / "tensorboard")), "enabled"


def _write_tensorboard(writer: Any, record: Mapping[str, Any], step: int) -> None:
    if writer is None:
        return
    for key, value in record.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            writer.add_scalar(key, float(value), step)
    writer.flush()


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(value: Mapping[str, Any]) -> None:
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.random.set_rng_state(value["torch_cpu"])
    cuda = value.get("torch_cuda")
    if cuda is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda)


def _normalise_policy(training: Mapping[str, Any]) -> dict[str, Any]:
    raw = training.get("skeleton_pretrain")
    if not isinstance(raw, Mapping):
        raise ValueError("training.skeleton_pretrain must be a mapping")
    policy = {
        "schema": str(raw.get("schema", "")),
        "steps": int(raw.get("steps", 0)),
        "operation_weight": float(raw.get("operation_weight", 1.0)),
        "pointer_weight": float(raw.get("pointer_weight", 1.5)),
        "topk_boundary": int(raw.get("topk_boundary", 8)),
        "topk_margin": float(raw.get("topk_margin", 0.05)),
        "pointer_topk_weight": float(raw.get("pointer_topk_weight", 0.15)),
        "pair_topk_weight": float(raw.get("pair_topk_weight", 0.2)),
        "minimum_steps": int(raw.get("minimum_steps", 0)),
        "early_stopping_evaluations": int(
            raw.get("early_stopping_evaluations", 0)
        ),
        "source_balance_power": float(raw.get("source_balance_power", 0.75)),
        "source_balance_max_weight": float(
            raw.get("source_balance_max_weight", 8.0)
        ),
    }
    if policy["schema"] != SKELETON_PRETRAIN_POLICY_SCHEMA:
        raise ValueError("Skeleton pretraining policy schema differs")
    if policy["steps"] <= 0 or policy["minimum_steps"] < 0:
        raise ValueError("Skeleton pretraining steps are invalid")
    if policy["minimum_steps"] > policy["steps"]:
        raise ValueError("Skeleton minimum_steps exceeds total steps")
    if policy["early_stopping_evaluations"] < 0:
        raise ValueError("Skeleton early-stopping patience is invalid")
    if policy["operation_weight"] <= 0.0 or policy["pointer_weight"] <= 0.0:
        raise ValueError("Skeleton loss weights must be positive")
    if policy["topk_boundary"] <= 0:
        raise ValueError("Skeleton topk_boundary must be positive")
    if min(
        policy["topk_margin"],
        policy["pointer_topk_weight"],
        policy["pair_topk_weight"],
    ) < 0.0:
        raise ValueError("Skeleton Top-K settings must be nonnegative")
    return policy


def _set_train_mode(model: torch.nn.Module) -> None:
    model.eval()
    model.surface_encoder.project.train()
    model.surface_encoder.resampler.train()
    model.surface_encoder.norm.train()
    model.pointer_brep_encoder.train()
    model.condition_encoder.train()
    model.skeleton_flow.train()


def _score(metrics: Mapping[str, float]) -> float:
    return (
        2.0 * (1.0 - metrics["val/acc_pair_top1"])
        + 1.25 * (1.0 - metrics["val/acc_pointer_top1"])
        + 0.5 * (1.0 - metrics["val/acc_operation_top1"])
        + 0.5 * (1.0 - metrics["val/recall_pair_at8"])
        + 0.01 * metrics["val/loss_total"]
    )


@torch.no_grad()
def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    policy: Mapping[str, Any],
    *,
    maximum_batches: int,
    seed: int,
    autocast_enabled: bool,
    autocast_dtype: torch.dtype,
) -> dict[str, float]:
    totals: dict[str, float] = {}
    count = 0
    model.eval()
    with production_train._fixed_validation_rng(seed):
        for index, raw in enumerate(loader):
            if index >= maximum_batches:
                break
            batch = production_train._move(raw, device)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_enabled,
            ):
                _, metrics = model.compute_skeleton_pretrain_losses(
                    batch,
                    operation_weight=float(policy["operation_weight"]),
                    pointer_weight=float(policy["pointer_weight"]),
                    topk_boundary=int(policy["topk_boundary"]),
                    topk_margin=float(policy["topk_margin"]),
                    pointer_topk_weight=float(policy["pointer_topk_weight"]),
                    pair_topk_weight=float(policy["pair_topk_weight"]),
                )
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value)
            count += 1
    if count <= 0:
        raise RuntimeError("Skeleton validation produced no batches")
    return {f"val/{key}": value / count for key, value in totals.items()}


def main() -> None:
    from cad_vla_flow.causal_model import CADFlowMatchingSmokeModel

    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    project = config.get("project") or {}
    if not bool(project.get("strict_production", False)):
        raise ValueError("Skeleton pretraining requires strict production config")
    training = config["training"]
    policy = _normalise_policy(training)
    seed = int(training.get("seed", 20260805))
    validation_seed = int(training.get("validation_seed", seed + 1))
    production_train._seed_everything(seed)
    device = production_train._device(args.device)

    paths = config["paths"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    validate_configured_capacity(config)
    skeleton_cfg = model_cfg.get("skeleton_flow") or {}
    if skeleton_cfg.get("architecture") != "transformer_base_direct":
        raise ValueError("Skeleton pretraining requires transformer_base_direct")
    if skeleton_cfg.get("initialization") != "independent_xavier_v1":
        raise ValueError("Skeleton pretraining requires independent Xavier init")

    run_dir = resolve_path(paths["run_dir"], config_path)
    if args.resume is None and run_dir.exists():
        allowed = {config_path.name, "train.pid", "train.pid_starttime"}
        unexpected = sorted(child.name for child in run_dir.iterdir() if child.name not in allowed)
        if unexpected:
            raise FileExistsError(f"Skeleton run contains stale artifacts: {unexpected}")
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "skeleton_metrics.jsonl"
    resolved_path = run_dir / "config_resolved.json"
    if args.resume is None:
        _atomic_json(resolved_path, config)
    elif json.loads(resolved_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Resume config differs from config_resolved.json")

    vocab_path = resolve_path(paths["vocab"], config_path)
    train_manifest = resolve_path(data_cfg["train_manifest"], config_path)
    val_manifest = resolve_path(data_cfg["val_manifest"], config_path)
    test_manifest = resolve_path(data_cfg["test_manifest"], config_path)
    admission_path = resolve_path(data_cfg["canonical_dataset_admission"], config_path)
    admission = validate_admission_contract(
        admission_path, train_manifest, val_manifest, test_manifest
    )
    admission_sha256 = admission["admission_file_sha256"]
    dataset_contracts = build_dataset_contract_set(
        train_manifest,
        val_manifest,
        require_profile_assets=True,
        test_manifest=test_manifest,
    )
    vocab = FusionPointDeltaVocabulary.load(vocab_path)
    distance_fsq = production_train._ordered_magnitude_fsq(model_cfg)
    parameter_contract = production_train._parameter_execution_contract(
        model_cfg, vocab, distance_fsq
    )
    train_dataset = production_train._dataset(
        train_manifest,
        vocab,
        data_cfg,
        distance_fsq,
        parameter_contract,
        training=True,
    )
    val_dataset = production_train._dataset(
        val_manifest,
        vocab,
        data_cfg,
        distance_fsq,
        parameter_contract,
        training=False,
    )
    batch_size = int(training.get("batch_size", 16))
    if len(train_dataset) < batch_size or len(val_dataset) == 0:
        raise ValueError("Skeleton train/validation dataset is too small")
    num_workers = int(data_cfg.get("num_workers", 1))
    source_rows = authoritative_dataset_rows(train_dataset)
    sample_weights, source_balance = source_balanced_weights(
        source_rows,
        power=float(policy["source_balance_power"]),
        maximum_weight=float(policy["source_balance_max_weight"]),
    )
    first_loader = _make_train_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        seed=seed,
        epoch=0,
        sample_weights=sample_weights,
    )
    batches_per_epoch = len(first_loader)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(0, min(num_workers, 2)),
        pin_memory=device.type == "cuda",
        collate_fn=flow_matching_collate,
        persistent_workers=False,
    )
    configured_val_batches = int(training.get("val_max_batches", 0))
    validation_batches = (
        len(val_loader)
        if configured_val_batches <= 0
        else min(configured_val_batches, len(val_loader))
    )

    action_space = ActionSpace(
        operation_count=len(vocab.operations),
        max_entities=int(data_cfg.get("max_entities", 64)),
        extent_count=len(vocab.extent_types),
        direction_count=len(Direction),
        parameter_codebook_size=distance_fsq.bin_count,
    )
    model = CADFlowMatchingSmokeModel(model_cfg, action_space).to(device)
    model.prepare_for_execution(device)
    trainable_names = configure_trainability(model)
    state_contract = selected_state_contract(model)
    named_trainable_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    trainable_parameters = [
        parameter for _, parameter in named_trainable_parameters
    ]
    optimizer_cfg = config.get("optimizer") or {}
    learning_rate = float(optimizer_cfg.get("lr", 2.0e-4))
    weight_decay = float(optimizer_cfg.get("weight_decay", 0.05))
    warmup_steps = int(optimizer_cfg.get("warmup_steps", 0))
    temperature = [
        parameter
        for name, parameter in named_trainable_parameters
        if name == "skeleton_flow.pointer_logit_scale"
    ]
    regular = [
        parameter
        for name, parameter in named_trainable_parameters
        if name != "skeleton_flow.pointer_logit_scale"
    ]
    if len(temperature) != 1 or not regular:
        raise RuntimeError("Pointer-CAD optimizer parameter partition differs")
    optimizer = torch.optim.AdamW([
        {
            "params": regular,
            "group_name": "pointercad_main",
            "lr_multiplier": 1.0,
            "weight_decay": weight_decay,
        },
        {
            "params": temperature,
            "group_name": "pointercad_temperature",
            "lr_multiplier": 0.1,
            "weight_decay": 0.0,
        },
    ], lr=learning_rate, weight_decay=weight_decay)

    completed_step = 0
    best_step: int | None = None
    best_score = math.inf
    validations_without_improvement = 0
    resume_rng: Mapping[str, Any] | None = None
    if args.resume is not None:
        payload = torch.load(args.resume.resolve(), map_location="cpu", weights_only=False)
        if payload.get("model_config") != model_cfg:
            raise ValueError("Skeleton resume model config differs")
        if payload.get("action_space") != action_space.__dict__:
            raise ValueError("Skeleton resume ActionSpace differs")
        if payload.get("dataset_admission_file_sha256") != admission_sha256:
            raise ValueError("Skeleton resume belongs to another Admission")
        assert_dataset_contract_set(payload.get("dataset_contracts"), dataset_contracts)
        if payload.get("policy") != policy:
            raise ValueError("Skeleton resume policy differs")
        validate_and_load_selected_state(model, payload)
        optimizer.load_state_dict(payload["optimizer"])
        completed_step = int(payload.get("step", -1))
        best_step = payload.get("best_step")
        best_score = float(payload.get("best_score", math.inf))
        validations_without_improvement = int(
            payload.get("validations_without_improvement", 0)
        )
        resume_rng = payload.get("rng_state")
        if not isinstance(resume_rng, Mapping):
            raise ValueError("Skeleton resume RNG state is missing")
    maximum_steps = int(policy["steps"])
    if not 0 <= completed_step < maximum_steps:
        raise ValueError("Skeleton resume step is outside the training schedule")

    precision = str(training.get("precision", "bf16")).lower()
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    max_grad_norm = float(training.get("max_grad_norm", 1.0))
    log_every = int(training.get("log_every_steps", 10))
    eval_every = int(training.get("eval_every_steps", 100))
    save_every = int(training.get("save_every_steps", 100))
    writer, tensorboard_status = _tensorboard_writer(run_dir, training)

    def checkpoint_payload(step: int) -> dict[str, Any]:
        return {
            "schema": SKELETON_PRETRAIN_CHECKPOINT_SCHEMA,
            "step": step,
            "model": selected_state_dict(model),
            "optimizer": optimizer.state_dict(),
            "model_config": model_cfg,
            "action_space": action_space.__dict__,
            "dataset_contracts": dataset_contracts,
            "dataset_admission_file_sha256": admission_sha256,
            "policy": policy,
            "selected_state_contract": state_contract,
            "trainable_parameter_names": list(trainable_names),
            "source_balance": source_balance,
            "best_step": best_step,
            "best_score": best_score,
            "validations_without_improvement": validations_without_improvement,
            "rng_state": _rng_state(),
        }

    current_epoch = completed_step // batches_per_epoch
    batch_offset = completed_step % batches_per_epoch
    train_loader = _make_train_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        seed=seed,
        epoch=current_epoch,
        sample_weights=sample_weights,
    )
    iterator = iter(train_loader)
    for _ in range(batch_offset):
        next(iterator)
    if resume_rng is not None:
        _restore_rng_state(resume_rng)

    start_wall = time.monotonic()
    run_start_step = completed_step
    stopped_early = False
    final_validation: dict[str, float] = {}
    try:
        for step in range(completed_step + 1, maximum_steps + 1):
            if warmup_steps > 0 and step <= warmup_steps:
                scale = max(step / warmup_steps, 1.0e-3)
            else:
                denominator = max(maximum_steps - warmup_steps, 1)
                progress = min(max((step - warmup_steps) / denominator, 0.0), 1.0)
                scale = 0.5 * (1.0 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = (
                    learning_rate
                    * scale
                    * float(group.get("lr_multiplier", 1.0))
                )
            try:
                raw = next(iterator)
            except StopIteration:
                current_epoch += 1
                train_loader = _make_train_loader(
                    train_dataset,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    pin_memory=device.type == "cuda",
                    seed=seed,
                    epoch=current_epoch,
                    sample_weights=sample_weights,
                )
                iterator = iter(train_loader)
                raw = next(iterator)
            batch = production_train._move(raw, device)
            _set_train_mode(model)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_enabled,
            ):
                loss, metrics = model.compute_skeleton_pretrain_losses(
                    batch,
                    operation_weight=float(policy["operation_weight"]),
                    pointer_weight=float(policy["pointer_weight"]),
                    topk_boundary=int(policy["topk_boundary"]),
                    topk_margin=float(policy["topk_margin"]),
                    pointer_topk_weight=float(policy["pointer_topk_weight"]),
                    pair_topk_weight=float(policy["pair_topk_weight"]),
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite Skeleton loss at step {step}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, max_grad_norm
            )
            if not math.isfinite(float(grad_norm)):
                raise FloatingPointError(f"non-finite Skeleton gradient at step {step}")
            optimizer.step()
            elapsed = max(time.monotonic() - start_wall, 1.0e-9)
            rate = (step - run_start_step) / elapsed
            record = {
                "schema": "cad_vla_flow.skeleton_pretrain_event.v1",
                "event": "train",
                "step": step,
                "progress": step / maximum_steps,
                "steps_per_hour": rate * 3600.0,
                "eta_seconds": (maximum_steps - step) / rate if rate > 0 else None,
                "lr": float(optimizer.param_groups[0]["lr"]),
                **{f"train/{key}": float(value) for key, value in metrics.items()},
                "train/grad_norm": float(grad_norm),
            }
            _append_jsonl(metrics_path, record)
            _write_tensorboard(writer, record, step)
            if step == 1 or step % log_every == 0:
                print(json.dumps(record, ensure_ascii=False), flush=True)

            must_evaluate = step % eval_every == 0 or step == maximum_steps
            if must_evaluate:
                final_validation = _evaluate(
                    model,
                    val_loader,
                    device,
                    policy,
                    maximum_batches=validation_batches,
                    seed=validation_seed,
                    autocast_enabled=autocast_enabled,
                    autocast_dtype=autocast_dtype,
                )
                score = _score(final_validation)
                improved = score < best_score
                if improved:
                    best_score = score
                    best_step = step
                    validations_without_improvement = 0
                else:
                    validations_without_improvement += 1
                validation_record = {
                    "schema": "cad_vla_flow.skeleton_pretrain_event.v1",
                    "event": "validation",
                    "step": step,
                    "val/checkpoint_selection_score": score,
                    **final_validation,
                }
                _append_jsonl(metrics_path, validation_record)
                _write_tensorboard(writer, validation_record, step)
                print(json.dumps(validation_record, ensure_ascii=False), flush=True)
                if improved:
                    _atomic_torch_save(
                        checkpoint_payload(step), run_dir / "best_skeleton.pt"
                    )
                    _atomic_json(
                        run_dir / "best_skeleton_validation.json",
                        {
                            "schema": "cad_vla_flow.direct_skeleton_pretrain_best.v1",
                            "step": step,
                            "score": score,
                            "lower_is_better": True,
                            "metrics": final_validation,
                            "checkpoint": (run_dir / "best_skeleton.pt").as_posix(),
                        },
                    )
                patience = int(policy["early_stopping_evaluations"])
                if (
                    patience > 0
                    and step >= int(policy["minimum_steps"])
                    and validations_without_improvement >= patience
                ):
                    stopped_early = True
            if step % save_every == 0 or must_evaluate:
                _atomic_torch_save(
                    checkpoint_payload(step), run_dir / "latest_skeleton.pt"
                )
            if stopped_early:
                completed_step = step
                break
            completed_step = step
    finally:
        if writer is not None:
            writer.close()

    _atomic_torch_save(
        checkpoint_payload(completed_step), run_dir / "final_skeleton.pt"
    )
    summary = {
        "schema": SUMMARY_SCHEMA,
        "status": "PASS",
        "steps": completed_step,
        "configured_steps": maximum_steps,
        "stopped_early": stopped_early,
        "best_step": best_step,
        "best_score": best_score,
        "best_checkpoint": (run_dir / "best_skeleton.pt").as_posix(),
        "final_checkpoint": (run_dir / "final_skeleton.pt").as_posix(),
        "train_rows": len(train_dataset),
        "val_rows": len(val_dataset),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable_parameters),
        "frozen_sonata": True,
        "skeleton_generation": "one_shot_no_ctmc",
        "tensorboard_status": tensorboard_status,
        "final_validation": final_validation,
        "dataset_admission_file_sha256": admission_sha256,
    }
    _atomic_json(run_dir / "skeleton_training_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
