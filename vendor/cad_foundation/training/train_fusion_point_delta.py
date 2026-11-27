"""Train the point-only, sequential Fusion CAD-VLA policy."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
import yaml

from cad_foundation.training.numerics import inspect_tensor_tree, safe_optimizer_step
from cad_foundation.training.train_cad_vla import (
    DistributedContext,
    append_jsonl,
    build_scheduler,
    cleanup_distributed,
    config_hash,
    is_fsdp,
    load_checkpoint,
    load_config,
    move_to_device,
    publish_latest,
    resolve_path,
    save_checkpoint,
    set_seed,
    setup_distributed,
    wrap_distributed,
)
from cad_foundation.vla.point_delta_dataset import (
    FusionPointDeltaDataset,
    FusionPointDeltaVocabulary,
    fusion_point_delta_collate,
)
from cad_foundation.vla.point_delta_model import (
    QwenSonataPointDeltaPolicy,
    compute_point_delta_policy_loss,
)
from cad_foundation.vla.qwen_model import _load_qwen_tokenizer
from cad_foundation.vla.region_metrics import PointRegionMetricAccumulator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train point-only Fusion CAD-VLA")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load --resume and run validation without updating model parameters.",
    )
    parser.add_argument("--eval-output", type=Path)
    parser.add_argument(
        "--eval-max-batches",
        type=int,
        help="Validation batches per mode; 0 evaluates the complete validation set.",
    )
    parser.add_argument(
        "--eval-modes",
        nargs="+",
        choices=("autonomous", "oracle"),
        help="Override validation.modes during --eval-only.",
    )
    return parser.parse_args()


def teacher_forcing_probability(step: int, cfg: dict[str, Any]) -> float:
    schedule = list(cfg.get("points") or [])
    if not schedule:
        return float(cfg.get("probability", 1.0))
    points = sorted((int(item[0]), float(item[1])) for item in schedule)
    if step <= points[0][0]:
        return points[0][1]
    for (left_step, left_value), (right_step, right_value) in zip(points, points[1:]):
        if step <= right_step:
            ratio = (step - left_step) / max(right_step - left_step, 1)
            return left_value + ratio * (right_value - left_value)
    return points[-1][1]


def _infinite_batches(
    loader: DataLoader,
    sampler: DistributedSampler | None,
    dataset: FusionPointDeltaDataset,
) -> Iterator[dict[str, Any]]:
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        yield from loader
        epoch += 1


def _build_dataset(
    config: dict[str, Any],
    config_path: Path,
    vocab: FusionPointDeltaVocabulary,
    tokenizer: Any,
    split: str,
) -> FusionPointDeltaDataset:
    data_cfg = config["data"]
    manifest = resolve_path(data_cfg[f"{split}_manifest"], config_path)
    maximum = data_cfg.get(f"max_{split}_rows")
    return FusionPointDeltaDataset(
        manifest,
        vocab,
        tokenizer=tokenizer,
        num_points=int(data_cfg.get("num_points", 4096)),
        max_text_tokens=int(data_cfg.get("max_text_tokens", 160)),
        seed=int(config["training"].get("seed", 20260726)),
        training=split == "train",
        positive_sample_fraction=float(data_cfg.get("positive_sample_fraction", 0.25)),
        goal_normal_threshold=float(data_cfg.get("goal_normal_threshold", 0.70)),
        prompt_template=str(
            data_cfg.get(
                "prompt_template",
                "Design instruction: {instruction}\n"
                "Previous operations: {history}\n"
                "Predict the next sketch-extrude operation.",
            )
        ),
        instruction_variant_mode=str(
            data_cfg.get("instruction_variant_mode", "random_train")
        ),
        max_rows=int(maximum) if maximum is not None else None,
    )


def _build_loaders(
    config: dict[str, Any],
    config_path: Path,
    vocab: FusionPointDeltaVocabulary,
    tokenizer: Any,
    ctx: DistributedContext,
    *,
    batch_size_override: int | None,
    workers_override: int | None,
) -> tuple[
    FusionPointDeltaDataset,
    FusionPointDeltaDataset,
    DataLoader,
    DataLoader,
    DistributedSampler | None,
    DistributedSampler | None,
]:
    data_cfg = config["data"]
    training_cfg = config["training"]
    batch_size = int(batch_size_override or training_cfg.get("batch_size_per_rank", 1))
    workers = int(
        workers_override if workers_override is not None else data_cfg.get("num_workers", 4)
    )
    train_dataset = _build_dataset(config, config_path, vocab, tokenizer, "train")
    val_dataset = _build_dataset(config, config_path, vocab, tokenizer, "val")
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=ctx.world_size,
            rank=ctx.rank,
            shuffle=True,
            seed=int(training_cfg.get("seed", 20260726)),
            drop_last=True,
        )
        if ctx.distributed
        else None
    )
    val_sampler = (
        DistributedSampler(
            val_dataset,
            num_replicas=ctx.world_size,
            rank=ctx.rank,
            shuffle=False,
            drop_last=False,
        )
        if ctx.distributed
        else None
    )
    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": ctx.device.type == "cuda",
        "collate_fn": fusion_point_delta_collate,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=True,
        **common,
    )
    val_loader = DataLoader(
        val_dataset,
        sampler=val_sampler,
        shuffle=False,
        drop_last=False,
        **common,
    )
    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        train_sampler,
        val_sampler,
    )


def build_point_delta_optimizer(
    model: nn.Module,
    cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    base_lr = float(cfg.get("lr", 1.0e-4))
    weight_decay = float(cfg.get("weight_decay", 0.1))
    factors = cfg.get("lr_factors") or {}
    groups: dict[tuple[str, bool], dict[str, Any]] = {}

    def family(name: str) -> str:
        lowered = name.lower()
        if "qwen" in lowered and "lora_" in lowered:
            return "qwen_lora"
        if "qwen" in lowered:
            return "qwen_backbone"
        if "sonata" in lowered:
            return "sonata"
        if any(
            token in lowered
            for token in (
                "point_projector",
                "coordinate_embedding",
                "surface_type_embedding",
                "delta_blocks",
                "point_resampler",
                "point_to_qwen",
            )
        ):
            return "point_adapters"
        if any(
            token in lowered
            for token in (
                "operation_head",
                "operation_embedding",
                "extent_head",
                "extent_embedding",
                "extent_transition",
            )
        ):
            return "action_decoder"
        if "location_decoder" in lowered:
            return "location_decoder"
        if "geometry_decoder" in lowered:
            return "geometry_decoder"
        return "policy_misc"

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        no_decay = (
            parameter.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "embedding" in name.lower()
        )
        group_name = family(name)
        key = (group_name, no_decay)
        group = groups.setdefault(
            key,
            {
                "params": [],
                "lr": base_lr * float(factors.get(group_name, 1.0)),
                "weight_decay": 0.0 if no_decay else weight_decay,
                "name": f"{group_name}:{'no_decay' if no_decay else 'decay'}",
            },
        )
        group["params"].append(parameter)
    if not groups:
        raise ValueError("The point-delta policy has no trainable parameters")
    return torch.optim.AdamW(
        list(groups.values()),
        lr=base_lr,
        betas=tuple(float(value) for value in cfg.get("betas", [0.9, 0.95])),
        eps=float(cfg.get("eps", 1.0e-8)),
    )


def _autocast_context(device: torch.device, precision: str):
    normalized = str(precision).lower()
    if device.type != "cuda" or normalized in {"fp32", "float32"}:
        return nullcontext()
    dtype = torch.bfloat16 if normalized in {"bf16", "bfloat16"} else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _new_metric_sums(
    device: torch.device,
    vocab: FusionPointDeltaVocabulary,
) -> dict[str, torch.Tensor]:
    output = {
        "samples": torch.zeros((), dtype=torch.float64, device=device),
        "batches": torch.zeros((), dtype=torch.float64, device=device),
        "operation_correct": torch.zeros((), dtype=torch.float64, device=device),
        "extent_correct": torch.zeros((), dtype=torch.float64, device=device),
        "axis_cosine_sum": torch.zeros((), dtype=torch.float64, device=device),
        "axis_count": torch.zeros((), dtype=torch.float64, device=device),
        "distance_relative_sum": torch.zeros((), dtype=torch.float64, device=device),
        "distance_count": torch.zeros((), dtype=torch.float64, device=device),
        "operation_entropy_sum": torch.zeros((), dtype=torch.float64, device=device),
    }
    for prefix, size in (
        ("operation_target", len(vocab.operations)),
        ("operation_correct_class", len(vocab.operations)),
        ("operation_predicted", len(vocab.operations)),
    ):
        for index in range(size):
            output[f"{prefix}_{index}"] = torch.zeros((), dtype=torch.float64, device=device)
    return output


def _accumulate_metrics(
    sums: dict[str, torch.Tensor],
    metrics: dict[str, torch.Tensor],
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    vocab: FusionPointDeltaVocabulary,
) -> None:
    samples = float(batch["operation_target"].shape[0])
    sample_tensor = torch.tensor(samples, dtype=torch.float64, device=outputs["operation_logits"].device)
    sums["samples"] += sample_tensor
    sums["batches"] += 1.0
    for name, value in metrics.items():
        if name == "samples":
            # The batch size was already added above. The loss function also
            # reports it for diagnostics, but adding it twice halves every
            # sample-normalized metric.
            continue
        if name in {
            "operation_correct",
            "extent_correct",
            "axis_cosine_sum",
            "axis_count",
            "distance_relative_sum",
            "distance_count",
        }:
            if name in sums:
                sums[name] += value.detach().double()
            continue
        key = name
        if key not in sums:
            sums[key] = torch.zeros((), dtype=torch.float64, device=sample_tensor.device)
        sums[key] += value.detach().double() * sample_tensor

    operation_probability = torch.softmax(outputs["operation_logits"].detach().float(), dim=-1)
    sums["operation_entropy_sum"] += (
        -(operation_probability * operation_probability.clamp_min(1.0e-9).log()).sum(-1)
    ).sum().double()
    prediction = operation_probability.argmax(-1)
    target = batch["operation_target"]
    for index in range(len(vocab.operations)):
        target_mask = target == index
        sums[f"operation_target_{index}"] += target_mask.sum().double()
        sums[f"operation_correct_class_{index}"] += (
            (prediction == index) & target_mask
        ).sum().double()
        sums[f"operation_predicted_{index}"] += (prediction == index).sum().double()


def _reduce_and_finalize(
    sums: dict[str, torch.Tensor],
    vocab: FusionPointDeltaVocabulary,
) -> dict[str, float]:
    keys = sorted(sums)
    values = torch.stack([sums[key] for key in keys])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    reduced = {key: float(value.item()) for key, value in zip(keys, values)}
    samples = max(reduced.get("samples", 0.0), 1.0)
    batches = max(reduced.get("batches", 0.0), 1.0)
    report: dict[str, float] = {
        "samples": reduced.get("samples", 0.0),
        "operation_accuracy": reduced.get("operation_correct", 0.0) / samples,
        "extent_accuracy": reduced.get("extent_correct", 0.0) / samples,
        "axis_abs_cosine": reduced.get("axis_cosine_sum", 0.0)
        / max(reduced.get("axis_count", 0.0), 1.0),
        "distance_relative_error": reduced.get("distance_relative_sum", 0.0)
        / max(reduced.get("distance_count", 0.0), 1.0),
        "operation_entropy": reduced.get("operation_entropy_sum", 0.0) / samples,
    }
    for key, value in reduced.items():
        if key.startswith("loss_") or key.endswith("_iou") or key.endswith("_f1") or key.endswith("_rate"):
            report[key] = value / samples
    maximum_share = 0.0
    for index, name in enumerate(vocab.operations):
        target_count = reduced.get(f"operation_target_{index}", 0.0)
        predicted = reduced.get(f"operation_predicted_{index}", 0.0)
        report[f"operation_recall/{name}"] = (
            reduced.get(f"operation_correct_class_{index}", 0.0)
            / max(target_count, 1.0)
        )
        report[f"operation_predicted_share/{name}"] = predicted / samples
        maximum_share = max(maximum_share, predicted / samples)
    report["operation_max_predicted_share"] = maximum_share
    report["batches"] = batches
    return report


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    loss_cfg: dict[str, Any],
    vocab: FusionPointDeltaVocabulary,
    operation_weights: torch.Tensor,
    extent_weights: torch.Tensor,
    max_batches: int,
    teacher_forcing: float,
    precision: str,
    region_metrics_cfg: dict[str, Any] | None = None,
    show_progress: bool = False,
    description: str = "point_region_eval",
) -> dict[str, float]:
    model.eval()
    sums = _new_metric_sums(device, vocab)
    region_metrics = None
    if bool((region_metrics_cfg or {}).get("enabled", True)):
        region_metrics = PointRegionMetricAccumulator.from_config(
            device=device,
            cfg=region_metrics_cfg,
        )
    total_batches = len(loader)
    if max_batches > 0:
        total_batches = min(total_batches, max_batches)
    iterator = tqdm(
        loader,
        total=total_batches,
        disable=not show_progress,
        desc=description,
        leave=False,
    )
    for batch_index, batch_cpu in enumerate(iterator):
        if max_batches > 0 and batch_index >= max_batches:
            break
        batch = move_to_device(batch_cpu, device)
        with _autocast_context(device, precision):
            outputs = model(
                batch,
                teacher_forcing_probability=float(teacher_forcing),
                hard_conditioning=teacher_forcing <= 0.0,
            )
            loss, metrics = compute_point_delta_policy_loss(
                outputs,
                batch,
                loss_cfg,
                operation_class_weights=operation_weights,
                extent_class_weights=extent_weights,
            )
        metrics["loss_total"] = loss.detach()
        _accumulate_metrics(sums, metrics, outputs, batch, vocab)
        if region_metrics is not None:
            region_metrics.update(outputs, batch)
    report = _reduce_and_finalize(sums, vocab)
    if region_metrics is not None:
        report.update(region_metrics.compute())
    return report


def _write_resolved_config(
    path: Path,
    config: dict[str, Any],
    *,
    vocab_path: Path,
    model_info: dict[str, Any],
) -> None:
    payload = dict(config)
    payload["resolved"] = {
        "vocab": vocab_path.as_posix(),
        "model": model_info,
        "config_hash": config_hash(config),
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _write_evaluation_report(
    path: Path,
    *,
    checkpoint: Path,
    global_step: int,
    reports: dict[str, dict[str, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "cad_vla.fusion_point_delta_region_evaluation.v1",
        "checkpoint": checkpoint.as_posix(),
        "global_step": int(global_step),
        "modes": reports,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    table_path = path.with_suffix(".metrics.csv")
    with table_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mode", "metric", "value"))
        for mode, report in reports.items():
            for metric, value in sorted(report.items()):
                writer.writerow((mode, metric, value))


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    ctx = setup_distributed(args.device)
    try:
        training_cfg = config["training"]
        set_seed(int(training_cfg.get("seed", 20260726)), ctx.rank)
        max_steps = int(args.max_train_steps or training_cfg.get("max_train_steps", 150000))
        run_dir = (
            args.run_dir or resolve_path(config["paths"]["run_dir"], config_path)
        ).resolve()
        if ctx.is_main:
            run_dir.mkdir(parents=True, exist_ok=True)

        train_manifest = resolve_path(config["data"]["train_manifest"], config_path)
        configured_vocab = config["paths"].get("vocab")
        vocab_path = (
            resolve_path(configured_vocab, config_path)
            if configured_vocab
            else run_dir / "fusion_point_delta_vocab.json"
        )
        if vocab_path.exists():
            vocab = FusionPointDeltaVocabulary.load(vocab_path)
        else:
            vocab = FusionPointDeltaVocabulary.build(train_manifest)
            if ctx.is_main:
                vocab.save(vocab_path)
        if ctx.distributed:
            dist.barrier()

        backbone_cfg = config["model"]["backbone"]
        tokenizer = (
            None
            if str(backbone_cfg.get("type", "qwen")).lower() == "tiny"
            else _load_qwen_tokenizer(backbone_cfg)
        )
        (
            train_dataset,
            _,
            train_loader,
            val_loader,
            train_sampler,
            val_sampler,
        ) = _build_loaders(
            config,
            config_path,
            vocab,
            tokenizer,
            ctx,
            batch_size_override=args.batch_size,
            workers_override=args.num_workers,
        )
        model = QwenSonataPointDeltaPolicy(config["model"], vocab)
        raw_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        model_info = {
            **model.backbone_info(),
            "parameters": raw_parameters,
            "trainable_parameters": trainable_parameters,
        }
        distributed_cfg = config.get("distributed") or {}
        fsdp_ignored_modules: list[nn.Module] = []
        sonata_module = model.sonata
        if model.sonata.force_fp32:
            use_fsdp = (
                ctx.distributed
                and str(distributed_cfg.get("strategy", "fsdp")).lower() == "fsdp"
            )
            if use_fsdp:
                if not model.sonata.requires_fsdp_fp32_isolation:
                    raise ValueError(
                        "BF16 FSDP with official Sonata requires a fully frozen "
                        "Sonata backbone. Set model.sonata.freeze=true and "
                        "model.sonata.train_last_stages=0."
                    )
                fsdp_ignored_modules.append(model.sonata)
            else:
                model.sonata.prepare_for_execution(ctx.device)
        model = wrap_distributed(
            model,
            ctx,
            distributed_cfg,
            ignored_modules=fsdp_ignored_modules,
        )
        if fsdp_ignored_modules:
            # FSDP does not place ignored modules; move the replicated frozen
            # Sonata copy only after the sharded model has been initialized.
            sonata_module.prepare_for_execution(ctx.device)
        optimizer = build_point_delta_optimizer(model, config["optimizer"])
        scheduler = build_scheduler(optimizer, config.get("scheduler") or {}, max_steps)

        balance_cfg = config.get("class_balance") or {}
        operation_weights = torch.tensor(
            vocab.operation_weights(
                power=float(balance_cfg.get("power", 0.5)),
                maximum=float(balance_cfg.get("maximum", 5.0)),
            ),
            dtype=torch.float32,
            device=ctx.device,
        )
        extent_weights = torch.tensor(
            vocab.extent_weights(
                power=float(balance_cfg.get("power", 0.5)),
                maximum=float(balance_cfg.get("maximum", 5.0)),
            ),
            dtype=torch.float32,
            device=ctx.device,
        )
        if ctx.is_main and not args.eval_only:
            _write_resolved_config(
                run_dir / "config_resolved.yaml",
                config,
                vocab_path=vocab_path,
                model_info=model_info,
            )
            print(json.dumps({
                "event": "point_delta_training_start",
                "run_dir": run_dir.as_posix(),
                "train_rows": len(train_dataset),
                "model": model_info,
                "operations": dict(zip(vocab.operations, vocab.operation_counts)),
                "extent_types": dict(zip(vocab.extent_types, vocab.extent_counts)),
                "optimizer_groups": [
                    {
                        "name": group.get("name"),
                        "lr": group["lr"],
                        "weight_decay": group["weight_decay"],
                    }
                    for group in optimizer.param_groups
                ],
            }, ensure_ascii=False, indent=2))

        global_step = 0
        resume_path = args.resume
        if resume_path is not None:
            global_step = load_checkpoint(
                resume_path.resolve(),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                ctx=ctx,
                restore_optimizer=(
                    False
                    if args.eval_only
                    else bool(training_cfg.get("resume_optimizer", False))
                ),
            )
        precision = str(training_cfg.get("precision", "bf16"))
        loss_cfg = config.get("loss") or {}
        validation_cfg = config.get("validation") or {}

        if args.eval_only:
            if resume_path is None:
                raise ValueError("--eval-only requires --resume CHECKPOINT")
            modes = list(
                args.eval_modes
                or validation_cfg.get("modes")
                or ["autonomous", "oracle"]
            )
            max_batches = (
                int(args.eval_max_batches)
                if args.eval_max_batches is not None
                else int(training_cfg.get("val_max_batches", 50))
            )
            reports: dict[str, dict[str, float]] = {}
            for mode in modes:
                forcing = 1.0 if str(mode).lower() == "oracle" else 0.0
                reports[str(mode)] = evaluate(
                    model,
                    val_loader,
                    device=ctx.device,
                    loss_cfg=loss_cfg,
                    vocab=vocab,
                    operation_weights=operation_weights,
                    extent_weights=extent_weights,
                    max_batches=max_batches,
                    teacher_forcing=forcing,
                    precision=precision,
                    region_metrics_cfg=validation_cfg.get("region_metrics"),
                    show_progress=ctx.is_main,
                    description=f"region_eval_{mode}",
                )
                reports[str(mode)].update({
                    "record_type": f"val_{mode}",
                    "global_step": float(global_step),
                    "teacher_forcing_probability": forcing,
                })
            if ctx.is_main:
                output_path = (
                    args.eval_output.resolve()
                    if args.eval_output is not None
                    else resume_path.resolve().parent
                    / f"region_evaluation_step_{global_step:08d}.json"
                )
                _write_evaluation_report(
                    output_path,
                    checkpoint=resume_path.resolve(),
                    global_step=global_step,
                    reports=reports,
                )
                summary = {
                    mode: {
                        "operation_accuracy": report.get("operation_accuracy"),
                        "current_auprc": report.get("region/current/auprc"),
                        "current_oracle_k_iou": report.get(
                            "region/current/oracle_k/micro_iou"
                        ),
                        "goal_auprc": report.get("region/goal/auprc"),
                        "goal_oracle_k_iou": report.get(
                            "region/goal/oracle_k/micro_iou"
                        ),
                    }
                    for mode, report in reports.items()
                }
                print(json.dumps({
                    "event": "point_delta_region_evaluation_complete",
                    "output": output_path.as_posix(),
                    "metrics_csv": output_path.with_suffix(".metrics.csv").as_posix(),
                    "summary": summary,
                }, ensure_ascii=False, indent=2))
            return

        if args.dry_run:
            batch = move_to_device(next(iter(train_loader)), ctx.device)
            model.eval()
            with torch.no_grad(), _autocast_context(ctx.device, precision):
                outputs = model(batch, teacher_forcing_probability=1.0)
                loss, _ = compute_point_delta_policy_loss(
                    outputs,
                    batch,
                    loss_cfg,
                    operation_class_weights=operation_weights,
                    extent_class_weights=extent_weights,
                )
            if ctx.is_main:
                print(json.dumps({
                    "event": "dry_run_ok",
                    "loss": float(loss.detach().float().cpu().item()),
                    "operation_logits": list(outputs["operation_logits"].shape),
                    "point_logits": list(outputs["current_change_logits"].shape),
                }, ensure_ascii=False))
            return

        grad_accum = int(training_cfg.get("grad_accum_steps", 1))
        max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))
        log_every = int(training_cfg.get("log_every_steps", 10))
        eval_every = int(training_cfg.get("eval_every_steps", 500))
        save_every = int(training_cfg.get("save_every_steps", 2000))
        val_max_batches = int(training_cfg.get("val_max_batches", 50))
        check_outputs_every = int(training_cfg.get("check_outputs_every_steps", 25))
        check_optimizer_every = int(
            training_cfg.get("check_optimizer_state_every_steps", 100)
        )
        report_group_norms = bool(training_cfg.get("report_group_grad_norms", True))
        save_optimizer = bool(training_cfg.get("save_optimizer", False))
        tf_cfg = config.get("teacher_forcing") or {}
        metrics_path = run_dir / "metrics.jsonl"
        train_iterator = _infinite_batches(train_loader, train_sampler, train_dataset)
        optimizer.zero_grad(set_to_none=True)
        window = _new_metric_sums(ctx.device, vocab)
        started = time.time()
        progress = tqdm(
            total=max_steps,
            initial=global_step,
            disable=not ctx.is_main,
            desc="fusion_point_delta",
        )

        while global_step < max_steps:
            probability = teacher_forcing_probability(global_step, tf_cfg)
            for micro_step in range(grad_accum):
                batch = move_to_device(next(train_iterator), ctx.device)
                synchronize = micro_step == grad_accum - 1
                sync_context = (
                    nullcontext()
                    if synchronize or not hasattr(model, "no_sync")
                    else model.no_sync()
                )
                with sync_context, _autocast_context(ctx.device, precision):
                    outputs = model(
                        batch,
                        teacher_forcing_probability=probability,
                        hard_conditioning=False,
                    )
                    loss, metrics = compute_point_delta_policy_loss(
                        outputs,
                        batch,
                        loss_cfg,
                        operation_class_weights=operation_weights,
                        extent_class_weights=extent_weights,
                    )
                    scaled_loss = loss / grad_accum
                if check_outputs_every > 0 and (
                    global_step % check_outputs_every == 0
                ):
                    summary, details = inspect_tensor_tree(
                        {"outputs": outputs, "loss": loss},
                        name="point_delta",
                    )
                    if summary.found:
                        raise FloatingPointError(
                            f"Non-finite point-delta output: {summary.to_dict()} {details}"
                        )
                scaled_loss.backward()
                _accumulate_metrics(window, metrics, outputs, batch, vocab)

            numerical = safe_optimizer_step(
                model=model,
                optimizer=optimizer,
                max_grad_norm=max_grad_norm,
                device=ctx.device,
                is_fsdp=is_fsdp(model),
                context={
                    "rank": ctx.rank,
                    "global_step": global_step,
                    "sample_id": batch.get("sample_id"),
                },
                run_dir=run_dir,
                check_optimizer_state=(
                    check_optimizer_every > 0
                    and (global_step + 1) % check_optimizer_every == 0
                ),
                report_group_grad_norms=report_group_norms,
            )
            scheduler.step()
            global_step += 1
            progress.update(1)

            if log_every > 0 and global_step % log_every == 0:
                report = _reduce_and_finalize(window, vocab)
                report.update({
                    "record_type": "train",
                    "global_step": global_step,
                    "teacher_forcing_probability": probability,
                    "lr": float(max(group["lr"] for group in optimizer.param_groups)),
                    "elapsed_seconds": time.time() - started,
                    **numerical,
                })
                if ctx.is_main:
                    append_jsonl(metrics_path, report)
                    progress.set_postfix({
                        "loss": f"{report.get('loss_total', math.nan):.4f}",
                        "op": f"{report['operation_accuracy']:.3f}",
                        "iou": f"{report.get('current_mask_iou', math.nan):.3f}",
                    })
                window = _new_metric_sums(ctx.device, vocab)

            if eval_every > 0 and global_step % eval_every == 0:
                if val_sampler is not None:
                    val_sampler.set_epoch(global_step)
                modes = list(
                    (config.get("validation") or {}).get(
                        "modes",
                        ["autonomous", "oracle"],
                    )
                )
                for mode in modes:
                    forcing = 1.0 if str(mode).lower() == "oracle" else 0.0
                    report = evaluate(
                        model,
                        val_loader,
                        device=ctx.device,
                        loss_cfg=loss_cfg,
                        vocab=vocab,
                        operation_weights=operation_weights,
                        extent_weights=extent_weights,
                        max_batches=val_max_batches,
                        teacher_forcing=forcing,
                        precision=precision,
                        region_metrics_cfg=validation_cfg.get("region_metrics"),
                        show_progress=ctx.is_main,
                        description=f"val_{mode}",
                    )
                    report.update({
                        "record_type": f"val_{mode}",
                        "global_step": global_step,
                        "teacher_forcing_probability": forcing,
                    })
                    if ctx.is_main:
                        append_jsonl(metrics_path, report)
                model.train()

            if save_every > 0 and global_step % save_every == 0:
                checkpoint = run_dir / f"checkpoint_step_{global_step:08d}.pt"
                save_checkpoint(
                    checkpoint,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    ctx=ctx,
                    config=config,
                    vocab_path=vocab_path,
                    step=global_step,
                    save_optimizer=save_optimizer,
                )
                if ctx.is_main:
                    publish_latest(checkpoint, run_dir / "latest.pt")

        final_checkpoint = run_dir / "final.pt"
        save_checkpoint(
            final_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            ctx=ctx,
            config=config,
            vocab_path=vocab_path,
            step=global_step,
            save_optimizer=save_optimizer,
        )
        if ctx.is_main:
            publish_latest(final_checkpoint, run_dir / "latest.pt")
        progress.close()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
