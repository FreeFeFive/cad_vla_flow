from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except (ImportError, ModuleNotFoundError):
    SummaryWriter = None

from cad_foundation.data.inverse_dynamics_dataset import (
    PROFILE_CURVE_SLOTS,
    Fusion360InverseDynamicsDataset,
    geometry_tokenizer_collate,
)
from cad_foundation.models.typed_fsq_geometry import TypedFSQGeometryTokenizer
from cad_foundation.training.train_inverse_dynamics_head import (
    apply_feature_grammar_curve_indices,
    build_curve_vocab,
    load_config,
    load_jsonl,
    resolve_path,
    sampled_curve_loss_and_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain the typed FSQ geometry tokenizer.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=("ae_warmup", "fsq"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--run-dir", type=Path)
    return parser.parse_args()


def build_tokenizer(config: dict[str, Any], curve_vocab: dict[str, dict[str, int]]) -> TypedFSQGeometryTokenizer:
    model_cfg = config["model"]
    apply_feature_grammar_curve_indices(model_cfg, curve_vocab["type"])
    cfg = model_cfg.get("typed_fsq_geometry") or {}
    if not bool(cfg.get("enabled", False)):
        raise ValueError("model.typed_fsq_geometry.enabled must be true")
    return TypedFSQGeometryTokenizer(
        curve_slots=int((model_cfg.get("profile_curve") or {}).get("slots", PROFILE_CURVE_SLOTS)),
        theta_dim=5,
        sketch_dim=int(cfg.get("sketch_dim", 12)),
        local_param_dim=int((model_cfg.get("profile_curve") or {}).get("local_param_dim", 7)),
        levels=cfg.get("levels", [8, 5, 5, 5]),
        hidden_dim=int(cfg.get("tokenizer_hidden_dim", 256)),
        type_vocab_size=len(curve_vocab["type"]),
        type_embedding_dim=int(cfg.get("type_embedding_dim", 32)),
        type_indices=dict(cfg.get("curve_type_indices") or {}),
        execution_tokens=int(cfg.get("execution_tokens", 1)),
        plane_tokens=int(cfg.get("plane_tokens", 2)),
        bbox_tokens=int(cfg.get("bbox_tokens", 1)),
        curve_tokens_per_slot=int(cfg.get("curve_tokens_per_slot", 2)),
        coordinate_scale=float(cfg.get("coordinate_scale", 10.0)),
        theta_scale=float(cfg.get("theta_scale", 10.0)),
        theta_angle_scale=float(cfg.get("theta_angle_scale", 1.0)),
        radius_max_norm=float(cfg.get("radius_max_norm", 1.5)),
        min_bbox_size=float(cfg.get("min_bbox_size", 1.0e-4)),
        dropout=float(cfg.get("dropout", 0.1)),
    )


def curve_type_ids(
    labels: list[list[str]],
    curve_vocab: dict[str, dict[str, int]],
    device: torch.device,
) -> torch.Tensor:
    mapping = curve_vocab["type"]
    none_id = int(mapping.get("<none>", 0))
    return torch.tensor(
        [[int(mapping.get(str(value), none_id)) for value in row] for row in labels],
        dtype=torch.long,
        device=device,
    )


def masked_smooth_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    if not bool(mask.any().item()):
        return prediction.sum() * 0.0
    return F.smooth_l1_loss(prediction.float()[mask], target.float()[mask])


def reconstruction_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    *,
    weights: dict[str, Any],
    curve_vocab: dict[str, dict[str, int]],
) -> tuple[torch.Tensor, dict[str, float]]:
    theta_mask = batch["theta_mask"].bool()
    sketch_mask = batch["geometry_mask"][..., : outputs["sketch"].shape[-1]].bool()
    bbox_mask = batch["profile_bbox_local_mask"].bool()
    curve_mask = batch["profile_curve_param_local_mask"].bool()
    curve_mask = curve_mask & batch["profile_curve_valid_mask"].bool().unsqueeze(-1)
    theta = masked_smooth_l1(
        outputs["decoded_theta_canonical"],
        outputs["target_theta_canonical"],
        theta_mask,
    )
    sketch = masked_smooth_l1(
        outputs["decoded_sketch_canonical"],
        outputs["target_sketch_canonical"],
        sketch_mask,
    )
    bbox = masked_smooth_l1(
        outputs["decoded_bbox_canonical"],
        outputs["target_bbox_canonical"],
        bbox_mask,
    )
    curve = masked_smooth_l1(
        outputs["curve_params_relative"],
        outputs["target_curve_relative"],
        curve_mask,
    )
    raw_curve = masked_smooth_l1(
        outputs["curve_params_local"],
        batch["profile_curve_params_local"],
        curve_mask,
    )
    sampled_curve, sampled_metrics = sampled_curve_loss_and_metrics(
        outputs["curve_params_local"],
        batch["profile_curve_params_local"],
        batch["profile_curve_param_local_mask"],
        batch["profile_curve_valid_mask"],
        outputs["target_curve_type_ids"],
        curve_vocab["type"],
        num_samples=int(weights.get("sampled_curve_num_points", 32)),
    )
    total = (
        float(weights.get("theta", 0.25)) * theta
        + float(weights.get("sketch", 0.25)) * sketch
        + float(weights.get("bbox", 1.0)) * bbox
        + float(weights.get("curve_relative", 1.0)) * curve
        + float(weights.get("curve_local_aux", 0.05)) * raw_curve
        + float(weights.get("sampled_curve", 0.25)) * sampled_curve
    )
    pre_fsq = outputs["pre_fsq"].float()
    active = outputs["token_mask"].bool().unsqueeze(-1)
    if bool(active.any().item()):
        active_values = torch.tanh(pre_fsq)[active.expand_as(pre_fsq)].reshape(-1, pre_fsq.shape[-1])
        dimension_std = active_values.std(dim=0, unbiased=False)
        variance_floor = F.relu(float(weights.get("latent_std_floor", 0.25)) - dimension_std).mean()
    else:
        variance_floor = pre_fsq.sum() * 0.0
    total = total + float(weights.get("latent_variance", 0.01)) * variance_floor
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_theta_canonical": float(theta.detach().item()),
        "loss_sketch_canonical": float(sketch.detach().item()),
        "loss_bbox_canonical": float(bbox.detach().item()),
        "loss_curve_relative": float(curve.detach().item()),
        "loss_curve_local_aux": float(raw_curve.detach().item()),
        "loss_sampled_curve": float(sampled_curve.detach().item()),
        "loss_latent_variance_floor": float(variance_floor.detach().item()),
    }
    metrics.update({f"sampled/{key}": value for key, value in sampled_metrics.items()})
    return total, metrics


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def forward_batch(
    model: TypedFSQGeometryTokenizer,
    batch: dict[str, Any],
    curve_vocab: dict[str, dict[str, int]],
    *,
    quantize: bool,
) -> dict[str, torch.Tensor]:
    type_ids = curve_type_ids(batch["profile_curve_types"], curve_vocab, batch["theta"].device)
    outputs = model(
        theta=batch["theta"],
        theta_mask=batch["theta_mask"],
        sketch=batch["geometry"][..., : model.sketch_dim],
        sketch_mask=batch["geometry_mask"][..., : model.sketch_dim],
        bbox_local=batch["profile_bbox_local"],
        bbox_local_mask=batch["profile_bbox_local_mask"],
        curve_params_local=batch["profile_curve_params_local"],
        curve_param_local_mask=batch["profile_curve_param_local_mask"],
        curve_type_ids=type_ids,
        curve_valid_mask=batch["profile_curve_valid_mask"],
        quantize=quantize,
    )
    outputs["target_curve_type_ids"] = type_ids
    return outputs


@torch.no_grad()
def evaluate(
    model: TypedFSQGeometryTokenizer,
    loader: DataLoader,
    curve_vocab: dict[str, dict[str, int]],
    device: torch.device,
    *,
    quantize: bool,
    weights: dict[str, Any],
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    occupancy = torch.zeros(model.total_tokens, model.codebook_size, dtype=torch.long, device=device)
    for batch_index, raw_batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch = move_batch(raw_batch, device)
        outputs = forward_batch(model, batch, curve_vocab, quantize=quantize)
        _, metrics = reconstruction_loss(outputs, batch, weights=weights, curve_vocab=curve_vocab)
        positions = torch.arange(model.total_tokens, device=device).view(1, -1) * model.codebook_size
        active = outputs["token_mask"].bool()
        flat = (outputs["token_indices"].long() + positions)[active]
        occupancy += torch.bincount(
            flat,
            minlength=model.total_tokens * model.codebook_size,
        ).reshape_as(occupancy)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        count += 1
    result = {f"val/{key}": value / max(count, 1) for key, value in totals.items()}
    active_ratio = (occupancy > 0).float().mean(dim=-1)
    result["val/fsq_position_active_ratio_mean"] = float(active_ratio.mean().item())
    result["val/fsq_position_active_ratio_min"] = float(active_ratio.min().item())
    result["val/fsq_global_active_ratio"] = float((occupancy.sum(dim=0) > 0).float().mean().item())
    totals_per_position = occupancy.sum(dim=-1, keepdim=True)
    valid_positions = totals_per_position.squeeze(-1) > 0
    probabilities = occupancy.float() / totals_per_position.clamp_min(1)
    entropy = -(probabilities * probabilities.clamp_min(1.0e-12).log()).sum(dim=-1)
    perplexity = entropy.exp()
    max_share = probabilities.max(dim=-1).values
    if bool(valid_positions.any().item()):
        result["val/fsq_position_perplexity_mean"] = float(perplexity[valid_positions].mean().item())
        result["val/fsq_position_perplexity_min"] = float(perplexity[valid_positions].min().item())
        result["val/fsq_position_max_code_share_mean"] = float(max_share[valid_positions].mean().item())
        result["val/fsq_position_max_code_share_max"] = float(max_share[valid_positions].max().item())
    global_counts = occupancy.sum(dim=0).float()
    global_probabilities = global_counts / global_counts.sum().clamp_min(1.0)
    result["val/fsq_global_perplexity"] = float(
        (-(global_probabilities * global_probabilities.clamp_min(1.0e-12).log()).sum()).exp().item()
    )
    result["val/fsq_global_max_code_share"] = float(global_probabilities.max().item())
    return result


def atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config["paths"]
    tokenizer_cfg = config.get("fsq_tokenizer_training") or {}
    phase_cfg = tokenizer_cfg.get(args.phase) or {}
    seed = int(tokenizer_cfg.get("seed", 17))
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    train_manifest = resolve_path(
        tokenizer_cfg.get("train_manifest", paths_cfg["inverse_train"]),
        config_path,
        must_exist=True,
    )
    val_manifest = resolve_path(
        tokenizer_cfg.get("val_manifest", paths_cfg["inverse_test"]),
        config_path,
        must_exist=True,
    )
    train_rows = load_jsonl(train_manifest)
    curve_vocab = build_curve_vocab(train_rows)
    model = build_tokenizer(config, curve_vocab).to(device)
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        state = checkpoint.get("typed_fsq_geometry_tokenizer_state_dict", checkpoint.get("model"))
        if not isinstance(state, dict):
            raise ValueError(f"No typed FSQ tokenizer state in {args.resume}")
        model.load_state_dict(state, strict=True)
        if str(checkpoint.get("phase", "")) == args.phase:
            start_step = int(checkpoint.get("step", 0))
    batch_size = int(args.batch_size or phase_cfg.get("batch_size", tokenizer_cfg.get("batch_size", 128)))
    num_workers = int(args.num_workers if args.num_workers is not None else tokenizer_cfg.get("num_workers", 4))
    max_steps = int(args.max_train_steps or phase_cfg.get("max_train_steps", 4000))
    run_dir = args.run_dir or Path(tokenizer_cfg.get("run_dir", "runs/typed_fsq_geometry_tokenizer_v6"))
    if not run_dir.is_absolute():
        run_dir = resolve_path(run_dir, config_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = Fusion360InverseDynamicsDataset(
        train_manifest,
        Path.cwd(),
        load_latents=False,
        metadata_profile="none",
    )
    val_dataset = Fusion360InverseDynamicsDataset(
        val_manifest,
        Path.cwd(),
        load_latents=False,
        metadata_profile="none",
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=geometry_tokenizer_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=geometry_tokenizer_collate,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(phase_cfg.get("lr", 2.0e-4)),
        betas=tuple(float(value) for value in phase_cfg.get("betas", [0.9, 0.95])),
        weight_decay=float(phase_cfg.get("weight_decay", 0.01)),
    )
    quantize = args.phase == "fsq"
    weights = dict(tokenizer_cfg.get("loss_weights") or {})
    log_every = max(1, int(tokenizer_cfg.get("log_every", 20)))
    eval_every = max(1, int(tokenizer_cfg.get("eval_every", 500)))
    save_every = max(1, int(tokenizer_cfg.get("save_every", 500)))
    writer = SummaryWriter(str(run_dir / "tensorboard" / args.phase)) if SummaryWriter is not None else None
    progress = tqdm(total=max_steps, initial=min(start_step, max_steps), desc=f"typed_fsq_{args.phase}")
    step = start_step
    epoch = 0
    latest_val_metrics: dict[str, float] = {}
    while step < max_steps:
        model.train()
        for raw_batch in train_loader:
            if step >= max_steps:
                break
            batch = move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = forward_batch(model, batch, curve_vocab, quantize=quantize)
            loss, metrics = reconstruction_loss(outputs, batch, weights=weights, curve_vocab=curve_vocab)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite tokenizer loss at step {step}: {metrics}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(phase_cfg.get("max_grad_norm", 1.0)),
                error_if_nonfinite=True,
            )
            if not bool(torch.isfinite(grad_norm).item()):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f"Non-finite FSQ tokenizer gradient at step {step}")
            optimizer.step()
            step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{metrics['loss_total']:.4f}")
            if writer is not None and step % log_every == 0:
                for key, value in metrics.items():
                    writer.add_scalar(f"train/{key}", value, step)
            if step % eval_every == 0 or step == max_steps:
                val_metrics = evaluate(
                    model,
                    val_loader,
                    curve_vocab,
                    device,
                    quantize=quantize,
                    weights=weights,
                    max_batches=int(tokenizer_cfg.get("eval_max_batches", 50)),
                )
                latest_val_metrics = dict(val_metrics)
                print(json.dumps({"step": step, **val_metrics}, sort_keys=True))
                with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"phase": args.phase, "step": step, **val_metrics}, sort_keys=True) + "\n")
                if writer is not None:
                    for key, value in val_metrics.items():
                        writer.add_scalar(key, value, step)
            if step % save_every == 0 or step == max_steps:
                payload = {
                    "checkpoint_format_version": 6,
                    "phase": args.phase,
                    "step": step,
                    "epoch": epoch,
                    "typed_fsq_geometry_tokenizer_state_dict": model.state_dict(),
                    "typed_fsq_geometry_config": config["model"]["typed_fsq_geometry"],
                    "curve_vocab": curve_vocab,
                    "optimizer": optimizer.state_dict(),
                    "validation_metrics": latest_val_metrics,
                }
                atomic_save(payload, run_dir / f"{args.phase}_step_{step:08d}.pt")
                atomic_save(payload, run_dir / f"{args.phase}_latest.pt")
        epoch += 1
    progress.close()
    if writer is not None:
        writer.close()
    print(f"saved_latest={run_dir / f'{args.phase}_latest.pt'}")


if __name__ == "__main__":
    main()
