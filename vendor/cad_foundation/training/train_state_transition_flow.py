"""Train a latent flow-matching next-state transition model."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from cad_foundation.data.trajectory_dataset import Fusion360TrajectoryDataset, trajectory_collate
from cad_foundation.models.state_transition_flow import (
    StateTransitionFlowTransformer,
    flow_matching_losses,
)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_value: str | Path, config_path: Path, must_exist: bool = False) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path

    candidates = [
        Path.cwd() / path,
        config_path.parent.parent / path,
        config_path.parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if must_exist:
        checked = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(f"Could not resolve {path_value}. Checked: {checked}")
    return candidates[0]


class MetricsLogger:
    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "metrics.jsonl"
        self.csv_path = self.log_dir / "metrics.csv"
        self.fieldnames = [
            "epoch",
            "step",
            "split",
            "velocity_mse",
            "endpoint_mse",
            "current_contrastive",
            "goal_contrastive",
            "pred_to_current_mse",
            "pred_to_next_mse",
            "pred_to_goal_mse",
            "nearest_current_rate",
            "nearest_next_rate",
            "nearest_goal_rate",
            "current_contrastive_active_rate",
            "goal_contrastive_active_rate",
            "self_correction_rate",
            "self_correction_active_rate",
            "total",
        ]
        if not self.csv_path.exists():
            with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=self.fieldnames).writeheader()

    def write(self, epoch: int, step: int, split: str, metrics: dict[str, float]) -> None:
        row = {
            "epoch": epoch,
            "step": step,
            "split": split,
            **{key: metrics.get(key) for key in self.fieldnames if key not in {"epoch", "step", "split"}},
        }
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


def make_loader(
    manifest_path: Path,
    project_root: Path,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    dataset = Fusion360TrajectoryDataset(manifest_path=manifest_path, project_root=project_root)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=trajectory_collate,
        drop_last=shuffle,
    )


def build_model(config: dict[str, Any], config_path: Path) -> StateTransitionFlowTransformer:
    model_cfg = config.get("model", {})
    pretrained_cfg = config.get("pretrained", {})
    siglip_path = resolve_path(pretrained_cfg["siglip"], config_path, must_exist=True)
    return StateTransitionFlowTransformer(
        siglip_path=siglip_path,
        num_state_tokens=int(model_cfg.get("num_state_tokens", 32)),
        latent_dim=int(model_cfg.get("latent_dim", 768)),
        depth=int(model_cfg.get("depth", 8)),
        num_heads=int(model_cfg.get("num_heads", 8)),
        mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        freeze_text_encoder=bool(model_cfg.get("freeze_text_encoder", True)),
        time_embed_scale=float(model_cfg.get("time_embed_scale", 1000.0)),
        zero_init_output=bool(model_cfg.get("zero_init_output", True)),
    )


def batch_to_device(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        batch["r_t"].to(device, non_blocking=True),
        batch["r_next"].to(device, non_blocking=True),
        batch["r_goal"].to(device, non_blocking=True),
    )


def scheduled_value(schedule_cfg: dict[str, Any], epoch: int, epochs: int) -> float:
    if not schedule_cfg:
        return 0.0
    start_epoch = int(schedule_cfg.get("start_epoch", max(1, int(epochs * 0.6))))
    end_epoch = int(schedule_cfg.get("end_epoch", epochs))
    final_value = float(schedule_cfg.get("final", 0.0))
    if epoch < start_epoch:
        return 0.0
    if end_epoch <= start_epoch:
        return final_value
    progress = min(1.0, max(0.0, (epoch - start_epoch) / (end_epoch - start_epoch)))
    return final_value * progress


def compute_losses(
    model: StateTransitionFlowTransformer,
    batch: dict[str, Any],
    device: torch.device,
    loss_cfg: dict[str, Any],
    self_correction_rate: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    current, next_tokens, goal = batch_to_device(batch, device)
    return flow_matching_losses(
        model=model,
        current=current,
        next_tokens=next_tokens,
        goal=goal,
        condition_text=batch["condition_text"],
        velocity_weight=float(loss_cfg.get("velocity_mse", 1.0)),
        endpoint_weight=float(loss_cfg.get("endpoint_mse", 0.5)),
        current_contrastive_weight=float(loss_cfg.get("current_contrastive", 0.2)),
        goal_contrastive_weight=float(loss_cfg.get("goal_contrastive", 0.5)),
        contrastive_margin=float(loss_cfg.get("contrastive_margin", 1.0e-3)),
        contrastive_mask_threshold=float(loss_cfg.get("contrastive_mask_threshold", 1.0e-4)),
        flow_noise_scale=float(loss_cfg.get("flow_noise_scale", 0.0)),
        self_correction_rate=self_correction_rate,
        self_correction_steps=int(loss_cfg.get("self_correction_steps", 4)),
        self_correction_noise_scale=float(loss_cfg.get("self_correction_noise_scale", 0.0)),
    )


@torch.no_grad()
def evaluate(
    model: StateTransitionFlowTransformer,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: dict[str, Any],
    precision: str,
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
            _, metrics = compute_losses(model, batch, device, loss_cfg, self_correction_rate=0.0)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        count += 1

    return {key: value / max(count, 1) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: StateTransitionFlowTransformer,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    config: dict[str, Any],
    save_optimizer: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "step": step,
        "model": model.state_dict(),
        "config": config,
    }
    if save_optimizer:
        checkpoint["optimizer"] = optimizer.state_dict()

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_checkpoint(
    path: Path,
    model: StateTransitionFlowTransformer,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[int, int]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint.get("epoch", 0)), int(checkpoint.get("step", 0))


def cleanup_old_epoch_checkpoints(checkpoint_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return

    checkpoints: list[tuple[int, Path]] = []
    for path in checkpoint_dir.glob("checkpoint_epoch_*.pt"):
        try:
            epoch = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        checkpoints.append((epoch, path))

    checkpoints.sort()
    for _, path in checkpoints[:-keep_last]:
        path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/state_transition_flow.yaml"))
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    training_cfg = config.get("training", {})
    loss_cfg = config.get("losses", {})
    self_correction_cfg = config.get("self_correction", {})

    transition_train = resolve_path(paths_cfg["transition_train"], config_path, must_exist=True)
    transition_test = resolve_path(paths_cfg["transition_test"], config_path, must_exist=True)
    runs_dir = resolve_path(paths_cfg.get("runs_dir", "runs"), config_path)
    project_root = Path.cwd()

    batch_size = args.batch_size or int(training_cfg.get("batch_size", 32))
    num_workers = args.num_workers if args.num_workers >= 0 else int(training_cfg.get("num_workers", 4))
    epochs = int(training_cfg.get("epochs", 100))
    lr = float(training_cfg.get("lr", 1.0e-4))
    weight_decay = float(training_cfg.get("weight_decay", 0.05))
    precision = str(training_cfg.get("precision", "bf16")).lower()
    log_every = int(training_cfg.get("log_every", 20))
    eval_every = int(training_cfg.get("eval_every", 1))
    eval_max_batches = int(training_cfg.get("eval_max_batches", 50))
    max_train_steps = args.max_train_steps or int(training_cfg.get("max_train_steps", 0))
    save_every = int(training_cfg.get("save_every", 5))
    keep_last = int(training_cfg.get("keep_last", 2))
    save_optimizer = bool(training_cfg.get("save_optimizer", True))

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader = make_loader(transition_train, project_root, batch_size, num_workers, shuffle=True)
    val_loader = make_loader(transition_test, project_root, batch_size, num_workers, shuffle=False)

    model = build_model(config, config_path).to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=lr, weight_decay=weight_decay)
    checkpoint_name = str(training_cfg.get("checkpoint_name", "state_transition_flow"))
    checkpoint_dir = runs_dir / checkpoint_name
    metrics_logger = MetricsLogger(checkpoint_dir)
    start_epoch = 1
    global_step = 0

    if args.resume is not None:
        resume_path = resolve_path(args.resume, config_path, must_exist=True)
        resumed_epoch, global_step = load_checkpoint(resume_path, model, optimizer)
        start_epoch = resumed_epoch + 1
        print(f"resumed_from={resume_path} epoch={resumed_epoch} step={global_step}")

    print(json.dumps(
        {
            "device": str(device),
            "train_transitions": len(train_loader.dataset),
            "val_transitions": len(val_loader.dataset),
            "batch_size": batch_size,
            "num_workers": num_workers,
            "sequence_length": model.sequence_length,
            "num_state_tokens": model.num_state_tokens,
            "latent_dim": model.latent_dim,
            "checkpoint_dir": str(checkpoint_dir),
            "start_epoch": start_epoch,
            "save_every": save_every,
            "keep_last": keep_last,
            "save_optimizer": save_optimizer,
            "self_correction": self_correction_cfg,
        },
        ensure_ascii=False,
        indent=2,
    ))

    if args.dry_run:
        batch = next(iter(train_loader))
        with torch.no_grad():
            _, metrics = compute_losses(model, batch, device, loss_cfg, self_correction_rate=0.0)
        print(json.dumps(
            {
                "dry_run_metrics": metrics,
                "r_t_shape": list(batch["r_t"].shape),
                "r_next_shape": list(batch["r_next"].shape),
                "r_goal_shape": list(batch["r_goal"].shape),
                "example_condition_text": batch["condition_text"][0],
            },
            ensure_ascii=False,
            indent=2,
        ))
        return

    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    remaining_epochs = max(0, epochs - start_epoch + 1)
    total_steps = max_train_steps or remaining_epochs * len(train_loader)
    progress = tqdm(total=total_steps, desc="state_transition_flow", dynamic_ncols=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running: dict[str, float] = {}
        running_count = 0
        epoch_running: dict[str, float] = {}
        epoch_running_count = 0
        self_correction_rate = scheduled_value(self_correction_cfg, epoch, epochs)

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                loss, metrics = compute_losses(model, batch, device, loss_cfg, self_correction_rate)

            if not math.isfinite(loss.detach().float().item()):
                raise FloatingPointError(f"Non-finite loss at step {global_step}: {metrics}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=float(training_cfg.get("grad_clip", 1.0)))
            optimizer.step()

            global_step += 1
            running_count += 1
            epoch_running_count += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value
                epoch_running[key] = epoch_running.get(key, 0.0) + value

            if global_step % log_every == 0:
                averaged = {key: value / running_count for key, value in running.items()}
                progress.set_postfix({key: f"{value:.5f}" for key, value in averaged.items()})
                running.clear()
                running_count = 0

            progress.update(1)
            if max_train_steps and global_step >= max_train_steps:
                break

        train_epoch_metrics = {
            key: value / max(epoch_running_count, 1) for key, value in epoch_running.items()
        }
        metrics_logger.write(epoch, global_step, "train", train_epoch_metrics)

        if epoch % eval_every == 0:
            metrics = evaluate(model, val_loader, device, loss_cfg, precision, eval_max_batches)
            metrics_logger.write(epoch, global_step, "val", metrics)
            print(f"\nepoch={epoch} val=" + json.dumps(metrics, ensure_ascii=False))

        save_checkpoint(
            checkpoint_dir / "latest.pt",
            model,
            optimizer,
            epoch,
            global_step,
            config,
            save_optimizer=save_optimizer,
        )
        if save_every > 0 and epoch % save_every == 0:
            save_checkpoint(
                checkpoint_dir / f"checkpoint_epoch_{epoch}.pt",
                model,
                optimizer,
                epoch,
                global_step,
                config,
                save_optimizer=save_optimizer,
            )
            cleanup_old_epoch_checkpoints(checkpoint_dir, keep_last)

        if max_train_steps and global_step >= max_train_steps:
            break

    progress.close()
    print(f"saved_latest={checkpoint_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
