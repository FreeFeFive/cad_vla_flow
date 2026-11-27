"""Train the point-cloud geometry state tokenizer."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from cad_foundation.data.state_dataset import Fusion360PointStateDataset, seed_worker, state_collate
from cad_foundation.models.state_tokenizer import GeometryStateTokenizer, chamfer_distance, latent_l2_loss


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
        self.fieldnames = ["epoch", "step", "split", "chamfer", "latent_l2", "total"]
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
    workspace_root: Path,
    point_cloud_dir: Path,
    num_points: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    dataset = Fusion360PointStateDataset(
        manifest_path=manifest_path,
        workspace_root=workspace_root,
        point_cloud_dir=point_cloud_dir,
        num_points=num_points,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=state_collate,
        worker_init_fn=seed_worker,
        drop_last=shuffle,
    )


def build_model(model_cfg: dict[str, Any]) -> GeometryStateTokenizer:
    return GeometryStateTokenizer(
        num_latent_tokens=int(model_cfg.get("num_latent_tokens", 32)),
        latent_dim=int(model_cfg.get("latent_dim", 768)),
        num_heads=int(model_cfg.get("num_heads", 8)),
        encoder_depth=int(model_cfg.get("encoder_depth", 4)),
        points_per_token=int(model_cfg.get("points_per_token", 64)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )


def compute_losses(
    model: GeometryStateTokenizer,
    points: torch.Tensor,
    loss_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    output = model(points)
    chamfer = chamfer_distance(
        output["reconstructed"],
        points,
        max_points=int(loss_cfg.get("chamfer_max_points", 1024)),
    )
    latent_l2 = latent_l2_loss(output["tokens"])

    total = (
        float(loss_cfg.get("chamfer", 1.0)) * chamfer
        + float(loss_cfg.get("latent_l2", 0.0)) * latent_l2
    )
    return total, {
        "chamfer": chamfer.detach().float().item(),
        "latent_l2": latent_l2.detach().float().item(),
        "total": total.detach().float().item(),
    }


@torch.no_grad()
def evaluate(
    model: GeometryStateTokenizer,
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
        points = batch["points"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
            _, metrics = compute_losses(model, points, loss_cfg)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        count += 1

    return {key: value / max(count, 1) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: GeometryStateTokenizer,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/state_tokenizer.yaml"))
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    loss_cfg = config.get("losses", {})
    training_cfg = config.get("training", {})

    manifest_train = resolve_path(paths_cfg["manifest_train"], config_path, must_exist=True)
    manifest_test = resolve_path(paths_cfg["manifest_test"], config_path, must_exist=True)
    point_cloud_dir = resolve_path(paths_cfg["point_cloud_dir"], config_path, must_exist=True)
    workspace_root = resolve_path(paths_cfg.get("workspace_root", "."), config_path)
    runs_dir = resolve_path(paths_cfg.get("runs_dir", "runs"), config_path)

    num_points = int(data_cfg.get("num_points", 2048))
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

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader = make_loader(
        manifest_train,
        workspace_root,
        point_cloud_dir,
        num_points,
        batch_size,
        num_workers,
        shuffle=True,
    )
    val_loader = make_loader(
        manifest_test,
        workspace_root,
        point_cloud_dir,
        num_points,
        batch_size,
        num_workers,
        shuffle=False,
    )

    model = build_model(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    checkpoint_dir = runs_dir / "state_tokenizer"
    metrics_logger = MetricsLogger(checkpoint_dir)

    print(json.dumps(
        {
            "device": str(device),
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "batch_size": batch_size,
            "num_workers": num_workers,
            "num_points": num_points,
            "num_latent_tokens": model.num_latent_tokens,
            "latent_dim": model.latent_dim,
            "num_output_points": model.num_output_points,
            "checkpoint_dir": str(checkpoint_dir),
        },
        ensure_ascii=False,
        indent=2,
    ))

    if args.dry_run:
        batch = next(iter(train_loader))
        points = batch["points"].to(device)
        with torch.no_grad():
            output = model(points)
            _, metrics = compute_losses(model, points, loss_cfg)
        print(json.dumps(
            {
                "dry_run_metrics": metrics,
                "tokens_shape": list(output["tokens"].shape),
                "reconstructed_shape": list(output["reconstructed"].shape),
            },
            indent=2,
        ))
        return

    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    total_steps = max_train_steps or epochs * len(train_loader)
    progress = tqdm(total=total_steps, desc="state_tokenizer", dynamic_ncols=True)
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running: dict[str, float] = {}
        running_count = 0
        epoch_running: dict[str, float] = {}
        epoch_running_count = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            points = batch["points"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                loss, metrics = compute_losses(model, points, loss_cfg)

            if not math.isfinite(loss.detach().float().item()):
                raise FloatingPointError(f"Non-finite loss at step {global_step}: {metrics}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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

        save_checkpoint(checkpoint_dir / f"checkpoint_epoch_{epoch}.pt", model, optimizer, epoch, global_step, config)
        save_checkpoint(checkpoint_dir / "latest.pt", model, optimizer, epoch, global_step, config)

        if max_train_steps and global_step >= max_train_steps:
            break

    progress.close()
    print(f"saved_latest={checkpoint_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
