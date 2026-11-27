"""Train the multimodal CAD condition encoder."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from cad_foundation.data.multimodal_dataset import (
    Fusion360MultimodalDataset,
    build_operation_vocab,
    multimodal_collate,
    seed_worker,
)
from cad_foundation.models.multimodal_encoder import CADMultimodalEncoder, symmetric_contrastive_loss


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


def infer_workspace_root(paths_cfg: dict[str, Any], config_path: Path) -> Path:
    if paths_cfg.get("workspace_root"):
        return resolve_path(paths_cfg["workspace_root"], config_path)
    fusion_root = resolve_path(paths_cfg["fusion_root"], config_path, must_exist=True)
    # Common Fusion360 layout used here:
    # /data1/LFM_data/fusion_dataset/fusion_dataset/r1.0.1
    if len(fusion_root.parents) >= 3:
        return fusion_root.parents[2]
    return fusion_root.parent


def make_loader(
    manifest_path: Path,
    workspace_root: Path,
    point_cloud_dir: Path,
    num_points: int,
    operation_to_id: dict[str, int],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    dataset = Fusion360MultimodalDataset(
        manifest_path=manifest_path,
        workspace_root=workspace_root,
        point_cloud_dir=point_cloud_dir,
        num_points=num_points,
        operation_to_id=operation_to_id,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=multimodal_collate,
        worker_init_fn=seed_worker,
        drop_last=shuffle,
    )


def batch_to_device(model: CADMultimodalEncoder, batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "siglip_inputs": model.prepare_siglip_inputs(batch["text"], batch["image"], device),
        "points": batch["points"].to(device, non_blocking=True),
        "operation_label": batch["operation_label"].to(device, non_blocking=True),
    }


def compute_losses(
    model: CADMultimodalEncoder,
    batch: dict[str, Any],
    loss_cfg: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    output = model(batch["siglip_inputs"], batch["points"])
    losses: dict[str, torch.Tensor] = {}
    losses["text_image"] = symmetric_contrastive_loss(output.text, output.image, model.logit_scale)
    losses["text_point"] = symmetric_contrastive_loss(output.text, output.point, model.logit_scale)
    losses["image_point"] = symmetric_contrastive_loss(output.image, output.point, model.logit_scale)

    total = (
        float(loss_cfg.get("text_image_contrastive", 1.0)) * losses["text_image"]
        + float(loss_cfg.get("text_point_contrastive", 1.0)) * losses["text_point"]
        + float(loss_cfg.get("image_point_contrastive", 1.0)) * losses["image_point"]
    )

    operation_weight = float(loss_cfg.get("operation_classifier", 0.0))
    if operation_weight > 0 and output.operation_logits is not None:
        losses["operation"] = F.cross_entropy(output.operation_logits, batch["operation_label"], ignore_index=-100)
        total = total + operation_weight * losses["operation"]

    metrics = {name: value.detach().float().item() for name, value in losses.items()}
    metrics["total"] = total.detach().float().item()
    return total, metrics


@torch.no_grad()
def evaluate(
    model: CADMultimodalEncoder,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: dict[str, float],
    precision: str,
    max_batches: int = 50,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    for batch_idx, raw_batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        batch = batch_to_device(model, raw_batch, device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
            _, metrics = compute_losses(model, batch, loss_cfg)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        count += 1

    return {key: value / max(count, 1) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: CADMultimodalEncoder,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    config: dict[str, Any],
    operation_to_id: dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "operation_to_id": operation_to_id,
        },
        path,
    )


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
            "text_image",
            "text_point",
            "image_point",
            "operation",
            "total",
        ]
        if not self.csv_path.exists():
            with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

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
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/multimodal_encoder.yaml"))
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    pretrained_cfg = config.get("pretrained", {})
    modality_cfg = config.get("modalities", {})
    training_cfg = config.get("training", {})
    loss_cfg = config.get("losses", {})

    manifest_train = resolve_path(paths_cfg["manifest_train"], config_path, must_exist=True)
    manifest_test = resolve_path(paths_cfg["manifest_test"], config_path, must_exist=True)
    point_cloud_dir = resolve_path(paths_cfg["point_cloud_dir"], config_path, must_exist=True)
    workspace_root = infer_workspace_root(paths_cfg, config_path)
    runs_dir = resolve_path(paths_cfg.get("runs_dir", "runs"), config_path)
    siglip_path = resolve_path(pretrained_cfg["siglip"], config_path, must_exist=True)
    point_encoder_name = str(modality_cfg.get("point_cloud", {}).get("encoder", "pointnet")).lower()
    pointbert_source_path = None
    pointbert_checkpoint_path = None
    if point_encoder_name in {"point_bert", "pointbert"}:
        pointbert_source_path = resolve_path(
            pretrained_cfg.get("point_bert_source", "src/cad_foundation/models/Point-BERT-master"),
            config_path,
            must_exist=True,
        )
        pointbert_checkpoint_path = resolve_path(pretrained_cfg["point_bert"], config_path, must_exist=True)
        if pointbert_checkpoint_path.is_dir():
            pointbert_checkpoint_path = pointbert_checkpoint_path / "Point-BERT.pth"

    num_points = int(modality_cfg.get("point_cloud", {}).get("num_points", 2048))
    batch_size = args.batch_size or int(training_cfg.get("batch_size", 32))
    num_workers = args.num_workers if args.num_workers >= 0 else int(training_cfg.get("num_workers", 4))
    epochs = int(training_cfg.get("epochs", 20))
    lr = float(training_cfg.get("lr", 1.0e-4))
    weight_decay = float(training_cfg.get("weight_decay", 0.05))
    precision = str(training_cfg.get("precision", "bf16")).lower()
    log_every = int(training_cfg.get("log_every", 20))
    eval_every = int(training_cfg.get("eval_every", 1))
    max_train_steps = args.max_train_steps or int(training_cfg.get("max_train_steps", 0))
    freeze_siglip = bool(training_cfg.get("freeze_siglip", True))
    freeze_pointbert = bool(training_cfg.get("freeze_pointbert", True))
    shared_dim = int(config.get("embedding", {}).get("shared_dim", 768))

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    operation_to_id = build_operation_vocab(manifest_train)

    train_loader = make_loader(
        manifest_path=manifest_train,
        workspace_root=workspace_root,
        point_cloud_dir=point_cloud_dir,
        num_points=num_points,
        operation_to_id=operation_to_id,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
    )
    val_loader = make_loader(
        manifest_path=manifest_test,
        workspace_root=workspace_root,
        point_cloud_dir=point_cloud_dir,
        num_points=num_points,
        operation_to_id=operation_to_id,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )

    model = CADMultimodalEncoder(
        siglip_path=siglip_path,
        shared_dim=shared_dim,
        num_operations=len(operation_to_id),
        freeze_siglip=freeze_siglip,
        point_encoder=point_encoder_name,
        pointbert_source_path=pointbert_source_path,
        pointbert_checkpoint_path=pointbert_checkpoint_path,
        freeze_pointbert=freeze_pointbert,
    ).to(device)

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=lr, weight_decay=weight_decay)
    checkpoint_dir = runs_dir / "multimodal_encoder"
    metrics_logger = MetricsLogger(checkpoint_dir)

    print(json.dumps(
        {
            "device": str(device),
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "batch_size": batch_size,
            "num_workers": num_workers,
            "workspace_root": str(workspace_root),
            "siglip_path": str(siglip_path),
            "freeze_siglip": freeze_siglip,
            "point_encoder": point_encoder_name,
            "pointbert_source_path": str(pointbert_source_path) if pointbert_source_path else None,
            "pointbert_checkpoint_path": str(pointbert_checkpoint_path) if pointbert_checkpoint_path else None,
            "freeze_pointbert": freeze_pointbert,
            "operation_classes": len(operation_to_id),
        },
        ensure_ascii=False,
        indent=2,
    ))

    if args.dry_run:
        raw_batch = next(iter(train_loader))
        batch = batch_to_device(model, raw_batch, device)
        with torch.no_grad():
            _, metrics = compute_losses(model, batch, loss_cfg)
        print(json.dumps({"dry_run_metrics": metrics}, indent=2))
        return

    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    total_steps = max_train_steps or epochs * len(train_loader)
    progress = tqdm(total=total_steps, desc="train", dynamic_ncols=True)
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running: dict[str, float] = {}
        running_count = 0
        epoch_running: dict[str, float] = {}
        epoch_running_count = 0

        for raw_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch = batch_to_device(model, raw_batch, device)

            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                loss, metrics = compute_losses(model, batch, loss_cfg)

            if not math.isfinite(loss.detach().float().item()):
                raise FloatingPointError(f"Non-finite loss at step {global_step}: {metrics}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
            optimizer.step()

            global_step += 1
            running_count += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value
                epoch_running[key] = epoch_running.get(key, 0.0) + value
            epoch_running_count += 1

            if global_step % log_every == 0:
                averaged = {key: value / running_count for key, value in running.items()}
                progress.set_postfix({key: f"{value:.4f}" for key, value in averaged.items()})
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
            metrics = evaluate(model, val_loader, device, loss_cfg, precision)
            metrics_logger.write(epoch, global_step, "val", metrics)
            print(f"\nepoch={epoch} val=" + json.dumps(metrics, ensure_ascii=False))

        save_checkpoint(
            checkpoint_dir / f"checkpoint_epoch_{epoch}.pt",
            model,
            optimizer,
            epoch,
            global_step,
            config,
            operation_to_id,
        )
        save_checkpoint(
            checkpoint_dir / "latest.pt",
            model,
            optimizer,
            epoch,
            global_step,
            config,
            operation_to_id,
        )

        if max_train_steps and global_step >= max_train_steps:
            break

    progress.close()
    print(f"saved_latest={runs_dir / 'multimodal_encoder' / 'latest.pt'}")


if __name__ == "__main__":
    main()
