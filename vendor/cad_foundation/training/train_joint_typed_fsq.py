"""Train the shared Fusion 360 / Zero-to-CAD typed-FSQ v7 tokenizer."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from cad_foundation.data.joint_typed_fsq_dataset import JointFSQCorpusDataset
from cad_foundation.models.joint_typed_fsq import JOINT_FSQ_VERSION, JointTypedFSQTokenizer


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train joint typed-FSQ v7")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_factor(step: int, *, warmup: int, total: int, minimum: float) -> float:
    if step < warmup:
        return max((step + 1) / max(warmup, 1), 1.0e-4)
    progress = min(max((step - warmup) / max(total - warmup, 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum + (1.0 - minimum) * cosine


@torch.no_grad()
def evaluate(
    model: JointTypedFSQTokenizer,
    loader: DataLoader,
    *,
    device: torch.device,
    max_batches: int,
    source_names: tuple[str, ...],
) -> dict[str, Any]:
    model.eval()
    absolute = defaultdict(float)
    squared = defaultdict(float)
    counts = Counter()
    code_counts: dict[int, Counter[int]] = defaultdict(Counter)
    digit_counts: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    group_value_sum = defaultdict(float)
    group_value_squared_sum = defaultdict(float)
    group_value_counts = Counter()
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        values = batch["value"].to(device)
        groups = batch["group_id"].to(device)
        fields = batch["field_id"].to(device)
        sources = batch["source_id"].to(device)
        outputs = model(values, groups, fields, quantize=True)
        error = outputs["reconstructed"].float() - values.float()
        indices = outputs["indices"].long()
        for group_id in groups.unique().tolist():
            group_mask = groups.eq(int(group_id))
            group_name = model.group_names[int(group_id)]
            for source_id in sources[group_mask].unique().tolist():
                mask = group_mask & sources.eq(int(source_id))
                count = int(mask.sum().item())
                if not count:
                    continue
                key = f"{source_names[int(source_id)]}/{group_name}"
                absolute[key] += float(error[mask].abs().sum().item())
                squared[key] += float(error[mask].square().sum().item())
                counts[key] += count
            for code in indices[group_mask].tolist():
                code_counts[int(group_id)][int(code)] += 1
            selected_values = values[group_mask].float()
            group_value_sum[int(group_id)] += float(selected_values.sum().item())
            group_value_squared_sum[int(group_id)] += float(selected_values.square().sum().item())
            group_value_counts[int(group_id)] += int(group_mask.sum().item())
            selected = indices[group_mask]
            for dim, (level, radix) in enumerate(zip(model.fsq.levels, model.fsq.radix.tolist())):
                digits = (torch.div(selected, int(radix), rounding_mode="floor") % int(level)).tolist()
                digit_counts[(int(group_id), dim)].update(int(value) for value in digits)

    metrics: dict[str, Any] = {}
    total_abs = total_sq = 0.0
    total_count = 0
    for key in sorted(counts):
        count = counts[key]
        metrics[f"decoded/{key}/mae"] = absolute[key] / count
        metrics[f"decoded/{key}/rmse"] = math.sqrt(squared[key] / count)
        metrics[f"decoded/{key}/count"] = count
        total_abs += absolute[key]
        total_sq += squared[key]
        total_count += count
    metrics["decoded/mae"] = total_abs / max(total_count, 1)
    metrics["decoded/rmse"] = math.sqrt(total_sq / max(total_count, 1))
    metrics["decoded/count"] = total_count

    all_group_max_shares = []
    eligible_group_max_shares = []
    normalized_digit_entropies = []
    for group_id, histogram in code_counts.items():
        total = sum(histogram.values())
        probabilities = [count / total for count in histogram.values() if count]
        entropy = -sum(probability * math.log(probability) for probability in probabilities)
        name = model.group_names[group_id]
        metrics[f"usage/{name}/unique_codes"] = len(histogram)
        metrics[f"usage/{name}/perplexity"] = math.exp(entropy)
        metrics[f"usage/{name}/max_code_share"] = max(histogram.values()) / total
        all_group_max_shares.append(max(histogram.values()) / total)
        value_count = group_value_counts[group_id]
        value_mean = group_value_sum[group_id] / max(value_count, 1)
        value_variance = max(
            group_value_squared_sum[group_id] / max(value_count, 1) - value_mean * value_mean,
            0.0,
        )
        target_std = math.sqrt(value_variance)
        usage_eligible = value_count >= 64 and target_std >= 1.0e-3
        metrics[f"usage/{name}/target_std"] = target_std
        metrics[f"usage/{name}/eligible"] = int(usage_eligible)
        if usage_eligible:
            eligible_group_max_shares.append(max(histogram.values()) / total)
        for dim, level in enumerate(model.fsq.levels):
            digit_histogram = digit_counts[(group_id, dim)]
            digit_total = sum(digit_histogram.values())
            digit_probabilities = [count / digit_total for count in digit_histogram.values() if count]
            digit_entropy = -sum(probability * math.log(probability) for probability in digit_probabilities)
            normalized = digit_entropy / math.log(level)
            metrics[f"usage/{name}/dim_{dim}_levels"] = len(digit_histogram)
            metrics[f"usage/{name}/dim_{dim}_entropy"] = normalized
            if usage_eligible:
                normalized_digit_entropies.append(normalized)
    metrics["usage/all_max_code_share"] = max(all_group_max_shares, default=1.0)
    metrics["usage/eligible_groups"] = len(eligible_group_max_shares)
    metrics["usage/max_code_share"] = max(eligible_group_max_shares, default=0.0)
    metrics["usage/min_digit_entropy"] = min(normalized_digit_entropies, default=1.0)
    return metrics


def _checkpoint(
    model: JointTypedFSQTokenizer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    step: int,
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    payload = model.checkpoint_metadata()
    payload.update(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "global_step": int(step),
            "config": config,
            "health_metrics": metrics,
        }
    )
    return payload


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = _expand(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})
    paths = config["paths"]
    training = config.get("training") or {}
    model_cfg = config.get("model") or {}
    seed = int(training.get("seed", 20260720))
    _set_seed(seed)

    device = torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    run_dir = (args.run_dir or Path(paths["run_dir"])).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    corpus_index = Path(paths["corpus_index"]).expanduser().resolve()
    train_dataset = JointFSQCorpusDataset(
        corpus_index,
        split="train",
        samples_per_epoch=int(training.get("train_samples_per_epoch", 1_000_000)),
    )
    val_dataset = JointFSQCorpusDataset(
        corpus_index,
        split="val",
        samples_per_epoch=int(training.get("val_samples", 100_000)),
    )
    batch_size = int(training.get("batch_size", 4096))
    workers = int(training.get("num_workers", 4))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=workers)

    model = JointTypedFSQTokenizer(group_names=train_dataset.group_names, **model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("lr", 2.0e-4)),
        weight_decay=float(training.get("weight_decay", 0.01)),
        betas=tuple(float(value) for value in training.get("betas", [0.9, 0.95])),
    )
    total_steps = int(args.max_train_steps or training.get("max_train_steps", 8000))
    warmup_steps = int(training.get("warmup_steps", 500))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _lr_factor(
            step,
            warmup=warmup_steps,
            total=total_steps,
            minimum=float(training.get("min_lr_ratio", 0.1)),
        ),
    )
    start_step = 0
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_step = int(payload.get("global_step", 0))

    metrics_path = run_dir / "metrics.jsonl"
    config_copy = run_dir / "config_resolved.yaml"
    config_copy.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    iterator = iter(train_loader)
    ae_warmup_steps = int(training.get("ae_warmup_steps", 1000))
    eval_every = int(training.get("eval_every_steps", 500))
    save_every = int(training.get("save_every_steps", 500))
    log_every = int(training.get("log_every_steps", 20))
    mse_weight = float((config.get("loss") or {}).get("mse", 0.25))
    max_grad_norm = float(training.get("max_grad_norm", 1.0))
    latest_metrics: dict[str, Any] = {}

    model.train()
    for step in range(start_step + 1, total_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        values = batch["value"].to(device)
        groups = batch["group_id"].to(device)
        fields = batch["field_id"].to(device)
        quantize = step > ae_warmup_steps
        outputs = model(values, groups, fields, quantize=quantize)
        error = outputs["reconstructed"].float() - values.float()
        loss_l1 = error.abs().mean()
        loss_mse = error.square().mean()
        loss = loss_l1 + mse_weight * loss_mse
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite joint FSQ loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm, error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()

        if step % log_every == 0 or step == 1:
            row = {
                "event": "train",
                "global_step": step,
                "phase": "fsq" if quantize else "ae_warmup",
                "loss": float(loss.item()),
                "mae": float(loss_l1.item()),
                "rmse": math.sqrt(float(loss_mse.item())),
                "grad_norm": float(grad_norm),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            print(json.dumps(row, sort_keys=True), flush=True)

        if step % eval_every == 0 or step == total_steps:
            latest_metrics = evaluate(
                model,
                val_loader,
                device=device,
                max_batches=int(training.get("eval_max_batches", 100)),
                source_names=val_dataset.source_names,
            )
            row = {"event": "validation", "global_step": step, **latest_metrics}
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            print(json.dumps(row, sort_keys=True), flush=True)
            model.train()

        if step % save_every == 0 or step == total_steps:
            payload = _checkpoint(
                model,
                optimizer,
                scheduler,
                step=step,
                config=config,
                metrics=latest_metrics,
            )
            temporary = run_dir / "fsq_latest.pt.tmp"
            torch.save(payload, temporary)
            os.replace(temporary, run_dir / "fsq_latest.pt")

    print(json.dumps({"complete": True, "schema": JOINT_FSQ_VERSION, "run_dir": str(run_dir)}), flush=True)


if __name__ == "__main__":
    main()
