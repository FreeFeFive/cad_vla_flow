"""Probe whether frozen inverse-dynamics latents predict CAD action targets.

This script trains small independent probes on pooled latent tokens. It is meant
to answer a diagnostic question: do the latent states themselves contain enough
information to predict operation, profile bbox, and profile counts?
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from cad_foundation.data.inverse_dynamics_dataset import (
    COUNT_KEYS,
    COUNT_NUM_BINS,
    METADATA_KEYS,
    Fusion360InverseDynamicsDataset,
    inverse_dynamics_collate,
)


NULL_LABEL = "<none>"
UNKNOWN_LABEL = "<unknown>"
FEATURE_SETS = [
    "rt",
    "next",
    "goal",
    "transition",
    "goal_delta",
    "full",
    "metadata",
    "full_plus_metadata",
]


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def resolve_required_path(path_value: str | Path, *, base_dir: Path) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Required path does not exist: {path_value!r} -> {path}")
    return path


def normalize_label(value: Any) -> str:
    return NULL_LABEL if value is None else str(value)


def build_operation_vocab(train_rows: list[dict[str, Any]]) -> dict[str, int]:
    labels = sorted({normalize_label(row.get("operation")) for row in train_rows})
    if UNKNOWN_LABEL not in labels:
        labels.append(UNKNOWN_LABEL)
    return {label: idx for idx, label in enumerate(labels)}


def operation_ids(labels: list[Any], vocab: dict[str, int]) -> torch.Tensor:
    unknown = vocab[UNKNOWN_LABEL]
    return torch.tensor(
        [vocab.get(normalize_label(label), unknown) for label in labels],
        dtype=torch.long,
    )


def pool_tokens(tokens: torch.Tensor, mode: str) -> torch.Tensor:
    tokens = tokens.float()
    mean = tokens.mean(dim=1)
    if mode == "mean":
        return mean
    if mode == "mean_std":
        std = tokens.std(dim=1, unbiased=False)
        return torch.cat([mean, std], dim=-1)
    raise ValueError(f"Unknown pooling mode {mode!r}; expected 'mean' or 'mean_std'.")


@dataclass
class ProbeSplit:
    components: dict[str, torch.Tensor]
    operation: torch.Tensor
    count_classes: torch.Tensor
    count_mask: torch.Tensor
    bbox: torch.Tensor
    bbox_mask: torch.Tensor


def extract_split(
    *,
    loader: DataLoader,
    operation_vocab: dict[str, int],
    pooling: str,
    max_batches: int,
    split_name: str,
) -> ProbeSplit:
    chunks: dict[str, list[torch.Tensor]] = {
        "rt": [],
        "next": [],
        "goal": [],
        "next_delta": [],
        "goal_delta": [],
        "metadata": [],
    }
    operation_chunks: list[torch.Tensor] = []
    count_chunks: list[torch.Tensor] = []
    count_mask_chunks: list[torch.Tensor] = []
    bbox_chunks: list[torch.Tensor] = []
    bbox_mask_chunks: list[torch.Tensor] = []
    for batch_idx, batch in enumerate(tqdm(loader, desc=f"extract_{split_name}", dynamic_ncols=True)):
        if max_batches and batch_idx >= max_batches:
            break
        rt = batch["r_t"].float()
        nxt = batch["r_next"].float()
        goal = batch["r_goal"].float()
        chunks["rt"].append(pool_tokens(rt, pooling))
        chunks["next"].append(pool_tokens(nxt, pooling))
        chunks["goal"].append(pool_tokens(goal, pooling))
        chunks["next_delta"].append(pool_tokens(nxt - rt, pooling))
        chunks["goal_delta"].append(pool_tokens(goal - rt, pooling))
        metadata = batch["metadata"].float()
        metadata_mask = batch["metadata_mask"].float()
        chunks["metadata"].append(torch.cat([metadata * metadata_mask, metadata_mask], dim=-1))
        operation_chunks.append(operation_ids(batch["operation"], operation_vocab))
        count_chunks.append(batch["count_classes"].long())
        count_mask_chunks.append(batch["count_mask"].bool())
        bbox_chunks.append(batch["profile_bbox_local"].float())
        bbox_mask_chunks.append(batch["profile_bbox_local_mask"].bool())
    return ProbeSplit(
        components={key: torch.cat(value, dim=0) for key, value in chunks.items()},
        operation=torch.cat(operation_chunks, dim=0),
        count_classes=torch.cat(count_chunks, dim=0),
        count_mask=torch.cat(count_mask_chunks, dim=0),
        bbox=torch.cat(bbox_chunks, dim=0),
        bbox_mask=torch.cat(bbox_mask_chunks, dim=0),
    )


def features_for(split: ProbeSplit, feature_set: str) -> torch.Tensor:
    mapping = {
        "rt": ["rt"],
        "next": ["next"],
        "goal": ["goal"],
        "transition": ["rt", "next", "next_delta"],
        "goal_delta": ["rt", "goal", "goal_delta"],
        "full": ["rt", "next", "goal", "next_delta", "goal_delta"],
        "metadata": ["metadata"],
        "full_plus_metadata": ["rt", "next", "goal", "next_delta", "goal_delta", "metadata"],
    }
    if feature_set not in mapping:
        raise ValueError(f"Unknown feature set {feature_set!r}; expected one of {sorted(mapping)}.")
    return torch.cat([split.components[name] for name in mapping[feature_set]], dim=-1)


class LatentProbe(nn.Module):
    def __init__(
        self,
        input_dim: int,
        *,
        operation_classes: int,
        count_keys: int,
        count_bins: int,
        kind: str,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if kind == "linear":
            self.encoder = nn.LayerNorm(input_dim)
            encoded_dim = input_dim
        elif kind == "mlp":
            self.encoder = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            encoded_dim = hidden_dim
        else:
            raise ValueError(f"Unknown probe kind {kind!r}; expected 'linear' or 'mlp'.")
        self.operation_head = nn.Linear(encoded_dim, operation_classes)
        self.count_head = nn.Linear(encoded_dim, count_keys * count_bins)
        self.bbox_head = nn.Linear(encoded_dim, 4)
        self.count_keys = int(count_keys)
        self.count_bins = int(count_bins)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(features.float())
        return {
            "operation_logits": self.operation_head(hidden),
            "count_logits": self.count_head(hidden).view(features.shape[0], self.count_keys, self.count_bins),
            "bbox": self.bbox_head(hidden),
        }


def masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred.float(), target.float(), reduction="none")
    mask_f = mask.float()
    return (loss * mask_f).sum() / mask_f.sum().clamp(min=1.0)


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float()
    return ((pred.float() - target.float()).abs() * mask_f).sum() / mask_f.sum().clamp(min=1.0)


def count_ce_and_acc(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ce = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        target.reshape(-1),
        reduction="none",
    ).reshape_as(target)
    mask_f = mask.float()
    loss = (ce * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    acc = ((logits.float().argmax(dim=-1) == target).float() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    return loss, acc


def probe_loss(
    outputs: dict[str, torch.Tensor],
    operation: torch.Tensor,
    count_classes: torch.Tensor,
    count_mask: torch.Tensor,
    bbox: torch.Tensor,
    bbox_mask: torch.Tensor,
    *,
    operation_weight: float,
    count_weight: float,
    bbox_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    operation_loss = F.cross_entropy(outputs["operation_logits"].float(), operation)
    count_loss, count_acc = count_ce_and_acc(outputs["count_logits"], count_classes, count_mask)
    bbox_loss = masked_smooth_l1(outputs["bbox"], bbox, bbox_mask)
    total = operation_weight * operation_loss + count_weight * count_loss + bbox_weight * bbox_loss
    return total, {
        "operation_loss": float(operation_loss.detach().cpu()),
        "count_loss": float(count_loss.detach().cpu()),
        "count_acc": float(count_acc.detach().cpu()),
        "bbox_loss": float(bbox_loss.detach().cpu()),
    }


def make_tensor_loader(
    features: torch.Tensor,
    split: ProbeSplit,
    *,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        features.float(),
        split.operation,
        split.count_classes,
        split.count_mask,
        split.bbox,
        split.bbox_mask,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def standardize(train_features: torch.Tensor, test_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, unbiased=False, keepdim=True).clamp(min=1.0e-6)
    return (train_features - mean) / std, (test_features - mean) / std


def train_probe(
    *,
    train_features: torch.Tensor,
    test_features: torch.Tensor,
    train_split: ProbeSplit,
    test_split: ProbeSplit,
    operation_classes: int,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    train_features, test_features = standardize(train_features, test_features)
    model = LatentProbe(
        train_features.shape[-1],
        operation_classes=operation_classes,
        count_keys=len(COUNT_KEYS),
        count_bins=COUNT_NUM_BINS,
        kind=args.probe,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = make_tensor_loader(train_features, train_split, batch_size=args.probe_batch_size, shuffle=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for features, operation, count_classes, count_mask, bbox, bbox_mask in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(features.to(device))
            loss, _ = probe_loss(
                outputs,
                operation.to(device),
                count_classes.to(device),
                count_mask.to(device),
                bbox.to(device),
                bbox_mask.to(device),
                operation_weight=args.operation_weight,
                count_weight=args.count_weight,
                bbox_weight=args.bbox_weight,
            )
            loss.backward()
            optimizer.step()
    return evaluate_probe(
        model=model,
        features=test_features,
        split=test_split,
        device=device,
        batch_size=args.probe_batch_size,
    )


@torch.no_grad()
def evaluate_probe(
    *,
    model: LatentProbe,
    features: torch.Tensor,
    split: ProbeSplit,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    loader = make_tensor_loader(features, split, batch_size=batch_size, shuffle=False)
    operation_correct = 0
    operation_total = 0
    count_correct = torch.zeros(len(COUNT_KEYS), dtype=torch.float64)
    count_total = torch.zeros(len(COUNT_KEYS), dtype=torch.float64)
    bbox_abs_error = 0.0
    bbox_count = 0.0
    for features_b, operation, count_classes, count_mask, bbox, bbox_mask in loader:
        outputs = model(features_b.to(device))
        op_pred = outputs["operation_logits"].detach().cpu().argmax(dim=-1)
        operation_correct += int((op_pred == operation).sum().item())
        operation_total += int(operation.numel())
        count_pred = outputs["count_logits"].detach().cpu().argmax(dim=-1)
        count_correct += ((count_pred == count_classes).double() * count_mask.double()).sum(dim=0)
        count_total += count_mask.double().sum(dim=0)
        bbox_pred = outputs["bbox"].detach().cpu()
        bbox_abs_error += float(((bbox_pred - bbox).abs() * bbox_mask.float()).sum().item())
        bbox_count += float(bbox_mask.float().sum().item())
    count_acc_by_key = {
        key: float(count_correct[idx].item() / max(count_total[idx].item(), 1.0))
        for idx, key in enumerate(COUNT_KEYS)
    }
    return {
        "operation_acc": operation_correct / max(operation_total, 1),
        "operation_count": operation_total,
        "count_acc_mean": float(count_correct.sum().item() / max(count_total.sum().item(), 1.0)),
        "count_acc_by_key": count_acc_by_key,
        "profile_curve_count_acc": count_acc_by_key.get("profile_curve_count", 0.0),
        "bbox_mae": bbox_abs_error / max(bbox_count, 1.0),
        "bbox_value_count": int(bbox_count),
    }


def compute_baselines(train_split: ProbeSplit, test_split: ProbeSplit) -> dict[str, Any]:
    op_counts = Counter(int(value) for value in train_split.operation.tolist())
    majority_operation = op_counts.most_common(1)[0][0]
    operation_acc = (test_split.operation == majority_operation).float().mean().item()

    count_acc_by_key: dict[str, float] = {}
    for idx, key in enumerate(COUNT_KEYS):
        valid = train_split.count_mask[:, idx]
        values = train_split.count_classes[valid, idx]
        majority = int(Counter(int(value) for value in values.tolist()).most_common(1)[0][0]) if values.numel() else 0
        test_valid = test_split.count_mask[:, idx]
        acc = (
            (test_split.count_classes[test_valid, idx] == majority).float().mean().item()
            if bool(test_valid.any().item())
            else 0.0
        )
        count_acc_by_key[key] = acc

    bbox_mean = torch.zeros(4, dtype=torch.float32)
    for idx in range(4):
        valid = train_split.bbox_mask[:, idx]
        if bool(valid.any().item()):
            bbox_mean[idx] = train_split.bbox[valid, idx].float().mean()
    bbox_pred = bbox_mean.view(1, 4).expand_as(test_split.bbox)
    bbox_mae = masked_mae(bbox_pred, test_split.bbox, test_split.bbox_mask).item()
    return {
        "majority_operation_acc": operation_acc,
        "majority_count_acc_mean": sum(count_acc_by_key.values()) / max(len(count_acc_by_key), 1),
        "majority_profile_curve_count_acc": count_acc_by_key.get("profile_curve_count", 0.0),
        "majority_count_acc_by_key": count_acc_by_key,
        "mean_bbox_mae": bbox_mae,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "feature_set",
        "input_dim",
        "operation_acc",
        "profile_curve_count_acc",
        "count_acc_mean",
        "bbox_mae",
        "delta_operation_vs_majority",
        "delta_profile_curve_count_vs_majority",
        "delta_bbox_mae_vs_mean",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/inverse_dynamics_process_prior_mapper_typed_tokenized_v2.yaml"))
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--test-manifest", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("runs_local/latent_probe/latent_probe_summary.json"))
    parser.add_argument("--feature-sets", type=str, default=",".join(FEATURE_SETS))
    parser.add_argument("--pooling", type=str, default="mean_std", choices=["mean", "mean_std"])
    parser.add_argument("--probe", type=str, default="linear", choices=["linear", "mlp"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128, help="Latent extraction batch size.")
    parser.add_argument("--probe-batch-size", type=int, default=512, help="Probe training batch size after feature extraction.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-test-batches", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-3)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--operation-weight", type=float, default=1.0)
    parser.add_argument("--count-weight", type=float, default=1.0)
    parser.add_argument("--bbox-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    train_manifest = resolve_required_path(args.train_manifest or paths_cfg["inverse_train"], base_dir=config_path.parent)
    test_manifest = resolve_required_path(args.test_manifest or paths_cfg["inverse_test"], base_dir=config_path.parent)
    project_root = Path.cwd()
    train_rows = load_jsonl(train_manifest)
    operation_vocab = build_operation_vocab(train_rows)

    train_dataset = Fusion360InverseDynamicsDataset(train_manifest, project_root=project_root, filter_missing_latents=True)
    test_dataset = Fusion360InverseDynamicsDataset(test_manifest, project_root=project_root, filter_missing_latents=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=inverse_dynamics_collate,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=inverse_dynamics_collate,
    )
    train_split = extract_split(
        loader=train_loader,
        operation_vocab=operation_vocab,
        pooling=args.pooling,
        max_batches=args.max_train_batches,
        split_name="train",
    )
    test_split = extract_split(
        loader=test_loader,
        operation_vocab=operation_vocab,
        pooling=args.pooling,
        max_batches=args.max_test_batches,
        split_name="test",
    )

    baselines = compute_baselines(train_split, test_split)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    feature_sets = [item.strip() for item in args.feature_sets.split(",") if item.strip()]
    results: list[dict[str, Any]] = []
    for feature_set in feature_sets:
        train_features = features_for(train_split, feature_set)
        test_features = features_for(test_split, feature_set)
        metrics = train_probe(
            train_features=train_features,
            test_features=test_features,
            train_split=train_split,
            test_split=test_split,
            operation_classes=len(operation_vocab),
            device=device,
            args=args,
        )
        row = {
            "feature_set": feature_set,
            "input_dim": int(train_features.shape[-1]),
            **metrics,
            "delta_operation_vs_majority": metrics["operation_acc"] - baselines["majority_operation_acc"],
            "delta_profile_curve_count_vs_majority": (
                metrics["profile_curve_count_acc"] - baselines["majority_profile_curve_count_acc"]
            ),
            "delta_bbox_mae_vs_mean": metrics["bbox_mae"] - baselines["mean_bbox_mae"],
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

    payload = {
        "train_manifest": train_manifest.as_posix(),
        "test_manifest": test_manifest.as_posix(),
        "train_size": int(train_split.operation.shape[0]),
        "test_size": int(test_split.operation.shape[0]),
        "operation_vocab": operation_vocab,
        "pooling": args.pooling,
        "probe": args.probe,
        "epochs": args.epochs,
        "baselines": baselines,
        "results": results,
    }
    write_json(args.out_json, payload)
    csv_path = args.out_json.with_suffix(".csv")
    write_csv(csv_path, results)
    print(f"saved_json={args.out_json}")
    print(f"saved_csv={csv_path}")


if __name__ == "__main__":
    main()
