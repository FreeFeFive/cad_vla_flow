"""Diagnose task-gradient dominance and conflict for inverse dynamics.

This script computes gradients for three task families on the same mini-batch:

- action: action_type / operation / extent classification
- topology: count / curve valid / curve type / same_loop / next_curve
- continuous: codebook + mapper-to-code geometry objectives

It reports full gradient norms and cosine similarity on a fixed sampled prefix of
parameter gradients. The sampled cosine keeps memory bounded for 3B-scale runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from cad_foundation.training.train_inverse_dynamics_head import (
    COUNT_NUM_BINS,
    GEOMETRY_KEYS,
    METADATA_KEYS,
    PROFILE_CURVE_PARAM_KEYS,
    PROFILE_CURVE_PARAM_LOCAL_KEYS,
    PROFILE_CURVE_SLOTS,
    apply_class_balance_config,
    apply_feature_grammar_curve_indices,
    build_curve_vocab,
    build_model,
    build_vocab,
    compute_losses,
    compute_profile_curve_param_stats,
    compute_regression_stats,
    compute_theta_stats,
    load_config,
    load_jsonl,
    make_loader,
    model_mode,
    resolve_path,
)


def make_group_loss_cfg(base: dict[str, Any], group: str) -> dict[str, Any]:
    cfg = deepcopy(base)
    pure = cfg.setdefault("pure_groups", {})
    pure.update({
        "enabled": True,
        "tokenizer_reconstruction_weight": 0.0,
        "include_curve_loop_id": False,
        "include_count_valid_consistency": False,
        "sampled_curve_weight": 0.0,
        "bbox_relative_weight": 0.0,
    })
    for key in ("pure_action", "pure_topology", "pure_structure", "pure_codebook", "pure_geometry_code", "pure_grammar"):
        cfg[key] = 0.0
    cfg["feature_grammar_type_source"] = "gt"
    cfg["feature_grammar_valid_source"] = "gt"
    cfg["feature_grammar_gt_type_prob"] = 1.0
    cfg["feature_grammar_gt_valid_prob"] = 1.0
    cfg["action_expert_route_source"] = "gt"
    cfg["action_expert_gt_route_prob"] = 1.0

    if group == "action":
        cfg["pure_action"] = 1.0
    elif group == "topology":
        cfg["pure_topology"] = 1.0
    elif group == "continuous":
        cfg["pure_codebook"] = 0.05
        cfg["pure_geometry_code"] = 1.0
    else:
        raise ValueError(f"unknown gradient group {group!r}")
    return cfg


def sampled_grad_vector(
    model: torch.nn.Module,
    *,
    max_elements: int,
    param_name_filter: tuple[str, ...],
) -> tuple[torch.Tensor, float, int]:
    chunks: list[torch.Tensor] = []
    remaining = max(0, int(max_elements))
    full_norm_sq = 0.0
    sampled = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if param_name_filter and not any(token in name for token in param_name_filter):
            continue
        grad = parameter.grad
        if grad is None:
            flat = torch.zeros(parameter.numel(), dtype=torch.float32, device="cpu")
        else:
            grad_cpu = torch.nan_to_num(grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
            full_norm_sq += float(torch.sum(grad_cpu * grad_cpu).item())
            flat = grad_cpu.reshape(-1).cpu()
        if remaining > 0:
            take = min(remaining, flat.numel())
            if take > 0:
                chunks.append(flat[:take])
                sampled += take
                remaining -= take
    if chunks:
        vector = torch.cat(chunks)
    else:
        vector = torch.zeros(1, dtype=torch.float32)
    return vector, math.sqrt(full_norm_sq), sampled


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    n = min(a.numel(), b.numel())
    if n == 0:
        return float("nan")
    av = a[:n].float()
    bv = b[:n].float()
    denom = float(torch.linalg.vector_norm(av).item() * torch.linalg.vector_norm(bv).item())
    if denom <= 0.0:
        return float("nan")
    return float(torch.dot(av, bv).item() / denom)


def prepare_runtime(config_path: Path, *, batch_size: int, num_workers: int, device: torch.device) -> dict[str, Any]:
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    model_cfg = config.get("model", {})
    loss_cfg = config.get("losses", {})
    data_cfg = config.get("data", {})
    temporal_history_cfg = data_cfg.get("temporal_history", {})
    brep_cfg = model_cfg.get("brep_encoder", {})

    manifest_train = resolve_path(paths_cfg["inverse_train"], config_path, must_exist=True)
    manifest_test = resolve_path(paths_cfg["inverse_test"], config_path, must_exist=True)
    train_rows = load_jsonl(manifest_train)
    test_rows = load_jsonl(manifest_test)

    vocab = build_vocab(train_rows + test_rows)
    curve_vocab = build_curve_vocab(train_rows + test_rows)
    loss_cfg = apply_class_balance_config(train_rows, vocab, loss_cfg)
    loss_cfg["_training_phase"] = str(config.get("training", {}).get("phase", "train_mapper"))

    model_cfg.setdefault("profile_curve", {})
    model_cfg["profile_curve"].setdefault("slots", PROFILE_CURVE_SLOTS)
    model_cfg["profile_curve"].setdefault("param_dim", len(PROFILE_CURVE_PARAM_KEYS))
    model_cfg["profile_curve"].setdefault("local_param_dim", len(PROFILE_CURVE_PARAM_LOCAL_KEYS))
    model_cfg["profile_curve"]["type_dim"] = len(curve_vocab["type"])
    model_cfg["profile_curve"]["outer_dim"] = len(curve_vocab["outer"])
    apply_feature_grammar_curve_indices(model_cfg, curve_vocab["type"])
    model_cfg.setdefault("count_bins", COUNT_NUM_BINS)
    if bool(model_cfg.get("use_metadata", False)):
        model_cfg.setdefault("metadata_dim", len(METADATA_KEYS))

    loader = make_loader(
        manifest_train,
        Path.cwd(),
        batch_size,
        num_workers,
        shuffle=True,
        distributed=False,
        filter_missing_latents=bool(data_cfg.get("filter_missing_latents", False)),
        load_brep_graphs=bool(brep_cfg.get("enabled", False)),
        filter_missing_brep=bool(brep_cfg.get("filter_missing", False)),
        load_brep_goal=bool(brep_cfg.get("load_goal", True)),
        load_history_window=bool(temporal_history_cfg.get("enabled", False)),
        use_predicted_next=bool(data_cfg.get("use_predicted_next", False)),
        filter_missing_predicted_next=bool(data_cfg.get("filter_missing_predicted_next", False)),
    )
    model = build_model(model_cfg, vocab).to(device)
    model.train()

    return {
        "config": config,
        "loss_cfg": loss_cfg,
        "vocab": vocab,
        "curve_vocab": curve_vocab,
        "theta_stats": compute_theta_stats(train_rows),
        "geometry_stats": compute_regression_stats(train_rows, "geometry", "geometry_mask", GEOMETRY_KEYS),
        "profile_curve_param_stats": compute_profile_curve_param_stats(train_rows),
        "loader": loader,
        "model": model,
        "model_mode": model_mode(model_cfg),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-gradient-elements", type=int, default=2_000_000)
    parser.add_argument("--param-name-filter", action="append", default=[])
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    config_path = args.config.resolve()
    runtime = prepare_runtime(config_path, batch_size=args.batch_size, num_workers=args.num_workers, device=device)
    model = runtime["model"]
    loader = runtime["loader"]
    base_loss_cfg = runtime["loss_cfg"]

    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16 if args.precision == "fp16" else torch.float32
    autocast_enabled = device.type == "cuda" and args.precision in {"bf16", "fp16"}
    groups = ("action", "topology", "continuous")
    rows: list[dict[str, Any]] = []

    iterator = iter(loader)
    for batch_index in range(args.num_batches):
        try:
            batch = next(iterator)
        except StopIteration:
            break
        group_vectors: dict[str, torch.Tensor] = {}
        group_norms: dict[str, float] = {}
        group_losses: dict[str, float] = {}
        group_sampled: dict[str, int] = {}
        group_metrics: dict[str, dict[str, float]] = {}

        for group in groups:
            model.zero_grad(set_to_none=True)
            loss_cfg = make_group_loss_cfg(base_loss_cfg, group)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                loss, metrics = compute_losses(
                    model,
                    batch,
                    runtime["vocab"],
                    runtime["curve_vocab"],
                    runtime["theta_stats"],
                    runtime["geometry_stats"],
                    runtime["profile_curve_param_stats"],
                    device,
                    loss_cfg,
                )
            if not torch.isfinite(loss.detach()).all():
                raise FloatingPointError(f"Non-finite {group} loss on batch {batch_index}: {metrics}")
            loss.backward()
            vector, norm, sampled = sampled_grad_vector(
                model,
                max_elements=args.max_gradient_elements,
                param_name_filter=tuple(args.param_name_filter),
            )
            group_vectors[group] = vector
            group_norms[group] = norm
            group_losses[group] = float(loss.detach().float().item())
            group_sampled[group] = sampled
            group_metrics[group] = metrics

        row = {
            "batch": batch_index,
            "action_loss": group_losses["action"],
            "topology_loss": group_losses["topology"],
            "continuous_loss": group_losses["continuous"],
            "action_grad_norm": group_norms["action"],
            "topology_grad_norm": group_norms["topology"],
            "continuous_grad_norm": group_norms["continuous"],
            "cos_action_topology": cosine(group_vectors["action"], group_vectors["topology"]),
            "cos_action_continuous": cosine(group_vectors["action"], group_vectors["continuous"]),
            "cos_topology_continuous": cosine(group_vectors["topology"], group_vectors["continuous"]),
            "sampled_gradient_elements": min(group_sampled.values()) if group_sampled else 0,
            "operation_acc_action_loss": group_metrics["action"].get("operation_acc"),
            "curve_valid_acc_topology_loss": group_metrics["topology"].get("curve_valid_acc"),
            "profile_curve_type_acc_topology_loss": group_metrics["topology"].get("profile_curve_type_acc"),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    def mean(key: str) -> float | None:
        values = [float(row[key]) for row in rows if row.get(key) is not None and math.isfinite(float(row[key]))]
        return sum(values) / len(values) if values else None

    summary = {
        "config": str(config_path),
        "model_mode": runtime["model_mode"],
        "num_batches": len(rows),
        "batch_size": args.batch_size,
        "max_gradient_elements": args.max_gradient_elements,
        "param_name_filter": args.param_name_filter,
        "means": {key: mean(key) for key in rows[0].keys() if key != "batch"} if rows else {},
        "rows": rows,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["batch"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved_json={args.out_json}")
    print(f"saved_csv={args.out_csv}")


if __name__ == "__main__":
    main()
