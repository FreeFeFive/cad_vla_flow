"""Analyze how much R_next differs from R_t in exported state latents."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from cad_foundation.inference.full_pipeline_inference import (
    load_jsonl,
    load_points,
    load_state_tokenizer,
    point_path_for_sample,
)
from cad_foundation.training.train_state_tokenizer import load_config, resolve_path


def resolve_manifest_path(path_value: str | Path, project_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root / path


def load_tokens(path: Path) -> torch.Tensor:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    tokens = payload["tokens"].float()
    if tokens.ndim != 2:
        raise ValueError(f"Expected [num_tokens, dim] at {path}, got {tuple(tokens.shape)}")
    return tokens


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def summarize(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": sum(values) / max(len(values), 1),
        "median": percentile(values, 0.5),
        "p10": percentile(values, 0.1),
        "p90": percentile(values, 0.9),
        "p99": percentile(values, 0.99),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(var_x * var_y)
    if denom <= 0:
        return None
    return cov / denom


def normalized_logsumexp(values: torch.Tensor, temperature: float) -> torch.Tensor:
    temperature = max(float(temperature), 1.0e-12)
    return temperature * (torch.logsumexp(values / temperature, dim=0) - math.log(values.numel()))


def deterministic_subsample(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if max_points <= 0 or points.shape[0] <= max_points:
        return points.float()
    indices = torch.linspace(0, points.shape[0] - 1, max_points).round().long()
    return points[indices].float()


def chamfer_pair(left: torch.Tensor, right: torch.Tensor, max_points: int) -> float:
    left = deterministic_subsample(left, max_points)
    right = deterministic_subsample(right, max_points)
    distances = torch.cdist(left.unsqueeze(0), right.unsqueeze(0), p=2).pow(2)
    left_to_right = distances.min(dim=2).values.mean(dim=1)
    right_to_left = distances.min(dim=1).values.mean(dim=1)
    return float((left_to_right + right_to_left).item())


@torch.no_grad()
def decode_tokens(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    device: torch.device,
    precision: str,
) -> torch.Tensor:
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
        return model.decode(tokens.to(device, non_blocking=True)).detach().cpu().float()


def latent_delta_metrics(
    current: torch.Tensor,
    next_tokens: torch.Tensor,
    goal: torch.Tensor,
    *,
    token_threshold: float,
    dim_threshold: float,
    lse_temperature: float,
) -> dict[str, float]:
    delta_next = next_tokens - current
    delta_goal = goal - current
    delta_next_goal = goal - next_tokens

    next_mse = delta_next.pow(2).mean()
    goal_mse = delta_goal.pow(2).mean()
    next_goal_mse = delta_next_goal.pow(2).mean()

    token_mse = delta_next.pow(2).mean(dim=1)
    dim_sq = delta_next.pow(2).reshape(-1)
    energy = token_mse.sum().clamp_min(1.0e-12)
    sorted_token_mse = token_mse.sort(descending=True).values
    top1_share = sorted_token_mse[:1].sum() / energy
    top4_share = sorted_token_mse[: min(4, sorted_token_mse.numel())].sum() / energy
    top8_share = sorted_token_mse[: min(8, sorted_token_mse.numel())].sum() / energy
    lse_token_mse = normalized_logsumexp(token_mse, lse_temperature)

    return {
        "next_current_mse": float(next_mse.item()),
        "next_current_l2": float(delta_next.pow(2).sum().sqrt().item()),
        "next_current_abs_mean": float(delta_next.abs().mean().item()),
        "next_current_abs_max": float(delta_next.abs().max().item()),
        "goal_current_mse": float(goal_mse.item()),
        "next_goal_mse": float(next_goal_mse.item()),
        "next_current_over_goal_current": float((next_mse / goal_mse.clamp_min(1.0e-12)).item()),
        "next_current_over_next_goal": float((next_mse / next_goal_mse.clamp_min(1.0e-12)).item()),
        "changed_token_rate": float((token_mse > token_threshold).float().mean().item()),
        "changed_dim_rate": float((dim_sq > dim_threshold).float().mean().item()),
        "token_top1_energy_share": float(top1_share.item()),
        "token_top4_energy_share": float(top4_share.item()),
        "token_top8_energy_share": float(top8_share.item()),
        "token_mse_mean": float(token_mse.mean().item()),
        "token_mse_max": float(token_mse.max().item()),
        "token_mse_max_over_mean": float((token_mse.max() / token_mse.mean().clamp_min(1.0e-12)).item()),
        "token_mse_lse": float(lse_token_mse.item()),
        "token_mse_lse_over_mean": float((lse_token_mse / token_mse.mean().clamp_min(1.0e-12)).item()),
    }


def selected_rows(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    usable = [
        row
        for row in rows
        if row.get("r_t_path") and row.get("r_next_path") and row.get("r_goal_path")
    ]
    if limit > 0:
        rng = random.Random(seed)
        rng.shuffle(usable)
        return usable[:limit]
    return usable


def operation_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in results:
        grouped[str(item.get("operation") or "unknown")].append(item)

    summary: dict[str, Any] = {}
    for operation, items in grouped.items():
        summary[operation] = {
            "count": len(items),
            "next_current_mse": summarize([float(item["next_current_mse"]) for item in items]),
            "changed_token_rate": summarize([float(item["changed_token_rate"]) for item in items]),
            "point_current_next_chamfer": summarize([
                float(item["point_current_next_chamfer"])
                for item in items
                if item.get("point_current_next_chamfer") is not None
            ]),
        }
    return dict(sorted(summary.items(), key=lambda pair: pair[1]["count"], reverse=True))


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "next_current_mse",
        "next_current_l2",
        "next_current_abs_mean",
        "next_current_abs_max",
        "goal_current_mse",
        "next_goal_mse",
        "next_current_over_goal_current",
        "next_current_over_next_goal",
        "changed_token_rate",
        "changed_dim_rate",
        "token_top1_energy_share",
        "token_top4_energy_share",
        "token_top8_energy_share",
        "token_mse_max_over_mean",
        "token_mse_lse",
        "token_mse_lse_over_mean",
    ]
    summary: dict[str, Any] = {
        key: summarize([float(item[key]) for item in results])
        for key in keys
    }

    point_chamfer = [
        float(item["point_current_next_chamfer"])
        for item in results
        if item.get("point_current_next_chamfer") is not None
    ]
    decoded_chamfer = [
        float(item["decoded_current_next_chamfer"])
        for item in results
        if item.get("decoded_current_next_chamfer") is not None
    ]
    if point_chamfer:
        summary["point_current_next_chamfer"] = summarize(point_chamfer)
        summary["latent_vs_point_chamfer_pearson"] = pearson(
            [float(item["next_current_mse"]) for item in results if item.get("point_current_next_chamfer") is not None],
            point_chamfer,
        )
    if decoded_chamfer:
        summary["decoded_current_next_chamfer"] = summarize(decoded_chamfer)
        summary["latent_vs_decoded_chamfer_pearson"] = pearson(
            [
                float(item["next_current_mse"])
                for item in results
                if item.get("decoded_current_next_chamfer") is not None
            ],
            decoded_chamfer,
        )

    summary["smallest_latent_delta"] = sorted(results, key=lambda item: item["next_current_mse"])[:10]
    summary["largest_latent_delta"] = sorted(results, key=lambda item: item["next_current_mse"], reverse=True)[:10]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--state-config", type=Path, default=Path("configs/state_tokenizer.yaml"))
    parser.add_argument("--state-checkpoint", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-point-chamfer", action="store_true")
    parser.add_argument("--include-decoded-chamfer", action="store_true")
    parser.add_argument("--chamfer-max-points", type=int, default=1024)
    parser.add_argument("--token-threshold", type=float, default=1.0e-4)
    parser.add_argument("--dim-threshold", type=float, default=1.0e-4)
    parser.add_argument("--lse-temperature", type=float, default=1.0e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, default=None)
    args = parser.parse_args()

    project_root = Path.cwd()
    rows = selected_rows(load_jsonl(args.manifest), args.limit, args.seed)
    if not rows:
        raise ValueError("No rows with r_t_path/r_next_path/r_goal_path were found.")

    config_path = args.state_config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    point_cloud_dir = resolve_path(paths_cfg["point_cloud_dir"], config_path, must_exist=True)
    runs_dir = resolve_path(paths_cfg.get("runs_dir", "runs"), config_path)
    checkpoint_path = resolve_path(
        args.state_checkpoint or runs_dir / "state_tokenizer" / "latest.pt",
        config_path,
        must_exist=True,
    )
    num_points = int(data_cfg.get("num_points", 2048))

    model = None
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.include_decoded_chamfer:
        model = load_state_tokenizer(checkpoint_path, config, device)

    results: list[dict[str, Any]] = []
    for row in tqdm(rows, desc="analyze_state_delta", dynamic_ncols=True):
        current = load_tokens(resolve_manifest_path(row["r_t_path"], project_root))
        next_tokens = load_tokens(resolve_manifest_path(row["r_next_path"], project_root))
        goal = load_tokens(resolve_manifest_path(row["r_goal_path"], project_root))

        item = {
            "transition_id": row["transition_id"],
            "design_id": row.get("design_id"),
            "step_index": row.get("step_index"),
            "state_t_sample_id": row.get("state_t_sample_id"),
            "state_next_sample_id": row.get("state_next_sample_id"),
            "goal_sample_id": row.get("goal_sample_id"),
            "operation": row.get("operation"),
            **latent_delta_metrics(
                current,
                next_tokens,
                goal,
                token_threshold=args.token_threshold,
                dim_threshold=args.dim_threshold,
                lse_temperature=args.lse_temperature,
            ),
        }

        if args.include_point_chamfer:
            current_points = load_points(
                point_path_for_sample(point_cloud_dir, row["state_t_sample_id"]),
                num_points,
            )
            next_points = load_points(
                point_path_for_sample(point_cloud_dir, row["state_next_sample_id"]),
                num_points,
            )
            goal_points = load_points(
                point_path_for_sample(point_cloud_dir, row["goal_sample_id"]),
                num_points,
            )
            item["point_current_next_chamfer"] = chamfer_pair(
                current_points,
                next_points,
                args.chamfer_max_points,
            )
            item["point_current_goal_chamfer"] = chamfer_pair(
                current_points,
                goal_points,
                args.chamfer_max_points,
            )
            item["point_next_goal_chamfer"] = chamfer_pair(
                next_points,
                goal_points,
                args.chamfer_max_points,
            )

        if args.include_decoded_chamfer:
            if model is None:
                raise RuntimeError("State tokenizer was not loaded.")
            decoded_current = decode_tokens(model, current.unsqueeze(0), device, args.precision).squeeze(0)
            decoded_next = decode_tokens(model, next_tokens.unsqueeze(0), device, args.precision).squeeze(0)
            decoded_goal = decode_tokens(model, goal.unsqueeze(0), device, args.precision).squeeze(0)
            item["decoded_current_next_chamfer"] = chamfer_pair(
                decoded_current,
                decoded_next,
                args.chamfer_max_points,
            )
            item["decoded_current_goal_chamfer"] = chamfer_pair(
                decoded_current,
                decoded_goal,
                args.chamfer_max_points,
            )
            item["decoded_next_goal_chamfer"] = chamfer_pair(
                decoded_next,
                decoded_goal,
                args.chamfer_max_points,
            )

        results.append(item)

    report = {
        "manifest": args.manifest.as_posix(),
        "num_transitions": len(results),
        "token_shape": list(load_tokens(resolve_manifest_path(rows[0]["r_t_path"], project_root)).shape),
        "token_threshold": args.token_threshold,
        "dim_threshold": args.dim_threshold,
        "lse_temperature": args.lse_temperature,
        "include_point_chamfer": args.include_point_chamfer,
        "include_decoded_chamfer": args.include_decoded_chamfer,
        "summary": build_summary(results),
        "by_operation": operation_summary(results),
        "notes": {
            "next_current_mse": "mean((R_next - R_t)^2) over all tokens and latent dimensions",
            "changed_token_rate": "fraction of state tokens whose token-level MSE exceeds token_threshold",
            "token_topk_energy_share": "how concentrated the R_next-R_t energy is in the largest-changing tokens",
            "token_mse_lse": "logsumexp aggregation of token MSE; larger lse_over_mean means mean MSE is hiding peak token changes",
        },
    }

    if args.out_jsonl is not None:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
