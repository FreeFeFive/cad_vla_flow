"""Compare predicted next-state latents with current/next/goal anchors."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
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


ANCHORS = ("current", "next", "goal")


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                predictions[row["transition_id"]] = row
    return predictions


def load_predicted_tokens(path: Path) -> torch.Tensor:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if "predicted_next_tokens" in payload:
        tokens = payload["predicted_next_tokens"]
    elif "tokens" in payload:
        tokens = payload["tokens"]
    else:
        raise KeyError(f"Could not find predicted_next_tokens/tokens in {path}")
    tokens = tokens.float()
    if tokens.ndim != 2:
        raise ValueError(f"Expected [num_tokens, dim] at {path}, got {tuple(tokens.shape)}")
    return tokens


def load_anchor_points(row: dict[str, Any], point_cloud_dir: Path, num_points: int) -> dict[str, torch.Tensor]:
    return {
        "current": load_points(point_path_for_sample(point_cloud_dir, row["state_t_sample_id"]), num_points),
        "next": load_points(point_path_for_sample(point_cloud_dir, row["state_next_sample_id"]), num_points),
        "goal": load_points(point_path_for_sample(point_cloud_dir, row["goal_sample_id"]), num_points),
    }


@torch.no_grad()
def encode_points(
    model: torch.nn.Module,
    points: torch.Tensor,
    device: torch.device,
    precision: str,
) -> torch.Tensor:
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
        return model.encode(points.to(device, non_blocking=True)).detach().cpu().float()


@torch.no_grad()
def decode_tokens(model: torch.nn.Module, tokens: torch.Tensor, device: torch.device) -> torch.Tensor:
    return model.decode(tokens.to(device, non_blocking=True)).detach().cpu().float()


def deterministic_subsample(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if max_points <= 0 or points.shape[0] <= max_points:
        return points.float()
    indices = torch.linspace(0, points.shape[0] - 1, max_points).round().long()
    return points[indices].float()


def chamfer_pair(predicted: torch.Tensor, target: torch.Tensor, max_points: int) -> float:
    predicted = deterministic_subsample(predicted, max_points)
    target = deterministic_subsample(target, max_points)
    distances = torch.cdist(predicted.unsqueeze(0), target.unsqueeze(0), p=2).pow(2)
    pred_to_target = distances.min(dim=2).values.mean(dim=1)
    target_to_pred = distances.min(dim=1).values.mean(dim=1)
    return float((pred_to_target + target_to_pred).item())


def nearest_anchor(metrics: dict[str, float]) -> str:
    return min(ANCHORS, key=lambda anchor: metrics[anchor])


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def summarize_values(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": sum(values) / max(len(values), 1),
        "median": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def summarize_counts(values: list[str], total: int) -> dict[str, dict[str, float | int]]:
    counts = Counter(values)
    return {
        anchor: {
            "count": int(counts.get(anchor, 0)),
            "rate": float(counts.get(anchor, 0) / max(total, 1)),
        }
        for anchor in ANCHORS
    }


def pick_rows(
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    latents_dir: Path,
    *,
    limit: int,
    seed: int,
    transition_ids: list[str] | None,
) -> list[dict[str, Any]]:
    if transition_ids:
        by_id = {row["transition_id"]: row for row in rows}
        missing = [
            transition_id
            for transition_id in transition_ids
            if transition_id not in by_id
            or transition_id not in predictions
            or not (latents_dir / f"{transition_id}.pt").exists()
        ]
        if missing:
            raise ValueError(f"Missing manifest/prediction/latent for transition ids: {missing}")
        return [by_id[transition_id] for transition_id in transition_ids]

    usable = [
        row
        for row in rows
        if row["transition_id"] in predictions and (latents_dir / f"{row['transition_id']}.pt").exists()
    ]
    if limit > 0:
        rng = random.Random(seed)
        rng.shuffle(usable)
        usable = usable[:limit]
    return usable


def prediction_latent_mse(prediction: dict[str, Any]) -> float | None:
    value = prediction.get("pred_next_vs_gt_next_latent_mse")
    if value is None:
        value = (prediction.get("dit") or {}).get("pred_next_vs_gt_next_latent_mse")
    return None if value is None else float(value)


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    latent_nearest = [item["latent_nearest"] for item in results]
    chamfer_nearest = [item["decoded_chamfer_nearest"] for item in results]
    metric_summary: dict[str, Any] = {}
    for metric_group in ("latent_mse", "decoded_chamfer"):
        metric_summary[metric_group] = {
            anchor: summarize_values([float(item[metric_group][anchor]) for item in results])
            for anchor in ANCHORS
        }

    latent_next_minus_current = [
        float(item["latent_mse"]["next"] - item["latent_mse"]["current"]) for item in results
    ]
    chamfer_next_minus_current = [
        float(item["decoded_chamfer"]["next"] - item["decoded_chamfer"]["current"]) for item in results
    ]

    return {
        "num_compared": len(results),
        "latent_nearest_counts": summarize_counts(latent_nearest, len(results)),
        "decoded_chamfer_nearest_counts": summarize_counts(chamfer_nearest, len(results)),
        "both_nearest_next_rate": sum(
            1
            for item in results
            if item["latent_nearest"] == "next" and item["decoded_chamfer_nearest"] == "next"
        )
        / max(len(results), 1),
        "both_nearest_current_rate": sum(
            1
            for item in results
            if item["latent_nearest"] == "current" and item["decoded_chamfer_nearest"] == "current"
        )
        / max(len(results), 1),
        "next_minus_current": {
            "latent_mse": summarize_values(latent_next_minus_current),
            "decoded_chamfer": summarize_values(chamfer_next_minus_current),
            "note": "negative means prediction is closer to next than current",
        },
        "metrics": metric_summary,
        "most_next_like_by_chamfer": sorted(
            results,
            key=lambda item: item["decoded_chamfer"]["next"] - item["decoded_chamfer"]["current"],
        )[:10],
        "most_current_like_by_chamfer": sorted(
            results,
            key=lambda item: item["decoded_chamfer"]["next"] - item["decoded_chamfer"]["current"],
            reverse=True,
        )[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--predicted-latents-dir", type=Path, required=True)
    parser.add_argument("--state-config", type=Path, default=Path("configs/state_tokenizer.yaml"))
    parser.add_argument("--state-checkpoint", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--chamfer-max-points", type=int, default=1024)
    parser.add_argument("--transition-id", action="append", default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, default=None)
    args = parser.parse_args()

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

    rows = load_jsonl(args.manifest)
    predictions = load_predictions(args.predictions_jsonl)
    selected = pick_rows(
        rows,
        predictions,
        args.predicted_latents_dir,
        limit=args.limit,
        seed=args.seed,
        transition_ids=args.transition_id,
    )
    if not selected:
        raise ValueError("No rows with matching predictions and predicted latents were found.")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_state_tokenizer(checkpoint_path, config, device)

    results: list[dict[str, Any]] = []
    for start in tqdm(range(0, len(selected), args.batch_size), desc="compare_pred_anchor", dynamic_ncols=True):
        batch = selected[start : start + args.batch_size]
        batch_anchor_points = [load_anchor_points(row, point_cloud_dir, num_points) for row in batch]
        anchor_points = {
            anchor: torch.stack(
                [
                    points[anchor]
                    for points in batch_anchor_points
                ],
                dim=0,
            )
            for anchor in ANCHORS
        }
        anchor_tokens = {
            anchor: encode_points(model, anchor_points[anchor], device, args.precision)
            for anchor in ANCHORS
        }
        predicted_tokens = torch.stack(
            [
                load_predicted_tokens(args.predicted_latents_dir / f"{row['transition_id']}.pt")
                for row in batch
            ],
            dim=0,
        )
        decoded_pred = decode_tokens(model, predicted_tokens, device)

        latent_mse = {
            anchor: (predicted_tokens - anchor_tokens[anchor]).pow(2).mean(dim=(1, 2))
            for anchor in ANCHORS
        }
        decoded_chamfer: dict[str, list[float]] = {anchor: [] for anchor in ANCHORS}
        for index in range(len(batch)):
            for anchor in ANCHORS:
                decoded_chamfer[anchor].append(
                    chamfer_pair(
                        decoded_pred[index],
                        anchor_points[anchor][index],
                        max_points=args.chamfer_max_points,
                    )
                )

        for index, row in enumerate(batch):
            latent_values = {anchor: float(latent_mse[anchor][index].item()) for anchor in ANCHORS}
            chamfer_values = {anchor: float(decoded_chamfer[anchor][index]) for anchor in ANCHORS}
            prediction = predictions[row["transition_id"]]
            results.append(
                {
                    "transition_id": row["transition_id"],
                    "design_id": row["design_id"],
                    "step_index": row.get("step_index"),
                    "state_t_sample_id": row["state_t_sample_id"],
                    "state_next_sample_id": row["state_next_sample_id"],
                    "goal_sample_id": row["goal_sample_id"],
                    "latent_mse": latent_values,
                    "latent_nearest": nearest_anchor(latent_values),
                    "decoded_chamfer": chamfer_values,
                    "decoded_chamfer_nearest": nearest_anchor(chamfer_values),
                    "next_minus_current": {
                        "latent_mse": latent_values["next"] - latent_values["current"],
                        "decoded_chamfer": chamfer_values["next"] - chamfer_values["current"],
                    },
                    "reported_pred_next_latent_mse": prediction_latent_mse(prediction),
                    "operation": (prediction.get("labels") or {}).get("operation"),
                    "extent_type": (prediction.get("labels") or {}).get("extent_type"),
                }
            )

    summary = build_summary(results)
    report = {
        "manifest": args.manifest.as_posix(),
        "predictions_jsonl": args.predictions_jsonl.as_posix(),
        "predicted_latents_dir": args.predicted_latents_dir.as_posix(),
        "state_checkpoint": checkpoint_path.as_posix(),
        "num_points": num_points,
        "chamfer_max_points": args.chamfer_max_points,
        **summary,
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
