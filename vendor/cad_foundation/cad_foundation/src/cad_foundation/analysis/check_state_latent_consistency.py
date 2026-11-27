"""Check whether online state-tokenizer encodings match exported latent files."""

from __future__ import annotations

import argparse
import json
import random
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
from cad_foundation.models.state_tokenizer import chamfer_distance
from cad_foundation.training.train_state_tokenizer import load_config, resolve_path


def resolve_manifest_path(path_value: str | Path, project_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root / path


def collect_sample_latents(rows: list[dict[str, Any]], project_root: Path) -> list[dict[str, Any]]:
    fields = [
        ("state_t_sample_id", "r_t_path", "current"),
        ("state_next_sample_id", "r_next_path", "next"),
        ("goal_sample_id", "r_goal_path", "goal"),
    ]
    by_sample: dict[str, dict[str, Any]] = {}
    for row in rows:
        for sample_key, path_key, role in fields:
            sample_id = row.get(sample_key)
            latent_path = row.get(path_key)
            if not sample_id or not latent_path:
                continue
            by_sample.setdefault(
                sample_id,
                {
                    "sample_id": sample_id,
                    "latent_path": resolve_manifest_path(latent_path, project_root),
                    "roles": set(),
                    "transition_ids": [],
                },
            )
            by_sample[sample_id]["roles"].add(role)
            if len(by_sample[sample_id]["transition_ids"]) < 3:
                by_sample[sample_id]["transition_ids"].append(row.get("transition_id"))

    samples = list(by_sample.values())
    for sample in samples:
        sample["roles"] = sorted(sample["roles"])
    return samples


def load_exported_tokens(path: Path) -> torch.Tensor:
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


@torch.no_grad()
def encode_batch(
    model: torch.nn.Module,
    points: torch.Tensor,
    device: torch.device,
    precision: str,
) -> torch.Tensor:
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
        return model.encode(points.to(device, non_blocking=True)).detach().cpu().float()


def summarize(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": sum(values) / max(len(values), 1),
        "median": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
        "max": max(values) if values else None,
    }


def per_item_chamfer(predicted: torch.Tensor, target: torch.Tensor, max_points: int) -> list[float]:
    values: list[float] = []
    with torch.no_grad():
        for index in range(predicted.shape[0]):
            values.append(
                float(
                    chamfer_distance(
                        predicted[index : index + 1],
                        target[index : index + 1],
                        max_points=max_points,
                    ).item()
                )
            )
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--state-config", type=Path, default=Path("configs/state_tokenizer.yaml"))
    parser.add_argument("--state-checkpoint", type=Path, default=None)
    parser.add_argument("--num", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--chamfer-max-points", type=int, default=1024)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    config_path = args.state_config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    project_root = Path.cwd()
    point_cloud_dir = resolve_path(paths_cfg["point_cloud_dir"], config_path, must_exist=True)
    runs_dir = resolve_path(paths_cfg.get("runs_dir", "runs"), config_path)
    checkpoint_path = resolve_path(
        args.state_checkpoint or runs_dir / "state_tokenizer" / "latest.pt",
        config_path,
        must_exist=True,
    )
    num_points = int(data_cfg.get("num_points", 2048))

    rows = load_jsonl(args.manifest)
    samples = collect_sample_latents(rows, project_root)
    samples = [sample for sample in samples if sample["latent_path"].exists()]
    rng = random.Random(args.seed)
    rng.shuffle(samples)
    if args.num > 0:
        samples = samples[: args.num]
    if not samples:
        raise ValueError("No samples with existing exported latent files were found.")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_state_tokenizer(checkpoint_path, config, device)

    rows_out: list[dict[str, Any]] = []
    mse_values: list[float] = []
    l2_values: list[float] = []
    online_recon_chamfer_values: list[float] = []
    exported_decode_chamfer_values: list[float] = []
    for start in tqdm(range(0, len(samples), args.batch_size), desc="check_state_latents", dynamic_ncols=True):
        batch = samples[start : start + args.batch_size]
        points = torch.stack(
            [load_points(point_path_for_sample(point_cloud_dir, item["sample_id"]), num_points) for item in batch],
            dim=0,
        )
        online_tokens = encode_batch(model, points, device, args.precision)
        exported_tokens = torch.stack([load_exported_tokens(item["latent_path"]) for item in batch], dim=0)
        with torch.no_grad():
            online_decoded = model.decode(online_tokens.to(device)).detach().cpu().float()
            exported_decoded = model.decode(exported_tokens.to(device)).detach().cpu().float()
        online_chamfer = per_item_chamfer(online_decoded, points, args.chamfer_max_points)
        exported_chamfer = per_item_chamfer(exported_decoded, points, args.chamfer_max_points)
        mse = (online_tokens - exported_tokens).pow(2).mean(dim=(1, 2))
        l2 = (online_tokens - exported_tokens).pow(2).sum(dim=(1, 2)).sqrt()
        for index, item in enumerate(batch):
            mse_value = float(mse[index].item())
            l2_value = float(l2[index].item())
            online_chamfer_value = online_chamfer[index]
            exported_chamfer_value = exported_chamfer[index]
            mse_values.append(mse_value)
            l2_values.append(l2_value)
            online_recon_chamfer_values.append(online_chamfer_value)
            exported_decode_chamfer_values.append(exported_chamfer_value)
            rows_out.append(
                {
                    "sample_id": item["sample_id"],
                    "latent_path": item["latent_path"].as_posix(),
                    "roles": item["roles"],
                    "transition_ids": item["transition_ids"],
                    "token_mse": mse_value,
                    "token_l2": l2_value,
                    "online_recon_chamfer": online_chamfer_value,
                    "exported_decode_chamfer": exported_chamfer_value,
                    "exported_minus_online_chamfer": exported_chamfer_value - online_chamfer_value,
                }
            )

    report = {
        "manifest": args.manifest.as_posix(),
        "state_checkpoint": checkpoint_path.as_posix(),
        "num_checked": len(rows_out),
        "token_mse": summarize(mse_values),
        "token_l2": summarize(l2_values),
        "online_recon_chamfer": summarize(online_recon_chamfer_values),
        "exported_decode_chamfer": summarize(exported_decode_chamfer_values),
        "worst_by_mse": sorted(rows_out, key=lambda item: item["token_mse"], reverse=True)[:10],
        "worst_by_exported_decode_chamfer": sorted(
            rows_out,
            key=lambda item: item["exported_decode_chamfer"],
            reverse=True,
        )[:10],
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
