"""Diagnose trajectory DiT denoising and sampling quality in latent space."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from cad_foundation.data.trajectory_dataset import Fusion360TrajectoryDataset, trajectory_collate
from cad_foundation.inference.full_pipeline_inference import ddim_sample_next_tokens
from cad_foundation.models.trajectory_dit import DiffusionSchedule, TrajectoryDiT
from cad_foundation.training.train_trajectory_dit import build_model, load_config, resolve_path


def load_checkpoint_model(
    checkpoint_path: Path,
    config: dict[str, Any],
    config_path: Path,
    device: torch.device,
) -> tuple[TrajectoryDiT, dict[str, Any]]:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config") or config
    model = build_model(checkpoint_config, config_path)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint


def tensor_stats(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().float()
    return {
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "rms": float(values.pow(2).mean().sqrt().item()),
        "max_abs": float(values.abs().max().item()),
    }


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p90": None, "max": None}
    ordered = sorted(values)

    def percentile(q: float) -> float:
        index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
        return ordered[index]

    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "median": percentile(0.5),
        "p90": percentile(0.9),
        "max": max(values),
    }


@torch.no_grad()
def ddim_denoise_from_tokens(
    *,
    model: TrajectoryDiT,
    schedule: DiffusionSchedule,
    initial_tokens: torch.Tensor,
    current: torch.Tensor,
    goal: torch.Tensor,
    condition_text: list[str],
    start_timestep: int,
    sampling_steps: int,
    precision: str,
) -> torch.Tensor:
    device = current.device
    batch_size = current.shape[0]
    x = initial_tokens.float()
    start_timestep = max(0, min(int(start_timestep), schedule.timesteps - 1))
    steps = max(1, min(int(sampling_steps), start_timestep + 1))
    timestep_values = torch.linspace(start_timestep, 0, steps, device=device).round().long()
    timestep_values = torch.unique_consecutive(timestep_values)
    if timestep_values[-1].item() != 0:
        timestep_values = torch.cat([timestep_values, torch.zeros(1, dtype=torch.long, device=device)])

    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    alphas_cumprod = schedule.alphas_cumprod

    for index, timestep in enumerate(timestep_values):
        timesteps = torch.full((batch_size,), int(timestep.item()), device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
            eps = model(x, current, goal, condition_text, timesteps).float()

        alpha_t = alphas_cumprod[timestep].reshape(1, 1, 1)
        if index + 1 < len(timestep_values):
            prev_timestep = timestep_values[index + 1]
            alpha_prev = alphas_cumprod[prev_timestep].reshape(1, 1, 1)
        else:
            alpha_prev = torch.ones((1, 1, 1), dtype=alpha_t.dtype, device=device)

        pred_x0 = (x - torch.sqrt(1.0 - alpha_t) * eps) / torch.sqrt(alpha_t).clamp(min=1.0e-8)
        x = torch.sqrt(alpha_prev) * pred_x0 + torch.sqrt(1.0 - alpha_prev) * eps

    return x.float()


def make_loader(
    manifest_path: Path,
    project_root: Path,
    batch_size: int,
    num_workers: int,
    limit: int,
    seed: int,
) -> DataLoader:
    dataset = Fusion360TrajectoryDataset(manifest_path=manifest_path, project_root=project_root)
    if limit > 0 and limit < len(dataset.rows):
        rng = random.Random(seed)
        indices = list(range(len(dataset.rows)))
        rng.shuffle(indices)
        dataset.rows = [dataset.rows[index] for index in indices[:limit]]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=trajectory_collate,
    )


@torch.no_grad()
def diagnose_batch(
    *,
    model: TrajectoryDiT,
    schedule: DiffusionSchedule,
    batch: dict[str, Any],
    device: torch.device,
    precision: str,
    timesteps: list[int],
    truncated_starts: list[int],
    sampling_steps: int,
    skip_sampling: bool,
) -> dict[str, Any]:
    current = batch["r_t"].to(device, non_blocking=True).float()
    target_next = batch["r_next"].to(device, non_blocking=True).float()
    goal = batch["r_goal"].to(device, non_blocking=True).float()
    text = batch["condition_text"]
    batch_size = current.shape[0]

    out: dict[str, Any] = {
        "target_stats": tensor_stats(target_next),
        "current_to_next_mse": ((current - target_next).pow(2).mean(dim=(1, 2))).detach().cpu().tolist(),
        "goal_to_next_mse": ((goal - target_next).pow(2).mean(dim=(1, 2))).detach().cpu().tolist(),
        "zero_to_next_mse": (target_next.pow(2).mean(dim=(1, 2))).detach().cpu().tolist(),
        "teacher_forced": {},
        "gt_noised_ddim": {},
    }

    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    for timestep in timesteps:
        timestep = max(0, min(int(timestep), schedule.timesteps - 1))
        t = torch.full((batch_size,), timestep, device=device, dtype=torch.long)
        noise = torch.randn_like(target_next)
        noisy_next = schedule.q_sample(target_next, t, noise)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
            eps = model(noisy_next, current, goal, text, t).float()
        pred_x0 = schedule.predict_x0_from_eps(noisy_next, t, eps)
        out["teacher_forced"].setdefault(str(timestep), {"noise_mse": [], "x0_mse": [], "pred_x0_stats": []})
        out["teacher_forced"][str(timestep)]["noise_mse"].extend(
            (eps - noise).pow(2).mean(dim=(1, 2)).detach().cpu().tolist()
        )
        out["teacher_forced"][str(timestep)]["x0_mse"].extend(
            (pred_x0 - target_next).pow(2).mean(dim=(1, 2)).detach().cpu().tolist()
        )
        out["teacher_forced"][str(timestep)]["pred_x0_stats"].append(tensor_stats(pred_x0))

    for start_timestep in truncated_starts:
        start_timestep = max(0, min(int(start_timestep), schedule.timesteps - 1))
        t = torch.full((batch_size,), start_timestep, device=device, dtype=torch.long)
        noise = torch.randn_like(target_next)
        noised_target = schedule.q_sample(target_next, t, noise)
        denoised = ddim_denoise_from_tokens(
            model=model,
            schedule=schedule,
            initial_tokens=noised_target,
            current=current,
            goal=goal,
            condition_text=text,
            start_timestep=start_timestep,
            sampling_steps=sampling_steps,
            precision=precision,
        )
        out["gt_noised_ddim"].setdefault(str(start_timestep), {"mse": [], "stats": []})
        out["gt_noised_ddim"][str(start_timestep)]["mse"].extend(
            (denoised - target_next).pow(2).mean(dim=(1, 2)).detach().cpu().tolist()
        )
        out["gt_noised_ddim"][str(start_timestep)]["stats"].append(tensor_stats(denoised))

    if not skip_sampling:
        sampled = ddim_sample_next_tokens(
            model=model,
            schedule=schedule,
            current=current,
            goal=goal,
            condition_text=text,
            sampling_steps=sampling_steps,
            precision=precision,
        )
        out["sampled_mse"] = ((sampled - target_next).pow(2).mean(dim=(1, 2))).detach().cpu().tolist()
        out["sampled_stats"] = tensor_stats(sampled)

    return out


def merge_stats(stats: list[dict[str, float]]) -> dict[str, float] | None:
    if not stats:
        return None
    return {key: sum(item[key] for item in stats) / len(stats) for key in stats[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/trajectory_dit.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--timesteps", default="0,50,100,250,500,750,999")
    parser.add_argument("--truncated-starts", default="50,100,250,500,750,999")
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--skip-sampling", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    diffusion_cfg = config.get("diffusion", {})
    runs_dir = resolve_path(paths_cfg.get("runs_dir", "runs"), config_path)
    checkpoint = resolve_path(
        args.checkpoint or runs_dir / "trajectory_dit" / "latest.pt",
        config_path,
        must_exist=True,
    )
    manifest = resolve_path(args.manifest, config_path, must_exist=True)
    project_root = Path.cwd()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    model, checkpoint_payload = load_checkpoint_model(checkpoint, config, config_path, device)
    schedule = DiffusionSchedule(
        timesteps=int(diffusion_cfg.get("timesteps", 1000)),
        beta_start=float(diffusion_cfg.get("beta_start", 1.0e-4)),
        beta_end=float(diffusion_cfg.get("beta_end", 0.02)),
        device=device,
    )
    timesteps = [int(item.strip()) for item in args.timesteps.split(",") if item.strip()]
    truncated_starts = [int(item.strip()) for item in args.truncated_starts.split(",") if item.strip()]
    loader = make_loader(
        manifest_path=manifest,
        project_root=project_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit=args.limit,
        seed=args.seed,
    )

    target_stats: list[dict[str, float]] = []
    sampled_stats: list[dict[str, float]] = []
    current_to_next: list[float] = []
    goal_to_next: list[float] = []
    zero_to_next: list[float] = []
    sampled_mse: list[float] = []
    teacher: dict[str, dict[str, list[Any]]] = {
        str(max(0, min(t, schedule.timesteps - 1))): {"noise_mse": [], "x0_mse": [], "pred_x0_stats": []}
        for t in timesteps
    }
    gt_noised_ddim: dict[str, dict[str, list[Any]]] = {
        str(max(0, min(t, schedule.timesteps - 1))): {"mse": [], "stats": []}
        for t in truncated_starts
    }

    for batch in tqdm(loader, desc="diagnose_trajectory_dit", dynamic_ncols=True):
        result = diagnose_batch(
            model=model,
            schedule=schedule,
            batch=batch,
            device=device,
            precision=args.precision,
            timesteps=timesteps,
            truncated_starts=truncated_starts,
            sampling_steps=args.sampling_steps,
            skip_sampling=args.skip_sampling,
        )
        target_stats.append(result["target_stats"])
        current_to_next.extend(float(value) for value in result["current_to_next_mse"])
        goal_to_next.extend(float(value) for value in result["goal_to_next_mse"])
        zero_to_next.extend(float(value) for value in result["zero_to_next_mse"])
        for key, values in result["teacher_forced"].items():
            teacher[key]["noise_mse"].extend(float(value) for value in values["noise_mse"])
            teacher[key]["x0_mse"].extend(float(value) for value in values["x0_mse"])
            teacher[key]["pred_x0_stats"].extend(values["pred_x0_stats"])
        for key, values in result["gt_noised_ddim"].items():
            gt_noised_ddim[key]["mse"].extend(float(value) for value in values["mse"])
            gt_noised_ddim[key]["stats"].extend(values["stats"])
        if "sampled_mse" in result:
            sampled_mse.extend(float(value) for value in result["sampled_mse"])
            sampled_stats.append(result["sampled_stats"])

    teacher_summary = {}
    for key, values in teacher.items():
        teacher_summary[key] = {
            "noise_mse": summarize(values["noise_mse"]),
            "x0_mse": summarize(values["x0_mse"]),
            "pred_x0_stats": merge_stats(values["pred_x0_stats"]),
        }
    gt_noised_ddim_summary = {}
    for key, values in gt_noised_ddim.items():
        gt_noised_ddim_summary[key] = {
            "mse": summarize(values["mse"]),
            "stats": merge_stats(values["stats"]),
        }

    report = {
        "manifest": manifest.as_posix(),
        "checkpoint": checkpoint.as_posix(),
        "checkpoint_epoch": int(checkpoint_payload.get("epoch", 0)),
        "checkpoint_step": int(checkpoint_payload.get("step", 0)),
        "limit": args.limit,
        "num_evaluated": len(current_to_next),
        "precision": args.precision,
        "sampling_steps": args.sampling_steps,
        "target_stats": merge_stats(target_stats),
        "sampled_stats": merge_stats(sampled_stats),
        "baseline_mse": {
            "current_to_next": summarize(current_to_next),
            "goal_to_next": summarize(goal_to_next),
            "zero_to_next": summarize(zero_to_next),
        },
        "teacher_forced": teacher_summary,
        "gt_noised_ddim": gt_noised_ddim_summary,
        "sampled_mse": summarize(sampled_mse),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
