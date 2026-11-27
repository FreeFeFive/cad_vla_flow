"""Cache DiT/Planner predicted next-state latents for causal inverse dynamics.

This script intentionally uses a generic condition text by default. The manifest
condition can contain action-level information, so it should not be used for a
causal deployment-style next-state cache unless explicitly requested.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from cad_foundation.models.trajectory_dit import DiffusionSchedule, TrajectoryDiT
from cad_foundation.training.train_trajectory_dit import (
    build_model as build_trajectory_model,
    load_config as load_trajectory_config,
    resolve_path as resolve_trajectory_path,
)


DEFAULT_CONDITION_TEXT = "Move the current CAD state one construction step toward the goal geometry."


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_tokens(path: Path) -> torch.Tensor:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    tokens = payload.get("tokens")
    if tokens is None:
        tokens = payload.get("predicted_next_tokens")
    if tokens is None:
        raise ValueError(f"Latent file is missing 'tokens': {path}")
    tokens = tokens.float()
    if tokens.ndim != 2:
        raise ValueError(f"Expected latent tokens [num_tokens, dim] at {path}, got {tuple(tokens.shape)}")
    return tokens


def resolve_latent_path(path_value: str | Path, workspace_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return workspace_root / path


class PredNextCacheDataset(Dataset):
    def __init__(self, manifests: list[Path], workspace_root: Path, *, limit: int | None = None) -> None:
        self.workspace_root = workspace_root
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for manifest in manifests:
            for row in load_jsonl(manifest):
                transition_id = str(row["transition_id"])
                if transition_id in seen:
                    continue
                seen.add(transition_id)
                rows.append(row)
                if limit is not None and len(rows) >= limit:
                    break
            if limit is not None and len(rows) >= limit:
                break
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        r_t_path = row.get("r_t_path")
        r_goal_path = row.get("r_goal_path")
        if r_t_path is None or r_goal_path is None:
            raise ValueError(f"Missing r_t_path/r_goal_path for transition {row.get('transition_id')}")
        return {
            "transition_id": str(row["transition_id"]),
            "r_t": load_tokens(resolve_latent_path(r_t_path, self.workspace_root)),
            "r_goal": load_tokens(resolve_latent_path(r_goal_path, self.workspace_root)),
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "transition_id": [item["transition_id"] for item in batch],
        "r_t": torch.stack([item["r_t"] for item in batch], dim=0),
        "r_goal": torch.stack([item["r_goal"] for item in batch], dim=0),
    }


@torch.no_grad()
def ddim_sample_next_tokens(
    *,
    model: TrajectoryDiT,
    schedule: DiffusionSchedule,
    current: torch.Tensor,
    goal: torch.Tensor,
    condition_text: list[str],
    sampling_steps: int,
    precision: str,
    sampling_init: str,
    sampling_start_timestep: int | None,
) -> torch.Tensor:
    device = current.device
    batch_size = current.shape[0]
    total_steps = schedule.timesteps
    start_timestep = total_steps - 1 if sampling_start_timestep is None else int(sampling_start_timestep)
    start_timestep = max(0, min(start_timestep, total_steps - 1))
    if sampling_init == "noise":
        x = torch.randn(batch_size, model.num_state_tokens, model.latent_dim, device=device)
    elif sampling_init in {"current", "goal"}:
        source = current if sampling_init == "current" else goal
        timesteps = torch.full((batch_size,), start_timestep, device=device, dtype=torch.long)
        x = schedule.q_sample(source, timesteps, torch.randn_like(source))
    else:
        raise ValueError(f"Unknown sampling_init={sampling_init!r}")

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
            alpha_prev = alphas_cumprod[timestep_values[index + 1]].reshape(1, 1, 1)
        else:
            alpha_prev = torch.ones((1, 1, 1), dtype=alpha_t.dtype, device=device)
        pred_x0 = (x - torch.sqrt(1.0 - alpha_t) * eps) / torch.sqrt(alpha_t).clamp(min=1.0e-8)
        x = torch.sqrt(alpha_prev) * pred_x0 + torch.sqrt(1.0 - alpha_prev) * eps
    return x.float()


def load_checkpoint_model(
    checkpoint_path: Path,
    config: dict[str, Any],
    config_path: Path,
    device: torch.device,
) -> TrajectoryDiT:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config") or config
    model = build_trajectory_model(checkpoint_config, config_path)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--workspace-root", type=Path, default=Path.cwd())
    parser.add_argument("--trajectory-config", type=Path, default=Path("configs/trajectory_dit.yaml"))
    parser.add_argument("--trajectory-checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/data1/LFM_data/cad_foundation_predicted_next/trajectory_dit_goal_conditioned_v1"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--sampling-init", default="current", choices=["noise", "current", "goal"])
    parser.add_argument("--sampling-start-timestep", type=int, default=None)
    parser.add_argument("--condition-text", default=DEFAULT_CONDITION_TEXT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.trajectory_config.resolve()
    config = load_trajectory_config(config_path)
    paths_cfg = config.get("paths", {})
    runs_dir = resolve_trajectory_path(paths_cfg.get("runs_dir", "runs"), config_path, must_exist=False)
    checkpoint_path = args.trajectory_checkpoint or (runs_dir / "trajectory_dit" / "latest.pt")
    checkpoint_path = resolve_trajectory_path(checkpoint_path, config_path, must_exist=True)
    diffusion_cfg = config.get("diffusion", {})
    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    model = load_checkpoint_model(checkpoint_path, config, config_path, device)
    schedule = DiffusionSchedule(
        timesteps=int(diffusion_cfg.get("timesteps", 1000)),
        beta_start=float(diffusion_cfg.get("beta_start", 1.0e-4)),
        beta_end=float(diffusion_cfg.get("beta_end", 0.02)),
        device=device,
    )
    dataset = PredNextCacheDataset(args.manifest, args.workspace_root, limit=args.limit)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    for batch in tqdm(loader, desc="cache_predicted_next", dynamic_ncols=True):
        out_paths = [args.out_dir / f"{transition_id}.pt" for transition_id in batch["transition_id"]]
        if not args.overwrite and all(path.exists() for path in out_paths):
            skipped += len(out_paths)
            continue
        current = batch["r_t"].to(device, non_blocking=True)
        goal = batch["r_goal"].to(device, non_blocking=True)
        condition_text = [args.condition_text for _ in batch["transition_id"]]
        predicted = ddim_sample_next_tokens(
            model=model,
            schedule=schedule,
            current=current,
            goal=goal,
            condition_text=condition_text,
            sampling_steps=args.sampling_steps,
            precision=args.precision,
            sampling_init=args.sampling_init,
            sampling_start_timestep=args.sampling_start_timestep,
        ).detach().cpu()
        for index, path in enumerate(out_paths):
            if path.exists() and not args.overwrite:
                skipped += 1
                continue
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            torch.save(
                {
                    "tokens": predicted[index],
                    "transition_id": batch["transition_id"][index],
                    "condition_text": args.condition_text,
                    "planner_kind": "trajectory_dit",
                    "trajectory_checkpoint": str(checkpoint_path),
                },
                tmp_path,
            )
            os.replace(tmp_path, path)
            written += 1
    print(json.dumps(
        {
            "manifests": [str(path) for path in args.manifest],
            "out_dir": str(args.out_dir),
            "checkpoint": str(checkpoint_path),
            "condition_text": args.condition_text,
            "written": written,
            "skipped": skipped,
            "total": len(dataset),
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
