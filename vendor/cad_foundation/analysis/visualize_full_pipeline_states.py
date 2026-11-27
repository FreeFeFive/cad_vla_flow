"""Visualize full-pipeline predicted next states before FreeCAD rendering."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from cad_foundation.inference.full_pipeline_inference import (
    encode_points,
    load_jsonl,
    load_points,
    load_state_tokenizer,
    point_path_for_sample,
)
from cad_foundation.models.state_tokenizer import chamfer_distance
from cad_foundation.training.train_state_tokenizer import load_config, resolve_path


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["transition_id"]] = row
    return rows


def pick_rows(
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    latents_dir: Path,
    *,
    num: int,
    seed: int,
    final_per_design: bool,
    transition_ids: list[str] | None = None,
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
    if final_per_design:
        by_design: dict[str, dict[str, Any]] = {}
        for row in usable:
            current = by_design.get(row["design_id"])
            if current is None or int(row.get("step_index", -1)) > int(current.get("step_index", -1)):
                by_design[row["design_id"]] = row
        usable = list(by_design.values())

    if len(usable) < num:
        raise ValueError(f"Only {len(usable)} usable rows are available, cannot sample {num}.")
    rng = random.Random(seed)
    return rng.sample(usable, num)


def tensor_points(path: Path, num_points: int) -> torch.Tensor:
    return load_points(path, num_points).float()


def decode_predicted_points(
    *,
    state_tokenizer: torch.nn.Module,
    latents_path: Path,
    device: torch.device,
) -> torch.Tensor:
    payload = torch.load(latents_path, map_location="cpu")
    tokens = payload["predicted_next_tokens"].unsqueeze(0).to(device).float()
    with torch.no_grad():
        return state_tokenizer.decode(tokens).squeeze(0).detach().cpu().float()


def reconstruct_points(
    *,
    state_tokenizer: torch.nn.Module,
    points: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    with torch.no_grad():
        tokens = state_tokenizer.encode(points.unsqueeze(0).to(device).float())
        return state_tokenizer.decode(tokens).squeeze(0).detach().cpu().float()


def chamfer_value(predicted: torch.Tensor, target: torch.Tensor) -> float:
    with torch.no_grad():
        return float(chamfer_distance(predicted.unsqueeze(0), target.unsqueeze(0), max_points=1024).item())


def axis_limits(groups: list[torch.Tensor]) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    stacked = torch.cat(groups, dim=0)
    mins = stacked.min(dim=0).values
    maxs = stacked.max(dim=0).values
    center = (mins + maxs) * 0.5
    span = (maxs - mins).max().item()
    if span <= 0:
        span = 1.0
    half = span * 0.55
    return tuple((float(center[i] - half), float(center[i] + half)) for i in range(3))  # type: ignore[return-value]


def plot_points(ax: Any, points: torch.Tensor, title: str, limits: tuple[tuple[float, float], ...], color: str) -> None:
    if points.shape[0] > 2048:
        indices = torch.linspace(0, points.shape[0] - 1, 2048).round().long()
        points = points[indices]
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1.0, c=color, alpha=0.85)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_zlim(*limits[2])
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=-45)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])


def render_row(
    *,
    row: dict[str, Any],
    prediction: dict[str, Any],
    point_cloud_dir: Path,
    latents_dir: Path,
    out_dir: Path,
    state_tokenizer: torch.nn.Module,
    device: torch.device,
    num_points: int,
) -> dict[str, Any]:
    transition_id = row["transition_id"]
    current = tensor_points(point_path_for_sample(point_cloud_dir, row["state_t_sample_id"]), num_points)
    target_next = tensor_points(point_path_for_sample(point_cloud_dir, row["state_next_sample_id"]), num_points)
    goal = tensor_points(point_path_for_sample(point_cloud_dir, row["goal_sample_id"]), num_points)
    gt_next_decoded = reconstruct_points(
        state_tokenizer=state_tokenizer,
        points=target_next,
        device=device,
    )
    predicted = decode_predicted_points(
        state_tokenizer=state_tokenizer,
        latents_path=latents_dir / f"{transition_id}.pt",
        device=device,
    )
    limits = axis_limits([current, target_next, goal, gt_next_decoded, predicted])

    tokenizer_chamfer = chamfer_value(gt_next_decoded, target_next)
    dit_chamfer = chamfer_value(predicted, target_next)

    labels = prediction.get("labels") or {}
    dit_report = prediction.get("dit") or {}
    planner_report = prediction.get("planner") or prediction.get("state_transition") or dit_report
    planner_label = str(planner_report.get("kind") or "predicted").replace("_", " ")
    op = labels.get("operation", {})
    extent = labels.get("extent_type", {})
    title = (
        f"{transition_id}\n"
        f"operation {op.get('pred')} / gt {op.get('gt')} | "
        f"extent {extent.get('pred')} / gt {extent.get('gt')}"
    )

    fig = plt.figure(figsize=(15, 10), dpi=150)
    fig.suptitle(title, fontsize=11)
    panels = [
        ("Current point cloud", current, "#4C78A8"),
        ("GT next point cloud", target_next, "#54A24B"),
        (f"GT next decoded\nChamfer {tokenizer_chamfer:.4g}", gt_next_decoded, "#72B7B2"),
        (f"{planner_label} decoded next\nChamfer {dit_chamfer:.4g}", predicted, "#E45756"),
        ("Goal point cloud", goal, "#F58518"),
    ]
    for index, (panel_title, points, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(2, 3, index, projection="3d")
        plot_points(ax, points, panel_title, limits, color)

    ax = fig.add_subplot(2, 3, 6, projection="3d")
    plot_points(ax, target_next, f"GT next + {planner_label} overlay", limits, "#54A24B")
    overlay = predicted
    if overlay.shape[0] > 2048:
        indices = torch.linspace(0, overlay.shape[0] - 1, 2048).round().long()
        overlay = overlay[indices]
    ax.scatter(overlay[:, 0], overlay[:, 1], overlay[:, 2], s=1.0, c="#E45756", alpha=0.45)

    out_path = out_dir / f"{transition_id}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return {
        "transition_id": transition_id,
        "design_id": row["design_id"],
        "step_index": row.get("step_index"),
        "output_png": out_path.as_posix(),
        "pred_next_vs_gt_next_latent_mse": prediction.get("pred_next_vs_gt_next_latent_mse")
        or dit_report.get("pred_next_vs_gt_next_latent_mse"),
        "gt_next_decoded_chamfer": tokenizer_chamfer,
        "pred_decoded_next_chamfer": dit_chamfer,
        "dit_decoded_next_chamfer": dit_chamfer,
        "operation": op,
        "extent_type": extent,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--predicted-latents-dir", type=Path, required=True)
    parser.add_argument("--state-config", type=Path, default=Path("configs/state_tokenizer.yaml"))
    parser.add_argument("--state-checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--random-transitions", action="store_true")
    parser.add_argument("--transition-id", action="append", default=None)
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
        num=args.num,
        seed=args.seed,
        final_per_design=not args.random_transitions,
        transition_ids=args.transition_id,
    )

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    state_tokenizer = load_state_tokenizer(checkpoint_path, config, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        render_row(
            row=row,
            prediction=predictions[row["transition_id"]],
            point_cloud_dir=point_cloud_dir,
            latents_dir=args.predicted_latents_dir,
            out_dir=args.out_dir,
            state_tokenizer=state_tokenizer,
            device=device,
            num_points=num_points,
        )
        for row in selected
    ]

    summary = {
        "num_rendered": len(outputs),
        "out_dir": args.out_dir.as_posix(),
        "outputs": outputs,
    }
    summary_path = args.out_dir / "visualization_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
