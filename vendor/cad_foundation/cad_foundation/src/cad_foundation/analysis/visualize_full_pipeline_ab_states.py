"""Visualize two full-pipeline next-state predictions side by side."""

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

from cad_foundation.analysis.visualize_full_pipeline_states import (
    axis_limits,
    chamfer_value,
    decode_predicted_points,
    load_predictions,
    plot_points,
    reconstruct_points,
    tensor_points,
)
from cad_foundation.inference.full_pipeline_inference import (
    load_jsonl,
    load_state_tokenizer,
    point_path_for_sample,
)
from cad_foundation.training.train_state_tokenizer import load_config, resolve_path


def latent_mse(prediction: dict[str, Any]) -> float | None:
    value = prediction.get("pred_next_vs_gt_next_latent_mse")
    if value is None:
        value = (prediction.get("dit") or {}).get("pred_next_vs_gt_next_latent_mse")
    return None if value is None else float(value)


def format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def label_pair(prediction: dict[str, Any], key: str) -> dict[str, Any]:
    return (prediction.get("labels") or {}).get(key, {})


def has_prediction(
    transition_id: str,
    predictions: dict[str, dict[str, Any]],
    latents_dir: Path,
) -> bool:
    return transition_id in predictions and (latents_dir / f"{transition_id}.pt").exists()


def pick_common_rows(
    rows: list[dict[str, Any]],
    predictions_a: dict[str, dict[str, Any]],
    latents_a: Path,
    predictions_b: dict[str, dict[str, Any]],
    latents_b: Path,
    *,
    num: int,
    seed: int,
    final_per_design: bool,
    transition_ids: list[str] | None,
) -> list[dict[str, Any]]:
    if transition_ids:
        by_id = {row["transition_id"]: row for row in rows}
        missing = [
            transition_id
            for transition_id in transition_ids
            if transition_id not in by_id
            or not has_prediction(transition_id, predictions_a, latents_a)
            or not has_prediction(transition_id, predictions_b, latents_b)
        ]
        if missing:
            raise ValueError(f"Missing manifest/prediction/latent for transition ids: {missing}")
        return [by_id[transition_id] for transition_id in transition_ids]

    usable = [
        row
        for row in rows
        if has_prediction(row["transition_id"], predictions_a, latents_a)
        and has_prediction(row["transition_id"], predictions_b, latents_b)
    ]
    if final_per_design:
        by_design: dict[str, dict[str, Any]] = {}
        for row in usable:
            current = by_design.get(row["design_id"])
            if current is None or int(row.get("step_index", -1)) > int(current.get("step_index", -1)):
                by_design[row["design_id"]] = row
        usable = list(by_design.values())

    if len(usable) < num:
        raise ValueError(f"Only {len(usable)} common rows are available, cannot sample {num}.")
    rng = random.Random(seed)
    return rng.sample(usable, num)


def scatter_overlay(
    ax: Any,
    points: torch.Tensor,
    *,
    color: str,
    alpha: float,
) -> None:
    if points.shape[0] > 2048:
        indices = torch.linspace(0, points.shape[0] - 1, 2048).round().long()
        points = points[indices]
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1.0, c=color, alpha=alpha)


def render_row(
    *,
    row: dict[str, Any],
    prediction_a: dict[str, Any],
    prediction_b: dict[str, Any],
    name_a: str,
    name_b: str,
    latents_a: Path,
    latents_b: Path,
    point_cloud_dir: Path,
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
    predicted_a = decode_predicted_points(
        state_tokenizer=state_tokenizer,
        latents_path=latents_a / f"{transition_id}.pt",
        device=device,
    )
    predicted_b = decode_predicted_points(
        state_tokenizer=state_tokenizer,
        latents_path=latents_b / f"{transition_id}.pt",
        device=device,
    )

    limits = axis_limits([current, target_next, goal, gt_next_decoded, predicted_a, predicted_b])
    tokenizer_chamfer = chamfer_value(gt_next_decoded, target_next)
    chamfer_a = chamfer_value(predicted_a, target_next)
    chamfer_b = chamfer_value(predicted_b, target_next)

    op_a = label_pair(prediction_a, "operation")
    op_b = label_pair(prediction_b, "operation")
    extent_a = label_pair(prediction_a, "extent_type")
    extent_b = label_pair(prediction_b, "extent_type")

    fig = plt.figure(figsize=(18, 9), dpi=150)
    fig.suptitle(
        (
            f"{transition_id}\n"
            f"{name_a}: op {op_a.get('pred')} / gt {op_a.get('gt')} | "
            f"{name_b}: op {op_b.get('pred')} / gt {op_b.get('gt')}"
        ),
        fontsize=10,
    )
    panels = [
        ("Current point cloud", current, "#4C78A8"),
        ("GT next point cloud", target_next, "#54A24B"),
        (f"GT next decoded\nChamfer {tokenizer_chamfer:.4g}", gt_next_decoded, "#72B7B2"),
        ("Goal point cloud", goal, "#F58518"),
        (
            f"{name_a} decoded next\nChamfer {chamfer_a:.4g} | MSE {format_metric(latent_mse(prediction_a))}",
            predicted_a,
            "#E45756",
        ),
        (
            f"{name_b} decoded next\nChamfer {chamfer_b:.4g} | MSE {format_metric(latent_mse(prediction_b))}",
            predicted_b,
            "#B279A2",
        ),
    ]
    for index, (panel_title, points, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(2, 4, index, projection="3d")
        plot_points(ax, points, panel_title, limits, color)

    ax = fig.add_subplot(2, 4, 7, projection="3d")
    plot_points(ax, target_next, f"GT next + {name_a}", limits, "#54A24B")
    scatter_overlay(ax, predicted_a, color="#E45756", alpha=0.45)

    ax = fig.add_subplot(2, 4, 8, projection="3d")
    plot_points(ax, target_next, f"GT next + {name_b}", limits, "#54A24B")
    scatter_overlay(ax, predicted_b, color="#B279A2", alpha=0.45)

    out_path = out_dir / f"{transition_id}.png"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "transition_id": transition_id,
        "design_id": row["design_id"],
        "step_index": row.get("step_index"),
        "output_png": out_path.as_posix(),
        "gt_next_decoded_chamfer": tokenizer_chamfer,
        "a": {
            "name": name_a,
            "pred_next_vs_gt_next_latent_mse": latent_mse(prediction_a),
            "dit_decoded_next_chamfer": chamfer_a,
            "operation": op_a,
            "extent_type": extent_a,
        },
        "b": {
            "name": name_b,
            "pred_next_vs_gt_next_latent_mse": latent_mse(prediction_b),
            "dit_decoded_next_chamfer": chamfer_b,
            "operation": op_b,
            "extent_type": extent_b,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--a-predictions-jsonl", type=Path, required=True)
    parser.add_argument("--a-latents-dir", type=Path, required=True)
    parser.add_argument("--a-name", default="A")
    parser.add_argument("--b-predictions-jsonl", type=Path, required=True)
    parser.add_argument("--b-latents-dir", type=Path, required=True)
    parser.add_argument("--b-name", default="B")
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
    predictions_a = load_predictions(args.a_predictions_jsonl)
    predictions_b = load_predictions(args.b_predictions_jsonl)
    selected = pick_common_rows(
        rows,
        predictions_a,
        args.a_latents_dir,
        predictions_b,
        args.b_latents_dir,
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
            prediction_a=predictions_a[row["transition_id"]],
            prediction_b=predictions_b[row["transition_id"]],
            name_a=args.a_name,
            name_b=args.b_name,
            latents_a=args.a_latents_dir,
            latents_b=args.b_latents_dir,
            point_cloud_dir=point_cloud_dir,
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
        "a_predictions_jsonl": args.a_predictions_jsonl.as_posix(),
        "a_latents_dir": args.a_latents_dir.as_posix(),
        "b_predictions_jsonl": args.b_predictions_jsonl.as_posix(),
        "b_latents_dir": args.b_latents_dir.as_posix(),
        "outputs": outputs,
    }
    summary_path = args.out_dir / "visualization_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
