"""Run point-cloud-to-state, next-state planning, and CAD action prediction."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from cad_foundation.data.inverse_dynamics_dataset import (
    COUNT_KEYS,
    GEOMETRY_KEYS,
    PROFILE_BBOX_LOCAL_KEYS,
    PROFILE_CURVE_PARAM_LOCAL_KEYS,
    PROFILE_CURVE_PARAM_KEYS,
    THETA_KEYS,
)
from cad_foundation.inference.predict_inverse_dynamics import (
    build_predicted_action,
    count_bin_to_value,
    default_geometry_stats,
    default_profile_curve_param_stats,
    denormalize_profile_curve_params,
    denormalize_geometry,
    denormalize_theta,
    inverse_mapping,
    label_from_id,
    load_checkpoint_model as load_inverse_checkpoint_model,
    logits_to_list,
    metadata_batch_from_rows,
    nested_tensor_to_list,
    select_curve_slots,
    tensor_values,
)
from cad_foundation.models.state_tokenizer import GeometryStateTokenizer
from cad_foundation.models.state_transition_flow import StateTransitionFlowTransformer, euler_integrate_flow
from cad_foundation.models.state_transition import StateTransitionTransformer
from cad_foundation.models.trajectory_dit import DiffusionSchedule, TrajectoryDiT
from cad_foundation.training.train_state_transition_flow import (
    build_model as build_state_transition_flow_model,
    load_config as load_state_transition_flow_config,
    resolve_path as resolve_state_transition_flow_path,
)
from cad_foundation.training.train_inverse_dynamics_head import (
    CLASS_KEYS,
    normalize_label,
    resolve_path as resolve_inverse_path,
)
from cad_foundation.training.train_state_tokenizer import (
    build_model as build_state_tokenizer,
    load_config as load_state_config,
    resolve_path as resolve_state_path,
)
from cad_foundation.training.train_state_transition import (
    build_model as build_state_transition_model,
    load_config as load_state_transition_config,
    resolve_path as resolve_state_transition_path,
)
from cad_foundation.training.train_trajectory_dit import (
    build_model as build_trajectory_model,
    load_config as load_trajectory_config,
    resolve_path as resolve_trajectory_path,
)
from cad_foundation.training.train_inverse_dynamics_head import load_config as load_inverse_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def point_path_for_sample(point_cloud_dir: Path, sample_id: str) -> Path:
    return point_cloud_dir / f"{sample_id}.points.json"


def load_points(path: Path, num_points: int) -> torch.Tensor:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    points = torch.tensor(payload["points"], dtype=torch.float32)
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"Invalid point cloud shape {tuple(points.shape)} at {path}")
    count = points.shape[0]
    if count == 0:
        raise ValueError(f"Empty point cloud: {path}")
    if count == num_points:
        return points
    if count > num_points:
        # Deterministic sampling keeps full-pipeline evaluation reproducible.
        indices = torch.linspace(0, count - 1, num_points).round().long()
        return points[indices]
    repeats = math.ceil(num_points / count)
    return points.repeat((repeats, 1))[:num_points]


class FullPipelineDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], point_cloud_dir: Path, num_points: int) -> None:
        self.rows = rows
        self.point_cloud_dir = point_cloud_dir
        self.num_points = num_points

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        current_path = point_path_for_sample(self.point_cloud_dir, row["state_t_sample_id"])
        next_path = point_path_for_sample(self.point_cloud_dir, row["state_next_sample_id"])
        goal_path = point_path_for_sample(self.point_cloud_dir, row["goal_sample_id"])
        return {
            "row": row,
            "transition_id": row["transition_id"],
            "design_id": row["design_id"],
            "state_t_sample_id": row["state_t_sample_id"],
            "state_next_sample_id": row["state_next_sample_id"],
            "goal_sample_id": row["goal_sample_id"],
            "condition_text": row.get("condition_text") or "",
            "current_points": load_points(current_path, self.num_points),
            "next_points": load_points(next_path, self.num_points),
            "goal_points": load_points(goal_path, self.num_points),
        }


def full_pipeline_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "row": [item["row"] for item in batch],
        "transition_id": [item["transition_id"] for item in batch],
        "design_id": [item["design_id"] for item in batch],
        "state_t_sample_id": [item["state_t_sample_id"] for item in batch],
        "state_next_sample_id": [item["state_next_sample_id"] for item in batch],
        "goal_sample_id": [item["goal_sample_id"] for item in batch],
        "condition_text": [item["condition_text"] for item in batch],
        "current_points": torch.stack([item["current_points"] for item in batch], dim=0),
        "next_points": torch.stack([item["next_points"] for item in batch], dim=0),
        "goal_points": torch.stack([item["goal_points"] for item in batch], dim=0),
    }


def load_state_tokenizer(checkpoint_path: Path, config: dict[str, Any], device: torch.device) -> GeometryStateTokenizer:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = (checkpoint.get("config") or config).get("model", config.get("model", {}))
    model = build_state_tokenizer(model_cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def load_trajectory_checkpoint_model(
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
    model = build_trajectory_model(checkpoint_config, config_path)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint


def load_state_transition_checkpoint_model(
    checkpoint_path: Path,
    config: dict[str, Any],
    config_path: Path,
    device: torch.device,
) -> tuple[StateTransitionTransformer, dict[str, Any]]:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config") or config
    model = build_state_transition_model(checkpoint_config, config_path)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint


def load_state_transition_flow_checkpoint_model(
    checkpoint_path: Path,
    config: dict[str, Any],
    config_path: Path,
    device: torch.device,
) -> tuple[StateTransitionFlowTransformer, dict[str, Any]]:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_config = checkpoint.get("config") or config
    model = build_state_transition_flow_model(checkpoint_config, config_path)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def encode_points(
    model: GeometryStateTokenizer,
    points: torch.Tensor,
    device: torch.device,
    precision: str,
) -> torch.Tensor:
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
        return model.encode(points.to(device, non_blocking=True)).float()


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
    sampling_init: str = "noise",
    sampling_start_timestep: int | None = None,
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
            prev_timestep = timestep_values[index + 1]
            alpha_prev = alphas_cumprod[prev_timestep].reshape(1, 1, 1)
        else:
            alpha_prev = torch.ones((1, 1, 1), dtype=alpha_t.dtype, device=device)

        pred_x0 = (x - torch.sqrt(1.0 - alpha_t) * eps) / torch.sqrt(alpha_t).clamp(min=1.0e-8)
        x = torch.sqrt(alpha_prev) * pred_x0 + torch.sqrt(1.0 - alpha_prev) * eps

    return x.float()


@torch.no_grad()
def predict_state_transition_next_tokens(
    *,
    model: StateTransitionTransformer,
    current: torch.Tensor,
    goal: torch.Tensor,
    condition_text: list[str],
    precision: str,
) -> torch.Tensor:
    device = current.device
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
        outputs = model(current, goal, condition_text)
    return outputs["predicted_next"].float()


@torch.no_grad()
def predict_state_transition_flow_next_tokens(
    *,
    model: StateTransitionFlowTransformer,
    current: torch.Tensor,
    goal: torch.Tensor,
    condition_text: list[str],
    precision: str,
    flow_steps: int,
    flow_start_noise_scale: float = 0.0,
) -> torch.Tensor:
    device = current.device
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
        predicted_next = euler_integrate_flow(
            model,
            current,
            goal,
            condition_text,
            steps=flow_steps,
            start_noise_scale=flow_start_noise_scale,
        )
    return predicted_next.float()


def inverse_predict_batch(
    *,
    inverse_model: torch.nn.Module,
    vocab: dict[str, dict[str, int]],
    curve_vocab: dict[str, dict[str, int]],
    theta_stats: dict[str, dict[str, float]],
    geometry_stats: dict[str, dict[str, float]],
    profile_curve_param_stats: dict[str, dict[str, float]],
    current: torch.Tensor,
    predicted_next: torch.Tensor,
    goal: torch.Tensor,
    rows: list[dict[str, Any]],
    precision: str,
    inference_cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    inference_cfg = inference_cfg or {}
    dump_debug_logits = bool(inference_cfg.get("dump_debug_logits", True))
    dump_moe_debug = bool(inference_cfg.get("dump_moe_debug", False))
    curve_filter_mode = str(inference_cfg.get("curve_filter_mode", "topk_valid"))
    curve_valid_threshold = float(inference_cfg.get("curve_valid_threshold", 0.5))
    device = current.device
    inverse_vocab = {key: {idx: label for label, idx in mapping.items()} for key, mapping in vocab.items()}
    inverse_curve_type_vocab = inverse_mapping(curve_vocab.get("type", {}))
    inverse_curve_outer_vocab = inverse_mapping(curve_vocab.get("outer", {}))
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    metadata, metadata_mask = metadata_batch_from_rows(rows, device)

    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
        try:
            outputs = inverse_model(current, predicted_next, goal, metadata=metadata, metadata_mask=metadata_mask)
        except TypeError:
            outputs = inverse_model(current, predicted_next, goal)

    class_logits = outputs["class_logits"]
    prefer_typed_fsq = bool(inference_cfg.get("prefer_typed_fsq_geometry", False))
    fsq_theta_tensor = outputs.get("typed_fsq_theta_raw") if prefer_typed_fsq else None
    theta_is_raw = isinstance(fsq_theta_tensor, torch.Tensor)
    theta_source = fsq_theta_tensor if theta_is_raw else outputs["theta"]
    theta_pred = theta_source.detach().float().cpu()
    geometry_tensor = outputs.get("geometry")
    geometry_pred = geometry_tensor.detach().float().cpu() if isinstance(geometry_tensor, torch.Tensor) else None
    fsq_sketch_tensor = outputs.get("typed_fsq_sketch_raw") if prefer_typed_fsq else None
    fsq_sketch_pred = (
        fsq_sketch_tensor.detach().float().cpu()
        if isinstance(fsq_sketch_tensor, torch.Tensor)
        else None
    )
    bbox_prior_tensor = outputs.get("profile_bbox_prior_local")
    bbox_residual_tensor = outputs.get("profile_bbox_residual_local")
    bbox_final_tensor = outputs.get("profile_bbox_final_local")
    bbox_center_size_prior_tensor = outputs.get("profile_bbox_center_size_prior_local")
    bbox_center_size_residual_tensor = outputs.get("profile_bbox_center_size_residual_local")
    bbox_center_size_final_tensor = outputs.get("profile_bbox_center_size_final_local")
    bbox_prior_pred = bbox_prior_tensor.detach().float().cpu() if isinstance(bbox_prior_tensor, torch.Tensor) else None
    bbox_residual_pred = (
        bbox_residual_tensor.detach().float().cpu() if isinstance(bbox_residual_tensor, torch.Tensor) else None
    )
    bbox_final_pred = bbox_final_tensor.detach().float().cpu() if isinstance(bbox_final_tensor, torch.Tensor) else None
    bbox_center_size_prior_pred = (
        bbox_center_size_prior_tensor.detach().float().cpu()
        if isinstance(bbox_center_size_prior_tensor, torch.Tensor)
        else None
    )
    bbox_center_size_residual_pred = (
        bbox_center_size_residual_tensor.detach().float().cpu()
        if isinstance(bbox_center_size_residual_tensor, torch.Tensor)
        else None
    )
    bbox_center_size_final_pred = (
        bbox_center_size_final_tensor.detach().float().cpu()
        if isinstance(bbox_center_size_final_tensor, torch.Tensor)
        else None
    )
    count_logits = outputs.get("count_logits")
    count_logits_cpu = (
        {key: value.detach().float().cpu() for key, value in count_logits.items()}
        if isinstance(count_logits, dict)
        else {}
    )
    curve_param_tensor = outputs.get("profile_curve_params")
    curve_param_pred = curve_param_tensor.detach().float().cpu() if isinstance(curve_param_tensor, torch.Tensor) else None
    curve_param_local_prior_tensor = outputs.get("profile_curve_params_local_prior")
    curve_param_local_residual_tensor = outputs.get("profile_curve_params_local_residual")
    curve_param_local_tensor = outputs.get("profile_curve_params_local")
    curve_param_local_prior_pred = (
        curve_param_local_prior_tensor.detach().float().cpu()
        if isinstance(curve_param_local_prior_tensor, torch.Tensor)
        else None
    )
    curve_param_local_residual_pred = (
        curve_param_local_residual_tensor.detach().float().cpu()
        if isinstance(curve_param_local_residual_tensor, torch.Tensor)
        else None
    )
    curve_param_local_pred = (
        curve_param_local_tensor.detach().float().cpu() if isinstance(curve_param_local_tensor, torch.Tensor) else None
    )
    curve_type_logits = outputs.get("profile_curve_type_logits")
    curve_outer_logits = outputs.get("profile_curve_outer_logits")
    curve_type_pred = (
        curve_type_logits.detach().float().cpu().argmax(dim=-1)
        if isinstance(curve_type_logits, torch.Tensor)
        else None
    )
    curve_outer_pred = (
        curve_outer_logits.detach().float().cpu().argmax(dim=-1)
        if isinstance(curve_outer_logits, torch.Tensor)
        else None
    )
    curve_valid_logits = outputs.get("curve_valid_logits")
    curve_valid_logits_cpu = (
        curve_valid_logits.detach().float().cpu() if isinstance(curve_valid_logits, torch.Tensor) else None
    )
    curve_loop_id_logits = outputs.get("curve_loop_id_logits")
    curve_loop_id_logits_cpu = (
        curve_loop_id_logits.detach().float().cpu() if isinstance(curve_loop_id_logits, torch.Tensor) else None
    )
    curve_loop_id_pred = (
        curve_loop_id_logits_cpu.argmax(dim=-1) if curve_loop_id_logits_cpu is not None else None
    )
    moe_router_debug = outputs.get("moe_router_debug")
    moe_router_debug_cpu = nested_tensor_to_list(moe_router_debug) if dump_moe_debug else None
    label_predictions: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key in CLASS_KEYS:
        probs = torch.softmax(class_logits[key].detach().float().cpu(), dim=-1)
        confidence, label_ids = probs.max(dim=-1)
        label_predictions[key] = (label_ids, confidence)

    items: list[dict[str, Any]] = []
    for item_idx, row in enumerate(rows):
        labels = {
            key: label_from_id(inverse_vocab, key, int(label_predictions[key][0][item_idx].item()))
            for key in CLASS_KEYS
        }
        confidences = {
            key: float(label_predictions[key][1][item_idx].item())
            for key in CLASS_KEYS
        }
        theta_values = (
            {key: float(theta_pred[item_idx, index].item()) for index, key in enumerate(THETA_KEYS)}
            if theta_is_raw
            else denormalize_theta(theta_pred[item_idx], theta_stats)
        )

        label_report = {}
        for key in CLASS_KEYS:
            gt_label = normalize_label(row.get(key))
            pred_label = labels[key]
            label_report[key] = {
                "pred": pred_label,
                "gt": gt_label,
                "correct": pred_label == gt_label,
                "confidence": confidences[key],
            }

        theta_report = {}
        theta_gt = row.get("theta") or {}
        theta_mask = row.get("theta_mask") or {}
        for key in THETA_KEYS:
            gt_value = theta_gt.get(key)
            pred_value = theta_values[key]
            theta_report[key] = {
                "pred": pred_value,
                "gt": gt_value,
                "valid_gt": bool(theta_mask.get(key, False)),
                "abs_error": abs(pred_value - float(gt_value)) if gt_value is not None else None,
            }

        geometry_report = {}
        geometry_values = None
        if geometry_pred is not None or fsq_sketch_pred is not None:
            geometry_values = (
                denormalize_geometry(geometry_pred[item_idx], geometry_stats)
                if geometry_pred is not None
                else {key: 0.0 for key in GEOMETRY_KEYS}
            )
            if fsq_sketch_pred is not None:
                for geometry_index, key in enumerate(GEOMETRY_KEYS[: fsq_sketch_pred.shape[-1]]):
                    geometry_values[key] = float(fsq_sketch_pred[item_idx, geometry_index].item())
            geometry_gt = row.get("geometry") or {}
            geometry_mask = row.get("geometry_mask") or {}
            for key in GEOMETRY_KEYS:
                gt_value = geometry_gt.get(key)
                pred_value = geometry_values[key]
                geometry_report[key] = {
                    "pred": pred_value,
                    "gt": gt_value,
                    "valid_gt": bool(geometry_mask.get(key, False)),
                    "abs_error": abs(pred_value - float(gt_value)) if gt_value is not None else None,
                }

        prior_report: dict[str, Any] = {}
        if bbox_prior_pred is not None:
            bbox_gt = row.get("profile_bbox_local") or {}
            bbox_mask = row.get("profile_bbox_local_mask") or {}
            prior_report["profile_bbox_prior"] = {
                key: {
                    "pred": value,
                    "gt": bbox_gt.get(key),
                    "valid_gt": bool(bbox_mask.get(key, False)),
                    "abs_error": (
                        abs(value - float(bbox_gt[key]))
                        if bbox_mask.get(key, False) and bbox_gt.get(key) is not None
                        else None
                    ),
                }
                for key, value in tensor_values(bbox_prior_pred[item_idx], PROFILE_BBOX_LOCAL_KEYS).items()
            }
        if bbox_residual_pred is not None:
            prior_report["profile_bbox_residual"] = tensor_values(
                bbox_residual_pred[item_idx],
                PROFILE_BBOX_LOCAL_KEYS,
            )
        if bbox_final_pred is not None:
            bbox_gt = row.get("profile_bbox_local") or {}
            bbox_mask = row.get("profile_bbox_local_mask") or {}
            prior_report["profile_bbox_final"] = {
                key: {
                    "pred": value,
                    "gt": bbox_gt.get(key),
                    "valid_gt": bool(bbox_mask.get(key, False)),
                    "abs_error": (
                        abs(value - float(bbox_gt[key]))
                        if bbox_mask.get(key, False) and bbox_gt.get(key) is not None
                        else None
                    ),
                }
                for key, value in tensor_values(bbox_final_pred[item_idx], PROFILE_BBOX_LOCAL_KEYS).items()
            }
        if bbox_center_size_prior_pred is not None:
            prior_report["profile_bbox_center_size_prior"] = tensor_values(
                bbox_center_size_prior_pred[item_idx],
                ["center_u", "center_v", "size_u", "size_v"],
            )
        if bbox_center_size_residual_pred is not None:
            prior_report["profile_bbox_center_size_residual"] = tensor_values(
                bbox_center_size_residual_pred[item_idx],
                ["center_u", "center_v", "size_u", "size_v"],
            )
        if bbox_center_size_final_pred is not None:
            prior_report["profile_bbox_center_size_final"] = tensor_values(
                bbox_center_size_final_pred[item_idx],
                ["center_u", "center_v", "size_u", "size_v"],
            )

        count_report: dict[str, Any] = {}
        for key in COUNT_KEYS:
            logits = count_logits_cpu.get(key)
            if logits is None:
                continue
            pred_bin = int(logits[item_idx].argmax().item())
            gt_value = (row.get("geometry") or {}).get(key)
            gt_bin = None if gt_value is None else min(max(0, int(round(float(gt_value)))), logits.shape[-1] - 1)
            count_report[key] = {
                "pred_bin": pred_bin,
                "pred_count": count_bin_to_value(pred_bin, logits.shape[-1] - 2),
                "gt_bin": gt_bin,
                "gt_count": gt_value,
                "correct": pred_bin == gt_bin if gt_bin is not None else None,
                "logits": logits_to_list(logits[item_idx]),
            }

        profile_curves: list[dict[str, Any]] = []
        profile_curve_report: list[dict[str, Any]] = []
        if curve_param_pred is not None and curve_type_pred is not None and curve_outer_pred is not None:
            curve_param_values = denormalize_profile_curve_params(
                curve_param_pred[item_idx],
                profile_curve_param_stats,
            )
            gt_curve_types = row.get("profile_curve_types") or []
            gt_curve_outer = row.get("profile_curve_outer") or []
            gt_curve_params = row.get("profile_curve_params") or []
            gt_curve_param_mask = row.get("profile_curve_param_mask") or []
            gt_curve_valid = row.get("profile_curve_valid_mask") or []
            gt_curve_loop_id = row.get("profile_curve_loop_id") or []
            gt_curve_loop_id_mask = row.get("profile_curve_loop_id_mask") or []
            valid_probs = (
                [float(value) for value in torch.sigmoid(curve_valid_logits_cpu[item_idx]).tolist()]
                if curve_valid_logits_cpu is not None
                else None
            )
            pred_curve_count = (
                int(count_report.get("profile_curve_count", {}).get("pred_count"))
                if count_report.get("profile_curve_count", {}).get("pred_count") is not None
                else None
            )
            selected_slots = select_curve_slots(
                valid_probs=valid_probs,
                pred_count=pred_curve_count,
                slots=len(curve_param_values),
                mode=curve_filter_mode,
                threshold=curve_valid_threshold,
            )
            for slot_idx, params in enumerate(curve_param_values):
                pred_type = inverse_curve_type_vocab.get(int(curve_type_pred[item_idx, slot_idx].item()), "<unknown>")
                pred_outer = inverse_curve_outer_vocab.get(int(curve_outer_pred[item_idx, slot_idx].item()), "<unknown>")
                curve_item = {
                    "slot": slot_idx,
                    "type": pred_type,
                    "outer": pred_outer,
                    "params": params,
                    "valid_pred": slot_idx in selected_slots,
                    "valid_prob": valid_probs[slot_idx] if valid_probs is not None else None,
                    "loop_id_pred": (
                        int(curve_loop_id_pred[item_idx, slot_idx].item())
                        if curve_loop_id_pred is not None
                        else None
                    ),
                }
                profile_curves.append(curve_item)
                gt_params = (
                    gt_curve_params[slot_idx]
                    if slot_idx < len(gt_curve_params) and isinstance(gt_curve_params[slot_idx], dict)
                    else {}
                )
                gt_param_mask = (
                    gt_curve_param_mask[slot_idx]
                    if slot_idx < len(gt_curve_param_mask) and isinstance(gt_curve_param_mask[slot_idx], dict)
                    else {}
                )
                param_errors = {
                    key: abs(params[key] - float(gt_params[key]))
                    for key in PROFILE_CURVE_PARAM_KEYS
                    if gt_param_mask.get(key) and gt_params.get(key) is not None
                }
                gt_type = str(gt_curve_types[slot_idx]) if slot_idx < len(gt_curve_types) else "<none>"
                gt_outer = str(gt_curve_outer[slot_idx]) if slot_idx < len(gt_curve_outer) else "<none>"
                gt_loop_id = gt_curve_loop_id[slot_idx] if slot_idx < len(gt_curve_loop_id) else None
                gt_loop_id_valid = (
                    bool(gt_curve_loop_id_mask[slot_idx]) if slot_idx < len(gt_curve_loop_id_mask) else False
                )
                pred_loop_id = (
                    int(curve_loop_id_pred[item_idx, slot_idx].item())
                    if curve_loop_id_pred is not None
                    else None
                )
                profile_curve_report.append(
                    {
                        "slot": slot_idx,
                        "valid": {
                            "pred": slot_idx in selected_slots,
                            "prob": valid_probs[slot_idx] if valid_probs is not None else None,
                            "gt": bool(gt_curve_valid[slot_idx]) if slot_idx < len(gt_curve_valid) else False,
                            "correct": (
                                (slot_idx in selected_slots)
                                == (bool(gt_curve_valid[slot_idx]) if slot_idx < len(gt_curve_valid) else False)
                            ),
                            "logit": (
                                float(curve_valid_logits_cpu[item_idx, slot_idx].item())
                                if dump_debug_logits and curve_valid_logits_cpu is not None
                                else None
                            ),
                        },
                        "loop_id": {
                            "pred": pred_loop_id,
                            "gt": gt_loop_id,
                            "valid_gt": gt_loop_id_valid,
                            "correct": pred_loop_id == int(gt_loop_id) if gt_loop_id_valid else None,
                            "logits": (
                                logits_to_list(curve_loop_id_logits_cpu[item_idx, slot_idx])
                                if dump_debug_logits and curve_loop_id_logits_cpu is not None
                                else None
                            ),
                        },
                        "type": {
                            "pred": pred_type,
                            "gt": gt_type,
                            "correct": pred_type == gt_type,
                        },
                        "outer": {
                            "pred": pred_outer,
                            "gt": gt_outer,
                            "correct": pred_outer == gt_outer,
                        },
                        "valid_gt": bool(gt_curve_valid[slot_idx]) if slot_idx < len(gt_curve_valid) else False,
                        "params": {
                            key: {
                                "pred": params[key],
                                "gt": gt_params.get(key),
                                "valid_gt": bool(gt_param_mask.get(key, False)),
                                "abs_error": param_errors.get(key),
                            }
                            for key in PROFILE_CURVE_PARAM_KEYS
                        },
                    }
                )
                if curve_param_local_pred is not None:
                    local_values = tensor_values(
                        curve_param_local_pred[item_idx, slot_idx],
                        PROFILE_CURVE_PARAM_LOCAL_KEYS,
                    )
                    local_prior_values = (
                        tensor_values(
                            curve_param_local_prior_pred[item_idx, slot_idx],
                            PROFILE_CURVE_PARAM_LOCAL_KEYS,
                        )
                        if curve_param_local_prior_pred is not None
                        else None
                    )
                    local_residual_values = (
                        tensor_values(
                            curve_param_local_residual_pred[item_idx, slot_idx],
                            PROFILE_CURVE_PARAM_LOCAL_KEYS,
                        )
                        if curve_param_local_residual_pred is not None
                        else None
                    )
                    gt_local_params = row.get("profile_curve_params_local") or []
                    gt_local_mask = row.get("profile_curve_param_local_mask") or []
                    local_gt = (
                        gt_local_params[slot_idx]
                        if slot_idx < len(gt_local_params) and isinstance(gt_local_params[slot_idx], dict)
                        else {}
                    )
                    local_mask = (
                        gt_local_mask[slot_idx]
                        if slot_idx < len(gt_local_mask) and isinstance(gt_local_mask[slot_idx], dict)
                        else {}
                    )
                    profile_curve_report[-1]["params_local"] = {
                        key: {
                            "pred": local_values[key],
                            "prior": local_prior_values[key] if local_prior_values is not None else None,
                            "residual": local_residual_values[key] if local_residual_values is not None else None,
                            "gt": local_gt.get(key),
                            "valid_gt": bool(local_mask.get(key, False)),
                            "abs_error": (
                                abs(local_values[key] - float(local_gt[key]))
                                if local_mask.get(key, False) and local_gt.get(key) is not None
                                else None
                            ),
                        }
                        for key in PROFILE_CURVE_PARAM_LOCAL_KEYS
                    }

        action_profile_curves = [curve for curve in profile_curves if curve.get("valid_pred", True)]
        predicted_action = build_predicted_action(labels, theta_values, geometry_values, action_profile_curves)

        items.append(
            {
                "transition_id": row["transition_id"],
                "design_id": row["design_id"],
                "state_t_sample_id": row["state_t_sample_id"],
                "state_next_sample_id": row["state_next_sample_id"],
                "goal_sample_id": row["goal_sample_id"],
                "condition_text": row.get("condition_text"),
                "labels": label_report,
                "theta": theta_report,
                "geometry": geometry_report,
                "geometry_prior": prior_report,
                "counts": count_report,
                "operation_logits": (
                    logits_to_list(class_logits["operation"].detach().float().cpu()[item_idx])
                    if dump_debug_logits and "operation" in class_logits
                    else None
                ),
                "moe_router_debug": (
                    {
                        group: {
                            key: (
                                value[item_idx]
                                if isinstance(value, list) and value and isinstance(value[0], list)
                                else value
                            )
                            for key, value in payload.items()
                        }
                        for group, payload in moe_router_debug_cpu.items()
                    }
                    if isinstance(moe_router_debug_cpu, dict)
                    else None
                ),
                "profile_curves": profile_curve_report,
                "predicted_cad_action": predicted_action,
                "cad_action": predicted_action,
                "gt_cad_action": row.get("cad_action", {}),
            }
        )
    return items


def summarize(predictions: list[dict[str, Any]], latent_mse_values: list[float]) -> dict[str, Any]:
    label_summary: dict[str, dict[str, float | int]] = {}
    for key in CLASS_KEYS:
        correct = [bool(item["labels"][key]["correct"]) for item in predictions]
        label_summary[key] = {
            "accuracy": sum(correct) / max(len(correct), 1),
            "count": len(correct),
        }
    operation_confusion: dict[str, dict[str, int]] = {}
    for item in predictions:
        op = item["labels"].get("operation", {})
        gt = str(op.get("gt"))
        pred = str(op.get("pred"))
        operation_confusion.setdefault(gt, {})
        operation_confusion[gt][pred] = operation_confusion[gt].get(pred, 0) + 1

    theta_summary: dict[str, dict[str, float | int]] = {}
    for key in THETA_KEYS:
        errors = [
            float(item["theta"][key]["abs_error"])
            for item in predictions
            if item["theta"][key]["valid_gt"] and item["theta"][key]["abs_error"] is not None
        ]
        theta_summary[key] = {
            "mae": sum(errors) / max(len(errors), 1),
            "count": len(errors),
        }

    geometry_summary: dict[str, dict[str, float | int]] = {}
    if predictions and predictions[0].get("geometry"):
        for key in GEOMETRY_KEYS:
            errors = [
                float(item["geometry"][key]["abs_error"])
                for item in predictions
                if item["geometry"].get(key, {}).get("valid_gt")
                and item["geometry"].get(key, {}).get("abs_error") is not None
            ]
            geometry_summary[key] = {
                "mae": sum(errors) / max(len(errors), 1),
                "count": len(errors),
            }

    valid_curve_items = [
        curve
        for item in predictions
        for curve in item.get("profile_curves", [])
        if curve.get("valid_gt")
    ]
    curve_param_errors = [
        float(param["abs_error"])
        for curve in valid_curve_items
        for param in curve.get("params", {}).values()
        if param.get("valid_gt") and param.get("abs_error") is not None
    ]
    profile_curve_summary = {
        "type_accuracy": (
            sum(1 for curve in valid_curve_items if curve.get("type", {}).get("correct"))
            / max(len(valid_curve_items), 1)
        ),
        "outer_accuracy": (
            sum(1 for curve in valid_curve_items if curve.get("outer", {}).get("correct"))
            / max(len(valid_curve_items), 1)
        ),
        "param_mae": sum(curve_param_errors) / max(len(curve_param_errors), 1),
        "valid_curve_count": len(valid_curve_items),
        "valid_param_count": len(curve_param_errors),
    }
    curve_valid_reports = [
        curve.get("valid", {})
        for item in predictions
        for curve in item.get("profile_curves", [])
        if curve.get("valid", {}).get("correct") is not None
    ]
    loop_id_reports = [
        curve.get("loop_id", {})
        for item in predictions
        for curve in item.get("profile_curves", [])
        if curve.get("loop_id", {}).get("correct") is not None
    ]
    profile_curve_summary.update(
        {
            "valid_accuracy": (
                sum(1 for report in curve_valid_reports if report.get("correct"))
                / max(len(curve_valid_reports), 1)
            ),
            "valid_count": len(curve_valid_reports),
            "loop_id_accuracy": (
                sum(1 for report in loop_id_reports if report.get("correct"))
                / max(len(loop_id_reports), 1)
            ),
            "loop_id_count": len(loop_id_reports),
        }
    )

    count_summary: dict[str, dict[str, float | int]] = {}
    for key in COUNT_KEYS:
        valid = [
            item.get("counts", {}).get(key)
            for item in predictions
            if item.get("counts", {}).get(key, {}).get("correct") is not None
        ]
        count_summary[key] = {
            "accuracy": sum(1 for item in valid if item.get("correct")) / max(len(valid), 1),
            "count": len(valid),
        }

    bbox_local_summary: dict[str, dict[str, dict[str, float | int]]] = {}
    for group in ("profile_bbox_prior", "profile_bbox_final"):
        bbox_local_summary[group] = {}
        for key in PROFILE_BBOX_LOCAL_KEYS:
            errors = [
                float(item["geometry_prior"][group][key]["abs_error"])
                for item in predictions
                if item.get("geometry_prior", {}).get(group, {}).get(key, {}).get("valid_gt")
                and item.get("geometry_prior", {}).get(group, {}).get(key, {}).get("abs_error") is not None
            ]
            bbox_local_summary[group][key] = {
                "mae": sum(errors) / max(len(errors), 1),
                "count": len(errors),
            }

    curve_local_errors = [
        float(param["abs_error"])
        for item in predictions
        for curve in item.get("profile_curves", [])
        for param in curve.get("params_local", {}).values()
        if param.get("valid_gt") and param.get("abs_error") is not None
    ]

    return {
        "num_predictions": len(predictions),
        "pred_next_latent_mse": sum(latent_mse_values) / max(len(latent_mse_values), 1),
        "dit_next_latent_mse": sum(latent_mse_values) / max(len(latent_mse_values), 1),
        "label_summary": label_summary,
        "operation_confusion": operation_confusion,
        "theta_summary": theta_summary,
        "geometry_summary": geometry_summary,
        "profile_curve_summary": profile_curve_summary,
        "count_summary": count_summary,
        "bbox_local_summary": bbox_local_summary,
        "curve_local_param_summary": {
            "mae": sum(curve_local_errors) / max(len(curve_local_errors), 1),
            "count": len(curve_local_errors),
        },
    }


def save_latents(
    out_dir: Path,
    transition_ids: list[str],
    predicted_next: torch.Tensor,
    dtype: torch.dtype,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens = predicted_next.detach().cpu().to(dtype=dtype)
    for index, transition_id in enumerate(transition_ids):
        tmp_path = out_dir / f"{transition_id}.pt.tmp"
        out_path = out_dir / f"{transition_id}.pt"
        try:
            torch.save({"transition_id": transition_id, "predicted_next_tokens": tokens[index]}, tmp_path)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("/data1/LFM_data/cad_foundation_manifests/fusion360_test_inverse_dynamics.jsonl"))
    parser.add_argument("--state-config", type=Path, default=Path("configs/state_tokenizer.yaml"))
    parser.add_argument("--state-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--planner-kind",
        choices=["trajectory_dit", "state_transition", "state_transition_flow"],
        default="trajectory_dit",
    )
    parser.add_argument("--trajectory-config", type=Path, default=Path("configs/trajectory_dit.yaml"))
    parser.add_argument("--trajectory-checkpoint", type=Path, default=None)
    parser.add_argument("--state-transition-config", type=Path, default=Path("configs/state_transition.yaml"))
    parser.add_argument("--state-transition-checkpoint", type=Path, default=None)
    parser.add_argument("--state-transition-flow-config", type=Path, default=Path("configs/state_transition_flow.yaml"))
    parser.add_argument("--state-transition-flow-checkpoint", type=Path, default=None)
    parser.add_argument("--inverse-config", type=Path, default=Path("configs/inverse_dynamics.yaml"))
    parser.add_argument("--inverse-checkpoint", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--save-predicted-latents-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--sampling-init", choices=["noise", "current", "goal"], default="noise")
    parser.add_argument("--sampling-start-timestep", type=int, default=None)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument("--flow-start-noise-scale", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    state_config_path = args.state_config.resolve()
    state_config = load_state_config(state_config_path)
    state_paths = state_config.get("paths", {})
    state_data_cfg = state_config.get("data", {})
    state_runs_dir = resolve_state_path(state_paths.get("runs_dir", "runs"), state_config_path)
    point_cloud_dir = resolve_state_path(state_paths["point_cloud_dir"], state_config_path, must_exist=True)
    num_points = int(state_data_cfg.get("num_points", 2048))
    state_checkpoint = resolve_state_path(
        args.state_checkpoint or state_runs_dir / "state_tokenizer" / "latest.pt",
        state_config_path,
        must_exist=True,
    )

    trajectory_config: dict[str, Any] = {}
    trajectory_config_path: Path | None = None
    trajectory_checkpoint: Path | None = None
    trajectory_checkpoint_payload: dict[str, Any] = {}
    trajectory_model: TrajectoryDiT | None = None
    schedule: DiffusionSchedule | None = None
    diffusion_cfg: dict[str, Any] = {}

    state_transition_config: dict[str, Any] = {}
    state_transition_config_path: Path | None = None
    state_transition_checkpoint: Path | None = None
    state_transition_checkpoint_payload: dict[str, Any] = {}
    state_transition_model: StateTransitionTransformer | None = None

    state_transition_flow_config: dict[str, Any] = {}
    state_transition_flow_config_path: Path | None = None
    state_transition_flow_checkpoint: Path | None = None
    state_transition_flow_checkpoint_payload: dict[str, Any] = {}
    state_transition_flow_model: StateTransitionFlowTransformer | None = None

    if args.planner_kind == "trajectory_dit":
        trajectory_config_path = args.trajectory_config.resolve()
        trajectory_config = load_trajectory_config(trajectory_config_path)
        trajectory_paths = trajectory_config.get("paths", {})
        trajectory_runs_dir = resolve_trajectory_path(trajectory_paths.get("runs_dir", "runs"), trajectory_config_path)
        trajectory_checkpoint = resolve_trajectory_path(
            args.trajectory_checkpoint or trajectory_runs_dir / "trajectory_dit" / "latest.pt",
            trajectory_config_path,
            must_exist=True,
        )
        diffusion_cfg = trajectory_config.get("diffusion", {})
    elif args.planner_kind == "state_transition":
        state_transition_config_path = args.state_transition_config.resolve()
        state_transition_config = load_state_transition_config(state_transition_config_path)
        state_transition_paths = state_transition_config.get("paths", {})
        state_transition_runs_dir = resolve_state_transition_path(
            state_transition_paths.get("runs_dir", "runs"),
            state_transition_config_path,
        )
        state_transition_checkpoint = resolve_state_transition_path(
            args.state_transition_checkpoint or state_transition_runs_dir / "state_transition" / "latest.pt",
            state_transition_config_path,
            must_exist=True,
        )
    elif args.planner_kind == "state_transition_flow":
        state_transition_flow_config_path = args.state_transition_flow_config.resolve()
        state_transition_flow_config = load_state_transition_flow_config(state_transition_flow_config_path)
        state_transition_flow_paths = state_transition_flow_config.get("paths", {})
        state_transition_flow_runs_dir = resolve_state_transition_flow_path(
            state_transition_flow_paths.get("runs_dir", "runs"),
            state_transition_flow_config_path,
        )
        state_transition_flow_checkpoint_name = str(
            (state_transition_flow_config.get("training") or {}).get(
                "checkpoint_name",
                "state_transition_flow_v1",
            )
        )
        state_transition_flow_checkpoint = resolve_state_transition_flow_path(
            args.state_transition_flow_checkpoint
            or state_transition_flow_runs_dir / state_transition_flow_checkpoint_name / "latest.pt",
            state_transition_flow_config_path,
            must_exist=True,
        )
    else:
        raise ValueError(f"Unknown planner kind: {args.planner_kind}")

    inverse_config_path = args.inverse_config.resolve()
    inverse_config = load_inverse_config(inverse_config_path)
    inverse_paths = inverse_config.get("paths", {})
    inverse_training_cfg = inverse_config.get("training", {})
    inverse_checkpoint_name = str(inverse_training_cfg.get("checkpoint_name", "inverse_dynamics_mlp"))
    inverse_runs_dir = resolve_inverse_path(inverse_paths.get("runs_dir", "runs"), inverse_config_path)
    inverse_checkpoint = resolve_inverse_path(
        args.inverse_checkpoint or inverse_runs_dir / inverse_checkpoint_name / "latest.pt",
        inverse_config_path,
        must_exist=True,
    )

    rows = load_jsonl(args.manifest)
    if args.limit:
        rows = rows[: args.limit]
    dataset = FullPipelineDataset(rows, point_cloud_dir=point_cloud_dir, num_points=num_points)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=full_pipeline_collate,
    )

    state_tokenizer = load_state_tokenizer(state_checkpoint, state_config, device)
    if args.planner_kind == "trajectory_dit":
        if trajectory_checkpoint is None or trajectory_config_path is None:
            raise RuntimeError("Trajectory DiT planner was selected but its checkpoint/config was not resolved.")
        trajectory_model, trajectory_checkpoint_payload = load_trajectory_checkpoint_model(
            trajectory_checkpoint,
            trajectory_config,
            trajectory_config_path,
            device,
        )
        schedule = DiffusionSchedule(
            timesteps=int(diffusion_cfg.get("timesteps", 1000)),
            beta_start=float(diffusion_cfg.get("beta_start", 1.0e-4)),
            beta_end=float(diffusion_cfg.get("beta_end", 0.02)),
            device=device,
        )
    elif args.planner_kind == "state_transition":
        if state_transition_checkpoint is None or state_transition_config_path is None:
            raise RuntimeError("State-transition planner was selected but its checkpoint/config was not resolved.")
        state_transition_model, state_transition_checkpoint_payload = load_state_transition_checkpoint_model(
            state_transition_checkpoint,
            state_transition_config,
            state_transition_config_path,
            device,
        )
    elif args.planner_kind == "state_transition_flow":
        if state_transition_flow_checkpoint is None or state_transition_flow_config_path is None:
            raise RuntimeError("State-transition-flow planner was selected but its checkpoint/config was not resolved.")
        state_transition_flow_model, state_transition_flow_checkpoint_payload = (
            load_state_transition_flow_checkpoint_model(
                state_transition_flow_checkpoint,
                state_transition_flow_config,
                state_transition_flow_config_path,
                device,
            )
        )
    inverse_model, vocab, theta_stats, inverse_checkpoint_payload, inverse_checkpoint_config = load_inverse_checkpoint_model(
        inverse_checkpoint,
        inverse_config,
        device,
    )
    geometry_stats = inverse_checkpoint_payload.get("geometry_stats") or default_geometry_stats()
    curve_vocab = inverse_checkpoint_payload.get("curve_vocab") or {"type": {"<none>": 0}, "outer": {"<none>": 0}}
    profile_curve_param_stats = (
        inverse_checkpoint_payload.get("profile_curve_param_stats") or default_profile_curve_param_stats()
    )

    predictions: list[dict[str, Any]] = []
    latent_mse_values: list[float] = []
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if args.out_jsonl.exists():
        args.out_jsonl.unlink()

    for batch in tqdm(loader, desc="full_pipeline_inference", dynamic_ncols=True):
        current_tokens = encode_points(state_tokenizer, batch["current_points"], device, args.precision)
        goal_tokens = encode_points(state_tokenizer, batch["goal_points"], device, args.precision)
        gt_next_tokens = encode_points(state_tokenizer, batch["next_points"], device, args.precision)
        if args.planner_kind == "trajectory_dit":
            if trajectory_model is None or schedule is None:
                raise RuntimeError("Trajectory DiT planner was selected but was not loaded.")
            predicted_next_tokens = ddim_sample_next_tokens(
                model=trajectory_model,
                schedule=schedule,
                current=current_tokens,
                goal=goal_tokens,
                condition_text=batch["condition_text"],
                sampling_steps=args.sampling_steps,
                precision=args.precision,
                sampling_init=args.sampling_init,
                sampling_start_timestep=args.sampling_start_timestep,
            )
        elif args.planner_kind == "state_transition":
            if state_transition_model is None:
                raise RuntimeError("State-transition planner was selected but was not loaded.")
            predicted_next_tokens = predict_state_transition_next_tokens(
                model=state_transition_model,
                current=current_tokens,
                goal=goal_tokens,
                condition_text=batch["condition_text"],
                precision=args.precision,
            )
        elif args.planner_kind == "state_transition_flow":
            if state_transition_flow_model is None:
                raise RuntimeError("State-transition-flow planner was selected but was not loaded.")
            predicted_next_tokens = predict_state_transition_flow_next_tokens(
                model=state_transition_flow_model,
                current=current_tokens,
                goal=goal_tokens,
                condition_text=batch["condition_text"],
                precision=args.precision,
                flow_steps=args.flow_steps,
                flow_start_noise_scale=args.flow_start_noise_scale,
            )
        else:
            raise ValueError(f"Unknown planner kind: {args.planner_kind}")
        latent_mse = (predicted_next_tokens - gt_next_tokens).float().pow(2).mean(dim=(1, 2)).detach().cpu()
        latent_mse_values.extend(float(value.item()) for value in latent_mse)

        batch_predictions = inverse_predict_batch(
            inverse_model=inverse_model,
            vocab=vocab,
            curve_vocab=curve_vocab,
            theta_stats=theta_stats,
            geometry_stats=geometry_stats,
            profile_curve_param_stats=profile_curve_param_stats,
            current=current_tokens,
            predicted_next=predicted_next_tokens,
            goal=goal_tokens,
            rows=batch["row"],
            precision=args.precision,
            inference_cfg=inverse_config.get("inference", {}),
        )
        for index, item in enumerate(batch_predictions):
            mse_value = float(latent_mse[index].item())
            planner_report: dict[str, Any] = {
                "kind": args.planner_kind,
                "pred_next_vs_gt_next_latent_mse": mse_value,
            }
            if args.planner_kind == "trajectory_dit":
                planner_report.update(
                    {
                        "sampling_steps": args.sampling_steps,
                        "sampling_init": args.sampling_init,
                        "sampling_start_timestep": (
                            int(args.sampling_start_timestep)
                            if args.sampling_start_timestep is not None
                            else int(diffusion_cfg.get("timesteps", 1000)) - 1
                        ),
                    }
                )
                item["dit"] = dict(planner_report)
            elif args.planner_kind == "state_transition":
                item["state_transition"] = dict(planner_report)
            elif args.planner_kind == "state_transition_flow":
                planner_report.update(
                    {
                        "flow_steps": args.flow_steps,
                        "flow_start_noise_scale": args.flow_start_noise_scale,
                    }
                )
                item["state_transition_flow"] = dict(planner_report)
            item["planner"] = planner_report
            item["pred_next_vs_gt_next_latent_mse"] = mse_value
            predictions.append(item)
            with args.out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        if args.save_predicted_latents_dir is not None:
            save_latents(
                args.save_predicted_latents_dir,
                batch["transition_id"],
                predicted_next_tokens,
                dtype=torch.float16 if args.precision in {"bf16", "fp16"} else torch.float32,
            )

    sampling_start_timestep = (
        int(args.sampling_start_timestep)
        if args.sampling_start_timestep is not None
        else int(diffusion_cfg.get("timesteps", 1000)) - 1
    ) if args.planner_kind == "trajectory_dit" else None

    summary = summarize(predictions, latent_mse_values)
    summary.update(
        {
            "manifest": args.manifest.as_posix(),
            "state_checkpoint": state_checkpoint.as_posix(),
            "planner_kind": args.planner_kind,
            "trajectory_checkpoint": trajectory_checkpoint.as_posix() if trajectory_checkpoint is not None else None,
            "trajectory_checkpoint_epoch": (
                int(trajectory_checkpoint_payload.get("epoch", 0))
                if trajectory_checkpoint_payload
                else None
            ),
            "trajectory_checkpoint_step": (
                int(trajectory_checkpoint_payload.get("step", 0))
                if trajectory_checkpoint_payload
                else None
            ),
            "state_transition_checkpoint": (
                state_transition_checkpoint.as_posix() if state_transition_checkpoint is not None else None
            ),
            "state_transition_checkpoint_epoch": (
                int(state_transition_checkpoint_payload.get("epoch", 0))
                if state_transition_checkpoint_payload
                else None
            ),
            "state_transition_checkpoint_step": (
                int(state_transition_checkpoint_payload.get("step", 0))
                if state_transition_checkpoint_payload
                else None
            ),
            "state_transition_flow_checkpoint": (
                state_transition_flow_checkpoint.as_posix()
                if state_transition_flow_checkpoint is not None
                else None
            ),
            "state_transition_flow_checkpoint_epoch": (
                int(state_transition_flow_checkpoint_payload.get("epoch", 0))
                if state_transition_flow_checkpoint_payload
                else None
            ),
            "state_transition_flow_checkpoint_step": (
                int(state_transition_flow_checkpoint_payload.get("step", 0))
                if state_transition_flow_checkpoint_payload
                else None
            ),
            "inverse_checkpoint": inverse_checkpoint.as_posix(),
            "inverse_checkpoint_epoch": int(inverse_checkpoint_payload.get("epoch", 0)),
            "inverse_checkpoint_step": int(inverse_checkpoint_payload.get("step", 0)),
            "action_prediction_mode": "model_only_no_template",
            "device": str(device),
            "precision": args.precision,
            "sampling_steps": args.sampling_steps if args.planner_kind == "trajectory_dit" else None,
            "sampling_init": args.sampling_init if args.planner_kind == "trajectory_dit" else None,
            "sampling_start_timestep": sampling_start_timestep,
            "flow_steps": args.flow_steps if args.planner_kind == "state_transition_flow" else None,
            "flow_start_noise_scale": (
                args.flow_start_noise_scale if args.planner_kind == "state_transition_flow" else None
            ),
            "num_points": num_points,
            "point_cloud_dir": point_cloud_dir.as_posix(),
            "out_jsonl": args.out_jsonl.as_posix(),
            "save_predicted_latents_dir": args.save_predicted_latents_dir.as_posix()
            if args.save_predicted_latents_dir is not None
            else None,
            "model_stage": (inverse_checkpoint_config.get("project") or {}).get("stage"),
        }
    )
    summary_path = args.out_jsonl.with_suffix(".summary.json")
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
