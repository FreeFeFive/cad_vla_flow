"""Run inverse-dynamics action prediction over a manifest."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from cad_foundation.data.inverse_dynamics_dataset import (
    COUNT_KEYS,
    GEOMETRY_KEYS,
    METADATA_KEYS,
    PROFILE_BBOX_LOCAL_KEYS,
    PROFILE_CURVE_PARAM_LOCAL_KEYS,
    PROFILE_CURVE_PARAM_KEYS,
    THETA_KEYS,
    Fusion360InverseDynamicsDataset,
    inverse_metadata_from_row,
    inverse_dynamics_collate,
)
from cad_foundation.training.train_inverse_dynamics_head import (
    CLASS_KEYS,
    NULL_LABEL,
    UNKNOWN_LABEL,
    apply_feature_grammar_curve_indices,
    build_loop_adjacency_from_targets,
    build_model,
    curve_labels_to_device,
    load_config,
    normalize_label,
    resolve_path,
)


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


def label_from_id(inverse_vocab: dict[str, dict[int, str]], key: str, label_id: int) -> str:
    return inverse_vocab[key].get(int(label_id), UNKNOWN_LABEL)


def denormalize_theta(theta: torch.Tensor, theta_stats: dict[str, dict[str, float]]) -> dict[str, float]:
    values: dict[str, float] = {}
    for index, key in enumerate(THETA_KEYS):
        mean = float(theta_stats[key]["mean"])
        std = float(theta_stats[key]["std"])
        values[key] = float(theta[index].item() * std + mean)
    return values


def denormalize_geometry(
    geometry: torch.Tensor,
    geometry_stats: dict[str, dict[str, float]],
) -> dict[str, float]:
    values: dict[str, float] = {}
    for index, key in enumerate(GEOMETRY_KEYS):
        mean = float(geometry_stats[key]["mean"])
        std = float(geometry_stats[key]["std"])
        values[key] = float(geometry[index].item() * std + mean)
    return values


def default_geometry_stats() -> dict[str, dict[str, float]]:
    return {key: {"mean": 0.0, "std": 1.0, "count": 0} for key in GEOMETRY_KEYS}


def default_profile_curve_param_stats() -> dict[str, dict[str, float]]:
    return {key: {"mean": 0.0, "std": 1.0, "count": 0} for key in PROFILE_CURVE_PARAM_KEYS}


def tensor_values(tensor: torch.Tensor, keys: list[str]) -> dict[str, float]:
    return {key: float(tensor[index].item()) for index, key in enumerate(keys)}


def nested_tensors_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: nested_tensors_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [nested_tensors_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(nested_tensors_to_device(item, device) for item in value)
    return value


def model_forward(
    model: torch.nn.Module,
    current: torch.Tensor,
    next_tokens: torch.Tensor,
    goal: torch.Tensor,
    batch: dict[str, Any],
    transition_delta_override: torch.Tensor | None = None,
    goal_delta_override: torch.Tensor | None = None,
    extra_model_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = batch.get("metadata")
    metadata_mask = batch.get("metadata_mask")
    if metadata is not None:
        metadata = metadata.to(current.device, non_blocking=True)
    if metadata_mask is not None:
        metadata_mask = metadata_mask.to(current.device, non_blocking=True)
    brep_graphs = batch.get("brep_graphs")
    if brep_graphs is not None:
        brep_graphs = nested_tensors_to_device(brep_graphs, current.device)
    history_tokens = batch.get("history_tokens")
    if history_tokens is not None:
        history_tokens = history_tokens.to(current.device, non_blocking=True)
    history_mask = batch.get("history_mask")
    if history_mask is not None:
        history_mask = history_mask.to(current.device, non_blocking=True)
    extra_model_kwargs = extra_model_kwargs or {}
    try:
        return model(
            current,
            next_tokens,
            goal,
            metadata=metadata,
            metadata_mask=metadata_mask,
            brep_graphs=brep_graphs,
            history_tokens=history_tokens,
            history_mask=history_mask,
            transition_delta_override=transition_delta_override,
            goal_delta_override=goal_delta_override,
            **extra_model_kwargs,
        )
    except TypeError:
        return model(current, next_tokens, goal)


def apply_latent_ablation(
    current: torch.Tensor,
    next_tokens: torch.Tensor,
    goal: torch.Tensor,
    *,
    mode: str,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return ablated current/next/goal tokens and optional delta overrides.

    ``no_delta`` preserves the explicit R_next token branch while zeroing only
    the R_next - R_t branch. This requires the optional mapper override added for
    ablation; old models that do not accept it will simply run without ablation.

    ``zero_current_keep_deltas`` removes explicit R_t tokens while preserving the
    original transition/goal delta branches, which helps isolate the contribution
    of current-state tokens from the contribution of state differences.
    """

    mode = str(mode or "none")
    if mode == "none":
        return current, next_tokens, goal, None, None
    if mode == "no_next":
        return current, current, goal, None, None
    if mode == "no_delta":
        return current, next_tokens, goal, torch.zeros_like(current), None
    if mode == "shuffle_next":
        if current.shape[0] <= 1:
            return current, next_tokens, goal, None, None
        perm = torch.randperm(current.shape[0], generator=generator, device=torch.device("cpu")).to(current.device)
        return current, next_tokens.index_select(0, perm), goal, None, None
    if mode == "goal_only":
        return current, goal, goal, None, None
    if mode == "no_goal":
        return current, next_tokens, current, None, torch.zeros_like(current)
    if mode == "shuffle_goal":
        if current.shape[0] <= 1:
            return current, next_tokens, goal, None, None
        perm = torch.randperm(current.shape[0], generator=generator, device=torch.device("cpu")).to(current.device)
        return current, next_tokens, goal.index_select(0, perm), None, None
    if mode == "state_only":
        zeros = torch.zeros_like(current)
        return current, current, current, zeros, zeros
    if mode == "zero_current_keep_deltas":
        zero_current = torch.zeros_like(current)
        return zero_current, next_tokens, goal, next_tokens - current, goal - current
    raise ValueError(
        f"Unknown latent ablation mode {mode!r}; expected one of "
        "'none', 'no_next', 'no_delta', 'shuffle_next', 'goal_only', "
        "'no_goal', 'shuffle_goal', 'state_only', 'zero_current_keep_deltas'."
    )


def metadata_batch_from_rows(rows: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    values: list[list[float]] = []
    masks: list[list[bool]] = []
    for row in rows:
        row_values, row_mask = inverse_metadata_from_row(row)
        values.append(row_values)
        masks.append(row_mask)
    return (
        torch.tensor(values, dtype=torch.float32, device=device),
        torch.tensor(masks, dtype=torch.bool, device=device),
    )


def count_bin_to_value(bin_id: int, max_regular_bin: int = 32) -> int:
    return max_regular_bin + 1 if int(bin_id) > max_regular_bin else int(bin_id)


def logits_to_list(logits: torch.Tensor) -> list[float]:
    return [float(value) for value in logits.detach().float().cpu().tolist()]


def nested_tensor_to_list(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().tolist()
    if isinstance(value, dict):
        return {key: nested_tensor_to_list(item) for key, item in value.items()}
    if isinstance(value, list):
        return [nested_tensor_to_list(item) for item in value]
    return value


def denormalize_profile_curve_params(
    params: torch.Tensor,
    stats: dict[str, dict[str, float]],
) -> list[dict[str, float]]:
    values: list[dict[str, float]] = []
    for slot_idx in range(params.shape[0]):
        slot: dict[str, float] = {}
        for index, key in enumerate(PROFILE_CURVE_PARAM_KEYS):
            mean = float(stats[key]["mean"])
            std = float(stats[key]["std"])
            slot[key] = float(params[slot_idx, index].item() * std + mean)
        values.append(slot)
    return values


def select_curve_slots(
    *,
    valid_probs: list[float] | None,
    pred_count: int | None,
    slots: int,
    mode: str,
    threshold: float,
) -> set[int]:
    if valid_probs is None:
        return set(range(slots))
    if pred_count is None:
        return {idx for idx, prob in enumerate(valid_probs) if prob >= threshold}
    pred_count = max(0, min(int(pred_count), slots))
    if mode == "first_n":
        return set(range(pred_count))
    ranked = sorted(range(slots), key=lambda idx: valid_probs[idx], reverse=True)
    return set(ranked[:pred_count])


def profile_curve_local_params(params: torch.Tensor) -> list[dict[str, float]]:
    values: list[dict[str, float]] = []
    for slot_idx in range(params.shape[0]):
        values.append(tensor_values(params[slot_idx], PROFILE_CURVE_PARAM_LOCAL_KEYS))
    return values


def non_unknown(label: str, fallback: Any = None) -> Any:
    if label in {UNKNOWN_LABEL, NULL_LABEL}:
        return fallback
    return label


def model_parameter(value: float, role: str, name: str) -> dict[str, Any]:
    param: dict[str, Any] = {
        "type": "ModelParameter",
        "name": name,
        "role": role,
    }
    param["value"] = float(value)
    return param


def vector3_from_geometry(geometry: dict[str, float], prefix: str) -> dict[str, float] | None:
    keys = [f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"]
    if not all(key in geometry for key in keys):
        return None
    return {
        "x": float(geometry[keys[0]]),
        "y": float(geometry[keys[1]]),
        "z": float(geometry[keys[2]]),
    }


def profile_from_geometry(geometry: dict[str, float]) -> dict[str, Any]:
    return {
        "bbox": {
            "min": vector3_from_geometry(geometry, "profile_bbox_min"),
            "max": vector3_from_geometry(geometry, "profile_bbox_max"),
            "size": vector3_from_geometry(geometry, "profile_bbox_size"),
        },
        "counts": {
            "curves": float(geometry.get("profile_curve_count", 0.0)),
            "lines": float(geometry.get("profile_line_count", 0.0)),
            "circles": float(geometry.get("profile_circle_count", 0.0)),
            "arcs": float(geometry.get("profile_arc_count", 0.0)),
            "outer_loops": float(geometry.get("profile_outer_loop_count", 0.0)),
            "inner_loops": float(geometry.get("profile_inner_loop_count", 0.0)),
            "profiles": float(geometry.get("profile_count", 0.0)),
        },
    }


def curve_point(params: dict[str, float], prefix: str) -> dict[str, float]:
    return {
        "x": float(params[f"{prefix}_x"]),
        "y": float(params[f"{prefix}_y"]),
        "z": float(params[f"{prefix}_z"]),
    }


def point_distance(a: dict[str, float], b: dict[str, float]) -> float:
    return math.sqrt(
        (float(a["x"]) - float(b["x"])) ** 2
        + (float(a["y"]) - float(b["y"])) ** 2
        + (float(a["z"]) - float(b["z"])) ** 2
    )


def average_points(points: list[dict[str, float]]) -> dict[str, float]:
    denom = max(len(points), 1)
    return {
        "x": sum(float(point["x"]) for point in points) / denom,
        "y": sum(float(point["y"]) for point in points) / denom,
        "z": sum(float(point["z"]) for point in points) / denom,
    }


def repair_action_curves(curves: list[dict[str, Any]], repair_cfg: dict[str, Any] | None) -> list[dict[str, Any]]:
    cfg = repair_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return curves
    min_radius = max(float(cfg.get("min_radius", 1.0e-3)), 1.0e-8)
    snap_endpoints = bool(cfg.get("snap_endpoints", True))
    close_loops = bool(cfg.get("close_loops", True))
    repair_arc_radius = bool(cfg.get("repair_arc_radius", True))

    repaired = [copy.deepcopy(curve) for curve in curves]
    for curve in repaired:
        if curve.get("type") in {"Circle3D", "Arc3D"}:
            curve["radius"] = max(abs(float(curve.get("radius", 0.0))), min_radius)
        if curve.get("type") == "Arc3D" and repair_arc_radius:
            center = curve.get("center_point")
            start = curve.get("start_point")
            end = curve.get("end_point")
            if isinstance(center, dict) and isinstance(start, dict) and isinstance(end, dict):
                curve["radius"] = max(0.5 * (point_distance(start, center) + point_distance(end, center)), min_radius)

    if not snap_endpoints:
        return repaired

    groups: dict[str, list[dict[str, Any]]] = {}
    for curve in repaired:
        if curve.get("type") not in {"Line3D", "Arc3D"}:
            continue
        if not isinstance(curve.get("start_point"), dict) or not isinstance(curve.get("end_point"), dict):
            continue
        loop_id = curve.get("loop_id", curve.get("loop", 0))
        groups.setdefault(str(loop_id if loop_id is not None else 0), []).append(curve)

    for loop_curves in groups.values():
        if len(loop_curves) < 2:
            continue
        for index in range(1, len(loop_curves)):
            join_point = average_points([loop_curves[index - 1]["end_point"], loop_curves[index]["start_point"]])
            loop_curves[index - 1]["end_point"] = join_point
            loop_curves[index]["start_point"] = join_point
        if close_loops:
            close_point = average_points([loop_curves[-1]["end_point"], loop_curves[0]["start_point"]])
            loop_curves[-1]["end_point"] = close_point
            loop_curves[0]["start_point"] = close_point
    return repaired


def predicted_curves_to_action(curves: list[dict[str, Any]], repair_cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    action_curves: list[dict[str, Any]] = []
    for index, curve in enumerate(curves):
        curve_type = curve.get("type")
        if curve_type in {None, "<none>"}:
            continue
        params = curve.get("params") or {}
        action_curve: dict[str, Any] = {
            "slot": int(curve.get("slot", index)),
            "type": curve_type,
            "loop": curve.get("outer", "<none>"),
        }
        if curve.get("loop_id_pred") is not None:
            action_curve["loop_id"] = int(curve["loop_id_pred"])
        if curve_type in {"Line3D", "Arc3D"}:
            action_curve["start_point"] = curve_point(params, "start")
            action_curve["end_point"] = curve_point(params, "end")
        if curve_type in {"Circle3D", "Arc3D"}:
            action_curve["center_point"] = curve_point(params, "center")
            action_curve["radius"] = float(params.get("radius", 0.0))
        action_curves.append(action_curve)
    return repair_action_curves(action_curves, repair_cfg)


def feature_loops_from_action_curves(action_curves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    loop_outer: dict[str, bool] = {}
    for curve in action_curves:
        loop_id = curve.get("loop_id", curve.get("loop", 0))
        loop_key = str(loop_id if loop_id is not None else 0)
        grouped.setdefault(loop_key, []).append(curve)
        loop_outer[loop_key] = loop_outer.get(loop_key, False) or str(curve.get("loop", "")).lower() == "outer"
    loops: list[dict[str, Any]] = []
    for loop_key in sorted(grouped, key=lambda value: (not value.lstrip("-").isdigit(), value)):
        loops.append(
            {
                "loop_id": loop_key,
                "is_outer": loop_outer.get(loop_key, False),
                "curve_count": len(grouped[loop_key]),
                "curves": grouped[loop_key],
            }
        )
    if loops and not any(loop["is_outer"] for loop in loops):
        loops[0]["is_outer"] = True
    return loops


def build_feature_steps(
    *,
    labels: dict[str, str],
    theta: dict[str, float],
    geometry: dict[str, float] | None,
    action_curves: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    sketch_step: dict[str, Any] = {
        "type": "SketchFeature",
        "grammar": "feature_step_grammar.v1",
        "loops": feature_loops_from_action_curves(action_curves),
    }
    if geometry is not None:
        sketch_step["plane"] = {
            "origin": vector3_from_geometry(geometry, "sketch_origin"),
            "normal": vector3_from_geometry(geometry, "sketch_normal"),
            "u_direction": vector3_from_geometry(geometry, "sketch_u"),
            "v_direction": vector3_from_geometry(geometry, "sketch_v"),
        }
    solid_step = {
        "type": "SolidExtrudeFeature",
        "grammar": "feature_step_grammar.v1",
        "action_type": non_unknown(labels.get("action_type", UNKNOWN_LABEL), "ExtrudeFeature"),
        "operation": non_unknown(labels.get("operation", UNKNOWN_LABEL)),
        "extent_type": non_unknown(labels.get("extent_type", UNKNOWN_LABEL)),
        "extent_one_type": non_unknown(labels.get("extent_one_type", UNKNOWN_LABEL)),
        "extent_two_type": non_unknown(labels.get("extent_two_type", UNKNOWN_LABEL)),
        "theta": {key: float(value) for key, value in theta.items()},
    }
    return [sketch_step, solid_step]


def build_predicted_action(
    labels: dict[str, str],
    theta: dict[str, float],
    geometry: dict[str, float] | None = None,
    profile_curves: list[dict[str, Any]] | None = None,
    feature_step_repair: dict[str, Any] | None = None,
    feature_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a model-only action object without copying a ground-truth action template."""

    action_type = non_unknown(labels.get("action_type", UNKNOWN_LABEL), "ExtrudeFeature")
    operation = non_unknown(labels.get("operation", UNKNOWN_LABEL))
    extent_type = non_unknown(labels.get("extent_type", UNKNOWN_LABEL))
    start_extent_type = non_unknown(labels.get("start_extent_type", UNKNOWN_LABEL))
    extent_one_type = non_unknown(labels.get("extent_one_type", UNKNOWN_LABEL))
    extent_two_label = labels.get("extent_two_type", UNKNOWN_LABEL)

    start_extent = {
        "type": start_extent_type,
        "offset": (
            model_parameter(
                theta["start_offset"],
                role="StartOffset",
                name="pred_start_offset",
            )
            if "start_offset" in theta
            else None
        ),
    }

    extent_one = {
        "type": extent_one_type,
        "distance": model_parameter(
            theta["distance_one"],
            role="AlongDistance",
            name="pred_distance_one",
        ),
        "taper_angle": model_parameter(
            theta["taper_angle_one"],
            role="TaperAngle",
            name="pred_taper_angle_one",
        ),
    }

    if extent_two_label == NULL_LABEL:
        extent_two = None
    else:
        extent_two_type = non_unknown(extent_two_label)
        extent_two = (
            {
                "type": extent_two_type,
                "distance": model_parameter(
                    theta["distance_two"],
                    role="AlongDistance",
                    name="pred_distance_two",
                ),
                "taper_angle": model_parameter(
                    theta["taper_angle_two"],
                    role="TaperAngle",
                    name="pred_taper_angle_two",
                ),
            }
            if extent_two_type is not None
            else None
        )

    action: dict[str, Any] = {
        "schema": "model.predicted.extrude.v1",
        "freecad_action_schema": "freecad.part.extrude_boolean.v1",
        "prediction_source": "model_only",
        "action_type": action_type,
        "operation": operation,
        "extent_type": extent_type,
        "start_extent": start_extent,
        "extent_one": extent_one,
        "extent_two": extent_two,
        "theta": {key: float(value) for key, value in theta.items()},
        "profiles": [],
        "profile_refs": [],
        "sketch_refs": [],
        "reference_counts": {
            "profiles": 0,
            "sketches": 0,
        },
    }

    if geometry is not None:
        action["geometry"] = {key: float(value) for key, value in geometry.items()}
        action["sketch"] = {
            "origin": vector3_from_geometry(geometry, "sketch_origin"),
            "normal": vector3_from_geometry(geometry, "sketch_normal"),
            "u_direction": vector3_from_geometry(geometry, "sketch_u"),
            "v_direction": vector3_from_geometry(geometry, "sketch_v"),
        }
        action["profile"] = profile_from_geometry(geometry)

    action_curves: list[dict[str, Any]] = []
    if profile_curves is not None:
        action.setdefault("profile", {})
        action_curves = predicted_curves_to_action(profile_curves, feature_step_repair)
        action["profile"]["curves"] = action_curves

    action["feature_steps"] = feature_steps or build_feature_steps(
        labels=labels,
        theta=theta,
        geometry=geometry,
        action_curves=action_curves,
    )

    return action


def apply_predictions_to_action(
    template_action: dict[str, Any],
    labels: dict[str, str],
    theta: dict[str, float],
) -> dict[str, Any]:
    """Backward-compatible wrapper that intentionally ignores the GT template."""

    _ = template_action
    return build_predicted_action(labels, theta)


def inverse_mapping(mapping: dict[str, int]) -> dict[int, str]:
    return {idx: label for label, idx in mapping.items()}


def load_checkpoint_model(
    checkpoint_path: Path,
    fallback_config: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, dict[str, int]], dict[str, dict[str, float]], dict[str, Any], dict[str, Any]]:
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    vocab = checkpoint["vocab"]
    theta_stats = checkpoint["theta_stats"]
    checkpoint_config = checkpoint.get("config") or fallback_config
    model_cfg = checkpoint_config.get("model", fallback_config.get("model", {}))
    curve_vocab = checkpoint.get("curve_vocab")
    if isinstance(curve_vocab, dict):
        curve_cfg = model_cfg.setdefault("profile_curve", {})
        if "type" in curve_vocab:
            curve_cfg["type_dim"] = len(curve_vocab["type"])
            apply_feature_grammar_curve_indices(model_cfg, curve_vocab["type"])
        if "outer" in curve_vocab:
            curve_cfg["outer_dim"] = len(curve_vocab["outer"])
    model = build_model(model_cfg, vocab)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, vocab, theta_stats, checkpoint, checkpoint_config


@torch.no_grad()
def predict(
    *,
    model: torch.nn.Module,
    loader: DataLoader,
    rows: list[dict[str, Any]],
    vocab: dict[str, dict[str, int]],
    curve_vocab: dict[str, dict[str, int]],
    theta_stats: dict[str, dict[str, float]],
    geometry_stats: dict[str, dict[str, float]],
    profile_curve_param_stats: dict[str, dict[str, float]],
    device: torch.device,
    precision: str,
    inference_cfg: dict[str, Any] | None = None,
    latent_ablation: str = "none",
    ablation_seed: int = 1234,
    next_source: str = "config",
    feature_grammar_type_source: str = "config",
    feature_grammar_valid_source: str = "config",
) -> list[dict[str, Any]]:
    inference_cfg = inference_cfg or {}
    dump_debug_logits = bool(inference_cfg.get("dump_debug_logits", True))
    dump_moe_debug = bool(inference_cfg.get("dump_moe_debug", False))
    dump_dtype_debug = bool(inference_cfg.get("dump_dtype_debug", dump_moe_debug))
    curve_filter_mode = str(inference_cfg.get("curve_filter_mode", "topk_valid"))
    curve_valid_threshold = float(inference_cfg.get("curve_valid_threshold", 0.5))
    feature_step_repair = inference_cfg.get("feature_step_repair") or {}
    inverse_vocab = {key: {idx: label for label, idx in mapping.items()} for key, mapping in vocab.items()}
    inverse_curve_type_vocab = inverse_mapping(curve_vocab.get("type", {}))
    inverse_curve_outer_vocab = inverse_mapping(curve_vocab.get("outer", {}))
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    row_by_transition = {row["transition_id"]: row for row in rows}
    predictions: list[dict[str, Any]] = []
    shuffle_generator = torch.Generator(device=torch.device("cpu"))
    shuffle_generator.manual_seed(int(ablation_seed))

    for batch in tqdm(loader, desc="predict_inverse_dynamics", dynamic_ncols=True):
        current = batch["r_t"].to(device, non_blocking=True)
        next_tokens = batch["r_next"].to(device, non_blocking=True)
        if next_source == "gt":
            if "gt_r_next" not in batch:
                raise ValueError(
                    "--next-source gt requires gt_r_next in the batch. "
                    "Use a temporal/prednext manifest/config so the dataset loads both predicted and GT R_next."
                )
            next_tokens = batch["gt_r_next"].to(device, non_blocking=True)
        elif next_source not in {"config", "predicted"}:
            raise ValueError(f"Unknown next_source={next_source!r}")
        goal = batch["r_goal"].to(device, non_blocking=True)
        current_for_model, next_for_model, goal_for_model, transition_delta_override, goal_delta_override = apply_latent_ablation(
            current,
            next_tokens,
            goal,
            mode=latent_ablation,
            generator=shuffle_generator,
        )
        extra_model_kwargs: dict[str, Any] = {}
        if feature_grammar_type_source != "config" or feature_grammar_valid_source != "config":
            curve_type_targets, _ = curve_labels_to_device(batch, curve_vocab, device)
            extra_model_kwargs.update(
                {
                    "profile_curve_type_targets": curve_type_targets,
                    "profile_curve_valid_mask": batch["profile_curve_valid_mask"].to(device, non_blocking=True),
                    "feature_grammar_type_source": feature_grammar_type_source,
                    "feature_grammar_valid_source": feature_grammar_valid_source,
                }
            )
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
            outputs = model_forward(
                model,
                current_for_model,
                next_for_model,
                goal_for_model,
                batch,
                transition_delta_override=transition_delta_override,
                goal_delta_override=goal_delta_override,
                extra_model_kwargs=extra_model_kwargs,
            )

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
        bbox_delta_tensor = outputs.get("profile_bbox_delta_local")
        bbox_gate_tensor = outputs.get("profile_bbox_gate")
        bbox_final_tensor = outputs.get("profile_bbox_final_local")
        bbox_center_size_prior_tensor = outputs.get("profile_bbox_center_size_prior_local")
        bbox_center_size_residual_tensor = outputs.get("profile_bbox_center_size_residual_local")
        bbox_center_size_final_tensor = outputs.get("profile_bbox_center_size_final_local")
        bbox_prior_pred = bbox_prior_tensor.detach().float().cpu() if isinstance(bbox_prior_tensor, torch.Tensor) else None
        bbox_residual_pred = (
            bbox_residual_tensor.detach().float().cpu() if isinstance(bbox_residual_tensor, torch.Tensor) else None
        )
        bbox_delta_pred = bbox_delta_tensor.detach().float().cpu() if isinstance(bbox_delta_tensor, torch.Tensor) else None
        bbox_gate_pred = bbox_gate_tensor.detach().float().cpu() if isinstance(bbox_gate_tensor, torch.Tensor) else None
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
        next_curve_logits = outputs.get("next_curve_logits")
        next_curve_logits_cpu = (
            next_curve_logits.detach().float().cpu() if isinstance(next_curve_logits, torch.Tensor) else None
        )
        next_curve_pred = next_curve_logits_cpu.argmax(dim=-1) if next_curve_logits_cpu is not None else None
        next_curve_target_cpu = None
        next_curve_mask_cpu = None
        if next_curve_logits_cpu is not None:
            next_curve_target, next_curve_mask, _, _ = build_loop_adjacency_from_targets(
                batch["profile_curve_valid_mask"],
                batch["profile_curve_loop_id"],
                batch["profile_curve_loop_id_mask"],
                batch["profile_curve_params_local"],
                batch["profile_curve_param_local_mask"],
                topology_target_mode=str(inference_cfg.get("topology_target_mode", "endpoint_nearest")),
            )
            next_curve_target_cpu = next_curve_target.cpu()
            next_curve_mask_cpu = next_curve_mask.cpu()
        feature_step_logits_tensor = outputs.get("feature_step_logits")
        feature_step_logits_cpu = (
            feature_step_logits_tensor.detach().float().cpu()
            if isinstance(feature_step_logits_tensor, torch.Tensor)
            else None
        )
        feature_bbox_tensor = outputs.get("feature_bbox_from_curves_local")
        feature_bbox_pred = (
            feature_bbox_tensor.detach().float().cpu() if isinstance(feature_bbox_tensor, torch.Tensor) else None
        )
        feature_grammar_valid_tensor = outputs.get("feature_grammar_valid_mask")
        feature_grammar_valid_cpu = (
            feature_grammar_valid_tensor.detach().bool().cpu()
            if isinstance(feature_grammar_valid_tensor, torch.Tensor)
            else None
        )
        feature_illegal_slot_tensor = outputs.get("feature_illegal_slot_mask")
        feature_illegal_slot_cpu = (
            feature_illegal_slot_tensor.detach().bool().cpu()
            if isinstance(feature_illegal_slot_tensor, torch.Tensor)
            else None
        )
        moe_router_debug = outputs.get("moe_router_debug")
        moe_router_debug_cpu = nested_tensor_to_list(moe_router_debug) if (dump_moe_debug or dump_dtype_debug) else None

        label_predictions: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key in CLASS_KEYS:
            probs = torch.softmax(class_logits[key].detach().float().cpu(), dim=-1)
            confidence, label_ids = probs.max(dim=-1)
            label_predictions[key] = (label_ids, confidence)

        for item_idx, transition_id in enumerate(batch["transition_id"]):
            row = row_by_transition[transition_id]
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
            if bbox_delta_pred is not None:
                prior_report["profile_bbox_delta"] = tensor_values(
                    bbox_delta_pred[item_idx],
                    PROFILE_BBOX_LOCAL_KEYS,
                )
            if bbox_gate_pred is not None:
                prior_report["profile_bbox_gate"] = tensor_values(
                    bbox_gate_pred[item_idx],
                    PROFILE_BBOX_LOCAL_KEYS,
                )
                prior_report["bbox_gate_mean"] = float(bbox_gate_pred[item_idx].mean().item())
            if bbox_prior_pred is not None and bbox_final_pred is not None:
                prior_report["bbox_final_minus_prior_abs_mean"] = float(
                    (bbox_final_pred[item_idx] - bbox_prior_pred[item_idx]).abs().mean().item()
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
            if feature_bbox_pred is not None:
                bbox_gt = row.get("profile_bbox_local") or {}
                bbox_mask = row.get("profile_bbox_local_mask") or {}
                prior_report["feature_bbox_from_curves"] = {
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
                    for key, value in tensor_values(feature_bbox_pred[item_idx], PROFILE_BBOX_LOCAL_KEYS).items()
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
            for count_index, key in enumerate(COUNT_KEYS):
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
                    pred_outer = inverse_curve_outer_vocab.get(
                        int(curve_outer_pred[item_idx, slot_idx].item()),
                        "<unknown>",
                    )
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
                            "next_curve": {
                                "pred": (
                                    int(next_curve_pred[item_idx, slot_idx].item())
                                    if next_curve_pred is not None
                                    else None
                                ),
                                "gt": (
                                    int(next_curve_target_cpu[item_idx, slot_idx].item())
                                    if next_curve_target_cpu is not None
                                    else None
                                ),
                                "valid_gt": (
                                    bool(next_curve_mask_cpu[item_idx, slot_idx].item())
                                    if next_curve_mask_cpu is not None
                                    else False
                                ),
                                "correct": (
                                    int(next_curve_pred[item_idx, slot_idx].item())
                                    == int(next_curve_target_cpu[item_idx, slot_idx].item())
                                    if next_curve_pred is not None
                                    and next_curve_target_cpu is not None
                                    and bool(next_curve_mask_cpu[item_idx, slot_idx].item())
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
                        gt_local_params = (row.get("profile_curve_params_local") or [])
                        gt_local_mask = (row.get("profile_curve_param_local_mask") or [])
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
            predicted_action = build_predicted_action(
                labels,
                theta_values,
                geometry_values,
                action_profile_curves,
                feature_step_repair=feature_step_repair,
            )

            predictions.append(
                {
                    "transition_id": transition_id,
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
                    "feature_step_debug": {
                        "step_logits": (
                            nested_tensor_to_list(feature_step_logits_cpu[item_idx])
                            if feature_step_logits_cpu is not None
                            else None
                        ),
                        "grammar_valid_mask": (
                            [bool(value) for value in feature_grammar_valid_cpu[item_idx].tolist()]
                            if feature_grammar_valid_cpu is not None
                            else None
                        ),
                        "illegal_slot_mask": (
                            [bool(value) for value in feature_illegal_slot_cpu[item_idx].tolist()]
                            if feature_illegal_slot_cpu is not None
                            else None
                        ),
                    },
                    "predicted_cad_action": predicted_action,
                    "cad_action": predicted_action,
                    "gt_cad_action": row.get("cad_action", {}),
                    "latent_ablation": latent_ablation,
                    "next_source": next_source,
                    "feature_grammar_type_source": feature_grammar_type_source,
                    "feature_grammar_valid_source": feature_grammar_valid_source,
                }
            )

    return predictions


def summarize(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    label_summary: dict[str, dict[str, float]] = {}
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
            "accuracy": (
                sum(1 for item in valid if item.get("correct")) / max(len(valid), 1)
            ),
            "count": len(valid),
        }

    bbox_local_summary: dict[str, dict[str, float | int]] = {}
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
    bbox_improved = 0
    bbox_compared = 0
    gate_values: list[float] = []
    delta_values: list[float] = []
    final_minus_prior_values: list[float] = []
    for item in predictions:
        prior = item.get("geometry_prior", {}).get("profile_bbox_prior", {})
        final = item.get("geometry_prior", {}).get("profile_bbox_final", {})
        prior_errors = [
            float(prior[key]["abs_error"])
            for key in PROFILE_BBOX_LOCAL_KEYS
            if prior.get(key, {}).get("valid_gt") and prior.get(key, {}).get("abs_error") is not None
        ]
        final_errors = [
            float(final[key]["abs_error"])
            for key in PROFILE_BBOX_LOCAL_KEYS
            if final.get(key, {}).get("valid_gt") and final.get(key, {}).get("abs_error") is not None
        ]
        if prior_errors and final_errors:
            bbox_compared += 1
            bbox_improved += int(sum(final_errors) / len(final_errors) <= sum(prior_errors) / len(prior_errors))
        gate = item.get("geometry_prior", {}).get("profile_bbox_gate")
        if isinstance(gate, dict):
            gate_values.extend(float(value) for value in gate.values() if value is not None)
        delta = item.get("geometry_prior", {}).get("profile_bbox_delta")
        if isinstance(delta, dict):
            delta_values.extend(abs(float(value)) for value in delta.values() if value is not None)
        final_minus_prior = item.get("geometry_prior", {}).get("bbox_final_minus_prior_abs_mean")
        if final_minus_prior is not None:
            final_minus_prior_values.append(float(final_minus_prior))

    same_loop_correct = 0
    same_loop_total = 0
    same_loop_tp = same_loop_fp = same_loop_fn = 0
    for item in predictions:
        curves = item.get("profile_curves", [])
        valid_indices = [
            idx
            for idx, curve in enumerate(curves)
            if curve.get("loop_id", {}).get("valid_gt") and curve.get("loop_id", {}).get("gt") is not None
        ]
        for left_pos, left_idx in enumerate(valid_indices):
            for right_idx in valid_indices[left_pos + 1 :]:
                left = curves[left_idx].get("loop_id", {})
                right = curves[right_idx].get("loop_id", {})
                gt_same = int(left.get("gt")) == int(right.get("gt"))
                pred_same = left.get("pred") is not None and right.get("pred") is not None and int(left.get("pred")) == int(right.get("pred"))
                same_loop_correct += int(gt_same == pred_same)
                same_loop_total += 1
                same_loop_tp += int(gt_same and pred_same)
                same_loop_fp += int((not gt_same) and pred_same)
                same_loop_fn += int(gt_same and not pred_same)
    same_loop_f1 = (
        2.0 * same_loop_tp / max(2 * same_loop_tp + same_loop_fp + same_loop_fn, 1)
    )

    return {
        "num_predictions": len(predictions),
        "label_summary": label_summary,
        "operation_confusion": operation_confusion,
        "theta_summary": theta_summary,
        "geometry_summary": geometry_summary,
        "profile_curve_summary": profile_curve_summary,
        "count_summary": count_summary,
        "bbox_local_summary": bbox_local_summary,
        "bbox_gate_summary": {
            "final_improve_rate": bbox_improved / max(bbox_compared, 1),
            "compared_count": bbox_compared,
            "gate_mean": sum(gate_values) / max(len(gate_values), 1),
            "delta_abs_mean": sum(delta_values) / max(len(delta_values), 1),
            "final_minus_prior_abs_mean": sum(final_minus_prior_values) / max(len(final_minus_prior_values), 1),
        },
        "loop_topology_summary": {
            "same_loop_pair_acc": same_loop_correct / max(same_loop_total, 1),
            "same_loop_pair_f1": same_loop_f1,
            "same_loop_pair_count": same_loop_total,
        },
        "curve_local_param_summary": {
            "mae": sum(curve_local_errors) / max(len(curve_local_errors), 1),
            "count": len(curve_local_errors),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/inverse_dynamics.yaml"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--actions-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--precision", type=str, default="")
    parser.add_argument(
        "--latent-ablation",
        type=str,
        default="none",
        choices=[
            "none",
            "no_next",
            "no_delta",
            "shuffle_next",
            "goal_only",
            "no_goal",
            "shuffle_goal",
            "state_only",
            "zero_current_keep_deltas",
        ],
        help=(
            "Inference-only latent ablation: no_next sets R_next=R_t; no_delta zeros only "
            "R_next-R_t; shuffle_next mismatches R_next within each batch; goal_only uses "
            "R_goal as the transition target; no_goal removes R_goal; shuffle_goal mismatches "
            "R_goal; state_only keeps only R_t; zero_current_keep_deltas removes explicit R_t "
            "tokens while preserving original delta branches."
        ),
    )
    parser.add_argument("--ablation-seed", type=int, default=1234)
    parser.add_argument(
        "--next-source",
        type=str,
        default="config",
        choices=["config", "predicted", "gt"],
        help=(
            "Which next-state latent to feed to the mapper. config/predicted uses batch r_next "
            "as prepared by the config; gt replaces it with gt_r_next when available. This is "
            "for predicted-next vs GT-next diagnosis."
        ),
    )
    parser.add_argument(
        "--feature-grammar-type-source",
        type=str,
        default="config",
        choices=["config", "predicted", "gt"],
        help=(
            "Diagnostic override for FeatureStepGrammar type branch selection. "
            "config preserves model behavior; predicted forces predicted curve type; "
            "gt forces GT curve type targets."
        ),
    )
    parser.add_argument(
        "--feature-grammar-valid-source",
        type=str,
        default="config",
        choices=["config", "predicted", "gt"],
        help=(
            "Diagnostic override for FeatureStepGrammar valid-mask selection. "
            "config preserves model behavior; predicted forces predicted valid mask; "
            "gt forces GT valid mask targets."
        ),
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    training_cfg = config.get("training", {})
    runs_dir = resolve_path(paths_cfg.get("runs_dir", "runs"), config_path)
    checkpoint_name = str(training_cfg.get("checkpoint_name", "inverse_dynamics_mlp"))
    manifest = resolve_path(args.manifest or paths_cfg["inverse_test"], config_path, must_exist=True)
    checkpoint = resolve_path(
        args.checkpoint or runs_dir / checkpoint_name / "latest.pt",
        config_path,
        must_exist=True,
    )
    project_root = Path.cwd()
    batch_size = args.batch_size or int(training_cfg.get("batch_size", 64))
    precision = (args.precision or str(training_cfg.get("precision", "bf16"))).lower()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model, vocab, theta_stats, checkpoint_payload, checkpoint_config = load_checkpoint_model(checkpoint, config, device)
    checkpoint_model_cfg = checkpoint_config.get("model", config.get("model", {}))
    brep_encoder_cfg = checkpoint_model_cfg.get("brep_encoder") or {}
    temporal_history_cfg = checkpoint_model_cfg.get("temporal_history") or {}
    load_brep_graphs = bool(brep_encoder_cfg.get("enabled", False))
    load_brep_goal = load_brep_graphs and bool(brep_encoder_cfg.get("use_goal", True))
    load_history_window = bool(temporal_history_cfg.get("enabled", False))
    use_predicted_next = bool(temporal_history_cfg.get("use_predicted_next", False))
    rows = load_jsonl(manifest)
    dataset = Fusion360InverseDynamicsDataset(
        manifest_path=manifest,
        project_root=project_root,
        load_brep_graphs=load_brep_graphs,
        filter_missing_brep=load_brep_graphs and bool(brep_encoder_cfg.get("filter_missing", True)),
        load_brep_goal=load_brep_goal,
        load_history_window=load_history_window,
        use_predicted_next=use_predicted_next,
        filter_missing_predicted_next=bool(
            temporal_history_cfg.get("filter_missing_predicted_next", use_predicted_next)
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=inverse_dynamics_collate,
    )
    geometry_stats = checkpoint_payload.get("geometry_stats") or default_geometry_stats()
    curve_vocab = checkpoint_payload.get("curve_vocab") or {"type": {"<none>": 0}, "outer": {"<none>": 0}}
    profile_curve_param_stats = (
        checkpoint_payload.get("profile_curve_param_stats") or default_profile_curve_param_stats()
    )

    predictions = predict(
        model=model,
        loader=loader,
        rows=rows,
        vocab=vocab,
        curve_vocab=curve_vocab,
        theta_stats=theta_stats,
        geometry_stats=geometry_stats,
        profile_curve_param_stats=profile_curve_param_stats,
        device=device,
        precision=precision,
        inference_cfg=config.get("inference", {}),
        latent_ablation=args.latent_ablation,
        ablation_seed=args.ablation_seed,
        next_source=args.next_source,
        feature_grammar_type_source=args.feature_grammar_type_source,
        feature_grammar_valid_source=args.feature_grammar_valid_source,
    )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for item in predictions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    if args.actions_dir is not None:
        args.actions_dir.mkdir(parents=True, exist_ok=True)
        for item in predictions:
            write_json(
                args.actions_dir / f"{item['transition_id']}.json",
                {
                    "transition_id": item["transition_id"],
                    "cad_action": item["predicted_cad_action"],
                    "labels": item["labels"],
                    "theta": item["theta"],
                    "geometry": item.get("geometry", {}),
                    "geometry_prior": item.get("geometry_prior", {}),
                    "counts": item.get("counts", {}),
                    "profile_curves": item.get("profile_curves", []),
                },
            )

    summary = summarize(predictions)
    summary.update(
        {
            "manifest": manifest.as_posix(),
            "checkpoint": checkpoint.as_posix(),
            "checkpoint_epoch": int(checkpoint_payload.get("epoch", 0)),
            "checkpoint_step": int(checkpoint_payload.get("step", 0)),
            "action_prediction_mode": "model_only_no_template",
            "device": str(device),
            "precision": precision,
            "latent_ablation": args.latent_ablation,
            "ablation_seed": int(args.ablation_seed),
            "next_source": args.next_source,
            "feature_grammar_type_source": args.feature_grammar_type_source,
            "feature_grammar_valid_source": args.feature_grammar_valid_source,
            "out_jsonl": args.out_jsonl.as_posix(),
            "actions_dir": args.actions_dir.as_posix() if args.actions_dir is not None else None,
            "model_stage": (checkpoint_config.get("project") or {}).get("stage"),
        }
    )
    summary_path = args.out_jsonl.with_suffix(".summary.json")
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
