"""Datasets for supervised CAD inverse dynamics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from cad_foundation.data.trajectory_dataset import resolve_path


THETA_KEYS = ["distance_one", "taper_angle_one", "distance_two", "taper_angle_two", "start_offset"]

COUNT_KEYS = [
    "profile_curve_count",
    "profile_line_count",
    "profile_circle_count",
    "profile_arc_count",
    "profile_outer_loop_count",
    "profile_inner_loop_count",
    "profile_count",
]
COUNT_MAX_BIN = 32
COUNT_NUM_BINS = COUNT_MAX_BIN + 2


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _finite_tensor(value: torch.Tensor, *, context: str = "input") -> torch.Tensor:
    """Validate external tensors instead of silently rewriting bad data."""

    value = value.float()
    finite = torch.isfinite(value)
    if not bool(finite.all().item()):
        raise ValueError(
            f"Non-finite values in {context}: "
            f"nan={int(torch.isnan(value).sum().item())} "
            f"posinf={int(torch.isposinf(value).sum().item())} "
            f"neginf={int(torch.isneginf(value).sum().item())}"
        )
    return value

SKETCH_BASIS_KEYS = [
    "sketch_origin_x",
    "sketch_origin_y",
    "sketch_origin_z",
    "sketch_normal_x",
    "sketch_normal_y",
    "sketch_normal_z",
    "sketch_u_x",
    "sketch_u_y",
    "sketch_u_z",
    "sketch_v_x",
    "sketch_v_y",
    "sketch_v_z",
]

PROFILE_BBOX_LOCAL_KEYS = [
    "u_min",
    "v_min",
    "u_max",
    "v_max",
]

GEOMETRY_KEYS = [
    "sketch_origin_x",
    "sketch_origin_y",
    "sketch_origin_z",
    "sketch_normal_x",
    "sketch_normal_y",
    "sketch_normal_z",
    "sketch_u_x",
    "sketch_u_y",
    "sketch_u_z",
    "sketch_v_x",
    "sketch_v_y",
    "sketch_v_z",
    "profile_bbox_min_x",
    "profile_bbox_min_y",
    "profile_bbox_min_z",
    "profile_bbox_max_x",
    "profile_bbox_max_y",
    "profile_bbox_max_z",
    "profile_bbox_size_x",
    "profile_bbox_size_y",
    "profile_bbox_size_z",
    "profile_curve_count",
    "profile_line_count",
    "profile_circle_count",
    "profile_arc_count",
    "profile_outer_loop_count",
    "profile_inner_loop_count",
    "profile_count",
]

PROFILE_CURVE_SLOTS = 32
PROFILE_CURVE_PARAM_KEYS = [
    "start_x",
    "start_y",
    "start_z",
    "end_x",
    "end_y",
    "end_z",
    "center_x",
    "center_y",
    "center_z",
    "radius",
]
PROFILE_CURVE_PARAM_LOCAL_KEYS = [
    "start_u",
    "start_v",
    "end_u",
    "end_v",
    "center_u",
    "center_v",
    "radius",
]
PROFILE_CURVE_TYPE_LABELS = ["<none>", "<other>", "Line3D", "Circle3D", "Arc3D"]
PROFILE_CURVE_OUTER_LABELS = ["<none>", "inner", "outer"]
PROFILE_CURVE_LOOP_ID_MAX = 7
BREP_GLOBAL_FEATURE_DIM = 12
BREP_VERTEX_FEATURE_DIM = 3
BREP_EDGE_FEATURE_DIM = 18
BREP_FACE_FEATURE_DIM = 22
BREP_KEYS = ("t", "next", "goal")
METADATA_KEYS = [
    "step_index",
    "timeline_t",
    "timeline_next",
    "sequence_index_next",
    "reference_profiles",
    "reference_sketches",
    "reference_faces",
    "reference_bodies",
    "reference_extrude_bodies",
    "reference_extrude_faces",
    "reference_extrude_side_faces",
    "reference_extrude_end_faces",
    "reference_extrude_start_faces",
    "profile_count",
    "profile_curve_count",
    "profile_line_count",
    "profile_circle_count",
    "profile_arc_count",
    "profile_outer_loop_count",
    "profile_inner_loop_count",
]

INFERENCE_SAFE_METADATA_KEYS = {
    "step_index",
    "timeline_t",
}
TARGET_DERIVED_METADATA_KEYS = set(METADATA_KEYS) - INFERENCE_SAFE_METADATA_KEYS
METADATA_PROFILES = {"none", "inference_safe", "legacy_oracle"}


def _to_log_count(value: Any) -> tuple[float, bool]:
    if value is None:
        return 0.0, False
    try:
        numeric = max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0, False
    return float(torch.log1p(torch.tensor(numeric)).item()), True


def inverse_metadata_from_row(
    row: dict[str, Any],
    *,
    profile: str = "inference_safe",
) -> tuple[list[float], list[bool]]:
    """Extract fixed non-latent metadata features for operation/action planning.

    The default profile exposes only fields known before the next action.  The
    legacy/oracle profile is retained solely for controlled leakage ablations.
    Values are log1p-scaled; unavailable/forbidden fields use zero plus mask=False.
    """

    profile = str(profile).lower()
    if profile not in METADATA_PROFILES:
        raise ValueError(f"Unknown metadata profile {profile!r}; expected one of {sorted(METADATA_PROFILES)}")
    if profile == "none":
        return [0.0 for _ in METADATA_KEYS], [False for _ in METADATA_KEYS]

    geometry = row.get("geometry") or {}
    geometry_mask = row.get("geometry_mask") or {}
    reference_counts = row.get("reference_counts") or {}
    profile_refs = row.get("profile_refs") or []
    sketch_refs = row.get("sketch_refs") or []
    raw_values: dict[str, Any] = {
        "step_index": row.get("step_index"),
        "timeline_t": row.get("timeline_t"),
        "timeline_next": row.get("timeline_next"),
        "sequence_index_next": row.get("sequence_index_next"),
        "reference_profiles": reference_counts.get("profiles", len(profile_refs) if profile_refs else None),
        "reference_sketches": reference_counts.get("sketches", len(sketch_refs) if sketch_refs else None),
        "reference_faces": reference_counts.get("faces"),
        "reference_bodies": reference_counts.get("bodies"),
        "reference_extrude_bodies": reference_counts.get("extrude_bodies"),
        "reference_extrude_faces": reference_counts.get("extrude_faces"),
        "reference_extrude_side_faces": reference_counts.get("extrude_side_faces"),
        "reference_extrude_end_faces": reference_counts.get("extrude_end_faces"),
        "reference_extrude_start_faces": reference_counts.get("extrude_start_faces"),
    }
    for key in COUNT_KEYS:
        raw_values[key] = geometry.get(key) if geometry_mask.get(key, False) else None

    values: list[float] = []
    mask: list[bool] = []
    allowed_keys = set(METADATA_KEYS) if profile == "legacy_oracle" else INFERENCE_SAFE_METADATA_KEYS
    for key in METADATA_KEYS:
        if key not in allowed_keys:
            values.append(0.0)
            mask.append(False)
            continue
        value, valid = _to_log_count(raw_values.get(key))
        values.append(value)
        mask.append(valid)
    return values, mask


def count_to_bin(value: float | int | None, max_bin: int = COUNT_MAX_BIN) -> int:
    if value is None:
        return 0
    count = max(0, int(round(float(value))))
    return min(count, max_bin + 1)


class Fusion360InverseDynamicsDataset(Dataset):
    """Read latent state pairs and structured CAD action labels."""

    def __init__(
        self,
        manifest_path: Path,
        project_root: Path,
        filter_missing_latents: bool = False,
        load_brep_graphs: bool = False,
        filter_missing_brep: bool = False,
        load_brep_goal: bool = True,
        load_history_window: bool = False,
        use_predicted_next: bool = False,
        filter_missing_predicted_next: bool = False,
        metadata_profile: str = "inference_safe",
        load_latents: bool = True,
    ) -> None:
        self.manifest_path = manifest_path
        self.project_root = project_root
        self.load_brep_graphs = bool(load_brep_graphs)
        self.load_brep_goal = bool(load_brep_goal)
        self.load_history_window = bool(load_history_window)
        self.use_predicted_next = bool(use_predicted_next)
        self.metadata_profile = str(metadata_profile).lower()
        self.load_latents = bool(load_latents)
        if self.metadata_profile not in METADATA_PROFILES:
            raise ValueError(
                f"Unknown metadata_profile={self.metadata_profile!r}; expected one of {sorted(METADATA_PROFILES)}"
            )
        self.rows: list[dict[str, Any]] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))
        self.filtered_missing_latents = 0
        if filter_missing_latents:
            rows_with_latents: list[dict[str, Any]] = []
            for row in self.rows:
                latent_paths = [row.get("r_t_path"), row.get("r_next_path"), row.get("r_goal_path")]
                if self.load_history_window:
                    latent_paths.extend(row.get("history_r_paths") or [])
                if all(path_value and resolve_path(path_value, self.project_root).exists() for path_value in latent_paths):
                    rows_with_latents.append(row)
            self.filtered_missing_latents = len(self.rows) - len(rows_with_latents)
            self.rows = rows_with_latents
        self.filtered_missing_predicted_next = 0
        if self.use_predicted_next and filter_missing_predicted_next:
            rows_with_predicted_next: list[dict[str, Any]] = []
            for row in self.rows:
                path_value = row.get("predicted_r_next_path")
                if path_value and resolve_path(path_value, self.project_root).exists():
                    rows_with_predicted_next.append(row)
            self.filtered_missing_predicted_next = len(self.rows) - len(rows_with_predicted_next)
            self.rows = rows_with_predicted_next
        self.filtered_missing_brep = 0
        if filter_missing_brep:
            rows_with_brep: list[dict[str, Any]] = []
            for row in self.rows:
                if self.load_history_window:
                    brep_paths = [row.get("brep_t_path")]
                    if self.load_brep_goal:
                        brep_paths.append(row.get("brep_goal_path"))
                    brep_paths.extend(row.get("history_brep_paths") or [])
                else:
                    brep_paths = [row.get("brep_t_path"), row.get("brep_next_path")]
                    if self.load_brep_goal:
                        brep_paths.append(row.get("brep_goal_path"))
                if all(path_value and resolve_path(path_value, self.project_root).exists() for path_value in brep_paths):
                    rows_with_brep.append(row)
            self.filtered_missing_brep = len(self.rows) - len(rows_with_brep)
            self.rows = rows_with_brep
        if not self.rows:
            raise ValueError(f"Manifest is empty: {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _load_tokens(self, path_value: str) -> torch.Tensor:
        path = resolve_path(path_value, self.project_root)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        tokens = payload.get("tokens")
        if tokens is None:
            tokens = payload.get("predicted_next_tokens")
        if tokens is None:
            raise ValueError(f"Latent payload at {path} is missing 'tokens'.")
        tokens = _finite_tensor(tokens)
        if tokens.ndim != 2:
            raise ValueError(f"Expected [num_tokens, dim] latent tokens at {path}, got {tuple(tokens.shape)}")
        return tokens

    def _load_brep_graph(self, path_value: str) -> dict[str, torch.Tensor]:
        path = resolve_path(path_value, self.project_root)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        expected = {
            "global_features",
            "vertex_features",
            "edge_features",
            "face_features",
        }
        missing = expected.difference(payload)
        if missing:
            raise ValueError(f"BRep graph at {path} is missing keys: {sorted(missing)}")
        return {
            "global_features": _finite_tensor(payload["global_features"]),
            "vertex_features": _finite_tensor(payload["vertex_features"]),
            "edge_features": _finite_tensor(payload["edge_features"]),
            "face_features": _finite_tensor(payload["face_features"]),
            "edge_vertex_index": payload.get("edge_vertex_index", torch.empty((2, 0), dtype=torch.long)).long(),
            "face_edge_index": payload.get("face_edge_index", torch.empty((2, 0), dtype=torch.long)).long(),
            "wire_edge_index": payload.get("wire_edge_index", torch.empty((2, 0), dtype=torch.long)).long(),
            "wire_face_index": payload.get("wire_face_index", torch.empty((0,), dtype=torch.long)).long(),
            "wire_is_outer": payload.get("wire_is_outer", torch.empty((0,), dtype=torch.bool)).bool(),
        }

    def _load_typed_fsq_tokens(self, path_value: str) -> tuple[torch.Tensor, torch.Tensor]:
        path = resolve_path(path_value, self.project_root)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        indices = payload.get("token_indices")
        mask = payload.get("token_mask")
        if not isinstance(indices, torch.Tensor) or not isinstance(mask, torch.Tensor):
            raise ValueError(f"Typed FSQ cache at {path} is missing token_indices/token_mask")
        if indices.ndim != 1 or mask.shape != indices.shape:
            raise ValueError(
                f"Invalid typed FSQ cache shapes at {path}: indices={tuple(indices.shape)}, mask={tuple(mask.shape)}"
            )
        return indices.long(), mask.bool()

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        theta = row.get("theta") or {}
        theta_mask = row.get("theta_mask") or {}
        geometry = row.get("geometry") or {}
        geometry_mask = row.get("geometry_mask") or {}
        curve_params = row.get("profile_curve_params") or []
        curve_param_mask = row.get("profile_curve_param_mask") or []
        curve_params_local = row.get("profile_curve_params_local") or []
        curve_param_local_mask = row.get("profile_curve_param_local_mask") or []
        curve_types = row.get("profile_curve_types") or []
        curve_outer = row.get("profile_curve_outer") or []
        curve_valid = row.get("profile_curve_valid_mask") or []
        curve_loop_id = row.get("profile_curve_loop_id") or []
        curve_loop_id_mask = row.get("profile_curve_loop_id_mask") or []
        bbox_local = row.get("profile_bbox_local") or {}
        bbox_local_mask = row.get("profile_bbox_local_mask") or {}
        metadata_values, metadata_mask = inverse_metadata_from_row(
            row,
            profile=self.metadata_profile,
        )
        padded_params: list[list[float]] = []
        padded_param_mask: list[list[bool]] = []
        padded_params_local: list[list[float]] = []
        padded_param_local_mask: list[list[bool]] = []
        padded_types: list[str] = []
        padded_outer: list[str] = []
        padded_valid: list[bool] = []
        padded_loop_id: list[int] = []
        padded_loop_id_mask: list[bool] = []
        for slot in range(PROFILE_CURVE_SLOTS):
            params = curve_params[slot] if slot < len(curve_params) and isinstance(curve_params[slot], dict) else {}
            param_mask = (
                curve_param_mask[slot]
                if slot < len(curve_param_mask) and isinstance(curve_param_mask[slot], dict)
                else {}
            )
            params_local = (
                curve_params_local[slot]
                if slot < len(curve_params_local) and isinstance(curve_params_local[slot], dict)
                else {}
            )
            param_local_mask = (
                curve_param_local_mask[slot]
                if slot < len(curve_param_local_mask) and isinstance(curve_param_local_mask[slot], dict)
                else {}
            )
            padded_params.append([_safe_float(params.get(key)) for key in PROFILE_CURVE_PARAM_KEYS])
            padded_param_mask.append([bool(param_mask.get(key, False)) for key in PROFILE_CURVE_PARAM_KEYS])
            padded_params_local.append([_safe_float(params_local.get(key)) for key in PROFILE_CURVE_PARAM_LOCAL_KEYS])
            padded_param_local_mask.append(
                [bool(param_local_mask.get(key, False)) for key in PROFILE_CURVE_PARAM_LOCAL_KEYS]
            )
            padded_types.append(str(curve_types[slot]) if slot < len(curve_types) else "<none>")
            padded_outer.append(str(curve_outer[slot]) if slot < len(curve_outer) else "<none>")
            padded_valid.append(bool(curve_valid[slot]) if slot < len(curve_valid) else False)
            loop_value = curve_loop_id[slot] if slot < len(curve_loop_id) else 0
            try:
                loop_value_int = int(loop_value)
            except (TypeError, ValueError):
                loop_value_int = 0
            padded_loop_id.append(max(0, loop_value_int))
            padded_loop_id_mask.append(bool(curve_loop_id_mask[slot]) if slot < len(curve_loop_id_mask) else False)
        count_targets: list[int] = []
        count_mask: list[bool] = []
        for key in COUNT_KEYS:
            value = geometry.get(key)
            valid = bool(geometry_mask.get(key, False)) and math.isfinite(_safe_float(value, float("nan")))
            count_targets.append(count_to_bin(value) if valid else 0)
            count_mask.append(valid)
        history_r_paths = row.get("history_r_paths") or [row.get("r_t_path")]
        history_mask_values = row.get("history_mask") or [True] * len(history_r_paths)
        predicted_next_path = row.get("predicted_r_next_path")
        next_input_path = predicted_next_path if self.use_predicted_next else row.get("r_next_path")
        if self.load_latents and next_input_path is None:
            raise ValueError(f"Missing next latent input path for transition {row.get('transition_id')}")
        sample = {
            "transition_id": row["transition_id"],
            "design_id": row["design_id"],
            "state_t_sample_id": row["state_t_sample_id"],
            "state_next_sample_id": row["state_next_sample_id"],
            "goal_sample_id": row["goal_sample_id"],
            "state_t_step_path": row.get("state_t_step_path"),
            "state_next_step_path": row.get("state_next_step_path"),
            "goal_step_path": row.get("goal_step_path"),
            "brep_t_path": row.get("brep_t_path"),
            "brep_next_path": row.get("brep_next_path"),
            "brep_goal_path": row.get("brep_goal_path"),
            "predicted_r_next_path": predicted_next_path,
            "r_next_is_predicted": self.use_predicted_next,
            "condition_text": row["condition_text"],
            "action_type": row["action_type"],
            "operation": row.get("operation"),
            "extent_type": row.get("extent_type"),
            "start_extent_type": row.get("start_extent_type"),
            "extent_one_type": row.get("extent_one_type"),
            "extent_two_type": row.get("extent_two_type"),
            "theta": torch.tensor([_safe_float(theta.get(key)) for key in THETA_KEYS], dtype=torch.float32),
            "theta_mask": torch.tensor([bool(theta_mask.get(key, False)) for key in THETA_KEYS], dtype=torch.bool),
            "geometry": torch.tensor([_safe_float(geometry.get(key)) for key in GEOMETRY_KEYS], dtype=torch.float32),
            "geometry_mask": torch.tensor(
                [bool(geometry_mask.get(key, False)) for key in GEOMETRY_KEYS],
                dtype=torch.bool,
            ),
            "profile_bbox_local": torch.tensor(
                [_safe_float(bbox_local.get(key)) for key in PROFILE_BBOX_LOCAL_KEYS],
                dtype=torch.float32,
            ),
            "profile_bbox_local_mask": torch.tensor(
                [bool(bbox_local_mask.get(key, False)) for key in PROFILE_BBOX_LOCAL_KEYS],
                dtype=torch.bool,
            ),
            "count_classes": torch.tensor(count_targets, dtype=torch.long),
            "count_mask": torch.tensor(count_mask, dtype=torch.bool),
            "profile_curve_params": torch.tensor(padded_params, dtype=torch.float32),
            "profile_curve_param_mask": torch.tensor(padded_param_mask, dtype=torch.bool),
            "profile_curve_params_local": torch.tensor(padded_params_local, dtype=torch.float32),
            "profile_curve_param_local_mask": torch.tensor(padded_param_local_mask, dtype=torch.bool),
            "profile_curve_types": padded_types,
            "profile_curve_outer": padded_outer,
            "profile_curve_valid_mask": torch.tensor(padded_valid, dtype=torch.bool),
            "profile_curve_loop_id": torch.tensor(padded_loop_id, dtype=torch.long),
            "profile_curve_loop_id_mask": torch.tensor(padded_loop_id_mask, dtype=torch.bool),
            "metadata": torch.tensor(metadata_values, dtype=torch.float32),
            "metadata_mask": torch.tensor(metadata_mask, dtype=torch.bool),
            "cad_action": row.get("cad_action", {}),
        }
        if self.load_latents:
            sample["r_t"] = self._load_tokens(row["r_t_path"])
            sample["r_next"] = self._load_tokens(next_input_path)
            sample["r_goal"] = self._load_tokens(row["r_goal_path"])
        fsq_cache_path = row.get("typed_fsq_token_path")
        if fsq_cache_path:
            fsq_indices, fsq_mask = self._load_typed_fsq_tokens(fsq_cache_path)
            sample["typed_fsq_token_path"] = fsq_cache_path
            sample["typed_fsq_token_indices"] = fsq_indices
            sample["typed_fsq_token_mask"] = fsq_mask
        for key, value in list(sample.items()):
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                sample[key] = _finite_tensor(value)
        if self.load_latents and self.use_predicted_next:
            sample["gt_r_next"] = self._load_tokens(row["r_next_path"])
        if self.load_latents and self.load_history_window:
            sample["history_tokens"] = torch.stack([self._load_tokens(path) for path in history_r_paths], dim=0)
            sample["history_mask"] = torch.tensor([bool(value) for value in history_mask_values], dtype=torch.bool)
            sample["history_sample_ids"] = row.get("history_sample_ids") or []
            sample["history_r_paths"] = history_r_paths
            sample["history_brep_paths"] = row.get("history_brep_paths") or []
        if self.load_brep_graphs:
            sample["brep_t"] = self._load_brep_graph(row["brep_t_path"])
            if self.load_brep_goal:
                sample["brep_goal"] = self._load_brep_graph(row["brep_goal_path"])
            if self.load_history_window:
                history_brep_paths = row.get("history_brep_paths") or [row.get("brep_t_path")]
                sample["brep_history"] = [self._load_brep_graph(path) for path in history_brep_paths]
            else:
                sample["brep_next"] = self._load_brep_graph(row["brep_next_path"])
        return sample


def _pad_brep_feature_sequence(
    features: list[torch.Tensor],
    *,
    feature_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = len(features)
    max_items = max((int(feature.shape[0]) for feature in features), default=0)
    padded = torch.zeros(batch_size, max_items, feature_dim, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_items, dtype=torch.bool)
    for batch_index, feature in enumerate(features):
        if feature.ndim != 2:
            raise ValueError(f"Expected BRep feature sequence [items, dim], got {tuple(feature.shape)}")
        if feature.shape[-1] != feature_dim:
            raise ValueError(f"Expected BRep feature dim {feature_dim}, got {tuple(feature.shape)}")
        count = int(feature.shape[0])
        if count > 0:
            padded[batch_index, :count] = feature
            mask[batch_index, :count] = True
    return padded, mask


def _pad_brep_index_pairs(pairs: list[torch.Tensor]) -> torch.Tensor:
    batch_size = len(pairs)
    max_pairs = max((int(pair.shape[-1]) for pair in pairs if pair.ndim == 2), default=0)
    padded = torch.full((batch_size, 2, max_pairs), -1, dtype=torch.long)
    for batch_index, pair in enumerate(pairs):
        if pair.ndim != 2 or pair.shape[0] != 2:
            raise ValueError(f"Expected BRep index pairs [2, pairs], got {tuple(pair.shape)}")
        count = int(pair.shape[-1])
        if count > 0:
            padded[batch_index, :, :count] = pair.long()
    return padded


def _pad_brep_wire_fields(graphs: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(graphs)
    max_wires = max((int(graph["wire_is_outer"].shape[0]) for graph in graphs), default=0)
    wire_face_index = torch.full((batch_size, max_wires), -1, dtype=torch.long)
    wire_is_outer = torch.zeros(batch_size, max_wires, dtype=torch.bool)
    wire_mask = torch.zeros(batch_size, max_wires, dtype=torch.bool)
    for batch_index, graph in enumerate(graphs):
        count = int(graph["wire_is_outer"].shape[0])
        if count > 0:
            wire_face_index[batch_index, :count] = graph["wire_face_index"].long()
            wire_is_outer[batch_index, :count] = graph["wire_is_outer"].bool()
            wire_mask[batch_index, :count] = True
    return wire_face_index, wire_is_outer, wire_mask


def _collate_one_brep_graph(graphs: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    face_features, face_mask = _pad_brep_feature_sequence(
        [graph["face_features"] for graph in graphs],
        feature_dim=BREP_FACE_FEATURE_DIM,
    )
    edge_features, edge_mask = _pad_brep_feature_sequence(
        [graph["edge_features"] for graph in graphs],
        feature_dim=BREP_EDGE_FEATURE_DIM,
    )
    vertex_features, vertex_mask = _pad_brep_feature_sequence(
        [graph["vertex_features"] for graph in graphs],
        feature_dim=BREP_VERTEX_FEATURE_DIM,
    )
    wire_face_index, wire_is_outer, wire_mask = _pad_brep_wire_fields(graphs)
    return {
        "global_features": torch.stack([graph["global_features"] for graph in graphs], dim=0),
        "face_features": face_features,
        "face_mask": face_mask,
        "edge_features": edge_features,
        "edge_mask": edge_mask,
        "vertex_features": vertex_features,
        "vertex_mask": vertex_mask,
        "edge_vertex_index": _pad_brep_index_pairs([graph["edge_vertex_index"] for graph in graphs]),
        "face_edge_index": _pad_brep_index_pairs([graph["face_edge_index"] for graph in graphs]),
        "wire_edge_index": _pad_brep_index_pairs([graph["wire_edge_index"] for graph in graphs]),
        "wire_face_index": wire_face_index,
        "wire_is_outer": wire_is_outer,
        "wire_mask": wire_mask,
    }


def _collate_brep_graphs(batch: list[dict[str, Any]]) -> dict[str, dict[str, torch.Tensor]] | None:
    if "brep_t" not in batch[0]:
        return None
    collated = {
        "t": _collate_one_brep_graph([item["brep_t"] for item in batch]),
    }
    if "brep_goal" in batch[0]:
        collated["goal"] = _collate_one_brep_graph([item["brep_goal"] for item in batch])
    if "brep_history" in batch[0]:
        history_size = len(batch[0]["brep_history"])
        collated["history"] = [
            _collate_one_brep_graph([item["brep_history"][history_index] for item in batch])
            for history_index in range(history_size)
        ]
    elif "brep_next" in batch[0]:
        collated["next"] = _collate_one_brep_graph([item["brep_next"] for item in batch])
    return collated


def inverse_dynamics_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    string_keys = [
        "transition_id",
        "design_id",
        "state_t_sample_id",
        "state_next_sample_id",
        "goal_sample_id",
        "state_t_step_path",
        "state_next_step_path",
        "goal_step_path",
        "brep_t_path",
        "brep_next_path",
        "brep_goal_path",
        "predicted_r_next_path",
        "r_next_is_predicted",
        "condition_text",
        "action_type",
        "operation",
        "extent_type",
        "start_extent_type",
        "extent_one_type",
        "extent_two_type",
    ]
    collated = {
        **{key: [item[key] for item in batch] for key in string_keys},
        "theta": torch.stack([item["theta"] for item in batch], dim=0),
        "theta_mask": torch.stack([item["theta_mask"] for item in batch], dim=0),
        "geometry": torch.stack([item["geometry"] for item in batch], dim=0),
        "geometry_mask": torch.stack([item["geometry_mask"] for item in batch], dim=0),
        "profile_bbox_local": torch.stack([item["profile_bbox_local"] for item in batch], dim=0),
        "profile_bbox_local_mask": torch.stack([item["profile_bbox_local_mask"] for item in batch], dim=0),
        "count_classes": torch.stack([item["count_classes"] for item in batch], dim=0),
        "count_mask": torch.stack([item["count_mask"] for item in batch], dim=0),
        "profile_curve_params": torch.stack([item["profile_curve_params"] for item in batch], dim=0),
        "profile_curve_param_mask": torch.stack([item["profile_curve_param_mask"] for item in batch], dim=0),
        "profile_curve_params_local": torch.stack([item["profile_curve_params_local"] for item in batch], dim=0),
        "profile_curve_param_local_mask": torch.stack([item["profile_curve_param_local_mask"] for item in batch], dim=0),
        "profile_curve_types": [item["profile_curve_types"] for item in batch],
        "profile_curve_outer": [item["profile_curve_outer"] for item in batch],
        "profile_curve_valid_mask": torch.stack([item["profile_curve_valid_mask"] for item in batch], dim=0),
        "profile_curve_loop_id": torch.stack([item["profile_curve_loop_id"] for item in batch], dim=0),
        "profile_curve_loop_id_mask": torch.stack([item["profile_curve_loop_id_mask"] for item in batch], dim=0),
        "metadata": torch.stack([item["metadata"] for item in batch], dim=0),
        "metadata_mask": torch.stack([item["metadata_mask"] for item in batch], dim=0),
        "cad_action": [item["cad_action"] for item in batch],
        "r_t": torch.stack([item["r_t"] for item in batch], dim=0),
        "r_next": torch.stack([item["r_next"] for item in batch], dim=0),
        "r_goal": torch.stack([item["r_goal"] for item in batch], dim=0),
    }
    if "gt_r_next" in batch[0]:
        collated["gt_r_next"] = torch.stack([item["gt_r_next"] for item in batch], dim=0)
    if "history_tokens" in batch[0]:
        collated["history_tokens"] = torch.stack([item["history_tokens"] for item in batch], dim=0)
        collated["history_mask"] = torch.stack([item["history_mask"] for item in batch], dim=0)
        collated["history_sample_ids"] = [item.get("history_sample_ids", []) for item in batch]
        collated["history_r_paths"] = [item.get("history_r_paths", []) for item in batch]
        collated["history_brep_paths"] = [item.get("history_brep_paths", []) for item in batch]
    if "typed_fsq_token_indices" in batch[0]:
        collated["typed_fsq_token_path"] = [item.get("typed_fsq_token_path") for item in batch]
        collated["typed_fsq_token_indices"] = torch.stack(
            [item["typed_fsq_token_indices"] for item in batch],
            dim=0,
        )
        collated["typed_fsq_token_mask"] = torch.stack(
            [item["typed_fsq_token_mask"] for item in batch],
            dim=0,
        )
    brep_graphs = _collate_brep_graphs(batch)
    if brep_graphs is not None:
        collated["brep_graphs"] = brep_graphs
    return collated


def geometry_tokenizer_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate only target-side geometry fields without loading state latents."""

    tensor_keys = (
        "theta",
        "theta_mask",
        "geometry",
        "geometry_mask",
        "profile_bbox_local",
        "profile_bbox_local_mask",
        "profile_curve_params_local",
        "profile_curve_param_local_mask",
        "profile_curve_valid_mask",
    )
    return {
        "transition_id": [item["transition_id"] for item in batch],
        "profile_curve_types": [item["profile_curve_types"] for item in batch],
        **{
            key: torch.stack([item[key] for item in batch], dim=0)
            for key in tensor_keys
        },
    }
