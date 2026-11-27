"""Small, production-contract dataset for the CAD flow-matching smoke test.

The underlying Fusion point-delta manifest is the source of truth.  This
adapter adds the pieces required by the causal flow model without inventing
labels: next-state points, BRep-face candidates aggregated from FreeCAD surface
samples, a geometry-derived support-face pointer, an ordered magnitude FSQ,
and its exact within-bin continuous residual.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from cad_foundation.vla.point_delta import load_surface_points
from cad_foundation.vla.point_delta_dataset import (
    FusionPointDeltaDataset,
    FusionPointDeltaVocabulary,
)
from cad_vla_flow.action_contract import (
    ACTION_CONTRACT_SCHEMA,
    ACTION_SKELETON_SLOT_NAMES,
    ACTION_SLOT_NAMES,
    PARAMETER_SCHEMA_SLOT_NAMES,
)
from cad_vla_flow.build_profile_targets import PROFILE_TARGET_SCHEMA
from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_CONTRACT,
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    assert_cad_length_quantization_contract,
    quantize_mm,
    ticks_to_mm,
)
from cad_vla_flow.profile_compiler import StrictProfileCompiler
from cad_vla_flow.fusion_profile_frame import (
    FUSION_PROFILE_COORDINATE_CONTRACT,
    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256,
    assert_fusion_profile_specs_coordinate_binding,
)
from cad_vla_flow.parameter_contract import (
    Direction,
    ExtentKind,
    OrderedMagnitudeFSQ,
    ParameterExecutionContract,
    extent_rule,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
    ProfileCapacity,
    ProfileSchema,
    SupportPlane,
)


FLOW_SMOKE_SCHEMA = "cad_vla_flow.flow_matching_smoke_batch.v3"
SUPPORTED_EXTENT_MODE = "OneSideFeatureExtentType"
SUPPORTED_EXTENT_DEFINITION = "DistanceExtentDefinition"
SURROGATE_SUPERVISION_SCHEMA = "cad_vla_flow.surrogate_supervision.v2.4"
SURROGATE_STATE_SCHEMA = "cad_vla_flow.surrogate_state.v2"
PROFILE_NORMALIZATION_SCALE_POLICY = "shared_point_scale_tensor_dtype_v1"
POINTER_BREP_TOPOLOGY_INDEX_SCHEMA = "cad_vla_flow.pointer_brep_topology_index.v1"
POINTER_BREP_TOPOLOGY_SCHEMA = "cad_vla_flow.pointer_brep_topology.v1"
POINTERCAD_BREP_INDEX_SCHEMA = "cad_vla_flow.pointercad_brep_index.v1"
POINTERCAD_BREP_ASSET_SCHEMA = "cad_vla_flow.pointercad_brep_asset.v1"
POINTERCAD_FACE_GRID_SIZE = 32
POINTERCAD_EDGE_GRID_SIZE = 32


def validate_cad_length_quantization_binding(
    value: object,
    digest: object,
    *,
    label: str,
) -> None:
    """Fail closed unless an artifact embeds this exact CAD length grid."""

    assert_cad_length_quantization_contract(value, label=label)
    if digest != CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256:
        raise ValueError(
            f"{label} digest differs: value={digest!r}, "
            f"expected={CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256!r}"
        )


def assert_profile_normalization_scale_policy(
    value: Any,
    *,
    label: str,
) -> str:
    """Fail closed when a dataset/checkpoint uses a different CAD scale contract."""

    if value != PROFILE_NORMALIZATION_SCALE_POLICY:
        raise ValueError(
            f"{label} Profile normalization policy differs: "
            f"value={value!r}, expected={PROFILE_NORMALIZATION_SCALE_POLICY!r}"
        )
    return str(value)


def shared_profile_normalization_scale(item: Mapping[str, Any]) -> float:
    """Return the one authoritative point/Profile scale after strict checks."""

    def scalar(name: str) -> float:
        value = item.get(name)
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(f"dataset {name} must be a scalar tensor")
            result = float(value.detach().cpu().item())
        else:
            try:
                result = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"dataset {name} must be a scalar") from exc
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError(f"dataset {name} must be finite and positive")
        return result

    assert_profile_normalization_scale_policy(
        item.get("profile_normalization_scale_policy"),
        label="dataset",
    )
    point_scale = scalar("normalization_scale")
    profile_alias = scalar("profile_normalization_scale")
    if profile_alias != point_scale:
        raise ValueError(
            "dataset Profile normalization scale must exactly equal point scale: "
            f"profile={profile_alias!r}, point={point_scale!r}"
        )
    # Only the point scale is returned; the Profile field is a checked audit
    # alias and is never an independent numerical source.
    return point_scale


def _seed(value: str, base: int) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") + int(base)) % (2**32 - 1)


def _sample_indices(count: int, size: int, rng: np.random.Generator) -> np.ndarray:
    if count <= 0:
        raise ValueError("A real CAD surface must contain at least one point")
    return rng.choice(count, size=size, replace=count < size).astype(np.int64)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contract_file(value: Any, *, sample_id: str, field: str) -> Path:
    path = Path(str(value or "")).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{sample_id}: surrogate contract file is missing: {field}={path}")
    return path


def _same_resolved_path(first: Any, second: Any) -> bool:
    return Path(str(first or "")).resolve() == Path(str(second or "")).resolve()


def validate_surrogate_ready_contract(
    row: Mapping[str, Any],
    asset: Mapping[str, Any],
    profile_target_path: Path,
    *,
    sample_id: str,
) -> dict[str, Any]:
    """Validate every artifact behind the formal surrogate admission token."""

    validate_cad_length_quantization_binding(
        asset.get("cad_length_quantization"),
        asset.get("cad_length_quantization_sha256"),
        label=f"{sample_id} Profile target CAD length quantization",
    )
    validate_cad_length_quantization_binding(
        row.get("cad_length_quantization"),
        row.get("cad_length_quantization_sha256"),
        label=f"{sample_id} manifest CAD length quantization",
    )
    for label, payload in (("Profile target", asset), ("manifest", row)):
        if (
            payload.get("profile_representation_contract")
            != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
            or payload.get("profile_representation_sha256")
            != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ):
            raise ValueError(
                f"{sample_id}: {label} shared-vertex representation differs"
            )

    surrogate = row.get("surrogate_supervision")
    if not isinstance(surrogate, dict) or surrogate.get("status") != "ready":
        raise ValueError(f"{sample_id}: replaced NURBS requires ready surrogate supervision")
    if surrogate.get("schema") != SURROGATE_SUPERVISION_SCHEMA:
        raise ValueError(
            f"{sample_id}: unsupported surrogate schema {surrogate.get('schema')!r}"
        )
    validate_cad_length_quantization_binding(
        surrogate.get("cad_length_quantization"),
        surrogate.get("cad_length_quantization_sha256"),
        label=f"{sample_id} surrogate CAD length quantization",
    )
    if (
        surrogate.get("profile_representation_contract")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        or surrogate.get("profile_representation_sha256")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
    ):
        raise ValueError(
            f"{sample_id}: surrogate shared-vertex representation differs"
        )
    transition_id = str(row.get("transition_id") or row.get("sample_id") or "")
    if str(surrogate.get("transition_id") or "") != transition_id:
        raise ValueError(f"{sample_id}: surrogate transition_id does not match manifest")
    if surrogate.get("profile_target_schema") != PROFILE_TARGET_SCHEMA:
        raise ValueError(f"{sample_id}: surrogate profile target schema mismatch")
    if not _same_resolved_path(surrogate.get("profile_target_path"), profile_target_path):
        raise ValueError(f"{sample_id}: surrogate profile target path mismatch")
    if surrogate.get("profile_target_sha256") != _sha256_file(profile_target_path):
        raise ValueError(f"{sample_id}: surrogate profile target hash mismatch")
    if surrogate.get("nurbs_replacement") != asset.get("nurbs_replacement"):
        raise ValueError(f"{sample_id}: surrogate replacement audit differs from Profile asset")

    for flag, expected in (
        ("primitive_fallback_used", False),
        ("gt_geometry_fallback_used", False),
        ("original_next_used_for_geometry_generation", False),
        ("original_next_used_as_executor_metric_target", True),
        ("original_next_used_as_fallback", False),
    ):
        if surrogate.get(flag) is not expected:
            raise ValueError(f"{sample_id}: surrogate provenance flag {flag} is invalid")

    current = row.get("current")
    goal = row.get("goal")
    original_next = row.get("original_next")
    next_state = row.get("next")
    if not all(isinstance(value, Mapping) for value in (current, goal, original_next, next_state)):
        raise ValueError(f"{sample_id}: surrogate manifest state blocks are incomplete")
    original_change_path = row.get("original_change_supervision_path")
    current_step = _contract_file(current.get("step_path"), sample_id=sample_id, field="current.step")
    current_surface = _contract_file(
        current.get("surface_point_path"), sample_id=sample_id, field="current.surface"
    )
    goal_step = _contract_file(goal.get("step_path"), sample_id=sample_id, field="goal.step")
    goal_surface = _contract_file(
        goal.get("surface_point_path"), sample_id=sample_id, field="goal.surface"
    )
    original_next_step = _contract_file(
        original_next.get("step_path"), sample_id=sample_id, field="original_next.step"
    )
    original_next_surface = _contract_file(
        original_next.get("surface_point_path"),
        sample_id=sample_id,
        field="original_next.surface",
    )
    original_delta = _contract_file(
        original_change_path, sample_id=sample_id, field="original_delta"
    )
    surrogate_step = _contract_file(
        next_state.get("step_path"), sample_id=sample_id, field="surrogate_next.step"
    )
    surrogate_surface = _contract_file(
        next_state.get("surface_point_path"),
        sample_id=sample_id,
        field="surrogate_next.surface",
    )
    surrogate_delta = _contract_file(
        row.get("change_supervision_path"), sample_id=sample_id, field="surrogate_delta"
    )

    hashes = {
        "input_current_step_sha256": current_step,
        "input_current_surface_sha256": current_surface,
        "input_goal_step_sha256": goal_step,
        "input_goal_surface_sha256": goal_surface,
        "original_next_step_sha256": original_next_step,
        "original_next_surface_sha256": original_next_surface,
        "original_change_supervision_sha256": original_delta,
        "surrogate_step_sha256": surrogate_step,
        "surrogate_surface_sha256": surrogate_surface,
        "surrogate_delta_sha256": surrogate_delta,
    }
    for field, path in hashes.items():
        if surrogate.get(field) != _sha256_file(path):
            raise ValueError(f"{sample_id}: surrogate artifact hash mismatch: {field}")

    for field, path in (
        ("original_change_supervision_path", original_delta),
        ("surrogate_step_path", surrogate_step),
        ("surrogate_surface_path", surrogate_surface),
        ("surrogate_delta_path", surrogate_delta),
    ):
        if not _same_resolved_path(surrogate.get(field), path):
            raise ValueError(f"{sample_id}: surrogate artifact path mismatch: {field}")

    state_path = _contract_file(
        surrogate.get("state_descriptor_path"),
        sample_id=sample_id,
        field="state_descriptor",
    )
    if surrogate.get("state_descriptor_sha256") != _sha256_file(state_path):
        raise ValueError(f"{sample_id}: surrogate state descriptor hash mismatch")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("schema") != SURROGATE_STATE_SCHEMA:
        raise ValueError(f"{sample_id}: surrogate state descriptor schema mismatch")
    validate_cad_length_quantization_binding(
        state.get("cad_length_quantization"),
        state.get("cad_length_quantization_sha256"),
        label=f"{sample_id} surrogate state CAD length quantization",
    )
    if str(state.get("transition_id") or "") != transition_id:
        raise ValueError(f"{sample_id}: surrogate state transition mismatch")
    if str(state.get("sample_id") or "") != str(next_state.get("sample_id") or ""):
        raise ValueError(f"{sample_id}: surrogate state sample_id mismatch")
    if not _same_resolved_path(state.get("step_path"), surrogate_step) or not _same_resolved_path(
        state.get("surface_point_path"), surrogate_surface
    ):
        raise ValueError(f"{sample_id}: surrogate state descriptor paths mismatch")
    if state.get("step_sha256") != _sha256_file(surrogate_step) or state.get(
        "surface_point_sha256"
    ) != _sha256_file(surrogate_surface):
        raise ValueError(f"{sample_id}: surrogate state descriptor hashes mismatch")

    report_path = _contract_file(
        surrogate.get("report_path"), sample_id=sample_id, field="surrogate_report"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report != surrogate:
        raise ValueError(f"{sample_id}: embedded surrogate audit differs from report.json")
    return surrogate


def _normalized_mean_normal(normals: np.ndarray) -> np.ndarray:
    if normals.shape[0] == 0:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    anchor = normals[0]
    aligned = normals.copy()
    aligned[(aligned @ anchor) < 0.0] *= -1.0
    value = aligned.mean(axis=0)
    norm = float(np.linalg.norm(value))
    return (value / max(norm, 1.0e-8)).astype(np.float32)


def aggregate_face_entities(
    surface: dict[str, np.ndarray],
    *,
    center: np.ndarray,
    scale: float,
    max_entities: int,
    feature_dim: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Aggregate every FreeCAD face plus the three construction planes.

    ``max_entities`` is a hard capacity, not a top-K request.  Silently
    dropping a small face can remove the true sketch support and corrupt both
    pointer and Profile-frame supervision, so over-capacity states are
    rejected with the exact required size.
    """

    points = np.asarray(surface["points"], dtype=np.float32)
    normals = np.asarray(surface["normals"], dtype=np.float32)
    face_ids = np.asarray(surface["face_ids"], dtype=np.int64)
    surface_types = np.asarray(surface["surface_type_ids"], dtype=np.int64)
    stored_centers = np.asarray(surface.get("face_centers", np.empty((0, 3))), dtype=np.float32)
    stored_normals = np.asarray(surface.get("face_normals", np.empty((0, 3))), dtype=np.float32)
    valid_ids = sorted(int(value) for value in np.unique(face_ids) if int(value) >= 0)
    if not valid_ids:
        raise ValueError("Surface asset has no valid FreeCAD face_ids; dynamic pointer supervision is impossible")
    required_entities = len(valid_ids) + 3
    if required_entities > max_entities:
        raise ValueError(
            "BRep entity table exceeds hard capacity: "
            f"faces={len(valid_ids)} + construction_planes=3 => "
            f"required={required_entities}, max_entities={max_entities}; "
            "increase max_entities, never truncate pointer candidates"
        )

    features = np.zeros((max_entities, feature_dim), dtype=np.float32)
    mask = np.zeros(max_entities, dtype=np.bool_)
    entities: list[dict[str, Any]] = []
    for local_id, face_id in enumerate(valid_ids):
        selected = face_ids == face_id
        face_points = points[selected]
        face_normals = normals[selected]
        centroid = (
            stored_centers[face_id]
            if stored_centers.ndim == 2 and face_id < stored_centers.shape[0]
            else face_points.mean(axis=0)
        )
        normal = (
            stored_normals[face_id]
            if stored_normals.ndim == 2 and face_id < stored_normals.shape[0]
            else _normalized_mean_normal(face_normals)
        )
        normal = normal / max(float(np.linalg.norm(normal)), 1.0e-8)
        extent = (face_points.max(axis=0) - face_points.min(axis=0)) / max(scale, 1.0e-8)
        centroid_normalized = (centroid - center) / max(scale, 1.0e-8)
        type_values, type_counts = np.unique(surface_types[selected], return_counts=True)
        surface_type = int(type_values[int(type_counts.argmax())]) if type_values.size else 0
        raw = np.concatenate([
            centroid_normalized,
            normal,
            extent.astype(np.float32),
            np.asarray([
                float(selected.mean()),
                float(surface_type) / 32.0,
                float(np.dot(centroid_normalized, normal)),
            ], dtype=np.float32),
            np.abs(normal),
        ])
        features[local_id, : min(feature_dim, raw.shape[0])] = raw[:feature_dim]
        mask[local_id] = True
        entities.append({
            "local_id": local_id,
            "stable_id": f"face:{face_id}",
            "face_id": face_id,
            "entity_type": "brep_face",
            "centroid_normalized": centroid_normalized.tolist(),
            # Pointer features are intentionally float32/normalised for the
            # network, but CAD execution must not reconstruct a support plane
            # by numerically inverting that representation.  Preserve the
            # physical point on the face separately for the compiler frame.
            "support_origin_mm": np.asarray(centroid, dtype=np.float64).tolist(),
            "support_geometry_source": "surface_face_center_mm",
            "normal": normal.tolist(),
            "surface_type_id": surface_type,
            "sample_fraction": float(selected.mean()),
        })
    # Canonical construction planes are real selectable CAD references even
    # though they have no tessellated surface points.  Capacity was checked
    # above, so all three are always present.
    world_origin = (np.zeros(3, dtype=np.float32) - center) / max(scale, 1.0e-8)
    for stable_id, normal in (
        ("XY", np.asarray([0.0, 0.0, 1.0], dtype=np.float32)),
        ("YZ", np.asarray([1.0, 0.0, 0.0], dtype=np.float32)),
        ("XZ", np.asarray([0.0, 1.0, 0.0], dtype=np.float32)),
    ):
        local_id = len(entities)
        raw = np.concatenate([
            world_origin,
            normal,
            np.zeros(3, dtype=np.float32),
            np.asarray([0.0, 31.0 / 32.0, float(np.dot(world_origin, normal))], dtype=np.float32),
            np.abs(normal),
        ])
        features[local_id, : min(feature_dim, raw.shape[0])] = raw[:feature_dim]
        mask[local_id] = True
        entities.append({
            "local_id": local_id,
            "stable_id": stable_id,
            "face_id": None,
            "entity_type": "construction_plane",
            "centroid_normalized": world_origin.tolist(),
            # XY/YZ/XZ are exact world construction planes.  Recovering their
            # origin as ``centroid_normalized * scale + center`` introduces a
            # few microns of cancellation error, enough to create a thin
            # Boolean seam and change BRep area/topology.  Keep their exact CAD
            # reference origin outside the learned float32 feature tensor.
            "support_origin_mm": [0.0, 0.0, 0.0],
            "support_geometry_source": "canonical_world_construction_plane",
            "normal": normal.tolist(),
            "surface_type_id": -1,
            "sample_fraction": 0.0,
        })
    return features, mask, entities


def build_face_local_geometry(
    surface: Mapping[str, np.ndarray],
    entities: list[dict[str, Any]],
    *,
    center: np.ndarray,
    scale: float,
    max_entities: int,
    samples_per_face: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic local point/normal tokens for every BRep face."""

    if samples_per_face <= 0:
        raise ValueError("pointer samples_per_face must be positive")
    features = np.zeros(
        (max_entities, samples_per_face, 7), dtype=np.float32
    )
    mask = np.zeros((max_entities, samples_per_face), dtype=np.bool_)
    points = np.asarray(surface["points"], dtype=np.float32)
    normals = np.asarray(surface["normals"], dtype=np.float32)
    face_ids = np.asarray(surface["face_ids"], dtype=np.int64)
    surface_types = np.asarray(surface["surface_type_ids"], dtype=np.int64)
    denominator = max(float(scale), 1.0e-8)

    for entity in entities:
        if entity.get("entity_type") != "brep_face":
            continue
        local_id = int(entity["local_id"])
        face_id = int(entity["face_id"])
        selected = np.flatnonzero(face_ids == face_id)
        if selected.size == 0:
            raise ValueError(f"face:{face_id} has no surface samples")
        if selected.size >= samples_per_face:
            offsets = np.linspace(
                0, selected.size - 1, samples_per_face, dtype=np.int64
            )
            chosen = selected[offsets]
            valid_count = samples_per_face
        else:
            chosen = np.resize(selected, samples_per_face)
            valid_count = selected.size
        centroid = np.asarray(
            entity["centroid_normalized"], dtype=np.float32
        )
        normalized = (points[chosen] - center[None, :]) / denominator
        local_points = normalized - centroid[None, :]
        type_feature = surface_types[chosen].astype(np.float32)[:, None] / 32.0
        features[local_id] = np.concatenate(
            (local_points, normals[chosen], type_feature), axis=1
        )
        mask[local_id, :valid_count] = True
    return features, mask


def load_pointer_brep_topology_index(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != POINTER_BREP_TOPOLOGY_INDEX_SCHEMA:
        raise ValueError(
            f"unsupported pointer BRep topology index schema: "
            f"{payload.get('schema')!r}"
        )
    entries = payload.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("pointer BRep topology index has no entries")
    return payload


def load_pointercad_brep_index(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != POINTERCAD_BREP_INDEX_SCHEMA:
        raise ValueError(
            f"unsupported Pointer-CAD BRep index schema: "
            f"{payload.get('schema')!r}"
        )
    entries = payload.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Pointer-CAD BRep index has no entries")
    return payload


def pointercad_brep_tensors(
    asset_path: Path,
    entities: list[dict[str, Any]],
    *,
    center: np.ndarray,
    scale: float,
    max_entities: int,
    max_edges: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map one raw Pointer-CAD asset into padded, normalized model tensors."""

    if max_edges <= 0:
        raise ValueError("Pointer-CAD max_edges must be positive")
    denominator = max(float(scale), 1.0e-8)
    with np.load(asset_path, allow_pickle=False) as asset:
        schema = str(asset["schema"].item())
        if schema != POINTERCAD_BREP_ASSET_SCHEMA:
            raise ValueError(
                f"unsupported Pointer-CAD BRep asset schema: {schema!r}"
            )
        raw_faces = np.asarray(asset["face_uv_grids"], dtype=np.float32)
        raw_edges = np.asarray(asset["edge_curve_grids"], dtype=np.float32)
        raw_edge_faces = np.asarray(asset["edge_faces"], dtype=np.int64)
    if raw_faces.ndim != 4 or raw_faces.shape[1:] != (32, 32, 8):
        raise ValueError(f"invalid Pointer-CAD face grid shape: {raw_faces.shape}")
    if raw_edges.ndim != 3 or raw_edges.shape[1:] != (32, 12):
        raise ValueError(f"invalid Pointer-CAD edge grid shape: {raw_edges.shape}")
    if raw_edge_faces.shape != (raw_edges.shape[0], 2):
        raise ValueError("Pointer-CAD edge_faces does not match edge grids")

    face_grids = np.zeros((max_entities, 32, 32, 8), dtype=np.float32)
    face_mask = np.zeros((max_entities,), dtype=np.bool_)
    face_to_local: dict[int, int] = {}
    for entity in entities:
        if entity.get("entity_type") != "brep_face":
            continue
        face_id = int(entity["face_id"])
        local_id = int(entity["local_id"])
        if not 0 <= face_id < raw_faces.shape[0]:
            raise ValueError(f"face:{face_id} is absent from Pointer-CAD asset")
        grid = raw_faces[face_id].copy()
        grid[..., :3] = (grid[..., :3] - center.reshape(1, 1, 3)) / denominator
        grid[..., 6] = np.clip(
            grid[..., 6] * denominator * denominator, -10.0, 10.0
        )
        face_grids[local_id] = grid
        face_mask[local_id] = True
        face_to_local[face_id] = local_id

    directed: list[tuple[np.ndarray, int, int]] = []
    for grid, pair in zip(raw_edges, raw_edge_faces):
        left = face_to_local.get(int(pair[0]))
        right = face_to_local.get(int(pair[1]))
        if left is None or right is None or left == right:
            continue
        normalized = grid.copy()
        normalized[:, :3] = (normalized[:, :3] - center[None, :]) / denominator
        normalized[:, 9:12] = np.clip(
            normalized[:, 9:12] / denominator, -100.0, 100.0
        )
        directed.append((normalized, left, right))
        directed.append((normalized, right, left))
    if len(directed) > max_edges:
        raise ValueError(
            f"Pointer-CAD graph requires {len(directed)} directed edges, "
            f"capacity is {max_edges}"
        )
    edge_grids = np.zeros((max_edges, 32, 12), dtype=np.float32)
    edge_faces = np.zeros((max_edges, 2), dtype=np.int64)
    edge_mask = np.zeros((max_edges,), dtype=np.bool_)
    reverse_index = np.zeros((max_edges,), dtype=np.int64)
    for index, (grid, source, target) in enumerate(directed):
        edge_grids[index] = grid
        edge_faces[index] = (source, target)
        edge_mask[index] = True
        reverse_index[index] = index + 1 if index % 2 == 0 else index - 1
    return (
        face_grids,
        face_mask,
        edge_grids,
        edge_faces,
        edge_mask,
        reverse_index,
    )


def entity_adjacency_from_topology(
    payload: Mapping[str, Any],
    entities: list[dict[str, Any]],
    *,
    max_entities: int,
) -> np.ndarray:
    if payload.get("schema") != POINTER_BREP_TOPOLOGY_SCHEMA:
        raise ValueError(
            f"unsupported pointer BRep topology schema: "
            f"{payload.get('schema')!r}"
        )
    face_entities = [
        entity for entity in entities
        if entity.get("entity_type") == "brep_face"
    ]
    face_count = int(payload.get("face_count", -1))
    if face_count <= 0:
        raise ValueError("STEP topology has no faces")
    payload_ids = payload.get("face_stable_ids")
    expected_ids = [f"face:{index}" for index in range(face_count)]
    if payload_ids is not None and list(payload_ids) != expected_ids:
        raise ValueError("STEP topology face ids are not in canonical FreeCAD order")

    # Surface sampling may omit a tiny face even though it remains present in
    # the authoritative STEP.  ``face_id`` retains the original FreeCAD face
    # number, so construct the induced graph on the faces that actually have
    # geometry instead of requiring a dense 0..N-1 surface table.
    face_to_local: dict[int, int] = {}
    for entity in face_entities:
        local_id = int(entity.get("local_id", -1))
        face_id = int(entity.get("face_id", -1))
        if not 0 <= local_id < max_entities:
            raise ValueError(f"surface face has invalid local id: {local_id}")
        if not 0 <= face_id < face_count:
            raise ValueError(
                "surface face is outside the authoritative STEP topology: "
                f"face:{face_id}, topology_faces={face_count}"
            )
        if str(entity.get("stable_id")) != f"face:{face_id}":
            raise ValueError(
                f"surface face stable id differs from face_id: {entity!r}"
            )
        if face_id in face_to_local:
            raise ValueError(f"duplicate surface face id: face:{face_id}")
        face_to_local[face_id] = local_id

    adjacency = np.zeros((max_entities, max_entities), dtype=np.bool_)
    for pair in payload.get("face_adjacency") or []:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"invalid face adjacency pair: {pair!r}")
        left, right = (int(pair[0]), int(pair[1]))
        if left == right or not (0 <= left < face_count and 0 <= right < face_count):
            raise ValueError(f"out-of-range face adjacency pair: {pair!r}")
        left_local = face_to_local.get(left)
        right_local = face_to_local.get(right)
        if left_local is None or right_local is None:
            continue
        adjacency[left_local, right_local] = True
        adjacency[right_local, left_local] = True
    return adjacency


def support_plane_from_entity(entity: Mapping[str, Any]) -> SupportPlane:
    """Resolve the authoritative CAD support frame for a pointer entity.

    ``centroid_normalized`` belongs to the learned float32 feature contract.
    It is deliberately not invertible into an execution frame: the
    multiply/add cancellation is enough to move an otherwise exact
    construction plane across the CAD kernel's Boolean-contact tolerance.
    Every entity must therefore carry a separate world-coordinate reference.
    """

    origin_value = entity.get("support_origin_mm")
    if origin_value is None:
        raise ValueError(
            f"pointer entity {entity.get('local_id')} has no authoritative "
            "support_origin_mm CAD reference"
        )
    origin = np.asarray(origin_value, dtype=np.float64)
    normal = np.asarray(entity.get("normal"), dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError(
            f"pointer entity {entity.get('local_id')} has invalid "
            f"support_origin_mm={origin_value!r}"
        )
    if normal.shape != (3,) or not np.isfinite(normal).all():
        raise ValueError(
            f"pointer entity {entity.get('local_id')} has invalid "
            f"normal={entity.get('normal')!r}"
        )

    if entity.get("entity_type") == "construction_plane":
        expected_normals = {
            "XY": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "YZ": np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
            "XZ": np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
        }
        stable_id = str(entity.get("stable_id"))
        expected = expected_normals.get(stable_id)
        if expected is None:
            raise ValueError(f"unsupported construction plane {stable_id!r}")
        if not np.array_equal(origin, np.zeros(3, dtype=np.float64)):
            raise ValueError(
                f"construction plane {stable_id} must use exact world origin, "
                f"got {origin.tolist()}"
            )
        if not np.array_equal(normal, expected):
            raise ValueError(
                f"construction plane {stable_id} has invalid exact normal "
                f"{normal.tolist()}"
            )

    return SupportPlane.from_origin_normal(origin.tolist(), normal.tolist())


def audit_profile_pointer_alignment(
    schema: ProfileSchema,
    pointer_plane: SupportPlane,
    *,
    max_signed_offset_ticks: int = 0,
    max_parallel_error: float = 1.0e-8,
) -> dict[str, Any]:
    """Fail closed before reframing a native Profile onto a pointer plane.

    Projection is allowed to change the in-plane coordinate origin and basis;
    it is not allowed to silently translate a Profile in the plane-normal
    direction.  Such a translation can turn a valid Join into two nearly
    touching solids while leaving volume and point metrics almost unchanged.

    CAD lengths are authoritative only after the repository-wide 0.001 mm
    integer quantization contract.  The raw binary64 offset remains an audit
    diagnostic, but admission is decided by its canonical signed tick.  This
    accepts numerical residue that rounds to zero without introducing a second
    floating-point tolerance beside the CAD-kernel length grid.
    """

    if (
        isinstance(max_signed_offset_ticks, bool)
        or not isinstance(max_signed_offset_ticks, int)
        or max_signed_offset_ticks < 0
    ):
        raise ValueError("max_signed_offset_ticks must be a nonnegative integer")

    reports: list[dict[str, float | int]] = []
    for profile_index, profile in enumerate(schema.profiles):
        native = profile.plane
        normal_dot = float(sum(
            left * right for left, right in zip(native.normal, pointer_plane.normal)
        ))
        parallel_error = 1.0 - abs(normal_dot)
        origin_delta = tuple(
            left - right for left, right in zip(native.origin, pointer_plane.origin)
        )
        signed_offset_mm = float(sum(
            value * normal
            for value, normal in zip(origin_delta, pointer_plane.normal)
        ))
        signed_offset_ticks = quantize_mm(signed_offset_mm)
        if parallel_error > max_parallel_error:
            raise ValueError(
                f"profile {profile_index} normal is not parallel to its pointer plane: "
                f"dot={normal_dot:.17g}, parallel_error={parallel_error:.9g}"
            )
        if abs(signed_offset_ticks) > max_signed_offset_ticks:
            raise ValueError(
                f"profile {profile_index} is offset from its pointer plane: "
                f"signed_offset_mm={signed_offset_mm:.17g}, "
                f"signed_offset_ticks={signed_offset_ticks}, "
                f"limit_ticks={max_signed_offset_ticks}"
            )
        reports.append({
            "profile_index": profile_index,
            "normal_dot": normal_dot,
            "parallel_error": parallel_error,
            "raw_signed_offset_mm": signed_offset_mm,
            "signed_offset_mm": signed_offset_mm,
            "signed_offset_ticks": signed_offset_ticks,
            "canonical_signed_offset_mm": ticks_to_mm(signed_offset_ticks),
        })
    return {
        "max_signed_offset_mm": max(
            (abs(float(report["signed_offset_mm"])) for report in reports),
            default=0.0,
        ),
        "max_signed_offset_ticks": max(
            (abs(int(report["signed_offset_ticks"])) for report in reports),
            default=0,
        ),
        "max_canonical_signed_offset_mm": max(
            (
                abs(float(report["canonical_signed_offset_mm"]))
                for report in reports
            ),
            default=0.0,
        ),
        "allowed_signed_offset_ticks": max_signed_offset_ticks,
        "max_parallel_error": max(
            (float(report["parallel_error"]) for report in reports),
            default=0.0,
        ),
        "profiles": reports,
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
        "contract": (
            "native_profile_to_authoritative_pointer_plane_cad_length_ticks_v2"
        ),
    }


def support_face_pointer(
    entities: list[dict[str, Any]],
    *,
    origin: np.ndarray,
    axis: np.ndarray,
    prefer_construction_plane: bool = False,
    candidate_mask: np.ndarray | None = None,
) -> tuple[int, float, float]:
    """Choose the planar entity that best matches the GT sketch plane.

    Zero-to-CAD's strict adapter preserves an explicit XY/XZ/YZ workplane.
    For those rows the matching construction plane is the authoritative
    pointer target, while coplanar BRep faces remain equivalent positives.
    Fusion rows have no such datum-plane provenance and retain the original
    all-planar geometric ranking.
    """

    if not entities:
        raise ValueError("Cannot derive a support-face pointer from an empty entity table")
    axis = np.asarray(axis, dtype=np.float32)
    axis /= max(float(np.linalg.norm(axis)), 1.0e-8)
    origin = np.asarray(origin, dtype=np.float32)
    scores = []
    for entity in entities:
        selectable = (
            entity.get("entity_type") == "construction_plane"
            or int(entity.get("surface_type_id", -1)) == 0
        )
        if not selectable:
            scores.append(float("inf"))
            continue
        centroid = np.asarray(entity["centroid_normalized"], dtype=np.float32)
        normal = np.asarray(entity["normal"], dtype=np.float32)
        plane_distance = abs(float(np.dot(origin - centroid, normal)))
        normal_error = 1.0 - abs(float(np.dot(axis, normal)))
        scores.append(plane_distance + 0.25 * normal_error)
    candidate_indices = [
        index
        for index, entity in enumerate(entities)
        if (
            not prefer_construction_plane
            or entity.get("entity_type") == "construction_plane"
        )
        and (
            candidate_mask is None
            or (
                int(entity["local_id"]) < len(candidate_mask)
                and bool(candidate_mask[int(entity["local_id"])])
            )
        )
        and math.isfinite(scores[index])
    ]
    if not candidate_indices:
        kind = "construction plane" if prefer_construction_plane else "planar entity"
        raise ValueError(f"Current BRep has no selectable {kind}")
    order = sorted(candidate_indices, key=lambda index: (scores[index], index))
    best = int(order[0])
    best_score = float(scores[best])
    if not math.isfinite(best_score):
        raise ValueError("Current BRep has no selectable planar face or construction plane")
    margin = float(scores[int(order[1])] - best_score) if len(order) > 1 else float("inf")
    return best, best_score, margin


def zero_to_cad_has_explicit_construction_plane(row: Mapping[str, Any]) -> bool:
    """Return whether a row carries the strict Zero-to-CAD workplane contract."""

    source = str(row.get("source_dataset") or row.get("dataset") or "")
    provenance = row.get("source_provenance") or {}
    return (
        source == "zero_to_cad"
        and isinstance(provenance, Mapping)
        and provenance.get("schema") == "cad_vla_flow.zero_to_cad.profile_adapter.v1"
        and provenance.get("workplane_frame_schema")
        == "cad_vla_flow.zero_to_cad.workplane_frame.v1"
    )


def equivalent_support_pointer_mask(
    entities: list[dict[str, Any]],
    *,
    origin_mm: np.ndarray,
    axis: np.ndarray,
    max_plane_offset_mm: float,
    max_normal_error: float,
) -> np.ndarray:
    """Return every selectable entity defining the same physical support plane."""

    if max_plane_offset_mm < 0.0 or max_normal_error < 0.0:
        raise ValueError("pointer equivalence tolerances must be nonnegative")
    origin_mm = np.asarray(origin_mm, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1.0e-12)
    positive = np.zeros(len(entities), dtype=np.bool_)
    for entity in entities:
        selectable = (
            entity.get("entity_type") == "construction_plane"
            or int(entity.get("surface_type_id", -1)) == 0
        )
        if not selectable:
            continue
        candidate_origin = np.asarray(
            entity["support_origin_mm"], dtype=np.float64
        )
        candidate_normal = np.asarray(entity["normal"], dtype=np.float64)
        candidate_normal /= max(float(np.linalg.norm(candidate_normal)), 1.0e-12)
        normal_error = 1.0 - abs(float(np.dot(axis, candidate_normal)))
        plane_offset = abs(
            float(np.dot(origin_mm - candidate_origin, candidate_normal))
        )
        positive[int(entity["local_id"])] = (
            normal_error <= max_normal_error
            and plane_offset <= max_plane_offset_mm
        )
    return positive


class FusionFlowMatchingDataset(Dataset):
    """Add state-flow, pointer, and typed-action targets to Fusion point delta."""

    def __init__(
        self,
        manifest: Path,
        vocab: FusionPointDeltaVocabulary,
        *,
        tokenizer: Any | None,
        num_points: int = 1024,
        max_text_tokens: int = 96,
        max_entities: int = 64,
        entity_feature_dim: int = 16,
        distance_fsq: OrderedMagnitudeFSQ | Mapping[str, Any],
        parameter_execution_contract: (
            ParameterExecutionContract | Mapping[str, Any]
        ),
        seed: int = 20260801,
        training: bool = False,
        max_rows: int | None = None,
        profile_capacity: ProfileCapacity | dict[str, int] | None = None,
        require_profile_target: bool = False,
        require_surrogate_supervision_ready: bool = True,
        max_pointer_match_score: float = 0.02,
        min_pointer_match_margin: float = 0.005,
        pointer_brep_topology_index: Path | str | None = None,
        pointer_face_samples: int = 64,
        pointer_equivalence_offset_mm: float = 0.001,
        pointer_equivalence_normal_error: float = 1.0e-6,
        require_pointer_brep_topology: bool = False,
        pointercad_brep_index: Path | str | None = None,
        pointercad_max_edges: int = 1000,
        require_pointercad_brep: bool = False,
    ) -> None:
        self.base = FusionPointDeltaDataset(
            manifest,
            vocab,
            tokenizer=tokenizer,
            num_points=num_points,
            max_text_tokens=max_text_tokens,
            seed=seed,
            training=training,
            max_rows=max_rows,
        )
        self.vocab = vocab
        self.num_points = int(num_points)
        self.max_entities = int(max_entities)
        self.entity_feature_dim = int(entity_feature_dim)
        self.seed = int(seed)
        if isinstance(distance_fsq, OrderedMagnitudeFSQ):
            self.distance_fsq = distance_fsq
        elif isinstance(distance_fsq, Mapping):
            self.distance_fsq = OrderedMagnitudeFSQ.from_dict(distance_fsq)
        else:
            raise TypeError(
                "distance_fsq must be OrderedMagnitudeFSQ, a formal contract "
                "mapping"
            )
        self.distance_fsq_contract = self.distance_fsq.to_dict()
        self.distance_fsq_sha256 = self.distance_fsq.contract_sha256
        self.parameter_codebook_size = int(self.distance_fsq.bin_count)
        if isinstance(
            parameter_execution_contract, ParameterExecutionContract
        ):
            self.parameter_execution_contract = parameter_execution_contract
        elif isinstance(parameter_execution_contract, Mapping):
            self.parameter_execution_contract = (
                ParameterExecutionContract.from_dict(
                    parameter_execution_contract
                )
            )
        else:
            raise TypeError(
                "parameter_execution_contract must be a formal contract, "
                "or its exact serialized mapping"
            )
        if (
            self.parameter_execution_contract.vocabulary_extent_types
            != tuple(vocab.extent_types)
            or self.parameter_execution_contract.vocabulary_operations
            != tuple(vocab.operations)
            or self.parameter_execution_contract.distance_codebook_size
            != self.parameter_codebook_size
        ):
            raise ValueError(
                "Parameter execution contract differs from dataset vocabulary/FSQ"
            )
        self.parameter_execution_contract_payload = (
            self.parameter_execution_contract.to_dict()
        )
        self.parameter_execution_contract_sha256 = (
            self.parameter_execution_contract.contract_sha256
        )
        (
            self.operation_executable_mask,
            self.extent_executable_mask,
            self.extent_direction_compatibility,
            self.extent_distance_valid,
        ) = self.parameter_execution_contract.tensors()
        if isinstance(profile_capacity, dict):
            self.profile_capacity = ProfileCapacity(**{
                key: int(value) for key, value in profile_capacity.items()
            })
        else:
            self.profile_capacity = profile_capacity
        if self.profile_capacity is not None:
            self.profile_capacity.validate()
        self.require_profile_target = bool(require_profile_target)
        self.require_surrogate_supervision_ready = bool(
            require_surrogate_supervision_ready
        )
        self.max_pointer_match_score = float(max_pointer_match_score)
        self.min_pointer_match_margin = float(min_pointer_match_margin)
        self.pointer_face_samples = int(pointer_face_samples)
        self.pointer_equivalence_offset_mm = float(
            pointer_equivalence_offset_mm
        )
        self.pointer_equivalence_normal_error = float(
            pointer_equivalence_normal_error
        )
        self.require_pointer_brep_topology = bool(
            require_pointer_brep_topology
        )
        self.pointer_topology_index_path = (
            Path(pointer_brep_topology_index).resolve()
            if pointer_brep_topology_index is not None
            else None
        )
        self.pointer_topology_index: dict[str, Any] | None = None
        self._pointer_topology_cache: dict[str, dict[str, Any]] = {}
        if self.pointer_topology_index_path is not None:
            if not self.pointer_topology_index_path.is_file():
                raise FileNotFoundError(
                    "pointer BRep topology index is missing: "
                    f"{self.pointer_topology_index_path}"
                )
            self.pointer_topology_index = load_pointer_brep_topology_index(
                self.pointer_topology_index_path
            )
        elif self.require_pointer_brep_topology:
            raise ValueError(
                "R5 pointer training requires data.pointer_brep_topology_index"
            )
        self.require_pointercad_brep = bool(require_pointercad_brep)
        self.pointercad_max_edges = int(pointercad_max_edges)
        self.pointercad_index_path = (
            Path(pointercad_brep_index).resolve()
            if pointercad_brep_index is not None
            else None
        )
        self.pointercad_index: dict[str, Any] | None = None
        if self.pointercad_index_path is not None:
            if not self.pointercad_index_path.is_file():
                raise FileNotFoundError(
                    "Pointer-CAD BRep index is missing: "
                    f"{self.pointercad_index_path}"
                )
            self.pointercad_index = load_pointercad_brep_index(
                self.pointercad_index_path
            )
        elif self.require_pointercad_brep:
            raise ValueError(
                "faithful Pointer-CAD requires data.pointercad_brep_index"
            )
        if self.pointercad_max_edges <= 0:
            raise ValueError("pointercad_max_edges must be positive")
        if not math.isfinite(self.max_pointer_match_score) or self.max_pointer_match_score < 0.0:
            raise ValueError("max_pointer_match_score must be finite and non-negative")
        if not math.isfinite(self.min_pointer_match_margin) or self.min_pointer_match_margin < 0.0:
            raise ValueError("min_pointer_match_margin must be finite and non-negative")
        if self.pointer_face_samples <= 0:
            raise ValueError("pointer_face_samples must be positive")
        if (
            not math.isfinite(self.pointer_equivalence_offset_mm)
            or self.pointer_equivalence_offset_mm < 0.0
        ):
            raise ValueError(
                "pointer_equivalence_offset_mm must be finite and nonnegative"
            )
        if (
            not math.isfinite(self.pointer_equivalence_normal_error)
            or self.pointer_equivalence_normal_error < 0.0
        ):
            raise ValueError(
                "pointer_equivalence_normal_error must be finite and nonnegative"
            )
        if self.require_profile_target and self.profile_capacity is None:
            raise ValueError("require_profile_target needs an explicit ProfileCapacity")

    def _pointer_topology(self, sample_id: str) -> dict[str, Any]:
        cached = self._pointer_topology_cache.get(sample_id)
        if cached is not None:
            return cached
        if self.pointer_topology_index is None:
            return {
                "schema": POINTER_BREP_TOPOLOGY_SCHEMA,
                "sample_id": sample_id,
                "face_count": 0,
                "face_adjacency": [],
            }
        entries = self.pointer_topology_index["entries"]
        entry = entries.get(sample_id)
        if not isinstance(entry, Mapping):
            raise KeyError(
                f"{sample_id}: no entry in pointer BRep topology index"
            )
        raw_path = Path(str(entry.get("path") or ""))
        if not raw_path.is_absolute():
            if self.pointer_topology_index_path is None:
                raise AssertionError("topology index path is unavailable")
            raw_path = self.pointer_topology_index_path.parent / raw_path
        path = raw_path.resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"{sample_id}: pointer BRep topology asset is missing: {path}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if str(payload.get("sample_id") or "") != sample_id:
            raise ValueError(
                f"{sample_id}: pointer BRep topology sample mismatch"
            )
        self._pointer_topology_cache[sample_id] = payload
        return payload

    def _pointercad_asset_path(self, sample_id: str) -> Path:
        if self.pointercad_index is None or self.pointercad_index_path is None:
            raise ValueError("Pointer-CAD BRep cache is not configured")
        entry = self.pointercad_index["entries"].get(sample_id)
        if not isinstance(entry, Mapping):
            raise KeyError(f"{sample_id}: no entry in Pointer-CAD BRep index")
        path = Path(str(entry.get("path") or ""))
        if not path.is_absolute():
            path = self.pointercad_index_path.parent / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"{sample_id}: Pointer-CAD BRep asset is missing: {path}"
            )
        return path

    def _encode_causal_action_contract(
        self,
        *,
        item: Mapping[str, Any],
        pointer_target: int,
        extent_type: str,
        signed_distance_mm: float,
        signed_distance_valid: bool,
        scale: float,
        sample_id: str,
    ) -> dict[str, Any]:
        """Create the one authoritative V2 action and distance target.

        This method must be called only after Profile/pointer reframing has
        resolved the sign of ``signed_distance_mm``.  It intentionally emits
        both the categorical ordered bin and the exact within-bin residual;
        neither is reconstructed from the other by a learned tokenizer.
        """

        operation = int(torch.as_tensor(item["operation_target"]).item())
        operation_name = self.vocab.operations[operation]
        contract_operation = (
            self.parameter_execution_contract.assert_executable_operation(
                operation_name
            )
        )
        if operation != contract_operation:
            raise ValueError(
                f"{sample_id}: operation target id {operation} disagrees with "
                f"execution-contract id {contract_operation}"
            )
        extent = int(torch.as_tensor(item["extent_target"]).item())
        contract_extent = self.parameter_execution_contract.assert_executable_gt(
            extent_type
        )
        if extent != contract_extent:
            raise ValueError(
                f"{sample_id}: extent target id {extent} disagrees with "
                f"execution-contract id {contract_extent}"
            )
        rule = extent_rule(extent_type)
        if rule.magnitude_count > 1:
            raise ValueError(
                f"{sample_id}: {rule.kind.value} has {rule.magnitude_count} "
                "magnitudes but the current causal action contract has one "
                "ordered magnitude slot"
            )
        if rule.requires_magnitude and not signed_distance_valid:
            raise ValueError(
                f"{sample_id}: {rule.kind.value} requires signed distance GT"
            )
        if not rule.requires_magnitude and signed_distance_valid:
            raise ValueError(
                f"{sample_id}: {rule.kind.value} forbids a distance target"
            )

        if rule.requires_magnitude:
            value_for_contract = float(signed_distance_mm)
            if rule.kind is not ExtentKind.ONE_SIDE:
                value_for_contract = abs(value_for_contract)
            encoded = self.distance_fsq.encode_gt(
                value_for_contract,
                scale_mm=float(scale),
                extent_type=rule.kind,
            )
            magnitude = encoded.magnitudes[0]
            direction = encoded.direction
            distance_code = int(magnitude.code)
            distance_valid = True
            sign = -1.0 if direction is Direction.MINUS else 1.0
            anchor_normalized = sign * float(magnitude.bin.center_ratio)
            lower_normalized = float(magnitude.bin.lower_ratio)
            upper_normalized = float(magnitude.bin.upper_ratio)
            residual_unit = float(magnitude.unit_residual)
            residual_latent = float(magnitude.atanh_latent)
            signed_target = value_for_contract / float(scale)
        else:
            encoded = self.distance_fsq.encode_gt(
                None,
                scale_mm=float(scale),
                extent_type=rule.kind,
            )
            direction = encoded.direction
            # The code value is a masked padding value, not a physical bin.
            distance_code = 0
            distance_valid = False
            anchor_normalized = 0.0
            lower_normalized = 0.0
            upper_normalized = 0.0
            residual_unit = 0.0
            residual_latent = 0.0
            signed_target = 0.0

        skeleton_slots = torch.tensor(
            [operation, int(pointer_target)], dtype=torch.long
        )
        parameter_slots = torch.tensor(
            [extent, int(direction), distance_code], dtype=torch.long
        )
        action_slots = torch.cat((skeleton_slots, parameter_slots), dim=0)
        if action_slots.numel() != len(ACTION_SLOT_NAMES):
            raise AssertionError("causal action slot assembly differs from its schema")
        skeleton_valid = torch.ones(
            len(ACTION_SKELETON_SLOT_NAMES), dtype=torch.bool
        )
        parameter_valid = torch.tensor(
            [True, True, distance_valid], dtype=torch.bool
        )
        action_valid = torch.cat((skeleton_valid, parameter_valid), dim=0)

        return {
            "action_contract_schema": ACTION_CONTRACT_SCHEMA,
            "action_slot_names": ACTION_SLOT_NAMES,
            "skeleton_slot_names": ACTION_SKELETON_SLOT_NAMES,
            "parameter_slot_names": PARAMETER_SCHEMA_SLOT_NAMES,
            "skeleton_slots": skeleton_slots,
            "skeleton_slot_valid": skeleton_valid,
            "parameter_slots": parameter_slots,
            "parameter_slot_valid": parameter_valid,
            "action_slots": action_slots,
            "action_slot_valid": action_valid,
            "direction_target": torch.tensor(int(direction), dtype=torch.long),
            "distance_code_target": torch.tensor(distance_code, dtype=torch.long),
            "distance_fsq_code_target": torch.tensor(
                distance_code, dtype=torch.long
            ),
            "distance_anchor_normalized": torch.tensor(
                anchor_normalized, dtype=torch.float32
            ),
            "distance_lower_magnitude_normalized": torch.tensor(
                lower_normalized, dtype=torch.float32
            ),
            "distance_upper_magnitude_normalized": torch.tensor(
                upper_normalized, dtype=torch.float32
            ),
            "distance_residual_unit_target": torch.tensor(
                residual_unit, dtype=torch.float32
            ),
            "distance_residual_latent_target": torch.tensor(
                residual_latent, dtype=torch.float32
            ),
            "signed_distance_target": torch.tensor(
                signed_target, dtype=torch.float32
            ),
            "signed_distance_mm": torch.tensor(
                float(signed_distance_mm) if distance_valid else 0.0,
                dtype=torch.float64,
            ),
            "signed_distance_valid": torch.tensor(
                distance_valid, dtype=torch.bool
            ),
            # Keep the inherited point-delta validity alias synchronized with
            # the post-reframe formal contract.  It is not a second source of
            # truth.
            "distance_valid": torch.tensor(distance_valid, dtype=torch.bool),
            "distance_fsq_contract": copy.deepcopy(
                self.distance_fsq_contract
            ),
            "distance_fsq_sha256": self.distance_fsq_sha256,
            "parameter_execution_contract": copy.deepcopy(
                self.parameter_execution_contract_payload
            ),
            "parameter_execution_contract_sha256": (
                self.parameter_execution_contract_sha256
            ),
            "extent_executable_mask": self.extent_executable_mask.clone(),
            "operation_executable_mask": self.operation_executable_mask.clone(),
            "extent_direction_compatibility": (
                self.extent_direction_compatibility.clone()
            ),
            "extent_distance_valid": self.extent_distance_valid.clone(),
        }

    def __len__(self) -> int:
        return len(self.base)

    def set_epoch(self, epoch: int) -> None:
        self.base.set_epoch(epoch)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.base[index])
        row = self.base.rows[index]
        sample_id = str(item["sample_id"])
        center = item["normalization_center"].numpy().astype(np.float32)
        scale = float(item["normalization_scale"].item())
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"{sample_id}: normalization_scale must be positive")

        next_surface = load_surface_points(Path(row["next"]["surface_point_path"]))
        rng = np.random.default_rng(_seed(f"{sample_id}:next", self.seed))
        next_indices = _sample_indices(next_surface["points"].shape[0], self.num_points, rng)
        next_points = (next_surface["points"][next_indices] - center[None, :]) / scale
        next_normals = next_surface["normals"][next_indices]

        current_surface = load_surface_points(Path(row["current"]["surface_point_path"]))
        entity_features, entity_mask, entities = aggregate_face_entities(
            current_surface,
            center=center,
            scale=scale,
            max_entities=self.max_entities,
            feature_dim=self.entity_feature_dim,
        )
        face_local_geometry, face_local_geometry_mask = (
            build_face_local_geometry(
                current_surface,
                entities,
                center=center,
                scale=scale,
                max_entities=self.max_entities,
                samples_per_face=self.pointer_face_samples,
            )
        )
        if self.pointer_topology_index is None:
            entity_adjacency = np.zeros(
                (self.max_entities, self.max_entities), dtype=np.bool_
            )
        else:
            entity_adjacency = entity_adjacency_from_topology(
                self._pointer_topology(sample_id),
                entities,
                max_entities=self.max_entities,
            )
        pointercad_values = None
        if self.pointercad_index is not None:
            pointercad_values = pointercad_brep_tensors(
                self._pointercad_asset_path(sample_id),
                entities,
                center=center,
                scale=scale,
                max_entities=self.max_entities,
                max_edges=self.pointercad_max_edges,
            )
        elif self.require_pointercad_brep:
            raise ValueError(f"{sample_id}: Pointer-CAD BRep tensors are required")
        explicit_construction_plane = zero_to_cad_has_explicit_construction_plane(row)
        pointer_positive = equivalent_support_pointer_mask(
            entities,
            origin_mm=(
                item["origin_target"].numpy().astype(np.float64)
                * float(scale)
                + center.astype(np.float64)
            ),
            axis=item["axis_target"].numpy(),
            max_plane_offset_mm=self.pointer_equivalence_offset_mm,
            max_normal_error=self.pointer_equivalence_normal_error,
        )
        pointer_target, pointer_match_score, pointer_match_margin = support_face_pointer(
            entities,
            origin=item["origin_target"].numpy(),
            axis=item["axis_target"].numpy(),
            prefer_construction_plane=explicit_construction_plane,
            candidate_mask=pointer_positive if explicit_construction_plane else None,
        )
        if not pointer_positive[pointer_target]:
            raise ValueError(
                f"{sample_id}: deterministic pointer target is absent from "
                "the geometry-equivalent positive set"
            )
        pointer_positive_count = int(pointer_positive.sum())
        if pointer_positive_count <= 0:
            raise ValueError(f"{sample_id}: pointer positive set is empty")
        if pointer_match_score > self.max_pointer_match_score:
            raise ValueError(
                f"{sample_id}: no pointer plane satisfies the strict score threshold: "
                f"score={pointer_match_score:.9g}, max={self.max_pointer_match_score:.9g}"
            )
        if (
            pointer_positive_count == 1
            and pointer_match_margin < self.min_pointer_match_margin
        ):
            raise ValueError(
                f"{sample_id}: pointer plane is ambiguous: "
                f"margin={pointer_match_margin:.9g}, "
                f"minimum={self.min_pointer_match_margin:.9g}"
            )
        pointer_mask = np.asarray([
            entity["entity_type"] == "construction_plane" or int(entity["surface_type_id"]) == 0
            for entity in entities
        ] + [False] * (self.max_entities - len(entities)), dtype=np.bool_)
        pointer_positive_mask = np.concatenate((
            pointer_positive,
            np.zeros(
                self.max_entities - len(pointer_positive), dtype=np.bool_
            ),
        ))
        if np.any(pointer_positive_mask & ~pointer_mask):
            raise ValueError(
                f"{sample_id}: pointer positive set contains a masked candidate"
            )
        # Read the native signed value now, but do not encode it yet.  When a
        # Profile target exists its support plane can be anti-parallel to the
        # selected pointer plane, and the sign is authoritative only after the
        # Profile has been reframed below.
        target_action = row.get("target_action") or {}
        theta = target_action.get("theta") or {}
        cad_action = target_action.get("cad_action") or {}
        macro_action = row.get("macro_action") or {}
        extent_type = str(
            cad_action.get("extent_type")
            or target_action.get("extent_type")
            or macro_action.get("extent_type")
            or ""
        )
        if not extent_type:
            raise ValueError(f"{sample_id}: extent type is missing")
        signed_distance_mm_value = row.get("signed_distance_mm")
        if signed_distance_mm_value is None and theta.get("distance_one") is not None:
            signed_distance_mm_value = float(theta["distance_one"]) * 10.0
        signed_distance_valid = signed_distance_mm_value is not None
        raw_signed_distance_mm = float(signed_distance_mm_value or 0.0)
        if not math.isfinite(raw_signed_distance_mm):
            raise ValueError(f"{sample_id}: signed extrusion distance is non-finite")
        signed_distance_mm = ticks_to_mm(quantize_mm(raw_signed_distance_mm))

        item.update({
            "schema": FLOW_SMOKE_SCHEMA,
            "cad_length_quantization": copy.deepcopy(
                CAD_LENGTH_QUANTIZATION_CONTRACT
            ),
            "cad_length_quantization_sha256": (
                CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
            ),
            "next_points": torch.from_numpy(next_points.astype(np.float32)),
            "next_normals": torch.from_numpy(next_normals.astype(np.float32)),
            "next_surface_type_ids": torch.from_numpy(
                next_surface["surface_type_ids"][next_indices].astype(np.int64)
            ),
            "entity_features": torch.from_numpy(entity_features),
            "entity_mask": torch.from_numpy(entity_mask),
            "face_local_geometry": torch.from_numpy(face_local_geometry),
            "face_local_geometry_mask": torch.from_numpy(
                face_local_geometry_mask
            ),
            "entity_adjacency": torch.from_numpy(entity_adjacency),
            "pointer_mask": torch.from_numpy(pointer_mask),
            "pointer_positive_mask": torch.from_numpy(
                pointer_positive_mask
            ),
            "pointer_positive_count": torch.tensor(
                pointer_positive_count, dtype=torch.long
            ),
            "pointer_target": torch.tensor(pointer_target, dtype=torch.long),
            "pointer_match_score": torch.tensor(pointer_match_score, dtype=torch.float32),
            "pointer_match_margin": torch.tensor(pointer_match_margin, dtype=torch.float32),
            "pointer_target_provenance": (
                "zero_to_cad_explicit_construction_plane"
                if explicit_construction_plane
                else "geometric_planar_entity_ranking"
            ),
            "entities": entities,
            "next_surface_path": str(row["next"]["surface_point_path"]),
            "next_step_path": str(row["next"]["step_path"]),
        })
        if pointercad_values is not None:
            (
                pointercad_face_grids,
                pointercad_face_mask,
                pointercad_edge_grids,
                pointercad_edge_faces,
                pointercad_edge_mask,
                pointercad_edge_reverse_index,
            ) = pointercad_values
            item.update({
                "pointercad_face_grids": torch.from_numpy(
                    pointercad_face_grids
                ),
                "pointercad_face_mask": torch.from_numpy(
                    pointercad_face_mask
                ),
                "pointercad_edge_grids": torch.from_numpy(
                    pointercad_edge_grids
                ),
                "pointercad_edge_faces": torch.from_numpy(
                    pointercad_edge_faces
                ),
                "pointercad_edge_mask": torch.from_numpy(
                    pointercad_edge_mask
                ),
                "pointercad_edge_reverse_index": torch.from_numpy(
                    pointercad_edge_reverse_index
                ),
            })
        profile_target_value = row.get("profile_target_path")
        if self.require_profile_target and not profile_target_value:
            raise ValueError(
                f"{sample_id}: full profile_target_path is required; the legacy 32-slot "
                "curve summary is not accepted"
            )
        if profile_target_value:
            if self.profile_capacity is None:
                raise ValueError(
                    f"{sample_id}: profile target exists but profile_capacity was not configured"
                )
            profile_target_path = Path(str(profile_target_value))
            if not profile_target_path.is_file():
                raise FileNotFoundError(
                    f"{sample_id}: full profile target is missing: {profile_target_path}"
                )
            import json

            asset = json.loads(profile_target_path.read_text(encoding="utf-8"))
            if asset.get("schema") != PROFILE_TARGET_SCHEMA:
                raise ValueError(
                    f"{sample_id}: unsupported profile target schema {asset.get('schema')!r}"
                )
            if (
                asset.get("fusion_profile_coordinate_contract")
                != FUSION_PROFILE_COORDINATE_CONTRACT
                or asset.get("fusion_profile_coordinate_contract_sha256")
                != FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
            ):
                raise ValueError(
                    f"{sample_id}: Profile target Fusion coordinate contract differs"
                )
            if (
                row.get("fusion_profile_coordinate_contract")
                != FUSION_PROFILE_COORDINATE_CONTRACT
                or row.get("fusion_profile_coordinate_contract_sha256")
                != FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
            ):
                raise ValueError(
                    f"{sample_id}: manifest Fusion coordinate contract differs"
                )
            assert_fusion_profile_specs_coordinate_binding(
                asset.get("profile_specs"),
                path=f"{sample_id}.profile_specs",
            )
            if (
                asset.get("profile_representation_contract")
                != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
                or asset.get("profile_representation_sha256")
                != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
            ):
                raise ValueError(
                    f"{sample_id}: Profile target shared-vertex contract differs"
                )
            if (
                row.get("profile_representation_contract")
                != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
                or row.get("profile_representation_sha256")
                != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
            ):
                raise ValueError(
                    f"{sample_id}: manifest shared-vertex contract differs"
                )
            validate_cad_length_quantization_binding(
                asset.get("cad_length_quantization"),
                asset.get("cad_length_quantization_sha256"),
                label=f"{sample_id} Profile target CAD length quantization",
            )
            validate_cad_length_quantization_binding(
                row.get("cad_length_quantization"),
                row.get("cad_length_quantization_sha256"),
                label=f"{sample_id} manifest CAD length quantization",
            )
            asset_replacement = asset.get("nurbs_replacement") or {}
            row_replacement = row.get("profile_curve_replacement") or {}
            if not isinstance(asset_replacement, dict) or not isinstance(
                row_replacement, dict
            ):
                raise TypeError(f"{sample_id}: replacement audit payload must be an object")
            if asset_replacement != row_replacement:
                raise ValueError(
                    f"{sample_id}: manifest/profile asset replacement audits differ"
                )
            replacement_count_value = asset_replacement.get("replacement_count", 0)
            if (
                isinstance(replacement_count_value, bool)
                or not isinstance(replacement_count_value, int)
                or replacement_count_value < 0
            ):
                raise ValueError(
                    f"{sample_id}: replacement_count must be a non-negative integer"
                )
            replacement_count = replacement_count_value
            surrogate = row.get("surrogate_supervision")
            if self.require_surrogate_supervision_ready and surrogate is not None:
                surrogate = validate_surrogate_ready_contract(
                    row,
                    asset,
                    profile_target_path,
                    sample_id=sample_id,
                )
                if (row.get("next") or {}).get("obj_path") is not None:
                    raise ValueError(
                        f"{sample_id}: surrogate next.obj_path must be null; the original "
                        "mesh is retained only under original_next"
                    )
            elif replacement_count and self.require_surrogate_supervision_ready:
                raise ValueError(
                    f"{sample_id}: replaced NURBS requires ready surrogate supervision"
                )
            profile_specs = asset.get("profile_specs") or []
            pointer_entity = entities[pointer_target]
            try:
                pointer_plane = support_plane_from_entity(pointer_entity)
            except ValueError as exc:
                raise ValueError(f"{sample_id}: {exc}") from exc
            pointer_normal = np.asarray(pointer_plane.normal, dtype=np.float64)
            original_plane = SupportPlane.from_profile_spec(profile_specs[0])
            orientation = 1.0 if float(np.dot(pointer_normal, original_plane.normal)) >= 0.0 else -1.0
            signed_asset_distance = asset.get("signed_distance_mm")
            if signed_asset_distance is None:
                raise ValueError(f"{sample_id}: profile target has no signed_distance_mm")
            if ticks_to_mm(quantize_mm(float(signed_asset_distance))) != float(
                signed_asset_distance
            ):
                raise ValueError(
                    f"{sample_id}: v5 Profile target signed_distance_mm is not "
                    "on the formal 0.001 mm grid; rebuild Profile targets"
                )
            signed_distance_mm = ticks_to_mm(quantize_mm(
                float(signed_asset_distance) * orientation
            ))
            signed_distance_valid = True
            source = {
                "transition_id": sample_id,
                "profile_target_path": str(profile_target_path),
            }
            native_schema = ProfileSchema.from_profile_specs(
                profile_specs,
                source=source,
            )
            native_grid_audit = (
                StrictProfileCompiler().diagnostics(native_schema).to_json()[
                    "cad_length_quantization"
                ]
            )
            asset_grid_audit = asset.get("cad_length_quantization_audit")
            if isinstance(asset_grid_audit, Mapping):
                def profile_ticks(audit: Mapping[str, Any]) -> dict[str, int]:
                    result: dict[str, int] = {}
                    for field in audit.get("fields") or []:
                        if not isinstance(field, Mapping):
                            continue
                        path = field.get("path")
                        quantized = field.get("quantized")
                        if (
                            isinstance(path, str)
                            and path.startswith("profile_schema.")
                            and isinstance(quantized, Mapping)
                            and isinstance(quantized.get("ticks"), int)
                            and not isinstance(quantized.get("ticks"), bool)
                        ):
                            result[path] = int(quantized["ticks"])
                    return result

                asset_profile_ticks = profile_ticks(asset_grid_audit)
                native_profile_ticks = profile_ticks(native_grid_audit)
                if not asset_profile_ticks or not native_profile_ticks:
                    raise ValueError(
                        f"{sample_id}: v5 Profile target quantization audit "
                        "contains no authoritative Profile ticks; rebuild "
                        "Profile targets"
                    )
                if asset_profile_ticks != native_profile_ticks:
                    raise ValueError(
                        f"{sample_id}: v5 Profile target tick payload differs "
                        "from its embedded quantization audit"
                    )
            elif int((native_grid_audit.get("summary") or {}).get(
                "changed_count", -1
            )) != 0:
                raise ValueError(
                    f"{sample_id}: v5 Profile target contains off-grid Profile "
                    "coordinates without an authoritative tick audit; rebuild "
                    "Profile targets with the v2 compiler"
                )
            support_alignment = audit_profile_pointer_alignment(
                native_schema,
                pointer_plane,
            )
            # The formal target grid is defined in the exact same pointer UV
            # frame used by inference.  Quantize before tensorization; the
            # compiler applies the same operation again after model decode,
            # where idempotent tick hashes are checked by the round-trip gate.
            schema = StrictProfileCompiler().validate(
                native_schema.reframe(pointer_plane)
            ).canonicalize_shared_vertices()
            profile_quantization_audit = (
                StrictProfileCompiler().diagnostics(schema).to_json()[
                    "cad_length_quantization"
                ]
            )
            # Profile geometry and every other geometric modality must share
            # the same sample scale.  Using a separate Profile-only scale
            # would make the target coordinate system unidentifiable unless
            # that scale ratio were also given to the network.  Exact CAD
            # reconstruction is instead handled by multiplying in the
            # continuous tensor's own dtype before converting to Python/OCCT.
            profile_scale = scale
            tensorized = schema.tensorize(
                self.profile_capacity,
                normalization_scale=profile_scale,
            )
            item.update({
                f"profile_{key}": value for key, value in tensorized.items()
            })
            item.update({
                "profile_target_path": str(profile_target_path),
                "profile_target_statistics": asset.get("statistics") or {},
                "profile_target_original_statistics": (
                    asset.get("original_statistics") or {}
                ),
                "profile_curve_replacement": asset_replacement,
                "surrogate_supervision": surrogate,
                "profile_schema_json": schema.to_dict(),
                "profile_pointer_plane": pointer_plane.to_dict(),
                "profile_support_alignment": support_alignment,
                "profile_cad_length_quantization_audit": (
                    profile_quantization_audit
                ),
                "profile_normalization_scale": torch.tensor(
                    profile_scale,
                    dtype=torch.float64,
                ),
                "profile_normalization_scale_policy": (
                    PROFILE_NORMALIZATION_SCALE_POLICY
                ),
            })
        # Formal action encoding is intentionally last.  In particular, the
        # sign above may have changed while reframing the Profile to the
        # pointer plane, and both the direction category and FSQ residual must
        # describe that final executable frame.
        item.update(self._encode_causal_action_contract(
            item=item,
            pointer_target=pointer_target,
            extent_type=extent_type,
            signed_distance_mm=signed_distance_mm,
            signed_distance_valid=signed_distance_valid,
            scale=scale,
            sample_id=sample_id,
        ))
        return item


def flow_matching_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty flow-matching batch")
    output: dict[str, Any] = {}
    for key in items[0]:
        values = [item[key] for item in items]
        output[key] = torch.stack(values) if isinstance(values[0], torch.Tensor) else values
    return output
