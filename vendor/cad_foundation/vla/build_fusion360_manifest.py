"""Build typed CAD-VLA action episodes from Fusion 360 Gallery data.

One original sketch/extrude pair is represented as two policy decisions:

1. CREATE_SKETCH_PROFILE: emits support information and sketch/profile geometry
   codes.  The solid point cloud is unchanged, but the history/entity table gains
   a sketch and profiles.
2. EXTRUDE: points to the newly available profile(s), emits operation/extent
   tokens and execution-parameter geometry codes, and advances the solid state.

When a V6 typed-FSQ cache is present, its fixed code stream is split into plane,
bbox, curve, and execution groups.  Otherwise the builder falls back to stable
scalar geometry codes so the new policy can still be trained immediately.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import torch

from cad_foundation.data.build_inverse_dynamics_manifest import (
    iter_curve_points,
    point_tuple,
    vector_tuple,
)
from cad_foundation.vla.builders_common import (
    add_count,
    add_enum,
    add_geometry_code,
    add_pointer_list,
    add_quantized_numeric,
    entity_index,
    finish_sequence,
    load_jsonl_by_key,
    make_entity,
    make_sequence_prefix,
    manifest_stats,
)
from cad_foundation.vla.io import iter_jsonl, load_json, resolve_path, write_json, write_jsonl
from cad_foundation.vla.quantization import TypedScalarQuantizer, infer_geometry_group
from cad_foundation.vla.refinement import DEFAULT_REFINEMENT_LAYOUT, normalize_structured_values
from cad_foundation.vla.schema import (
    BEGIN_CURVE_TOKEN,
    BEGIN_LIST_TOKEN,
    BEGIN_LOOP_TOKEN,
    END_CURVE_TOKEN,
    END_LIST_TOKEN,
    END_LOOP_TOKEN,
    static,
)


FUSION_FSQ_LAYOUT = {
    "execution": (0, 1, "FUSION_EXECUTION"),
    "plane": (1, 3, "FUSION_PLANE"),
    "bbox": (3, 4, "FUSION_BBOX"),
    "curve": (4, 68, "FUSION_CURVE"),
}

SKETCH_BASIS_KEYS = [
    "sketch_origin_x", "sketch_origin_y", "sketch_origin_z",
    "sketch_normal_x", "sketch_normal_y", "sketch_normal_z",
    "sketch_u_x", "sketch_u_y", "sketch_u_z",
    "sketch_v_x", "sketch_v_y", "sketch_v_z",
]
PROFILE_BBOX_LOCAL_KEYS = ["u_min", "v_min", "u_max", "v_max"]
PROFILE_CURVE_PARAM_LOCAL_KEYS = [
    "start_u", "start_v", "end_u", "end_v", "center_u", "center_v", "radius",
]


def _load_fsq_cache(path_value: str | None, roots: list[Path]) -> dict[str, Any] | None:
    path = resolve_path(path_value, roots)
    if path is None or not path.exists():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    indices = payload.get("token_indices")
    mask = payload.get("token_mask")
    if indices is None or mask is None:
        return None
    return {
        "token_indices": indices.long().flatten().tolist(),
        "token_mask": mask.bool().flatten().tolist(),
        "codebook_size": int(payload.get("codebook_size", 1000)),
    }


def _event_order(design: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for ordinal, event in enumerate(design.get("sequence") or []):
        entity = event.get("entity")
        if entity:
            out[str(entity)] = int(event.get("index", ordinal))
    return out


def _profile_summary(sketch: dict[str, Any], profile_id: str, profile: dict[str, Any], event_index: int) -> list[float]:
    points: list[tuple[float, float, float]] = []
    type_counts = defaultdict(int)
    outer = inner = curve_count = 0
    for loop in profile.get("loops") or []:
        if loop.get("is_outer", False):
            outer += 1
        else:
            inner += 1
        for curve in loop.get("profile_curves") or []:
            curve_count += 1
            type_counts[str(curve.get("type") or "other")] += 1
            points.extend(iter_curve_points(curve))
    if points:
        low = [min(point[axis] for point in points) for axis in range(3)]
        high = [max(point[axis] for point in points) for axis in range(3)]
        center = [(low[axis] + high[axis]) * 0.5 for axis in range(3)]
        size = [high[axis] - low[axis] for axis in range(3)]
    else:
        center = [0.0, 0.0, 0.0]
        size = [0.0, 0.0, 0.0]
    reference_plane = sketch.get("reference_plane") or {}
    plane = reference_plane.get("plane") or {}
    transform = sketch.get("transform") or {}
    origin = point_tuple(plane.get("origin")) or point_tuple(transform.get("origin")) or (0.0, 0.0, 0.0)
    normal = vector_tuple(plane.get("normal")) or vector_tuple(transform.get("z_axis")) or (0.0, 0.0, 1.0)
    return [
        math.log1p(max(event_index, 0)),
        math.log1p(curve_count),
        math.log1p(outer),
        math.log1p(inner),
        math.log1p(type_counts.get("Line3D", 0)),
        math.log1p(type_counts.get("Circle3D", 0)),
        math.log1p(type_counts.get("Arc3D", 0)),
        *center,
        *size,
        *origin,
        *normal,
    ]


def collect_entities(design: dict[str, Any], *, before_index: int, include_entity_ids: set[str] | None = None) -> list[dict[str, Any]]:
    include_entity_ids = include_entity_ids or set()
    entities_by_id = design.get("entities") or {}
    orders = _event_order(design)
    entities: list[dict[str, Any]] = []
    for plane_name, normal in (
        ("PLANE_XY", (0.0, 0.0, 1.0)),
        ("PLANE_XZ", (0.0, 1.0, 0.0)),
        ("PLANE_YZ", (1.0, 0.0, 0.0)),
    ):
        entities.append(
            make_entity(
                local_id=len(entities),
                stable_id=plane_name,
                entity_type="construction_plane",
                source="canonical",
                numeric_features=[0.0, *normal],
            )
        )

    for stable_id, entity in entities_by_id.items():
        if not isinstance(entity, dict):
            continue
        event_index = orders.get(str(stable_id), 10**9)
        if event_index >= before_index and str(stable_id) not in include_entity_ids:
            continue
        entity_type = str(entity.get("type") or "feature").lower()
        if entity_type == "sketch":
            entities.append(
                make_entity(
                    local_id=len(entities),
                    stable_id=str(stable_id),
                    entity_type="sketch",
                    source="fusion_history",
                    numeric_features=[math.log1p(max(event_index, 0)), math.log1p(len(entity.get("profiles") or {}))],
                    metadata={"event_index": event_index},
                )
            )
            profiles = entity.get("profiles") or {}
            if isinstance(profiles, dict):
                for profile_id, profile in profiles.items():
                    if not isinstance(profile, dict):
                        continue
                    entities.append(
                        make_entity(
                            local_id=len(entities),
                            stable_id=str(profile_id),
                            entity_type="profile",
                            source="fusion_history",
                            numeric_features=_profile_summary(entity, str(profile_id), profile, event_index),
                            parent_stable_id=str(stable_id),
                            metadata={"event_index": event_index, "sketch_id": str(stable_id)},
                        )
                    )
        else:
            entities.append(
                make_entity(
                    local_id=len(entities),
                    stable_id=str(stable_id),
                    entity_type=entity_type,
                    source="fusion_history",
                    numeric_features=[math.log1p(max(event_index, 0))],
                    metadata={"event_index": event_index},
                )
            )
    return entities


def append_brep_body_entities(
    entities: list[dict[str, Any]],
    state_asset: dict[str, Any],
) -> list[dict[str, Any]]:
    """Append current-state bodies without exposing the recorded next state."""

    graph_path = state_asset.get("brep_graph_path")
    if not graph_path or not Path(graph_path).exists():
        return entities
    try:
        try:
            graph = torch.load(graph_path, map_location="cpu", weights_only=True)
        except TypeError:
            graph = torch.load(graph_path, map_location="cpu")
    except (OSError, RuntimeError, ValueError):
        return entities
    solid_features = graph.get("solid_features")
    rows: list[list[float]] = []
    if isinstance(solid_features, torch.Tensor) and solid_features.ndim == 2:
        rows = solid_features.float().tolist()
    elif int((graph.get("counts") or {}).get("solids", 0)) > 0:
        rows = [[0.0] * 16 for _ in range(int(graph["counts"]["solids"]))]
    elif isinstance(graph.get("global_features"), torch.Tensor):
        global_values = graph["global_features"].float().flatten().tolist()
        if global_values and abs(float(global_values[0])) > 1.0e-12:
            rows = [global_values]
    for solid_index, features in enumerate(rows):
        stable_id = f"brep_body:{solid_index}"
        native_handle = {
            "schema": "cad_vla.freecad_entity_handle.v1",
            "stable_id": stable_id,
            "entity_type": "body",
            "object_name": f"Body_{solid_index:04d}",
            "document_id": "CADVLA",
            "source": "brep",
            "metadata": {"solid_index": solid_index},
        }
        entities.append(
            make_entity(
                local_id=len(entities),
                stable_id=stable_id,
                entity_type="body",
                source="brep",
                numeric_features=features,
                metadata={
                    "solid_index": solid_index,
                    "native_handle": native_handle,
                },
            )
        )
    return entities


def _body_selection(operation: Any) -> str:
    return "NEW_BODY" if "newbody" in str(operation or "").lower() else "AUTO_INTERSECT"


def _extrude_direction(inverse: dict[str, Any]) -> str:
    if "symmetric" in str(inverse.get("extent_type") or "").lower():
        return "SYMMETRIC"
    if str(inverse.get("extent_two_type") or "").strip().lower() not in {"", "none"}:
        return "TWO_SIDES"
    return "POSITIVE"


def _support_reference(sketch: dict[str, Any], index: dict[str, int]) -> tuple[int | None, str]:
    reference = sketch.get("reference_plane") or {}
    candidates: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)
        elif isinstance(value, str):
            candidates.append(value)

    collect(reference)
    for candidate in candidates:
        if candidate in index:
            return index[candidate], str(reference.get("type") or "entity")
    ref_type = str(reference.get("type") or "unknown")
    upper = ref_type.upper()
    for name in ("PLANE_XY", "PLANE_XZ", "PLANE_YZ"):
        if name.split("_")[-1] in upper and name in index:
            return index[name], ref_type
    return None, ref_type


def _state_asset(state: dict[str, Any] | None, point_root: Path | None, brep_root: Path | None) -> dict[str, Any]:
    if state is None:
        return {"sample_id": None, "point_path": None, "step_path": None, "brep_graph_path": None, "obj_path": None}
    sample_id = str(state.get("sample_id"))
    point_path = state.get("point_path")
    if not point_path and point_root is not None:
        for suffix in (".npz", ".points.json", ".json", ".obj"):
            candidate = point_root / f"{sample_id}{suffix}"
            if candidate.exists():
                point_path = candidate.as_posix()
                break
    if not point_path:
        point_path = state.get("obj_path")
    brep_path = None
    if brep_root is not None:
        candidate = brep_root / f"{sample_id}.pt"
        if candidate.exists():
            brep_path = candidate.as_posix()
    return {
        "sample_id": sample_id,
        "point_path": point_path,
        "step_path": state.get("step_path"),
        "brep_graph_path": brep_path,
        "obj_path": state.get("obj_path"),
    }


def _append_fsq_group(tokens: list, cache: dict[str, Any], stream: str, field_prefix: str) -> int:
    start, stop, group = FUSION_FSQ_LAYOUT[stream]
    count = 0
    for position in range(start, min(stop, len(cache["token_indices"]))):
        if position >= len(cache["token_mask"]) or not cache["token_mask"][position]:
            continue
        add_geometry_code(
            tokens,
            group=group,
            code=int(cache["token_indices"][position]),
            field=f"{field_prefix}_{position-start}",
            raw={"fsq_position": position},
        )
        count += 1
    return count


def _append_curve_structure(tokens: list, inverse: dict[str, Any]) -> tuple[list[str], list[bool], list[int], list[str]]:
    curve_types = list(inverse.get("profile_curve_types") or [])
    curve_valid = [bool(value) for value in (inverse.get("profile_curve_valid_mask") or [])]
    loop_ids = list(inverse.get("profile_curve_loop_id") or [])
    outer = list(inverse.get("profile_curve_outer") or [])
    valid_indices = [index for index, valid in enumerate(curve_valid) if valid]
    loop_to_curves: dict[int, list[int]] = {}
    for index in valid_indices:
        loop_id = int(loop_ids[index]) if index < len(loop_ids) else 0
        loop_to_curves.setdefault(loop_id, []).append(index)
    add_count(tokens, "sketch.curve_count", len(valid_indices))
    add_count(tokens, "sketch.loops", len(loop_to_curves))
    tokens.append(static(BEGIN_LIST_TOKEN))
    for loop_id, curve_indices in loop_to_curves.items():
        tokens.append(static(BEGIN_LOOP_TOKEN))
        loop_outer = outer[curve_indices[0]] if curve_indices[0] < len(outer) else "outer"
        add_enum(tokens, "sketch.loop.id", loop_id)
        add_enum(tokens, "sketch.loop.outer", loop_outer)
        add_count(tokens, "sketch.loop.curves", len(curve_indices))
        tokens.append(static(BEGIN_LIST_TOKEN))
        for index in curve_indices:
            tokens.append(static(BEGIN_CURVE_TOKEN))
            add_enum(
                tokens,
                f"sketch.curve[{index}].type",
                curve_types[index] if index < len(curve_types) else "<none>",
            )
            add_enum(
                tokens,
                f"sketch.curve[{index}].loop_id",
                loop_ids[index] if index < len(loop_ids) else 0,
            )
            add_enum(
                tokens,
                f"sketch.curve[{index}].outer",
                outer[index] if index < len(outer) else "outer",
            )
            tokens.append(static(END_CURVE_TOKEN))
        tokens.append(static(END_LIST_TOKEN))
        tokens.append(static(END_LOOP_TOKEN))
    tokens.append(static(END_LIST_TOKEN))
    return curve_types, curve_valid, [int(value) for value in loop_ids], [str(value) for value in outer]


def _structured_refinement_target(inverse: dict[str, Any]) -> dict[str, Any]:
    layout = DEFAULT_REFINEMENT_LAYOUT
    values: list[float] = []
    mask: list[bool] = []
    geometry_payload = inverse.get("geometry") or {}
    geometry_mask = inverse.get("geometry_mask") or {}
    for key in SKETCH_BASIS_KEYS:
        values.append(float(geometry_payload.get(key) or 0.0))
        mask.append(bool(geometry_mask.get(key, False)))
    bbox = inverse.get("profile_bbox_local") or {}
    bbox_mask = inverse.get("profile_bbox_local_mask") or {}
    for key in PROFILE_BBOX_LOCAL_KEYS:
        values.append(float(bbox.get(key) or 0.0))
        mask.append(bool(bbox_mask.get(key, False)))
    curve_values = inverse.get("profile_curve_params_local") or []
    curve_masks = inverse.get("profile_curve_param_local_mask") or []
    for slot in range(layout.curve_slots):
        row = curve_values[slot] if slot < len(curve_values) else {}
        row_mask = curve_masks[slot] if slot < len(curve_masks) else {}
        for key in PROFILE_CURVE_PARAM_LOCAL_KEYS:
            values.append(float((row or {}).get(key) or 0.0))
            mask.append(bool((row_mask or {}).get(key, False)))
    normalized, scales, normalized_mask = normalize_structured_values(values, mask, layout=layout)
    return {
        "schema": "cad_vla.structured_refinement.v1",
        "kind": "sketch_profile",
        "values": normalized,
        "scales": scales,
        "mask": normalized_mask,
    }



def _design_json_path(fusion_root: Path, design_id: str) -> Path:
    candidates = [
        fusion_root / "reconstruction" / f"{design_id}.json",
        fusion_root / f"{design_id}.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]

def build_rows(
    *,
    inverse_manifest: Path,
    state_manifest: Path,
    fusion_root: Path,
    workspace_root: Path,
    point_root: Path | None,
    brep_root: Path | None,
    include_sketch_actions: bool,
    scalar_curve_limit: int,
    geometry_tokenizer: str = "fixed_scalar",
) -> list[dict[str, Any]]:
    state_by_id = load_jsonl_by_key(state_manifest, "sample_id")
    designs: dict[str, dict[str, Any]] = {}
    quantizer = TypedScalarQuantizer()
    rows_by_design: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(inverse_manifest):
        rows_by_design[str(row["design_id"])].append(row)

    rows_out: list[dict[str, Any]] = []
    geometry_tokenizer = str(geometry_tokenizer).lower()
    if geometry_tokenizer not in {"fixed_scalar", "hybrid_fsq", "full_fsq", "auto"}:
        raise ValueError(f"Unknown geometry tokenizer mode: {geometry_tokenizer}")
    for design_id, inverse_rows in sorted(rows_by_design.items()):
        design_path = _design_json_path(fusion_root, design_id)
        if not design_path.exists():
            continue
        design = designs.setdefault(design_id, load_json(design_path))
        raw_entities = design.get("entities") or {}
        event_order = _event_order(design)
        history_tokens: list[str] = []
        emitted_sketch_ids: set[str] = set()
        for inverse in sorted(inverse_rows, key=lambda item: int(item.get("sequence_index_next") or 0)):
            target_entity_id = str((inverse.get("cad_action") or {}).get("entity_id") or "")
            target_index = int(inverse.get("sequence_index_next") or event_order.get(target_entity_id, 10**9))
            current_state = state_by_id.get(str(inverse.get("state_t_sample_id")))
            next_state = state_by_id.get(str(inverse.get("state_next_sample_id")))
            goal_state = state_by_id.get(str(inverse.get("goal_sample_id")))
            cache = _load_fsq_cache(inverse.get("typed_fsq_token_path"), [workspace_root, inverse_manifest.parent])
            row_geometry_tokenizer = geometry_tokenizer
            if row_geometry_tokenizer == "auto":
                row_geometry_tokenizer = "full_fsq" if cache is not None else "fixed_scalar"
            if row_geometry_tokenizer in {"hybrid_fsq", "full_fsq"} and cache is None:
                raise ValueError(
                    f"{row_geometry_tokenizer} requested but transition {inverse.get('transition_id')} has no typed FSQ cache"
                )
            action = inverse.get("cad_action") or {}
            sketch_ids = [str(item) for item in action.get("sketch_refs") or []]
            profile_ids = [str(item) for item in action.get("profile_refs") or []]

            if include_sketch_actions and sketch_ids and sketch_ids[0] not in emitted_sketch_ids:
                target_sketch_id = sketch_ids[0]
                target_sketch = raw_entities.get(target_sketch_id) or {}
                sketch_index = int(event_order.get(target_sketch_id, target_index))
                # The target sketch/profile must not be present in the pointer table
                # before the CREATE_SKETCH_PROFILE action is emitted.
                current_asset = _state_asset(current_state, point_root, brep_root)
                pre_entities = append_brep_body_entities(
                    collect_entities(design, before_index=sketch_index, include_entity_ids=set()),
                    current_asset,
                )
                pre_index = entity_index(pre_entities)
                tokens = make_sequence_prefix("fusion360", "next_action", "create_sketch_profile")
                add_enum(tokens, "output_handle_policy", "REGISTER_NEW_ENTITIES")
                add_enum(tokens, "support_type", (target_sketch.get("reference_plane") or {}).get("type"))
                support_local, _ = _support_reference(target_sketch, pre_index)
                if support_local is not None:
                    add_pointer_list(tokens, role="SKETCH_SUPPORT_REF", target_local_ids=[support_local])
                add_count(tokens, "sketch.profile_count", len(profile_ids))
                curve_types, curve_valid, curve_loop_ids, curve_outer = _append_curve_structure(tokens, inverse)
                geometry_count = 0
                if row_geometry_tokenizer in {"hybrid_fsq", "full_fsq"}:
                    assert cache is not None
                    geometry_count += _append_fsq_group(tokens, cache, "plane", "sketch_plane")
                    geometry_count += _append_fsq_group(tokens, cache, "bbox", "profile_bbox")
                    geometry_count += _append_fsq_group(tokens, cache, "curve", "profile_curve")
                else:
                    for field, present in (inverse.get("geometry_mask") or {}).items():
                        value = (inverse.get("geometry") or {}).get(field)
                        if (
                            present
                            and value is not None
                            and infer_geometry_group(f"sketch.{field}", float(value)) != "INTEGER"
                        ):
                            add_quantized_numeric(
                                tokens,
                                quantizer=quantizer,
                                field=f"sketch.{field}",
                                value=float(value),
                                scale=10.0,
                            )
                            geometry_count += 1
                    for curve_index, (params, mask) in enumerate(
                        zip(
                            (inverse.get("profile_curve_params_local") or [])[:scalar_curve_limit],
                            (inverse.get("profile_curve_param_local_mask") or [])[:scalar_curve_limit],
                        )
                    ):
                        for field, present in (mask or {}).items():
                            if present and params.get(field) is not None:
                                add_quantized_numeric(
                                    tokens,
                                    quantizer=quantizer,
                                    field=f"sketch.curve[{curve_index}].{field}",
                                    value=float(params[field]),
                                    scale=10.0,
                                )
                                geometry_count += 1
                finish_sequence(tokens)
                rows_out.append(
                    {
                        "schema": "cad_vla.step.v2",
                        "dataset": "fusion360",
                        "sample_id": f"{inverse['transition_id']}::sketch",
                        "episode_id": design_id,
                        "split": inverse.get("split"),
                        "step_index": int(inverse.get("step_index", 0)) * 2,
                        "instruction": f"Reconstruct the target Fusion 360 design {design_id}.",
                        "current": current_asset,
                        "next": current_asset,
                        "goal": _state_asset(goal_state, point_root, brep_root),
                        "history_static_tokens": list(history_tokens),
                        "entities": pre_entities,
                        "target_sequence": [token.to_json() for token in tokens],
                        "target_ir": {
                            "action": "create_sketch_profile",
                            "sketch_id": target_sketch_id,
                            "profile_ids": profile_ids,
                            "curve_types": curve_types,
                            "curve_valid": curve_valid,
                            "curve_loop_ids": curve_loop_ids,
                            "curve_outer": curve_outer,
                            "profile_count": len(profile_ids),
                            "curve_count": sum(curve_valid),
                            "loop_count": len({
                                curve_loop_ids[index]
                                for index, valid in enumerate(curve_valid)
                                if valid and index < len(curve_loop_ids)
                            }),
                            "pointer_token_count": int(support_local is not None),
                            "geometry_token_count": geometry_count,
                            "native_action": {
                                "schema": "cad_vla.freecad_native_action.v1",
                                "action": "create_sketch_profile",
                                "support_policy": "EXPLICIT_OR_CANONICAL_PLANE",
                                "result_handle_policy": "REGISTER_NEW_ENTITIES",
                            },
                        },
                        "refinement_target": _structured_refinement_target(inverse),
                        "geometry_group_specs": quantizer.metadata(),
                        "geometry_tokenizer": {
                            "mode": row_geometry_tokenizer,
                            "fsq_layout": "typed_fsq_v6" if cache is not None else None,
                            "execution_representation": "fsq" if row_geometry_tokenizer == "full_fsq" else "fixed_scalar",
                        },
                    }
                )
                history_tokens.extend(["<ACTION:CREATE_SKETCH_PROFILE>", "<END_ACTION>"])
                emitted_sketch_ids.add(target_sketch_id)

            include_ids = set(sketch_ids + profile_ids)
            current_asset = _state_asset(current_state, point_root, brep_root)
            entities = append_brep_body_entities(
                collect_entities(design, before_index=target_index, include_entity_ids=include_ids),
                current_asset,
            )
            index = entity_index(entities)
            target_profile_indices = [index[item] for item in profile_ids if item in index]
            if not target_profile_indices:
                continue
            tokens = make_sequence_prefix("fusion360", "next_action", "extrude")
            add_pointer_list(tokens, role="EXTRUDE_PROFILE_REF", target_local_ids=target_profile_indices, raw=profile_ids)
            add_enum(tokens, "operation", inverse.get("operation"))
            add_enum(tokens, "body_selection", _body_selection(inverse.get("operation")))
            add_enum(tokens, "extrude_direction", _extrude_direction(inverse))
            add_enum(tokens, "result_handle_policy", "REGISTER_EXECUTOR_OUTPUT")
            add_enum(tokens, "extent_type", inverse.get("extent_type"))
            add_enum(tokens, "start_extent_type", inverse.get("start_extent_type"))
            add_enum(tokens, "extent_one_type", inverse.get("extent_one_type"))
            add_enum(tokens, "extent_two_type", inverse.get("extent_two_type"))
            geometry_count = 0
            if row_geometry_tokenizer == "full_fsq":
                assert cache is not None
                geometry_count += _append_fsq_group(tokens, cache, "execution", "extrude_execution")
            else:
                for field, present in (inverse.get("theta_mask") or {}).items():
                    value = (inverse.get("theta") or {}).get(field)
                    if present and value is not None:
                        add_quantized_numeric(
                            tokens,
                            quantizer=quantizer,
                            field=f"extrude.{field}",
                            value=float(value),
                            scale=10.0,
                        )
                        geometry_count += 1
            finish_sequence(tokens)
            rows_out.append(
                {
                    "schema": "cad_vla.step.v2",
                    "dataset": "fusion360",
                    "sample_id": f"{inverse['transition_id']}::extrude",
                    "episode_id": design_id,
                    "split": inverse.get("split"),
                    "step_index": int(inverse.get("step_index", 0)) * 2 + 1,
                    "instruction": f"Reconstruct the target Fusion 360 design {design_id}.",
                    "current": current_asset,
                    "next": _state_asset(next_state, point_root, brep_root),
                    "goal": _state_asset(goal_state, point_root, brep_root),
                    "history_static_tokens": list(history_tokens),
                    "entities": entities,
                    "target_sequence": [token.to_json() for token in tokens],
                    "target_ir": {
                        "action": "extrude",
                        "operation": inverse.get("operation"),
                        "extent_type": inverse.get("extent_type"),
                        "profile_ids": profile_ids,
                        "pointer_token_count": len(target_profile_indices),
                        "theta": inverse.get("theta"),
                        "geometry_token_count": geometry_count,
                        "native_action": {
                            "schema": "cad_vla.freecad_native_action.v1",
                            "action": "extrude",
                            "operation": inverse.get("operation"),
                            "body_selection": _body_selection(inverse.get("operation")),
                            "extrude_direction": _extrude_direction(inverse),
                                "result_handle_policy": "REGISTER_EXECUTOR_OUTPUT",
                                "recorded_effect_entity_ids": dict(
                                    ((inverse.get("cad_action") or {}).get("reference_ids") or {})
                                ),
                            },
                    },
                    "geometry_group_specs": quantizer.metadata(),
                    "geometry_tokenizer": {
                        "mode": row_geometry_tokenizer,
                        "fsq_layout": "typed_fsq_v6" if cache is not None else None,
                        "execution_representation": "fixed_scalar",
                    },
                }
            )
            history_tokens.extend(
                [
                    "<ACTION:EXTRUDE>",
                    f"<ENUM:OPERATION={str(inverse.get('operation')).upper()}>",
                    "<END_ACTION>",
                ]
            )
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Fusion 360 CAD-VLA manifests.")
    parser.add_argument("--inverse-manifest", type=Path, required=True)
    parser.add_argument("--state-manifest", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--point-root", type=Path, default=None)
    parser.add_argument("--brep-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--no-sketch-actions", action="store_true")
    parser.add_argument("--scalar-curve-limit", type=int, default=16)
    parser.add_argument(
        "--max-target-tokens",
        type=int,
        default=0,
        help="Drop rows longer than this value; zero keeps every row.",
    )
    parser.add_argument(
        "--geometry-tokenizer",
        choices=("fixed_scalar", "hybrid_fsq", "full_fsq", "auto"),
        default="fixed_scalar",
        help="fixed_scalar is the baseline; hybrid_fsq uses FSQ for sketch/profile geometry only.",
    )
    args = parser.parse_args()
    rows = build_rows(
        inverse_manifest=args.inverse_manifest.resolve(),
        state_manifest=args.state_manifest.resolve(),
        fusion_root=args.fusion_root.resolve(),
        workspace_root=args.workspace_root.resolve(),
        point_root=args.point_root.resolve() if args.point_root else None,
        brep_root=args.brep_root.resolve() if args.brep_root else None,
        include_sketch_actions=not args.no_sketch_actions,
        scalar_curve_limit=max(0, args.scalar_curve_limit),
        geometry_tokenizer=args.geometry_tokenizer,
    )
    rows_before_length_filter = len(rows)
    if args.max_target_tokens > 0:
        rows = [
            row for row in rows
            if len(row.get("target_sequence") or []) <= int(args.max_target_tokens)
        ]
    count = write_jsonl(args.out.resolve(), rows)
    summary = manifest_stats(rows)
    summary["rows_before_length_filter"] = rows_before_length_filter
    summary["rows_dropped_target_too_long"] = rows_before_length_filter - len(rows)
    summary["max_target_tokens"] = int(args.max_target_tokens)
    summary["saved_manifest"] = args.out.resolve().as_posix()
    if args.summary:
        write_json(args.summary.resolve(), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if count == 0:
        raise SystemExit("No Fusion 360 CAD-VLA rows were produced")


if __name__ == "__main__":
    main()
