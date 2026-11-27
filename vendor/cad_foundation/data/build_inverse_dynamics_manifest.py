"""Build supervised inverse-dynamics manifests from Fusion 360 reconstruction data.

Each output row describes one real CAD transition:

    R_t + R_next (+ R_goal) -> structured CAD action labels

The first supported action family is Fusion 360 ``ExtrudeFeature``. The output
keeps the raw structured labels needed to train an inverse dynamics head and to
later render deterministic FreeCAD API calls from a predicted action object.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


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
PROFILE_BBOX_LOCAL_KEYS = [
    "u_min",
    "v_min",
    "u_max",
    "v_max",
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


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def state_sort_key(row: dict[str, Any]) -> tuple[int, int, int, str]:
    timeline = row.get("timeline")
    sequence_index = row.get("sequence_index")
    is_final = 1 if timeline is None or row.get("entity_type") == "FinalState" else 0
    timeline_key = int(timeline) if timeline is not None else 10**9
    sequence_key = int(sequence_index) if sequence_index is not None else timeline_key
    return (is_final, timeline_key, sequence_key, row["sample_id"])


def latent_path(latent_dir: Path, sample_id: str) -> str:
    return (latent_dir / f"{sample_id}.pt").as_posix()


def count_refs(value: Any) -> int:
    if isinstance(value, dict):
        return len(value)
    if isinstance(value, list):
        return len(value)
    return 0


def reference_ids(value: Any) -> list[str]:
    """Preserve source entity ids instead of reducing every relation to a count."""

    output: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, str):
            if item:
                output.append(item)
            return
        if isinstance(item, list):
            for child in item:
                visit(child)
            return
        if not isinstance(item, dict):
            return
        for key in ("id", "entity", "entity_id", "uuid", "body", "face", "edge", "profile", "sketch"):
            candidate = item.get(key)
            if isinstance(candidate, str) and candidate:
                output.append(candidate)
        if output and any(key in item for key in ("id", "entity", "entity_id", "uuid")):
            return
        for key, child in item.items():
            if isinstance(key, str) and key and key not in {
                "type", "name", "index", "value", "area", "volume", "length",
            }:
                output.append(key)
            if isinstance(child, (dict, list)):
                visit(child)

    visit(value)
    return list(dict.fromkeys(output))


def model_parameter(container: dict[str, Any] | None, key: str) -> dict[str, Any] | None:
    if not isinstance(container, dict):
        return None
    value = container.get(key)
    if not isinstance(value, dict):
        return None
    return {
        "type": value.get("type"),
        "value": value.get("value"),
        "name": value.get("name"),
        "role": value.get("role"),
    }


def parameter_value(parameter: dict[str, Any] | None) -> float | None:
    if parameter is None or parameter.get("value") is None:
        return None
    return float(parameter["value"])


def point_tuple(data: dict[str, Any] | None) -> tuple[float, float, float] | None:
    if not isinstance(data, dict):
        return None
    try:
        return (float(data["x"]), float(data["y"]), float(data["z"]))
    except (KeyError, TypeError, ValueError):
        return None


def vector_tuple(data: dict[str, Any] | None) -> tuple[float, float, float] | None:
    return point_tuple(data)


def iter_curve_points(curve: dict[str, Any]) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    for key in ("start_point", "end_point", "center_point"):
        point = point_tuple(curve.get(key))
        if point is not None:
            points.append(point)
    radius = curve.get("radius")
    center = point_tuple(curve.get("center_point"))
    if center is not None and radius is not None:
        try:
            r = abs(float(radius))
        except (TypeError, ValueError):
            r = 0.0
        cx, cy, cz = center
        points.extend(
            [
                (cx - r, cy - r, cz),
                (cx + r, cy + r, cz),
            ]
        )
    return points


def average_triplets(values: list[tuple[float, float, float]]) -> tuple[float, float, float] | None:
    if not values:
        return None
    return tuple(sum(value[index] for value in values) / len(values) for index in range(3))  # type: ignore[return-value]


def dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def sub3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def norm3(v: tuple[float, float, float]) -> float:
    return (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5


def normalize3(v: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
    if v is None:
        return None
    length = norm3(v)
    if length <= 1.0e-8:
        return None
    return (v[0] / length, v[1] / length, v[2] / length)


def point_to_local_uv(
    point: tuple[float, float, float] | None,
    origin: tuple[float, float, float] | None,
    u_dir: tuple[float, float, float] | None,
    v_dir: tuple[float, float, float] | None,
) -> tuple[float, float] | None:
    if point is None or origin is None:
        return None
    u_norm = normalize3(u_dir)
    v_norm = normalize3(v_dir)
    if u_norm is None or v_norm is None:
        return None
    delta = sub3(point, origin)
    return (dot3(delta, u_norm), dot3(delta, v_norm))


def find_profile_specs(design_data: dict[str, Any], action: dict[str, Any]) -> list[dict[str, Any]]:
    entities = design_data.get("entities") or {}
    profile_refs = set(action.get("profile_refs") or [])
    sketch_refs = action.get("sketch_refs") or []
    specs: list[dict[str, Any]] = []
    for sketch_id in sketch_refs:
        sketch = entities.get(sketch_id)
        if not isinstance(sketch, dict) or sketch.get("type") != "Sketch":
            continue
        profiles = sketch.get("profiles") or {}
        for profile_id, profile in profiles.items():
            if profile_refs and profile_id not in profile_refs:
                continue
            specs.append(
                {
                    "profile_id": profile_id,
                    "sketch_id": sketch_id,
                    "reference_plane": sketch.get("reference_plane"),
                    "transform": sketch.get("transform"),
                    "loops": profile.get("loops") or [],
                }
            )
    return specs


def make_geometry(action: dict[str, Any], design_data: dict[str, Any]) -> tuple[dict[str, float | None], dict[str, bool]]:
    specs = find_profile_specs(design_data, action)
    geometry: dict[str, float | None] = {key: None for key in GEOMETRY_KEYS}

    origins: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    u_dirs: list[tuple[float, float, float]] = []
    v_dirs: list[tuple[float, float, float]] = []
    curve_points: list[tuple[float, float, float]] = []
    curve_count = 0
    line_count = 0
    circle_count = 0
    arc_count = 0
    outer_loop_count = 0
    inner_loop_count = 0

    for spec in specs:
        reference_plane = spec.get("reference_plane") or {}
        plane = reference_plane.get("plane") or {}
        transform = spec.get("transform") or {}
        origin = point_tuple(plane.get("origin")) or point_tuple(transform.get("origin"))
        normal = vector_tuple(plane.get("normal")) or vector_tuple(transform.get("z_axis"))
        u_dir = vector_tuple(plane.get("u_direction")) or vector_tuple(transform.get("x_axis"))
        v_dir = vector_tuple(plane.get("v_direction")) or vector_tuple(transform.get("y_axis"))
        if origin is not None:
            origins.append(origin)
        if normal is not None:
            normals.append(normal)
        if u_dir is not None:
            u_dirs.append(u_dir)
        if v_dir is not None:
            v_dirs.append(v_dir)

        for loop in spec.get("loops") or []:
            if loop.get("is_outer", False):
                outer_loop_count += 1
            else:
                inner_loop_count += 1
            for curve in loop.get("profile_curves") or []:
                curve_count += 1
                curve_type = curve.get("type")
                if curve_type == "Line3D":
                    line_count += 1
                elif curve_type == "Circle3D":
                    circle_count += 1
                elif curve_type == "Arc3D":
                    arc_count += 1
                curve_points.extend(iter_curve_points(curve))

    for prefix, values in (
        ("sketch_origin", origins),
        ("sketch_normal", normals),
        ("sketch_u", u_dirs),
        ("sketch_v", v_dirs),
    ):
        averaged = average_triplets(values)
        if averaged is not None:
            geometry[f"{prefix}_x"] = averaged[0]
            geometry[f"{prefix}_y"] = averaged[1]
            geometry[f"{prefix}_z"] = averaged[2]

    if curve_points:
        mins = tuple(min(point[index] for point in curve_points) for index in range(3))
        maxs = tuple(max(point[index] for point in curve_points) for index in range(3))
        for axis, index in (("x", 0), ("y", 1), ("z", 2)):
            geometry[f"profile_bbox_min_{axis}"] = mins[index]
            geometry[f"profile_bbox_max_{axis}"] = maxs[index]
            geometry[f"profile_bbox_size_{axis}"] = maxs[index] - mins[index]

    geometry["profile_curve_count"] = float(curve_count)
    geometry["profile_line_count"] = float(line_count)
    geometry["profile_circle_count"] = float(circle_count)
    geometry["profile_arc_count"] = float(arc_count)
    geometry["profile_outer_loop_count"] = float(outer_loop_count)
    geometry["profile_inner_loop_count"] = float(inner_loop_count)
    geometry["profile_count"] = float(len(specs))
    mask = {key: geometry[key] is not None for key in GEOMETRY_KEYS}
    return geometry, mask


def make_local_geometry(
    action: dict[str, Any],
    design_data: dict[str, Any],
) -> tuple[dict[str, float | None], dict[str, bool]]:
    specs = find_profile_specs(design_data, action)
    bbox: dict[str, float | None] = {key: None for key in PROFILE_BBOX_LOCAL_KEYS}
    local_points: list[tuple[float, float]] = []
    for spec in specs:
        reference_plane = spec.get("reference_plane") or {}
        plane = reference_plane.get("plane") or {}
        transform = spec.get("transform") or {}
        origin = point_tuple(plane.get("origin")) or point_tuple(transform.get("origin"))
        u_dir = vector_tuple(plane.get("u_direction")) or vector_tuple(transform.get("x_axis"))
        v_dir = vector_tuple(plane.get("v_direction")) or vector_tuple(transform.get("y_axis"))
        for loop in spec.get("loops") or []:
            for curve in loop.get("profile_curves") or []:
                for point in iter_curve_points(curve):
                    uv = point_to_local_uv(point, origin, u_dir, v_dir)
                    if uv is not None:
                        local_points.append(uv)

    if local_points:
        us = [point[0] for point in local_points]
        vs = [point[1] for point in local_points]
        bbox["u_min"] = min(us)
        bbox["v_min"] = min(vs)
        bbox["u_max"] = max(us)
        bbox["v_max"] = max(vs)
    mask = {key: bbox[key] is not None for key in PROFILE_BBOX_LOCAL_KEYS}
    return bbox, mask


def make_profile_curve_targets(
    action: dict[str, Any],
    design_data: dict[str, Any],
) -> tuple[
    list[str],
    list[str],
    list[dict[str, float | None]],
    list[dict[str, bool]],
    list[dict[str, float | None]],
    list[dict[str, bool]],
    list[bool],
    list[int],
    list[bool],
    bool,
]:
    specs = find_profile_specs(design_data, action)
    curve_types: list[str] = []
    curve_outer: list[str] = []
    curve_params: list[dict[str, float | None]] = []
    curve_param_mask: list[dict[str, bool]] = []
    curve_params_local: list[dict[str, float | None]] = []
    curve_param_local_mask: list[dict[str, bool]] = []
    curve_valid_mask: list[bool] = []
    curve_loop_id: list[int] = []
    curve_loop_id_mask: list[bool] = []
    truncated = False
    next_loop_id = 0

    for spec in specs:
        reference_plane = spec.get("reference_plane") or {}
        plane = reference_plane.get("plane") or {}
        transform = spec.get("transform") or {}
        origin = point_tuple(plane.get("origin")) or point_tuple(transform.get("origin"))
        u_dir = vector_tuple(plane.get("u_direction")) or vector_tuple(transform.get("x_axis"))
        v_dir = vector_tuple(plane.get("v_direction")) or vector_tuple(transform.get("y_axis"))
        for loop in spec.get("loops") or []:
            loop_id = next_loop_id
            next_loop_id += 1
            outer_label = "outer" if loop.get("is_outer", False) else "inner"
            for curve in loop.get("profile_curves") or []:
                if len(curve_types) >= PROFILE_CURVE_SLOTS:
                    truncated = True
                    continue
                params: dict[str, float | None] = {key: None for key in PROFILE_CURVE_PARAM_KEYS}
                params_local: dict[str, float | None] = {key: None for key in PROFILE_CURVE_PARAM_LOCAL_KEYS}
                start = point_tuple(curve.get("start_point"))
                end = point_tuple(curve.get("end_point"))
                center = point_tuple(curve.get("center_point"))
                if start is not None:
                    params["start_x"], params["start_y"], params["start_z"] = start
                    start_uv = point_to_local_uv(start, origin, u_dir, v_dir)
                    if start_uv is not None:
                        params_local["start_u"], params_local["start_v"] = start_uv
                if end is not None:
                    params["end_x"], params["end_y"], params["end_z"] = end
                    end_uv = point_to_local_uv(end, origin, u_dir, v_dir)
                    if end_uv is not None:
                        params_local["end_u"], params_local["end_v"] = end_uv
                if center is not None:
                    params["center_x"], params["center_y"], params["center_z"] = center
                    center_uv = point_to_local_uv(center, origin, u_dir, v_dir)
                    if center_uv is not None:
                        params_local["center_u"], params_local["center_v"] = center_uv
                radius = curve.get("radius")
                if radius is not None:
                    try:
                        radius_value = float(radius)
                        params["radius"] = radius_value
                        params_local["radius"] = radius_value
                    except (TypeError, ValueError):
                        params["radius"] = None

                curve_types.append(str(curve.get("type") or "<other>"))
                curve_outer.append(outer_label)
                curve_params.append(params)
                curve_param_mask.append({key: value is not None for key, value in params.items()})
                curve_params_local.append(params_local)
                curve_param_local_mask.append({key: value is not None for key, value in params_local.items()})
                curve_valid_mask.append(True)
                curve_loop_id.append(loop_id)
                curve_loop_id_mask.append(True)

    while len(curve_types) < PROFILE_CURVE_SLOTS:
        curve_types.append("<none>")
        curve_outer.append("<none>")
        curve_params.append({key: None for key in PROFILE_CURVE_PARAM_KEYS})
        curve_param_mask.append({key: False for key in PROFILE_CURVE_PARAM_KEYS})
        curve_params_local.append({key: None for key in PROFILE_CURVE_PARAM_LOCAL_KEYS})
        curve_param_local_mask.append({key: False for key in PROFILE_CURVE_PARAM_LOCAL_KEYS})
        curve_valid_mask.append(False)
        curve_loop_id.append(0)
        curve_loop_id_mask.append(False)

    return (
        curve_types,
        curve_outer,
        curve_params,
        curve_param_mask,
        curve_params_local,
        curve_param_local_mask,
        curve_valid_mask,
        curve_loop_id,
        curve_loop_id_mask,
        truncated,
    )


def extract_profiles(entity: dict[str, Any]) -> list[dict[str, str | None]]:
    profiles = entity.get("profiles") or []
    if not isinstance(profiles, list):
        return []
    extracted: list[dict[str, str | None]] = []
    for profile in profiles:
        if isinstance(profile, dict):
            extracted.append(
                {
                    "profile": profile.get("profile"),
                    "sketch": profile.get("sketch"),
                }
            )
    return extracted


def extract_extent(entity: dict[str, Any], key: str) -> dict[str, Any] | None:
    extent = entity.get(key)
    if not isinstance(extent, dict):
        return None
    distance = model_parameter(extent, "distance")
    taper_angle = model_parameter(extent, "taper_angle")
    return {
        "type": extent.get("type"),
        "distance": distance,
        "taper_angle": taper_angle,
        "is_full_length": extent.get("is_full_length"),
    }


def extract_start_extent(entity: dict[str, Any]) -> dict[str, Any]:
    start_extent = entity.get("start_extent")
    if not isinstance(start_extent, dict):
        return {"type": None, "offset": None}
    return {
        "type": start_extent.get("type"),
        "offset": model_parameter(start_extent, "offset"),
    }


def make_action_text(action: dict[str, Any]) -> str:
    operation = action.get("operation") or "unknown operation"
    extent_type = action.get("extent_type") or "unknown extent"
    action_type = action.get("action_type") or "CAD action"
    if action_type == "ExtrudeFeature":
        return f"Apply an extrude feature with {operation} and {extent_type}."
    return f"Apply a {action_type} action with {operation}."


def build_extrude_action(event: dict[str, Any], entity: dict[str, Any]) -> dict[str, Any]:
    extent_one = extract_extent(entity, "extent_one")
    extent_two = extract_extent(entity, "extent_two")
    start_extent = extract_start_extent(entity)
    profiles = extract_profiles(entity)
    operation = entity.get("operation") or event.get("operation")
    extent_type = entity.get("extent_type")

    return {
        "schema": "fusion360.extrude.v1",
        "freecad_action_schema": "freecad.part.extrude_boolean.v1",
        "action_type": "ExtrudeFeature",
        "entity_id": event.get("entity"),
        "entity_name": entity.get("name"),
        "operation": operation,
        "extent_type": extent_type,
        "start_extent": start_extent,
        "extent_one": extent_one,
        "extent_two": extent_two,
        "profiles": profiles,
        "profile_refs": [item["profile"] for item in profiles if item.get("profile")],
        "sketch_refs": sorted({item["sketch"] for item in profiles if item.get("sketch")}),
        "reference_counts": {
            "profiles": len(profiles),
            "sketches": len({item["sketch"] for item in profiles if item.get("sketch")}),
            "faces": count_refs(entity.get("faces")),
            "bodies": count_refs(entity.get("bodies")),
            "extrude_bodies": count_refs(entity.get("extrude_bodies")),
            "extrude_faces": count_refs(entity.get("extrude_faces")),
            "extrude_side_faces": count_refs(entity.get("extrude_side_faces")),
            "extrude_end_faces": count_refs(entity.get("extrude_end_faces")),
            "extrude_start_faces": count_refs(entity.get("extrude_start_faces")),
        },
        "reference_ids": {
            "faces": reference_ids(entity.get("faces")),
            "bodies": reference_ids(entity.get("bodies")),
            "extrude_bodies": reference_ids(entity.get("extrude_bodies")),
            "extrude_faces": reference_ids(entity.get("extrude_faces")),
            "extrude_side_faces": reference_ids(entity.get("extrude_side_faces")),
            "extrude_end_faces": reference_ids(entity.get("extrude_end_faces")),
            "extrude_start_faces": reference_ids(entity.get("extrude_start_faces")),
        },
    }


def make_theta(action: dict[str, Any]) -> tuple[dict[str, float | None], dict[str, bool]]:
    extent_one = action.get("extent_one") or {}
    extent_two = action.get("extent_two") or {}
    start_extent = action.get("start_extent") or {}

    theta: dict[str, float | None] = {
        "distance_one": parameter_value(extent_one.get("distance")),
        "taper_angle_one": parameter_value(extent_one.get("taper_angle")),
        "distance_two": parameter_value(extent_two.get("distance")),
        "taper_angle_two": parameter_value(extent_two.get("taper_angle")),
        "start_offset": parameter_value(start_extent.get("offset")),
    }
    mask = {key: value is not None for key, value in theta.items()}
    return theta, mask


def selected_design_ids(state_rows: list[dict[str, Any]], max_designs: int = 0) -> set[str]:
    design_ids = sorted({row["design_id"] for row in state_rows})
    if max_designs > 0:
        design_ids = design_ids[:max_designs]
    return set(design_ids)


def load_fusion_designs(fusion_root: Path, design_ids: set[str] | None = None) -> dict[str, dict[str, Any]]:
    reconstruction_dir = fusion_root / "reconstruction"
    designs: dict[str, dict[str, Any]] = {}
    if design_ids is None:
        json_paths = sorted(reconstruction_dir.glob("*.json"))
    else:
        json_paths = [reconstruction_dir / f"{design_id}.json" for design_id in sorted(design_ids)]

    for json_path in json_paths:
        if json_path.exists():
            designs[json_path.stem] = load_json(json_path)
    return designs


def find_event_by_state(
    design_data: dict[str, Any],
    state: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    entity_id = state.get("entity_id")
    timeline = state.get("timeline")
    sequence_index = state.get("sequence_index")

    for event in design_data.get("sequence", []) or []:
        if entity_id and event.get("entity") != entity_id:
            continue
        if timeline is not None and event.get("timeline") != timeline:
            continue
        if sequence_index is not None and event.get("index") != sequence_index:
            continue
        entity = (design_data.get("entities") or {}).get(event.get("entity"))
        return event, entity if isinstance(entity, dict) else None

    return None, None


def update_summary(summary: dict[str, Counter[str]], row: dict[str, Any]) -> None:
    summary["action_type"][str(row.get("action_type"))] += 1
    summary["operation"][str(row.get("operation"))] += 1
    summary["extent_type"][str(row.get("extent_type"))] += 1
    summary["start_extent_type"][str(row.get("start_extent_type"))] += 1
    summary["extent_one_type"][str(row.get("extent_one_type"))] += 1
    summary["extent_two_type"][str(row.get("extent_two_type"))] += 1
    for key, present in (row.get("theta_mask") or {}).items():
        if present:
            summary["theta_fields"][key] += 1
    valid_geometry_fields = sum(1 for present in (row.get("geometry_mask") or {}).values() if present)
    if valid_geometry_fields:
        summary["geometry_rows"]["with_any_geometry"] += 1
        summary["geometry_fields"]["valid"] += valid_geometry_fields
    valid_local_bbox_fields = sum(1 for present in (row.get("profile_bbox_local_mask") or {}).values() if present)
    if valid_local_bbox_fields:
        summary["local_geometry_rows"]["with_any_bbox"] += 1
        summary["local_geometry_fields"]["valid_bbox"] += valid_local_bbox_fields
    valid_curve_slots = sum(1 for present in (row.get("profile_curve_valid_mask") or []) if present)
    if valid_curve_slots:
        summary["profile_curve_rows"]["with_any_curve"] += 1
        summary["profile_curve_slots"]["valid"] += valid_curve_slots
    valid_local_curve_values = sum(
        sum(1 for present in mask.values() if present)
        for mask in (row.get("profile_curve_param_local_mask") or [])
        if isinstance(mask, dict)
    )
    if valid_local_curve_values:
        summary["local_curve_fields"]["valid"] += valid_local_curve_values
    if row.get("profile_curves_truncated"):
        summary["profile_curve_slots"]["truncated_rows"] += 1


def build_inverse_rows(
    state_rows: list[dict[str, Any]],
    fusion_designs: dict[str, dict[str, Any]],
    latent_dir: Path,
    split: str,
    require_latents: bool,
    max_designs: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in state_rows:
        grouped[row["design_id"]].append(row)

    rows_out: list[dict[str, Any]] = []
    counters: dict[str, Counter[str]] = {
        "action_type": Counter(),
        "operation": Counter(),
        "extent_type": Counter(),
        "start_extent_type": Counter(),
        "extent_one_type": Counter(),
        "extent_two_type": Counter(),
        "theta_fields": Counter(),
        "geometry_rows": Counter(),
        "geometry_fields": Counter(),
        "local_geometry_rows": Counter(),
        "local_geometry_fields": Counter(),
        "profile_curve_rows": Counter(),
        "profile_curve_slots": Counter(),
        "local_curve_fields": Counter(),
        "skipped": Counter(),
    }

    for design_count, (design_id, rows) in enumerate(sorted(grouped.items()), start=1):
        if max_designs and design_count > max_designs:
            break

        design_data = fusion_designs.get(design_id)
        if design_data is None:
            counters["skipped"]["missing_design_json"] += 1
            continue

        states = sorted(rows, key=state_sort_key)
        if len(states) < 2:
            counters["skipped"]["too_few_states"] += 1
            continue

        goal_sample_id = design_id
        goal_path = latent_dir / f"{goal_sample_id}.pt"
        if require_latents and not goal_path.exists():
            counters["skipped"]["missing_goal_latent"] += 1
            continue

        for step_index, (current_state, next_state) in enumerate(zip(states[:-1], states[1:])):
            if next_state.get("entity_type") == "FinalState":
                counters["skipped"]["final_state_transition"] += 1
                continue
            if next_state.get("entity_type") != "ExtrudeFeature":
                counters["skipped"][f"unsupported_{next_state.get('entity_type')}"] += 1
                continue

            current_path = latent_dir / f"{current_state['sample_id']}.pt"
            next_path = latent_dir / f"{next_state['sample_id']}.pt"
            if require_latents and not current_path.exists():
                counters["skipped"]["missing_current_latent"] += 1
                continue
            if require_latents and not next_path.exists():
                counters["skipped"]["missing_next_latent"] += 1
                continue

            event, entity = find_event_by_state(design_data, next_state)
            if event is None or entity is None:
                counters["skipped"]["missing_event_or_entity"] += 1
                continue

            action = build_extrude_action(event, entity)
            theta, theta_mask = make_theta(action)
            geometry, geometry_mask = make_geometry(action, design_data)
            profile_bbox_local, profile_bbox_local_mask = make_local_geometry(action, design_data)
            (
                profile_curve_types,
                profile_curve_outer,
                profile_curve_params,
                profile_curve_param_mask,
                profile_curve_params_local,
                profile_curve_param_local_mask,
                profile_curve_valid_mask,
                profile_curve_loop_id,
                profile_curve_loop_id_mask,
                profile_curves_truncated,
            ) = make_profile_curve_targets(action, design_data)
            extent_one = action.get("extent_one") or {}
            extent_two = action.get("extent_two") or {}
            start_extent = action.get("start_extent") or {}

            row_out = {
                "transition_id": f"{design_id}_{step_index:04d}_{next_state['sample_id']}",
                "design_id": design_id,
                "split": split,
                "step_index": step_index,
                "state_t_sample_id": current_state["sample_id"],
                "state_next_sample_id": next_state["sample_id"],
                "goal_sample_id": goal_sample_id,
                "r_t_path": latent_path(latent_dir, current_state["sample_id"]),
                "r_next_path": latent_path(latent_dir, next_state["sample_id"]),
                "r_goal_path": latent_path(latent_dir, goal_sample_id),
                "timeline_t": current_state.get("timeline"),
                "timeline_next": next_state.get("timeline"),
                "sequence_index_next": next_state.get("sequence_index"),
                "action_type": action["action_type"],
                "operation": action.get("operation"),
                "extent_type": action.get("extent_type"),
                "start_extent_type": start_extent.get("type"),
                "extent_one_type": extent_one.get("type"),
                "extent_two_type": extent_two.get("type"),
                "distance": theta["distance_one"],
                "taper_angle": theta["taper_angle_one"],
                "distance_two": theta["distance_two"],
                "taper_angle_two": theta["taper_angle_two"],
                "start_offset": theta["start_offset"],
                "theta": theta,
                "theta_mask": theta_mask,
                "geometry": geometry,
                "geometry_mask": geometry_mask,
                "profile_bbox_local": profile_bbox_local,
                "profile_bbox_local_mask": profile_bbox_local_mask,
                "profile_curve_types": profile_curve_types,
                "profile_curve_outer": profile_curve_outer,
                "profile_curve_params": profile_curve_params,
                "profile_curve_param_mask": profile_curve_param_mask,
                "profile_curve_params_local": profile_curve_params_local,
                "profile_curve_param_local_mask": profile_curve_param_local_mask,
                "profile_curve_valid_mask": profile_curve_valid_mask,
                "profile_curve_loop_id": profile_curve_loop_id,
                "profile_curve_loop_id_mask": profile_curve_loop_id_mask,
                "profile_curves_truncated": profile_curves_truncated,
                "profile_refs": action["profile_refs"],
                "sketch_refs": action["sketch_refs"],
                "reference_counts": action["reference_counts"],
                "condition_text": make_action_text(action),
                "cad_action": action,
            }
            rows_out.append(row_out)
            update_summary(counters, row_out)

    summary = {
        "split": split,
        "rows": len(rows_out),
        **{key: dict(counter) for key, counter in counters.items()},
    }
    return rows_out, summary


def merge_summaries(train_summary: dict[str, Any], test_summary: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "train_rows": train_summary["rows"],
        "test_rows": test_summary["rows"],
    }
    keys = sorted(set(train_summary) | set(test_summary))
    for key in keys:
        if key in {"split", "rows"}:
            continue
        counter = Counter(train_summary.get(key, {}))
        counter.update(test_summary.get(key, {}))
        merged[key] = dict(counter)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion-root", type=Path, default=Path("dataset/fusion_dataset/r1.0.1"))
    parser.add_argument("--state-train", type=Path, default=Path("data/manifests/fusion360_train_states.jsonl"))
    parser.add_argument("--state-test", type=Path, default=Path("data/manifests/fusion360_test_states.jsonl"))
    parser.add_argument("--latent-dir", type=Path, default=Path("data/state_latents"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--require-latents", action="store_true")
    parser.add_argument("--max-designs", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    train_state_rows = load_jsonl(args.state_train)
    test_state_rows = load_jsonl(args.state_test)
    needed_designs = selected_design_ids(train_state_rows, args.max_designs)
    needed_designs.update(selected_design_ids(test_state_rows, args.max_designs))
    fusion_designs = load_fusion_designs(args.fusion_root, needed_designs)
    train_rows, train_summary = build_inverse_rows(
        train_state_rows,
        fusion_designs,
        args.latent_dir,
        "train",
        args.require_latents,
        args.max_designs,
    )
    test_rows, test_summary = build_inverse_rows(
        test_state_rows,
        fusion_designs,
        args.latent_dir,
        "test",
        args.require_latents,
        args.max_designs,
    )
    summary = merge_summaries(train_summary, test_summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if train_rows:
        print("example_row=" + json.dumps(train_rows[0], ensure_ascii=False))

    if args.dry_run:
        return

    write_jsonl(args.out_dir / "fusion360_train_inverse_dynamics.jsonl", train_rows)
    write_jsonl(args.out_dir / "fusion360_test_inverse_dynamics.jsonl", test_rows)
    write_json(args.out_dir / "fusion360_inverse_dynamics_summary.json", summary)
    print(f"train_inverse_dynamics={len(train_rows)}")
    print(f"test_inverse_dynamics={len(test_rows)}")


if __name__ == "__main__":
    main()
