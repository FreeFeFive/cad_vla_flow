"""Render structured CAD actions into headless FreeCAD Python scripts."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any


SUPPORTED_PROFILE_CURVES = {"Line3D", "Circle3D", "Arc3D", "NurbsCurve3D"}


def _length_scale(value: float) -> float:
    scale = float(value)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"length_unit_scale must be finite and positive, got {value}")
    return scale


def _scale_point(value: Any, scale: float) -> Any:
    if not isinstance(value, dict):
        return value
    result = dict(value)
    for axis in ("x", "y", "z"):
        coordinate = result.get(axis)
        if isinstance(coordinate, (int, float)):
            result[axis] = float(coordinate) * scale
    return result


def scale_profile_specs_for_freecad(
    profile_specs: list[dict[str, Any]],
    length_unit_scale: float,
) -> list[dict[str, Any]]:
    """Convert dataset-space profile lengths to the STEP/FreeCAD length unit."""

    scale = _length_scale(length_unit_scale)
    profiles = copy.deepcopy(profile_specs)
    point_fields = {"start_point", "end_point", "mid_point", "center_point", "origin"}
    point_list_fields = {"control_points"}
    scalar_length_fields = {"radius", "major_radius", "minor_radius"}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in list(value.items()):
                if key in point_fields:
                    value[key] = _scale_point(child, scale)
                elif key in point_list_fields and isinstance(child, list):
                    value[key] = [_scale_point(point, scale) for point in child]
                elif key in scalar_length_fields and isinstance(child, (int, float)):
                    value[key] = float(child) * scale
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(profiles)
    return profiles


def scale_cad_action_for_freecad(
    cad_action: dict[str, Any],
    length_unit_scale: float,
) -> dict[str, Any]:
    """Scale only dimensional CAD arguments; angles and enums remain unchanged."""

    scale = _length_scale(length_unit_scale)
    action = copy.deepcopy(cad_action)
    paths = (
        ("extent_one", "distance"),
        ("extent_two", "distance"),
        ("start_extent", "offset"),
    )
    for section_name, field_name in paths:
        section = action.get(section_name)
        if not isinstance(section, dict):
            continue
        field = section.get(field_name)
        if isinstance(field, dict) and isinstance(field.get("value"), (int, float)):
            field["value"] = float(field["value"]) * scale
    return action


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _is_outer_loop_label(value: Any) -> bool:
    return str(value).strip().lower() in {"outer", "outside", "external", "true", "1"}


def profile_specs_from_action(cad_action: dict[str, Any]) -> list[dict[str, Any]]:
    """Build profile specs directly from model-predicted action curves.

    Fusion GT actions usually reference profile/sketch ids in the construction
    history. Model-only predictions do not have those ids, so this fallback
    groups predicted 3D profile curves by loop_id and lets FreeCAD try to build
    wires/faces directly from them.
    """

    profile = cad_action.get("profile") or {}
    curves = profile.get("curves") or []
    if not isinstance(curves, list) or not curves:
        return []

    grouped: dict[str, list[dict[str, Any]]] = {}
    loop_outer: dict[str, bool] = {}
    for index, curve in enumerate(curves):
        if not isinstance(curve, dict):
            continue
        curve_type = curve.get("type")
        if curve_type in {None, "<none>", "None"}:
            continue
        loop_id = curve.get("loop_id", curve.get("loop", 0))
        loop_key = str(loop_id if loop_id is not None else 0)
        grouped.setdefault(loop_key, []).append(curve)
        loop_outer[loop_key] = loop_outer.get(loop_key, False) or _is_outer_loop_label(
            curve.get("loop", curve.get("outer"))
        )

    loops: list[dict[str, Any]] = []
    for loop_key in sorted(grouped, key=lambda item: (not item.lstrip("-").isdigit(), item)):
        loops.append(
            {
                "loop_id": loop_key,
                "is_outer": loop_outer.get(loop_key, False),
                "profile_curves": grouped[loop_key],
            }
        )
    if loops and not any(loop.get("is_outer") for loop in loops):
        loops[0]["is_outer"] = True

    return [
        {
            "profile_id": "predicted_profile",
            "sketch_id": "predicted_sketch",
            "source": "predicted_action_profile",
            "reference_plane": None,
            "transform": None,
            "loops": loops,
        }
    ]


def find_profile_specs(design_data: dict[str, Any], cad_action: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve Fusion profile references into serializable profile curve specs."""

    entities = design_data.get("entities") or {}
    profile_refs = set(cad_action.get("profile_refs") or [])
    sketch_refs = cad_action.get("sketch_refs") or []
    specs: list[dict[str, Any]] = []

    seen_profiles: set[tuple[str, str]] = set()
    for sketch_id in dict.fromkeys(str(value) for value in sketch_refs if value):
        sketch = entities.get(sketch_id)
        if not isinstance(sketch, dict) or sketch.get("type") != "Sketch":
            continue
        profiles = sketch.get("profiles") or {}
        for profile_id, profile in profiles.items():
            if profile_refs and profile_id not in profile_refs:
                continue
            profile_key = (sketch_id, str(profile_id))
            if profile_key in seen_profiles:
                continue
            seen_profiles.add(profile_key)
            specs.append(
                {
                    "profile_id": profile_id,
                    "sketch_id": sketch_id,
                    "reference_plane": sketch.get("reference_plane"),
                    "transform": sketch.get("transform"),
                    "loops": profile.get("loops") or [],
                }
            )

    if specs:
        return specs
    return profile_specs_from_action(cad_action)


def unsupported_curve_types(profile_specs: list[dict[str, Any]]) -> list[str]:
    unsupported: set[str] = set()
    for profile in profile_specs:
        for loop in profile.get("loops") or []:
            for curve in loop.get("profile_curves") or []:
                curve_type = curve.get("type")
                if curve_type not in SUPPORTED_PROFILE_CURVES:
                    unsupported.add(str(curve_type))
    return sorted(unsupported)


def render_freecad_eval_script(
    *,
    current_step: Path | None,
    target_step: Path | None,
    output_step: Path,
    output_json: Path,
    output_points_json: Path | None = None,
    cad_action: dict[str, Any],
    profile_specs: list[dict[str, Any]],
    next_step: Path | None = None,
    length_unit_scale: float = 1.0,
    tessellation_tolerance: float = 0.5,
    point_sample_count: int = 1024,
    output_document: Path | None = None,
    native_action: dict[str, Any] | None = None,
    entity_registry: dict[str, Any] | None = None,
    candidate_id: str = "candidate",
) -> str:
    """Create a self-contained FreeCAD script for one action evaluation."""

    unit_scale = _length_scale(length_unit_scale)
    payload = {
        "current_step": current_step.as_posix() if current_step is not None else None,
        "target_step": target_step.as_posix() if target_step is not None else None,
        "next_step": next_step.as_posix() if next_step is not None else None,
        "output_step": output_step.as_posix(),
        "output_json": output_json.as_posix(),
        "output_points_json": output_points_json.as_posix() if output_points_json is not None else None,
        "cad_action": scale_cad_action_for_freecad(cad_action, unit_scale),
        "profile_specs": scale_profile_specs_for_freecad(profile_specs, unit_scale),
        "length_unit_scale": unit_scale,
        "tessellation_tolerance": float(tessellation_tolerance),
        "point_sample_count": int(point_sample_count),
        "output_document": output_document.as_posix() if output_document is not None else None,
        "native_action": copy.deepcopy(native_action or {}),
        "entity_registry": copy.deepcopy(entity_registry or {}),
        "candidate_id": str(candidate_id),
    }
    payload_text = json.dumps(payload, ensure_ascii=False)
    return FREECAD_SCRIPT_TEMPLATE.replace("__PAYLOAD_JSON_TEXT__", repr(payload_text))


FREECAD_SCRIPT_TEMPLATE = r'''
import json
import math
import traceback

import FreeCAD as App
import Part


PAYLOAD = json.loads(__PAYLOAD_JSON_TEXT__)


def vec(data):
    return App.Vector(float(data.get("x", 0.0)), float(data.get("y", 0.0)), float(data.get("z", 0.0)))


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def param_value(param, default=0.0):
    if isinstance(param, dict) and param.get("value") is not None:
        return safe_float(param.get("value"), default)
    return default


def normalize(v):
    if v.Length < 1.0e-12:
        return App.Vector(0, 0, 1)
    return v.normalize()


def normalized_or(v, fallback):
    if v.Length < 1.0e-12:
        return fallback
    return App.Vector(v.x, v.y, v.z).normalize()


def arc_midpoint(curve):
    if isinstance(curve.get("mid_point"), dict):
        return vec(curve["mid_point"])
    center_data = curve.get("center_point")
    start_data = curve.get("start_point")
    end_data = curve.get("end_point")
    if isinstance(center_data, dict) and isinstance(start_data, dict) and isinstance(end_data, dict):
        center = vec(center_data)
        start = vec(start_data)
        end = vec(end_data)
        start_dir = start - center
        end_dir = end - center
        radius = safe_float(curve.get("radius"), 0.0)
        if radius <= 1.0e-12:
            radius = max(start_dir.Length, end_dir.Length, 1.0e-6)
        start_unit = normalized_or(start_dir, App.Vector(1, 0, 0))
        end_unit = normalized_or(end_dir, App.Vector(0, 1, 0))
        mid_dir = start_unit + end_unit
        if mid_dir.Length < 1.0e-12:
            normal = normalized_or(vec(curve.get("normal") or {"x": 0, "y": 0, "z": 1}), App.Vector(0, 0, 1))
            mid_dir = normal.cross(start_unit)
        return center + radius * normalized_or(mid_dir, start_unit)

    center = vec(center_data or {"x": 0, "y": 0, "z": 0})
    radius = safe_float(curve.get("radius"), 0.0)
    normal = normalize(vec(curve.get("normal") or {"x": 0, "y": 0, "z": 1}))
    reference = normalize(vec(curve.get("reference_vector") or {"x": 1, "y": 0, "z": 0}))
    tangent = normalize(normal.cross(reference))
    start_angle = safe_float(curve.get("start_angle"), 0.0)
    end_angle = safe_float(curve.get("end_angle"), 0.0)
    mid_angle = start_angle + 0.5 * (end_angle - start_angle)
    direction = math.cos(mid_angle) * reference + math.sin(mid_angle) * tangent
    return center + radius * direction


def unique_knots_and_multiplicities(knots):
    unique = []
    multiplicities = []
    for value in knots:
        knot = safe_float(value)
        if unique and abs(knot - unique[-1]) <= 1.0e-12:
            multiplicities[-1] += 1
        else:
            unique.append(knot)
            multiplicities.append(1)
    return unique, multiplicities


def nurbs_edge(curve):
    poles = [vec(point) for point in curve.get("control_points") or []]
    knots = [safe_float(value) for value in curve.get("knots") or []]
    degree = int(curve.get("degree", 3))
    periodic = bool(curve.get("periodic", False))
    weights = [safe_float(value, 1.0) for value in curve.get("weights") or []]
    if len(poles) <= degree or not knots:
        raise ValueError("invalid_nurbs_data")
    unique_knots, multiplicities = unique_knots_and_multiplicities(knots)
    spline = Part.BSplineCurve()
    if bool(curve.get("rational", False)) and len(weights) == len(poles):
        spline.buildFromPolesMultsKnots(
            poles,
            multiplicities,
            unique_knots,
            periodic,
            degree,
            weights,
            True,
        )
    else:
        spline.buildFromPolesMultsKnots(
            poles,
            multiplicities,
            unique_knots,
            periodic,
            degree,
        )
    return spline.toShape()


def edge_from_curve(curve):
    curve_type = curve.get("type")
    if curve_type == "Line3D":
        return Part.makeLine(vec(curve["start_point"]), vec(curve["end_point"]))
    if curve_type == "Circle3D":
        center = vec(curve["center_point"])
        normal = normalize(vec(curve.get("normal") or {"x": 0, "y": 0, "z": 1}))
        return Part.makeCircle(safe_float(curve.get("radius"), 0.0), center, normal)
    if curve_type == "Arc3D":
        return Part.Arc(vec(curve["start_point"]), arc_midpoint(curve), vec(curve["end_point"])).toShape()
    if curve_type == "NurbsCurve3D":
        return nurbs_edge(curve)
    raise ValueError("unsupported_curve:" + str(curve_type))


def wire_from_loop(loop):
    edges = [edge_from_curve(curve) for curve in loop.get("profile_curves", [])]
    if not edges:
        raise ValueError("empty_profile_loop")
    return Part.Wire(edges)


def face_from_profile(profile):
    loops = profile.get("loops") or []
    outer = [loop for loop in loops if loop.get("is_outer", False)]
    inner = [loop for loop in loops if not loop.get("is_outer", False)]
    ordered = outer + inner if outer else loops
    wires = [wire_from_loop(loop) for loop in ordered]
    return Part.Face(wires)


def profile_normal(profile_specs, face=None):
    for profile in profile_specs:
        for loop in profile.get("loops") or []:
            for curve in loop.get("profile_curves") or []:
                normal = curve.get("normal")
                if isinstance(normal, dict):
                    return normalize(vec(normal))
    if face is not None:
        try:
            return normalize(face.normalAt(0.0, 0.0))
        except Exception:
            pass
    return App.Vector(0, 0, 1)


def clean_shape(shape):
    try:
        return shape.removeSplitter()
    except Exception:
        return shape


def shape_solids(shape):
    solids = list(getattr(shape, "Solids", []) or [])
    if not solids and str(getattr(shape, "ShapeType", "")).lower() == "solid":
        solids = [shape]
    return solids


def pack_solids(solids):
    flattened = []
    for shape in solids:
        flattened.extend(shape_solids(shape))
    if not flattened:
        raise ValueError("empty_boolean_result")
    if len(flattened) == 1:
        return clean_shape(flattened[0])
    return Part.makeCompound(flattened)


def fuse_solids(solids):
    flattened = []
    for shape in solids:
        flattened.extend(shape_solids(shape))
    if not flattened:
        raise ValueError("empty_fuse_input")
    result = flattened[0]
    for solid in flattened[1:]:
        result = clean_shape(result.fuse(solid))
    return clean_shape(result)


def extrude_tool(profile_specs, cad_action):
    extent_one = cad_action.get("extent_one") or {}
    extent_two = cad_action.get("extent_two") or {}
    start_extent = cad_action.get("start_extent") or {}
    distance_one = param_value(extent_one.get("distance"), 1.0)
    distance_two = param_value(extent_two.get("distance"), 0.0)
    taper_one = param_value(extent_one.get("taper_angle"), 0.0)
    taper_two = param_value(extent_two.get("taper_angle"), 0.0)
    start_offset = param_value(start_extent.get("offset"), 0.0)
    extent_type = canonical_operation(cad_action.get("extent_type"))
    extent_two_type = canonical_operation(cad_action.get("extent_two_type"))
    if abs(taper_one) > 1.0e-8 or abs(taper_two) > 1.0e-8:
        raise ValueError("nonzero_taper_not_supported_by_native_executor")
    solids = []
    for profile in profile_specs:
        face = face_from_profile(profile)
        normal = profile_normal([profile], face)
        if abs(start_offset) > 1.0e-12:
            face = face.copy()
            face.translate(normal * start_offset)
        if "symmetric" in extent_type:
            half_distance = 0.5 * abs(distance_one)
            symmetric_face = face.copy()
            symmetric_face.translate(normal * -half_distance)
            solids.append(symmetric_face.extrude(normal * (2.0 * half_distance)))
            continue
        solids.append(face.extrude(normal * distance_one))
        if extent_two_type not in {"", "none"} and abs(distance_two) > 1.0e-12:
            solids.append(face.extrude(normal * -abs(distance_two)))
    if not solids:
        raise ValueError("no_profile_specs")
    return fuse_solids(solids)


def canonical_operation(operation):
    return str(operation or "").strip().lower().replace("_", "")


def registry_handle(stable_id):
    handles = (PAYLOAD.get("entity_registry") or {}).get("handles") or []
    for handle in handles:
        if str(handle.get("stable_id")) == str(stable_id):
            return handle
    return None


def registry_body_handle(solid_index):
    handles = (PAYLOAD.get("entity_registry") or {}).get("handles") or []
    for handle in handles:
        if str(handle.get("entity_type", "")).lower() != "body":
            continue
        index = (handle.get("metadata") or {}).get("solid_index")
        if index is not None and int(index) == int(solid_index):
            return handle
    return None


def intersecting_base_indices(base_solids, tool_shape):
    selected = []
    for index, solid in enumerate(base_solids):
        intersects = False
        try:
            common = clean_shape(solid.common(tool_shape))
            intersects = bool(shape_solids(common)) and abs(safe_float(common.Volume)) > 1.0e-10
        except Exception:
            intersects = False
        if not intersects:
            try:
                intersects = safe_float(solid.distToShape(tool_shape)[0], 1.0) <= 1.0e-7
            except Exception:
                intersects = False
        if intersects:
            selected.append(index)
    return selected


def selected_base_indices(base_solids, tool_shape, native_action):
    selection = str(native_action.get("body_selection") or "AUTO_INTERSECT").upper()
    if selection == "NEW_BODY":
        return []
    if selection == "ALL_BODIES":
        return list(range(len(base_solids)))
    if selection == "EXPLICIT":
        selected = []
        for stable_id in native_action.get("target_body_refs") or []:
            handle = registry_handle(stable_id) or {}
            index = (handle.get("metadata") or {}).get("solid_index")
            if index is not None and 0 <= int(index) < len(base_solids):
                selected.append(int(index))
        return sorted(set(selected))
    return intersecting_base_indices(base_solids, tool_shape)


def apply_operation(base, tool, operation, native_action=None):
    native_action = native_action or {}
    operation_key = canonical_operation(operation)
    base_solids = shape_solids(base)
    tool_solids = shape_solids(tool)
    tool_shape = fuse_solids(tool_solids)
    selected = selected_base_indices(base_solids, tool_shape, native_action)
    selected_set = set(selected)
    output_solids = []
    lineage = []

    def append_with_lineage(shape, origin):
        members = shape_solids(shape)
        for member_index, member in enumerate(members):
            output_solids.append(member)
            item = dict(origin)
            item["member_index"] = member_index
            lineage.append(item)

    for index, solid in enumerate(base_solids):
        if index not in selected_set:
            append_with_lineage(solid, {"kind": "preserved", "base_index": index})
    if operation_key == "cutfeatureoperation":
        if not selected:
            raise ValueError("cut_has_no_target_body")
        for index in selected:
            append_with_lineage(
                clean_shape(base_solids[index].cut(tool_shape)),
                {"kind": "modified", "base_index": index, "operation": "cut"},
            )
        return pack_solids(output_solids), lineage
    if operation_key == "joinfeatureoperation":
        if not selected:
            raise ValueError("join_has_no_target_body")
        joined = fuse_solids([base_solids[index] for index in selected] + tool_solids)
        append_with_lineage(
            joined,
            {
                "kind": "merged",
                "base_index": selected[0],
                "consumed_base_indices": selected[1:],
                "operation": "join",
            },
        )
        return pack_solids(output_solids), lineage
    if operation_key == "intersectfeatureoperation":
        if not selected:
            raise ValueError("intersect_has_no_target_body")
        for index in selected:
            append_with_lineage(
                clean_shape(base_solids[index].common(tool_shape)),
                {"kind": "modified", "base_index": index, "operation": "intersect"},
            )
        return pack_solids(output_solids), lineage
    if operation_key == "newbodyfeatureoperation":
        for solid in tool_solids:
            append_with_lineage(solid, {"kind": "created", "operation": "new_body"})
        return pack_solids(output_solids), lineage
    raise ValueError("unsupported_operation:" + str(operation))


def solid_members_valid(shape):
    solids = shape_solids(shape)
    return bool(solids) and all(
        bool(solid.isValid()) and abs(safe_float(solid.Volume)) > 1.0e-12
        for solid in solids
    )


def bbox_tuple(shape):
    box = shape.BoundBox
    return {
        "xmin": box.XMin,
        "ymin": box.YMin,
        "zmin": box.ZMin,
        "xmax": box.XMax,
        "ymax": box.YMax,
        "zmax": box.ZMax,
        "xlen": box.XLength,
        "ylen": box.YLength,
        "zlen": box.ZLength,
    }


def bbox_error(a, b):
    keys = ["xmin", "ymin", "zmin", "xmax", "ymax", "zmax"]
    return math.sqrt(sum((a[key] - b[key]) ** 2 for key in keys))


def bbox_diag(box):
    return math.sqrt(box["xlen"] * box["xlen"] + box["ylen"] * box["ylen"] + box["zlen"] * box["zlen"])


def bbox_corners(box):
    return [
        (box[x], box[y], box[z])
        for x in ("xmin", "xmax")
        for y in ("ymin", "ymax")
        for z in ("zmin", "zmax")
    ]


def vector_tuple(v):
    return (safe_float(getattr(v, "x", 0.0)), safe_float(getattr(v, "y", 0.0)), safe_float(getattr(v, "z", 0.0)))


def shape_points(shape, box):
    tolerance = max(safe_float(PAYLOAD.get("tessellation_tolerance"), 0.5), 1.0e-6)
    max_points = max(int(PAYLOAD.get("point_sample_count") or 1024), 16)
    points = []
    try:
        vertices, _facets = shape.tessellate(tolerance)
        points = [vector_tuple(vertex) for vertex in vertices]
    except Exception:
        points = []
    if not points:
        points = bbox_corners(box)
    if len(points) > max_points:
        stride = max(1, int(math.ceil(len(points) / float(max_points))))
        points = points[::stride][:max_points]
    return points


def dist_point(a, b):
    return math.sqrt(
        (a[0] - b[0]) * (a[0] - b[0])
        + (a[1] - b[1]) * (a[1] - b[1])
        + (a[2] - b[2]) * (a[2] - b[2])
    )


def nearest_distances(source, target):
    if not source or not target:
        return []
    distances = []
    for point in source:
        nearest = None
        for other in target:
            value = dist_point(point, other)
            if nearest is None or value < nearest:
                nearest = value
        if nearest is not None:
            distances.append(nearest)
    return distances


def mean(values):
    return sum(values) / max(len(values), 1)


def point_reconstruction_metrics(result_shape, target_shape, result_bbox, target_bbox):
    result_points = shape_points(result_shape, result_bbox)
    target_points = shape_points(target_shape, target_bbox)
    pred_to_gt = nearest_distances(result_points, target_points)
    gt_to_pred = nearest_distances(target_points, result_points)
    if not pred_to_gt or not gt_to_pred:
        return {
            "point_metric_available": False,
            "point_count_pred": len(result_points),
            "point_count_gt": len(target_points),
        }
    chamfer = 0.5 * (mean(pred_to_gt) + mean(gt_to_pred))
    hausdorff = max(max(pred_to_gt), max(gt_to_pred))
    diag = max(bbox_diag(target_bbox), 1.0e-8)
    threshold_1pct = 0.01 * diag
    threshold_2pct = 0.02 * diag

    def fscore(threshold):
        precision = sum(1 for value in pred_to_gt if value <= threshold) / max(len(pred_to_gt), 1)
        recall = sum(1 for value in gt_to_pred if value <= threshold) / max(len(gt_to_pred), 1)
        return 2.0 * precision * recall / max(precision + recall, 1.0e-12)

    return {
        "point_metric_available": True,
        "point_count_pred": len(result_points),
        "point_count_gt": len(target_points),
        "point_chamfer": chamfer,
        "point_chamfer_norm": chamfer / diag,
        "point_hausdorff": hausdorff,
        "point_hausdorff_norm": hausdorff / diag,
        "point_fscore_1pct": fscore(threshold_1pct),
        "point_fscore_2pct": fscore(threshold_2pct),
        "point_threshold_1pct": threshold_1pct,
        "point_threshold_2pct": threshold_2pct,
    }


def body_summary(shape):
    bodies = list(getattr(shape, "Solids", []) or [])
    if not bodies and str(getattr(shape, "ShapeType", "")).lower() == "solid":
        bodies = [shape]
    volumes = [abs(safe_float(body.Volume)) for body in bodies]
    max_volume = max(volumes) if volumes else 0.0
    tiny = sum(
        1 for volume in volumes
        if max_volume > 0.0 and 0.0 < volume < 0.01 * max_volume
    )
    return {
        "body_count": len(bodies),
        "tiny_body_count": tiny,
        "body_volumes": volumes,
    }


def compare_to_reference(result_shape, result_bbox, reference_path, summary_prefix, point_prefix):
    reference = Part.Shape()
    reference.read(reference_path)
    reference_bbox = bbox_tuple(reference)
    volume_denom = max(abs(safe_float(reference.Volume)), 1.0e-8)
    area_denom = max(abs(safe_float(reference.Area)), 1.0e-8)
    summary = body_summary(reference)
    raw_bbox_error = bbox_error(result_bbox, reference_bbox)
    values = {
        summary_prefix + "valid": bool(reference.isValid()),
        summary_prefix + "volume": safe_float(reference.Volume),
        summary_prefix + "area": safe_float(reference.Area),
        summary_prefix + "volume_rel_error": (
            abs(safe_float(result_shape.Volume) - safe_float(reference.Volume)) / volume_denom
        ),
        summary_prefix + "area_rel_error": (
            abs(safe_float(result_shape.Area) - safe_float(reference.Area)) / area_denom
        ),
        summary_prefix + "bbox_error": raw_bbox_error,
        summary_prefix + "bbox_error_norm": raw_bbox_error / max(bbox_diag(reference_bbox), 1.0e-8),
        summary_prefix + "bbox": reference_bbox,
        summary_prefix + "body_count": summary["body_count"],
        summary_prefix + "tiny_body_count": summary["tiny_body_count"],
        summary_prefix + "body_volumes": summary["body_volumes"],
    }
    for key, value in point_reconstruction_metrics(
        result_shape, reference, result_bbox, reference_bbox
    ).items():
        values[point_prefix + key] = value
    return values


def add_string_property(obj, name, value):
    try:
        obj.addProperty("App::PropertyString", name, "CADVLA")
    except Exception:
        pass
    try:
        setattr(obj, name, str(value))
    except Exception:
        pass


def build_feature_document(
    doc,
    base_shape,
    result_shape,
    profile_specs,
    cad_action,
    native_action,
    body_lineage,
):
    """Store an inspectable FreeCAD feature tree beside the exchange STEP."""

    input_group = doc.addObject("App::DocumentObjectGroup", "InputState")
    for index, solid in enumerate(shape_solids(base_shape)):
        obj = doc.addObject("Part::Feature", "InputBody_%04d" % index)
        obj.Label = "Input body %d" % index
        obj.Shape = solid
        add_string_property(obj, "StableId", "input::body:%04d" % index)
        input_group.addObject(obj)
        try:
            obj.Visibility = False
        except Exception:
            pass

    profile_group = doc.addObject("App::DocumentObjectGroup", "Profiles")
    for index, profile in enumerate(profile_specs):
        try:
            face = face_from_profile(profile)
            profile_obj = doc.addObject("Part::Feature", "SketchProfile_%04d" % index)
            profile_obj.Label = "Sketch profile %d" % index
            profile_obj.Shape = face
            add_string_property(profile_obj, "ProfileId", profile.get("profile_id", index))
            add_string_property(profile_obj, "SketchId", profile.get("sketch_id", ""))
            profile_group.addObject(profile_obj)
            try:
                profile_obj.Visibility = False
            except Exception:
                pass
        except Exception:
            continue

    operation = canonical_operation(cad_action.get("operation"))
    feature_prefix = {
        "cutfeatureoperation": "Pocket",
        "joinfeatureoperation": "Pad",
        "newbodyfeatureoperation": "PadNewBody",
        "intersectfeatureoperation": "Intersection",
    }.get(operation, "Extrude")
    candidate = str(PAYLOAD.get("candidate_id") or "candidate")
    native_handles = []
    result_group = doc.addObject("App::DocumentObjectGroup", "GeneratedResult")
    for index, solid in enumerate(shape_solids(result_shape)):
        lineage = body_lineage[index] if index < len(body_lineage) else {"kind": "created"}
        base_index = lineage.get("base_index")
        previous_handle = registry_body_handle(base_index) if base_index is not None else None
        body_name = "%s_Body_%04d" % (feature_prefix, index)
        feature_name = "%s_%04d" % (feature_prefix, index)
        body = doc.addObject("PartDesign::Body", body_name)
        body.Label = "%s result body %d" % (feature_prefix, index)
        feature = body.newObject("PartDesign::Feature", feature_name)
        feature.Label = "%s feature %d" % (feature_prefix, index)
        feature.Shape = solid
        stable_body = (
            str(previous_handle.get("stable_id"))
            if previous_handle is not None
            else "generated::body:%s:%04d" % (candidate, index)
        )
        stable_feature = "generated::feature:%s:%04d" % (candidate, index)
        add_string_property(body, "StableId", stable_body)
        add_string_property(feature, "StableId", stable_feature)
        add_string_property(feature, "ActionType", native_action.get("action", "extrude"))
        add_string_property(feature, "Operation", cad_action.get("operation", ""))
        add_string_property(feature, "BodySelection", native_action.get("body_selection", ""))
        add_string_property(feature, "ProfileRefs", json.dumps(native_action.get("profile_refs") or []))
        add_string_property(feature, "TargetBodyRefs", json.dumps(native_action.get("target_body_refs") or []))
        add_string_property(feature, "BodyLineage", json.dumps(lineage))
        result_group.addObject(body)
        native_handles.extend([
            {
                "schema": "cad_vla.freecad_entity_handle.v1",
                "stable_id": stable_body,
                "entity_type": "body",
                "object_name": body.Name,
                "document_id": doc.Name,
                "subelement": None,
                "parent_stable_id": None,
                "source": "executor",
                "metadata": {
                    "solid_index": index,
                    "lineage": lineage,
                    "previous_object_name": previous_handle.get("object_name") if previous_handle else None,
                },
            },
            {
                "schema": "cad_vla.freecad_entity_handle.v1",
                "stable_id": stable_feature,
                "entity_type": "feature",
                "object_name": feature.Name,
                "document_id": doc.Name,
                "subelement": None,
                "parent_stable_id": stable_body,
                "source": "executor",
                "metadata": {"solid_index": index, "operation": cad_action.get("operation")},
            },
        ])
    doc.recompute()
    output_document = PAYLOAD.get("output_document")
    if output_document:
        doc.saveAs(output_document)
    return native_handles


def shape_entity_table(shape, native_handles=None):
    native_handles = native_handles or []
    body_handles = [
        handle for handle in native_handles
        if str(handle.get("entity_type", "")).lower() == "body"
    ]
    entities = []
    for index, solid in enumerate(getattr(shape, "Solids", [])):
        box = solid.BoundBox
        handle = body_handles[index] if index < len(body_handles) else None
        stable_id = handle.get("stable_id") if handle else "body:%d" % index
        entities.append({
            "stable_id": stable_id,
            "entity_type": "body",
            "source": "brep",
            "numeric_features": [
                safe_float(solid.Volume), safe_float(solid.Area),
                box.XLength, box.YLength, box.ZLength,
            ] + [0.0] * 27,
            "metadata": {"native_handle": handle} if handle else {},
        })
    for index, face in enumerate(getattr(shape, "Faces", [])):
        center = face.CenterOfMass
        box = face.BoundBox
        entities.append({
            "stable_id": "face:%d" % index,
            "entity_type": "face",
            "source": "brep",
            "numeric_features": [
                safe_float(face.Area), center.x, center.y, center.z,
                box.XLength, box.YLength, box.ZLength,
            ] + [0.0] * 25,
        })
    for index, edge in enumerate(getattr(shape, "Edges", [])):
        center = edge.CenterOfMass
        box = edge.BoundBox
        entities.append({
            "stable_id": "edge:%d" % index,
            "entity_type": "edge",
            "source": "brep",
            "numeric_features": [
                safe_float(edge.Length), center.x, center.y, center.z,
                box.XLength, box.YLength, box.ZLength,
            ] + [0.0] * 25,
        })
    for local_id, entity in enumerate(entities):
        entity["local_id"] = local_id
    return entities


def write_result(result):
    with open(PAYLOAD["output_json"], "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


try:
    doc = App.newDocument("KernelEval")
    base = Part.Shape()
    if PAYLOAD.get("current_step"):
        base.read(PAYLOAD["current_step"])
    base_summary = body_summary(base)

    tool = extrude_tool(PAYLOAD["profile_specs"], PAYLOAD["cad_action"])
    result_shape, body_lineage = apply_operation(
        base,
        tool,
        PAYLOAD["cad_action"].get("operation"),
        PAYLOAD.get("native_action") or {},
    )
    native_handles = build_feature_document(
        doc,
        base,
        result_shape,
        PAYLOAD["profile_specs"],
        PAYLOAD["cad_action"],
        PAYLOAD.get("native_action") or {},
        body_lineage,
    )
    result_shape.exportStep(PAYLOAD["output_step"])

    result_bbox = bbox_tuple(result_shape)
    result_summary = body_summary(result_shape)
    container_valid = bool(result_shape.isValid())
    members_valid = solid_members_valid(result_shape)
    metrics = {
        "executed": True,
        "solid_valid": members_valid,
        "container_valid": container_valid,
        "solid_members_valid": members_valid,
        "operation": PAYLOAD["cad_action"].get("operation"),
        "volume": safe_float(result_shape.Volume),
        "area": safe_float(result_shape.Area),
        "bbox": result_bbox,
        "output_step": PAYLOAD["output_step"],
        "entities": shape_entity_table(result_shape, native_handles),
        "native_handles": native_handles,
        "output_document": PAYLOAD.get("output_document"),
        "native_action": PAYLOAD.get("native_action") or {},
        "body_lineage": body_lineage,
        "execution_mode": "freecad_partdesign_feature_tree",
        "result_body_count": result_summary["body_count"],
        "result_tiny_body_count": result_summary["tiny_body_count"],
        "result_body_volumes": result_summary["body_volumes"],
        "current_body_count": base_summary["body_count"],
        "current_tiny_body_count": base_summary["tiny_body_count"],
        "current_body_volumes": base_summary["body_volumes"],
        "length_unit_scale": safe_float(PAYLOAD.get("length_unit_scale"), 1.0),
    }

    points_path = PAYLOAD.get("output_points_json")
    if points_path:
        with open(points_path, "w", encoding="utf-8") as points_file:
            json.dump({"points": shape_points(result_shape, result_bbox)}, points_file)
            points_file.write("\n")

    target_path = PAYLOAD.get("target_step")
    if target_path:
        target_metrics = compare_to_reference(
            result_shape,
            result_bbox,
            target_path,
            "target_",
            "",
        )
        metrics.update(target_metrics)
        # Preserve the original metric names used by candidate scoring and
        # existing analysis scripts. The explicit target_* names make the
        # final-goal and next-state references unambiguous in new outputs.
        metrics["volume_rel_error"] = target_metrics["target_volume_rel_error"]
        metrics["area_rel_error"] = target_metrics["target_area_rel_error"]
        metrics["bbox_error"] = target_metrics["target_bbox_error"]

    next_path = PAYLOAD.get("next_step")
    if next_path:
        metrics.update(
            compare_to_reference(
                result_shape,
                result_bbox,
                next_path,
                "next_",
                "next_",
            )
        )

    write_result(metrics)
except Exception as exc:
    write_result(
        {
            "executed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    )
    raise
finally:
    try:
        App.closeDocument("KernelEval")
    except Exception:
        pass
'''
