"""Render structured CAD actions into headless FreeCAD Python scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SUPPORTED_PROFILE_CURVES = {"Line3D", "Circle3D", "Arc3D"}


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
    current_step: Path,
    target_step: Path | None,
    output_step: Path,
    output_json: Path,
    cad_action: dict[str, Any],
    profile_specs: list[dict[str, Any]],
    tessellation_tolerance: float = 0.5,
    point_sample_count: int = 1024,
) -> str:
    """Create a self-contained FreeCAD script for one action evaluation."""

    payload = {
        "current_step": current_step.as_posix(),
        "target_step": target_step.as_posix() if target_step is not None else None,
        "output_step": output_step.as_posix(),
        "output_json": output_json.as_posix(),
        "cad_action": cad_action,
        "profile_specs": profile_specs,
        "tessellation_tolerance": float(tessellation_tolerance),
        "point_sample_count": int(point_sample_count),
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


def profile_normal(profile_specs):
    for profile in profile_specs:
        for loop in profile.get("loops") or []:
            for curve in loop.get("profile_curves") or []:
                normal = curve.get("normal")
                if isinstance(normal, dict):
                    return normalize(vec(normal))
    return App.Vector(0, 0, 1)


def extrude_tool(profile_specs, cad_action):
    extent_one = cad_action.get("extent_one") or {}
    distance = param_value(extent_one.get("distance"), 1.0)
    normal = profile_normal(profile_specs)
    direction = normal * distance
    solids = []
    for profile in profile_specs:
        face = face_from_profile(profile)
        solids.append(face.extrude(direction))
    if not solids:
        raise ValueError("no_profile_specs")
    if len(solids) == 1:
        return solids[0]
    result = solids[0]
    for solid in solids[1:]:
        result = result.fuse(solid)
    return result


def apply_operation(base, tool, operation):
    if operation == "CutFeatureOperation":
        return base.cut(tool)
    if operation == "JoinFeatureOperation":
        return base.fuse(tool)
    if operation == "IntersectFeatureOperation":
        return base.common(tool)
    if operation == "NewBodyFeatureOperation":
        return Part.Compound([base, tool])
    return Part.Compound([base, tool])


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


def write_result(result):
    with open(PAYLOAD["output_json"], "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


try:
    doc = App.newDocument("KernelEval")
    base = Part.Shape()
    base.read(PAYLOAD["current_step"])

    tool = extrude_tool(PAYLOAD["profile_specs"], PAYLOAD["cad_action"])
    result_shape = apply_operation(base, tool, PAYLOAD["cad_action"].get("operation"))
    result_shape.exportStep(PAYLOAD["output_step"])

    result_bbox = bbox_tuple(result_shape)
    metrics = {
        "executed": True,
        "solid_valid": bool(result_shape.isValid()),
        "operation": PAYLOAD["cad_action"].get("operation"),
        "volume": safe_float(result_shape.Volume),
        "area": safe_float(result_shape.Area),
        "bbox": result_bbox,
        "output_step": PAYLOAD["output_step"],
    }

    target_path = PAYLOAD.get("target_step")
    if target_path:
        target = Part.Shape()
        target.read(target_path)
        target_bbox = bbox_tuple(target)
        volume_denom = max(abs(safe_float(target.Volume)), 1.0e-8)
        area_denom = max(abs(safe_float(target.Area)), 1.0e-8)
        metrics.update(
            {
                "target_valid": bool(target.isValid()),
                "target_volume": safe_float(target.Volume),
                "target_area": safe_float(target.Area),
                "volume_rel_error": abs(safe_float(result_shape.Volume) - safe_float(target.Volume)) / volume_denom,
                "area_rel_error": abs(safe_float(result_shape.Area) - safe_float(target.Area)) / area_denom,
                "bbox_error": bbox_error(result_bbox, target_bbox),
                "target_bbox": target_bbox,
            }
        )
        metrics.update(point_reconstruction_metrics(result_shape, target, result_bbox, target_bbox))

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
