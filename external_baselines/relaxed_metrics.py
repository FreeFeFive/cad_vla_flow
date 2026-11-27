"""CPU-only millimetre metrics, independent of CAD execution acceptance.

The common parameter metric compares world-space primitive parameters, not
model token IDs or the older Ours-only slot metric. It preserves every active
profile and matches compatible profiles/loops by a deterministic minimum-sum
Hungarian assignment. Within a loop, cyclic shifts and traversal reversal are
representation equivalences. No geometry is repaired or aligned to GT.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


SURFACE_METRIC = "surface_direction_mean_unsquared_nn_mm_v1"
PARAMETER_METRIC = "canonical_world_parameter_max_mm_v1"


class RelaxedInputError(ValueError):
    """An existing prediction has an undefined/invalid parameter primitive."""


def _threshold(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("tolerance_mm must be finite and positive")
    return value


def _result(metric, tolerance, *, error=None, reason=None, unknown=False, **extra):
    passed = None if unknown else False if error is None else bool(error < tolerance)
    return {"metric": metric, "threshold_mm": tolerance, "comparison": "strict_lt",
            "status": "unknown" if unknown else "success" if passed else "failure",
            "success": passed, "reason": reason, **extra}


def _array(value, *, ndim=None, name="value", finite=True):
    # Accept CPU tensor artifacts without importing torch or moving devices.
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=float)
    if ndim is not None and array.ndim == ndim + 1 and array.shape[0] == 1:
        array = array[0]
    if ndim is not None and array.ndim != ndim:
        raise RelaxedInputError(name + "_shape")
    if finite and not np.isfinite(array).all():
        raise RelaxedInputError(name + "_nonfinite")
    return array


def _vector(value, length, name):
    array = _array(value, ndim=1, name=name)
    if array.shape != (length,):
        raise RelaxedInputError(name + "_shape")
    return array


def _integer(value, name):
    array = _array(value, name=name)
    if array.size != 1 or float(array.reshape(-1)[0]) != int(array.reshape(-1)[0]):
        raise RelaxedInputError(name + "_integer")
    return int(array.reshape(-1)[0])


def score_surface_points(predicted, target, *, tolerance_mm=0.5):
    """Measure readable XYZ clouds in raw mm; no validity/strict-success gate.

    Missing, empty or nonfinite clouds are unmeasurable, not silently removed
    from a full-denominator rate. Sampling protocol belongs in the caller's
    provenance; differently sampled surfaces must not be mixed unnoticed.
    """
    tolerance = _threshold(tolerance_mm)
    clouds = []
    for name, value in (("prediction", predicted), ("target", target)):
        if value is None:
            return _result(SURFACE_METRIC, tolerance, unknown=True, reason=name + "_points_missing")
        try:
            array = _array(value, ndim=2, name=name + "_points")
            if array.shape[1] != 3 or not len(array):
                raise RelaxedInputError(name + "_points_empty_or_shape")
        except (ValueError, TypeError) as error:
            return _result(SURFACE_METRIC, tolerance, unknown=True, reason=str(error))
        clouds.append(array)
    pred, gt = clouds
    pred_to_gt = float(cKDTree(gt).query(pred, k=1, eps=0, p=2)[0].mean())
    gt_to_pred = float(cKDTree(pred).query(gt, k=1, eps=0, p=2)[0].mean())
    total = pred_to_gt + gt_to_pred
    mean = 0.5 * total
    return _result(SURFACE_METRIC, tolerance, error=mean,
                   direction_mean_mm=mean, bidirectional_sum_mm=total,
                   prediction_to_target_mean_mm=pred_to_gt,
                   target_to_prediction_mean_mm=gt_to_pred,
                   prediction_points=len(pred), target_points=len(gt),
                   normalized=False, rigid_alignment=False, execution_gate=False)


def _plane(plane):
    origin = _vector(plane["origin"], 3, "plane_origin")
    axis_u = _vector(plane["axis_u"], 3, "plane_axis_u")
    axis_v = _vector(plane["axis_v"], 3, "plane_axis_v")
    normal = _vector(plane["normal"], 3, "plane_normal")
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-12 or np.linalg.norm(np.cross(axis_u, axis_v)) <= 1e-12:
        raise RelaxedInputError("degenerate_plane_basis")
    # A plane normal defines a direction; distance_mm is a metric distance.
    return origin, axis_u, axis_v, normal / norm


def _arc_geometry(start, mid, end):
    a, b = mid - start, end - start
    matrix = 2 * np.stack([a, b])
    if abs(float(np.linalg.det(matrix))) <= 1e-15:
        raise RelaxedInputError("degenerate_arc_collinear")
    center = start + np.linalg.solve(matrix, np.asarray([a @ a, b @ b]))
    radius = float(np.linalg.norm(start - center))
    angles = [math.atan2(*(point - center)[::-1]) for point in (start, mid, end)]
    forward = (angles[2] - angles[0]) % math.tau
    if radius <= 0 or forward <= 1e-12:
        raise RelaxedInputError("degenerate_arc")
    ccw = (angles[1] - angles[0]) % math.tau < forward
    sweep = forward if ccw else math.tau - forward
    half_angle = angles[0] + (1 if ccw else -1) * sweep / 2
    canonical_mid = center + radius * np.array([math.cos(half_angle), math.sin(half_angle)])
    return center, radius, canonical_mid


def _world_curve(curve, plane):
    origin, axis_u, axis_v, normal = plane

    def uv(name):
        return _vector(curve[name], 2, name)

    def world(point):
        return origin + point[0] * axis_u + point[1] * axis_v

    kind = curve["type"]
    if kind == "Line3D":
        return {"type": kind, "points": np.stack([world(uv("start_uv")), world(uv("end_uv"))])}
    if kind == "Circle3D":
        radius = float(curve["radius"])
        if not math.isfinite(radius) or radius <= 0:
            raise RelaxedInputError("invalid_circle_radius")
        return {"type": kind, "points": world(uv("center_uv"))[None, :],
                "radius": radius, "normal": normal}
    if kind == "Arc3D":
        start, mid, end = uv("start_uv"), uv("mid_uv"), uv("end_uv")
        # Three points define the raw arc. Deriving center/half-sweep removes
        # arbitrary choices of where a serializer placed its interior point.
        center, radius, canonical_mid = _arc_geometry(start, mid, end)
        return {"type": kind, "points": np.stack([world(start), world(end), world(center), world(canonical_mid)]),
                "radius": radius}
    raise RelaxedInputError("unsupported_curve_type:" + str(kind))


def _profiles(actions):
    if isinstance(actions, Mapping):
        actions = actions["actions"] if "actions" in actions else [actions]
    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
        raise RelaxedInputError("actions_shape")
    profiles = []
    action_profile_counts = []
    for action_index, action in enumerate(actions):
        schema = action["schema"]
        operation, extent = action["operation"], action["extent"]
        if not isinstance(operation, str) or not isinstance(extent, str):
            raise RelaxedInputError("operation_extent_names_required")
        distance = float(action["distance_mm"])
        if not math.isfinite(distance):
            raise RelaxedInputError("distance_nonfinite")
        action_profiles = schema["profiles"]
        action_profile_counts.append(len(action_profiles))
        if not action_profiles:
            raise RelaxedInputError("empty_action_profiles")
        for profile_index, profile in enumerate(action_profiles):
            plane = _plane(profile["plane"])
            loops = []
            for loop_index, loop in enumerate(profile["loops"]):
                role = loop["is_outer"]
                if role not in (False, True, 0, 1):
                    raise RelaxedInputError("invalid_loop_role")
                curves = [_world_curve(curve, plane) for curve in loop["curves"]]
                if not curves:
                    raise RelaxedInputError("empty_loop")
                loops.append({"is_outer": bool(role), "curves": curves, "loop_index": loop_index})
            if not loops:
                raise RelaxedInputError("empty_profile")
            profiles.append({"operation": operation, "extent": extent,
                             "displacement": plane[3] * distance,
                             "loops": loops, "source_action_index": action_index,
                             "source_profile_index": profile_index})
    if not profiles:
        raise RelaxedInputError("empty_action_profiles")
    return profiles, action_profile_counts


def _curve_error(predicted, target, reverse):
    if predicted["type"] != target["type"]:
        return None
    points = predicted["points"]
    if reverse and predicted["type"] in ("Line3D", "Arc3D"):
        points = points.copy()
        points[[0, 1]] = points[[1, 0]]
    point_error = float(np.linalg.norm(points - target["points"], axis=1).max())
    radius_error = abs(predicted.get("radius", 0.0) - target.get("radius", 0.0))
    plane_error = 0.0
    if predicted["type"] == "Circle3D":
        # Radius * sin(angle between unoriented normals), in mm. This detects
        # a tilted circle even for a very short/zero extrusion, without a
        # dimensionless angular cutoff or an arbitrary UV frame gate.
        sine = float(np.linalg.norm(np.cross(predicted["normal"], target["normal"])))
        plane_error = max(predicted["radius"], target["radius"]) * sine
    return {"max_error_mm": max(point_error, radius_error, plane_error),
            "control_point_max_l2_mm": point_error,
            "radius_abs_error_mm": float(radius_error),
            "circle_radius_scaled_plane_error_mm": plane_error}


def _loop_error(predicted, target):
    p, t = predicted["curves"], target["curves"]
    if predicted["is_outer"] != target["is_outer"] or len(p) != len(t):
        return None
    best = None
    for reverse in (False, True):
        order = list(range(len(p)))[::-1] if reverse else list(range(len(p)))
        for shift in range(len(p)):
            indices = order[shift:] + order[:shift]
            errors = [_curve_error(p[index], gt, reverse) for index, gt in zip(indices, t)]
            if any(error is None for error in errors):
                continue
            maximum = max(error["max_error_mm"] for error in errors)
            tie_key = (maximum, sum(error["max_error_mm"] for error in errors), reverse, shift)
            if best is None or tie_key < best[0]:
                best = (tie_key, {"max_error_mm": maximum,
                                 "prediction_curve_indices_for_target": indices,
                                 "reverse_prediction_traversal": reverse,
                                 "cyclic_shift": shift, "curve_errors": errors})
    return None if best is None else best[1]


def _assignment(predicted, target, compare):
    if len(predicted) != len(target) or not predicted:
        return None
    comparisons = [[compare(p, t) for t in target] for p in predicted]
    costs = np.array([[np.inf if entry is None else entry["max_error_mm"] for entry in row]
                      for row in comparisons])
    try:
        rows, columns = linear_sum_assignment(costs)
    except ValueError:
        return None
    if not np.isfinite(costs[rows, columns]).all():
        return None
    pairs = [{"prediction_index": int(p), "target_index": int(t),
              **comparisons[p][t]} for p, t in zip(rows, columns)]
    return {"max_error_mm": float(costs[rows, columns].max()),
            "assignment_cost_sum_mm": float(costs[rows, columns].sum()), "pairs": pairs}


def _profile_error(predicted, target):
    if (predicted["operation"], predicted["extent"]) != (target["operation"], target["extent"]):
        return None
    loops = _assignment(predicted["loops"], target["loops"], _loop_error)
    if loops is None:
        return None
    displacement = float(np.linalg.norm(predicted["displacement"] - target["displacement"]))
    return {"max_error_mm": max(displacement, loops["max_error_mm"]),
            "extrusion_displacement_l2_mm": displacement, "loops": loops}


def score_parameter_actions(predicted, target, *, tolerance_mm=0.5):
    """Compare all native-schema profiles without CAD/compiler preconditions.

    Several native EXT actions and one Ours action containing several profiles
    share the same comparison: each profile carries its own operation, extent,
    plane and extrusion vector. Every profile participates exactly once. The
    primitive/loop topology and operation/extent are hard gates; pointer IDs,
    UV frame orientation and curve starting indices are not.
    """
    tolerance = _threshold(tolerance_mm)
    parsed = []
    counts = []
    for name, actions in (("target", target), ("prediction", predicted)):
        if actions is None:
            return _result(PARAMETER_METRIC, tolerance, unknown=True, reason=name + "_schema_missing")
        try:
            profiles, profile_counts = _profiles(actions)
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as error:
            return _result(PARAMETER_METRIC, tolerance, unknown=name == "target",
                           reason=name + "_invalid:" + str(error))
        parsed.append(profiles)
        counts.append(profile_counts)
    gt, pred = parsed
    matching = _assignment(pred, gt, _profile_error)
    provenance = {"prediction_action_profile_counts": counts[1],
                  "target_action_profile_counts": counts[0],
                  "prediction_profile_sources": [{key: p[key] for key in ("source_action_index", "source_profile_index")} for p in pred],
                  "target_profile_sources": [{key: p[key] for key in ("source_action_index", "source_profile_index")} for p in gt],
                  "matching_rule": "minimum_sum_hungarian_on_pair_max_mm_then_report_global_max",
                  "loop_equivalences": ["cyclic_shift", "traversal_reversal"],
                  "pointer_gate": False, "execution_gate": False, "geometry_repair": False}
    if matching is None:
        return _result(PARAMETER_METRIC, tolerance, reason="operation_extent_or_topology_mismatch", **provenance)
    return _result(PARAMETER_METRIC, tolerance, error=matching["max_error_mm"],
                   max_error_mm=matching["max_error_mm"], matching=matching, **provenance)


def ours_prediction_to_actions(prediction, *, support_plane, scale_mm, operations, extent_types):
    """Decode saved Ours raw values, including compiler-rejected sketches.

    This deliberately does not re-run FSQ, compiler provenance, executor
    admission or sketch validity. It retains raw operation/extent and all
    active roles/curves. Self intersections and invalid containment do not
    prevent parameter measurement; undefined primitives raise a specific
    ``RelaxedInputError``. The caller selects the plane using the predicted
    pointer from that step's actual observation, never the GT pointer.
    """
    scale = float(scale_mm)
    if not math.isfinite(scale) or scale <= 0:
        raise RelaxedInputError("scale_mm_invalid")
    _plane(support_plane)
    operation = _integer(prediction["operation"], "operation")
    extent = _integer(prediction["extent"], "extent")
    if not 0 <= operation < len(operations) or not 0 <= extent < len(extent_types):
        raise RelaxedInputError("operation_extent_outside_vocabulary")
    direction = _integer(prediction["direction"], "direction")
    if direction not in (1, 2):
        raise RelaxedInputError("direction_unrepresentable_by_single_displacement")
    # Inactive padding has no geometric meaning. Check finiteness only when
    # consuming an active count, role, curve type or scalar below.
    values = _array(prediction["profile_values"], ndim=4, name="profile_values", finite=False)
    kinds = _array(prediction["curve_type"], ndim=3, name="curve_type", finite=False)
    counts = _array(prediction["curve_count"], ndim=2, name="curve_count", finite=False)
    loop_counts = _array(prediction["loop_count"], ndim=1, name="loop_count", finite=False)
    roles = _array(prediction["loop_is_outer"], ndim=2, name="loop_is_outer", finite=False)
    if values.shape[-1] != 5 or kinds.shape != values.shape[:-1] or counts.shape != kinds.shape[:2] or roles.shape != counts.shape or loop_counts.shape != kinds.shape[:1]:
        raise RelaxedInputError("profile_capacity_shape_mismatch")
    geometry = values * scale
    profile_count = _integer(prediction["profile_count"], "profile_count")
    if not 1 <= profile_count <= len(values):
        raise RelaxedInputError("profile_count_outside_capacity")
    profiles = []
    for pi in range(profile_count):
        number_loops = _integer(loop_counts[pi], "loop_count")
        if not 1 <= number_loops <= kinds.shape[1]:
            raise RelaxedInputError("loop_count_outside_capacity")
        loops = []
        for li in range(number_loops):
            number_curves = _integer(counts[pi, li], "curve_count")
            if not 1 <= number_curves <= kinds.shape[2]:
                raise RelaxedInputError("curve_count_outside_capacity")
            role = _integer(roles[pi, li], "loop_is_outer")
            if role not in (0, 1):
                raise RelaxedInputError("invalid_loop_role")
            curves = []
            for ci in range(number_curves):
                kind = _integer(kinds[pi, li, ci], "curve_type")
                slots = geometry[pi, li, ci]
                if kind == 1:
                    start = _vector(slots[:2], 2, "line_start")
                    end = _vector(geometry[pi, li, (ci + 1) % number_curves, :2], 2, "line_end")
                    curve = {"type": "Line3D", "start_uv": start.tolist(), "end_uv": end.tolist()}
                elif kind == 2:
                    center = _vector(slots[2:4], 2, "circle_center")
                    radius = float(slots[4])
                    if not math.isfinite(radius) or radius <= 0:
                        raise RelaxedInputError("invalid_circle_radius")
                    curve = {"type": "Circle3D", "center_uv": center.tolist(), "radius": radius}
                elif kind == 3:
                    start = _vector(slots[:2], 2, "arc_start")
                    end = _vector(geometry[pi, li, (ci + 1) % number_curves, :2], 2, "arc_end")
                    mid = _vector(slots[2:4], 2, "arc_mid")
                    center, radius, _ = _arc_geometry(start, mid, end)
                    curve = {"type": "Arc3D", "start_uv": start.tolist(), "end_uv": end.tolist(),
                             "mid_uv": mid.tolist(), "center_uv": center.tolist(), "radius": radius}
                else:
                    raise RelaxedInputError("unsupported_curve_type:" + str(kind))
                curves.append(curve)
            loops.append({"loop_id": str(li), "is_outer": bool(role), "curves": curves})
        profiles.append({"profile_id": str(pi), "plane": support_plane, "loops": loops})
    distance = _array(prediction["distance_mm"], name="distance_mm")
    if distance.size != 1:
        raise RelaxedInputError("distance_mm_shape")
    signed_distance = float(distance.reshape(-1)[0])
    if (direction == 1 and signed_distance < 0) or (direction == 2 and signed_distance > 0):
        raise RelaxedInputError("direction_distance_sign_inconsistent")
    return [{"schema": {"schema": "cad_vla_flow.profile_schema.v1", "profiles": profiles},
             "operation": operations[operation], "extent": extent_types[extent],
             "distance_mm": signed_distance}]


def summarize_scores(scores, *, planned=None):
    """Retain unknown/unattempted cases in the full-denominator lower bound."""
    scores = list(scores)
    planned = len(scores) if planned is None else int(planned)
    if planned < len(scores) or planned < 0:
        raise ValueError("planned must be at least the number of supplied scores")
    success = sum(score.get("status") == "success" for score in scores)
    failure = sum(score.get("status") == "failure" for score in scores)
    if any(score.get("status") not in ("success", "failure", "unknown") for score in scores):
        raise ValueError("unknown score status")
    missing = planned - len(scores)
    unknown = planned - success - failure
    measured = success + failure
    return {"planned": planned, "scored_records": len(scores), "unattempted_or_missing_records": missing,
            "success": success, "known_failure": failure, "unknown": unknown,
            "full_denominator_success_rate_lower_bound": success / planned if planned else None,
            "full_denominator_success_rate_upper_bound": (success + unknown) / planned if planned else None,
            "conditional_success_rate": success / measured if measured else None,
            "measured_coverage": measured / planned if planned else None}
