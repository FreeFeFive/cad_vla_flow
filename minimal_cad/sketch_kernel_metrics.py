"""Bounded numerical validation of STEP Boolean measurements.

Runs inside FreeCAD or against test shape factories. Each Boolean receives
freshly loaded shapes so OCCT tolerance changes cannot affect another attempt.
The fixed fuzzy schedule is at most 1/100 of the 0.001 mm CAD length tick.
Neither predicted geometry nor metric acceptance thresholds are changed.
"""
from __future__ import annotations

import json
import math

FUZZY_TOLERANCES_MM = (0.0, 1e-6, 1e-5)
MEASUREMENT_CONTRACT = "minimal_cad.isolated_step_boolean_metrics.v2"


def _bounds(shape):
    box = shape.BoundBox
    values = [float(getattr(box, name)) for name in
              ("XMin", "YMin", "ZMin", "XMax", "YMax", "ZMax")]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("nonfinite_shape_bounds")
    if any(values[axis] > values[axis + 3] for axis in range(3)):
        raise ValueError("invalid_shape_bounds")
    return values


def shape_summary(shape):
    volume = float(shape.Volume)
    solids = list(shape.Solids)
    member_volumes = [float(solid.Volume) for solid in solids]
    valid = (not shape.isNull() and bool(shape.isValid()) and math.isfinite(volume)
             and all(solid.isValid() and math.isfinite(v) and v > 0
                     for solid, v in zip(solids, member_volumes)))
    # An empty or lower-dimensional intersection is valid with zero volume.
    if not solids and abs(volume) > 1e-12:
        valid = False
    return {"valid": bool(valid), "volume": abs(volume), "signed_volume": volume,
            "solid_count": len(solids), "solid_volumes": member_volumes}


def _operation_shape(left, right, name, tolerance):
    # Calling the factories for every operation is deliberate: a prior OCCT
    # operation can mutate tolerances of shared in-memory subshapes.
    a, b = left(), right()
    method = getattr(a, name)
    return method(b) if tolerance == 0 else method(b, tolerance)


def _operation(left, right, name, tolerance):
    return shape_summary(_operation_shape(left, right, name, tolerance))


def _union_checks(left, right, union, left_volume, right_volume, tolerance,
                  volume_tolerance):
    """A valid union must conserve the enclosing bounds and plausible volume."""
    summary = shape_summary(union)
    a, b, actual = _bounds(left()), _bounds(right()), _bounds(union)
    expected = [min(a[i], b[i]) for i in range(3)] + [max(a[i], b[i]) for i in range(3, 6)]
    # Numerical boundary validation only; this never changes model geometry.
    length_tolerance = max(1e-7, 2 * tolerance)
    checks = {
        "union_valid": summary["valid"],
        "union_volume_lower_bound": summary["volume"] + volume_tolerance >= max(left_volume, right_volume),
        "union_volume_upper_bound": summary["volume"] <= left_volume + right_volume + volume_tolerance,
        "union_bounds_match_inputs": all(abs(x - y) <= length_tolerance for x, y in zip(actual, expected)),
    }
    return summary, checks, {"actual": actual, "expected": expected,
                             "length_tolerance_mm": length_tolerance}


def _union_membership_evidence(left, right, union, tolerance):
    """Independent deterministic point classifications, used only for repair.

    Witnesses validate that a reported positive intersection really exists and
    that the union agrees with the input sets. They are not a sampled volume
    estimator and cannot select a more favorable CAD quality value.
    """
    a, b = left(), right()
    bounds = _bounds(union)
    fractions = (0.137, 0.319, 0.503, 0.719, 0.887)
    points = {(bounds[0] + x * (bounds[3] - bounds[0]),
               bounds[1] + y * (bounds[4] - bounds[1]),
               bounds[2] + z * (bounds[5] - bounds[2]))
              for x in fractions for y in fractions for z in fractions}
    for shape in (a, b, union):
        for solid in shape.Solids:
            center = solid.CenterOfMass
            value = (float(center.x), float(center.y), float(center.z))
            if not all(math.isfinite(coordinate) for coordinate in value):
                raise ValueError("nonfinite_solid_centroid")
            points.add(value)
    try:
        from FreeCAD import Vector
    except ImportError:
        Vector = lambda x, y, z: (x, y, z)
    epsilon = max(1e-7, tolerance)
    counts = {"prediction_inside": 0, "target_inside": 0, "overlap_inside": 0,
              "union_inside": 0, "union_membership_mismatch": 0}
    for point in sorted(points):
        vector = Vector(*point)
        inside_a = bool(a.isInside(vector, epsilon, False))
        inside_b = bool(b.isInside(vector, epsilon, False))
        inside_union = bool(union.isInside(vector, epsilon, False))
        counts["prediction_inside"] += inside_a
        counts["target_inside"] += inside_b
        counts["overlap_inside"] += inside_a and inside_b
        counts["union_inside"] += inside_union
        counts["union_membership_mismatch"] += inside_union != (inside_a or inside_b)
    # Unlike a bounding box, topological vertices are actual boundary points.
    # Require both input boundaries to remain in the union and each union
    # boundary witness to come from an input. This rejects a valid solid whose
    # box/volume happen to look plausible but which represents a different set.
    boundary_tolerance = max(FUZZY_TOLERANCES_MM)
    boundary_counts = {"input_vertices": 0, "union_vertices": 0,
                       "input_vertex_outside_union": 0, "union_vertex_outside_inputs": 0}
    for shape in (a, b):
        for vertex in shape.Vertexes:
            boundary_counts["input_vertices"] += 1
            boundary_counts["input_vertex_outside_union"] += not union.isInside(
                vertex.Point, boundary_tolerance, True)
    for vertex in union.Vertexes:
        boundary_counts["union_vertices"] += 1
        boundary_counts["union_vertex_outside_inputs"] += not (
            a.isInside(vertex.Point, boundary_tolerance, True)
            or b.isInside(vertex.Point, boundary_tolerance, True))
    return {"method": "fixed_union_grid_and_solid_centroids; interior_only",
            "point_count": len(points), "classification_tolerance_mm": epsilon,
            "boundary_tolerance_mm": boundary_tolerance, **counts, **boundary_counts,
            "verified": (counts["prediction_inside"] > 0 and counts["target_inside"] > 0
                         and counts["overlap_inside"] > 0
                         and counts["union_membership_mismatch"] == 0
                         and boundary_counts["input_vertices"] > 0
                         and boundary_counts["union_vertices"] > 0
                         and boundary_counts["input_vertex_outside_union"] == 0
                         and boundary_counts["union_vertex_outside_inputs"] == 0)}


def _attempt(left, right, left_volume, right_volume, tolerance, volume_tolerance,
             common_lower_bound=0.0):
    result = {"fuzzy_tolerance_mm": tolerance, "accepted": False}
    try:
        lhs = _operation(left, right, "cut", tolerance)
        rhs = _operation(right, left, "cut", tolerance)
        common = _operation(left, right, "common", tolerance)
        left_error = abs(lhs["volume"] + common["volume"] - left_volume)
        right_error = abs(rhs["volume"] + common["volume"] - right_volume)
        checks = {
            "lhs_only_valid": lhs["valid"], "rhs_only_valid": rhs["valid"],
            "intersection_valid": common["valid"],
            "lhs_volume_conservation": left_error <= volume_tolerance,
            "rhs_volume_conservation": right_error <= volume_tolerance,
            "intersection_upper_bound": common["volume"] <= min(left_volume, right_volume) + volume_tolerance,
            "proven_common_lower_bound": common["volume"] + volume_tolerance >= common_lower_bound,
        }
        result.update(lhs_only=lhs, rhs_only=rhs, intersection=common,
                      lhs_conservation_error_mm3=left_error, rhs_conservation_error_mm3=right_error,
                      checks=checks, raw_checks=dict(checks), raw_measurement={
                          "lhs_only": lhs, "rhs_only": rhs, "intersection": common})
        raw_valid = all(checks.values())
        union_shape = _operation_shape(left, right, "fuse", tolerance)
        union, union_checks, bounds = _union_checks(
            left, right, union_shape, left_volume, right_volume, tolerance, volume_tolerance)
        result.update(union=union, union_bounds=bounds)
        checks.update(union_checks)
        inferred_overlap = left_volume + right_volume - union["volume"]
        checks["union_intersection_consistency"] = abs(inferred_overlap - common["volume"]) <= volume_tolerance
        # Unchanged, independently consistent direct results win immediately.
        if raw_valid and all(checks.values()):
            result.update(checks=checks, accepted=True, measurement_source="direct_cut_common_with_union_check")
            return result
        result.update(checks=checks, accepted=False)
        # Repair is restricted to valid overlapping sets. A disjoint or invalid
        # union, a violated proven lower bound, or missing witnesses fails closed.
        if (not raw_valid or not all(union_checks.values()) or inferred_overlap <= volume_tolerance
                or inferred_overlap > min(left_volume, right_volume) + volume_tolerance
                or inferred_overlap + volume_tolerance < common_lower_bound):
            return result
        reverse_shape = _operation_shape(right, left, "fuse", tolerance)
        reverse, reverse_checks, reverse_bounds = _union_checks(
            right, left, reverse_shape, right_volume, left_volume, tolerance, volume_tolerance)
        evidence = _union_membership_evidence(left, right, union_shape, tolerance)
        repair_checks = {
            "reverse_union_valid": all(reverse_checks.values()),
            "union_order_volume_consistent": abs(reverse["volume"] - union["volume"]) <= volume_tolerance,
            "union_membership_witnesses": evidence["verified"],
        }
        result["union_repair_audit"] = {"checks": repair_checks, "reverse_union": reverse,
            "reverse_union_bounds": reverse_bounds, "membership": evidence,
            "raw_inferred_overlap_mm3": inferred_overlap,
            "volume_identity_source": "forward_fuse_at_first_valid_fixed_tolerance"}
        if not all(repair_checks.values()):
            return result
        # Use this fixed attempt's forward union, never the smaller of two
        # volumes, and never search tolerances for a better quality score.
        overlap = min(min(left_volume, right_volume), max(0.0, inferred_overlap))
        result.update(intersection={"valid": True, "volume": overlap,
                                   "source": "validated_union_volume_identity"},
                      lhs_only={"valid": True, "volume": max(0.0, left_volume - overlap)},
                      rhs_only={"valid": True, "volume": max(0.0, right_volume - overlap)},
                      checks={**union_checks, **repair_checks,
                              "proven_common_lower_bound": overlap + volume_tolerance >= common_lower_bound},
                      accepted=True, measurement_source="validated_union_volume_identity")
    except Exception as error:
        result["error"] = type(error).__name__ + ":" + str(error)
    return result


def measure_isolated_booleans(prediction, target, current=None):
    """Use the first valid, conserving fixed-tolerance result, or fail closed.

    Inputs are fresh shape factories, never shapes shared between operations.
    A fresh fuse independently checks the direct operations. A mutually
    conserving false-disjoint result can be repaired from that same attempt's
    union only after ordered-union, bounds and interior-witness checks pass.
    Witnesses are conservative finite evidence, never volume estimates;
    insufficient or contradictory evidence makes the measurement unavailable.
    If current is demonstrably contained in both shapes, it supplies an extra
    intersection lower bound; lack of that proof does not imply containment.
    """
    audit = {"contract": MEASUREMENT_CONTRACT, "fixed_fuzzy_schedule_mm": list(FUZZY_TOLERANCES_MM),
             "fresh_shapes_per_boolean": True, "geometry_files_modified": False,
             "attempts": [], "selected_attempt": None}
    result = {"kernel_metric_available": False, "kernel_boolean_validation": audit}
    try:
        pred = shape_summary(prediction())
        goal = shape_summary(target())
        base = shape_summary(current()) if current is not None else None
        audit["inputs"] = {"prediction": pred, "target": goal, "current": base}
        if (not pred["valid"] or not goal["valid"] or pred["volume"] <= 0 or goal["volume"] <= 0
                or base is None or not base["valid"] or base["volume"] <= 0):
            raise ValueError("invalid_or_empty_boolean_input")
        volume_tolerance = 1e-6 * max(1.0, pred["volume"], goal["volume"])
        audit["volume_conservation_tolerance_mm3"] = volume_tolerance
        common_lower_bound = 0.0
        proof = {"verified": False}
        if base is not None and base["valid"] and base["volume"] > 0:
            try:
                cp = _operation(current, prediction, "cut", 0.0)
                cg = _operation(current, target, "cut", 0.0)
                pc = _operation(prediction, current, "common", 0.0)
                gc = _operation(target, current, "common", 0.0)
                contained = (all(v["valid"] for v in (cp, cg, pc, gc))
                    and cp["volume"] <= volume_tolerance and cg["volume"] <= volume_tolerance
                    and abs(pc["volume"] - base["volume"]) <= volume_tolerance
                    and abs(gc["volume"] - base["volume"]) <= volume_tolerance)
                proof.update(verified=contained, current_only_prediction=cp,
                             current_only_target=cg, prediction_common_current=pc,
                             target_common_current=gc)
                if contained:
                    common_lower_bound = base["volume"]
            except Exception as error:
                proof["error"] = type(error).__name__ + ":" + str(error)
        audit["common_current_containment_proof"] = proof
        audit["intersection_lower_bound_mm3"] = common_lower_bound
        for tolerance in FUZZY_TOLERANCES_MM:
            attempt = _attempt(prediction, target, pred["volume"], goal["volume"],
                               tolerance, volume_tolerance, common_lower_bound)
            audit["attempts"].append(attempt)
            if not attempt["accepted"]:
                continue
            audit["selected_attempt"] = len(audit["attempts"]) - 1
            symmetric = attempt["lhs_only"]["volume"] + attempt["rhs_only"]["volume"]
            overlap = attempt["intersection"]["volume"]
            union = pred["volume"] + goal["volume"] - overlap
            action_change = abs(goal["volume"] - base["volume"]) if base is not None else None
            if action_change is None:
                raise ValueError("current_shape_required_for_change_normalization")
            change_scale = max(action_change, 1e-6 * max(goal["volume"], 1.0), 1e-9)
            result.update(kernel_metric_available=True,
                kernel_measurement_method=MEASUREMENT_CONTRACT,
                kernel_measurement_source=attempt["measurement_source"],
                kernel_fuzzy_tolerance_mm=tolerance,
                kernel_symmetric_difference_volume=symmetric,
                kernel_symmetric_difference_rel_target=symmetric / max(goal["volume"], 1e-9),
                kernel_symmetric_difference_rel_change=symmetric / change_scale,
                kernel_volume_iou=overlap / max(union, 1e-9),
                kernel_target_change_volume=action_change)
            return result
        result["kernel_metric_error"] = "no_valid_conserving_boolean_within_fixed_tolerance_budget"
    except Exception as error:
        result["kernel_metric_error"] = type(error).__name__ + ":" + str(error)
    return result


def measure_paths(payload):
    import Part

    def factory(path):
        def load():
            shape = Part.Shape()
            shape.read(path)
            return shape
        return load

    result = measure_isolated_booleans(factory(payload["result"]), factory(payload["target"]),
                                       factory(payload["current"]))
    with open(payload["output"], "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
