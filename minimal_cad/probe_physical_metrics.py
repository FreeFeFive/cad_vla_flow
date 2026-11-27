"""Frame-independent circle-action scoring for the frozen same-part probe.

Scoring only: predictions are never repaired or passed back to a model. A
circle's winding and the arbitrary UV frame do not change its physical disc.
Support location, world centre, radius and extrusion vector still must match.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch


PHYSICAL_SCORING_SCHEMA = "minimal_cad.samepart_physical_circle_scoring.v1"


def _single(action: Mapping[str, Any], name: str, ndim: int) -> torch.Tensor:
    value = torch.as_tensor(action[name]).detach().cpu()
    if value.ndim == ndim + 1 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != ndim:
        raise ValueError(f"{name}: expected one action with {ndim} unbatched dimensions")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name}: nonfinite value")
    return value


def _scalar(action: Mapping[str, Any], name: str) -> float:
    return float(_single(action, name, 0))


def _geometry(action: Mapping[str, Any], metadata: Mapping[str, Any]):
    from cad_vla_flow.profile_schema import SupportPlane

    scale = float(metadata["scale_mm"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale_mm must be finite and positive")
    pointer = int(_scalar(action, "pointer"))
    planes = metadata["candidate_planes"]
    if not 0 <= pointer < len(planes) or planes[pointer] is None:
        raise ValueError("pointer has no legal input support plane")
    plane = SupportPlane.from_dict(planes[pointer])
    origin = torch.tensor(plane.origin, dtype=torch.float64)
    normal = torch.tensor(plane.normal, dtype=torch.float64)
    values = _single(action, "profile_values", 4).double()
    kinds = _single(action, "curve_type", 3)
    counts = _single(action, "curve_count", 2)
    loops = _single(action, "loop_count", 1)
    roles = _single(action, "loop_is_outer", 2)
    signs = _single(action, "curve_normal_sign", 3)
    if (tuple(values.shape) != (1, 1, 8, 5) or tuple(kinds.shape) != (1, 1, 8)
            or tuple(counts.shape) != (1, 1) or tuple(loops.shape) != (1,)
            or tuple(roles.shape) != (1, 1) or tuple(signs.shape) != (1, 1, 8)):
        raise ValueError("physical probe requires the admitted single-profile capacity")
    valid_topology = (int(_scalar(action, "profile_count")) == 1 and int(loops[0]) == 1
                      and int(counts[0, 0]) == 1 and int(roles[0, 0]) == 1
                      and int(kinds[0, 0, 0]) == 2 and int(signs[0, 0, 0]) in (-1, 1))
    if "profile_active_mask" in action:
        mask = _single(action, "profile_active_mask", 4).bool()
        expected = torch.zeros((1, 1, 8, 5), dtype=torch.bool)
        expected[0, 0, 0, 2:] = True
        valid_topology = valid_topology and torch.equal(mask, expected)
    slots = values[0, 0, 0] * scale
    center = (origin + slots[2] * torch.tensor(plane.axis_u, dtype=torch.float64)
              + slots[3] * torch.tensor(plane.axis_v, dtype=torch.float64))
    radius = float(slots[4])
    distance = _scalar(action, "distance_mm")
    direction = int(_scalar(action, "direction"))
    distance_valid = abs(distance) > 1e-12 and direction == (1 if distance > 0 else 2)
    return {"valid_topology": valid_topology, "origin": origin, "normal": normal,
            "center": center, "radius": radius, "vector": normal * distance,
            "distance": distance, "distance_valid": distance_valid,
            "pointer": pointer}


def physical_circle_action_metrics(
    prediction: Mapping[str, Any], targets: Mapping[str, Any], metadata: Mapping[str, Any],
    *, tolerance_mm: float = 0.1, plane_tolerance_mm: float = 0.001,
    normal_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Compare world geometry while preserving the independent CAD verdict.

No bin, local-direction or circle-winding equality is required. The predicted
disc must lie on the same support plane and its full extrusion vector must
match. Returned matches alone do not claim execution or CAD quality success.
"""
    if (not math.isfinite(tolerance_mm) or tolerance_mm <= 0
            or not math.isfinite(plane_tolerance_mm) or plane_tolerance_mm < 0
            or not math.isfinite(normal_tolerance) or not 0 <= normal_tolerance < 1):
        raise ValueError("invalid physical scoring tolerances")
    truth = _geometry(targets, metadata)
    if not truth["valid_topology"] or truth["radius"] <= 0 or not truth["distance_valid"]:
        raise ValueError("probe target must be a valid single outer Circle extrusion")
    result = {"schema": PHYSICAL_SCORING_SCHEMA, "tolerance_mm": tolerance_mm,
              "plane_tolerance_mm": plane_tolerance_mm, "normal_tolerance": normal_tolerance,
              "circle_winding_equality_required": False,
              "world_center_gt_mm": truth["center"].tolist(),
              "extrusion_vector_gt_mm": truth["vector"].tolist(),
              "radius_gt_mm": truth["radius"], "physical_action_match": False,
              "cad_execution_included": False}
    try:
        predicted = _geometry(prediction, metadata)
        normal_error = max(0.0, 1.0 - abs(float(predicted["normal"] @ truth["normal"])))
        offset = predicted["origin"] - truth["origin"]
        plane_error = max(abs(float(offset @ predicted["normal"])), abs(float(offset @ truth["normal"])))
        center_error = float(torch.linalg.vector_norm(predicted["center"] - truth["center"]))
        vector_error = float(torch.linalg.vector_norm(predicted["vector"] - truth["vector"]))
        radius_error = abs(predicted["radius"] - truth["radius"])
        checks = {
            "operation": int(_scalar(prediction, "operation")) == int(_scalar(targets, "operation")),
            "extent": int(_scalar(prediction, "extent")) == int(_scalar(targets, "extent")),
            "single_outer_circle": predicted["valid_topology"],
            "positive_radius": predicted["radius"] > 0,
            "valid_signed_one_sided_distance": predicted["distance_valid"],
            "equivalent_support_plane": plane_error <= plane_tolerance_mm and normal_error <= normal_tolerance,
            "world_center": center_error <= tolerance_mm,
            "radius": radius_error <= tolerance_mm,
            "extrusion_vector": vector_error <= tolerance_mm,
        }
        result.update(physical_action_match=all(checks.values()), physical_checks=checks,
            pointer_pred=predicted["pointer"], pointer_gt=truth["pointer"],
            world_center_pred_mm=predicted["center"].tolist(), world_center_error_mm=center_error,
            radius_pred_mm=predicted["radius"], radius_error_mm=radius_error,
            extrusion_vector_pred_mm=predicted["vector"].tolist(), extrusion_vector_error_mm=vector_error,
            support_plane_offset_mm=plane_error, support_normal_error=normal_error)
    except (ValueError, KeyError, IndexError, TypeError, RuntimeError) as error:
        result.update(physical_checks={"valid_prediction_geometry": False}, error=f"{type(error).__name__}: {error}")
    return result
