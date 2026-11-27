"""Physical action tracking and an unchanged-action control for four goals."""
from __future__ import annotations

import copy
import torch

from minimal_cad.metrics import discrete_metrics


def reexpress_unchanged_action(prediction, old_scale, new_scale, quantizers):
    """Change the numeric normalization while preserving the predicted action.

    Both inputs are single-item batches. No target geometry or target action
    enters this control. A new target's observable normalization scale is the
    only condition-dependent value.
    """
    pred = {key: value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
            for key, value in prediction.items()}
    active = pred["profile_active_mask"].bool()
    physical = pred["profile_values"] * float(old_scale)
    encoded = quantizers.profile.encode_torch(
        physical / float(new_scale), quantizers.profile.slot_kinds, active)
    pred.update(profile_codes=encoded.codes, profile_residual_latent=encoded.residual_latent)
    pred["profile_values"] = quantizers.decode_profile(encoded.codes, encoded.residual_latent, active)
    magnitude = quantizers.distance.encode_magnitude(
        abs(float(prediction["distance_mm"].reshape(-1)[0])), scale_mm=float(new_scale))
    pred["distance_code"] = torch.full_like(pred["distance_code"], magnitude.code)
    pred["distance_residual_latent"] = torch.full_like(
        pred["distance_residual_latent"], magnitude.atanh_latent)
    scale = torch.full_like(pred["distance_residual_latent"], float(new_scale))
    pred["distance_mm"] = quantizers.decode_distance(
        pred["distance_code"], pred["distance_residual_latent"], pred["direction"], scale)
    if not torch.allclose(pred["profile_values"][active] * float(new_scale),
                          physical[active], atol=0.001, rtol=1e-6):
        raise ValueError("Control normalization changed the physical profile")
    if not torch.allclose(pred["distance_mm"], prediction["distance_mm"], atol=0.001, rtol=1e-6):
        raise ValueError("Control normalization changed the physical distance")
    return pred


def circle_action_metrics(prediction, targets, scale, *, tolerance_mm=0.1):
    """Track exact discrete parents and physical circle parameters, not bin IDs.

    A physically accurate value on the other side of a bin boundary remains
    accurate. The independent FSQ metric is still reported by the main runner.
    The stricter requested-action test is distinct from legacy CAD thresholds.
    """
    if len(prediction["operation"]) != 1:
        raise ValueError("Score one action at a time")
    discrete = discrete_metrics({"pred": prediction, "logits": {}}, targets)["per_task"][0]
    active = targets["profile_active_mask"].bool()
    physical = prediction["profile_values"] * float(scale)
    truth = targets["profile_values"] * float(scale)
    errors = (physical - truth).abs()[active]
    circle_predicted = (int(prediction["profile_count"][0]) == 1
                        and int(prediction["loop_count"].reshape(-1)[0]) == 1
                        and int(prediction["curve_count"].reshape(-1)[0]) == 1
                        and int(prediction["curve_type"].reshape(-1)[0]) == 2)
    radius_gt = float(truth[0, 0, 0, 0, 4])
    center_gt = truth[0, 0, 0, 0, 2:4]
    radius_pred = float(physical[0, 0, 0, 0, 4]) if circle_predicted else None
    center_pred = physical[0, 0, 0, 0, 2:4] if circle_predicted else None
    center_error = float((center_pred - center_gt).norm()) if circle_predicted else None
    radius_error = abs(radius_pred - radius_gt) if circle_predicted else None
    distance_gt = float(targets["distance_mm"].reshape(-1)[0])
    distance_pred = float(prediction["distance_mm"].reshape(-1)[0])
    distance_error = abs(distance_pred - distance_gt)
    required = ("operation", "pointer", "extent", "topology", "direction")
    checks = {key: discrete[key] for key in required}
    checks.update(profile_max_error=bool(float(errors.max()) <= tolerance_mm),
                  circle_radius=bool(radius_error is not None and radius_error <= tolerance_mm),
                  circle_center=bool(center_error is not None and center_error <= tolerance_mm),
                  signed_distance=bool(distance_error <= tolerance_mm))
    return {
        "tolerance_mm": tolerance_mm, "strict_action_match": all(checks.values()),
        "strict_checks": checks, "operation_gt": int(targets["operation"][0]),
        "operation_pred": int(prediction["operation"][0]),
        "pointer_gt": int(targets["pointer"][0]), "pointer_pred": int(prediction["pointer"][0]),
        "topology_exact": discrete["topology"], "circle_predicted": circle_predicted,
        "radius_gt_mm": radius_gt, "radius_pred_mm": radius_pred, "radius_error_mm": radius_error,
        "center_gt_uv_mm": center_gt.tolist(),
        "center_pred_uv_mm": center_pred.tolist() if center_pred is not None else None,
        "center_error_mm": center_error,
        "distance_gt_mm": distance_gt, "distance_pred_mm": distance_pred,
        "distance_error_mm": distance_error,
        "profile_scalar_mae_mm": float(errors.mean()), "profile_scalar_max_error_mm": float(errors.max()),
        "geometry_diagnostic_requires_matching_support_and_topology": True,
    }
