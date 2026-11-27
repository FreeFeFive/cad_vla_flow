"""Read-only inference diagnostics. GT interventions are never production predictions."""
from __future__ import annotations

from contextlib import contextmanager
import torch

from .batched import tolerance_metrics
from .metrics import discrete_metrics, physical_metrics, topology_matches
from .quantizer import topology_masks


PARENTS = (
    "operation", "pointer", "extent", "direction", "profile_count", "loop_count",
    "loop_is_outer", "curve_count", "curve_type", "curve_normal_sign",
)


def json_value(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: json_value(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(child) for child in value]
    return value


def shapes(value):
    if torch.is_tensor(value):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {key: shapes(child) for key, child in value.items() if torch.is_tensor(child)}
    if isinstance(value, (tuple, list)):
        return [shapes(child) for child in value]
    return type(value).__name__


@contextmanager
def trace_shapes(model, *, frontend=False):
    """Hooks only observe shapes; they neither replace nor retain activations."""
    records, handles = [], []
    names = {"surface_encoder", "condition_encoder", "pointer_brep_encoder"} if frontend else {
        "memory_projection", "entity_projection", "operation_head", "pointer_query",
        "action_projection", "feature_projection", "distance_head", "profile_count_head",
        "loop_count_head", "loop_role_head", "curve_count_head", "curve_type_head",
        "normal_sign_head", "geometry_head", "profile_flow.condition", "distance_flow.condition",
        "profile_flow.velocity_net", "distance_flow.velocity_net",
    }

    def hook(name):
        def record(module, inputs, output):
            records.append({"module": name, "inputs": shapes(inputs), "output": shapes(output)})
        return record

    for name, module in model.named_modules():
        visual = name.startswith("visual_blocks.") and name.count(".") == 1
        hierarchy = name.startswith("hierarchy_blocks.") and name.count(".") == 2
        if name in names or (not frontend and (visual or hierarchy)):
            handles.append(module.register_forward_hook(hook(name)))
    try:
        yield records
    finally:
        for handle in handles:
            handle.remove()


def compare(output, final, target, scale, spec):
    physical = physical_metrics(output["pred"], final, target, scale)
    return {
        "discrete": discrete_metrics(output, target, executor_spec=spec),
        "physical": physical,
        "tolerance": tolerance_metrics(final, target, physical, profile_mm=.5, distance_mm=.5),
    }


@torch.no_grad()
def counterfactuals(model, features, target, spec):
    """Cumulative interventions: rerun all children after replacing a parent.

    forward(teacher=...) uses GT as context but still reports head argmaxes.
    Replace the intervened decisions in a separate output before Flow/metrics,
    so the reported counterfactual is the action actually conditioned upon.
    Never call this function to choose, repair or execute a free prediction.
    """
    experiments = (
        ("gt_operation", ("operation",)),
        ("gt_operation_pointer", ("operation", "pointer")),
        ("gt_action", PARENTS[:4]),
        ("gt_all_parents", PARENTS),
        ("gt_all_parents_and_codes", PARENTS),
    )
    records = []
    for name, fields in experiments:
        teacher = {key: target[key] for key in fields}
        output = model(features, teacher=teacher)
        prediction = dict(output["pred"])
        prediction.update(teacher)
        fixed = list(fields)
        if name == "gt_all_parents_and_codes":
            for key in ("profile_codes", "distance_code"):
                prediction[key] = target[key]
                fixed.append(key)
        output = dict(output, pred=model.decode_prediction(prediction, features["scale"]))
        final = model.sample_flow(output)
        measured = compare(output, final, target, features["scale"], spec)
        records.append({"name": name, "gt_fields": fixed, "diagnostic_only": True,
                        "physical": measured["physical"], "tolerance": measured["tolerance"],
                        "effective_action_discrete": measured["discrete"],
                        "prediction": json_value(final)})
    return records


@torch.no_grad()
def bin_bounds(model, prediction, target, scale):
    """Physical interval reachable with the chosen codes and unchanged structure."""
    endpoints = []
    for sign in (-1, 1):
        value = dict(prediction)
        value["profile_residual_latent"] = torch.full_like(
            prediction["profile_residual_latent"], sign * model.profile_flow.integration_bound
        ).masked_fill(~prediction["profile_active_mask"].bool(), 0)
        value["distance_residual_latent"] = torch.full_like(
            prediction["distance_residual_latent"], sign * model.distance_flow.integration_bound)
        endpoints.append(model.decode_prediction(value, scale))
    result = {}
    for name, key, truth in (("profile", "profile_values", target["profile_values"]),
                             ("distance", "distance_mm", target["distance_mm"])):
        low = torch.minimum(endpoints[0][key], endpoints[1][key])
        high = torch.maximum(endpoints[0][key], endpoints[1][key])
        multiplier = scale.reshape((-1,) + (1,) * (truth.ndim - 1)) if name == "profile" else 1
        result[name] = {"low_mm": low * multiplier, "high_mm": high * multiplier,
                        "minimum_possible_error_mm": ((low - truth).clamp_min(0)
                            + (truth - high).clamp_min(0)) * multiplier}
    result["profile_shared_active_mask"] = target["profile_active_mask"].bool() & prediction["profile_active_mask"].bool()
    result["profile_missing_gt_slot_count"] = int((target["profile_active_mask"].bool()
                                                 & ~prediction["profile_active_mask"].bool()).sum())
    result["profile_comparable_geometry"] = bool(topology_matches(prediction, target).all()
                                                 and prediction["pointer"].eq(target["pointer"]).all())
    result["interpretation"] = "fixed_predicted_codes_and_structure; Profile UV slots are physical only with matching topology/frame"
    return result


def topk(logits, gt, vocabulary=None):
    probability, indices = logits.softmax(-1).topk(min(8, logits.shape[-1]), -1)
    return {"gt": int(gt), "gt_in_top8": bool(indices.eq(gt).any()),
            "candidates": [{"index": int(i), "probability": float(p),
                            **({"label": vocabulary[int(i)]} if vocabulary else {})}
                           for i, p in zip(indices, probability)]}


def case_details(model, output, final, target, scale, spec):
    """One-row, slot-aligned GT comparison; explicitly label frame mismatches."""
    if scale.numel() != 1:
        raise ValueError("case_details requires one row")
    bounds = bin_bounds(model, output["pred"], target, scale)
    decisions = {}
    for name, vocabulary in (("operation", spec["operations"]), ("pointer", None),
                             ("extent", spec["extent_types"]), ("direction", spec["direction_vocabulary"]),
                             ("profile_count", None), ("distance_code", None)):
        decisions[name] = {"predicted": int(final[name][0]),
                           **topk(output["logits"][name][0], target[name][0], vocabulary)}
    decisions["pointer"]["equivalent_positive_indices"] = target["pointer_positive_mask"][0].nonzero().flatten().tolist()
    hierarchy = []
    gt_masks, pred_masks = topology_masks(target), topology_masks(final)
    for name, level in (("loop_count", "profile"), ("loop_is_outer", "loop"),
                        ("curve_count", "loop"), ("curve_type", "curve"),
                        ("curve_normal_sign", "curve")):
        mask = gt_masks[level] | pred_masks[level]
        if name == "curve_normal_sign":
            mask &= target["curve_type"].ge(2) | final["curve_type"].ge(2)
        for index in mask[0].nonzero().tolist():
            pos = (0, *index)
            truth = target[name][pos]
            if name == "curve_normal_sign":
                truth = truth.lt(0).long()  # 0 → +1，1 → -1。
            vocabulary = spec["curve_type_vocabulary"] if name == "curve_type" else None
            hierarchy.append({"head": name, "parent_slot_indices": index,
                "gt_active": bool(gt_masks[level][pos]), "predicted_active": bool(pred_masks[level][pos]),
                "predicted": int(final[name][pos]), "gt_value": int(target[name][pos]),
                "top8": topk(output["logits"][name][pos], truth, vocabulary)})
    slots = []
    for index in target["profile_active_mask"][0].nonzero().tolist():
        pos = (0, *index)
        pred_active = bool(final["profile_active_mask"][pos])
        slots.append({"profile_loop_curve_slot": index, "slot_name": spec["geometry_slots"][index[-1]],
            "predicted_slot_active": pred_active,
            "gt_code": int(target["profile_codes"][pos]), "predicted_code": int(final["profile_codes"][pos]),
            "top8": topk(output["logits"]["profile_codes"][pos], target["profile_codes"][pos]),
            "gt_mm": float(target["profile_values"][pos] * scale[0]),
            "coarse_mm": float(output["pred"]["profile_values"][pos] * scale[0]),
            "final_mm": float(final["profile_values"][pos] * scale[0]),
            "bin_low_mm": float(bounds["profile"]["low_mm"][pos]) if pred_active else None,
            "bin_high_mm": float(bounds["profile"]["high_mm"][pos]) if pred_active else None,
            "bin_error_floor_mm": float(bounds["profile"]["minimum_possible_error_mm"][pos]) if pred_active else None})
    shared = bounds["profile_shared_active_mask"]
    floors = bounds["profile"]["minimum_possible_error_mm"][shared]
    return {"global_decisions": decisions, "hierarchy_decisions": hierarchy, "profile_slots": slots,
        "profile_bin_diagnostic": {
            "geometry_comparable": bounds["profile_comparable_geometry"],
            "missing_gt_slots": bounds["profile_missing_gt_slot_count"],
            "shared_slots": int(shared.sum()), "shared_slots_error_floor_above_0_5_mm": int((floors > .5).sum()),
            "shared_slot_max_error_floor_mm": float(floors.max()) if floors.numel() else None,
            "interpretation": bounds["interpretation"]},
        "distance_mm": {"gt": float(target["distance_mm"][0]),
            "coarse": float(output["pred"]["distance_mm"][0]), "final": float(final["distance_mm"][0]),
            "bin_low": float(bounds["distance"]["low_mm"][0]),
            "bin_high": float(bounds["distance"]["high_mm"][0]),
            "bin_error_floor": float(bounds["distance"]["minimum_possible_error_mm"][0])}}
