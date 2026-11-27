"""Separate scalar classification, complete actions and physical residual errors."""

import torch

from .quantizer import topology_masks


def _row_all(value):
    return value.reshape(value.shape[0], -1).all(-1)


def _rate(value):
    return float(value.float().mean()) if value.numel() else 0.0


def topology_components(pred, target):
    """Compare each level only where its target parent is active.

    Parent counts independently detect extra/missing branches, so arbitrary
    values in absent profiles, loops and curves never penalize a child head.
    """
    batch = target["operation"].shape[0]
    masks = topology_masks(target)
    components = {"profile_count": pred["profile_count"].eq(target["profile_count"])}
    for name, mask in (("loop_count", masks["profile"]), ("curve_count", masks["loop"]),
                       ("curve_type", masks["curve"])):
        components[name] = _row_all(pred[name].eq(target[name]) | ~mask)
    if "loop_is_outer" in pred and "loop_is_outer" in target:
        components["loop_is_outer"] = _row_all(pred["loop_is_outer"].eq(target["loop_is_outer"]) | ~masks["loop"])
    if "curve_normal_sign" in pred and "curve_normal_sign" in target:
        curved = masks["curve"] & target["curve_type"].ge(2)
        components["curve_normal_sign"] = _row_all(pred["curve_normal_sign"].eq(target["curve_normal_sign"]) | ~curved)
    match = torch.ones(batch, dtype=torch.bool, device=target["operation"].device)
    for value in components.values():
        match &= value
    return components, match


def topology_matches(pred, target):
    _, match = topology_components(pred, target)
    return match


def prediction_validity(pred, *, executor_spec=None):
    """Diagnose discrete constraints on predictions, without repairing them.

    These necessary conditions are weaker than compile/kernel success: they
    cannot establish containment, nonintersections, positive area or a valid
    support plane. Padding is excluded by the predicted counts, not by GT.
    """
    kinds = pred["curve_type"]
    _, profiles, loops, curves = kinds.shape
    device = kinds.device
    profile = torch.arange(profiles, device=device)[None, :] < pred["profile_count"][:, None]
    loop = profile[..., None] & (torch.arange(loops, device=device)[None, None, :] < pred["loop_count"][..., None])
    curve = loop[..., None] & (torch.arange(curves, device=device)[None, None, None, :] < pred["curve_count"][..., None])
    profile_valid = pred["profile_count"].ge(1) & pred["profile_count"].le(profiles)
    loop_count_ok = pred["loop_count"].ge(1) & pred["loop_count"].le(loops)
    loop_slot = torch.arange(loops, device=device)[None, None, :] < pred["loop_count"][..., None]
    loop_valid = (~profile[..., None]) | (~loop_slot) | (loop_count_ok[..., None])
    curve_valid = pred["curve_count"].ge(1) & pred["curve_count"].le(curves)
    count_valid = profile_valid & _row_all((~profile) | loop_count_ok) & _row_all(curve_valid | ~loop)
    roles = pred["loop_is_outer"]
    outer_per_profile = (roles.eq(1) & loop).sum(-1)
    role_valid = (roles.eq(0) | roles.eq(1) | ~loop).all(-1)
    active_loops_count_valid = loop_count_ok
    per_profile_outer = (~profile) | (outer_per_profile.eq(1) & role_valid & active_loops_count_valid)
    exactly_one_outer = profile_valid & _row_all(per_profile_outer)
    # With shared endpoints, a single Line/Arc degenerates, and two Lines
    # retrace the same segment. Circles must occupy a loop by themselves.
    single_circle = pred["curve_count"].eq(1) & (kinds.eq(2) & curve).sum(-1).eq(1)
    line_or_arc = (kinds.eq(1) | kinds.eq(3) | ~curve).all(-1)
    has_arc = (kinds.eq(3) & curve).any(-1)
    multiple = pred["curve_count"].ge(2) & line_or_arc & (pred["curve_count"].ne(2) | has_arc)
    composition_valid = count_valid & _row_all((single_circle | multiple) | ~loop)
    decisions = {"nonempty_counts_within_capacity": count_valid,
                 "exactly_one_outer_per_profile": exactly_one_outer,
                 "curve_composition_valid": composition_valid}
    if executor_spec is not None:
        operations = executor_spec["operations"]
        extents = executor_spec["extent_types"]
        op_supported = torch.zeros_like(profile_valid)
        extent_supported = torch.zeros_like(profile_valid)
        for index, name in enumerate(operations):
            if name in ("JoinFeatureOperation", "CutFeatureOperation"):
                op_supported |= pred["operation"].eq(index)
        for index, name in enumerate(extents):
            if name == "OneSideFeatureExtentType":
                extent_supported |= pred["extent"].eq(index)
        feature_supported = op_supported & extent_supported & (pred["direction"].eq(1) | pred["direction"].eq(2))
        decisions["executor_feature_supported"] = feature_supported
        decisions["discrete_executor_contract"] = feature_supported & exactly_one_outer & composition_valid
    return {**{name + "_rate": _rate(value) for name, value in decisions.items()},
            "interpretation": "prediction_only_necessary_conditions_not_compile_or_kernel_success",
            "per_task": [{name: bool(value[i]) for name, value in decisions.items()}
                         for i in range(kinds.shape[0])]}


def raw_head_metrics(output, target):
    """Measure logits before semantic masks/repairs when explicitly provided."""
    raw = output.get("raw_logits")
    if raw is None:
        return {"available": False}
    masks = topology_masks(target)
    all_rows = torch.ones_like(target["operation"], dtype=torch.bool)
    active = {"operation": all_rows, "pointer": all_rows, "extent": all_rows,
              "direction": all_rows, "profile_count": all_rows,
              "loop_count": masks["profile"], "loop_is_outer": masks["loop"],
              "curve_count": masks["loop"], "curve_type": masks["curve"],
              "curve_normal_sign": masks["curve"] & target["curve_type"].ge(2)}
    result = {"available": True, "conditioning": "same_parent_context_as_reported_output",
              "accuracy": {}, "task_exact": {}, "raw_to_decoded_changes": {}}
    for name, mask in active.items():
        if name not in raw:
            continue
        decision = raw[name].argmax(-1)
        if name == "curve_normal_sign":
            decision = 1 - 2 * decision
        equal = decision.eq(target[name])
        if name == "pointer" and "pointer_positive_mask" in target:
            equal = target["pointer_positive_mask"].gather(1, decision[:, None]).squeeze(1).bool()
        result["accuracy"][name] = _rate(equal[mask])
        result["task_exact"][name] = _rate(_row_all(equal | ~mask))
        result["raw_to_decoded_changes"][name] = int((decision.ne(output["pred"][name]) & mask).sum())
    return result


def discrete_metrics(output, target, *, executor_spec=None):
    pred, logits = output["pred"], output["logits"]
    operation = pred["operation"] == target["operation"]
    pointer_positive = target.get("pointer_positive_mask")
    pointer = (pred["pointer"] == target["pointer"] if pointer_positive is None else
               pointer_positive.gather(1, pred["pointer"][:, None]).squeeze(1).bool())
    direction = pred["direction"] == target["direction"]
    extent = pred["extent"] == target["extent"]
    distance_code = pred["distance_code"] == target["distance_code"]
    components, topology = topology_components(pred, target)
    active = target["profile_active_mask"].bool()
    code_equal = pred["profile_codes"] == target["profile_codes"]
    slots_exact = _row_all(code_equal | ~active)
    codes_exact = slots_exact & topology
    feature_skeleton = operation & pointer & direction & extent
    skeleton = feature_skeleton & topology
    distance_module = direction & extent & distance_code
    complete = skeleton & slots_exact & distance_code
    result = {
        "tasks": int(operation.numel()),
        "operation_accuracy": _rate(operation), "pointer_accuracy": _rate(pointer),
        "pair_accuracy": _rate(operation & pointer),
        "topology_exact": _rate(topology), "direction_accuracy": _rate(direction),
        "extent_accuracy": _rate(extent),
        "distance_fsq_accuracy": _rate(distance_code),
        "profile_fsq_slot_exact": _rate(slots_exact),
        "profile_fsq_exact_with_topology": _rate(codes_exact),
        "feature_skeleton_exact": _rate(feature_skeleton),
        "skeleton_exact": _rate(skeleton),
        "profile_module_exact": _rate(codes_exact),
        "distance_module_exact": _rate(distance_module),
        "whole_action_discrete_exact": _rate(complete),
        "complete_discrete_exact": _rate(complete),
        "grammar_constrained": bool(output.get("grammar_constrained", False)),
        "deterministic_fields": list(output.get("deterministic_fields", [])),
        "decode_policy": output.get("decode_policy", "unspecified"),
        "prediction_validity": prediction_validity(pred, executor_spec=executor_spec),
        "raw_head_decisions": raw_head_metrics(output, target),
        "profile_scalar_slots": int(active.sum()),
        # This slot-aligned diagnostic is meaningful on GT topology. On free
        # output report it together with the topology gate, never as CAD success.
        "profile_fsq_slot_accuracy": _rate(code_equal[active]),
        "profile_bin_mae": _rate((pred["profile_codes"] - target["profile_codes"]).abs()[active]),
        "distance_bin_mae": float((pred["distance_code"] - target["distance_code"]).abs().float().mean()),
        "per_task": [{"operation": bool(operation[i]), "pointer": bool(pointer[i]),
                      "extent": bool(extent[i]), "direction": bool(direction[i]),
                      "topology": bool(topology[i]), "profile_codes_with_topology": bool(codes_exact[i]),
                      "profile_codes_slot_exact": bool(slots_exact[i]), "distance_code": bool(distance_code[i]),
                      "feature_skeleton": bool(feature_skeleton[i]), "skeleton": bool(skeleton[i]),
                      "whole_action_discrete": bool(complete[i]),
                      **{name: bool(value[i]) for name, value in components.items()}}
                     for i in range(operation.numel())],
    }
    result.update({name + "_exact": _rate(value) for name, value in components.items()})
    repair = output.get("context", {}).get("curve_type_grammar_repair_mask")
    if repair is not None:
        result["curve_type_grammar_repairs"] = int(repair.sum())
    curve_logits = logits.get("curve_type")
    if curve_logits is not None:
        curve_mask = topology_masks(target)["curve"]
        raw_equal = curve_logits.argmax(-1).eq(target["curve_type"])
        result["curve_type_before_grammar_repair_accuracy"] = _rate(raw_equal[curve_mask])
        result["curve_type_before_grammar_repair_exact"] = _rate(_row_all(raw_equal | ~curve_mask))
    for name, label, mask in (
        ("profile_codes", target["profile_codes"], active),
        ("distance_code", target["distance_code"], torch.ones_like(distance_code)),
    ):
        value = logits.get(name)
        if value is not None:
            covered = value.topk(min(8, value.shape[-1]), dim=-1).indices.eq(label[..., None]).any(-1)
            result[name + "_scalar_top8"] = _rate(covered[mask])
    return result


def physical_metrics(coarse, final, target, scale):
    scale = scale.reshape(-1)
    profile_scale = scale.reshape((-1,) + (1,) * (target["profile_values"].ndim - 1))
    active = target["profile_active_mask"].bool()
    profile_coarse = (coarse["profile_values"] - target["profile_values"]).abs() * profile_scale
    profile_final = (final["profile_values"] - target["profile_values"]).abs() * profile_scale
    denominator = active.reshape(active.shape[0], -1).sum(-1).clamp_min(1)
    coarse_rows = (profile_coarse * active).reshape(active.shape[0], -1).sum(-1) / denominator
    final_rows = (profile_final * active).reshape(active.shape[0], -1).sum(-1) / denominator
    coarse_max = profile_coarse.masked_fill(~active, 0).flatten(1).amax(1)
    final_max = profile_final.masked_fill(~active, 0).flatten(1).amax(1)
    gt_distance = target["distance_mm"].reshape(-1)
    distance_coarse = (coarse["distance_mm"].reshape(-1) - gt_distance).abs()
    distance_final = (final["distance_mm"].reshape(-1) - gt_distance).abs()
    return {
        "profile_coarse_mae_mm": _rate(profile_coarse[active]),
        "profile_final_mae_mm": _rate(profile_final[active]),
        "profile_coarse_task_mean_mae_mm": float(coarse_rows.mean()),
        "profile_final_task_mean_mae_mm": float(final_rows.mean()),
        "profile_final_max_error_mm": float(profile_final[active].max()) if active.any() else 0.0,
        "distance_coarse_mae_mm": float(distance_coarse.mean()),
        "distance_final_mae_mm": float(distance_final.mean()),
        "distance_final_max_error_mm": float(distance_final.max()),
        "profile_tasks_improved": int((final_rows < coarse_rows).sum()),
        "distance_tasks_improved": int((distance_final < distance_coarse).sum()),
        "tasks": int(scale.numel()),
        "per_task": [{"profile_coarse_mae_mm": float(c), "profile_final_mae_mm": float(f),
                      "profile_coarse_max_error_mm": float(cm), "profile_final_max_error_mm": float(fm),
                      "distance_coarse_error_mm": float(dc), "distance_final_error_mm": float(df)}
                     for c, f, cm, fm, dc, df in zip(coarse_rows, final_rows, coarse_max, final_max,
                                                    distance_coarse, distance_final)],
    }
