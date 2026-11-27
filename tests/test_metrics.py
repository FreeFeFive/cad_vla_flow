import torch

from minimal_cad.metrics import discrete_metrics, physical_metrics, prediction_validity, topology_matches
from minimal_cad.quantizer import topology_masks


def _target():
    return {
        "operation": torch.tensor([1, 1]), "pointer": torch.tensor([0, 0]),
        "pointer_positive_mask": torch.tensor([[True, False], [True, False]]),
        "extent": torch.tensor([0, 0]), "direction": torch.tensor([1, 1]),
        "distance_code": torch.tensor([7, 7]), "profile_count": torch.ones(2, dtype=torch.long),
        "loop_count": torch.ones(2, 1, dtype=torch.long),
        "curve_count": torch.ones(2, 1, 1, dtype=torch.long),
        "curve_type": torch.tensor([[[[2, 0]]], [[[2, 0]]]]),
        "loop_is_outer": torch.ones(2, 1, 1, dtype=torch.long),
        "curve_normal_sign": torch.ones(2, 1, 1, 2, dtype=torch.long),
        "profile_codes": torch.zeros(2, 1, 1, 2, 5, dtype=torch.long),
        "profile_active_mask": torch.tensor([[[[[False, False, True, True, True], [False]*5]]]]).expand(2, -1, -1, -1, -1),
    }


def test_complete_gate_requires_extent_and_all_modules():
    target = _target()
    pred = {k: v.clone() for k, v in target.items()}
    assert discrete_metrics({"pred": pred, "logits": {}}, target)["complete_discrete_exact"] == 1
    pred["extent"][1] = 1
    result = discrete_metrics({"pred": pred, "logits": {}}, target)
    assert result["complete_discrete_exact"] == 0.5
    assert result["profile_scalar_slots"] == 6
    assert result["per_task"][1]["extent"] is False


def test_inactive_padding_does_not_affect_metrics_but_topology_does():
    target = _target()
    pred = {k: v.clone() for k, v in target.items()}
    pred["profile_codes"].masked_fill_(~target["profile_active_mask"], 63)
    pred["curve_type"][..., 1] = 3
    assert discrete_metrics({"pred": pred, "logits": {}}, target)["complete_discrete_exact"] == 1
    pred["curve_count"][0] = 2
    result = discrete_metrics({"pred": pred, "logits": {}}, target)
    assert result["profile_fsq_slot_accuracy"] == 1
    assert result["profile_fsq_exact_with_topology"] == 0.5


def test_physical_metrics_use_mm_and_active_denominators():
    target = _target()
    target["profile_values"] = torch.zeros_like(target["profile_codes"], dtype=torch.float)
    target["distance_mm"] = torch.tensor([-2., 10.])
    coarse = {"profile_values": torch.ones_like(target["profile_values"]),
              "distance_mm": torch.tensor([-1., 20.])}
    final = {"profile_values": coarse["profile_values"] * 0.25,
             "distance_mm": torch.tensor([-2., 12.])}
    value = physical_metrics(coarse, final, target, torch.tensor([10., 20.]))
    assert value["profile_coarse_mae_mm"] == 15
    assert value["profile_final_mae_mm"] == 3.75
    assert value["distance_coarse_mae_mm"] == 5.5
    assert value["distance_final_mae_mm"] == 1
    assert value["profile_tasks_improved"] == 2


def _hierarchical_target():
    target = _target()
    target.update(
        profile_count=torch.tensor([1, 2]),
        loop_count=torch.tensor([[1, 0], [2, 1]]),
        curve_count=torch.tensor([[[1, 0, 0], [0, 0, 0]], [[3, 1, 0], [1, 0, 0]]]),
        loop_is_outer=torch.tensor([[[1, 0, 0], [0, 0, 0]], [[1, 0, 0], [1, 0, 0]]]),
        curve_type=torch.zeros(2, 2, 3, 4, dtype=torch.long),
        curve_normal_sign=torch.ones(2, 2, 3, 4, dtype=torch.long),
        profile_codes=torch.zeros(2, 2, 3, 4, 5, dtype=torch.long),
    )
    target["curve_type"][0, 0, 0, 0] = 2
    target["curve_type"][1, 0, 0, :3] = torch.tensor([1, 3, 1])
    target["curve_type"][1, 0, 1, 0] = 2
    target["curve_type"][1, 1, 0, 0] = 2
    target["profile_active_mask"] = topology_masks(target)["geometry"]
    return target


def test_all_padding_levels_are_ignored_and_parent_counts_detect_extra_branches():
    target = _hierarchical_target()
    pred = {key: value.clone() for key, value in target.items()}
    masks = topology_masks(target)
    pred["loop_count"][~masks["profile"]] = 3
    pred["curve_count"][~masks["loop"]] = 4
    pred["loop_is_outer"][~masks["loop"]] = 1
    pred["curve_type"][~masks["curve"]] = 3
    pred["curve_normal_sign"][~masks["curve"]] = -1
    pred["profile_codes"][~masks["geometry"]] = 63
    result = discrete_metrics({"pred": pred, "logits": {}}, target)
    assert result["topology_exact"] == result["whole_action_discrete_exact"] == 1
    pred["loop_count"][0, 0] = 2
    result = discrete_metrics({"pred": pred, "logits": {}}, target)
    assert result["loop_count_exact"] == result["topology_exact"] == .5
    assert result["curve_count_exact"] == result["profile_fsq_slot_exact"] == 1
    assert result["profile_fsq_exact_with_topology"] == .5


def test_active_holes_signs_and_fsq_have_separate_module_metrics():
    target = _hierarchical_target()
    pred = {key: value.clone() for key, value in target.items()}
    pred["loop_is_outer"][1, 0, 1] = 1
    result = discrete_metrics({"pred": pred, "logits": {}}, target)
    assert result["loop_is_outer_exact"] == result["topology_exact"] == .5
    assert result["feature_skeleton_exact"] == result["profile_fsq_slot_exact"] == 1
    pred["loop_is_outer"] = target["loop_is_outer"].clone()
    pred["curve_normal_sign"][1, 0, 0, 0] = -1  # A Line has no normal-sign degree of freedom.
    assert topology_matches(pred, target).all()
    pred["curve_normal_sign"][1, 0, 0, 1] = -1
    assert topology_matches(pred, target).tolist() == [True, False]
    pred["curve_normal_sign"] = target["curve_normal_sign"].clone()
    pred["profile_codes"][1, 0, 0, 1, 2] = 1
    result = discrete_metrics({"pred": pred, "logits": {}}, target)
    assert result["topology_exact"] == result["skeleton_exact"] == 1
    assert result["profile_fsq_slot_exact"] == result["profile_module_exact"] == .5
    assert result["whole_action_discrete_exact"] == result["complete_discrete_exact"] == .5
    assert result["distance_module_exact"] == 1


def test_grammar_repair_is_not_reported_as_raw_classification_success():
    target = _hierarchical_target()
    logits = torch.nn.functional.one_hot(target["curve_type"], 4).float() * 10
    logits[1, 0, 0, 1] = torch.tensor([0., 10., 0., 0.])  # Raw prediction is Line; grammar chooses Arc.
    repaired = torch.zeros_like(target["curve_type"], dtype=torch.bool)
    repaired[1, 0, 0, 1] = True
    output = {"pred": target, "logits": {"curve_type": logits}, "grammar_constrained": True,
              "deterministic_fields": ["loop_is_outer"],
              "context": {"curve_type_grammar_repair_mask": repaired}}
    result = discrete_metrics(output, target)
    assert result["curve_type_exact"] == result["whole_action_discrete_exact"] == 1
    assert result["curve_type_before_grammar_repair_exact"] == .5
    assert result["curve_type_before_grammar_repair_accuracy"] < 1
    assert result["curve_type_grammar_repairs"] == 1
    assert result["grammar_constrained"]
    assert result["deterministic_fields"] == ["loop_is_outer"]


EXECUTOR_SPEC = {
    "operations": ["UNKNOWN", "NewBodyFeatureOperation", "JoinFeatureOperation",
                   "CutFeatureOperation", "IntersectFeatureOperation"],
    "extent_types": ["UNKNOWN", "OneSideFeatureExtentType", "TwoSidesFeatureExtentType",
                     "SymmetricFeatureExtentType"],
}


def test_predicted_validity_rejects_unsupported_action_without_replacing_it():
    pred = _hierarchical_target()
    pred["operation"][:] = 2
    pred["extent"][:] = 1
    valid = prediction_validity(pred, executor_spec=EXECUTOR_SPEC)
    assert valid["discrete_executor_contract_rate"] == 1
    pred["operation"][0] = 4
    pred["extent"][1] = 2
    before = {name: value.clone() for name, value in pred.items()}
    invalid = prediction_validity(pred, executor_spec=EXECUTOR_SPEC)
    assert invalid["executor_feature_supported_rate"] == 0
    assert invalid["discrete_executor_contract_rate"] == 0
    assert invalid["curve_composition_valid_rate"] == 1
    assert "not_compile_or_kernel_success" in invalid["interpretation"]
    assert all(torch.equal(value, before[name]) for name, value in pred.items())


def test_predicted_outer_roles_ignore_padding_and_accept_nonfirst_outer():
    pred = _hierarchical_target()
    pred["loop_is_outer"][1, 0, :2] = torch.tensor([0, 1])
    masks = topology_masks(pred)
    pred["loop_is_outer"][~masks["loop"]] = 1
    assert prediction_validity(pred)["exactly_one_outer_per_profile_rate"] == 1
    pred["loop_is_outer"][1, 0, 0] = 1
    assert prediction_validity(pred)["exactly_one_outer_per_profile_rate"] == .5


def test_curve_composition_diagnostic_catches_unsupported_closed_loops():
    pred = _hierarchical_target()
    pred["curve_type"][0, 0, 0, 0] = 1  # One Line closes onto itself.
    pred["curve_count"][1, 0, 0] = 2
    pred["curve_type"][1, 0, 0, :2] = 1  # Two Lines retrace one segment.
    assert prediction_validity(pred)["curve_composition_valid_rate"] == 0
    pred["curve_type"][0, 0, 0, 0] = 0  # PAD cannot hide an active child.
    pred["curve_type"][1, 0, 0, 0] = 2  # Circle cannot accompany another curve.
    assert prediction_validity(pred)["curve_composition_valid_rate"] == 0
    pred["profile_count"][0] = 0
    pred["loop_count"][1, 0] = 0
    result = prediction_validity(pred)
    assert result["nonempty_counts_within_capacity_rate"] == 0
    assert result["exactly_one_outer_per_profile_rate"] == 0
    assert result["curve_composition_valid_rate"] == 0


def test_raw_metrics_explicitly_distinguish_masks_from_learned_decisions():
    target = _hierarchical_target()
    raw_curve = torch.nn.functional.one_hot(target["curve_type"], 4).float() * 10
    raw_curve[1, 0, 0, 1] = torch.tensor([0., 10., 0., 0.])
    role_logits = torch.nn.functional.one_hot(target["loop_is_outer"], 2).float() * 10
    output = {"pred": target, "logits": {},
              "raw_logits": {"curve_type": raw_curve, "loop_is_outer": role_logits},
              "grammar_constrained": False, "deterministic_fields": [],
              "decode_policy": "autonomous_v3_no_semantic_override"}
    result = discrete_metrics(output, target)
    raw = result["raw_head_decisions"]
    assert result["whole_action_discrete_exact"] == 1
    assert raw["task_exact"]["curve_type"] == .5
    assert raw["raw_to_decoded_changes"]["curve_type"] == 1
    assert raw["accuracy"]["loop_is_outer"] == 1
    assert not result["grammar_constrained"]
    assert result["deterministic_fields"] == []
    assert result["decode_policy"] == "autonomous_v3_no_semantic_override"


def test_raw_normal_sign_logits_use_the_same_label_encoding_as_model():
    target = _hierarchical_target()
    target["curve_normal_sign"][1, 0, 0, 1] = -1
    encoded = (1 - target["curve_normal_sign"]) // 2
    raw = torch.nn.functional.one_hot(encoded, 2).float() * 10
    result = discrete_metrics({"pred": target, "logits": {},
                               "raw_logits": {"curve_normal_sign": raw}}, target)
    assert result["raw_head_decisions"]["accuracy"]["curve_normal_sign"] == 1
    assert result["raw_head_decisions"]["raw_to_decoded_changes"]["curve_normal_sign"] == 0
