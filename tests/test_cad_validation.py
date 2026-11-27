"""Compiler boundary tests with synthetic predictions, never model scores."""
import copy
import json
import math

import pytest
import torch

from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ
from cad_vla_flow.profile_geometry_fsq import ProfileGeometryFSQ
from cad_vla_flow.profile_schema import SupportPlane
from minimal_cad.cad_validation import (
    DEFAULT_THRESHOLDS, compile_prediction, execute_prediction, prediction_to_schema,
    quality_from_execution, verify_binding,
)
from minimal_cad.quantizer import Quantizers


def fixture_prediction(kind="line"):
    q = Quantizers({"schema": "cad_vla_flow.profile_geometry_fsq.v1",
        "slot_kinds": ["signed", "signed", "signed", "signed", "positive"],
        "bin_count": 64, "max_normalized_magnitude": 4.0,
        "latent_contraction": 0.999755859375},
        {"schema": "cad_vla_flow.ordered_magnitude_fsq.v1", "bin_count": 64,
         "max_magnitude_ratio": 32.0, "latent_contraction": 0.999755859375})
    config = {"spec": {"profile_contract": q.profile.to_dict(),
        "distance_contract": q.distance.to_dict(),
        "operations": ["JoinFeatureOperation", "CutFeatureOperation"],
        "extent_types": ["OneSideFeatureExtentType"]}}
    values = torch.zeros(1, 1, 8, 5)
    active = torch.zeros_like(values, dtype=torch.bool)
    types = torch.zeros(1, 1, 8, dtype=torch.long)
    if kind == "circle":
        count = 1
        types[0, 0, 0] = 2
        values[0, 0, 0, 2:] = torch.tensor([0.12, -0.15, 0.1])
        active[0, 0, 0, 2:] = True
    elif kind == "arc":
        count = 2
        types[0, 0, :2] = torch.tensor([3, 1])
        values[0, 0, 0, :4] = torch.tensor([-0.1, 0.03, 0.01, 0.14])
        values[0, 0, 1, :2] = torch.tensor([0.12, 0.03])
        active[0, 0, :2, :2] = True
        active[0, 0, 0, 2:4] = True
    else:
        count = 4
        types[0, 0, :4] = 1
        values[0, 0, :4, :2] = torch.tensor([[-0.15, -0.1], [0.2, -0.1],
                                           [0.2, 0.2], [-0.15, 0.2]])
        active[0, 0, :4, :2] = True
    encoded = q.profile.encode_torch(values, q.profile.slot_kinds, active)
    distance = q.distance.encode_magnitude(3.0, scale_mm=20.0)
    prediction = {"operation": torch.tensor(0), "pointer": torch.tensor(0),
        "extent": torch.tensor(0), "direction": torch.tensor(1),
        "distance_code": torch.tensor(distance.code),
        "distance_residual_latent": torch.tensor(distance.atanh_latent),
        "distance_mm": torch.tensor(3.0), "profile_count": torch.tensor(1),
        "loop_count": torch.tensor([1]), "curve_count": torch.tensor([[count]]),
        "loop_is_outer": torch.tensor([[True]]), "curve_type": types,
        "curve_normal_sign": torch.ones_like(types), "profile_codes": encoded.codes,
        "profile_residual_latent": encoded.residual_latent,
        "profile_values": q.decode_profile(encoded.codes, encoded.residual_latent, active),
        "profile_active_mask": active}
    plane = SupportPlane.from_origin_normal((0, 0, 0), (0, 0, 1)).to_dict()
    second = SupportPlane.from_origin_normal((0, 0, 7), (0, 0, 1)).to_dict()
    record = {"features": {}, "targets": {"deliberately_not_read": object()},
        "metadata": {"sample_id": "synthetic_boundary_test", "scale_mm": 20.0,
        "entities": [{"stable_id": "face:0", "entity_type": "face"},
                     {"stable_id": "face:1", "entity_type": "face"}],
        "candidate_planes": [plane, second], "profile_pointer_plane": second,
        "profile_schema_json": {"deliberately_not_read": object()}}}
    return record, prediction, config


@pytest.mark.parametrize("kind", ["line", "circle", "arc"])
def test_public_strict_compiler_accepts_real_decoded_geometry(kind):
    record, prediction, config = fixture_prediction(kind)
    compiled, ir, schema = compile_prediction(record, prediction, config)
    verify_binding(compiled, ir)
    assert compiled.profile_specs
    assert "profile_geometry_fsq_provenance" not in compiled.diagnostics
    assert schema.source["oracle"] is False
    assert compiled.cad_action["extent_one"]["distance"]["value"] == pytest.approx(3, abs=.001)


def test_only_predicted_pointer_selects_input_plane():
    record, prediction, config = fixture_prediction()
    first, _, _ = compile_prediction(record, prediction, config)
    prediction["pointer"] = torch.tensor(1)
    second, _, _ = compile_prediction(record, prediction, config)
    assert first.profile_specs != second.profile_specs
    record["targets"] = {"anything": "must not affect geometry"}
    record["metadata"]["profile_pointer_plane"] = None
    record["metadata"]["profile_schema_json"] = None
    repeated, _, _ = compile_prediction(record, prediction, config)
    assert second.profile_specs == repeated.profile_specs


def test_values_cannot_bypass_the_code_and_residual():
    record, prediction, config = fixture_prediction()
    prediction["profile_values"][0, 0, 0, 0] += 0.2
    with pytest.raises(ValueError, match="FSQ code/residual"):
        prediction_to_schema(record, prediction, config)


def test_post_compile_tampering_is_rejected():
    record, prediction, config = fixture_prediction()
    compiled, ir, _ = compile_prediction(record, prediction, config)
    changed = copy.deepcopy(compiled)
    changed.cad_action["extent_one"]["distance"]["value"] += 1
    with pytest.raises(ValueError, match="binding changed"):
        verify_binding(changed, ir)


def test_topology_cannot_borrow_target_masks():
    record, prediction, config = fixture_prediction()
    prediction["profile_active_mask"][0, 0, 0, 2] = True
    with pytest.raises(ValueError, match="active mask"):
        prediction_to_schema(record, prediction, config)


def test_evaluation_requires_kernel_and_body_count_evidence():
    execution = {"executed": True, "solid_valid": True, "output_step": "synthetic.step",
        "metrics": {"kernel_metric_available": True, "point_chamfer_norm": 0.0,
        "volume_rel_error": 0.0, "area_rel_error": 0.0,
        "kernel_symmetric_difference_rel_change": 0.0, "point_fscore_2pct": 1.0,
        "serialized_result_body_count": 1, "serialized_target_body_count": 1}}
    assert quality_from_execution(execution, DEFAULT_THRESHOLDS)["success"]
    execution["metrics"]["serialized_result_body_count"] = 2
    assert not quality_from_execution(execution, DEFAULT_THRESHOLDS)["success"]
    execution["metrics"]["serialized_result_body_count"] = 1
    execution["metrics"]["kernel_metric_available"] = False
    assert not quality_from_execution(execution, DEFAULT_THRESHOLDS)["success"]


def sketch_prediction():
    """Two disjoint profiles, one twelve-line boundary and two circular holes."""
    record, prediction, config = fixture_prediction()
    config["spec"].update(max_profiles=2, max_loops=3, max_curves=16)
    values = torch.zeros(2, 3, 16, 5)
    active = torch.zeros_like(values, dtype=torch.bool)
    types = torch.zeros(2, 3, 16, dtype=torch.long)
    for ci in range(12):
        angle = ci * 2 * math.pi / 12
        values[0, 0, ci, :2] = torch.tensor([-.4 + .3 * math.cos(angle), .3 * math.sin(angle)])
    types[0, 0, :12] = 1
    active[0, 0, :12, :2] = True
    for li, x in ((1, -.52), (2, -.28)):
        types[0, li, 0] = 2
        values[0, li, 0, 2:] = torch.tensor([x, 0., .05])
        active[0, li, 0, 2:] = True
    types[1, 0, 0] = 2
    values[1, 0, 0, 2:] = torch.tensor([.4, 0., .2])
    active[1, 0, 0, 2:] = True
    quantizers = Quantizers(config["spec"]["profile_contract"], config["spec"]["distance_contract"])
    encoded = quantizers.profile.encode_torch(values, quantizers.profile.slot_kinds, active)
    prediction.update(profile_count=torch.tensor(2), loop_count=torch.tensor([3, 1]),
        curve_count=torch.tensor([[12, 1, 1], [1, 0, 0]]),
        loop_is_outer=torch.tensor([[1, 0, 0], [1, 0, 0]]), curve_type=types,
        curve_normal_sign=torch.ones_like(types), profile_active_mask=active,
        profile_codes=encoded.codes, profile_residual_latent=encoded.residual_latent,
        profile_values=quantizers.decode_profile(encoded.codes, encoded.residual_latent, active))
    return record, prediction, config


def test_multi_profile_holes_share_one_sketch_plane_and_feature():
    record, prediction, config = sketch_prediction()
    prediction["pointer"] = torch.tensor(1)
    prediction["operation"] = torch.tensor(1)
    compiled, ir, schema = compile_prediction(record, prediction, config)
    assert len(schema.profiles) == 2
    assert [len(p.loops) for p in schema.profiles] == [3, 1]
    assert all(p.plane.to_dict() == record["metadata"]["candidate_planes"][1] for p in schema.profiles)
    assert compiled.cad_action["sketch_refs"] == ["minimal_sketch_0"]
    assert compiled.cad_action["profile_refs"] == ["minimal_profile_0", "minimal_profile_1"]
    assert compiled.cad_action["operation"] == "CutFeatureOperation"
    assert compiled.cad_action["extent_one"]["distance"]["value"] == pytest.approx(3)
    assert [len(p["loops"]) for p in compiled.profile_specs] == [3, 1]
    proof = compiled.diagnostics["minimal_fsq_provenance"]
    assert proof["decoded_geometry_validation"]["hole_count"] == 2
    assert proof["compiled_geometry_validation"]["hole_count"] == 2
    assert proof["active_scalar_count"] == 33
    verify_binding(compiled, ir)


def test_active_counts_follow_prediction_without_truncation():
    record, prediction, config = sketch_prediction()
    prediction["curve_count"][0, 0] = 17
    with pytest.raises(ValueError, match=r"profiles\[0\].loops\[0\].curve_count"):
        prediction_to_schema(record, prediction, config)
    prediction["curve_count"][0, 0] = 12
    config["spec"]["max_curves"] = 8
    with pytest.raises(ValueError, match="capacity shape"):
        prediction_to_schema(record, prediction, config)


@pytest.mark.parametrize("roles", [[[0, 0, 0], [1, 0, 0]], [[1, 1, 0], [1, 0, 0]]])
def test_each_profile_requires_exactly_one_predicted_outer(roles):
    record, prediction, config = sketch_prediction()
    prediction["loop_is_outer"] = torch.tensor(roles)
    with pytest.raises(ValueError, match="exactly one outer"):
        prediction_to_schema(record, prediction, config)


def test_nurbs_is_explicitly_rejected_before_decode():
    record, prediction, config = sketch_prediction()
    prediction["curve_type"][1, 0, 0] = 4
    with pytest.raises(ValueError, match="NURBS is out of scope"):
        prediction_to_schema(record, prediction, config)


def test_outer_loop_need_not_be_the_first_predicted_loop():
    record, prediction, config = sketch_prediction()
    for field in ("loop_is_outer", "curve_count", "curve_type", "curve_normal_sign", "profile_codes",
                  "profile_residual_latent", "profile_active_mask", "profile_values"):
        prediction[field][0] = prediction[field][0, torch.tensor([1, 0, 2])]
    compiled, _, schema = compile_prediction(record, prediction, config)
    assert [loop.is_outer for loop in schema.profiles[0].loops] == [False, True, False]
    assert [loop["is_outer"] for loop in compiled.profile_specs[0]["loops"]] == [False, True, False]
    # Targets remain in the original outer-first order and must not supply the
    # role or reorder the actual prediction.
    record["targets"] = {"loop_is_outer": torch.tensor([[1, 0, 0], [1, 0, 0]])}
    repeated, _, _ = compile_prediction(record, prediction, config)
    assert repeated.profile_specs == compiled.profile_specs


def test_every_curve_junction_uses_the_next_predicted_start():
    record, prediction, config = sketch_prediction()
    schema, _ = prediction_to_schema(record, prediction, config)
    curves = schema.profiles[0].loops[0].curves
    assert len(curves) == 12
    assert all(curve.end_uv == curves[(i + 1) % len(curves)].start_uv for i, curve in enumerate(curves))


@pytest.mark.parametrize("field", ["pointer", "operation", "distance_code"])
def test_fractional_discrete_tokens_are_not_silently_truncated(field):
    record, prediction, config = fixture_prediction()
    prediction[field] = torch.tensor(1.5)
    with pytest.raises(ValueError, match="finite integer token"):
        prediction_to_schema(record, prediction, config)


def test_actual_ir_pointer_and_enums_are_bound():
    record, prediction, config = sketch_prediction()
    compiled, ir, _ = compile_prediction(record, prediction, config)
    changed = copy.deepcopy(ir)
    changed.enums["operation"] = "CutFeatureOperation"
    with pytest.raises(ValueError, match="binding changed"):
        verify_binding(compiled, changed)
    changed = copy.deepcopy(ir)
    changed.pointers["SUPPORT_FACE_REF"] = []
    with pytest.raises(ValueError, match="binding changed"):
        verify_binding(compiled, changed)


def test_input_pointer_mask_is_respected():
    record, prediction, config = sketch_prediction()
    record["features"]["pointer_mask"] = torch.tensor([False, True])
    with pytest.raises(ValueError, match="masked out"):
        prediction_to_schema(record, prediction, config)


def test_quantization_may_not_silently_make_hole_touch_outer():
    record, prediction, config = fixture_prediction("circle")
    config["spec"].update(max_profiles=1, max_loops=2, max_curves=1)
    values = torch.tensor([[[[0., 0., 0., 0., .5]], [[0., 0., .400019, 0., .09998]]]])
    active = torch.zeros_like(values, dtype=torch.bool)
    active[..., 2:] = True
    q = Quantizers(config["spec"]["profile_contract"], config["spec"]["distance_contract"])
    encoded = q.profile.encode_torch(values, q.profile.slot_kinds, active)
    prediction.update(loop_count=torch.tensor([2]), curve_count=torch.tensor([[1, 1]]),
        loop_is_outer=torch.tensor([[1, 0]]), curve_type=torch.full((1, 2, 1), 2),
        curve_normal_sign=torch.ones(1, 2, 1, dtype=torch.long), profile_codes=encoded.codes,
        profile_residual_latent=encoded.residual_latent, profile_active_mask=active,
        profile_values=q.decode_profile(encoded.codes, encoded.residual_latent, active))
    prediction_to_schema(record, prediction, config)  # Raw decoded circles are strictly separated.
    with pytest.raises(ValueError, match="loop_intersection"):
        compile_prediction(record, prediction, config)


def test_compile_failure_saves_prediction_and_path_evidence(tmp_path):
    record, prediction, config = sketch_prediction()
    prediction["curve_type"][1, 0, 0] = 4
    output = tmp_path / "invalid_curve"
    result = execute_prediction(record, prediction, output, config)
    assert result["stage"] == "compile_failed" and result["success"] is False
    assert result["failure_stage"] == "prediction_decode_or_compile"
    assert "profiles[1].loops[0]" in result["error"]
    assert len(result["prediction_sha256"]) == 64
    assert json.loads((output / "result.json").read_text()) == result
    saved = json.loads((output / "prediction.json").read_text())
    assert saved["curve_type"][1][0][0] == 4
    assert result["prediction_path"] == str(output / "prediction.json")


@pytest.mark.parametrize("operation", [0, 1])
@pytest.mark.parametrize("direction,distance", [(1, 3.0), (2, -3.0)])
def test_supported_operation_and_signed_direction_are_not_rewritten(operation, direction, distance):
    record, prediction, config = fixture_prediction()
    prediction.update(operation=torch.tensor(operation), direction=torch.tensor(direction),
                      distance_mm=torch.tensor(distance))
    compiled, ir, _ = compile_prediction(record, prediction, config)
    assert compiled.cad_action["operation"] == config["spec"]["operations"][operation]
    assert compiled.cad_action["extent_one"]["distance"]["value"] == pytest.approx(distance)
    assert ir.enums["direction"] == ("PLUS" if direction == 1 else "MINUS")


@pytest.mark.parametrize("field,value,message", [
    ("operation", 2, "operation NewBodyFeatureOperation outside admitted executor contract"),
    ("extent", 1, "extent SymmetricFeatureExtentType outside admitted executor contract"),
    ("direction", 3, r"direction PLUS \(1\) or MINUS \(2\); got 3"),
])
def test_unsupported_semantics_fail_before_geometry_and_save_original_prediction(tmp_path, field, value, message):
    record, prediction, config = fixture_prediction()
    config["spec"]["operations"].append("NewBodyFeatureOperation")
    config["spec"]["extent_types"].append("SymmetricFeatureExtentType")
    prediction[field] = torch.tensor(value)
    # Conflicting invalid geometry must not obscure unsupported action semantics.
    prediction["profile_codes"] = torch.tensor([1])
    original = copy.deepcopy(prediction)
    with pytest.raises(ValueError, match=message):
        prediction_to_schema(record, prediction, config)
    output = tmp_path / field
    result = execute_prediction(record, prediction, output, config)
    assert result["stage"] == "compile_failed" and not result["success"]
    assert result["failure_stage"] == "prediction_decode_or_compile"
    saved = json.loads((output / "prediction.json").read_text())
    assert saved[field] == value
    assert saved["profile_codes"] == [1]
    assert all(torch.equal(prediction[key], before) for key, before in original.items())


@pytest.mark.parametrize("kind,count,error", [
    ("single_line", 1, "Line3D endpoints must be distinct"),
    ("two_lines", 2, "self_intersection"),
    ("mixed_circle", 4, "Circle must be the sole curve"),
])
def test_invalid_curve_choices_are_rejected_without_automatic_repair(tmp_path, kind, count, error):
    record, prediction, config = fixture_prediction()
    prediction["curve_count"][0, 0] = count
    prediction["curve_type"][0, 0, count:] = 0
    active = torch.zeros_like(prediction["profile_active_mask"])
    active[0, 0, :count, :2] = True
    if kind == "mixed_circle":
        prediction["curve_type"][0, 0, 0] = 2
        active[0, 0, 0, :2] = False
        active[0, 0, 0, 2:] = True
    q = Quantizers(config["spec"]["profile_contract"], config["spec"]["distance_contract"])
    values = prediction["profile_values"].masked_fill(~active, 0)
    if kind == "mixed_circle":
        values[0, 0, 0, 4] = .1
    encoded = q.profile.encode_torch(values, q.profile.slot_kinds, active)
    prediction.update(profile_codes=encoded.codes, profile_residual_latent=encoded.residual_latent,
                      profile_active_mask=active,
                      profile_values=q.decode_profile(encoded.codes, encoded.residual_latent, active))
    original = copy.deepcopy(prediction)
    output = tmp_path / kind
    result = execute_prediction(record, prediction, output, config)
    assert result["stage"] == "compile_failed" and not result["success"]
    assert error in result["error"]
    assert "compiled_action" not in result
    saved = json.loads((output / "prediction.json").read_text())
    assert saved["curve_type"] == original["curve_type"].tolist()
    assert saved["curve_count"] == original["curve_count"].tolist()
    assert all(torch.equal(prediction[key], before) for key, before in original.items())


def test_missing_execution_inputs_keep_compiled_audit(tmp_path):
    record, prediction, config = fixture_prediction()
    for name in ("current_step", "target_step", "current_point_path", "target_point_path"):
        record["metadata"][name] = str(tmp_path / name)
    output = tmp_path / "missing_inputs"
    result = execute_prediction(record, prediction, output, config)
    assert result["stage"] == "compiled" and result["success"] is False
    assert result["failure_stage"] == "execution_inputs"
    assert "CAD evaluation inputs missing" in result["error"]
    assert result["compiled_action"]["profile_specs"]
    assert (output / "result.json").is_file()
