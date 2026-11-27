"""Cross-representation geometry, threshold and denominator regressions."""
import copy
import math

import numpy as np
import pytest

from external_baselines.relaxed_metrics import (
    RelaxedInputError, ours_prediction_to_actions, score_parameter_actions,
    score_surface_points, summarize_scores,
)


def plane(origin=(0, 0, 0), u=(1, 0, 0), v=(0, 1, 0), n=(0, 0, 1)):
    return {"origin": list(origin), "axis_u": list(u), "axis_v": list(v), "normal": list(n)}


def action(curves, *, support=None, outer=True, distance=3.0):
    return {"schema": {"profiles": [{"plane": support or plane(), "loops": [
        {"is_outer": outer, "curves": curves}]}]},
        "operation": "JoinFeatureOperation", "extent": "OneSideFeatureExtentType",
        "distance_mm": distance}


def rectangle(*, dx=0.0, dy=0.0):
    vertices = np.asarray([[0, 0], [4, 0], [4, 2], [0, 2]], float) + [dx, dy]
    return [{"type": "Line3D", "start_uv": a.tolist(), "end_uv": b.tolist()}
            for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]


def circle(center=(0, 0), radius=2.0):
    return [{"type": "Circle3D", "center_uv": list(center), "radius": radius}]


def test_surface_is_unsquared_direction_mean_in_mm_and_strict_boundary():
    gt = np.asarray([[0., 0., 0.], [10., 0., 0.]])
    boundary = score_surface_points(gt + [0, 0, 0.5], gt)
    assert boundary["status"] == "failure"
    assert boundary["direction_mean_mm"] == 0.5
    assert boundary["bidirectional_sum_mm"] == 1.0
    assert score_surface_points(gt + [0, 0, 0.499], gt)["success"] is True
    assert boundary["execution_gate"] is False
    assert boundary["rigid_alignment"] is False


def test_surface_both_directions_count_even_when_one_is_exact():
    result = score_surface_points([[0, 0, 0]], [[0, 0, 0], [2, 0, 0]])
    assert result["prediction_to_target_mean_mm"] == 0
    assert result["target_to_prediction_mean_mm"] == 1
    assert result["direction_mean_mm"] == 0.5
    assert result["success"] is False


@pytest.mark.parametrize("cloud", [None, [], [[1, 2]], [[np.nan, 0, 0]]])
def test_unreadable_surface_stays_unknown(cloud):
    assert score_surface_points(cloud, [[0, 0, 0]])["status"] == "unknown"


def test_world_coordinate_frame_change_and_loop_traversal_are_equivalent():
    target = action(rectangle())
    predicted = copy.deepcopy(target)
    profile = predicted["schema"]["profiles"][0]
    # Local u is world +y and v is world -x, with translated origin.
    profile["plane"] = plane((5, 7, 0), (0, 1, 0), (-1, 0, 0))
    for curve in profile["loops"][0]["curves"]:
        for key in ("start_uv", "end_uv"):
            x, y = curve[key]
            curve[key] = [y - 7, 5 - x]
    curves = profile["loops"][0]["curves"]
    curves = [dict(curve, start_uv=curve["end_uv"], end_uv=curve["start_uv"])
              for curve in curves[::-1]]
    profile["loops"][0]["curves"] = curves[2:] + curves[:2]
    result = score_parameter_actions([predicted], [target])
    assert result["success"] is True
    assert result["max_error_mm"] == 0
    loop = result["matching"]["pairs"][0]["loops"]["pairs"][0]
    assert loop["reverse_prediction_traversal"] is True
    assert result["pointer_gate"] is False


def test_profiles_from_native_multiple_ext_match_one_multi_profile_action():
    first, second = action(circle()), action(rectangle(dx=10))
    target = copy.deepcopy(first)
    target["schema"]["profiles"].extend(second["schema"]["profiles"])
    # A 0.1mm profile/plane perturbation is scored numerically, not partitioned
    # into a different exact-plane group that fails before tolerance scoring.
    predicted_first = copy.deepcopy(first)
    predicted_first["schema"]["profiles"][0]["plane"]["origin"][2] = .1
    result = score_parameter_actions([second, predicted_first], [target])
    assert result["success"] is True
    assert result["max_error_mm"] == pytest.approx(.1)
    assert result["prediction_action_profile_counts"] == [1, 1]
    assert result["target_action_profile_counts"] == [2]
    assert [pair["target_index"] for pair in result["matching"]["pairs"]] == [1, 0]
    assert len(result["prediction_profile_sources"]) == 2


def test_extra_native_ext_and_loop_roles_are_never_dropped():
    target = action(circle())
    assert score_parameter_actions([target, target], [target])["status"] == "failure"
    wrong_role = action(circle(), outer=False)
    assert score_parameter_actions([wrong_role], [target])["status"] == "failure"


def test_same_type_profiles_and_holes_match_by_geometry_then_report_maximum():
    target = action(circle())
    profile = target["schema"]["profiles"][0]
    profile["loops"].extend([{"is_outer": False, "curves": circle((x, 0), .2)} for x in (-1, 1)])
    predicted = copy.deepcopy(target)
    predicted_profile = predicted["schema"]["profiles"][0]
    predicted_profile["loops"] = [predicted_profile["loops"][2], predicted_profile["loops"][0], predicted_profile["loops"][1]]
    predicted_profile["loops"][0]["curves"][0]["center_uv"][0] += .4
    result = score_parameter_actions([predicted], [target])
    assert result["max_error_mm"] == pytest.approx(.4)
    assert result["success"] is True
    loops = result["matching"]["pairs"][0]["loops"]["pairs"]
    assert [pair["target_index"] for pair in loops] == [2, 0, 1]


def test_world_control_point_error_uses_l2_not_coordinatewise_tolerance():
    result = score_parameter_actions([action(circle(center=(.4, .4)))], [action(circle())])
    assert result["max_error_mm"] == pytest.approx(math.sqrt(.32))
    assert result["success"] is False


@pytest.mark.parametrize("field,value", [("operation", "CutFeatureOperation"),
                                        ("extent", "SymmetricFeatureExtentType")])
def test_operation_and_extent_are_common_semantic_gates(field, value):
    target = action(circle())
    predicted = copy.deepcopy(target)
    predicted[field] = value
    assert score_parameter_actions([predicted], [target])["reason"] == "operation_extent_or_topology_mismatch"


def test_parameter_boundary_and_extrusion_direction_are_in_world_mm():
    target = action(circle())
    assert score_parameter_actions([action(circle(center=(.5, 0)))], [target])["success"] is False
    assert score_parameter_actions([action(circle(center=(.499, 0)))], [target])["success"] is True
    flipped = action(circle(), support=plane(n=(0, 0, -1)), distance=-3)
    assert score_parameter_actions([flipped], [target])["success"] is True
    wrong = action(circle(), support=plane(n=(0, 0, -1)), distance=3)
    result = score_parameter_actions([wrong], [target])
    assert result["max_error_mm"] == 6.0
    assert result["success"] is False


def test_tilted_circle_with_zero_extrusion_is_not_hidden_by_center_and_radius():
    target = action(circle(radius=2), distance=0)
    predicted = action(circle(radius=2), support=plane(u=(1, 0, 0), v=(0, 0, 1), n=(0, -1, 0)), distance=0)
    result = score_parameter_actions([predicted], [target])
    assert result["max_error_mm"] == 2
    assert result["success"] is False


def test_arc_does_not_depend_on_serializer_choice_of_interior_point():
    def arc(angle):
        return {"type": "Arc3D", "start_uv": [1, 0], "end_uv": [-1, 0],
                "mid_uv": [math.cos(angle), math.sin(angle)]}
    result = score_parameter_actions([action([arc(math.pi / 4)])], [action([arc(math.pi / 2)])])
    assert result["success"] is True
    assert result["max_error_mm"] < 1e-12
    wrong_branch = score_parameter_actions([action([arc(-math.pi / 4)])], [action([arc(math.pi / 2)])])
    assert wrong_branch["success"] is False
    assert wrong_branch["max_error_mm"] == pytest.approx(2)


def test_missing_and_existing_invalid_parameters_have_different_status():
    good = [action(circle())]
    assert score_parameter_actions(None, good)["status"] == "unknown"
    assert score_parameter_actions([action(circle(radius=-1))], good)["status"] == "failure"
    assert score_parameter_actions(good, [action(circle(radius=-1))])["status"] == "unknown"


def raw_prediction(vertices):
    values = np.zeros((1, 1, len(vertices), 5))
    values[0, 0, :, :2] = np.asarray(vertices) / 10
    return {"operation": 0, "extent": 0, "direction": 1, "pointer": 0,
            "profile_count": 1, "loop_count": [1], "curve_count": [[len(vertices)]],
            "loop_is_outer": [[1]], "curve_type": [[[1] * len(vertices)]],
            "profile_values": values.tolist(), "distance_mm": 3.0}


def decode(raw):
    return ours_prediction_to_actions(raw, support_plane=plane(), scale_mm=10,
                                     operations=["JoinFeatureOperation", "NewBodyFeatureOperation"],
                                     extent_types=["OneSideFeatureExtentType"])


def test_raw_adapter_measures_self_intersection_without_compile_validity_gate():
    # This bow tie is rejected by a CAD sketch compiler, yet its predicted
    # control points remain completely defined for a parameter experiment.
    raw = raw_prediction([[0, 0], [2, 2], [0, 2], [2, 0]])
    actions = decode(raw)
    assert score_parameter_actions(actions, actions)["success"] is True
    # A known operation unsupported by the executor is retained verbatim.
    raw["operation"] = 1
    assert decode(raw)[0]["operation"] == "NewBodyFeatureOperation"


def test_raw_adapter_rejects_capacity_overflow_and_undefined_arcs_without_truncation():
    raw = raw_prediction([[0, 0], [1, 0], [2, 0]])
    raw["curve_type"][0][0][0] = 3
    raw["profile_values"][0][0][0][2:4] = [.05, 0]
    with pytest.raises(RelaxedInputError, match="degenerate_arc_collinear"):
        decode(raw)
    raw["curve_count"] = [[4]]
    with pytest.raises(RelaxedInputError, match="curve_count_outside_capacity"):
        decode(raw)


def test_inactive_raw_slots_and_curve_parameters_do_not_gate_measurement():
    raw = raw_prediction([[0, 0], [4, 0], [4, 2], [0, 2]])
    for slots in raw["profile_values"][0][0]:
        slots[2:] = [np.nan, np.nan, np.nan]  # inactive for Lines
    values = np.asarray(raw["profile_values"])
    raw["profile_values"] = np.concatenate([values, np.full_like(values, np.nan)]).tolist()
    raw["curve_type"].append([[np.nan] * 4])
    raw["curve_count"].append([np.nan])
    raw["loop_count"].append(np.nan)
    raw["loop_is_outer"].append([np.nan])
    assert score_parameter_actions(decode(raw), [action(rectangle())])["success"] is True


def test_raw_both_direction_and_inconsistent_signed_distance_are_explicit_invalids():
    raw = raw_prediction([[0, 0], [1, 0], [1, 1]])
    raw["direction"] = 3
    with pytest.raises(RelaxedInputError, match="direction_unrepresentable"):
        decode(raw)
    raw["direction"] = 2
    with pytest.raises(RelaxedInputError, match="direction_distance_sign_inconsistent"):
        decode(raw)


def test_full_and_conditional_denominators_keep_missing_and_unattempted_cases():
    scores = [{"status": "success"}, {"status": "failure"}, {"status": "unknown"}]
    summary = summarize_scores(scores, planned=5)
    assert summary["success"] == 1
    assert summary["known_failure"] == 1
    assert summary["unknown"] == 3
    assert summary["unattempted_or_missing_records"] == 2
    assert summary["full_denominator_success_rate_lower_bound"] == .2
    assert summary["full_denominator_success_rate_upper_bound"] == .8
    assert summary["conditional_success_rate"] == .5
    assert summary["measured_coverage"] == .4
