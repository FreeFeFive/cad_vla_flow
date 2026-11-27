from pathlib import Path

from tools.prepare_fusion360_native_multistep import (
    Capacity,
    admitted_rejection_reason,
    continuous_runs,
    partition_runs,
    preliminary_rejection_reason,
    select_chunks,
    state_continuous,
)


def row(sample: str, step: int, current: str, next_state: str, **overrides):
    value = {
        "schema": "cad_vla.fusion_point_delta_step.v1",
        "dataset": "fusion360",
        "split": "train",
        "design_id": "part",
        "sample_id": sample,
        "step_index": step,
        "current": {
            "sample_id": current,
            "step_path": f"/{current}.step",
            "surface_point_path": f"/{current}.npz",
        },
        "next": {
            "sample_id": next_state,
            "step_path": f"/{next_state}.step",
            "surface_point_path": f"/{next_state}.npz",
        },
        "goal": {
            "sample_id": "goal",
            "step_path": "/goal.step",
            "surface_point_path": "/goal.npz",
        },
        "macro_action": {
            "type": "SKETCH_EXTRUDE",
            "operation": "JoinFeatureOperation",
            "extent_type": "OneSideFeatureExtentType",
        },
        "target_action": {
            "cad_action": {
                "start_extent": {"type": "ProfilePlaneStartDefinition", "offset": None},
            },
            "theta": {"taper_angle_one": 0.0},
            "geometry": {
                "profile_count": 1,
                "profile_outer_loop_count": 1,
                "profile_inner_loop_count": 0,
            },
            "profile_curve_types": ["Line3D"],
            "profile_curve_valid_mask": [True],
        },
    }
    value.update(overrides)
    return value


def test_continuity_uses_native_state_identity_and_final_goal():
    first = row("a", 0, "s0", "s1")
    second = row("b", 1, "s1", "s2")
    wrong = row("c", 2, "other", "s3")
    assert state_continuous(first, second)
    assert not state_continuous(second, wrong)


def test_unsupported_action_is_rejected_without_relabeling():
    value = row("a", 0, "s0", "s1")
    value["macro_action"]["operation"] = "NewBodyFeatureOperation"
    assert preliminary_rejection_reason(
        value,
        capacity=Capacity(),
        official_train={"part"},
        require_assets=False,
    ) == "unsupported_operation"


def test_nurbs_is_admitted_for_authoritative_polyline_conversion():
    value = row("a", 0, "s0", "s1")
    value["target_action"]["profile_curve_types"] = ["NurbsCurve3D"]
    assert preliminary_rejection_reason(
        value,
        capacity=Capacity(),
        official_train={"part"},
        require_assets=False,
    ) is None


def test_ellipse_is_not_silently_converted():
    value = row("a", 0, "s0", "s1")
    value["target_action"]["profile_curve_types"] = ["Ellipse3D"]
    assert preliminary_rejection_reason(
        value,
        capacity=Capacity(),
        official_train={"part"},
        require_assets=False,
    ) == "unsupported_curve_type"


def test_prepared_nurbs_replacement_is_not_paired_with_native_next():
    value = {
        "profile_target_statistics": {
            "profile_count": 1,
            "maximum_loops_per_profile": 1,
            "maximum_curves_per_loop": 4,
            "curve_types": {"Line3D": 4},
        },
        "profile_curve_replacement": {"replacement_count": 1},
    }
    assert admitted_rejection_reason(value, capacity=Capacity()) == (
        "requires_surrogate_for_native_next"
    )


def test_admission_filter_breaks_a_native_run():
    rows = [
        row("a", 0, "s0", "s1"),
        row("b", 1, "s1", "s2"),
        row("c", 2, "s2", "s3"),
        row("d", 3, "s3", "s4"),
        row("e", 4, "s4", "s5"),
    ]
    runs, breaks = continuous_runs(rows, admitted_ids={"a", "b", "d", "e"})
    assert [[item["sample_id"] for item in run] for run in runs] == [
        ["a", "b"], ["d", "e"],
    ]
    assert breaks["not_in_authoritative_admitted_manifest"] == 1


def test_partition_and_exact_selection_preserve_whole_trajectories():
    rows = [row(str(index), index, f"s{index}", f"s{index + 1}") for index in range(7)]
    chunks = partition_runs([rows], exact_steps=3)
    assert [len(chunk) for chunk in chunks] == [3, 3]
    selected = select_chunks(chunks, transition_count=3)
    assert len(selected) == 1
    assert len(selected[0]) == 3
