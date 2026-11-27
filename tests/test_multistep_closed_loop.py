import hashlib
import json
from argparse import Namespace

import pytest

from tools.run_multistep_closed_loop import (
    aggregate,
    load_external_trajectories,
    markdown,
    limit_selection,
    sampling_instances,
    sampling_protocol,
    selected_trajectories,
)


def test_markdown_uses_declared_fixed_horizon():
    report = markdown({
        "fixed_horizon": 4,
        "attempted_steps": 4,
        "executed_steps": 4,
        "strict_successes": 2,
        "trajectory_completed": True,
        "steps": [],
    })

    assert "Attempted: 4/4" in report
    assert "Attempted: 4/8" not in report


def test_markdown_discloses_teacher_recovery_collection():
    report = markdown({
        "gt_state_feedback_used": True,
        "aggregate": {
            "planned_transitions": 3, "attempted_transitions": 3,
            "executed": 1, "solid_valid": 1, "strict_success": 1,
            "by_step_position": {},
        },
    })

    assert "DAgger collection rollout" in report
    assert "never credited as autonomous success" in report


def _cached(sample_id, trajectory_id, position):
    return {"metadata": {"source_sample_id": sample_id,
                         "trajectory_id": trajectory_id,
                         "trajectory_position": position}}


def test_selected_trajectories_resolves_all_declared_rows():
    cache = {"train": [_cached("a", "trajectory_0000", 0),
                       _cached("b", "trajectory_0000", 1)], "val": []}
    selection = {"status": "COMPLETE", "transition_count": 2, "trajectories": [{
        "trajectory_id": "trajectory_0000", "length": 2, "rows": [
            {"sample_id": "a", "step_index": 4, "current_step": "s4",
             "original_next_step": "s5"},
            {"sample_id": "b", "step_index": 5, "current_step": "s5",
             "original_next_step": "s6"},
        ],
    }]}

    result = selected_trajectories(cache, selection)

    assert result[0]["trajectory_id"] == "trajectory_0000"
    assert [index for _, index, _ in result[0]["rows"]] == [0, 1]


def test_selected_trajectories_rejects_state_discontinuity():
    cache = {"train": [_cached("a", "trajectory_0000", 0),
                       _cached("b", "trajectory_0000", 1)], "val": []}
    selection = {"status": "COMPLETE", "transition_count": 2, "trajectories": [{
        "trajectory_id": "trajectory_0000", "length": 2, "rows": [
            {"sample_id": "a", "step_index": 4, "current_step": "s4",
             "original_next_step": "s5"},
            {"sample_id": "b", "step_index": 5, "current_step": "wrong",
             "original_next_step": "s6"},
        ],
    }]}

    with pytest.raises(ValueError, match="not continuous"):
        selected_trajectories(cache, selection)


def test_external_native_trajectories_are_hash_bound_and_resolved(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    trajectory = {
        "trajectory_id": "train_00000",
        "length": 2,
        "transitions": [
            {"sample_id": "a", "step_index": 4, "current_step_path": "s4",
             "next_step_path": "s5"},
            {"sample_id": "b", "step_index": 5, "current_step_path": "s5",
             "next_step_path": "s6"},
        ],
    }
    encoded = json.dumps(trajectory) + "\n"
    path.write_text(encoded, encoding="utf-8")
    selection_path = tmp_path / "selection.json"
    selection = {
        "schema": "cad_autonomous.fusion360_native_multistep_selection.v1",
        "status": "COMPLETE_PREPARED_SELECTION",
        "train_trajectory_count": 1,
        "train_transition_count": 2,
        "outputs": {
            "trajectories": str(path),
            "trajectories_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        },
    }
    loaded = load_external_trajectories(selection, selection_path)
    cache = {"train": [_cached("a", "train_00000", 0),
                       _cached("b", "train_00000", 1)], "val": []}

    result = selected_trajectories(cache, loaded)

    assert [index for _, index, _ in result[0]["rows"]] == [0, 1]


def test_aggregate_separates_inference_and_comparable_metrics():
    measured = {
        "discrete": {"pointer": True, "feature_skeleton": True, "topology": True,
                     "profile_codes_with_topology": False, "distance_code": True,
                     "whole_action_discrete": False},
        "physical": {"profile_final_mae_mm": 0.25, "profile_final_max_error_mm": 0.4,
                     "distance_final_error_mm": 0.8},
    }
    records = [
        {"position": 0, "inference_completed": True, "metrics": measured,
         "operation_correct": True, "compiled": True, "executed": True,
         "solid_valid": True, "strict_success": False},
        {"position": 1, "inference_completed": True, "metrics": None,
         "operation_correct": False, "compiled": False, "executed": False,
         "solid_valid": False, "strict_success": False},
    ]
    trajectories = [{"execution_completed": False, "strict_completed": False}]

    result = aggregate(records, trajectories, planned=3)

    assert result["attempted_transitions"] == 2
    assert result["metric_comparable_transitions"] == 1
    assert result["support_remap_unavailable"] == 1
    assert result["operation_accuracy"] == 0.5
    assert result["pointer_accuracy"] == 1.0
    assert result["profile_within_0p5mm"] == 1.0
    assert result["distance_within_0p5mm"] == 0.0


def test_aggregate_reports_teacher_recovery_separately_from_actor_execution():
    records = [
        {"position": 0, "inference_completed": True, "metrics": None,
         "operation_correct": False, "compiled": False, "executed": False,
         "solid_valid": False, "strict_success": False,
         "teacher_recovery": {"attempted": True, "succeeded": True}},
    ]
    trajectories = [{"execution_completed": False, "strict_completed": False,
                     "rollin_completed": True}]

    result = aggregate(records, trajectories, planned=1)

    assert result["executed"] == 0
    assert result["strict_success"] == 0
    assert result["teacher_recovery_attempted"] == 1
    assert result["teacher_recovery_succeeded"] == 1
    assert result["rollin_completed_trajectories"] == 1


def test_five_views_are_exhaustively_partitioned_between_two_workers():
    rows = [{"trajectory_id": f"train_{index:05d}", "rows": [("train", index, {})]}
            for index in range(7)]
    workers = [sampling_instances(rows, views=5, shard_index=worker, num_shards=2)
               for worker in range(2)]
    identities = [{(value["trajectory_id"], value["view_id"]) for value in worker}
                  for worker in workers]
    assert not identities[0] & identities[1]
    assert len(identities[0] | identities[1]) == 35
    assert {item["instance_number"] for worker in workers for item in worker} == set(range(35))
    assert all(item["rows"] is rows[item["trajectory_number"]]["rows"]
               for worker in workers for item in worker)


def test_one_view_preserves_old_row_order_and_disables_new_sampling():
    trajectories = [{"trajectory_id": "a", "rows": [1]}, {"trajectory_id": "b", "rows": [2]}]
    result = sampling_instances(trajectories)
    assert [value["trajectory_id"] for value in result] == ["a", "b"]
    args = Namespace(sampling_views=1, sampling_round=0, sampling_stage="legacy")
    assert sampling_protocol(args, "a", 0, 0) is None


def test_sampling_protocol_seals_initial_view_and_round_identity():
    args = Namespace(sampling_views=5, sampling_round=2, sampling_stage="rollout",
                     sampling_seed=17, raw_points=16384)
    protocol = sampling_protocol(args, "train_00001", 4, 0)
    assert protocol == {"schema": "minimal_cad.multiview_sampling.v1",
                        "trajectory_id": "train_00001", "view_id": 4, "round_id": 2,
                        "position": 0, "stage": "rollout", "seed": 17, "raw_points": 16384}


def test_smoke_selection_is_trimmed_before_canonical_cache_resolution():
    selection = {"status": "COMPLETE", "transition_count": 1877,
                 "trajectories": [{"trajectory_id": str(index), "length": length}
                                  for index, length in enumerate([2, 3, 4, 2])]}
    small = limit_selection(selection, min_steps=3, max_trajectories=1)
    assert small["transition_count"] == 3
    assert small["trajectories"] == [{"trajectory_id": "1", "length": 3}]
    assert selection["transition_count"] == 1877


def test_rollout_rejects_view_expanded_catalog_instead_of_overwriting_indices():
    row = _cached("same-source", "trajectory_0000", 0)
    with pytest.raises(ValueError, match="canonical catalog"):
        selected_trajectories({"train": [row, row], "val": []}, {
            "status": "COMPLETE", "transition_count": 0, "trajectories": []})
