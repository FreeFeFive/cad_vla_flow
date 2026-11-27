"""Contracts for independent GT-state edits, with the closed-loop predicate.

The fixtures deliberately make a predicted predecessor differ from the next GT
state.  A teacher-forced run must never inherit that predicted predecessor,
nor let an earlier failed prediction remove any later planned edit.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from minimal_cad import teacher_forced_strict as tf
from tools import evaluate_teacher_forced_strict as runner


def native_selection(lengths=(3, 2)):
    trajectories = []
    for number, length in enumerate(lengths):
        identity = f"train_{number:05d}"
        transitions = [{
            "position": position,
            "sample_id": f"{identity}_sample_{position}",
            "step_index": position + 4,
            "current_step_path": f"/gt/{identity}/state_{position}.step",
            "next_step_path": f"/gt/{identity}/state_{position + 1}.step",
        } for position in range(length)]
        trajectories.append({"trajectory_id": identity, "split": "train",
            "length": length, "goal_step_path": f"/gt/{identity}/final.step",
            "transitions": transitions})
    return {"status": "COMPLETE_PREPARED_SELECTION", "trajectories": trajectories,
            "transition_count": sum(lengths), "train_transition_count": sum(lengths),
            "train_trajectory_count": len(lengths)}


def historical_summaries(selection, *, visited=1):
    summaries = [{"trajectories": [], "steps": []}, {"trajectories": [], "steps": []}]
    row_index = 0
    for number, trajectory in enumerate(selection["trajectories"]):
        shard = summaries[number % 2]
        shard["trajectories"].append({"trajectory_id": trajectory["trajectory_id"],
            "view_id": 0, "planned_steps": trajectory["length"]})
        for position, declaration in enumerate(trajectory["transitions"]):
            if position < visited:
                shard["steps"].append({"trajectory_id": trajectory["trajectory_id"],
                    "view_id": 0, "position": position, "row": row_index,
                    "sample_id": declaration["sample_id"],
                    "source_sample_id": declaration["sample_id"],
                    # Historical current can be a failed actor's output.  It
                    # must not become the GT-state teacher-forced input.
                    "current_step": f"/actor/wrong_{number}_{position}.step",
                    "target_step": declaration["next_step_path"]})
            row_index += 1
    return summaries


def plan(lengths=(3, 2)):
    selection = native_selection(lengths)
    return tf.build_plan(selection, historical_summaries(selection))


def record(trajectory, position, verdict=True, **changes):
    declaration = trajectory["rows"][position]
    return {"trajectory_id": trajectory["trajectory_id"], "view_id": 0,
        "position": position, "sample_id": declaration["sample_id"],
        "current_step": declaration["current_step"],
        "target_step": declaration["target_step"],
        "observation_source": "GT_current_STEP_teacher_forcing",
        "inference_completed": True, "executed": True, "solid_valid": True,
        "strict_success": verdict, **changes}


def all_records(trajectories, verdict=True):
    return [record(t, p, verdict) for t in trajectories for p in range(t["planned_steps"])]


def test_plan_recovers_every_unvisited_suffix_from_native_gt_declarations():
    selection = native_selection()
    summaries = historical_summaries(selection, visited=1)
    before = copy.deepcopy((selection, summaries))
    result = tf.build_plan(selection, summaries)
    assert [t["planned_steps"] for t in result] == [3, 2]
    assert [r["row_index"] for t in result for r in t["rows"]] == list(range(5))
    for trajectory, declaration in zip(result, selection["trajectories"]):
        assert len(trajectory["rows"]) == declaration["length"]
        for row, gt in zip(trajectory["rows"], declaration["transitions"]):
            assert row["current_step"] == gt["current_step_path"]
            assert row["target_step"] == gt["next_step_path"]
            assert row["sample_id"] == gt["sample_id"]
            assert row["goal_step"] == declaration["goal_step_path"]
            assert not row["current_step"].startswith("/actor/")
    assert (selection, summaries) == before


@pytest.mark.parametrize("field,value", [("row", 99), ("source_sample_id", "wrong_sample"),
    ("position", 90), ("target_step", "/gt/wrong_target.step")])
def test_plan_rejects_historical_identity_or_recorded_gt_disagreement(field, value):
    selection = native_selection()
    summaries = historical_summaries(selection)
    summaries[0]["steps"][0][field] = value
    with pytest.raises(ValueError):
        tf.build_plan(selection, summaries)


def test_full_experiment_plan_has_exact_720_1877_denominators():
    trajectories = plan(tuple(3 if index < 437 else 2 for index in range(720)))
    tf.validate_plan(trajectories)
    totals = tf.aggregate_teacher_forced(trajectories, all_records(trajectories))
    assert totals["planned_trajectories"] == 720
    assert totals["planned_steps"] == 1877
    assert totals["attempted_steps"] == 1877
    assert totals["strict_steps"] == 1877
    assert totals["strict_trajectories"] == 720
    assert totals["strict_trajectory_rate_lower_bound"] == 1
    assert totals["strict_trajectory_rate_upper_bound"] == 1


def test_thirteen_step_trajectory_is_never_clipped_at_old_eight_step_default():
    trajectories = plan((13, 2))
    assert len(trajectories[0]["rows"]) == 13
    assert trajectories[0]["rows"][-1]["position"] == 12
    assert trajectories[0]["rows"][-1]["current_step"] == "/gt/train_00000/state_12.step"
    records = all_records(trajectories)
    records[0].update(executed=False, solid_valid=False, strict_success=False)
    totals = tf.aggregate_teacher_forced(trajectories, records)
    assert totals["planned_steps"] == totals["attempted_steps"] == 15
    assert totals["strict_steps"] == 14
    assert totals["by_step_position"]["13"]["pass"] == 1


def test_disjoint_worker_slices_cover_original_plan_without_row_reindexing():
    trajectories = plan(tuple(3 if index < 437 else 2 for index in range(720)))
    first = tf.select_plan(trajectories, start=0, end=360)
    second = tf.select_plan(trajectories, start=360, end=720)
    assert len(first) == len(second) == 360
    assert {t["trajectory_id"] for t in first}.isdisjoint(t["trajectory_id"] for t in second)
    assert first + second == trajectories
    assert [r["row_index"] for t in first + second for r in t["rows"]] == list(range(1877))


@pytest.mark.parametrize("kwargs", [{"start": -1}, {"start": 2, "end": 1},
    {"end": 3}, {"limit_trajectories": -1}])
def test_invalid_worker_slices_are_rejected_before_data_loading(kwargs):
    with pytest.raises(ValueError):
        tf.select_plan(plan(), **kwargs)


def test_failure_does_not_remove_independent_later_gt_steps_from_aggregation():
    trajectories = plan()
    records = all_records(trajectories)
    records[0].update(executed=False, solid_valid=False, strict_success=False)
    totals = tf.aggregate_teacher_forced(trajectories, records)
    assert totals["planned_steps"] == totals["attempted_steps"] == 5
    assert totals["strict_steps"] == 4
    assert totals["failed_steps"] == 1
    assert totals["strict_trajectories"] == 1
    assert totals["failed_trajectories"] == 1


def test_unknown_measurements_preserve_three_state_trajectory_conjunction():
    trajectories = plan((2, 2, 2))
    records = all_records(trajectories)
    records[0]["strict_success"] = None
    records[2]["strict_success"] = None
    records[3]["strict_success"] = False
    totals = tf.aggregate_teacher_forced(trajectories, records)
    assert totals["strict_steps"] == 3
    assert totals["unknown_steps"] == 2
    assert totals["failed_steps"] == 1
    assert totals["strict_trajectories"] == 1
    assert totals["unknown_trajectories"] == 1
    assert totals["failed_trajectories"] == 1
    assert totals["strict_trajectory_rate_lower_bound"] == pytest.approx(1 / 3)
    assert totals["strict_trajectory_rate_upper_bound"] == pytest.approx(2 / 3)


def test_unvisited_work_is_pending_and_keeps_full_denominators():
    trajectories = plan((3, 2))
    totals = tf.aggregate_teacher_forced(trajectories, [record(trajectories[0], 0)])
    assert totals["planned_steps"] == 5 and totals["attempted_steps"] == 1
    assert totals["strict_steps"] == 1 and totals["pending_steps"] == 4
    assert totals["unknown_steps"] == totals["failed_steps"] == 0
    assert totals["pending_trajectories"] == 2
    assert totals["strict_step_rate_lower_bound"] == .2
    assert totals["strict_step_rate_upper_bound"] == 1
    assert totals["strict_trajectory_rate_lower_bound"] == 0
    assert totals["strict_trajectory_rate_upper_bound"] == 1


def test_failed_prefix_with_pending_suffix_is_already_a_failed_trajectory():
    trajectories = plan((3,))
    totals = tf.aggregate_teacher_forced(trajectories, [record(trajectories[0], 0, False)])
    assert totals["failed_trajectories"] == 1 and totals["pending_trajectories"] == 0
    assert totals["pending_steps"] == 2 and totals["failed_steps"] == 1
    assert totals["strict_trajectory_rate_upper_bound"] == 0


def test_infrastructure_failure_is_unknown_instead_of_model_geometry_failure():
    trajectories = plan((2,))
    records = all_records(trajectories)
    records[0].update(strict_success=None, inference_completed=False, executed=False,
        solid_valid=False, pipeline_error="RuntimeError:render_worker_died")
    totals = tf.aggregate_teacher_forced(trajectories, records)
    assert totals["strict_steps"] == 1
    assert totals["unknown_steps"] == 1
    assert totals["failed_steps"] == totals["pending_steps"] == 0
    assert totals["unknown_trajectories"] == 1
    assert totals["pipeline_error_steps"] == 1


def test_pipeline_error_cannot_keep_an_unverified_cached_pass():
    trajectories = plan((2,))
    records = all_records(trajectories)
    records[0]["pipeline_error"] = "RuntimeError:result_receipt_unavailable"
    totals = tf.aggregate_teacher_forced(trajectories, records)
    assert totals["strict_steps"] == 1 and totals["unknown_steps"] == 1
    assert totals["strict_trajectories"] == 0 and totals["unknown_trajectories"] == 1


@pytest.mark.parametrize("field,value", [("sample_id", "another_sample"),
    ("current_step", "/actor/previous_prediction.step"),
    ("target_step", "/gt/another_target.step"),
    ("observation_source", "previous_autonomous_FreeCAD_STEP")])
def test_step_identity_requires_declared_gt_current_and_measurement_target(field, value):
    trajectory = plan((2,))[0]
    step = record(trajectory, 1)
    tf.validate_teacher_forced_step(step, trajectory["rows"][1])
    step[field] = value
    with pytest.raises(ValueError):
        tf.validate_teacher_forced_step(step, trajectory["rows"][1])


@pytest.mark.parametrize("mutation", ["current", "missing_target", "nonconsecutive",
    "duplicate_sample", "duplicate_row", "unsafe_trajectory", "wrong_horizon"])
def test_invalid_gt_plan_is_rejected_before_expensive_actor_or_cad_work(mutation):
    trajectories = plan((3,))
    first, second = trajectories[0]["rows"][:2]
    if mutation == "current":
        second["current_step"] = "/actor/previous_output.step"
    elif mutation == "missing_target":
        first["target_step"] = None
    elif mutation == "nonconsecutive":
        second["canonical_step_index"] += 5
    elif mutation == "duplicate_sample":
        second["sample_id"] = first["sample_id"]
    elif mutation == "duplicate_row":
        second["row_index"] = first["row_index"]
    elif mutation == "unsafe_trajectory":
        trajectories[0]["trajectory_id"] = "../escape"
    else:
        trajectories[0]["planned_steps"] -= 1
    with pytest.raises(ValueError):
        tf.validate_plan(trajectories, expected_trajectories=1, expected_steps=3)


@pytest.mark.parametrize("field", ["executed", "solid_valid"])
def test_execution_failure_cannot_be_promoted_by_stale_strict_pass(field):
    trajectories = plan((2,))
    records = all_records(trajectories)
    records[0][field] = False
    totals = tf.aggregate_teacher_forced(trajectories, records)
    assert totals["strict_steps"] == 1
    assert totals["failed_steps"] == 1
    assert totals["strict_trajectories"] == 0


@pytest.mark.parametrize("mutation", ["duplicate", "extra", "sample_id", "position"])
def test_aggregation_rejects_duplicate_unplanned_or_misidentified_records(mutation):
    trajectories = plan((2,))
    records = all_records(trajectories)
    if mutation == "duplicate":
        records.append(copy.deepcopy(records[0]))
    elif mutation == "extra":
        records[0]["trajectory_id"] = "unplanned"
    elif mutation == "sample_id":
        records[0]["sample_id"] = "different_sample"
    else:
        records[0]["position"] = 7
    with pytest.raises(ValueError):
        tf.aggregate_teacher_forced(trajectories, records)


def test_resume_configuration_is_exact_and_immutable():
    expected = {"checkpoint_sha256": "frozen_checkpoint", "inputs": {"selection": "a"},
        "point_sample_count": 16384, "tessellation_tolerance": .2,
        "thresholds": {"max_point_chamfer_norm": .05}, "mode": "GT_state"}
    saved = copy.deepcopy(expected)
    tf.validate_resume(saved, expected)
    assert saved == expected
    for key, value in [("checkpoint_sha256", "other"), ("point_sample_count", 4096),
                       ("tessellation_tolerance", .1), ("mode", "autonomous")]:
        changed = copy.deepcopy(expected)
        changed[key] = value
        with pytest.raises(ValueError):
            tf.validate_resume(saved, changed)
    changed = copy.deepcopy(expected)
    changed["inputs"]["selection"] = "changed_hash"
    with pytest.raises(ValueError):
        tf.validate_resume(saved, changed)


def test_tf_sampling_matches_autonomous_view_zero_without_changing_later_seeds():
    expected = {"schema": "minimal_cad.multiview_sampling.v1", "trajectory_id": "train_00123",
        "view_id": 0, "round_id": 0, "position": 2, "stage": "autonomous_eval",
        "seed": 20261016, "raw_points": 16384}
    assert tf.sampling_for_step("train_00123", 2) == expected
    assert tf.sampling_for_step("train_00123", 1) != expected


class NoTeacherLabels(dict):
    def __getitem__(self, key):
        if key == "targets":
            pytest.fail("GT action labels must never be read for teacher-forced inference")
        return super().__getitem__(key)


@pytest.fixture
def inference_fixture(tmp_path, monkeypatch):
    trajectory = plan((3,))[0]
    calls = {"current": [], "model": [], "sample_flow": []}
    for declaration in trajectory["rows"]:
        for key in ("current_step", "target_step", "goal_step"):
            declaration[key] = str(tmp_path / Path(declaration[key]).name)
            Path(declaration[key]).write_text("frozen geometry " + key)
    # The declarations remain a continuous GT chain after rebasing.
    template = tmp_path / "template.pt"
    goal_points = tmp_path / "final_goal.surface.npz"
    goal_points.write_bytes(b"unchanged final goal point population")
    rows = []
    for declaration in trajectory["rows"]:
        rows.append(NoTeacherLabels(metadata={**declaration,
            "source_sample_id": declaration["sample_id"],
            "goal_point_path": str(tmp_path / "final_goal.surface.npz")},
            features={"language_token_ids": torch.tensor([11, 22]),
                      "language_token_mask": torch.tensor([True, True])}))

    def render(current, surface, sample_id, directory, **kwargs):
        calls["current"].append(str(current))
        assert kwargs["raw_points"] == 16384
        surface.write_bytes(b"current surface fixture")

    def build(_args, current, work, sample_id, admission):
        path = work / "brep.pt"
        path.write_bytes(b"observed BRep")
        return path

    def observe(template_observation, metadata, surface, current, brep, **kwargs):
        assert str(current) == metadata["current_step"]
        assert kwargs["sampling_protocol"] == tf.sampling_for_step(metadata["trajectory_id"], metadata["position"])
        observation = {"current_points": torch.full((2, 3), float(metadata["position"])),
            "goal_points": torch.full((2, 3), 99.), "current_normals": torch.ones(2, 3),
            "goal_normals": torch.ones(2, 3), "normalization_center": torch.zeros(3),
            "normalization_scale": torch.tensor(1.)}
        assets = {metadata[key]: runner.digest(metadata[key])
                  for key in ("current_step", "goal_step", "goal_point_path")}
        return observation, {**metadata, "closed_loop_observation_contract": {"asset_sha256": assets}}

    def frozen(frontend, observation, device):
        assert "targets" not in observation and "target_points" not in observation
        assert torch.equal(observation["goal_points"], torch.full((2, 3), 99.))
        return {"pointer_mask": torch.tensor([True]),
                "observed_current": observation["current_points"],
                "observed_final_goal": observation["goal_points"]}

    class Model:
        def __call__(self, features):
            assert "targets" not in features and "teacher" not in features
            assert torch.equal(features["language_token_ids"], torch.tensor([11, 22]))
            calls["model"].append(copy.deepcopy(features))
            return {"operation": torch.tensor([2]), "pointer": torch.tensor([0])}

        def sample_flow(self, free):
            calls["sample_flow"].append(free)
            return free

    monkeypatch.setattr(runner, "render_surface", render)
    monkeypatch.setattr(runner, "build_pointercad_asset", build)
    monkeypatch.setattr(runner, "rebuild_rollout_observation", observe)
    monkeypatch.setattr(runner, "frozen_features", frozen)
    monkeypatch.setattr(runner, "batch_features", lambda values, device: values)
    args = SimpleNamespace(output_dir=tmp_path / "new_tf_run", freecad_cmd="/unused/freecad", timeout=180)

    def infer(position):
        declaration = trajectory["rows"][position]
        torch.save({"metadata": {"source_sample_id": declaration["sample_id"]},
                    "observation": {}}, template)
        inputs = {"template": {"path": str(template), "sha256": runner.digest(template)},
            **{key: {"path": declaration[key], "sha256": runner.digest(declaration[key])}
               for key in ("current_step", "target_step", "goal_step")}}
        inputs["goal_point_path"] = {"path": str(goal_points), "sha256": runner.digest(goal_points)}
        inputs["language_token_hashes"] = runner.tensor_hashes(rows[position]["features"])
        return runner.inference_step(args, trajectory, declaration, rows[position],
            object(), Model(), torch.device("cpu"), tmp_path / "admission.json", inputs, "manifest_hash")

    return trajectory, calls, args, infer


def test_real_inference_entry_uses_each_gt_state_and_never_reads_teacher_labels(inference_fixture):
    trajectory, calls, _args, infer = inference_fixture
    first, first_execution, first_prediction = infer(0)
    # This deliberately wrong predecessor must not be used by the next call.
    first.update(executed=False, solid_valid=False, output_step="/actor/wrong_prediction.step")
    second, execution_row, prediction = infer(1)
    assert calls["current"] == [r["current_step"] for r in trajectory["rows"][:2]]
    assert second["current_step"] == trajectory["rows"][1]["current_step"]
    assert second["inference_completed"] is True
    assert second["observation_receipt"]["teacher_action_conditioning"] is False
    assert len(calls["model"]) == len(calls["sample_flow"]) == 2
    assert prediction == {"operation": 2, "pointer": 0}
    assert execution_row["metadata"]["target_step"] == trajectory["rows"][1]["target_step"]


@pytest.mark.parametrize("stage", ["render", "observation", "frontend"])
def test_observation_pipeline_exceptions_are_unknown_not_model_rejections(inference_fixture, monkeypatch, stage):
    _trajectory, _calls, _args, infer = inference_fixture

    def broken(*args, **kwargs):
        raise RuntimeError("infrastructure fixture failure")

    name = {"render": "render_surface", "observation": "rebuild_rollout_observation",
            "frontend": "frozen_features"}[stage]
    monkeypatch.setattr(runner, name, broken)
    record, execution_row, prediction = infer(0)
    assert record["strict_success"] is None and record["pipeline_error"]
    assert execution_row is prediction is None


def passing_measurement(**changes):
    return {"point_metric_available": True, "point_chamfer_norm": .01,
        "point_fscore_2pct": .95, "serialized_result_valid": True,
        "serialized_result_body_count": 1, "serialized_target_body_count": 1,
        "serialized_volume_rel_error": .1, "serialized_area_rel_error": .1,
        "kernel_metric_available": True, "kernel_symmetric_difference_rel_change": .1, **changes}


def install_cad_execution(monkeypatch):
    def execute(execution_row, prediction, output_dir, config):
        output_dir.mkdir()
        output = output_dir / "result.step"
        output.write_bytes(b"serialized actor output")
        payload = {"current_step": execution_row["metadata"]["current_step"],
            "target_step": execution_row["metadata"]["target_step"], "output_step": str(output)}
        worker = output_dir / "execute.py"
        worker.write_text("import json\nPAYLOAD = json.loads(" + repr(json.dumps(payload)) + ")\n")
        cad = {"stage": "executed", "success": False, "execution": {"executed": True,
            "solid_valid": True, "output_step": str(output), "metrics": {
                "worker_sha256": runner.digest(worker),
                # Legacy point values must have no influence on the new pass.
                "point_chamfer_norm": 999, "point_fscore_2pct": 0}}}
        (output_dir / "result.json").write_text(json.dumps(cad))
        return cad
    monkeypatch.setattr(runner, "execute_prediction", execute)


def install_measurement(monkeypatch, measured, receipt_changes=None):
    calls = []
    def measure(paths, directory, **kwargs):
        calls.append(paths)
        directory.mkdir()
        request = {key: paths[key] for key in ("current", "target", "result")}
        request.update(point_sample_count=16384, tessellation_tolerance=.2, thresholds=runner.DEFAULT_THRESHOLDS)
        receipt = {"returncode": 0, **(receipt_changes or {})}
        for name, value in (("request.json", request), ("metrics.json", measured),
                            ("worker_receipt.json", receipt)):
            (directory / name).write_text(json.dumps(value))
        (directory / "measure.py").write_text("# fixture measurement subprocess\n")
        return measured, receipt
    monkeypatch.setattr(runner, "run_measurement", measure)
    return calls


@pytest.mark.parametrize("measured,expected", [(passing_measurement(), True),
    (passing_measurement(kernel_metric_available=False), None),
    (passing_measurement(point_chamfer_norm=.051, kernel_metric_available=False), False),
    ({"kernel_metric_available": False, "measurement_error": "worker_failed:1"}, None)])
def test_real_execution_uses_fresh_unified_metrics_with_gt_current(inference_fixture, monkeypatch, measured, expected):
    trajectory, _calls, args, infer = inference_fixture
    record, execution_row, prediction = infer(1)
    install_cad_execution(monkeypatch)
    receipt_changes = {"returncode": 1} if measured.get("measurement_error") else None
    calls = install_measurement(monkeypatch, measured, receipt_changes)
    result = runner.execute_and_measure(record, execution_row, prediction, {}, args)
    assert result["strict_success"] is expected
    assert "pipeline_error" not in result
    assert calls[0]["current"] == trajectory["rows"][1]["current_step"]
    assert calls[0]["target"] == trajectory["rows"][1]["target_step"]
    request = json.loads((Path(result["measurement_directory"]) / "request.json").read_text())
    assert request["point_sample_count"] == 16384 and request["tessellation_tolerance"] == .2
    assert request["thresholds"] == runner.DEFAULT_THRESHOLDS


def test_known_model_cad_rejection_is_false_and_never_measured(inference_fixture, monkeypatch):
    _trajectory, _calls, args, infer = inference_fixture
    record, execution_row, prediction = infer(0)
    monkeypatch.setattr(runner, "execute_prediction", lambda *a, **kw: {
        "stage": "rejected", "error": "unsupported_predicted_operation", "execution": {}})
    monkeypatch.setattr(runner, "run_measurement", lambda *a, **kw: pytest.fail("rejected CAD needs no measurement"))
    result = runner.execute_and_measure(record, execution_row, prediction, {}, args)
    assert result["strict_success"] is False and not result.get("pipeline_error")


@pytest.mark.parametrize("cad,unknown", [
    ({"failure_stage": "execution_inputs", "error": "missing input", "execution": {}}, True),
    ({"execution": {"error": "freecad_unavailable:/missing/freecad"}}, True),
    ({"execution": {"error": "FileNotFoundError:required STEP disappeared"}}, True),
    ({"error_details": {"type": "PermissionError"}, "error": "cannot read STEP"}, True),
    ({"execution": {"error": "FreeCAD execution timed out"}}, False),
    ({"execution": {"error": "native Boolean operation rejected predicted sketch"}}, False),
    ({"stage": "rejected", "error": "predicted profile self intersects"}, False),
])
def test_cad_environment_failures_and_model_rejections_remain_distinct(inference_fixture, monkeypatch, cad, unknown):
    _trajectory, _calls, args, infer = inference_fixture
    record, execution_row, prediction = infer(0)
    monkeypatch.setattr(runner, "execute_prediction", lambda *a, **kw: cad)
    monkeypatch.setattr(runner, "run_measurement", lambda *a, **kw: pytest.fail("No valid output needs measurement"))
    result = runner.execute_and_measure(record, execution_row, prediction, {}, args)
    assert result["strict_success"] is (None if unknown else False)
    assert bool(result.get("pipeline_error")) is unknown


@pytest.mark.parametrize("artifact", ["measure.py", "request.json", "metrics.json", "worker_receipt.json"])
def test_resume_rejects_altered_measurement_evidence_even_when_unknown(inference_fixture, monkeypatch, artifact):
    trajectory, _calls, args, infer = inference_fixture
    record, execution_row, prediction = infer(0)
    install_cad_execution(monkeypatch)
    install_measurement(monkeypatch, passing_measurement(kernel_metric_available=False))
    result = runner.execute_and_measure(record, execution_row, prediction, {}, args)
    assert result["strict_success"] is None
    before = runner.resume_record(result["case_path"], trajectory["rows"][0],
        result["input_provenance"], "manifest_hash")
    assert before == result
    path = Path(result["measurement_directory"]) / artifact
    path.write_bytes(path.read_bytes() + b" \n")
    with pytest.raises(ValueError):
        runner.resume_record(result["case_path"], trajectory["rows"][0], result["input_provenance"], "manifest_hash")


@pytest.mark.parametrize("location", ["same", "descendant", "ancestor", "symlink"])
def test_output_cannot_overlap_any_protected_original_tree(tmp_path, location):
    original = tmp_path / "original_run"
    original.mkdir()
    if location == "same":
        output = original
    elif location == "descendant":
        output = original / "new_looking_name"
    elif location == "ancestor":
        output = tmp_path
    else:
        output = tmp_path / "alias"
        output.symlink_to(original, target_is_directory=True)
    with pytest.raises(ValueError):
        runner.reject_output_overlap(output, [original])


def checkpoint_pair(tmp_path):
    reference = tmp_path/'reference.pt'
    evaluated = tmp_path/'evaluated_old.pt'
    reference.write_bytes(b'unchanged reference actor')
    evaluated.write_bytes(b'explicit old actor')
    return reference,evaluated,dict(path=str(reference),sha256=runner.digest(reference))


def test_default_checkpoint_binding_preserves_reference_identity(tmp_path):
    reference,_,binding=checkpoint_pair(tmp_path)
    result=runner.bind_evaluated_checkpoint(reference,binding)
    assert result['checkpoint']==binding
    assert result['reference_checkpoint']==binding
    assert result['checkpoint_mode']=='reference_checkpoint'
    assert result['expected_checkpoint_sha256'] is None


def test_checkpoint_override_without_explicit_comparison_remains_rejected(tmp_path):
    _,evaluated,binding=checkpoint_pair(tmp_path)
    with pytest.raises(ValueError,match='checkpoint_differs_from_original_unified_run'):
        runner.bind_evaluated_checkpoint(evaluated,binding,expected_sha256=runner.digest(evaluated))


def test_explicit_checkpoint_comparison_requires_pinned_hash(tmp_path):
    _,evaluated,binding=checkpoint_pair(tmp_path)
    with pytest.raises(ValueError,match='requires_explicit_checkpoint_sha256'):
        runner.bind_evaluated_checkpoint(evaluated,binding,allow_comparison=True)


def test_explicit_checkpoint_comparison_rejects_wrong_evaluated_hash(tmp_path):
    _,evaluated,binding=checkpoint_pair(tmp_path)
    with pytest.raises(ValueError,match='expected_sha256_mismatch'):
        runner.bind_evaluated_checkpoint(evaluated,binding,allow_comparison=True,expected_sha256='0'*64)


def test_explicit_checkpoint_comparison_never_relabels_reference_model(tmp_path):
    _,evaluated,binding=checkpoint_pair(tmp_path)
    result=runner.bind_evaluated_checkpoint(evaluated,binding,allow_comparison=True,
                                          expected_sha256=runner.digest(evaluated))
    assert result['reference_checkpoint']==binding
    assert result['checkpoint']==dict(path=str(evaluated),sha256=runner.digest(evaluated))
    assert result['checkpoint_mode']=='explicit_checkpoint_comparison'
    assert result['expected_checkpoint_sha256']==result['checkpoint']['sha256']
    assert result['checkpoint']['sha256']!=result['reference_checkpoint']['sha256']


def test_reference_model_file_is_verified_even_when_old_actor_is_evaluated(tmp_path):
    reference,evaluated,binding=checkpoint_pair(tmp_path)
    reference.write_bytes(b'reference was unexpectedly replaced')
    with pytest.raises(ValueError,match='reference_checkpoint_hash_changed'):
        runner.bind_evaluated_checkpoint(evaluated,binding,allow_comparison=True,
                                         expected_sha256=runner.digest(evaluated))


def test_end_integrity_rehashes_the_reference_checkpoint(tmp_path,monkeypatch):
    _,evaluated,binding=checkpoint_pair(tmp_path)
    item=dict(path=str(evaluated),sha256=runner.digest(evaluated))
    manifest={key:item for key in ('checkpoint','cache','selection','trajectory_manifest','freecad',
                                  'pointercad_builder','frontend_config','dataset_admission')}
    manifest.update(reference_checkpoint=binding,source_summaries={},sources={},cache_shards=[],inputs={})
    assert runner.verify_manifest_files(manifest)['status']=='PASS'
    Path(binding['path']).write_bytes(b'changed only reference checkpoint')
    with pytest.raises(ValueError,match='frozen_input_or_source_changed'):
        runner.verify_manifest_files(manifest)
