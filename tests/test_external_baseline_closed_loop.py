"""Closed-loop orchestration checks; kernel validity is tested by executor tests."""

from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from external_baselines.dataset import SCHEMA, file_sha256
from external_baselines.native_codec import RepresentationError
from tools import run_external_baseline_closed_loop as runner


def catalog(tmp_path):
    source = tmp_path / "source"
    templates = source / "rollout_templates_full_v1"
    rows_dir = templates / "rows"
    rows_dir.mkdir(parents=True)
    selection_dir = source / "selection"
    selection_dir.mkdir()
    declared, receipts = [], []
    for number in range(2):
        identity = f"trajectory_{number}"
        states = [tmp_path / f"gt_{number}_{p}.step" for p in range(3)]
        for p, state in enumerate(states):
            state.write_text(str(90 + number * 10 + p))
        transitions = []
        for p in range(2):
            index = number * 2 + p
            sample = f"sample_{index}"
            row = dict(sample_id=sample, trajectory_id=identity, trajectory_position=p,
                       row=index, current_step=str(states[p]), target_step=str(states[p + 1]),
                       goal_step=str(states[-1]))
            receipts.append(row)
            (rows_dir / f"{index:04d}.pt").write_text("not read by catalog resolver")
            transitions.append(dict(sample_id=sample, step_index=p,
                                    current_step_path=str(states[p]), next_step_path=str(states[p + 1])))
        declared.append(dict(trajectory_id=identity, length=2, transitions=transitions))
    manifest = selection_dir / "trajectories.jsonl"
    manifest.write_text("".join(json.dumps(value) + "\n" for value in declared))
    selection = selection_dir / "selection.json"
    selection.write_text(json.dumps(dict(status="COMPLETE_PREPARED_SELECTION", train_trajectory_count=2,
        train_transition_count=4, outputs=dict(trajectories=str(manifest), trajectories_sha256=file_sha256(manifest)))))
    (templates / "templates_report.json").write_text(json.dumps(dict(status="COMPLETE", native_next_preserved=True,
        surrogate_substitution_used=False, selection=str(selection), selection_sha256=file_sha256(selection),
        trajectories_sha256=file_sha256(manifest), train_count=4, rows=receipts)))
    return source


def test_canonical_membership_is_hash_bound_and_not_a_training_filter(tmp_path):
    source = catalog(tmp_path)
    trajectories, receipt = runner.canonical_trajectories(source)
    assert len(trajectories) == 2
    assert receipt["canonical_transitions"] == 4
    assert sum(len(value["rows"]) for value in trajectories) == 4
    manifest = Path(receipt["trajectory_manifest"])
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        runner.canonical_trajectories(source)


def test_existing_real_catalog_resolves_all_720_1877_without_training_rows():
    if not runner.DEFAULT_SOURCE.is_dir():
        pytest.skip("server canonical catalog is unavailable")
    trajectories, receipt = runner.canonical_trajectories(runner.DEFAULT_SOURCE)
    assert len(trajectories) == 720
    assert receipt["canonical_transitions"] == 1877


def test_default_sampling_matches_existing_ours_autonomous_evaluation(tmp_path):
    args = runner.parse_args(["--checkpoint", str(tmp_path / "last.pt"),
                              "--output-dir", str(tmp_path / "new_output")])
    assert (args.sampling_views, args.sampling_round, args.sampling_seed, args.sampling_stage,
            args.raw_points) == (1, 0, 20261016, "autonomous_eval", 16384)


def test_fixed_goal_sampling_is_identical_across_trajectory_positions():
    # Reuse the server's original independent current/goal multiview sampler.
    from minimal_cad.data import configure_legacy
    configure_legacy()
    rng = np.random.default_rng(12)
    surface = dict(points=rng.normal(size=(1024, 3)).astype(np.float32),
                   normals=np.ones((1024, 3), np.float32))
    base = dict(schema="minimal_cad.multiview_sampling.v1", trajectory_id="case", view_id=0,
                round_id=0, position=0, stage="external", seed=19, raw_points=1024)
    current0, goal0, proof0 = runner.observation_points(surface, surface, np.zeros(3), 1., base, "cpu")
    current1, goal1, proof1 = runner.observation_points(surface, surface, np.zeros(3), 1.,
                                                      dict(base, position=1), "cpu")
    torch.testing.assert_close(goal0, goal1)
    assert proof0["goal_indices_sha256"] == proof1["goal_indices_sha256"]
    assert proof0["current_indices_sha256"] != proof1["current_indices_sha256"]
    assert not torch.equal(current0, current1)


def test_aggregation_keeps_failed_unvisited_suffix_in_denominator():
    records = [dict(execution_completed=False, strict_completed=False,
                    steps=[dict(executed=False, solid_valid=False, strict_success=False)])]
    result = runner.aggregate(records, planned_instances=2, planned_steps=4)
    assert result["planned_steps"] == 4
    assert result["attempted_steps"] == 1
    assert result["strict_step_rate"] is None
    assert result["strict_geometry_status"] == "not_assessed"
    assert result["trajectory_execution_rate"] == 0
    unassessed = [dict(execution_completed=True, strict_completed=None,
                       steps=[dict(executed=True, solid_valid=True, strict_success=None, strict_available=False)])]
    result = runner.aggregate(unassessed, planned_instances=1, planned_steps=1)
    assert result["strict_step_rate"] is None
    assert result["step_execution_rate"] == 1
    assert result["strict_valid_steps_unassessed"] == 1


@pytest.mark.parametrize("diagnostic_failure_position", [None, 0, 1])
def test_main_rolls_next_observation_from_predicted_step_and_never_gt_future(tmp_path, monkeypatch,
                                                                          diagnostic_failure_position):
    """Mock only the kernel/renderer/model; exercise the real runner state loop."""
    source = catalog(tmp_path)
    dataset = tmp_path / "dataset.pt"
    language = dict(vocab=[str(i) for i in range(31)], max_tokens=24)
    torch.save(dict(schema=SCHEMA, status="COMPLETE", spec=dict(language_contract=language),
                    train=[dict(metadata=dict(sample_id="one retained training sample"))], val=[]), dataset)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(dict(schema="external_baselines.checkpoint.v1", method="deepcad", dataset_path=str(dataset)), checkpoint)
    goal_path = tmp_path / "goal.npz"
    np.savez(goal_path, points=np.zeros((512, 3), np.float32), normals=np.ones((512, 3), np.float32))
    seen_inputs = []
    class Actor(nn.Module):
        def sample(self, current, goal, *, task_tokens):
            seen_inputs.append(float(current[0, :, 0].mean()))
            # One valid native circle + extrusion; no GT geometry enters here.
            commands = torch.tensor([[4, 2, 5, 3]])
            parameters = torch.full((1, 4, 16), -1)
            parameters[0, 1, [0, 1, 4]] = torch.tensor([128, 128, 8])
            parameters[0, 2, 5:] = torch.tensor([128, 128, 128, 128, 128, 128, 120, 140, 128, 1, 0])
            return dict(commands=commands, parameters=parameters)
    from external_baselines import runtime, execution
    monkeypatch.setattr(runtime, "load_checkpoint", lambda *_: (Actor(), {}))
    class Executor:
        def __init__(self, work_dir, **_):
            self.work_dir = Path(work_dir)
        def execute(self, actions, current_step, tag, *, target_step):
            self.work_dir.mkdir(parents=True)
            output = self.work_dir / "result.step"
            # A visible state difference proves the next observation is our output.
            value = 1.0 if "gt_" in str(current_step) else float(Path(current_step).read_text()) + 1
            output.write_text(str(value))
            return dict(executed=True, solid_valid=True, output_step=str(output), error=None,
                        output_step_sha256=file_sha256(output), metrics=dict(success=True))
    monkeypatch.setattr(execution, "NativeCADExecutor", Executor)
    def render(step, output, sample_id, work_dir, args):
        value = float(Path(step).read_text())
        if diagnostic_failure_position is not None and value == diagnostic_failure_position + 1:
            raise RuntimeError("surface_diagnostic_failed_after_valid_STEP")
        return dict(points=np.full((512, 3), value, np.float32), normals=np.ones((512, 3), np.float32)), {}
    monkeypatch.setattr(runner, "_render", render)
    monkeypatch.setattr(runner, "_template_task", lambda row, _: dict(
        text="original fixed words", ids=[1] + [0] * 23, center=np.zeros(3, np.float32), scale=1.,
        goal_point_path=str(goal_path), goal_step=row["goal_step"]))
    output = tmp_path / "rollout"
    runner.main(["--checkpoint", str(checkpoint), "--source-dir", str(source),
                 "--output-dir", str(output), "--raw-points", "512", "--cpu-threads", "1"])
    result = json.loads((output / "report.json").read_text())
    assert result["status"] == "COMPLETE_EVALUATION"
    early_failure = diagnostic_failure_position == 0
    assert result["aggregate"]["executed_steps"] == (2 if early_failure else 4)
    assert result["canonical_catalog"]["canonical_trajectories"] == 2
    assert seen_inputs == ([90.0, 100.0] if early_failure else [90.0, 1.0, 100.0, 1.0])
    assert result["aggregate"]["trajectory_execution_rate"] == (0.0 if early_failure else 1.0)
    if diagnostic_failure_position is not None:
        assert all(trajectory["steps"][-1]["executed"] and trajectory["steps"][-1]["solid_valid"]
                   and "surface_diagnostic_failed" in trajectory["steps"][-1]["error"]
                   for trajectory in result["trajectories"])
    if early_failure:
        assert result["aggregate"]["planned_steps"] == 4
        return
    for trajectory in result["trajectories"]:
        first, second = trajectory["steps"]
        assert second["input_step"] == first["output_step"]
        assert second["input_step"] != first["target_step_measurement_only"]
        assert second["observation_source"] == "resampled_previous_predicted_STEP"
        assert first["task_goal_input_sha256"] == second["task_goal_input_sha256"]


def test_react_bridge_preserves_only_predicted_history_rtg_and_exclusive_scaffold(tmp_path, monkeypatch):
    from external_baselines.react import feedback as feedback_module
    feedback_history_lengths = []
    class Feedback:
        def __init__(self, executor, current_step, goal, center, scale, work_dir, **kwargs):
            feedback_history_lengths.append(kwargs["history_length"])
            self.history = kwargs["history_length"]
            self.count = len(goal)
            self.last_execution = dict(executed=True, solid_valid=True, output_step=str(current_step),
                                       metrics=dict(success=True), error=None)
        def __call__(self, commands, parameters):
            assert commands.shape[1] > self.history
            mask = torch.zeros(1, self.count, dtype=torch.bool)
            if int(commands[0, -1]) == 5:
                mask[0, 0] = True
            return dict(reward=torch.ones(1), lbp_mask=mask)
    monkeypatch.setattr(feedback_module, "NativeReACTFeedback", Feedback)
    class Actor:
        config = Namespace(max_sequence=256)
        def sample(self, current, goal, *, feedback_fn, **kwargs):
            commands = torch.tensor([[4, 2, 5, 3]])
            parameters = torch.full((1, 4, 16), -1)
            parameters[0, 1, [0, 1, 4]] = torch.tensor([128, 128, 8])
            parameters[0, 2, 5:] = torch.tensor([128, 128, 128, 128, 128, 128, 120, 140, 128, 1, 0])
            previous = kwargs.get("history_commands", commands[:, :0])
            previous_parameters = kwargs.get("history_parameters", parameters[:, :0])
            for token in range(4):
                feedback_fn(torch.cat((previous, commands[:, :token + 1]), 1),
                            torch.cat((previous_parameters, parameters[:, :token + 1]), 1))
            return dict(commands=commands, parameters=parameters)
    points = torch.zeros(1, 512, 6)
    state = None
    for position in range(2):
        work = tmp_path / f"step_{position}"
        work.mkdir()
        _, result, state = runner.sample_native_actions(Actor(), "react", points, points,
            torch.ones(1, 24, dtype=torch.long), executor=object(), current_step=tmp_path / "own.step",
            row=dict(target_step=str(tmp_path / "measurement_only.step"), sample_id=f"case_{position}"),
            work_dir=work, center=np.zeros(3), scale=1., args=Namespace(),
            initial_return=10., react_history=state)
        assert result["executed"]
    assert feedback_history_lengths == [0, 4]
    assert state["commands"].tolist() == [[4, 2, 5, 3, 4, 2, 5, 3]]
    assert state["returns"].tolist() == [[10., 9., 8., 7., 6., 5., 4., 3.]]
    assert state["remaining_return"].tolist() == [2.]
    assert not state["scaffolds"][0, :3, 0].any()
    assert state["scaffolds"][0, 3:, 0].all()


def run_failed_sample(tmp_path, error):
    class Actor:
        def sample(self, current, goal, *, task_tokens):
            raise error
    points = torch.zeros(1, 512, 6)
    runner.sample_native_actions(Actor(), "cddm", points, points, torch.ones(1, 24, dtype=torch.long),
        executor=object(), current_step=tmp_path / "current.step",
        row=dict(target_step=str(tmp_path / "measurement_only.step"), sample_id="case"),
        work_dir=tmp_path, center=np.zeros(3), scale=1., args=Namespace())


@pytest.mark.parametrize("include_null_parameters", [False, True])
def test_capacity_rejection_saves_original_commands_without_fabricating_parameters(tmp_path, include_null_parameters):
    error = RepresentationError("native_parameter_capacity:330>280")
    raw_commands = torch.tensor([[5, 5, 3, 2, 0]])
    commands = torch.tensor([[5, 5, 3, 3, 3]])
    raw = dict(raw_commands=raw_commands.clone(), commands=commands.clone(), parameter_phase_started=False,
               effective_parameter_count=330, capacity=280)
    if include_null_parameters:
        raw["parameters"] = None
    error.raw_prediction = raw
    with pytest.raises(RepresentationError) as caught:
        run_failed_sample(tmp_path, error)
    assert caught.value is error  # Preserve the original exception and category.
    saved = json.loads((tmp_path / "prediction.json").read_text())
    assert saved["raw_commands"] == raw_commands.tolist()
    assert saved["commands"] == commands.tolist()
    assert saved["parameter_phase_started"] is False
    assert saved["effective_parameter_count"] == 330 and saved["capacity"] == 280
    assert ("parameters" in saved) is include_null_parameters
    if include_null_parameters:
        assert saved["parameters"] is None
    assert not (tmp_path / "native_prediction.json").exists()
    failure = json.loads((tmp_path / "sampling_failure.json").read_text())
    assert failure["failure_kind"] == "model_prediction_capacity"
    assert failure["error_type"] == "RepresentationError"
    assert failure["error"] == str(error)


@pytest.mark.parametrize("error", [ValueError("invalid points shape"), torch.cuda.OutOfMemoryError("CUDA out of memory")])
def test_noncapacity_configuration_and_oom_are_not_converted_or_labeled(tmp_path, error):
    error.raw_prediction = {"commands": torch.tensor([[5]])}
    with pytest.raises(type(error)) as caught:
        run_failed_sample(tmp_path, error)
    assert caught.value is error
    assert not (tmp_path / "prediction.json").exists()
    assert not (tmp_path / "sampling_failure.json").exists()


def test_representation_error_without_raw_prediction_does_not_fabricate_artifacts(tmp_path):
    error = RepresentationError("empty_action")
    with pytest.raises(RepresentationError) as caught:
        run_failed_sample(tmp_path, error)
    assert caught.value is error
    assert not (tmp_path / "prediction.json").exists()
    assert not (tmp_path / "sampling_failure.json").exists()


def test_real_cddm_capacity_rejection_passes_existing_integrity_gate_without_success(tmp_path, monkeypatch):
    from external_baselines.cddm.model import CDDMConfig, CascadedDiscreteDiffusion
    from tools import run_external_four_pipeline as pipeline
    model = CascadedDiscreteDiffusion(CDDMConfig(hidden_dim=32, heads=4,
        command_layers=1, parameter_layers=1, diffusion_steps=2, dropout=0)).eval()
    raw = torch.full((1, 60), 5, dtype=torch.long)
    raw[0, 26] = 3  # 286 effective parameters before EOS; retain its raw suffix.
    monkeypatch.setattr(model.command_chain, "reverse_sample", lambda *a, **kw: raw.clone())
    output = tmp_path / "smoke"
    work = output / "train_00000/view_00/step_000"
    work.mkdir(parents=True)
    points = torch.randn(1, 12, 3)
    with pytest.raises(RepresentationError) as caught:
        runner.sample_native_actions(model, "cddm", points, points, torch.zeros(1, 24, dtype=torch.long),
            executor=object(), current_step=tmp_path / "current.step",
            row=dict(target_step=str(tmp_path / "measurement_only.step"), sample_id="case"),
            work_dir=work, center=np.zeros(3), scale=1., args=Namespace())
    saved = json.loads((work / "prediction.json").read_text())
    assert saved["raw_commands"] == raw.tolist() and saved["parameters"] is None
    assert saved["effective_parameter_count"] == 286
    checkpoint = tmp_path / "last.pt"
    torch.save({"synthetic_unit_test_only": True}, checkpoint)
    inputs = dict(datasets=dict(dataset=dict(sha256="dataset_receipt")),
        canonical_catalog=dict(trajectories_sha256="manifest_receipt", selection_sha256="selection_receipt",
                               canonical_trajectories=720, canonical_transitions=1877))
    trajectory = dict(trajectory_id="train_00000", execution_completed=False, strict_completed=False,
        steps=[dict(inference_completed=False, executed=False, solid_valid=False, strict_success=False,
                    sampling_receipt={"seed": 20261016}, task_goal_input_sha256="goal_receipt",
                    error=f"{type(caught.value).__name__}:{caught.value}")])
    report = dict(status="COMPLETE_EVALUATION", method="cddm", checkpoint=str(checkpoint),
        checkpoint_sha256=file_sha256(checkpoint), checkpoint_was_smoke=False, dataset_sha256="dataset_receipt",
        canonical_catalog=inputs["canonical_catalog"], config=dict(pipeline.SAMPLING, max_trajectories=1, prepare_only=False),
        plan=[dict(trajectory_id="train_00000", view_id=0, declared_steps=3, planned_steps=3)],
        trajectories=[trajectory])
    (output / "report.json").write_text(json.dumps(report))
    evidence = pipeline.verify_evaluation(output, "cddm", checkpoint, inputs, smoke=True)
    assert evidence["real_smoke_completed"] and not evidence["execution_success"]
    counts = runner.aggregate([trajectory], planned_instances=720, planned_steps=1877)
    assert counts["planned_trajectory_instances"] == 720 and counts["planned_steps"] == 1877
    assert counts["completed_trajectory_instances"] == 0 and counts["trajectory_execution_rate"] == 0


def error_rollout(tmp_path, monkeypatch, error):
    """Exercise all rollout exception boundaries with no external CAD process."""
    source = catalog(tmp_path)
    dataset = tmp_path / "dataset.pt"
    language = dict(vocab=[str(i) for i in range(31)], max_tokens=24)
    torch.save(dict(schema=SCHEMA, status="COMPLETE", spec=dict(language_contract=language)), dataset)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(dict(schema="external_baselines.checkpoint.v1", method="cddm", dataset_path=str(dataset)), checkpoint)
    goal = tmp_path / "goal.npz"
    surface = dict(points=np.zeros((512, 3), np.float32), normals=np.ones((512, 3), np.float32))
    np.savez(goal, **surface)
    class Actor(nn.Module):
        def sample(self, *args, **kwargs):
            raise error
    from external_baselines import runtime
    monkeypatch.setattr(runtime, "load_checkpoint", lambda *_: (Actor(), {}))
    monkeypatch.setattr(runner, "_render", lambda *a, **kw: (surface, {}))
    monkeypatch.setattr(runner, "_template_task", lambda row, _: dict(
        text="original fixed words", ids=[1] + [0] * 23, center=np.zeros(3, np.float32), scale=1.,
        goal_point_path=str(goal), goal_step=row["goal_step"]))
    output = tmp_path / "rollout"
    command = ["--checkpoint", str(checkpoint), "--source-dir", str(source),
               "--output-dir", str(output), "--raw-points", "512", "--cpu-threads", "1"]
    return output, command


@pytest.mark.parametrize("error", [MemoryError("CPU allocation failed"),
    torch.OutOfMemoryError("GPU allocation failed"), RuntimeError("CUDA error: out of memory")])
def test_oom_saves_step_and_trajectory_receipts_then_fails_evaluation_with_original_error(tmp_path, monkeypatch, error):
    output, command = error_rollout(tmp_path, monkeypatch, error)
    with pytest.raises(type(error)) as caught:
        runner.main(command)
    assert caught.value is error
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAILED" and report["failure_kind"] == "infrastructure_oom"
    assert report["error"] == f"{type(error).__name__}:{error}"
    assert len(report["plan"]) == 2 and sum(row["planned_steps"] for row in report["plan"]) == 4
    assert len(report["trajectories"]) == 1
    first = report["trajectories"][0]
    assert first["failure_kind"] == "infrastructure_oom" and len(first["steps"]) == 1
    assert first["steps"][0]["failure_kind"] == "infrastructure_oom"
    assert (output / "trajectory_0/view_00/step_000/record.json").is_file()
    assert (output / "trajectory_0/view_00/trajectory.json").is_file()


@pytest.mark.parametrize("error", [RepresentationError("native_parameter_capacity:286>280"),
    ValueError("invalid predicted geometry"), RuntimeError("predicted_native_CAD_failed")])
def test_model_prediction_errors_remain_scored_failures_and_preserve_full_plan(tmp_path, monkeypatch, error):
    output, command = error_rollout(tmp_path, monkeypatch, error)
    runner.main(command)
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "COMPLETE_EVALUATION" and "failure_kind" not in report
    assert report["aggregate"]["planned_trajectory_instances"] == 2
    assert report["aggregate"]["planned_steps"] == 4
    assert report["aggregate"]["attempted_trajectory_instances"] == 2
    assert report["aggregate"]["completed_trajectory_instances"] == 0
    assert all(row["steps"][0]["error"] == f"{type(error).__name__}:{error}" for row in report["trajectories"])
