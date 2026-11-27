import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools import run_react_gt_state_teacher_forced as runner


def point_values():
    return {"current_points": torch.zeros(512, 3), "current_normals": torch.ones(512, 3),
            "goal_points": torch.ones(512, 3), "goal_normals": torch.zeros(512, 3),
            "normalization_center": torch.zeros(3), "normalization_scale": torch.tensor(10.)}


def history(n):
    return dict(commands=torch.zeros(1, n, dtype=torch.long), parameters=torch.zeros(1, n, 16, dtype=torch.long),
                returns=torch.ones(1, n), scaffolds=torch.zeros(1, n, 512, dtype=torch.bool),
                remaining_return=torch.ones(1), scaffold_mask=torch.zeros(1, 512, dtype=torch.bool))


def test_points_are_not_normalized_twice():
    values = point_values()
    values["current_points"].fill_(.25)
    current, goal = runner.point_inputs(values, "cpu")
    assert current.shape == goal.shape == (1, 512, 6)
    assert torch.equal(current[0, :, :3], values["current_points"])
    assert torch.equal(current[0, :, 3:], values["current_normals"])


@pytest.mark.parametrize("key", ["goal_points", "goal_normals", "normalization_center", "normalization_scale"])
def test_fixed_goal_rejects_changed_population_order_or_frame(key):
    a, b = point_values(), point_values()
    b[key].reshape(-1)[0] += 1
    with pytest.raises(ValueError, match="changes fixed goal"):
        runner.verify_fixed_goal(b, a)


def test_history_cannot_rewrite_prior_actions():
    old, new = history(2), history(3)
    new["commands"][0, 0] = 1
    with pytest.raises(ValueError, match="rewrote its prefix"):
        runner.validate_history(new, old)


@pytest.mark.parametrize("key", ["returns", "parameters", "scaffolds"])
def test_history_cannot_rewrite_prior_conditions(key):
    old, new = history(2), history(3)
    new[key].reshape(-1)[0] = 0 if key == "returns" else 1
    with pytest.raises(ValueError, match="rewrote its prefix"):
        runner.validate_history(new, old)


def test_recovery_keeps_predicted_prefix_after_decode_failure(tmp_path):
    old, new = history(2), history(3)
    torch.save(new, tmp_path / "predicted_react_history.pt")
    recovered = runner.recover_history(tmp_path, old, "cpu")
    assert recovered["commands"].shape[1] == 3


def reference_fixture(tmp_path):
    path = tmp_path / "train_00000/step_000/case.json"
    work = path.parent / "work_001"
    work.mkdir(parents=True)
    point_path = work / "actor_point_inputs.pt"
    torch.save(point_values(), point_path)
    row = dict(sample_id="sample", current_step="/tmp/input.step", target_step="/tmp/target.step")
    case = dict(trajectory_id="train_00000", position=0, sample_id="sample", view_id=0,
                observation_source="GT_current_STEP_teacher_forcing", inference_completed=True,
                current_step=row["current_step"], target_step=row["target_step"], work_directory=str(work),
                artifact_sha256={str(point_path): runner.file_sha256(point_path)},
                sampling_receipt=dict(trajectory_id="train_00000", position=0, view_id=0, round_id=0,
                                      stage="autonomous_eval", seed=20261016, raw_points=16384, input_points=512),
                prediction={"this_field_is_never_used_as_input": True})
    path.write_text(json.dumps(case))
    return path, row, point_path


def test_reference_binds_identity_paths_and_actual_point_asset(tmp_path):
    path, row, _ = reference_fixture(tmp_path)
    values, declared = runner.load_reference(path, row, "train_00000", 0)
    assert set(values) == set(runner.POINT_KEYS + runner.FRAME_KEYS)
    assert declared["point_inputs_sha256"]
    with pytest.raises(ValueError, match="identity mismatch"):
        runner.load_reference(path, row, "wrong_trajectory", 0)
    with pytest.raises(ValueError, match="current_step mismatch"):
        runner.load_reference(path, dict(row, current_step="/tmp/wrong.step"), "train_00000", 0)


def test_reference_rejects_mutated_point_asset(tmp_path):
    path, row, point_path = reference_fixture(tmp_path)
    values = point_values()
    values["current_points"][0, 0] = 1
    torch.save(values, point_path)
    with pytest.raises(ValueError, match="asset hash mismatch"):
        runner.load_reference(path, row, "train_00000", 0)


@pytest.mark.parametrize("context", [1, 256])
def test_failed_edit_does_not_skip_suffix_or_replace_gt_state(tmp_path, monkeypatch, context):
    from external_baselines import execution
    monkeypatch.setattr(execution, "NativeCADExecutor", lambda *a, **k: object())
    values = point_values()
    monkeypatch.setattr(runner, "load_reference", lambda *a, **k: (values, {}))
    monkeypatch.setattr(runner, "_template_task", lambda *a: dict(center=values["normalization_center"].numpy(),
        scale=10., ids=[1] * 24, text="fixed task"))
    rows = []
    for i in range(2):
        path = tmp_path / f"GT_{i}.step"
        path.write_text(f"GT state {i}")
        rows.append(dict(sample_id=f"s{i}", canonical_step_index=i, current_step=str(path), target_step="measurement_only"))
    inputs_seen = []
    def sample(model, method, current, goal, tokens, **kwargs):
        inputs_seen.append((kwargs["current_step"], kwargs["react_history"]))
        n = len(inputs_seen)
        torch.save(history(n), kwargs["work_dir"] / "predicted_react_history.pt")
        (kwargs["work_dir"] / "prediction.json").write_text("{}")
        if n == 1:
            raise runner.RepresentationError("bad_first_edit")
        (kwargs["work_dir"] / "native_prediction.json").write_text("{}")
        return {}, dict(executed=False, solid_valid=False, error="bad_second_CAD"), history(n)
    monkeypatch.setattr(runner, "sample_native_actions", sample)
    args = SimpleNamespace(output_dir=tmp_path / "new", freecad_cmd="unused", raw_points=16384)
    instance = dict(trajectory_id="train_00000", rows=rows)
    refs = [dict(case_path="unused", sampling_receipt={}) for _ in rows]
    out = runner.run_trajectory(args, instance, refs, {}, SimpleNamespace(config=SimpleNamespace(max_sequence=context)), "cpu", 4.196)
    assert len(out["steps"]) == 2
    assert inputs_seen[0][1] is None
    if context == 256:
        assert [x[0] for x in inputs_seen] == [Path(r["current_step"]) for r in rows]
        assert inputs_seen[1][1]["commands"].shape[1] == 1
        assert all(s["inference_completed"] for s in out["steps"])
    else:
        assert len(inputs_seen) == 1
        assert out["steps"][1]["history_blocked"]
        assert out["steps"][1]["react_history_tokens_after"] == 1
        assert not out["steps"][1]["inference_completed"]
    assert not out["execution_completed"]
