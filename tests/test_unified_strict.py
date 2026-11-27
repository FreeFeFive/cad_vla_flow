"""Independent contracts for a single serialized-STEP measurement protocol."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import pytest

from external_baselines import unified_strict as unified
from external_baselines.strict_assessment import aggregate_method
from minimal_cad.cad_validation import DEFAULT_THRESHOLDS


def valid_step(position=0):
    return {"position": position, "sample_id": f"sample_{position}", "executed": True,
        "solid_valid": True, "output_step": f"original/result_{position}.step",
        "input_step": f"original/result_{position-1}.step" if position else "original/start.step",
        "target_step_measurement_only": f"gt/target_{position}.step",
        "execution": {"metrics": {"point_chamfer_norm": 0, "point_fscore_2pct": 1,
            "kernel_metric_available": True, "kernel_symmetric_difference_rel_change": 0}}}


def measurement(**changes):
    result = {"point_metric_available": True, "point_chamfer_norm": 0.01,
        "point_fscore_2pct": 0.95, "point_count_pred": 20, "point_count_gt": 20,
        "serialized_result_valid": True, "serialized_result_container_valid": True,
        "serialized_result_body_count": 1, "serialized_target_body_count": 1,
        "serialized_volume_rel_error": 0.1, "serialized_area_rel_error": 0.1,
        "kernel_metric_available": True, "kernel_symmetric_difference_rel_change": 0.1}
    return {**result, **changes}


def report(lengths=(3, 3)):
    return {"plan": [{"trajectory_id": f"train_{i:05d}", "view_id": 0,
        "declared_steps": length, "planned_steps": length} for i, length in enumerate(lengths)],
        "trajectories": [{"trajectory_id": f"train_{i:05d}", "view_id": 0,
            "steps": [valid_step(p) for p in range(length)]} for i, length in enumerate(lengths)]}


def test_old_renderer_pass_cannot_skip_new_serialized_point_measurement():
    step = valid_step()
    result = unified.classify_unified(step)
    assert result["strict_success"] is None and result["requires_measurement"]
    assert result["checks"]["point_chamfer_norm"] is None
    assert result["checks"]["point_fscore_2pct"] is None


@pytest.mark.parametrize("old_points", [
    {"point_chamfer_norm": 0, "point_fscore_2pct": 1},
    {"point_chamfer_norm": 99, "point_fscore_2pct": 0},
    {"point_chamfer_norm": None, "point_fscore_2pct": None}, {}])
def test_only_new_points_decide_even_if_historical_renderer_disagrees(old_points):
    step = valid_step()
    step["execution"]["metrics"] = old_points
    step["metrics"] = old_points
    step["point_chamfer_norm"] = 99
    step["point_fscore_2pct"] = 0
    assert unified.classify_unified(step, measurement())["strict_success"] is True
    assert unified.classify_unified(step, measurement(point_chamfer_norm=0.051))["strict_success"] is False


@pytest.mark.parametrize("field", ["point_chamfer_norm", "point_fscore_2pct"])
def test_absent_new_point_measurement_is_unknown_not_historical_fallback(field):
    measured = measurement()
    del measured[field]
    result = unified.classify_unified(valid_step(), measured)
    assert result["strict_success"] is None
    assert result["checks"][field] is None


def test_unavailable_new_points_cannot_be_promoted_by_unverified_values():
    result = unified.classify_unified(valid_step(), measurement(point_metric_available=False))
    assert result["strict_success"] is None


def test_historical_inclusive_thresholds_are_preserved_and_inputs_immutable():
    step = valid_step()
    measured = measurement(point_chamfer_norm=0.05, point_fscore_2pct=0.75,
        serialized_volume_rel_error=0.25, serialized_area_rel_error=0.25,
        kernel_symmetric_difference_rel_change=0.35)
    originals = copy.deepcopy((step, measured))
    result = unified.classify_unified(step, measured)
    assert result["strict_success"] is True
    assert result["thresholds"] == DEFAULT_THRESHOLDS
    assert (step, measured) == originals


@pytest.mark.parametrize("field,value", [
    ("point_chamfer_norm", -0.01), ("point_chamfer_norm", math.nan),
    ("point_fscore_2pct", math.inf), ("point_fscore_2pct", 1.01),
    ("serialized_volume_rel_error", 0.251), ("serialized_area_rel_error", 0.251),
    ("serialized_result_body_count", 0), ("serialized_result_body_count", 2),
    ("kernel_symmetric_difference_rel_change", 0.351)])
def test_known_bad_new_geometry_cannot_pass(field, value):
    assert unified.classify_unified(valid_step(), measurement(**{field: value}))["strict_success"] is False


def test_known_point_failure_decides_even_when_safe_boolean_is_unknown():
    result = unified.classify_unified(valid_step(), measurement(
        point_fscore_2pct=0.2, kernel_metric_available=False,
        kernel_symmetric_difference_rel_change=None))
    assert result["strict_success"] is False
    assert "point_fscore_2pct" in result["failure_checks"]


def test_missing_safe_boolean_remains_unknown_and_is_not_imputed_zero():
    result = unified.classify_unified(valid_step(), measurement(
        kernel_metric_available=False, kernel_symmetric_difference_rel_change=0))
    assert result["strict_success"] is None
    assert result["checks"]["kernel_symmetric_difference_rel_change"] is None


@pytest.mark.parametrize("field,value", [("executed", False), ("solid_valid", False), ("output_step", None)])
def test_original_execution_failure_cannot_be_promoted_by_new_measurement(field, value):
    step = valid_step()
    step[field] = value
    result = unified.classify_unified(step, measurement())
    assert result["strict_success"] is False
    assert not unified.classify_unified(step)["requires_measurement"]


def test_failed_and_unknown_steps_keep_complete_trajectory_denominator():
    original = report()
    results = {(t["trajectory_id"], 0, s["position"]): unified.classify_unified(s, measurement())
        for t in original["trajectories"] for s in t["steps"]}
    results[("train_00000", 0, 0)] = unified.classify_unified(valid_step(), measurement(
        point_chamfer_norm=0.2))
    results[("train_00000", 0, 1)] = unified.classify_unified(valid_step(1), measurement(
        kernel_metric_available=False))
    results[("train_00001", 0, 2)] = unified.classify_unified(valid_step(2), measurement(
        kernel_metric_available=False))
    totals = aggregate_method(original, results)
    assert totals["planned_steps"] == 6 and totals["planned_trajectory_instances"] == 2
    assert totals["strict_steps"] == 3 and totals["strict_unknown_steps"] == 2
    assert totals["strict_trajectory_instances_failed"] == 1
    assert totals["strict_trajectory_instances_unknown"] == 1
    assert totals["strict_trajectory_rate_lower_bound"] == 0
    assert totals["strict_trajectory_rate_upper_bound"] == 0.5


def test_full_720_1877_plan_remains_fixed_after_early_execution_failures():
    original = report(tuple(3 if i < 437 else 2 for i in range(720)))
    for trajectory in original["trajectories"]:
        trajectory["steps"] = [{"position": 0, "executed": False, "solid_valid": False}]
    totals = aggregate_method(original, {})
    assert totals["planned_steps"] == 1877 and totals["planned_trajectory_instances"] == 720
    assert totals["strict_failed_steps"] == 1877
    assert totals["strict_trajectory_instances_failed"] == 720


def test_normalized_report_accepts_actual_outer_predecessor():
    original = report()
    unified.validate_normalized_report(original)


def test_normalized_report_rejects_wrong_outer_predecessor():
    original = report()
    original["trajectories"][0]["steps"][1]["input_step"] = "gt/previous_GT.step"
    with pytest.raises(ValueError):
        unified.validate_normalized_report(original)


@pytest.mark.parametrize("mutation", ["duplicate_trajectory", "duplicate_position", "gap", "truncated_plan"])
def test_normalized_report_rejects_duplicate_or_incomplete_identity(mutation):
    original = report()
    if mutation == "duplicate_trajectory":
        original["trajectories"].append(copy.deepcopy(original["trajectories"][0]))
    elif mutation == "duplicate_position":
        original["trajectories"][0]["steps"].append(copy.deepcopy(original["trajectories"][0]["steps"][0]))
    elif mutation == "gap":
        del original["trajectories"][0]["steps"][1]
    else:
        original["plan"][0]["declared_steps"] += 1
    with pytest.raises(ValueError):
        unified.validate_normalized_report(original)


@pytest.fixture
def saved_step_assets(tmp_path):
    original = tmp_path / "immutable_rollout"
    original.mkdir()
    paths = {name: original / f"{name}.step" for name in ("current", "target", "result")}
    for name, path in paths.items():
        path.write_bytes(("unchanged_" + name).encode())
    script = original / "execute.py"
    payload = {"current_step": str(paths["current"]), "target_step": str(paths["target"]),
        "output_step": str(paths["result"]), "point_sample_count": 4096, "tessellation_tolerance": 0.2}
    script.write_text("import json\nPAYLOAD = json.loads(" + repr(json.dumps(payload)) + ")\n")
    case = original / "case.json"
    case.write_text('{"saved_case": true}\n')
    step = valid_step()
    step.update(source_kind="ours", worker_script=str(script), worker_sha256=unified.sha256(script),
        input_step=str(paths["current"]), input_step_sha256=unified.sha256(paths["current"]),
        output_step=str(paths["result"]), output_step_sha256=unified.sha256(paths["result"]),
        target_step_measurement_only=str(paths["target"]), target_step_sha256=unified.sha256(paths["target"]),
        source_case=str(case), source_case_sha256=unified.sha256(case))
    return step, paths, script


def test_provenance_binds_actual_outer_current_gt_and_serialized_output(saved_step_assets):
    step, paths, _ = saved_step_assets
    before = {p: p.read_bytes() for p in paths.values()}
    bound = unified.verify_step(step)
    assert {k: bound[k] for k in paths} == {k: str(v.resolve()) for k, v in paths.items()}
    assert all(bound[f"{k}_sha256"] == unified.sha256(v) for k, v in paths.items())
    assert all(p.read_bytes() == content for p, content in before.items())


@pytest.mark.parametrize("which", ["current", "target", "result"])
def test_modified_serialized_geometry_is_rejected(saved_step_assets, which):
    step, paths, _ = saved_step_assets
    paths[which].write_bytes(b"changed serialized geometry")
    with pytest.raises(ValueError):
        unified.verify_step(step)


def test_modified_original_worker_is_rejected(saved_step_assets):
    step, _, script = saved_step_assets
    script.write_text(script.read_text() + "\n# changed source\n")
    with pytest.raises(ValueError):
        unified.verify_step(step)


def test_payload_is_parsed_without_executing_the_historical_worker(saved_step_assets, tmp_path):
    step, _, script = saved_step_assets
    sentinel = tmp_path / "worker_side_effect"
    script.write_text(f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('bad')\n" + script.read_text())
    step["worker_sha256"] = unified.sha256(script)
    unified.verify_step(step)
    assert not sentinel.exists()


def test_external_multi_ext_payload_current_does_not_replace_outer_current(saved_step_assets):
    step, paths, script = saved_step_assets
    internal = script.parent / "last_internal_current.step"
    internal.write_bytes(b"intermediate result within one outer step")
    payload = {"current_step": str(internal), "target_step": str(paths["target"]),
        "output_step": str(paths["result"])}
    script.write_text("import json\nPAYLOAD = json.loads(" + repr(json.dumps(payload)) + ")\n")
    step.update(source_kind="external", worker_sha256=unified.sha256(script))
    result = unified.verify_step(step)
    assert result["current"] == str(paths["current"].resolve())
    assert result["current"] != str(internal.resolve())


def test_ours_payload_must_reference_its_actual_outer_current(saved_step_assets):
    step, paths, script = saved_step_assets
    payload = {"current_step": "different_current.step", "target_step": str(paths["target"]),
        "output_step": str(paths["result"])}
    script.write_text("import json\nPAYLOAD = json.loads(" + repr(json.dumps(payload)) + ")\n")
    step["worker_sha256"] = unified.sha256(script)
    with pytest.raises(ValueError):
        unified.verify_step(step)


class Shape:
    """Small FreeCAD-like shape exposing only the renderer's public contract."""

    def __init__(self, points, *, bounds=None, tessellation_error=False):
        self.points = [tuple(map(float, point)) for point in points]
        if bounds is None:
            values = np.asarray(self.points)
            bounds = values.min(axis=0), values.max(axis=0)
        low, high = bounds
        self.BoundBox = SimpleNamespace(**{
            axis + suffix: float(values[index])
            for index, axis in enumerate("XYZ")
            for suffix, values in (("Min", low), ("Max", high), ("Length", np.asarray(high) - low))})
        self.tessellation_error = tessellation_error
        self.tolerances = []

    def tessellate(self, tolerance):
        self.tolerances.append(tolerance)
        if self.tessellation_error:
            raise RuntimeError("fixture tessellation failure")
        return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in self.points], []


def test_exact_kdtree_matches_independent_bruteforce_legacy_point_math():
    rng = np.random.default_rng(30419)
    predicted = rng.normal(size=(41, 3))
    target = rng.normal(size=(57, 3))
    # Coincident and nearby points ensure nonzero precision and recall.
    predicted[:8] = target[:8] + 0.005
    pred_shape, target_shape = Shape(predicted), Shape(target)
    result = unified.point_metrics(pred_shape, target_shape)
    distances = np.linalg.norm(predicted[:, None, :] - target[None, :, :], axis=2)
    a, b = distances.min(axis=1), distances.min(axis=0)
    diagonal = float(np.linalg.norm(target.max(axis=0) - target.min(axis=0)))
    chamfer = 0.5 * (sum(map(float, a)) / len(a) + sum(map(float, b)) / len(b))
    precision, recall = float(np.mean(a <= 0.02 * diagonal)), float(np.mean(b <= 0.02 * diagonal))
    fscore = 2 * precision * recall / max(precision + recall, 1e-12)
    assert result["point_chamfer"] == pytest.approx(chamfer, abs=1e-14)
    assert result["point_chamfer_norm"] == pytest.approx(chamfer / diagonal, abs=1e-14)
    assert result["point_fscore_2pct"] == pytest.approx(fscore, abs=1e-14)
    assert result["point_count_pred"] == len(predicted)
    assert result["point_count_gt"] == len(target)
    assert pred_shape.tolerances == target_shape.tolerances == [0.2]


def test_point_normalization_and_fscore_radius_use_gt_bbox_only():
    predicted = Shape([(0, 0, 0), (0.019, 0, 0)], bounds=((0, 0, 0), (100, 100, 100)))
    target = Shape([(0, 0, 0), (1, 0, 0)], bounds=((0, 0, 0), (1, 0, 0)))
    result = unified.point_metrics(predicted, target)
    assert result["point_target_bbox_diagonal"] == 1
    assert result["point_threshold_2pct"] == 0.02
    assert result["point_fscore_2pct"] == pytest.approx(2 / 3)
    assert result["point_chamfer_norm"] == pytest.approx((0.019 / 2 + 0.981 / 2) / 2)


def test_tessellation_point_cap_preserves_legacy_ordered_stride():
    vertices = [(i, i % 7, 0) for i in range(17001)]
    shape = Shape(vertices)
    actual = unified.deterministic_points(shape)
    assert actual == [tuple(map(float, point)) for point in vertices[::2]][:16384]
    assert shape.tolerances == [0.2]


@pytest.mark.parametrize("raises", [False, True])
def test_empty_or_failed_tessellation_uses_ordered_eight_bbox_corners(raises):
    shape = Shape([], bounds=((1, 2, 3), (4, 6, 8)), tessellation_error=raises)
    assert unified.deterministic_points(shape) == [
        (float(x), float(y), float(z)) for x in (1, 4) for y in (2, 6) for z in (3, 8)]


def test_nonfinite_tessellation_cannot_produce_false_pass():
    shape = Shape([(math.nan, 0, 0)], bounds=((0, 0, 0), (1, 1, 1)))
    with pytest.raises(ValueError, match="nonfinite_tessellation_points"):
        unified.deterministic_points(shape)


@pytest.fixture
def report_tree(tmp_path):
    ours_root, external_root = tmp_path / "ours", tmp_path / "external"
    plan = [{"trajectory_id": f"train_{i:05d}", "view_id": 0,
        "planned_steps": 3 if i < 437 else 2, "declared_steps": 3 if i < 437 else 2}
        for i in range(720)]
    for shard in range(2):
        selected = plan[shard::2]
        summary = {"status": "COMPLETE", "checkpoint": "unchanged_model/final.pt",
            "checkpoint_sha256": "same_model_both_shards", "rollin_policy": "autonomous_actor",
            "gt_state_feedback_used": False, "trajectories": copy.deepcopy(selected),
            "steps": [{"trajectory_id": p["trajectory_id"], "view_id": 0, "position": 0,
                "sample_id": p["trajectory_id"] + "_sample0", "executed": False, "solid_valid": False,
                "current_step": "initial.step", "target_step": p["trajectory_id"] + "_gt.step"}
                for p in selected]}
        path = ours_root / f"round03_autonomous_gpu{shard}/summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary))
    for method in unified.METHODS[1:]:
        value = {"method": method, "status": "COMPLETE_EVALUATION", "checkpoint": "other_model/last.pt",
            "plan": copy.deepcopy(plan), "trajectories": [{"trajectory_id": p["trajectory_id"],
                "view_id": 0, "planned_steps": p["planned_steps"], "steps": [{
                    "position": 0, "sample_id": p["trajectory_id"] + "_sample0", "executed": False,
                    "solid_valid": False, "input_step": "initial.step", "output_step": None,
                    "target_step_measurement_only": p["trajectory_id"] + "_gt.step"}]} for p in plan]}
        path = external_root / f"{method}_closedloop_full_v1/report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    return ours_root, external_root


def test_load_merges_disjoint_ours_shards_and_binds_all_original_reports(report_tree):
    ours_root, external_root = report_tree
    before = {path: path.read_bytes() for root in report_tree for path in root.rglob("*.json")}
    reports, bindings = unified.load_reports(ours_root, external_root)
    assert set(reports) == {"ours", "deepcad", "transcad", "react", "cddm"}
    assert len(bindings) == 6
    assert len(reports["ours"]["trajectories"]) == 720
    for report in reports.values():
        assert len(report["plan"]) == 720
        assert sum(p["planned_steps"] for p in report["plan"]) == 1877
    assert all(path.read_bytes() == content for path, content in before.items())
    assert all(binding["sha256"] == unified.sha256(binding["path"]) for binding in bindings.values())


def test_duplicate_ours_trajectory_across_shards_is_rejected(report_tree):
    ours_root, external_root = report_tree
    paths = [ours_root / f"round03_autonomous_gpu{i}/summary.json" for i in range(2)]
    first, second = [json.loads(path.read_text()) for path in paths]
    second["trajectories"][0] = copy.deepcopy(first["trajectories"][0])
    second["steps"][0] = copy.deepcopy(first["steps"][0])
    paths[1].write_text(json.dumps(second))
    with pytest.raises(ValueError, match="duplicate"):
        unified.load_reports(ours_root, external_root)


@pytest.mark.parametrize("field", ["sample_id", "target_step_measurement_only"])
def test_cross_method_recorded_sample_or_gt_mismatch_is_rejected(report_tree, field):
    ours_root, external_root = report_tree
    path = external_root / "react_closedloop_full_v1/report.json"
    value = json.loads(path.read_text())
    value["trajectories"][0]["steps"][0][field] = "different_recorded_identity"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="five_method_recorded_GT_or_sample_differs"):
        unified.load_reports(ours_root, external_root)


def test_two_ours_shards_must_use_the_same_checkpoint(report_tree):
    ours_root, external_root = report_tree
    path = ours_root / "round03_autonomous_gpu1/summary.json"
    value = json.loads(path.read_text())
    value["checkpoint_sha256"] = "different_model"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="ours_shard_checkpoints_differ"):
        unified.load_reports(ours_root, external_root)


def test_worker_embeds_request_and_same_serialized_point_protocol(tmp_path, monkeypatch):
    directory = tmp_path / "new_worker"
    paths = {name: str(tmp_path / (name + ".step")) for name in ("current", "target", "result")}
    calls = []

    def subprocess(command, **kwargs):
        calls.append(command)
        source = (directory / "measure.py").read_text()
        compile(source, "generated_measure.py", "exec")
        assert command == ["/unused/freecad", "--user-cfg", str(directory / "user.cfg"),
            "--system-cfg", str(directory / "system.cfg"), str(directory / "measure.py")]
        assert str(directory / "request.json") not in command
        assert "REQUEST_PATH_LITERAL" not in source and "sys.argv[1]" not in source
        request = json.loads((directory / "request.json").read_text())
        assert {key: request[key] for key in paths} == paths
        assert request["point_sample_count"] == 16384 and request["tessellation_tolerance"] == 0.2
        assert request["thresholds"] == DEFAULT_THRESHOLDS
        assert all(kwargs["env"][key] == "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
        (directory / "metrics.json").write_text(json.dumps(measurement()))
        return SimpleNamespace(returncode=0, stdout="fixture", stderr="")

    monkeypatch.setattr(unified.subprocess, "run", subprocess)
    result, receipt = unified.run_measurement(paths, directory, freecad_cmd="/unused/freecad", timeout=1)
    assert result == measurement() and len(calls) == 1
    assert receipt["returncode"] == 0 and receipt["geometry_files_modified"] is False
    assert receipt["metrics_sha256"] == unified.sha256(directory / "metrics.json")


def test_failed_worker_persists_unknown_and_hash_receipt_for_safe_resume(tmp_path, monkeypatch):
    directory = tmp_path / "failed_worker"
    paths = {name: str(tmp_path / (name + ".step")) for name in ("current", "target", "result")}
    monkeypatch.setattr(unified.subprocess, "run", lambda *_a, **_k: SimpleNamespace(
        returncode=9, stdout="", stderr="fixture failure"))
    result, receipt = unified.run_measurement(paths, directory, freecad_cmd="/unused/freecad", timeout=1)
    assert result["kernel_metric_available"] is False and "measurement_error" in result
    assert unified.classify_unified(valid_step(), result)["strict_success"] is None
    assert json.loads((directory / "metrics.json").read_text()) == result
    assert receipt["metrics_sha256"] == unified.sha256(directory / "metrics.json")
    assert receipt["returncode"] == 9
