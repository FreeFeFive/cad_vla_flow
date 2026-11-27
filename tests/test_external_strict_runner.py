"""Protect immutable rollout artifacts and bind resumable strict measurements."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import assess_external_strict as runner


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


@pytest.fixture
def report_paths(tmp_path):
    run_root = tmp_path / "runs"
    run_root.mkdir()
    reports = {method: {"method": method,
        "checkpoint": str(run_root / f"{method}_train_full_v1" / "last.pt")}
        for method in runner.METHODS}
    return run_root, reports


def test_new_assessment_directory_is_allowed_without_creating_it(report_paths):
    run_root, reports = report_paths
    output = run_root / "offline_strict_v1"
    runner.validate_output_directory(output, run_root, reports)
    assert not output.exists()


@pytest.mark.parametrize("protected,nested", [
    ("", False), ("deepcad_train_full_v1", False), ("deepcad_train_full_v1", True),
    ("react_closedloop_full_v1", False), ("react_closedloop_full_v1", True),
    ("four_closedloop_summary_full_v1", False), ("four_closedloop_summary_full_v1", True),
])
@pytest.mark.parametrize("resume", [False, True])
def test_original_result_trees_are_never_adopted(report_paths, protected, nested, resume):
    run_root, reports = report_paths
    output = run_root / protected
    if nested:
        output = output / "train_00000" / "step_000"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", {"schema": "external_baselines.offline_strict_config.v1"})
    before = (output / "config.json").read_bytes()
    with pytest.raises(ValueError, match="refusing_to_write_inside_original_results"):
        runner.validate_output_directory(output, run_root, reports, resume=resume)
    assert (output / "config.json").read_bytes() == before


def test_symlink_cannot_bypass_original_directory_protection(report_paths, tmp_path):
    run_root, reports = report_paths
    protected = run_root / "deepcad_closedloop_full_v1"
    protected.mkdir()
    alias = tmp_path / "apparently_new_assessment"
    alias.symlink_to(protected, target_is_directory=True)
    with pytest.raises(ValueError, match="refusing_to_write_inside_original_results"):
        runner.validate_output_directory(alias, run_root, reports, resume=True)


@pytest.mark.parametrize("config", [None, {}, {"schema": "unrelated.original.results.v1"}])
def test_resume_requires_owned_strict_configuration(report_paths, config):
    run_root, reports = report_paths
    output = run_root / "unrelated_existing_output"
    output.mkdir()
    if config is not None:
        write_json(output / "config.json", config)
    with pytest.raises(ValueError, match="resume_requires_existing_strict_assessment_config"):
        runner.validate_output_directory(output, run_root, reports, resume=True)
    with pytest.raises(FileExistsError, match="new_assessment_output_must_not_exist"):
        runner.validate_output_directory(output, run_root, reports)


def test_existing_strict_directory_can_resume(report_paths):
    run_root, reports = report_paths
    output = run_root / "offline_strict_v1"
    write_json(output / "config.json", {"schema": "external_baselines.offline_strict_config.v1"})
    runner.validate_output_directory(output, run_root, reports, resume=True)


def test_payload_extraction_never_executes_original_worker(tmp_path):
    marker = tmp_path / "worker_was_executed"
    payload = {"target_step": "target.step", "output_step": "result.step"}
    script = tmp_path / "execute.py"
    script.write_text("from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('must not execute')\n"
        f"PAYLOAD = json.loads({json.dumps(payload)!r})\n")
    assert runner.worker_payload(script) == payload
    assert not marker.exists()


@pytest.mark.parametrize("assignment", [
    "", "PAYLOAD = {}", "PAYLOAD = json.loads('{}')\nPAYLOAD = json.loads('{}')",
    "PAYLOAD = dangerous()", "PAYLOAD = json.loads(dangerous())",
    "PAYLOAD = json.loads('{}', '{}')",
])
def test_nonliteral_or_ambiguous_payload_is_rejected(tmp_path, assignment):
    script = tmp_path / "execute.py"
    script.write_text(assignment + "\n")
    with pytest.raises((ValueError, TypeError)):
        runner.worker_payload(script)


def test_payload_expression_cannot_write_files(tmp_path):
    marker = tmp_path / "injected_side_effect"
    script = tmp_path / "execute.py"
    script.write_text("PAYLOAD = json.loads(__import__('pathlib').Path("
        f"{str(marker)!r}).write_text('{{}}'))\n")
    with pytest.raises(ValueError):
        runner.worker_payload(script)
    assert not marker.exists()


@pytest.fixture
def saved_assets(tmp_path):
    original = tmp_path / "original"
    final_dir = original / "ext_001"
    final_dir.mkdir(parents=True)
    current, target, output = original / "current.step", original / "target.step", final_dir / "result.step"
    for path, contents in ((current, b"saved outer input"), (target, b"recorded GT"),
                           (output, b"saved final outer output")):
        path.write_bytes(contents)
    metrics = {"point_metric_available": True, "point_chamfer_norm": 0.01,
        "point_fscore_2pct": 0.95, "point_count_pred": 40, "point_count_gt": 50}
    payload = {"current_step": str(current), "target_step": str(target), "output_step": str(output),
        "point_sample_count": 16384, "tessellation_tolerance": 0.2}
    script = final_dir / "execute.py"
    script.write_text("import json\nPAYLOAD = json.loads(" + repr(json.dumps(payload)) + ")\n")
    write_json(final_dir / "metrics.json", metrics)
    step = {"position": 0, "sample_id": "sample_00000", "executed": True, "solid_valid": True,
        "input_step": str(current), "input_step_sha256": runner.sha256(current),
        "output_step": str(output), "output_step_sha256": runner.sha256(output),
        "target_step_measurement_only": str(target),
        "execution": {"metrics": copy.deepcopy(metrics), "internal_steps": [{
            "output_step": str(output), "worker_sha256": runner.sha256(script),
            "metrics": copy.deepcopy(metrics)}]}}
    trajectory = {"trajectory_id": "train_00000", "view_id": 0}
    args = SimpleNamespace(output_dir=tmp_path / "strict", resume=False,
                           freecad_cmd=Path("/not/a/real/freecad"), timeout=1.0)
    original_bytes = {p: p.read_bytes() for p in original.rglob("*") if p.is_file()}
    return step, trajectory, args, original_bytes


def measurement():
    return {"serialized_result_valid": True, "serialized_result_container_valid": True,
        "serialized_result_body_count": 1, "serialized_target_body_count": 1,
        "serialized_volume_rel_error": 0.01, "serialized_area_rel_error": 0.01,
        "kernel_metric_available": True, "kernel_symmetric_difference_rel_change": 0.01}


def install_worker(monkeypatch, values):
    """Persist genuine hash receipts while substituting only the CAD subprocess."""
    calls = []
    values = iter(values)

    def fake_worker(paths, directory, *, freecad_cmd, timeout, force_kernel=False):
        calls.append(directory)
        directory.mkdir(parents=True, exist_ok=False)
        measured = next(values)
        script = directory / "measure.py"
        script.write_text("# CPU test fixture; FreeCAD is never launched\n")
        request = {k: paths[k] for k in ("result", "target", "current")}
        request.update(output=str(directory / "metrics.json"),
                       thresholds=runner.DEFAULT_THRESHOLDS, force_kernel=force_kernel)
        write_json(directory / "request.json", request)
        write_json(directory / "metrics.json", measured)
        receipt = {"worker_sha256": runner.sha256(script),
            "request_sha256": runner.sha256(directory / "request.json"),
            "metrics_sha256": runner.sha256(directory / "metrics.json"),
            "returncode": 0, "geometry_files_modified": False}
        write_json(directory / "worker_receipt.json", receipt)
        return measured, receipt

    monkeypatch.setattr(runner, "run_worker", fake_worker)
    return calls


def assessment_path(args):
    return args.output_dir / "deepcad/train_00000/view_00/step_000/assessment.json"


def assert_original_unchanged(original_bytes):
    assert all(path.read_bytes() == contents for path, contents in original_bytes.items())


def test_known_pass_resumes_without_reexecuting_measurement(saved_assets, monkeypatch):
    step, trajectory, args, original = saved_assets
    calls = install_worker(monkeypatch, [measurement()])
    first = runner.assess_one("deepcad", trajectory, step, args)
    assert first["strict_success"] is True
    before = assessment_path(args).read_bytes()
    args.resume = True
    assert runner.assess_one("deepcad", trajectory, step, args) == first
    assert len(calls) == 1 and assessment_path(args).read_bytes() == before
    assert_original_unchanged(original)


@pytest.mark.parametrize("field,value", [
    ("method", "cddm"), ("trajectory_id", "train_other"), ("view_id", 1),
    ("position", 1), ("sample_id", "wrong_sample"),
])
def test_resume_rejects_assessment_for_another_step(saved_assets, monkeypatch, field, value):
    step, trajectory, args, _ = saved_assets
    install_worker(monkeypatch, [measurement()])
    result = runner.assess_one("deepcad", trajectory, step, args)
    result[field] = value
    write_json(assessment_path(args), result)
    args.resume = True
    with pytest.raises(ValueError, match="resume_assessment_identity_changed"):
        runner.assess_one("deepcad", trajectory, step, args)


def test_resume_rejects_changed_provenance(saved_assets, monkeypatch):
    step, trajectory, args, _ = saved_assets
    install_worker(monkeypatch, [measurement()])
    result = runner.assess_one("deepcad", trajectory, step, args)
    result["provenance"]["target_sha256"] = "altered"
    write_json(assessment_path(args), result)
    args.resume = True
    with pytest.raises(ValueError, match="resume_saved_STEP_or_point_provenance_changed"):
        runner.assess_one("deepcad", trajectory, step, args)


@pytest.mark.parametrize("field", ["input_step", "output_step", "target_step_measurement_only"])
def test_resume_rechecks_actual_saved_step_files(saved_assets, monkeypatch, field):
    step, trajectory, args, _ = saved_assets
    install_worker(monkeypatch, [measurement()])
    runner.assess_one("deepcad", trajectory, step, args)
    Path(step[field]).write_bytes(b"changed after prior assessment")
    args.resume = True
    with pytest.raises(ValueError, match="saved_STEP_hash_mismatch|resume_saved_STEP_or_point_provenance_changed"):
        runner.assess_one("deepcad", trajectory, step, args)


@pytest.mark.parametrize("filename,error", [
    ("execute.py", "original_worker_hash_mismatch"),
    ("metrics.json", "saved_point_metric_changed"),
])
def test_resume_rechecks_original_point_measurement_files(saved_assets, monkeypatch, filename, error):
    step, trajectory, args, _ = saved_assets
    install_worker(monkeypatch, [measurement()])
    runner.assess_one("deepcad", trajectory, step, args)
    path = Path(step["output_step"]).parent / filename
    if filename == "metrics.json":
        changed = runner.read_json(path)
        changed["point_chamfer_norm"] = 0.5
        write_json(path, changed)
    else:
        path.write_text(path.read_text() + "\n# altered worker\n")
    args.resume = True
    with pytest.raises(ValueError, match=error):
        runner.assess_one("deepcad", trajectory, step, args)


@pytest.mark.parametrize("filename", ["measure.py", "request.json", "metrics.json", "worker_receipt.json"])
def test_resume_rejects_corrupt_measurement_artifacts(saved_assets, monkeypatch, filename):
    step, trajectory, args, _ = saved_assets
    install_worker(monkeypatch, [measurement()])
    result = runner.assess_one("deepcad", trajectory, step, args)
    path = Path(result["measurement_directory"]) / filename
    if filename == "worker_receipt.json":
        receipt = runner.read_json(path)
        receipt["geometry_files_modified"] = True
        write_json(path, receipt)
    else:
        path.write_bytes(path.read_bytes() + b" \n")
    args.resume = True
    with pytest.raises(ValueError, match="resume_measurement_file_hash_changed|resume_worker_receipt_changed"):
        runner.assess_one("deepcad", trajectory, step, args)


def test_resume_reclassifies_cached_verdict(saved_assets, monkeypatch):
    step, trajectory, args, _ = saved_assets
    install_worker(monkeypatch, [measurement()])
    result = runner.assess_one("deepcad", trajectory, step, args)
    result["strict_success"] = False
    write_json(assessment_path(args), result)
    args.resume = True
    with pytest.raises(ValueError, match="resume_cached_verdict_changed"):
        runner.assess_one("deepcad", trajectory, step, args)


def test_unknown_resume_uses_new_attempt_and_keeps_prior_receipt(saved_assets, monkeypatch):
    step, trajectory, args, original = saved_assets
    unavailable = {**measurement(), "kernel_metric_available": False}
    unavailable.pop("kernel_symmetric_difference_rel_change")
    calls = install_worker(monkeypatch, [unavailable, measurement()])
    first = runner.assess_one("deepcad", trajectory, step, args)
    assert first["strict_success"] is None
    old_attempt = Path(first["measurement_directory"])
    old_bytes = {p: p.read_bytes() for p in old_attempt.iterdir() if p.is_file()}
    args.resume = True
    second = runner.assess_one("deepcad", trajectory, step, args)
    assert second["strict_success"] is True
    assert [p.name for p in calls] == ["attempt_001", "attempt_002"]
    assert all(p.read_bytes() == contents for p, contents in old_bytes.items())
    assert_original_unchanged(original)


@pytest.mark.parametrize("failure", ["execution", "point_metric", "missing_point_metric"])
def test_known_or_unavailable_short_circuit_never_runs_freecad(saved_assets, monkeypatch, failure):
    step, trajectory, args, original = saved_assets
    if failure == "execution":
        step.update(executed=False, solid_valid=False, output_step=None)
    else:
        value = 0.5 if failure == "point_metric" else None
        metrics = step["execution"]["metrics"]
        metrics["point_chamfer_norm"] = value
        step["execution"]["internal_steps"][-1]["metrics"] = copy.deepcopy(metrics)
        write_json(Path(step["output_step"]).parent / "metrics.json", metrics)
        original = {p: p.read_bytes() for p in original}

    def forbidden_worker(*_args, **_kwargs):
        pytest.fail("Short-circuit path must not launch a FreeCAD worker")

    monkeypatch.setattr(runner, "run_worker", forbidden_worker)
    result = runner.assess_one("deepcad", trajectory, step, args)
    assert result["strict_success"] is (None if failure == "missing_point_metric" else False)
    assert "worker_receipt" not in result and not list(args.output_dir.rglob("attempt_*"))
    assert_original_unchanged(original)


def test_prepare_resume_rejects_changed_configuration_without_rewriting_it(report_paths):
    run_root, reports = report_paths
    plan = [{"trajectory_id": f"train_{index:05d}", "view_id": 0,
             "declared_steps": 3 if index < 437 else 2,
             "planned_steps": 3 if index < 437 else 2} for index in range(720)]
    for method, report in reports.items():
        report.update(status="COMPLETE_EVALUATION", plan=plan,
                      trajectories=[{"trajectory_id": p["trajectory_id"], "steps": []} for p in plan])
        write_json(run_root / f"{method}_closedloop_full_v1/report.json", report)
    output = run_root / "offline_strict_v1"
    arguments = ["--run-root", str(run_root), "--output-dir", str(output), "--prepare-only"]
    runner.main(arguments)
    config = (output / "config.json").read_bytes()
    status = (output / "status.json").read_bytes()
    with pytest.raises(ValueError, match="resume_configuration_or_input_changed"):
        runner.main(arguments + ["--resume", "--timeout", "999"])
    assert (output / "config.json").read_bytes() == config
    assert (output / "status.json").read_bytes() == status


def test_worker_request_is_embedded_and_freecad_config_stays_in_new_directory(tmp_path, monkeypatch):
    directory = tmp_path / "new_measurement"
    paths = {key: str(tmp_path / f"{key}.step") for key in ("result", "target", "current")}
    calls = []

    def fake_subprocess(command, **kwargs):
        calls.append(command)
        script = directory / "measure.py"
        request_path = directory / "request.json"
        assert command == ["/unused/freecad", "--user-cfg", str(directory / "user.cfg"),
                           "--system-cfg", str(directory / "system.cfg"), str(script)]
        assert str(request_path) not in command
        source = script.read_text()
        assert "REQUEST_PATH_LITERAL" not in source
        assert repr(str(request_path)) in source
        assert "sys.argv[1]" not in source
        request = runner.read_json(request_path)
        assert {key: request[key] for key in paths} == paths
        assert request["force_kernel"] is True
        assert kwargs["env"]["OMP_NUM_THREADS"] == kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1"
        write_json(directory / "metrics.json", measurement())
        return SimpleNamespace(returncode=0, stdout="fixture", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_subprocess)
    measured, receipt = runner.run_worker(paths, directory, freecad_cmd="/unused/freecad",
                                         timeout=1, force_kernel=True)
    assert measured == measurement() and len(calls) == 1
    assert receipt["returncode"] == 0 and receipt["geometry_files_modified"] is False
    assert receipt["metrics_sha256"] == runner.sha256(directory / "metrics.json")
    assert not list(tmp_path.glob("*.cfg"))


def test_markdown_accepts_actual_aggregator_schema_for_full_failed_plan():
    plan = [{"trajectory_id": f"train_{index:05d}", "view_id": 0,
             "declared_steps": 3 if index < 437 else 2,
             "planned_steps": 3 if index < 437 else 2} for index in range(720)]
    report = {"plan": plan, "trajectories": [{"trajectory_id": p["trajectory_id"],
        "view_id": 0, "steps": [{"position": 0, "executed": False, "solid_valid": False}]}
        for p in plan]}
    row = runner.aggregate_method(report, {})
    text = runner.markdown({"methods": {method: row for method in runner.METHODS}})
    for method in runner.METHODS:
        assert f"| {runner.NAMES[method]} | 0/720 | 0/720 | 0.00% | 0 | 0/1877 |" in text
    assert "原闭环报告、STEP及权重保持不变" in text
