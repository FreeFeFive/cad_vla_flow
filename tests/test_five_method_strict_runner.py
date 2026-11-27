"""Offline protocol protection, resumable evidence, and non-formal smoke mode."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import assess_five_method_strict as runner


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def measured(**changes):
    return {"point_metric_available": True, "point_chamfer_norm": 0.01,
        "point_fscore_2pct": 0.95, "point_count_pred": 20, "point_count_gt": 20,
        "serialized_result_valid": True, "serialized_result_container_valid": True,
        "serialized_result_body_count": 1, "serialized_target_body_count": 1,
        "serialized_volume_rel_error": 0.1, "serialized_area_rel_error": 0.1,
        "kernel_metric_available": True, "kernel_symmetric_difference_rel_change": 0.1, **changes}


@pytest.fixture
def roots(tmp_path):
    ours_root, external_root = tmp_path / "ours", tmp_path / "external"
    ours_root.mkdir()
    external_root.mkdir()
    reports = {method: {"method": method, "checkpoint": str(
        (ours_root if method == "ours" else external_root) / f"{method}_train_full_v1/last.pt")}
        for method in runner.METHODS}
    return ours_root, external_root, reports


def test_new_assessment_directory_is_accepted_without_creation(roots):
    ours_root, external_root, reports = roots
    output = external_root / "new_unified_assessment"
    runner.validate_output_directory(output, ours_root, external_root, reports)
    assert not output.exists()


@pytest.mark.parametrize("location", ["ours", "ours_shard", "external", "training", "rollout", "old_strict", "summary"])
@pytest.mark.parametrize("resume", [False, True])
def test_existing_run_trees_are_not_adopted_even_with_owned_config(roots, location, resume):
    ours_root, external_root, reports = roots
    output = {"ours": ours_root, "ours_shard": ours_root / "round03_autonomous_gpu1/nested",
        "external": external_root, "training": external_root / "deepcad_train_full_v1/nested",
        "rollout": external_root / "react_closedloop_full_v1/nested",
        "old_strict": external_root / "strict_assessment_v1/nested",
        "summary": external_root / "four_closedloop_summary_full_v1/nested"}[location]
    write_json(output / "config.json", {"schema": runner.CONFIG_SCHEMA})
    before = (output / "config.json").read_bytes()
    with pytest.raises(ValueError, match="refusing_to_write_inside_original_results"):
        runner.validate_output_directory(output, ours_root, external_root, reports, resume=resume)
    assert (output / "config.json").read_bytes() == before


def test_symlink_cannot_bypass_old_assessment_protection(roots, tmp_path):
    ours_root, external_root, reports = roots
    protected = external_root / "strict_assessment_v1"
    protected.mkdir()
    alias = tmp_path / "new_looking_link"
    alias.symlink_to(protected, target_is_directory=True)
    with pytest.raises(ValueError, match="refusing_to_write_inside_original_results"):
        runner.validate_output_directory(alias, ours_root, external_root, reports, resume=True)


def test_binding_protection_also_covers_reports_outside_run_roots(roots, tmp_path):
    ours_root, external_root, reports = roots
    original = tmp_path / "other_original_report"
    original.mkdir()
    bindings = {"ours": [{"path": str(original / "summary.json"), "sha256": "unused"}]}
    with pytest.raises(ValueError, match="refusing_to_write_inside_original_results"):
        runner.validate_output_directory(original / "nested", ours_root, external_root,
            reports, bindings=bindings)


@pytest.mark.parametrize("config", [None, {}, {"schema": "external_baselines.offline_strict_config.v1"}])
def test_resume_requires_owned_unified_configuration(roots, config):
    ours_root, external_root, reports = roots
    output = external_root / "unrelated_result"
    output.mkdir()
    if config is not None:
        write_json(output / "config.json", config)
    with pytest.raises(ValueError, match="resume_requires_existing_unified_strict_config"):
        runner.validate_output_directory(output, ours_root, external_root, reports, resume=True)
    with pytest.raises(FileExistsError, match="new_assessment_output_must_not_exist"):
        runner.validate_output_directory(output, ours_root, external_root, reports)


@pytest.fixture
def step_case(tmp_path, monkeypatch):
    original = tmp_path / "immutable"
    original.mkdir()
    paths = {k: original / f"{k}.step" for k in ("result", "target", "current")}
    for name, path in paths.items():
        path.write_bytes(("saved_" + name).encode())
    step = {"position": 0, "sample_id": "sample0", "executed": True, "solid_valid": True,
        "output_step": str(paths["result"]), "input_step": str(paths["current"]),
        "target_step_measurement_only": str(paths["target"]),
        "execution": {"metrics": {"point_chamfer_norm": 99, "point_fscore_2pct": 0}}}
    trajectory = {"trajectory_id": "train_00000", "view_id": 0}
    args = SimpleNamespace(output_dir=tmp_path / "assessment", resume=False,
        freecad_cmd=Path("/unused/freecad"), timeout=1)
    provenance_extra = {}

    def verify(_step):
        return {**{key: str(path.resolve()) for key, path in paths.items()},
            **{key + "_sha256": runner.sha256(path) for key, path in paths.items()},
            **provenance_extra}

    monkeypatch.setattr(runner, "verify_step", verify)
    return step, trajectory, args, paths, provenance_extra


def install_measurement(monkeypatch, results):
    calls = []
    results = iter(results)

    def fake_measurement(paths, directory, *, freecad_cmd, timeout):
        calls.append(directory)
        directory.mkdir(parents=True, exist_ok=False)
        value = next(results)
        script = directory / "measure.py"
        script.write_text("# Fixture substitutes the CAD subprocess only.\n")
        request = {key: paths[key] for key in ("result", "target", "current")}
        request.update(output=str(directory / "metrics.json"), thresholds=runner.DEFAULT_THRESHOLDS,
            point_sample_count=16384, tessellation_tolerance=0.2)
        write_json(directory / "request.json", request)
        write_json(directory / "metrics.json", value)
        receipt = {"worker_sha256": runner.sha256(script),
            "request_sha256": runner.sha256(directory / "request.json"),
            "metrics_sha256": runner.sha256(directory / "metrics.json"),
            "returncode": 0, "geometry_files_modified": False}
        write_json(directory / "worker_receipt.json", receipt)
        return value, receipt

    monkeypatch.setattr(runner, "run_measurement", fake_measurement)
    return calls


def assessment_path(args):
    return args.output_dir / "ours/train_00000/view_00/step_000/assessment.json"


def test_every_valid_step_gets_new_points_even_when_old_points_failed(step_case, monkeypatch):
    step, trajectory, args, paths, _ = step_case
    before = {path: path.read_bytes() for path in paths.values()}
    calls = install_measurement(monkeypatch, [measured()])
    first = runner.assess_one("ours", trajectory, step, args)
    assert first["strict_success"] is True and len(calls) == 1
    args.resume = True
    assert runner.assess_one("ours", trajectory, step, args) == first
    assert len(calls) == 1
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize("unknown", [False, True])
@pytest.mark.parametrize("field,value", [("method", "react"), ("trajectory_id", "other"),
    ("view_id", 2), ("position", 5), ("sample_id", "wrong")])
def test_resume_rejects_changed_identity_even_for_unknowns(step_case, monkeypatch, unknown, field, value):
    step, trajectory, args, _, _ = step_case
    install_measurement(monkeypatch, [measured(kernel_metric_available=not unknown)])
    result = runner.assess_one("ours", trajectory, step, args)
    result[field] = value
    write_json(assessment_path(args), result)
    args.resume = True
    with pytest.raises(ValueError, match="resume_assessment_identity_changed"):
        runner.assess_one("ours", trajectory, step, args)


def test_resume_rechecks_current_geometry_provenance(step_case, monkeypatch):
    step, trajectory, args, paths, _ = step_case
    install_measurement(monkeypatch, [measured()])
    runner.assess_one("ours", trajectory, step, args)
    paths["current"].write_bytes(b"different predecessor")
    args.resume = True
    with pytest.raises(ValueError, match="resume_saved_STEP_provenance_changed"):
        runner.assess_one("ours", trajectory, step, args)


@pytest.mark.parametrize("unknown", [False, True])
@pytest.mark.parametrize("filename", ["measure.py", "request.json", "metrics.json", "worker_receipt.json"])
def test_resume_rejects_corrupt_evidence_before_reusing_or_retrying(step_case, monkeypatch, unknown, filename):
    step, trajectory, args, _, _ = step_case
    calls = install_measurement(monkeypatch, [measured(kernel_metric_available=not unknown)])
    result = runner.assess_one("ours", trajectory, step, args)
    path = Path(result["measurement_directory"]) / filename
    if filename == "worker_receipt.json":
        receipt = runner.read_json(path)
        receipt["returncode"] = 9
        write_json(path, receipt)
    else:
        path.write_bytes(path.read_bytes() + b" \n")
    args.resume = True
    with pytest.raises(ValueError, match="resume_measurement_file_hash_changed|resume_worker_receipt_changed"):
        runner.assess_one("ours", trajectory, step, args)
    assert len(calls) == 1


def test_resume_recomputes_cached_verdict_from_bound_measurement(step_case, monkeypatch):
    step, trajectory, args, _, _ = step_case
    install_measurement(monkeypatch, [measured()])
    result = runner.assess_one("ours", trajectory, step, args)
    result["strict_success"] = False
    write_json(assessment_path(args), result)
    args.resume = True
    with pytest.raises(ValueError, match="resume_cached_verdict_changed"):
        runner.assess_one("ours", trajectory, step, args)


def test_unknown_retry_preserves_first_measurement_directory(step_case, monkeypatch):
    step, trajectory, args, _, _ = step_case
    calls = install_measurement(monkeypatch, [measured(kernel_metric_available=False), measured()])
    first = runner.assess_one("ours", trajectory, step, args)
    assert first["strict_success"] is None
    old_directory = Path(first["measurement_directory"])
    before = {p: p.read_bytes() for p in old_directory.iterdir() if p.is_file()}
    args.resume = True
    second = runner.assess_one("ours", trajectory, step, args)
    assert second["strict_success"] is True
    assert [path.name for path in calls] == ["attempt_001", "attempt_002"]
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize("field", ["executed", "solid_valid"])
def test_execution_failure_never_launches_freecad(step_case, monkeypatch, field):
    step, trajectory, args, _, _ = step_case
    step[field] = False

    def forbidden(*_args, **_kwargs):
        pytest.fail("An execution failure needs no CAD measurement")

    monkeypatch.setattr(runner, "run_measurement", forbidden)
    result = runner.assess_one("ours", trajectory, step, args)
    assert result["strict_success"] is False and "measured" not in result


@pytest.mark.parametrize("unsafe", ["../outside", "/absolute", "", ".", ".."])
def test_trajectory_identifier_cannot_escape_output(step_case, unsafe):
    step, trajectory, args, _, _ = step_case
    trajectory["trajectory_id"] = unsafe
    with pytest.raises(ValueError, match="unsafe_trajectory_identifier"):
        runner.assess_one("ours", trajectory, step, args)
    assert not args.output_dir.exists()


def full_reports():
    plan = [{"trajectory_id": f"train_{i:05d}", "view_id": 0,
        "declared_steps": 3 if i < 437 else 2, "planned_steps": 3 if i < 437 else 2}
        for i in range(720)]
    return {method: {"method": method, "plan": copy.deepcopy(plan),
        "trajectories": [{"trajectory_id": p["trajectory_id"], "view_id": 0,
            "steps": [{"position": 0, "sample_id": p["trajectory_id"] + "_0",
                "executed": False, "solid_valid": False}]} for p in plan]}
        for method in runner.METHODS}


def cli_fixture(roots, monkeypatch):
    ours_root, external_root, _ = roots
    reports = full_reports()
    bindings = {}
    for method, report in reports.items():
        path = external_root / f"{method}_input/report.json"
        write_json(path, report)
        bindings[method] = {"path": str(path), "sha256": runner.sha256(path)}
    monkeypatch.setattr(runner, "load_reports", lambda *_args: (reports, bindings))
    output = external_root / "new_five_method_strict"
    arguments = ["--ours-root", str(ours_root), "--external-root", str(external_root),
        "--output-dir", str(output), "--freecad-cmd", "/bin/true", "--workers", "2"]
    return reports, bindings, output, arguments


def test_prepare_locks_protocol_and_refuses_changed_resume(roots, monkeypatch):
    _, _, output, arguments = cli_fixture(roots, monkeypatch)
    runner.main(arguments + ["--prepare-only"])
    before = {name: (output / name).read_bytes() for name in ("config.json", "status.json")}
    config = runner.read_json(output / "config.json")
    assert config["point_metric_sampling"] == {"point_sample_count": 16384,
        "tessellation_tolerance": 0.2, "identical_five_method_sampling": True}
    assert config["comparison_target"] == "corresponding_recorded_outer_GT_STEP"
    assert config["kernel_change_reference"] == "actual_predicted_outer_input_STEP"
    with pytest.raises(ValueError, match="resume_configuration_or_input_changed"):
        runner.main(arguments + ["--prepare-only", "--resume", "--timeout", "999"])
    assert all((output / name).read_bytes() == value for name, value in before.items())


def test_reduced_smoke_never_writes_formal_rates_or_report(roots, monkeypatch):
    reports, _, output, arguments = cli_fixture(roots, monkeypatch)
    for report in reports.values():
        report["trajectories"][0]["steps"] = [
            {"position": position, "sample_id": f"valid_{position}", "executed": True,
                "solid_valid": True, "output_step": f"output_{position}.step"} for position in range(2)]
    calls = []

    def fake_assessment(method, trajectory, step, _args):
        calls.append((method, step["sample_id"]))
        return {"trajectory_id": trajectory["trajectory_id"], "view_id": trajectory["view_id"],
            "position": step["position"], "strict_success": step["executed"]}

    monkeypatch.setattr(runner, "assess_one", fake_assessment)
    runner.main(arguments + ["--max-valid-steps", "1"])
    summary = runner.read_json(output / "summary.json")
    assert summary["status"] == "COMPLETE_SMOKE_ONLY" and summary["scores_not_formal"]
    assert summary["selected_valid_steps"] == {method: 1 for method in runner.METHODS}
    assert summary["strict_steps"] == {method: 1 for method in runner.METHODS}
    assert "methods" not in summary and not (output / "REPORT_ZH.md").exists()
    assert all((method, "valid_1") not in calls for method in runner.METHODS)


def test_full_failed_plan_report_uses_720_1877_for_every_method():
    reports = full_reports()
    rows = {method: runner.aggregate_method(report, {}) for method, report in reports.items()}
    text = runner.markdown({"methods": rows})
    for method in runner.METHODS:
        assert f"| {runner.NAMES[method]} | 0/720 | 0/720 | 0 | 0.00% | 0/1877 |" in text
    assert "Ours+DAgger使用额外DAgger训练" in text
    assert "不是统计置信区间" in text
