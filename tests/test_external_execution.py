"""Native execution must retain geometry and fail without repair or stale output."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from external_baselines.execution import NativeCADExecutor, compile_native_action


def circle_action():
    return {"schema": {"schema": "cad_vla_flow.profile_schema.v1", "profiles": [{
        "profile_id": "p", "sketch_id": "s", "plane": {
            "origin": [1., 2., 0.], "normal": [0., 0., 1.],
            "axis_u": [1., 0., 0.], "axis_v": [0., 1., 0.]},
        "loops": [{"loop_id": "outer", "is_outer": True,
            "curves": [{"type": "Circle3D", "center_uv": [0., 0.], "radius": 2., "normal_sign": 1}]}]}]},
        "operation": "CutFeatureOperation", "extent": "OneSideFeatureExtentType", "distance_mm": -3.}


def test_public_compiler_retains_worldplane_and_signed_operation_without_fsq():
    action = circle_action()
    compiled = compile_native_action(action)
    assert compiled.cad_action["operation"] == "CutFeatureOperation"
    assert compiled.cad_action["extent_one"]["distance"]["value"] == -3
    curve = compiled.profile_specs[0]["loops"][0]["profile_curves"][0]
    assert curve["center_point"] == {"x": 1., "y": 2., "z": 0.}
    assert compiled.diagnostics["fsq_provenance_claimed"] is False
    assert compiled.diagnostics["support_pointer_claimed"] is False
    assert "profile_geometry_fsq_provenance" not in compiled.diagnostics


@pytest.mark.parametrize("field,value", [("operation", "NewBodyFeatureOperation"),
    ("extent", "SymmetricFeatureExtentType"), ("distance_mm", 0), ("distance_mm", float("nan"))])
def test_unsupported_action_never_coerced(field, value):
    action = circle_action()
    action[field] = value
    with pytest.raises(ValueError):
        compile_native_action(action)


def mock_kernel(monkeypatch, outcomes):
    calls = []

    def run(command, **kwargs):
        path = Path(command[1])
        tree = ast.parse(path.read_text())
        payload_node = next(n for n in tree.body if isinstance(n, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == "PAYLOAD" for t in n.targets))
        payload = json.loads(payload_node.value.args[0].value)
        calls.append(payload)
        outcome = outcomes[len(calls) - 1]
        if outcome.get("write_step", True):
            Path(payload["output_step"]).write_text(f"mock STEP {len(calls)}")
        metrics = {"executed": True, "solid_valid": True, "serialized_solid_valid": True, **outcome}
        Path(payload["output_json"]).write_text(json.dumps(metrics))
        return SimpleNamespace(returncode=outcome.get("returncode", 0), stdout="", stderr="")

    monkeypatch.setattr("external_baselines.execution.subprocess.run", run)
    return calls


def test_sequential_ext_uses_actual_previous_result_and_target_only_at_end(tmp_path, monkeypatch):
    base, executable, target = [tmp_path / name for name in ("base.step", "freecad", "target.step")]
    for path in (base, executable, target):
        path.write_text("fixture")
    calls = mock_kernel(monkeypatch, [{}, {}])
    result = NativeCADExecutor(tmp_path / "output", freecad_cmd=executable).execute(
        [circle_action(), circle_action()], base, "sequential", target_step=target)
    assert result["executed"] and result["solid_valid"]
    assert len(calls) == 2
    assert calls[0]["current_step"] == str(base)
    assert calls[1]["current_step"] == calls[0]["output_step"]
    assert calls[0]["target_step"] is None and calls[1]["target_step"] == str(target)
    assert not result["teacher_recovery_used"] and not result["geometry_repair_used"]


@pytest.mark.parametrize("failure", [{"solid_valid": False}, {"serialized_solid_valid": False},
    {"returncode": 1}, {"write_step": False}, {"executed": False}])
def test_any_failed_internal_ext_stops_without_success_or_gt_recovery(tmp_path, monkeypatch, failure):
    base, executable = tmp_path / "base.step", tmp_path / "freecad"
    base.write_text("base"); executable.write_text("binary")
    calls = mock_kernel(monkeypatch, [{}, failure, {}])
    result = NativeCADExecutor(tmp_path / "output", freecad_cmd=executable).execute(
        [circle_action()] * 3, base, "failed")
    assert not result["executed"] and not result["solid_valid"]
    assert result["output_step"] is None
    assert len(calls) == 2
    assert result["error"].startswith("native_ext_001:")


def test_invalid_geometry_is_compile_failure_and_no_kernel_call(tmp_path, monkeypatch):
    base, executable = tmp_path / "base.step", tmp_path / "freecad"
    base.write_text("base"); executable.write_text("binary")
    calls = mock_kernel(monkeypatch, [])
    action = circle_action()
    action["schema"]["profiles"][0]["loops"][0]["curves"][0]["radius"] = 0
    result = NativeCADExecutor(tmp_path / "output", freecad_cmd=executable).execute([action], base, "invalid")
    assert not result["executed"] and not calls
    assert result["internal_steps"][0]["compiled"] is False
    assert not result["geometry_repair_used"]


def test_stale_directory_and_unsafe_tag_are_rejected(tmp_path):
    executor = NativeCADExecutor(tmp_path)
    (tmp_path / "used").mkdir()
    with pytest.raises(FileExistsError):
        executor.execute([], "missing.step", "used")
    for tag in ("../escape", "/tmp/absolute", "x/child", ".."):
        with pytest.raises(ValueError):
            executor.execute([], "missing.step", tag)
