"""Local FreeCAD adapter with explicit outer-minus-holes face semantics.

The shared renderer still builds exact edges, extrudes, applies Join/Cut,
exports STEP and computes measurements. Only this project's worker replaces
its orientation-sensitive face builder; no shared module is monkey-patched.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess

from cad_foundation.kernel.freecad_renderer import render_freecad_eval_script
from cad_foundation.vla.executor import ExecutionResult
from cad_vla_flow.executor import CompiledProfileFreeCADExecutor
from minimal_cad.runtime import freecad_environment
from minimal_cad.sketch_geometry import SKETCH_EXECUTOR_CONTRACT

EXECUTOR_CONTRACT = SKETCH_EXECUTOR_CONTRACT


def render_sketch_eval_script(**kwargs):
    script = render_freecad_eval_script(**kwargs)
    tree = ast.parse(script)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "face_from_profile"]
    if len(functions) != 1:
        raise ValueError("shared renderer has no unique face_from_profile adapter boundary")
    node = functions[0]
    worker = Path(__file__).with_name("sketch_kernel.py").read_text(encoding="utf-8")
    lines = script.splitlines(keepends=True)
    adapted = "".join(lines[:node.lineno - 1]) + worker + "\n" + "".join(lines[node.end_lineno:])
    ast.parse(adapted)
    return adapted


class SketchFreeCADExecutor(CompiledProfileFreeCADExecutor):
    """Execute the bound single-sketch action with explicit hole roles."""

    def _kernel_difference_metrics(self, result_step, target_step, current_step):
        # Preserve the original STEP summaries and direct Boolean evidence.
        # The inherited worker does not validate Boolean result shapes, so its
        # Boolean scalars alone cannot authorize a quality decision.
        metrics = super()._kernel_difference_metrics(result_step, target_step, current_step)
        raw = {key: value for key, value in metrics.items()
               if key.startswith("kernel_") and not key.endswith(("stdout_tail", "stderr_tail"))}
        output_json = result_step.parent / "kernel_boolean_audit.json"
        script_path = result_step.parent / "kernel_boolean_audit.py"
        payload = {"result": str(result_step.resolve()), "target": str(target_step.resolve()),
                   "current": str(current_step.resolve()), "output": str(output_json.resolve())}
        worker = Path(__file__).with_name("sketch_kernel_metrics.py").read_text(encoding="utf-8")
        script_path.write_text(worker + "\nmeasure_paths(json.loads(" + repr(json.dumps(payload)) + "))\n",
                               encoding="utf-8")
        # Remove unverified public scalar metrics before attempting the local
        # check; failed audits must never retain the inherited true flag/value.
        for key in raw:
            metrics.pop(key, None)
        metrics.update(kernel_metric_available=False, kernel_raw_direct_measurement=raw)
        try:
            completed = subprocess.run([self.freecad_cmd, str(script_path)], check=False,
                capture_output=True, text=True, timeout=self.timeout, env=freecad_environment())
            if completed.returncode != 0 or not output_json.is_file():
                raise RuntimeError(f"Boolean audit worker failed: returncode={completed.returncode}; "
                                   f"{completed.stderr[-1500:]}")
            measured = json.loads(output_json.read_text(encoding="utf-8"))
            metrics.update(measured)
            metrics["kernel_audit_worker_sha256"] = hashlib.sha256(script_path.read_bytes()).hexdigest()
        except (OSError, subprocess.TimeoutExpired, ValueError, RuntimeError) as error:
            metrics.update(kernel_metric_available=False, kernel_metric_error=f"{type(error).__name__}:{error}")
        return metrics

    def execute(self, compiled, action_ir, context, *, candidate_id):
        from minimal_cad.cad_validation import verify_binding

        try:
            verify_binding(compiled, action_ir)
        except (ValueError, TypeError, KeyError) as error:
            return ExecutionResult(candidate_id, False, False, error=f"sketch_binding_rejected:{error}")
        if float(context.length_unit_scale) != 1.0:
            return ExecutionResult(candidate_id, False, False, error="sketch_kernel_requires_bound_millimetre_units")
        if compiled.action != "extrude" or not compiled.profile_specs:
            return ExecutionResult(candidate_id, False, False, error="sketch_missing_compiled_extrusion")
        observed = {str(curve.get("type")) for profile in compiled.profile_specs
                    for loop in profile.get("loops", []) for curve in loop.get("profile_curves", [])}
        if observed - self.allowed_curve_types or observed - {"Line3D", "Circle3D", "Arc3D"}:
            return ExecutionResult(candidate_id, False, False, error="sketch_unsupported_curve_type:NURBS_is_out_of_scope")
        if context.current_step is None or not context.current_step.is_file():
            return ExecutionResult(candidate_id, False, False, error="missing_current_step")
        if not self.available():
            return ExecutionResult(candidate_id, False, False, error=f"freecad_unavailable:{self.freecad_cmd}")
        native_errors = list((compiled.native_action or {}).get("validation_errors") or [])
        if native_errors:
            return ExecutionResult(candidate_id, False, False, error="invalid_native_action_contract",
                                   metrics={"native_contract_errors": native_errors})
        candidate_dir = context.output_root / f"step_{context.step_index:04d}" / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=False)
        output_step = candidate_dir / "result.step"
        output_json = candidate_dir / "metrics.json"
        output_points = candidate_dir / "points.json"
        output_document = candidate_dir / "result.FCStd"
        script = render_sketch_eval_script(current_step=context.current_step,
            target_step=context.goal_step if context.goal_step and context.goal_step.is_file() else None,
            next_step=context.next_step if context.next_step and context.next_step.is_file() else None,
            output_step=output_step, output_json=output_json, output_points_json=output_points,
            cad_action=compiled.cad_action, profile_specs=compiled.profile_specs,
            length_unit_scale=context.length_unit_scale, tessellation_tolerance=self.tessellation_tolerance,
            point_sample_count=self.point_sample_count, output_document=output_document,
            native_action=compiled.native_action, entity_registry=context.entity_registry.to_json(),
            candidate_id=candidate_id)
        script_path = candidate_dir / "execute.py"
        script_path.write_text(script, encoding="utf-8")
        try:
            completed = subprocess.run([self.freecad_cmd, script_path.as_posix()], check=False,
                capture_output=True, text=True, timeout=self.timeout, env=freecad_environment())
        except (OSError, subprocess.TimeoutExpired) as error:
            return ExecutionResult(candidate_id, False, False, error=f"{type(error).__name__}:{error}")
        try:
            metrics = json.loads(output_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metrics = {}
        metrics.update(freecad_returncode=completed.returncode,
            freecad_stdout_tail=completed.stdout[-2000:], freecad_stderr_tail=completed.stderr[-2000:],
            compiled_diagnostics=dict(compiled.diagnostics), profile_fallback_allowed=False,
            runtime_curve_replacement_allowed=False, executor_length_unit_scale=float(context.length_unit_scale),
            sketch_executor_contract=EXECUTOR_CONTRACT,
            worker_sha256=hashlib.sha256(script.encode()).hexdigest(),
            hole_semantics="outer_face_minus_each_inner_face")
        executed = metrics.get("executed") is True and completed.returncode == 0
        result = ExecutionResult(candidate_id=candidate_id, executed=executed,
            solid_valid=bool(metrics.get("solid_valid")) if executed else False,
            output_step=output_step if output_step.is_file() else None,
            output_point_path=output_points if output_points.is_file() else None,
            output_document=output_document if output_document.is_file() else None, metrics=metrics,
            error=None if executed else str(metrics.get("error") or f"freecad_returncode:{completed.returncode}"),
            state_update={"kernel_entities": metrics.get("entities") or [],
                          "native_handles": metrics.get("native_handles") or [],
                          "compiled_native_action": compiled.native_action} if executed else {})
        if (result.executed and result.output_step is not None
                and context.goal_step is not None and context.goal_step.is_file()):
            serialized = self._kernel_difference_metrics(result.output_step, context.goal_step, context.current_step)
            result.metrics.update(serialized)
            self._promote_serialized_step_metrics(result, serialized)
        return result
