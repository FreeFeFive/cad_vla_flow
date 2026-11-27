"""Execute external methods' native sketch/extrusion predictions without repair.

Each native EXT is compiled independently and executed on the preceding
exported STEP. No FSQ provenance, support pointer or target geometry is
invented. The outer action succeeds only if every internal EXT produces valid
solid members and a readable exported STEP.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Mapping


DEFAULT_FREECAD = "/usr/lib/freecad/bin/freecadcmd-python3"
EXECUTION_CONTRACT = "external_native.strict_worldplane_sequential_ext.v1"


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compile_native_action(action):
    """Use the public strict schema compiler, NOT the FSQ-only actor adapter."""
    from minimal_cad.data import configure_legacy
    configure_legacy()
    from cad_vla_flow.profile_compiler import StrictProfileCompiler, ProfileCompilerConfig
    from cad_vla_flow.profile_schema import ProfileSchema
    from minimal_cad.sketch_geometry import validate_sketch_geometry

    if not isinstance(action, Mapping):
        raise ValueError("native action must be an object")
    operation = action["operation"]
    extent = action["extent"]
    if operation not in ("JoinFeatureOperation", "CutFeatureOperation"):
        raise ValueError(f"unsupported_native_operation:{operation}")
    if extent != "OneSideFeatureExtentType":
        raise ValueError(f"unsupported_native_extent:{extent}")
    distance = float(action["distance_mm"])
    if not math.isfinite(distance) or distance == 0:
        raise ValueError("native_distance_must_be_finite_nonzero")
    schema = ProfileSchema.from_dict(action["schema"])
    raw_validation = validate_sketch_geometry(schema)
    cad_action = {"freecad_action_schema": "freecad.part.extrude_boolean.v2",
        "action_type": "ExtrudeFeature", "operation": operation, "extent_type": extent,
        "start_extent": {"type": "ProfilePlaneStartDefinition"},
        "extent_one": {"type": "DistanceExtentDefinition",
            "distance": {"type": "ModelParameter", "value": distance,
                         "unit": "mm", "source": "external_native_256_or_float_audit"},
            "taper_angle": {"type": "ModelParameter", "value": 0., "unit": "rad"}},
        "extent_two": None, "profile_refs": [], "sketch_refs": []}
    compiler = StrictProfileCompiler(ProfileCompilerConfig(allowed_curve_types=("Line3D", "Circle3D", "Arc3D")))
    compiled = compiler.compile_action(schema, cad_action=cad_action,
        referenced_entities=(), diagnostics={"source": EXECUTION_CONTRACT,
            "fsq_provenance_claimed": False, "support_pointer_claimed": False,
            "primitive_fallback_used": False, "raw_geometry_validation": raw_validation})
    projected = ProfileSchema.from_profile_specs(compiled.profile_specs,
                                                 support_plane=schema.profiles[0].plane)
    compiled.diagnostics["compiled_geometry_validation"] = validate_sketch_geometry(projected)
    return compiled


def _serialization_audit_script():
    """Read back the actual exported STEP, independently of in-memory validity."""
    return r'''

# External-native execution-only audit: no reference/target geometry involved.
try:
    with open(PAYLOAD["output_json"], encoding="utf-8") as native_audit_file:
        native_audit_metrics = json.load(native_audit_file)
    if native_audit_metrics.get("executed") is True:
        native_serialized_shape = Part.Shape()
        native_serialized_shape.read(PAYLOAD["output_step"])
        native_serialized_members = list(native_serialized_shape.Solids)
        native_serialized_valid = bool(native_serialized_members) and all(
            bool(member.isValid()) and float(member.Volume) > 0
            for member in native_serialized_members)
        native_audit_metrics.update(
            serialized_solid_valid=native_serialized_valid,
            serialized_container_valid=bool(native_serialized_shape.isValid()),
            serialized_result_body_count=len(native_serialized_members),
            serialized_result_volume=float(native_serialized_shape.Volume),
            solid_valid=bool(native_audit_metrics.get("solid_valid")) and native_serialized_valid)
        if not native_serialized_valid:
            native_audit_metrics["error"] = "serialized_step_has_no_valid_positive_volume_solids"
        write_result(native_audit_metrics)
except Exception as native_serialization_error:
    try:
        with open(PAYLOAD["output_json"], encoding="utf-8") as native_audit_file:
            native_audit_metrics = json.load(native_audit_file)
    except Exception:
        native_audit_metrics = {"executed": False}
    native_audit_metrics.update(solid_valid=False, serialized_solid_valid=False,
        error="serialized_step_audit_failed:" + str(native_serialization_error))
    write_result(native_audit_metrics)
'''


class NativeCADExecutor:
    def __init__(self, work_dir, *, freecad_cmd=DEFAULT_FREECAD, timeout=120,
                 tessellation_tolerance=.2, point_sample_count=4096):
        self.work_dir = Path(work_dir).resolve()
        self.freecad_cmd = str(freecad_cmd)
        self.timeout = timeout
        self.tessellation_tolerance = tessellation_tolerance
        self.point_sample_count = point_sample_count

    def execute(self, actions, current_step, tag, output_points_json=None, *, target_step=None):
        """Execute one predicted task edit, potentially containing multiple EXT.

        target_step is optional endpoint measurement only. It never modifies
        compilation, candidate selection, stopping, or the next input state.
        Directories are new-only: reruns cannot reuse a stale successful STEP.
        """
        if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag) or ".." in tag:
            raise ValueError("tag must be a safe, nontraversing path component")
        directory = self.work_dir / tag
        directory.mkdir(parents=True, exist_ok=False)
        result = {"schema": EXECUTION_CONTRACT, "executed": False, "solid_valid": False,
                  "output_step": None, "output_points_json": None, "internal_steps": [],
                  "error": None, "target_used_for_selection": False,
                  "teacher_recovery_used": False, "geometry_repair_used": False}
        try:
            if not isinstance(actions, (list, tuple)) or not actions:
                raise ValueError("native_action_list_must_be_nonempty")
            current = Path(current_step).resolve()
            if not current.is_file():
                raise FileNotFoundError(f"missing_current_step:{current}")
            if not Path(self.freecad_cmd).is_file():
                raise FileNotFoundError(f"freecad_unavailable:{self.freecad_cmd}")
            if target_step is not None and not Path(target_step).is_file():
                raise FileNotFoundError(f"missing_measurement_target:{target_step}")
            (directory / "native_actions.json").write_text(_json(actions) + "\n")
            result["input_step"] = str(current)
            result["input_step_sha256"] = _sha256(current)
            for index, action in enumerate(actions):
                step_dir = directory / f"ext_{index:03d}"
                step_dir.mkdir()
                record = {"index": index, "input_step": str(current), "compiled": False,
                          "executed": False, "solid_valid": False, "output_step": None, "error": None}
                result["internal_steps"].append(record)
                try:
                    compiled = compile_native_action(action)
                    record["compiled"] = True
                    (step_dir / "compiled.json").write_text(_json(compiled.to_json()) + "\n")
                    from minimal_cad.sketch_executor import render_sketch_eval_script
                    output_step, output_json = step_dir / "result.step", step_dir / "metrics.json"
                    final = index == len(actions) - 1
                    points = (Path(output_points_json).resolve() if final and output_points_json is not None
                              else step_dir / "points.json")
                    if points.exists():
                        raise FileExistsError(f"refusing_stale_output_points:{points}")
                    points.parent.mkdir(parents=True, exist_ok=True)
                    script = render_sketch_eval_script(current_step=current,
                        target_step=Path(target_step).resolve() if final and target_step is not None else None,
                        output_step=output_step, output_json=output_json, output_points_json=points,
                        cad_action=compiled.cad_action, profile_specs=compiled.profile_specs,
                        length_unit_scale=1., tessellation_tolerance=self.tessellation_tolerance,
                        point_sample_count=self.point_sample_count, candidate_id=f"native_ext_{index:03d}")
                    script += _serialization_audit_script()
                    script_path = step_dir / "execute.py"
                    script_path.write_text(script)
                    record["worker_sha256"] = hashlib.sha256(script.encode()).hexdigest()
                    completed = subprocess.run([self.freecad_cmd, str(script_path)], capture_output=True,
                                               text=True, check=False, timeout=self.timeout)
                    metrics = json.loads(output_json.read_text()) if output_json.is_file() else {}
                    record.update(metrics=metrics, returncode=completed.returncode,
                        stdout_tail=completed.stdout[-2000:], stderr_tail=completed.stderr[-2000:])
                    record["executed"] = bool(completed.returncode == 0 and metrics.get("executed") is True
                                              and output_step.is_file())
                    record["solid_valid"] = bool(record["executed"] and metrics.get("solid_valid") is True
                                                  and metrics.get("serialized_solid_valid") is True)
                    if output_step.is_file():
                        record.update(output_step=str(output_step), output_step_sha256=_sha256(output_step))
                    if not record["executed"] or not record["solid_valid"]:
                        record["error"] = metrics.get("error") or f"invalid_execution:returncode={completed.returncode}"
                    else:
                        current = output_step
                        record["output_points_json"] = str(points) if points.is_file() else None
                except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError,
                        subprocess.SubprocessError) as error:
                    record["error"] = f"{type(error).__name__}:{error}"
                (step_dir / "execution.json").write_text(_json(record) + "\n")
                if record["error"] is not None:
                    result["error"] = f"native_ext_{index:03d}:{record['error']}"
                    break
            complete = len(result["internal_steps"]) == len(actions) and all(
                step["executed"] and step["solid_valid"] for step in result["internal_steps"])
            result.update(executed=complete, solid_valid=complete)
            if complete:
                result.update(output_step=str(current), output_step_sha256=_sha256(current),
                    output_points_json=result["internal_steps"][-1].get("output_points_json"),
                    metrics=result["internal_steps"][-1].get("metrics", {}))
        except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as error:
            result["error"] = f"{type(error).__name__}:{error}"
        (directory / "execution.json").write_text(_json(result) + "\n")
        return result
