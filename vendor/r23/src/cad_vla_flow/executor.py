"""Flow-specific executor contract adapters.

The base FreeCAD executor resolves profiles from symbolic references or from
curves embedded in ``cad_action``.  Flow rollout already emits the stronger
``CompiledCADAction.profile_specs`` contract, so consume that payload directly
before delegating to the base resolution path.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
import subprocess
from typing import Any

from cad_foundation.vla.compiler import CompiledCADAction
from cad_foundation.vla.action_ir import CanonicalActionIR
from cad_foundation.vla.executor import ExecutionContext, ExecutionResult, FreeCADExecutor
from cad_vla_flow.curve_contract import (
    CURRENT_SERVER_CURVE_TYPES,
    normalize_profile_curve_types,
)


class CompiledProfileFreeCADExecutor(FreeCADExecutor):
    """Execute compiled, model-generated profiles with the real CAD kernel."""

    def __init__(
        self,
        *args: Any,
        allowed_curve_types: Iterable[object] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # Fail closed at the final renderer boundary.  The deployed renderer
        # implements exactly Line/Arc/Circle; source NURBS must already have
        # been converted by the audited dataset-side adaptive-polyline stage.
        # An omitted argument must never widen execution to the full schema
        # vocabulary (which also contains NurbsCurve3D for migration/audit).
        effective_curve_types = (
            CURRENT_SERVER_CURVE_TYPES
            if allowed_curve_types is None
            else allowed_curve_types
        )
        self.allowed_curve_types = normalize_profile_curve_types(
            effective_curve_types
        )

    @staticmethod
    def _profile_from_context(
        compiled: CompiledCADAction,
        context: ExecutionContext,
    ) -> list[dict]:
        # Formal Flow execution is not allowed to recover a GT sketch from
        # design_json/created_profiles/cad_action when the decoder emitted no
        # profile.  Empty means invalid candidate, never fallback.
        return compiled.profile_specs

    def execute(
        self,
        compiled: CompiledCADAction,
        action_ir: CanonicalActionIR,
        context: ExecutionContext,
        *,
        candidate_id: str,
    ) -> ExecutionResult:
        if action_ir.task == "one_step_causal_profile_flow":
            provenance = compiled.diagnostics.get(
                "profile_geometry_fsq_provenance"
            )
            binding = compiled.diagnostics.get(
                "profile_geometry_fsq_compiler_binding"
            )
            binding_sha256 = (
                provenance.get("binding_sha256")
                if isinstance(provenance, dict)
                else None
            )
            action_binding = action_ir.metadata.get(
                "profile_geometry_fsq_binding_sha256"
            )
            if (
                not isinstance(provenance, dict)
                or provenance.get("verified") is not True
                or provenance.get("raw_absolute_geometry_fallback_used") is not False
                or not isinstance(binding, dict)
                or not isinstance(binding_sha256, str)
                or action_binding != binding_sha256
            ):
                return ExecutionResult(
                    candidate_id=candidate_id,
                    executed=False,
                    solid_valid=False,
                    error="strict_unverified_profile_geometry_fsq_provenance",
                    metrics={
                        "profile_fallback_allowed": False,
                        "profile_geometry_fsq_verified": False,
                    },
                )
        if compiled.action == "extrude" and not compiled.profile_specs:
            return ExecutionResult(
                candidate_id=candidate_id,
                executed=False,
                solid_valid=False,
                error="strict_missing_compiled_profile_specs",
                metrics={"profile_fallback_allowed": False},
            )
        observed_curve_types = {
            str(curve.get("type"))
            for profile in compiled.profile_specs
            for loop in profile.get("loops") or []
            for curve in loop.get("profile_curves") or []
        }
        rejected_curve_types = observed_curve_types - self.allowed_curve_types
        if rejected_curve_types:
            return ExecutionResult(
                candidate_id=candidate_id,
                executed=False,
                solid_valid=False,
                error="strict_disallowed_compiled_curve_type",
                metrics={
                    "profile_fallback_allowed": False,
                    "runtime_curve_replacement_allowed": False,
                    "observed_curve_types": sorted(observed_curve_types),
                    "allowed_curve_types": sorted(self.allowed_curve_types),
                    "rejected_curve_types": sorted(rejected_curve_types),
                },
            )
        result = super().execute(
            compiled, action_ir, context, candidate_id=candidate_id
        )
        result.metrics["profile_fallback_allowed"] = False
        if action_ir.task == "one_step_causal_profile_flow":
            result.metrics["profile_geometry_fsq_verified"] = True
        if (
            result.executed
            and result.output_step is not None
            and context.goal_step is not None
            and context.goal_step.is_file()
            and context.current_step is not None
            and context.current_step.is_file()
        ):
            serialized_metrics = self._kernel_difference_metrics(
                result.output_step,
                context.goal_step,
                context.current_step,
            )
            result.metrics.update(serialized_metrics)
            self._promote_serialized_step_metrics(result, serialized_metrics)
        return result

    @staticmethod
    def _promote_serialized_step_metrics(
        result: ExecutionResult,
        metrics: dict[str, Any],
    ) -> None:
        """Make the emitted STEP artifact the authoritative world state.

        The base renderer measures the transient in-memory Boolean result but
        compares it with a target re-imported from STEP.  Downstream CAD steps
        consume ``result.step``, not that transient object, so all topology and
        scalar geometry metrics must use a symmetric STEP re-import contract.
        """

        if metrics.get("serialized_result_metric_available") is not True:
            return
        promotions = {
            "volume": "serialized_result_volume",
            "area": "serialized_result_area",
            "volume_rel_error": "serialized_volume_rel_error",
            "area_rel_error": "serialized_area_rel_error",
            "result_body_count": "serialized_result_body_count",
            "result_tiny_body_count": "serialized_result_tiny_body_count",
            "result_body_volumes": "serialized_result_body_volumes",
            "target_volume": "serialized_target_volume",
            "target_area": "serialized_target_area",
            "target_body_count": "serialized_target_body_count",
            "target_tiny_body_count": "serialized_target_tiny_body_count",
            "target_body_volumes": "serialized_target_body_volumes",
        }
        for public_name, serialized_name in promotions.items():
            if serialized_name not in metrics:
                continue
            if public_name in result.metrics:
                result.metrics[f"transient_in_memory_{public_name}"] = (
                    result.metrics[public_name]
                )
            result.metrics[public_name] = metrics[serialized_name]
        result.solid_valid = bool(metrics.get("serialized_result_valid")) and (
            int(metrics.get("serialized_result_body_count", 0)) > 0
        )
        result.metrics["solid_valid"] = result.solid_valid
        serialized_entities = metrics.get("serialized_result_entities")
        if isinstance(serialized_entities, list):
            if "entities" in result.metrics:
                result.metrics["transient_in_memory_entities"] = result.metrics[
                    "entities"
                ]
            result.metrics["entities"] = serialized_entities
            result.state_update["kernel_entities"] = serialized_entities
        result.metrics["metric_world_state"] = "serialized_result_step_reimport"
        result.metrics["transient_boolean_is_authoritative"] = False
        result.metrics["output_point_world_state"] = (
            "transient_in_memory_boolean; resample result.step before multi-step commit"
        )

    def _kernel_difference_metrics(
        self,
        result_step: Path,
        target_step: Path,
        current_step: Path,
    ) -> dict[str, Any]:
        """Measure exact OCCT Boolean symmetric difference against next GT."""

        output_json = result_step.parent / "kernel_difference_metrics.json"
        script_path = result_step.parent / "kernel_difference_metrics.py"
        payload = {
            "result": result_step.resolve().as_posix(),
            "target": target_step.resolve().as_posix(),
            "current": current_step.resolve().as_posix(),
            "output": output_json.resolve().as_posix(),
        }
        script = f'''import json
import traceback
import Part

PAYLOAD = json.loads({json.dumps(json.dumps(payload))})

def load_shape(path):
    shape = Part.Shape()
    shape.read(path)
    return shape

def shape_summary(shape):
    solids = list(getattr(shape, "Solids", []) or [])
    faces = list(getattr(shape, "Faces", []) or [])
    edges = list(getattr(shape, "Edges", []) or [])
    if not solids and str(getattr(shape, "ShapeType", "")).lower() == "solid":
        solids = [shape]
    volumes = [abs(float(solid.Volume)) for solid in solids]
    max_volume = max(volumes) if volumes else 0.0
    container_valid = bool(shape.isValid())
    solid_members_valid = bool(solids) and all(
        bool(solid.isValid()) and abs(float(solid.Volume)) > 1.0e-12
        for solid in solids
    )
    return {{
        "valid": container_valid and solid_members_valid,
        "container_valid": container_valid,
        "solid_members_valid": solid_members_valid,
        "volume": abs(float(shape.Volume)),
        "area": abs(float(shape.Area)),
        "body_count": len(solids),
        "tiny_body_count": sum(
            1 for volume in volumes
            if max_volume > 0.0 and 0.0 < volume < 0.01 * max_volume
        ),
        "body_volumes": volumes,
        "face_count": len(faces),
        "edge_count": len(edges),
        "vertex_count": len(list(getattr(shape, "Vertexes", []) or [])),
        "face_areas": sorted(abs(float(face.Area)) for face in faces),
        "edge_lengths": sorted(abs(float(edge.Length)) for edge in edges),
    }}

def shape_entity_table(shape):
    entities = []
    for index, solid in enumerate(list(getattr(shape, "Solids", []) or [])):
        box = solid.BoundBox
        entities.append({{
            "stable_id": "body:%d" % index,
            "entity_type": "body",
            "source": "brep",
            "metadata": {{"world_state_source": "serialized_step_reimport"}},
            "numeric_features": [
                float(solid.Volume), float(solid.Area),
                float(box.XLength), float(box.YLength), float(box.ZLength),
            ] + [0.0] * 27,
        }})
    for index, face in enumerate(list(getattr(shape, "Faces", []) or [])):
        center = face.CenterOfMass
        box = face.BoundBox
        entities.append({{
            "stable_id": "face:%d" % index,
            "entity_type": "face",
            "source": "brep",
            "metadata": {{"world_state_source": "serialized_step_reimport"}},
            "numeric_features": [
                float(face.Area), float(center.x), float(center.y), float(center.z),
                float(box.XLength), float(box.YLength), float(box.ZLength),
            ] + [0.0] * 25,
        }})
    for index, edge in enumerate(list(getattr(shape, "Edges", []) or [])):
        center = edge.CenterOfMass
        box = edge.BoundBox
        entities.append({{
            "stable_id": "edge:%d" % index,
            "entity_type": "edge",
            "source": "brep",
            "metadata": {{"world_state_source": "serialized_step_reimport"}},
            "numeric_features": [
                float(edge.Length), float(center.x), float(center.y), float(center.z),
                float(box.XLength), float(box.YLength), float(box.ZLength),
            ] + [0.0] * 25,
        }})
    for local_id, entity in enumerate(entities):
        entity["local_id"] = local_id
    return entities

try:
    prediction = load_shape(PAYLOAD["result"])
    target = load_shape(PAYLOAD["target"])
    current = load_shape(PAYLOAD["current"])
    prediction_summary = shape_summary(prediction)
    target_summary = shape_summary(target)
    current_summary = shape_summary(current)
    try:
        refined_prediction_summary = shape_summary(prediction.removeSplitter())
        refined_prediction_available = True
        refined_prediction_error = None
    except Exception as refine_exc:
        refined_prediction_summary = {{}}
        refined_prediction_available = False
        refined_prediction_error = type(refine_exc).__name__ + ":" + str(refine_exc)
    pred_only = prediction.cut(target)
    gt_only = target.cut(prediction)
    overlap = prediction.common(target)
    pred_volume = abs(float(prediction.Volume))
    target_volume = abs(float(target.Volume))
    current_volume = abs(float(current.Volume))
    symmetric = abs(float(pred_only.Volume)) + abs(float(gt_only.Volume))
    union = pred_volume + target_volume - abs(float(overlap.Volume))
    action_change = abs(target_volume - current_volume)
    change_scale = max(action_change, 1.0e-6 * max(target_volume, 1.0), 1.0e-9)
    metrics = {{
        "kernel_metric_available": True,
        "serialized_result_metric_available": True,
        "serialized_result_valid": prediction_summary["valid"],
        "serialized_result_container_valid": prediction_summary["container_valid"],
        "serialized_result_solid_members_valid": prediction_summary["solid_members_valid"],
        "serialized_result_volume": prediction_summary["volume"],
        "serialized_result_area": prediction_summary["area"],
        "serialized_result_body_count": prediction_summary["body_count"],
        "serialized_result_tiny_body_count": prediction_summary["tiny_body_count"],
        "serialized_result_body_volumes": prediction_summary["body_volumes"],
        "serialized_result_face_count": prediction_summary["face_count"],
        "serialized_result_edge_count": prediction_summary["edge_count"],
        "serialized_result_vertex_count": prediction_summary["vertex_count"],
        "serialized_result_face_areas": prediction_summary["face_areas"],
        "serialized_result_edge_lengths": prediction_summary["edge_lengths"],
        "serialized_result_entities": shape_entity_table(prediction),
        "serialized_refined_result_available": refined_prediction_available,
        "serialized_refined_result_error": refined_prediction_error,
        "serialized_refined_result_valid": refined_prediction_summary.get("valid"),
        "serialized_refined_result_volume": refined_prediction_summary.get("volume"),
        "serialized_refined_result_area": refined_prediction_summary.get("area"),
        "serialized_refined_result_body_count": refined_prediction_summary.get("body_count"),
        "serialized_refined_result_face_count": refined_prediction_summary.get("face_count"),
        "serialized_refined_result_edge_count": refined_prediction_summary.get("edge_count"),
        "serialized_refined_result_vertex_count": refined_prediction_summary.get("vertex_count"),
        "serialized_refined_result_face_areas": refined_prediction_summary.get("face_areas"),
        "serialized_refined_result_edge_lengths": refined_prediction_summary.get("edge_lengths"),
        "serialized_refined_volume_rel_error": (
            abs(refined_prediction_summary.get("volume", 0.0) - target_summary["volume"])
            / max(target_summary["volume"], 1.0e-9)
            if refined_prediction_available else None
        ),
        "serialized_refined_area_rel_error": (
            abs(refined_prediction_summary.get("area", 0.0) - target_summary["area"])
            / max(target_summary["area"], 1.0e-9)
            if refined_prediction_available else None
        ),
        "serialized_target_valid": target_summary["valid"],
        "serialized_target_container_valid": target_summary["container_valid"],
        "serialized_target_solid_members_valid": target_summary["solid_members_valid"],
        "serialized_target_volume": target_summary["volume"],
        "serialized_target_area": target_summary["area"],
        "serialized_target_body_count": target_summary["body_count"],
        "serialized_target_tiny_body_count": target_summary["tiny_body_count"],
        "serialized_target_body_volumes": target_summary["body_volumes"],
        "serialized_target_face_count": target_summary["face_count"],
        "serialized_target_edge_count": target_summary["edge_count"],
        "serialized_target_vertex_count": target_summary["vertex_count"],
        "serialized_target_face_areas": target_summary["face_areas"],
        "serialized_target_edge_lengths": target_summary["edge_lengths"],
        "serialized_current_volume": current_summary["volume"],
        "serialized_current_area": current_summary["area"],
        "serialized_current_body_count": current_summary["body_count"],
        "serialized_current_face_count": current_summary["face_count"],
        "serialized_current_edge_count": current_summary["edge_count"],
        "serialized_current_vertex_count": current_summary["vertex_count"],
        "serialized_volume_rel_error": abs(
            prediction_summary["volume"] - target_summary["volume"]
        ) / max(target_summary["volume"], 1.0e-9),
        "serialized_area_rel_error": abs(
            prediction_summary["area"] - target_summary["area"]
        ) / max(target_summary["area"], 1.0e-9),
        "kernel_symmetric_difference_volume": symmetric,
        "kernel_symmetric_difference_rel_target": symmetric / max(target_volume, 1.0e-9),
        "kernel_symmetric_difference_rel_change": symmetric / change_scale,
        "kernel_volume_iou": abs(float(overlap.Volume)) / max(union, 1.0e-9),
        "kernel_target_change_volume": action_change,
    }}
except Exception as exc:
    metrics = {{
        "kernel_metric_available": False,
        "serialized_result_metric_available": False,
        "kernel_metric_error": type(exc).__name__ + ":" + str(exc),
        "kernel_metric_traceback": traceback.format_exc(),
    }}

with open(PAYLOAD["output"], "w", encoding="utf-8") as stream:
    json.dump(metrics, stream, ensure_ascii=False, indent=2)
    stream.write("\\n")
'''
        script_path.write_text(script, encoding="utf-8")
        try:
            completed = subprocess.run(
                [self.freecad_cmd, script_path.as_posix()],
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "kernel_metric_available": False,
                "kernel_metric_error": f"{type(exc).__name__}:{exc}",
            }
        if not output_json.is_file():
            return {
                "kernel_metric_available": False,
                "kernel_metric_error": "kernel_metric_output_missing",
                "kernel_metric_returncode": completed.returncode,
                "kernel_metric_stdout_tail": completed.stdout[-2000:],
                "kernel_metric_stderr_tail": completed.stderr[-2000:],
            }
        try:
            metrics = json.loads(output_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "kernel_metric_available": False,
                "kernel_metric_error": f"{type(exc).__name__}:{exc}",
            }
        metrics.update({
            "kernel_metric_returncode": completed.returncode,
            "kernel_metric_stdout_tail": completed.stdout[-2000:],
            "kernel_metric_stderr_tail": completed.stderr[-2000:],
        })
        return metrics
