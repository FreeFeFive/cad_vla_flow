"""Real STEP validation for the minimal model, without legacy sampler claims.

Only prediction tensors, input entity planes and input normalization are used
to compile an action.  Targets enter the executor's comparison context only.
The public strict compiler still validates curves, closure and CAD tick
quantization.  A separate provenance contract binds our own decoded FSQ values
to the resulting action; it does not impersonate legacy Flow sampler evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch

TASK = "autonomous_one_edit_fsq_flow_v3"
PROVENANCE = "minimal_cad.fsq_compiler_binding.v1"
DEFAULT_THRESHOLDS = {
    "max_point_chamfer_norm": 0.05,
    "min_point_fscore_2pct": 0.75,
    "max_volume_rel_error": 0.25,
    "max_area_rel_error": 0.25,
    "max_kernel_symmetric_difference_rel_change": 0.35,
}


def _plain(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite value in minimal CAD audit")
    return value


def _digest(value: Any) -> str:
    payload = json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _tensor(prediction: Mapping[str, Any], name: str, ndim: int) -> torch.Tensor:
    value = torch.as_tensor(prediction[name]).detach().cpu()
    if value.ndim == ndim + 1 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != ndim:
        raise ValueError(f"{name}: expected {ndim} dimensions, optionally with batch=1")
    return value


def _scalar(prediction: Mapping[str, Any], name: str) -> Any:
    value = torch.as_tensor(prediction[name]).detach().cpu()
    if value.numel() != 1:
        raise ValueError(f"{name}: execute one prediction at a time")
    return value.item()


def _spec(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return config.get("spec", config)


def _integer_tensor(prediction: Mapping[str, Any], name: str, ndim: int) -> torch.Tensor:
    value = _tensor(prediction, name, ndim)
    if not torch.isfinite(value).all() or (value.is_floating_point() and not torch.equal(value, value.round())):
        raise ValueError(f"{name}: expected finite integer tokens")
    return value.long()


def _integer_scalar(prediction: Mapping[str, Any], name: str) -> int:
    value = _scalar(prediction, name)
    if not math.isfinite(value) or value != int(value):
        raise ValueError(f"{name}: expected a finite integer token")
    return int(value)


def _capacity(config: Mapping[str, Any]) -> tuple[int, int, int]:
    spec = _spec(config)
    model = config.get("model", {})
    result = []
    for key, legacy in (("max_profiles", 1), ("max_loops", 1), ("max_curves", 8)):
        value = spec.get(key, spec.get("profile_capacity", {}).get(key, model.get(key, legacy)))
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key}: expected a positive integer capacity")
        if key in model and model[key] != value:
            raise ValueError(f"{key}: model and spec capacities differ")
        result.append(value)
    return tuple(result)


def _executor_semantics(prediction: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[int, int, int]:
    """Reject unsupported predicted actions before attempting geometry decode.

    The actor may predict any known action category. This executor currently
    implements only one-sided Join/Cut with a signed distance. In particular,
    BOTH must not fall through to the positive-distance branch of a decoder.
    Unsupported actions are failures, never substituted with a supported one.
    """
    operation = _integer_scalar(prediction, "operation")
    extent = _integer_scalar(prediction, "extent")
    direction = _integer_scalar(prediction, "direction")
    if not 0 <= operation < len(spec["operations"]) or not 0 <= extent < len(spec["extent_types"]):
        raise ValueError("predicted operation/extent index outside vocabulary")
    if spec["operations"][operation] not in ("JoinFeatureOperation", "CutFeatureOperation"):
        raise ValueError(f"predicted operation {spec['operations'][operation]} outside admitted executor contract")
    if spec["extent_types"][extent] != "OneSideFeatureExtentType":
        raise ValueError(f"predicted extent {spec['extent_types'][extent]} outside admitted executor contract")
    if direction not in (1, 2):
        raise ValueError(f"OneSide feature requires direction PLUS (1) or MINUS (2); got {direction}")
    return operation, extent, direction


def _arc(start: tuple[float, float], mid: tuple[float, float], end: tuple[float, float]):
    from cad_vla_flow.profile_schema import ArcCurveUV

    ax, ay = start
    bx, by = mid
    cx, cy = end
    determinant = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if not math.isfinite(determinant) or abs(determinant) <= 1e-15:
        raise ValueError("predicted Arc start/mid/end are collinear")
    aa, bb, cc = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    center = ((aa * (by - cy) + bb * (cy - ay) + cc * (ay - by)) / determinant,
              (aa * (cx - bx) + bb * (ax - cx) + cc * (bx - ax)) / determinant)
    radius = math.hypot(ax - center[0], ay - center[1])
    return ArcCurveUV(start_uv=start, end_uv=end, center_uv=center,
                      radius=radius, mid_uv=mid, normal_sign=1 if determinant > 0 else -1)


def prediction_to_schema(record: Mapping[str, Any], prediction: Mapping[str, Any],
                         config: Mapping[str, Any]):
    """Decode an autonomous prediction and return schema plus honest evidence.

    ``record['targets']`` is intentionally never read here. Every profile in
    this one sketch shares the predicted support pointer and feature distance.
    Capacity comes from the saved spec; overflow or invalid holes fail without
    truncation, topology replacement or geometric repair.
    """
    from cad_vla_flow.profile_schema import (CircleCurveUV, LineCurveUV,
        ProfileLoop, ProfileSchema, ProfileSpec, SupportPlane)
    from minimal_cad.quantizer import Quantizers
    from minimal_cad.sketch_geometry import SKETCH_EXECUTOR_CONTRACT, validate_sketch_geometry

    metadata, spec = record["metadata"], _spec(config)
    operation, extent, direction = _executor_semantics(prediction, spec)
    oracle = config.get("cad_validation", {}).get("oracle_contract") is True
    scale = float(metadata["scale_mm"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale_mm must be finite and positive")
    p, l, c = _capacity(config)
    pointer = _integer_scalar(prediction, "pointer")
    entities = metadata["entities"]
    if not 0 <= pointer < len(entities):
        raise ValueError("predicted pointer outside actual input entity table")
    planes = metadata["candidate_planes"]
    if len(planes) != len(entities):
        raise ValueError("candidate plane table differs from actual input entity table")
    pointer_mask = record.get("features", {}).get("pointer_mask")
    if pointer_mask is not None:
        mask = torch.as_tensor(pointer_mask).reshape(-1)
        if pointer >= mask.numel() or not bool(mask[pointer]):
            raise ValueError("predicted pointer is masked out by the input support contract")
    plane_data = planes[pointer]
    if plane_data is None:
        raise ValueError("predicted pointer has no admissible support plane")
    plane = plane_data if isinstance(plane_data, SupportPlane) else SupportPlane.from_dict(plane_data)
    profile_count = _integer_scalar(prediction, "profile_count")
    loop_count = _integer_tensor(prediction, "loop_count", 1)
    curve_count = _integer_tensor(prediction, "curve_count", 2)
    loop_outer = _integer_tensor(prediction, "loop_is_outer", 2)
    curve_type = _integer_tensor(prediction, "curve_type", 3)
    if not 1 <= profile_count <= p:
        raise ValueError(f"profile_count: expected 1..{p}, got {profile_count}")
    for name, value, expected in (("loop_count", loop_count, (p,)),
            ("curve_count", curve_count, (p, l)), ("loop_is_outer", loop_outer, (p, l)),
            ("curve_type", curve_type, (p, l, c))):
        if tuple(value.shape) != expected:
            raise ValueError(f"{name}: expected capacity shape {expected}, got {tuple(value.shape)}")

    codes = _integer_tensor(prediction, "profile_codes", 4)
    latent = _tensor(prediction, "profile_residual_latent", 4).float()
    supplied_values = _tensor(prediction, "profile_values", 4).float()
    if tuple(codes.shape) != (p, l, c, 5) or latent.shape != codes.shape or supplied_values.shape != codes.shape:
        raise ValueError(f"profile code/residual/value shapes must be [{p},{l},{c},5]")
    if not torch.isfinite(latent).all():
        raise ValueError("profile residual latent must be finite")
    active = torch.zeros_like(codes, dtype=torch.bool)
    for pi in range(profile_count):
        loops = int(loop_count[pi])
        if not 1 <= loops <= l:
            raise ValueError(f"profiles[{pi}].loop_count: expected 1..{l}, got {loops}")
        roles = loop_outer[pi, :loops]
        if bool(((roles != 0) & (roles != 1)).any()) or int(roles.sum()) != 1:
            raise ValueError(f"profiles[{pi}]: each profile requires exactly one outer loop")
        for li in range(loops):
            count = int(curve_count[pi, li])
            path = f"profiles[{pi}].loops[{li}]"
            if not 1 <= count <= c:
                raise ValueError(f"{path}.curve_count: expected 1..{c}, got {count}")
            kinds = curve_type[pi, li, :count]
            if bool(((kinds < 1) | (kinds > 3)).any()):
                raise ValueError(f"{path}: active curve must be Line, Circle or Arc; NURBS is out of scope")
            if bool((kinds == 2).any()) and count != 1:
                raise ValueError(f"{path}: a Circle must be the sole curve in its loop")
            for ci, kind in enumerate(kinds.tolist()):
                if kind in (1, 3):
                    active[pi, li, ci, :2] = True
                if kind in (2, 3):
                    active[pi, li, ci, 2:4] = True
                if kind == 2:
                    active[pi, li, ci, 4] = True
    if "profile_active_mask" in prediction:
        supplied_mask = _tensor(prediction, "profile_active_mask", 4).bool()
        if not torch.equal(active, supplied_mask):
            raise ValueError("profile active mask differs from predicted topology")
    quantizers = Quantizers(spec["profile_contract"], spec["distance_contract"])
    values = quantizers.decode_profile(codes, latent, active)
    if not torch.isfinite(values[active]).all() or not torch.allclose(
            values[active].float(), supplied_values[active], rtol=1e-5, atol=1e-6):
        raise ValueError("profile_values are not the supplied FSQ code/residual decode")
    geometry = values.double() * scale
    signs = (_integer_tensor(prediction, "curve_normal_sign", 3)
             if "curve_normal_sign" in prediction else torch.ones_like(curve_type))
    if signs.shape != curve_type.shape:
        raise ValueError(f"curve_normal_sign: expected capacity shape {(p, l, c)}")
    profiles = []
    for pi in range(profile_count):
        loops = []
        for li in range(int(loop_count[pi])):
            count = int(curve_count[pi, li])
            curves = []
            for ci, kind in enumerate(curve_type[pi, li, :count].tolist()):
                slots = geometry[pi, li, ci]
                start = tuple(slots[:2].tolist())
                end = tuple(geometry[pi, li, (ci + 1) % count, :2].tolist())
                if kind == 1:
                    curves.append(LineCurveUV(start_uv=start, end_uv=end))
                elif kind == 2:
                    sign = int(signs[pi, li, ci])
                    if sign not in (-1, 1):
                        raise ValueError(f"profiles[{pi}].loops[{li}].curves[{ci}]: circle normal sign must be -1 or +1")
                    curves.append(CircleCurveUV(center_uv=tuple(slots[2:4].tolist()),
                                               radius=float(slots[4]), normal_sign=sign))
                else:
                    try:
                        curves.append(_arc(start, tuple(slots[2:4].tolist()), end))
                    except ValueError as error:
                        raise ValueError(f"profiles[{pi}].loops[{li}].curves[{ci}]: {error}") from error
            loops.append(ProfileLoop(loop_id=str(li), is_outer=bool(loop_outer[pi, li]), curves=tuple(curves)))
        profiles.append(ProfileSpec(profile_id=f"minimal_profile_{pi}", sketch_id="minimal_sketch_0",
                                    plane=plane, loops=tuple(loops)))
    schema = ProfileSchema(profiles=tuple(profiles),
        source={"generator": TASK, "oracle": oracle,
                "support_plane_source": "oracle_contract_pointer" if oracle else "predicted_pointer"})
    geometry_validation = validate_sketch_geometry(schema)

    distance_code = _integer_scalar(prediction, "distance_code")
    distance_latent = float(_scalar(prediction, "distance_residual_latent"))
    if not math.isfinite(distance_latent):
        raise ValueError("distance residual latent must be finite")
    distance = quantizers.decode_distance(torch.tensor([distance_code]),
        torch.tensor([distance_latent]), torch.tensor([direction]), torch.tensor([scale]))
    distance_mm = float(distance.reshape(-1)[0])
    claimed_distance = float(_scalar(prediction, "distance_mm"))
    if not math.isfinite(distance_mm) or not math.isclose(distance_mm, claimed_distance, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("distance_mm is not the supplied FSQ code/residual decode")
    prediction_payload = {
        "operation": operation, "pointer": pointer,
        "extent": extent, "direction": direction,
        "profile_count": profile_count, "loop_count": loop_count, "curve_count": curve_count,
        "loop_is_outer": loop_outer, "curve_type": curve_type, "curve_normal_sign": signs,
        "profile_codes": codes, "profile_residual_latent": latent, "profile_active_mask": active,
        "profile_values": values, "distance_code": distance_code,
        "distance_residual_latent": distance_latent, "distance_mm": distance_mm,
        "scale_mm": scale, "support_plane": plane.to_dict(),
    }
    provenance = {
        "schema": PROVENANCE, "generator": TASK, "oracle": oracle,
        "evaluation_mode": "oracle_contract_not_model_accuracy" if oracle else "autonomous",
        "legacy_sampler_provenance_claimed": False,
        "profile_contract_sha256": _digest(spec["profile_contract"]),
        "distance_contract_sha256": _digest(spec["distance_contract"]),
        "prediction_payload": _plain(prediction_payload),
        "prediction_payload_sha256": _digest(prediction_payload),
        "profile_schema_sha256": _digest(schema.to_dict()),
        "active_scalar_count": int(active.sum()), "decode_consistency_verified": True,
        "capacity": {"max_profiles": p, "max_loops": l, "max_curves": c},
        "sketch_count": 1, "feature_count": 1,
        "executor_contract": SKETCH_EXECUTOR_CONTRACT,
        "arc_orientation_source": "decoded_start_mid_end",
        "decoded_geometry_validation": geometry_validation,
    }
    return schema, provenance


def _compiled_payload(compiled) -> dict[str, Any]:
    return {"action": compiled.action, "cad_action": compiled.cad_action,
            "profile_specs": compiled.profile_specs,
            "referenced_entities": compiled.referenced_entities}


def _action_ir_payload(action_ir) -> dict[str, Any]:
    payload = action_ir.to_json()
    payload["metadata"] = {key: value for key, value in payload.get("metadata", {}).items()
                           if key != "minimal_fsq_binding_sha256"}
    return payload


def compile_prediction(record: Mapping[str, Any], prediction: Mapping[str, Any],
                       config: Mapping[str, Any]):
    from cad_foundation.vla.action_ir import CanonicalActionIR, EntityReference, GeometryArgument
    from cad_vla_flow.parameter_contract import Direction
    from cad_vla_flow.profile_compiler import StrictProfileCompiler, ProfileCompilerConfig
    from cad_vla_flow.profile_schema import ProfileSchema
    from minimal_cad.sketch_geometry import validate_sketch_geometry

    schema, proof = prediction_to_schema(record, prediction, config)
    spec, payload = _spec(config), proof["prediction_payload"]
    operation = spec["operations"][payload["operation"]]
    extent = spec["extent_types"][payload["extent"]]
    pointer = payload["pointer"]
    entity = record["metadata"]["entities"][pointer]
    cad_action = {"freecad_action_schema": "freecad.part.extrude_boolean.v2",
        "action_type": "ExtrudeFeature", "operation": operation, "extent_type": extent,
        "start_extent": {"type": "ProfilePlaneStartDefinition"},
        "extent_one": {"type": "DistanceExtentDefinition",
            "distance": {"type": "ModelParameter", "value": payload["distance_mm"],
                         "unit": "mm", "source": TASK},
            "taper_angle": {"type": "ModelParameter", "value": 0.0, "unit": "rad"}},
        "extent_two": None, "profile_refs": [], "sketch_refs": []}
    compiler = StrictProfileCompiler(ProfileCompilerConfig(allowed_curve_types=("Line3D", "Circle3D", "Arc3D")))
    compiled = compiler.compile_action(schema, cad_action=cad_action,
        referenced_entities=[str(entity["stable_id"])],
        diagnostics={"source": TASK, "primitive_fallback_used": False})
    # Inspect geometry reconstructed from the exact compiler output, including
    # millimetre quantization. A raw valid hole can touch/cross after rounding.
    compiled_schema = ProfileSchema.from_profile_specs(compiled.profile_specs,
                                                       support_plane=schema.profiles[0].plane)
    proof["compiled_geometry_validation"] = validate_sketch_geometry(compiled_schema)
    proof["compiled_profile_schema_sha256"] = _digest(compiled_schema.to_dict())
    proof["compiled_payload_sha256"] = _digest(_compiled_payload(compiled))
    ir = CanonicalActionIR(action="extrude", dataset="fusion360", task=TASK,
        enums={"operation": operation, "extent_type": extent, "direction": Direction(payload["direction"]).label},
        pointers={"SUPPORT_FACE_REF": [EntityReference(role="SUPPORT_FACE_REF", local_id=pointer,
            stable_id=str(entity["stable_id"]), entity_type=str(entity["entity_type"]))]},
        geometry=[GeometryArgument(group="MINIMAL_ORDERED_MAGNITUDE_FSQ", field="extrude.distance_one",
            code=payload["distance_code"], refined_value=payload["distance_mm"], scale=payload["scale_mm"])],
        metadata={"oracle": proof["oracle"],
                  "evaluation_mode": proof["evaluation_mode"]})
    proof["action_ir_payload_sha256"] = _digest(_action_ir_payload(ir))
    proof["binding_sha256"] = _digest(proof)
    ir.metadata["minimal_fsq_binding_sha256"] = proof["binding_sha256"]
    compiled.diagnostics["minimal_fsq_provenance"] = proof
    verify_binding(compiled, ir)
    return compiled, ir, schema


def verify_binding(compiled, action_ir) -> None:
    from minimal_cad.sketch_geometry import SKETCH_EXECUTOR_CONTRACT

    proof = compiled.diagnostics.get("minimal_fsq_provenance")
    if not isinstance(proof, dict) or proof.get("schema") != PROVENANCE or action_ir.task != TASK:
        raise ValueError("missing minimal production FSQ provenance")
    unsigned = {k: v for k, v in proof.items() if k != "binding_sha256"}
    if (proof.get("oracle") not in (True, False)
            or action_ir.metadata.get("oracle") is not proof["oracle"]
            or proof.get("decode_consistency_verified") is not True
            or proof.get("executor_contract") != SKETCH_EXECUTOR_CONTRACT
            or proof.get("decoded_geometry_validation", {}).get("verified") is not True
            or proof.get("compiled_geometry_validation", {}).get("verified") is not True
            or proof.get("prediction_payload_sha256") != _digest(proof["prediction_payload"])
            or proof.get("compiled_payload_sha256") != _digest(_compiled_payload(compiled))
            or proof.get("action_ir_payload_sha256") != _digest(_action_ir_payload(action_ir))
            or proof.get("binding_sha256") != _digest(unsigned)
            or action_ir.metadata.get("minimal_fsq_binding_sha256") != proof["binding_sha256"]):
        raise ValueError("minimal FSQ geometry/action binding changed after verification")


def quality_from_execution(execution: Mapping[str, Any], thresholds: Mapping[str, float]) -> dict[str, Any]:
    """Fail closed on unavailable metrics; body-count mismatches are explicit."""
    metrics = execution.get("metrics") or {}
    checks = {"executed": execution.get("executed") is True,
              "solid_valid": execution.get("solid_valid") is True,
              "output_step": bool(execution.get("output_step")),
              "kernel_metric_available": metrics.get("kernel_metric_available") is True}
    for metric, bound in (("point_chamfer_norm", "max_point_chamfer_norm"),
            ("volume_rel_error", "max_volume_rel_error"), ("area_rel_error", "max_area_rel_error"),
            ("kernel_symmetric_difference_rel_change", "max_kernel_symmetric_difference_rel_change")):
        value = metrics.get(metric)
        checks[metric] = (isinstance(value, (int, float)) and math.isfinite(value)
                          and 0 <= value <= thresholds[bound])
    value = metrics.get("point_fscore_2pct")
    checks["point_fscore_2pct"] = (isinstance(value, (int, float)) and math.isfinite(value)
        and thresholds["min_point_fscore_2pct"] <= value <= 1)
    current = metrics.get("serialized_result_body_count", metrics.get("result_body_count"))
    target = metrics.get("serialized_target_body_count", metrics.get("target_body_count"))
    checks["body_count_match"] = current is not None and target is not None and current == target
    return {"success": all(checks.values()), "checks": checks, "thresholds": dict(thresholds)}


def execute_prediction(record: Mapping[str, Any], prediction: Mapping[str, Any],
                       outdir: str | Path, config: Mapping[str, Any]) -> dict[str, Any]:
    """Execute exactly one autonomous candidate in a newly created directory."""
    from cad_foundation.vla.executor import ExecutionContext
    from minimal_cad.sketch_executor import SketchFreeCADExecutor

    output = Path(outdir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = config.get("cad_validation", {})
    oracle = settings.get("oracle_contract") is True
    result = {"schema": "minimal_cad.execution.v1", "sample_id": record["metadata"].get("sample_id"),
              "stage": "compile_failed", "success": False, "oracle": oracle,
              "selection": "oracle_contract_not_model_accuracy" if oracle else "autonomous_prediction_no_target_reranking"}
    try:
        result["prediction_sha256"] = _digest(prediction)
        # Preserve the actor output even when an invalid topology cannot be
        # compiled. A digest alone cannot reveal what the model predicted.
        prediction_path = output / "prediction.json"
        prediction_path.write_text(json.dumps(_plain(prediction), ensure_ascii=False,
                                             indent=2, allow_nan=False) + "\n", encoding="utf-8")
        result["prediction_path"] = str(prediction_path)
        compiled, ir, schema = compile_prediction(record, prediction, config)
        result.update(stage="compiled", action_schema=schema.to_dict(),
                      compiled_action=compiled.to_json(), action_ir=ir.to_json())
    except (ValueError, TypeError, IndexError, KeyError, RuntimeError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["failure_stage"] = "prediction_decode_or_compile"
        result["error_details"] = {"type": type(error).__name__,
            **{key: getattr(error, key) for key in ("code", "path", "detail") if hasattr(error, key)}}
    else:
        failure_stage = "execution_inputs"
        try:
            metadata = record["metadata"]
            paths = {name: Path(metadata[name]) for name in
                     ("current_step", "target_step", "current_point_path", "target_point_path")}
            missing = [str(path) for path in paths.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"CAD evaluation inputs missing: {missing}")
            executor = SketchFreeCADExecutor(
                freecad_cmd=str(settings.get("freecad_cmd", "/usr/lib/freecad/bin/freecadcmd-python3")),
                timeout=int(settings.get("timeout", 120)),
                tessellation_tolerance=float(settings.get("tessellation_tolerance", 0.2)),
                point_sample_count=int(settings.get("point_sample_count", 4096)),
                allowed_curve_types=("Line3D", "Circle3D", "Arc3D"))
            if not executor.available():
                raise FileNotFoundError("FreeCAD executor is unavailable")
            context = ExecutionContext(current_step=paths["current_step"], goal_step=paths["target_step"],
                current_point_path=paths["current_point_path"], goal_point_path=paths["target_point_path"],
                output_root=output / "executor", entities=metadata["entities"],
                metadata={"comparison_target": "admitted_target_step", "minimal_model": True})
            verify_binding(compiled, ir)
            failure_stage = "kernel_execution"
            execution = executor.execute(compiled, ir, context, candidate_id="prediction").to_json()
            execution["total_score"] = None
            execution["total_score_status"] = "not_used_for_autonomous_selection"
            result.update(stage="executed", execution=execution)
            if execution.get("executed") is not True or execution.get("solid_valid") is not True:
                result["failure_stage"] = "kernel_execution"
            failure_stage = "quality_metrics"
            thresholds = {**DEFAULT_THRESHOLDS, **settings.get("thresholds", {})}
            quality = quality_from_execution(execution, thresholds)
            result.update(quality=quality, success=quality["success"])
            if not quality["success"]:
                result.setdefault("failure_stage", "quality_metrics")
                result["quality_rejections"] = [key for key, passed in quality["checks"].items() if not passed]
        except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError) as error:
            result.update(failure_stage=failure_stage, error=f"{type(error).__name__}: {error}")
            result["error_details"] = {"type": type(error).__name__}
    (output / "result.json").write_text(json.dumps(_plain(result), ensure_ascii=False, indent=2,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    return result
