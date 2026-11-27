"""Executor contracts and goal-aware candidate scoring for CAD-VLA."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Protocol

from cad_foundation.kernel.freecad_renderer import (
    find_profile_specs,
    load_json,
    profile_specs_from_action,
    render_freecad_eval_script,
    unsupported_curve_types,
)
from cad_foundation.vla.action_ir import CanonicalActionIR
from cad_foundation.vla.compiler import CompiledCADAction
from cad_foundation.vla.native_ir import (
    NativeEntityHandle,
    NativeEntityRegistry,
    freecad_object_name,
)


@dataclass(frozen=True)
class CandidateScoreWeights:
    policy: float = 0.10
    learned_value: float = 0.20
    execution: float = 1.00
    solid_validity: float = 1.00
    goal_distance: float = 4.00
    goal_fscore: float = 1.00
    constraints: float = 0.50
    program_cost: float = 0.05
    bbox_extent_mismatch: float = 2.00
    extra_body: float = 2.00
    missing_body: float = 2.00
    tiny_body: float = 0.50
    profile_ref_overflow: float = 1.00


@dataclass(frozen=True)
class NextStateOracleThresholds:
    """Absolute quality gates for executor-generated next states."""

    max_chamfer_norm: float = 0.02
    min_fscore_2pct: float = 0.80
    max_volume_rel_error: float = 0.10
    max_area_rel_error: float = 0.10
    max_bbox_error_norm: float = 0.05
    require_body_match: bool = True
    require_tiny_body_match: bool = True


@dataclass
class ExecutionContext:
    current_step: Path | None
    goal_step: Path | None
    output_root: Path
    next_step: Path | None = None
    design_json: Path | None = None
    current_point_path: Path | None = None
    goal_point_path: Path | None = None
    created_profiles: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    entities: list[dict[str, Any]] = field(default_factory=list)
    entity_registry: NativeEntityRegistry = field(default_factory=NativeEntityRegistry)
    history_static_tokens: list[str] = field(default_factory=list)
    length_unit_scale: float = 1.0
    step_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.entity_registry.handles and self.entities:
            self.entity_registry = NativeEntityRegistry.from_entities(self.entities)

    def fork(self) -> "ExecutionContext":
        return ExecutionContext(
            current_step=self.current_step,
            goal_step=self.goal_step,
            output_root=self.output_root,
            next_step=self.next_step,
            design_json=self.design_json,
            current_point_path=self.current_point_path,
            goal_point_path=self.goal_point_path,
            created_profiles={key: list(value) for key, value in self.created_profiles.items()},
            entities=[dict(value) for value in self.entities],
            entity_registry=self.entity_registry.clone(),
            history_static_tokens=list(self.history_static_tokens),
            length_unit_scale=self.length_unit_scale,
            step_index=self.step_index,
            metadata=dict(self.metadata),
        )


@dataclass
class ExecutionResult:
    candidate_id: str
    executed: bool
    solid_valid: bool
    output_step: Path | None = None
    output_point_path: Path | None = None
    output_document: Path | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    state_update: dict[str, Any] = field(default_factory=dict)
    total_score: float = -math.inf
    score_terms: dict[str, float] = field(default_factory=dict)
    schema: str = "cad_vla.execution_result.v1"

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["output_step"] = self.output_step.as_posix() if self.output_step else None
        payload["output_point_path"] = self.output_point_path.as_posix() if self.output_point_path else None
        payload["output_document"] = self.output_document.as_posix() if self.output_document else None
        return payload


class CADExecutor(Protocol):
    def execute(
        self,
        compiled: CompiledCADAction,
        action_ir: CanonicalActionIR,
        context: ExecutionContext,
        *,
        candidate_id: str,
    ) -> ExecutionResult:
        ...


def _finite(value: Any, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def length_unit_scale_for_dataset(dataset: Any) -> float:
    """Map dataset-native lengths to the millimetres used by STEP/FreeCAD."""

    return 10.0 if str(dataset or "").strip().lower() == "fusion360" else 1.0


def next_state_equivalent(
    candidate_metrics: dict[str, Any],
    demonstration_metrics: dict[str, Any],
    *,
    chamfer_margin: float,
    fscore_margin: float,
) -> bool:
    """Check executor equivalence without requiring the same CAD program."""

    candidate_chamfer = candidate_metrics.get("next_point_chamfer_norm")
    demonstration_chamfer = demonstration_metrics.get("next_point_chamfer_norm")
    candidate_fscore = candidate_metrics.get("next_point_fscore_2pct")
    demonstration_fscore = demonstration_metrics.get("next_point_fscore_2pct")
    if any(
        value is None
        for value in (
            candidate_chamfer,
            demonstration_chamfer,
            candidate_fscore,
            demonstration_fscore,
        )
    ):
        return False
    if not bool(candidate_metrics.get("next_point_metric_available", True)):
        return False
    if float(candidate_chamfer) > float(demonstration_chamfer) + max(float(chamfer_margin), 0.0):
        return False
    if float(candidate_fscore) < float(demonstration_fscore) - max(float(fscore_margin), 0.0):
        return False
    candidate_bodies = candidate_metrics.get("result_body_count")
    next_bodies = candidate_metrics.get("next_body_count")
    return not (
        candidate_bodies is not None
        and next_bodies is not None
        and int(candidate_bodies) != int(next_bodies)
    )


def next_state_oracle_quality(
    metrics: dict[str, Any],
    *,
    executed: bool,
    solid_valid: bool,
    thresholds: NextStateOracleThresholds = NextStateOracleThresholds(),
) -> dict[str, Any]:
    """Evaluate absolute GT/candidate agreement with the recorded next STEP.

    Relative agreement with a demonstration is insufficient when the
    deterministic compiler itself is wrong. This gate requires the generated
    solid to agree directly with the recorded next state before it can be used
    as executor-derived supervision.
    """

    reasons: list[str] = []
    if not executed:
        reasons.append("execution_failed")
    if not solid_valid:
        reasons.append("invalid_solid")
    if not bool(metrics.get("next_valid", False)):
        reasons.append("invalid_or_missing_next_step")
    if not bool(metrics.get("next_point_metric_available", False)):
        reasons.append("missing_next_point_metrics")

    checks = (
        (
            "next_chamfer_too_large",
            metrics.get("next_point_chamfer_norm"),
            "max",
            thresholds.max_chamfer_norm,
        ),
        (
            "next_fscore_too_small",
            metrics.get("next_point_fscore_2pct"),
            "min",
            thresholds.min_fscore_2pct,
        ),
        (
            "next_volume_error_too_large",
            metrics.get("next_volume_rel_error"),
            "max",
            thresholds.max_volume_rel_error,
        ),
        (
            "next_area_error_too_large",
            metrics.get("next_area_rel_error"),
            "max",
            thresholds.max_area_rel_error,
        ),
        (
            "next_bbox_error_too_large",
            metrics.get("next_bbox_error_norm"),
            "max",
            thresholds.max_bbox_error_norm,
        ),
    )
    for reason, raw_value, direction, limit in checks:
        value = _finite(raw_value, math.nan)
        if not math.isfinite(value):
            reasons.append("missing_" + reason.removesuffix("_too_large").removesuffix("_too_small"))
        elif direction == "max" and value > max(float(limit), 0.0):
            reasons.append(reason)
        elif direction == "min" and value < float(limit):
            reasons.append(reason)

    result_bodies = metrics.get("result_body_count")
    next_bodies = metrics.get("next_body_count")
    if thresholds.require_body_match:
        if result_bodies is None or next_bodies is None:
            reasons.append("missing_next_body_count")
        elif int(result_bodies) != int(next_bodies):
            reasons.append("next_body_count_mismatch")

    result_tiny = metrics.get("result_tiny_body_count")
    next_tiny = metrics.get("next_tiny_body_count")
    if thresholds.require_tiny_body_match:
        if result_tiny is None or next_tiny is None:
            reasons.append("missing_next_tiny_body_count")
        elif int(result_tiny) != int(next_tiny):
            reasons.append("next_tiny_body_count_mismatch")

    unique_reasons = list(dict.fromkeys(reasons))
    return {
        "passed": not unique_reasons,
        "reasons": unique_reasons,
        "thresholds": asdict(thresholds),
        "metrics": {
            "next_point_chamfer_norm": metrics.get("next_point_chamfer_norm"),
            "next_point_fscore_2pct": metrics.get("next_point_fscore_2pct"),
            "next_volume_rel_error": metrics.get("next_volume_rel_error"),
            "next_area_rel_error": metrics.get("next_area_rel_error"),
            "next_bbox_error_norm": metrics.get("next_bbox_error_norm"),
            "result_body_count": result_bodies,
            "next_body_count": next_bodies,
            "result_tiny_body_count": result_tiny,
            "next_tiny_body_count": next_tiny,
        },
    }


def _operation_key(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", "")


def _bbox_extent_error_norm(metrics: dict[str, Any]) -> float:
    bbox = metrics.get("bbox")
    target = metrics.get("target_bbox")
    if not isinstance(bbox, dict) or not isinstance(target, dict):
        return 0.0
    errors = []
    for key in ("xlen", "ylen", "zlen"):
        result_len = max(abs(_finite(bbox.get(key), 0.0)), 1.0e-8)
        target_len = max(abs(_finite(target.get(key), 0.0)), 1.0e-8)
        errors.append(abs(math.log(result_len / target_len)))
    return float(sum(errors) / max(len(errors), 1))


def _body_quality_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    entities = metrics.get("entities") or []
    bodies = [
        entity for entity in entities
        if str(entity.get("entity_type", "")).lower() == "body"
    ]
    volumes = [
        abs(_finite((entity.get("numeric_features") or [0.0])[0], 0.0))
        for entity in bodies
    ]
    max_volume = max(volumes, default=0.0)
    raw_tiny_body_count = sum(
        1 for volume in volumes
        if max_volume > 0.0 and 0.0 < volume < 0.01 * max_volume
    )
    result_body_count = int(_finite(metrics.get("result_body_count"), float(len(bodies))))
    result_tiny_body_count = int(
        _finite(metrics.get("result_tiny_body_count"), float(raw_tiny_body_count))
    )
    operation = _operation_key(metrics.get("operation"))
    reference_source = "operation_default"
    reference_body_count: int
    reference_tiny_body_count: int
    if metrics.get("next_body_count") is not None:
        reference_source = "next"
        reference_body_count = int(_finite(metrics.get("next_body_count"), 1.0))
        reference_tiny_body_count = int(_finite(metrics.get("next_tiny_body_count"), 0.0))
    elif metrics.get("target_body_count") is not None:
        reference_source = "target"
        reference_body_count = int(_finite(metrics.get("target_body_count"), 1.0))
        reference_tiny_body_count = int(_finite(metrics.get("target_tiny_body_count"), 0.0))
    elif metrics.get("current_body_count") is not None:
        reference_source = "current_transition"
        current_count = int(_finite(metrics.get("current_body_count"), 1.0))
        reference_body_count = current_count + int(operation == "newbodyfeatureoperation")
        reference_tiny_body_count = int(_finite(metrics.get("current_tiny_body_count"), 0.0))
    else:
        reference_body_count = 1
        reference_tiny_body_count = 0
    extra_body_count = max(0, result_body_count - reference_body_count)
    missing_body_count = max(0, reference_body_count - result_body_count)
    unexpected_tiny_body_count = max(0, result_tiny_body_count - reference_tiny_body_count)
    return {
        "body_count": float(result_body_count),
        "body_count_reference": float(reference_body_count),
        "body_count_reference_source": reference_source,
        "extra_body_count": float(extra_body_count),
        "missing_body_count": float(missing_body_count),
        "result_tiny_body_count": float(result_tiny_body_count),
        "tiny_body_count_reference": float(reference_tiny_body_count),
        "tiny_body_count": float(unexpected_tiny_body_count),
        "bbox_extent_error_norm": _bbox_extent_error_norm(metrics),
    }


def score_execution_result(
    result: ExecutionResult,
    action_ir: CanonicalActionIR,
    *,
    weights: CandidateScoreWeights = CandidateScoreWeights(),
    program_tokens: int = 1,
) -> ExecutionResult:
    metrics = result.metrics
    policy = float(action_ir.policy_log_probability) / max(int(program_tokens), 1)
    learned = float(action_ir.learned_value or 0.0)
    goal_distance = _finite(
        metrics.get("point_chamfer_norm", metrics.get("bbox_error_norm", metrics.get("bbox_error"))),
        1.0 if result.executed else 10.0,
    )
    goal_fscore = _finite(metrics.get("point_fscore_2pct"), 0.0)
    constraints = _finite(
        metrics.get("constraint_satisfaction"),
        1.0 if result.executed and result.solid_valid else 0.0,
    )
    body_quality = _body_quality_metrics(metrics)
    profile_overflow = _finite(metrics.get("clipped_profile_refs", metrics.get("profile_ref_overflow")), 0.0)
    cost = max(float(program_tokens), 1.0) / 100.0
    terms = {
        "policy": weights.policy * policy,
        "learned_value": weights.learned_value * learned,
        "execution": weights.execution * float(result.executed),
        "solid_validity": weights.solid_validity * float(result.solid_valid),
        "goal_distance": -weights.goal_distance * goal_distance,
        "goal_fscore": weights.goal_fscore * goal_fscore,
        "constraints": weights.constraints * constraints,
        "program_cost": -weights.program_cost * cost,
        "bbox_extent_mismatch": -weights.bbox_extent_mismatch * body_quality["bbox_extent_error_norm"],
        "extra_body": -weights.extra_body * body_quality["extra_body_count"],
        "missing_body": -weights.missing_body * body_quality["missing_body_count"],
        "tiny_body": -weights.tiny_body * body_quality["tiny_body_count"],
        "profile_ref_overflow": -weights.profile_ref_overflow * profile_overflow,
    }
    metrics.update(body_quality)
    result.score_terms = terms
    result.total_score = float(sum(terms.values()))
    return result


def rank_execution_results(results: list[ExecutionResult]) -> list[ExecutionResult]:
    """Deterministically rank candidates; the selected path is never random."""

    return sorted(
        results,
        key=lambda item: (
            item.total_score,
            int(item.executed),
            int(item.solid_valid),
            -_finite(item.metrics.get("point_chamfer_norm"), 1.0e9),
            item.candidate_id,
        ),
        reverse=True,
    )


class FreeCADExecutor:
    """Headless FreeCAD/OpenCascade adapter for sketch and extrude actions."""

    def __init__(
        self,
        *,
        freecad_cmd: str | None = None,
        timeout: int = 180,
        tessellation_tolerance: float = 0.5,
        point_sample_count: int = 2048,
    ) -> None:
        self.freecad_cmd = freecad_cmd or os.environ.get("FREECAD_CMD", "freecadcmd")
        self.timeout = int(timeout)
        self.tessellation_tolerance = float(tessellation_tolerance)
        self.point_sample_count = int(point_sample_count)

    def available(self) -> bool:
        return bool(shutil.which(self.freecad_cmd) or Path(self.freecad_cmd).exists())

    @staticmethod
    def _profile_from_context(
        compiled: CompiledCADAction,
        context: ExecutionContext,
    ) -> list[dict[str, Any]]:
        profiles: list[dict[str, Any]] = []
        for reference in compiled.cad_action.get("profile_refs") or []:
            profiles.extend(context.created_profiles.get(str(reference), []))
        if profiles:
            return profiles
        if context.design_json is not None and context.design_json.exists():
            design = load_json(context.design_json)
            profiles = find_profile_specs(design, compiled.cad_action)
        if profiles:
            return profiles
        return profile_specs_from_action(compiled.cad_action)

    @staticmethod
    def _sketch_result(
        compiled: CompiledCADAction,
        candidate_id: str,
        context: ExecutionContext,
    ) -> ExecutionResult:
        if compiled.diagnostics.get("structure_consistent") is False:
            return ExecutionResult(
                candidate_id=candidate_id,
                executed=False,
                solid_valid=False,
                metrics={
                    "profile_valid": False,
                    "constraint_satisfaction": 0.0,
                    "structure_diagnostics": dict(compiled.diagnostics),
                },
                error="generated_structure_count_mismatch",
            )
        profiles = compiled.profile_specs
        unsupported = unsupported_curve_types(profiles)
        valid = bool(profiles) and not unsupported and all(
            bool(loop.get("profile_curves"))
            for profile in profiles
            for loop in profile.get("loops") or []
        )
        sketch_id = f"generated_sketch::{candidate_id}"
        profile_id = f"generated_profile::{candidate_id}:0000"
        sketch_handle = NativeEntityHandle(
            stable_id=sketch_id,
            entity_type="sketch",
            object_name=freecad_object_name(f"Sketch_{candidate_id}"),
            source="generated",
        )
        profile_handle = NativeEntityHandle(
            stable_id=profile_id,
            entity_type="profile",
            object_name=sketch_handle.object_name,
            parent_stable_id=sketch_id,
            source="generated",
            metadata={"profile_index": 0},
        )
        return ExecutionResult(
            candidate_id=candidate_id,
            executed=valid,
            solid_valid=valid,
            metrics={
                "profile_valid": valid,
                "constraint_satisfaction": float(valid),
                "unsupported_curve_types": unsupported,
                "point_metric_available": False,
            },
            error=None if valid else "invalid_generated_profile",
            state_update={
                "created_profiles": {profile_id: profiles},
                "native_handles": [sketch_handle.to_json(), profile_handle.to_json()],
                "created_entities": [
                    {
                        "stable_id": sketch_id,
                        "entity_type": "sketch",
                        "source": "generated",
                        "numeric_features": [float(len(profiles))] + [0.0] * 31,
                        "metadata": {"native_handle": sketch_handle.to_json()},
                    },
                    {
                        "stable_id": profile_id,
                        "entity_type": "profile",
                        "source": "generated",
                        "parent_stable_id": sketch_id,
                        "numeric_features": [float(len(profiles))] + [0.0] * 31,
                        "metadata": {
                            "profile_specs": profiles,
                            "native_handle": profile_handle.to_json(),
                        },
                    },
                ],
            } if valid else {},
        )

    def execute(
        self,
        compiled: CompiledCADAction,
        action_ir: CanonicalActionIR,
        context: ExecutionContext,
        *,
        candidate_id: str,
    ) -> ExecutionResult:
        if compiled.action in {"create_sketch_profile", "sketch", "create_sketch"}:
            return self._sketch_result(compiled, candidate_id, context)
        if compiled.action != "extrude":
            return ExecutionResult(
                candidate_id=candidate_id,
                executed=False,
                solid_valid=False,
                error=f"unsupported_action:{compiled.action}",
            )
        operation_key = _operation_key(compiled.cad_action.get("operation"))
        has_current_step = context.current_step is not None and context.current_step.exists()
        if not has_current_step and operation_key != "newbodyfeatureoperation":
            return ExecutionResult(candidate_id, False, False, error="missing_current_step")
        if not self.available():
            return ExecutionResult(candidate_id, False, False, error=f"freecad_unavailable:{self.freecad_cmd}")
        profiles = self._profile_from_context(compiled, context)
        unsupported = unsupported_curve_types(profiles)
        if not profiles:
            return ExecutionResult(candidate_id, False, False, error="missing_profile_specs")
        if unsupported:
            return ExecutionResult(
                candidate_id, False, False,
                error="unsupported_profile_curves",
                metrics={"unsupported_curve_types": unsupported},
            )
        native_errors = list((compiled.native_action or {}).get("validation_errors") or [])
        if native_errors:
            return ExecutionResult(
                candidate_id,
                False,
                False,
                error="invalid_native_action_contract",
                metrics={"native_contract_errors": native_errors},
            )

        candidate_dir = context.output_root / f"step_{context.step_index:04d}" / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=True)
        output_step = candidate_dir / "result.step"
        output_json = candidate_dir / "metrics.json"
        output_points = candidate_dir / "points.json"
        output_document = candidate_dir / "result.FCStd"
        script_path = candidate_dir / "execute.py"
        script = render_freecad_eval_script(
            current_step=context.current_step if has_current_step else None,
            target_step=context.goal_step if context.goal_step and context.goal_step.exists() else None,
            next_step=context.next_step if context.next_step and context.next_step.exists() else None,
            output_step=output_step,
            output_json=output_json,
            output_points_json=output_points,
            cad_action=compiled.cad_action,
            profile_specs=profiles,
            length_unit_scale=context.length_unit_scale,
            tessellation_tolerance=self.tessellation_tolerance,
            point_sample_count=self.point_sample_count,
            output_document=output_document,
            native_action=compiled.native_action,
            entity_registry=context.entity_registry.to_json(),
            candidate_id=candidate_id,
        )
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
            return ExecutionResult(candidate_id, False, False, error=f"{type(exc).__name__}:{exc}")
        metrics = {}
        if output_json.exists():
            try:
                metrics = json.loads(output_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metrics = {}
        metrics.update({
            "freecad_returncode": completed.returncode,
            "freecad_stdout_tail": completed.stdout[-2000:],
            "freecad_stderr_tail": completed.stderr[-2000:],
            "compiled_diagnostics": dict(compiled.diagnostics),
            "profile_ref_count": float(compiled.diagnostics.get("profile_ref_count", 0.0)),
            "compiled_profile_ref_count": float(compiled.diagnostics.get("compiled_profile_ref_count", 0.0)),
            "clipped_profile_refs": float(compiled.diagnostics.get("clipped_profile_refs", 0.0)),
            "executor_length_unit_scale": float(context.length_unit_scale),
        })
        executed = bool(metrics.get("executed")) and completed.returncode == 0
        solid_valid = bool(metrics.get("solid_valid")) if executed else False
        return ExecutionResult(
            candidate_id=candidate_id,
            executed=executed,
            solid_valid=solid_valid,
            output_step=output_step if output_step.exists() else None,
            output_point_path=output_points if output_points.exists() else None,
            output_document=output_document if output_document.exists() else None,
            metrics=metrics,
            error=None if executed else str(metrics.get("error") or f"freecad_returncode:{completed.returncode}"),
            state_update={
                "kernel_entities": metrics.get("entities") or [],
                "native_handles": metrics.get("native_handles") or [],
                "compiled_native_action": compiled.native_action,
            } if executed else {},
        )


class AnalyticExecutor:
    """Deterministic test/fallback executor driven by supplied metric callbacks."""

    def execute(
        self,
        compiled: CompiledCADAction,
        action_ir: CanonicalActionIR,
        context: ExecutionContext,
        *,
        candidate_id: str,
    ) -> ExecutionResult:
        valid = compiled.action != "unknown"
        distance = _finite(action_ir.metadata.get("analytic_goal_distance"), 0.5)
        return ExecutionResult(
            candidate_id=candidate_id,
            executed=valid,
            solid_valid=valid,
            metrics={
                "point_chamfer_norm": distance,
                "point_fscore_2pct": max(0.0, 1.0 - distance),
                "constraint_satisfaction": float(valid),
            },
        )


def commit_execution(context: ExecutionContext, result: ExecutionResult) -> ExecutionContext:
    """Apply only the selected candidate's state transition."""

    next_context = context.fork()
    if result.output_step is not None:
        next_context.current_step = result.output_step
    if result.output_point_path is not None:
        next_context.current_point_path = result.output_point_path
    if result.output_document is not None:
        next_context.metadata["current_fcstd"] = result.output_document.as_posix()
    for key, profiles in (result.state_update.get("created_profiles") or {}).items():
        next_context.created_profiles[str(key)] = profiles
    new_entities = list(result.state_update.get("created_entities") or [])
    kernel_entities = list(result.state_update.get("kernel_entities") or [])
    native_handles = list(result.state_update.get("native_handles") or [])
    next_context.entity_registry.update(native_handles)
    handles_by_id = {
        str(item.get("stable_id")): item
        for item in native_handles
        if isinstance(item, dict) and item.get("stable_id") is not None
    }
    for entity in kernel_entities + new_entities:
        handle = handles_by_id.get(str(entity.get("stable_id")))
        if handle is not None:
            metadata = dict(entity.get("metadata") or {})
            metadata["native_handle"] = handle
            entity["metadata"] = metadata
    if kernel_entities:
        replaceable_types = {
            "body", "face", "planar_face", "cylindrical_face", "edge", "vertex",
        }
        active_kernel_ids = {
            str(entity.get("stable_id"))
            for entity in kernel_entities
            if entity.get("stable_id") is not None
            and str(entity.get("entity_type", "")).lower() in replaceable_types
        }
        next_context.entity_registry.retain_active(
            active_kernel_ids,
            entity_types=replaceable_types,
        )
        refreshed_registry = NativeEntityRegistry.from_entities(kernel_entities)
        next_context.entity_registry.update(refreshed_registry.handles.values())
        # Kernel extraction refreshes bodies/faces/edges, but symbolic sketch
        # and profile handles must survive so later actions can still point to
        # them. Stable ids make the merge deterministic.
        symbolic_types = {"profile", "sketch", "construction_plane", "axis"}
        symbolic = [
            dict(entity) for entity in next_context.entities
            if str(entity.get("entity_type", "")).lower() in symbolic_types
        ]
        merged = [dict(entity) for entity in kernel_entities] + symbolic + new_entities
        deduplicated: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entity in merged:
            stable_id = str(entity.get("stable_id", ""))
            key = stable_id or f"{entity.get('entity_type')}::{len(deduplicated)}"
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(entity)
        next_context.entities = deduplicated
    else:
        next_context.entities.extend(new_entities)
    for local_id, entity in enumerate(next_context.entities):
        entity["local_id"] = local_id
    next_context.step_index += 1
    return next_context
