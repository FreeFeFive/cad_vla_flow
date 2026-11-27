"""Build geometry-consistent surrogate next-state supervision.

This module is the formal bridge between an audited Profile target and the
State Flow / Point Delta targets that describe the geometry produced by that
Profile.  It deliberately performs no curve approximation or primitive
recovery.  The input Profile target must already satisfy the configured curve
contract.  The exact chain is::

    current STEP + GT CAD action + audited Profile target
      -> StrictProfileCompiler
      -> CompiledProfileFreeCADExecutor
      -> surrogate next STEP
      -> existing FreeCAD surface sampler
      -> existing point-delta labeler

Every stage is fail-closed and emits provenance.  In particular, the original
``next`` state is retained only under ``original_next``; it is never used as a
fallback for the surrogate state.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import traceback
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from cad_foundation.data import fusion_surface_worker
from cad_foundation.training.train_cad_vla import load_config
from cad_foundation.vla.action_ir import CanonicalActionIR
from cad_foundation.vla.executor import ExecutionContext, ExecutionResult
from cad_foundation.vla.point_delta import (
    POINT_DELTA_SCHEMA,
    SURFACE_POINT_SCHEMA,
    build_change_supervision,
    build_goal_action_mask,
    load_surface_points,
    save_change_supervision,
)
from cad_vla_flow.build_profile_targets import PROFILE_TARGET_SCHEMA
from cad_vla_flow.fusion_profile_frame import (
    FUSION_PROFILE_COORDINATE_CONTRACT,
    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256,
    FusionProfileFrameError,
    assert_fusion_profile_specs_coordinate_binding,
)
from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_CONTRACT,
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    CADQuantizationError,
    assert_cad_length_quantization_contract,
)
from cad_vla_flow.curve_contract import (
    ProfileCurveReplacementConfig,
    configured_curve_replacement,
    configured_profile_curve_types,
    enforce_replacement_quality,
)
from cad_vla_flow.executor import CompiledProfileFreeCADExecutor
from cad_vla_flow.profile_compiler import (
    ProfileCompilerConfig,
    StrictProfileCompiler,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
    ProfileSchema,
)


SURROGATE_SUPERVISION_SCHEMA = "cad_vla_flow.surrogate_supervision.v2.4"
SURROGATE_STATE_SCHEMA = "cad_vla_flow.surrogate_state.v2"
SURROGATE_BUILD_SUMMARY_SCHEMA = "cad_vla_flow.surrogate_build_summary.v2"

SUPPORTED_OPERATIONS = frozenset({"JoinFeatureOperation", "CutFeatureOperation"})
SUPPORTED_EXTENT_TYPE = "OneSideFeatureExtentType"
SUPPORTED_EXTENT_DEFINITION = "DistanceExtentDefinition"
SUPPORTED_START_EXTENT = "ProfilePlaneStartDefinition"


class SurrogateSupervisionError(RuntimeError):
    """One stage cannot complete without weakening the supervision contract."""

    def __init__(self, stage: str, code: str, detail: str) -> None:
        self.stage = str(stage)
        self.code = str(code)
        self.detail = str(detail)
        super().__init__(f"{self.stage}:{self.code}: {self.detail}")

    def to_json(self) -> dict[str, str]:
        return {
            "stage": self.stage,
            "code": self.code,
            "detail": self.detail,
        }


def _validate_cad_length_quantization(
    value: object,
    digest: object,
    *,
    label: str,
) -> None:
    """Bind every formal surrogate artifact to the exact CAD length grid."""

    try:
        assert_cad_length_quantization_contract(value, label=label)
    except CADQuantizationError as exc:
        raise SurrogateSupervisionError(
            "cad_quantization",
            "contract_mismatch",
            str(exc),
        ) from exc
    if digest != CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256:
        raise SurrogateSupervisionError(
            "cad_quantization",
            "digest_mismatch",
            f"{label} digest={digest!r}, "
            f"expected={CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256!r}",
        )


def _validate_profile_representation(
    value: object,
    digest: object,
    *,
    label: str,
) -> None:
    """Bind surrogate geometry to the exact v5 Profile representation."""

    if value != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT:
        raise SurrogateSupervisionError(
            "profile_representation",
            "contract_mismatch",
            f"{label} shared-vertex representation differs from the formal v5 contract",
        )
    if digest != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256:
        raise SurrogateSupervisionError(
            "profile_representation",
            "digest_mismatch",
            f"{label} digest={digest!r}, "
            f"expected={PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256!r}",
        )


@dataclass(frozen=True)
class SurfaceSamplingConfig:
    num_points: int = 16384
    deflection: float = 0.1
    min_points_per_face: int = 24
    seed: int = 20260802
    timeout: int = 0

    def validate(self) -> None:
        if int(self.num_points) < 1:
            raise ValueError("surface num_points must be positive")
        if not math.isfinite(float(self.deflection)) or float(self.deflection) <= 0.0:
            raise ValueError("surface deflection must be finite and positive")
        if int(self.min_points_per_face) < 1:
            raise ValueError("surface min_points_per_face must be positive")
        if int(self.timeout) < 0:
            raise ValueError("surface timeout must be non-negative")


@dataclass(frozen=True)
class DeltaLabelConfig:
    spacing_multiplier: float = 1.75
    relative_distance_floor: float = 2.5e-4
    normal_angle_degrees: float = 35.0

    def validate(self) -> None:
        if not math.isfinite(float(self.spacing_multiplier)) or self.spacing_multiplier <= 0:
            raise ValueError("spacing_multiplier must be finite and positive")
        if not math.isfinite(float(self.relative_distance_floor)) or self.relative_distance_floor <= 0:
            raise ValueError("relative_distance_floor must be finite and positive")
        angle = float(self.normal_angle_degrees)
        if not math.isfinite(angle) or not 0.0 < angle < 90.0:
            raise ValueError("normal_angle_degrees must be in (0, 90)")


class SurfaceRenderer(Protocol):
    def render(
        self,
        step_path: Path,
        output_path: Path,
        *,
        sample_id: str,
        work_dir: Path,
    ) -> dict[str, Any]:
        """Render one real STEP state and return auditable provenance."""


class CADExecutor(Protocol):
    def execute(
        self,
        compiled: Any,
        action_ir: CanonicalActionIR,
        context: ExecutionContext,
        *,
        candidate_id: str,
    ) -> ExecutionResult:
        """Execute one compiled action with a real or injected CAD kernel."""


def _json_safe(value: Any) -> Any:
    """Return strict JSON data without silently emitting NaN/Infinity tokens."""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    _json_safe(row),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
    temporary.replace(path)


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SurrogateSupervisionError(
                    "manifest", "invalid_json", f"{path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise SurrogateSupervisionError(
                    "manifest",
                    "row_not_mapping",
                    f"{path}:{line_number} has {type(value).__name__}",
                )
            yield value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _stable_seed(sample_id: str, base_seed: int) -> int:
    digest = hashlib.blake2b(sample_id.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") + int(base_seed)) % (2**32 - 1)


def _slug(value: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "sample"
    suffix = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix[:80]}_{suffix}"


def _scalar_string(value: Any) -> str:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"expected scalar string, got shape {array.shape}")
    return str(array.reshape(()).item())


def _require_file(path_value: Any, *, stage: str, code: str) -> Path:
    path = Path(str(path_value or "")).expanduser().resolve()
    if not path.is_file():
        raise SurrogateSupervisionError(stage, code, path.as_posix())
    return path


def _extract_parameter(container: Any, key: str) -> tuple[float | None, str | None]:
    if not isinstance(container, Mapping):
        return None, None
    raw = container.get(key)
    unit = None
    if isinstance(raw, Mapping):
        unit_value = raw.get("unit")
        unit = str(unit_value) if unit_value is not None else None
        raw = raw.get("value")
    if raw is None:
        return None, unit
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, unit
    return (value if math.isfinite(value) else None), unit


def validate_cad_action(cad_action: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    """Validate exactly the one-sided, zero-taper extrusion semantics rendered here."""

    operation = str(cad_action.get("operation") or "")
    if operation not in SUPPORTED_OPERATIONS:
        raise SurrogateSupervisionError(
            "action_contract",
            "unsupported_operation",
            f"operation={operation!r}; allowed={sorted(SUPPORTED_OPERATIONS)}",
        )
    macro_operation = str((row.get("macro_action") or {}).get("operation") or "")
    if macro_operation and macro_operation != operation:
        raise SurrogateSupervisionError(
            "action_contract",
            "operation_mismatch",
            f"cad_action={operation!r}, macro_action={macro_operation!r}",
        )
    if str(cad_action.get("extent_type") or "") != SUPPORTED_EXTENT_TYPE:
        raise SurrogateSupervisionError(
            "action_contract",
            "unsupported_extent_type",
            repr(cad_action.get("extent_type")),
        )
    extent_one = cad_action.get("extent_one")
    if not isinstance(extent_one, Mapping):
        raise SurrogateSupervisionError(
            "action_contract", "missing_extent_one", "extent_one must be a mapping"
        )
    if str(extent_one.get("type") or "") != SUPPORTED_EXTENT_DEFINITION:
        raise SurrogateSupervisionError(
            "action_contract",
            "unsupported_extent_definition",
            repr(extent_one.get("type")),
        )
    if cad_action.get("extent_two") not in (None, {}):
        raise SurrogateSupervisionError(
            "action_contract", "two_sided_extent", "extent_two must be absent"
        )
    start_extent = cad_action.get("start_extent")
    if not isinstance(start_extent, Mapping):
        raise SurrogateSupervisionError(
            "action_contract", "missing_start_extent", "start_extent must be a mapping"
        )
    start_type = start_extent.get("type") or cad_action.get("start_extent_type")
    if str(start_type or "") != SUPPORTED_START_EXTENT:
        raise SurrogateSupervisionError(
            "action_contract", "unsupported_start_extent", repr(start_type)
        )
    offset, offset_unit = _extract_parameter(start_extent, "offset")
    if offset is not None and abs(offset) > 1.0e-8:
        raise SurrogateSupervisionError(
            "action_contract", "unsupported_start_offset", repr(offset)
        )
    if offset is not None and offset_unit not in (None, "mm"):
        raise SurrogateSupervisionError(
            "action_contract", "start_offset_unit_not_mm", repr(offset_unit)
        )
    distance, distance_unit = _extract_parameter(extent_one, "distance")
    if distance is None or abs(distance) <= 1.0e-12:
        raise SurrogateSupervisionError(
            "action_contract", "invalid_distance", repr(extent_one.get("distance"))
        )
    if distance_unit != "mm":
        raise SurrogateSupervisionError(
            "action_contract", "distance_unit_not_mm", repr(distance_unit)
        )
    taper, _ = _extract_parameter(extent_one, "taper_angle")
    if taper is None:
        raw_theta = (row.get("target_action") or {}).get("theta") or {}
        try:
            taper = float(raw_theta.get("taper_angle_one", 0.0))
        except (TypeError, ValueError) as exc:
            raise SurrogateSupervisionError(
                "action_contract", "invalid_taper", repr(raw_theta.get("taper_angle_one"))
            ) from exc
    if not math.isfinite(taper) or abs(taper) > 1.0e-8:
        raise SurrogateSupervisionError(
            "action_contract", "unsupported_nonzero_taper", repr(taper)
        )
    return operation


def _curve_type_counts(profile_specs: Any) -> dict[str, int]:
    if not isinstance(profile_specs, list) or not profile_specs:
        raise SurrogateSupervisionError(
            "profile_asset", "missing_profile_specs", "profile_specs must be a non-empty list"
        )
    counts: dict[str, int] = {}
    for profile_index, profile in enumerate(profile_specs):
        if not isinstance(profile, Mapping):
            raise SurrogateSupervisionError(
                "profile_asset", "invalid_profile", f"profile_specs[{profile_index}]"
            )
        loops = profile.get("loops")
        if not isinstance(loops, list) or not loops:
            raise SurrogateSupervisionError(
                "profile_asset", "missing_loops", f"profile_specs[{profile_index}]"
            )
        for loop_index, loop in enumerate(loops):
            curves = loop.get("profile_curves") if isinstance(loop, Mapping) else None
            if not isinstance(curves, list) or not curves:
                raise SurrogateSupervisionError(
                    "profile_asset",
                    "missing_curves",
                    f"profile_specs[{profile_index}].loops[{loop_index}]",
                )
            for curve_index, curve in enumerate(curves):
                curve_type = curve.get("type") if isinstance(curve, Mapping) else None
                if not isinstance(curve_type, str) or not curve_type:
                    raise SurrogateSupervisionError(
                        "profile_asset",
                        "invalid_curve_type",
                        f"profile_specs[{profile_index}].loops[{loop_index}]."
                        f"profile_curves[{curve_index}]",
                    )
                counts[curve_type] = counts.get(curve_type, 0) + 1
    return counts


def validate_profile_asset(
    path: Path,
    *,
    allowed_curve_types: frozenset[str],
    replacement: ProfileCurveReplacementConfig,
) -> tuple[dict[str, Any], dict[str, int], int]:
    try:
        asset = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SurrogateSupervisionError(
            "profile_asset", "invalid_json", f"{path}: {exc}"
        ) from exc
    if not isinstance(asset, dict):
        raise SurrogateSupervisionError(
            "profile_asset", "not_mapping", type(asset).__name__
        )
    if asset.get("schema") != PROFILE_TARGET_SCHEMA:
        raise SurrogateSupervisionError(
            "profile_asset",
            "schema_mismatch",
            f"expected={PROFILE_TARGET_SCHEMA!r}, got={asset.get('schema')!r}",
        )
    if (
        asset.get("fusion_profile_coordinate_contract")
        != FUSION_PROFILE_COORDINATE_CONTRACT
        or asset.get("fusion_profile_coordinate_contract_sha256")
        != FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
    ):
        raise SurrogateSupervisionError(
            "profile_asset",
            "fusion_coordinate_contract_mismatch",
            repr(asset.get("fusion_profile_coordinate_contract_sha256")),
        )
    try:
        assert_fusion_profile_specs_coordinate_binding(
            asset.get("profile_specs"), path="profile_asset.profile_specs"
        )
    except FusionProfileFrameError as exc:
        raise SurrogateSupervisionError(
            "profile_asset", "fusion_profile_frame_invalid", str(exc)
        ) from exc
    _validate_cad_length_quantization(
        asset.get("cad_length_quantization"),
        asset.get("cad_length_quantization_sha256"),
        label="Profile target CAD length quantization contract",
    )
    _validate_profile_representation(
        asset.get("profile_representation_contract"),
        asset.get("profile_representation_sha256"),
        label="Profile target",
    )
    if asset.get("units") != "mm":
        raise SurrogateSupervisionError(
            "profile_asset", "units_not_mm", repr(asset.get("units"))
        )
    for key in ("cad_action_step", "statistics", "original_statistics", "nurbs_replacement"):
        if not isinstance(asset.get(key), Mapping):
            raise SurrogateSupervisionError(
                "profile_asset", "missing_audit_field", key
            )
    report = asset["nurbs_replacement"]
    if report.get("schema") != "cad_vla_flow.nurbs_replacement_report.v1":
        raise SurrogateSupervisionError(
            "profile_asset",
            "replacement_report_schema_mismatch",
            repr(report.get("schema")),
        )
    report_units = report.get("units")
    if not isinstance(report_units, Mapping) or report_units.get("coordinates") != "mm":
        raise SurrogateSupervisionError(
            "profile_asset", "replacement_units_missing", repr(report_units)
        )
    if report.get("error_bound_certified") is not False:
        raise SurrogateSupervisionError(
            "profile_asset",
            "unsupported_error_certificate_claim",
            repr(report.get("error_bound_certified")),
        )
    replacement_count = report.get("replacement_count")
    if isinstance(replacement_count, bool) or not isinstance(replacement_count, int):
        raise SurrogateSupervisionError(
            "profile_asset",
            "invalid_replacement_count",
            repr(replacement_count),
        )
    if replacement_count < 0:
        raise SurrogateSupervisionError(
            "profile_asset", "negative_replacement_count", repr(replacement_count)
        )
    if replacement_count > 0 and not replacement.regenerate_surrogate_next_state:
        raise SurrogateSupervisionError(
            "profile_asset",
            "surrogate_regeneration_required",
            "nurbs_replacement.replacement_count > 0 but "
            "data.profile_curve_replacement.regenerate_surrogate_next_state is not true",
        )
    report_config = report.get("replacement_config")
    if not isinstance(report_config, Mapping) or dict(report_config) != replacement.to_dict():
        raise SurrogateSupervisionError(
            "profile_asset",
            "replacement_config_mismatch",
            f"asset={report_config!r}, active={replacement.to_dict()!r}",
        )
    try:
        quality_issues = enforce_replacement_quality(
            report,
            replacement,
            context=str(path),
        )
    except (TypeError, ValueError) as exc:
        raise SurrogateSupervisionError(
            "profile_asset",
            "replacement_quality_contract_failed",
            str(exc),
        ) from exc
    reported_quality_issues = tuple(
        str(value) for value in report.get("quality_issues", [])
    )
    if tuple(sorted(reported_quality_issues)) != tuple(sorted(quality_issues)):
        raise SurrogateSupervisionError(
            "profile_asset",
            "replacement_quality_audit_mismatch",
            f"reported={reported_quality_issues}, computed={quality_issues}",
        )
    report_policy = str(report.get("policy") or "")
    if report_policy != replacement.policy:
        raise SurrogateSupervisionError(
            "profile_asset",
            "replacement_policy_mismatch",
            f"asset={report_policy!r}, config={replacement.policy!r}",
        )
    if report.get("regenerate_surrogate_next_state") is not bool(
        replacement.regenerate_surrogate_next_state
    ):
        raise SurrogateSupervisionError(
            "profile_asset",
            "regeneration_audit_mismatch",
            "asset.nurbs_replacement.regenerate_surrogate_next_state does not "
            "match the active config",
        )
    if int(report.get("curve_drop_count", 0)) != 0 or report.get(
        "curve_drop_allowed", False
    ) is not False:
        raise SurrogateSupervisionError(
            "profile_asset",
            "curve_drop_contract_violated",
            repr({
                "curve_drop_count": report.get("curve_drop_count"),
                "curve_drop_allowed": report.get("curve_drop_allowed"),
            }),
        )
    expected_required = replacement_count > 0
    if asset.get("surrogate_supervision_required") is not expected_required:
        raise SurrogateSupervisionError(
            "profile_asset",
            "surrogate_required_flag_mismatch",
            f"expected={expected_required}, got={asset.get('surrogate_supervision_required')!r}",
        )
    counts = _curve_type_counts(asset.get("profile_specs"))
    rejected = set(counts) - set(allowed_curve_types)
    if rejected:
        raise SurrogateSupervisionError(
            "profile_asset",
            "curve_type_outside_executor_contract",
            f"rejected={sorted(rejected)}, allowed={sorted(allowed_curve_types)}; "
            "this module never replaces curves",
        )
    expected_counts = (asset.get("statistics") or {}).get("curve_types")
    if isinstance(expected_counts, Mapping):
        normalized_expected = {
            str(key): int(value) for key, value in expected_counts.items() if int(value) != 0
        }
        if normalized_expected != counts:
            raise SurrogateSupervisionError(
                "profile_asset",
                "statistics_curve_type_mismatch",
                f"statistics={normalized_expected}, actual={counts}",
            )
    statistics = asset["statistics"]
    original_statistics = asset["original_statistics"]
    if int(statistics.get("curve_count", -1)) != sum(counts.values()):
        raise SurrogateSupervisionError(
            "profile_asset",
            "statistics_curve_count_mismatch",
            f"statistics={statistics.get('curve_count')!r}, actual={sum(counts.values())}",
        )
    if int(report.get("output_curve_count", -1)) != int(statistics["curve_count"]):
        raise SurrogateSupervisionError(
            "profile_asset", "replacement_output_count_mismatch", repr(report)
        )
    if int(report.get("source_curve_count", -1)) != int(
        original_statistics.get("curve_count", -2)
    ):
        raise SurrogateSupervisionError(
            "profile_asset", "replacement_source_count_mismatch", repr(report)
        )
    original_nurbs = int(
        (original_statistics.get("curve_types") or {}).get("NurbsCurve3D", 0)
    )
    if replacement.enabled and replacement_count != original_nurbs:
        raise SurrogateSupervisionError(
            "profile_asset",
            "replacement_coverage_mismatch",
            f"original_nurbs={original_nurbs}, replacement_count={replacement_count}",
        )
    if int(report.get("output_nurbs_count", counts.get("NurbsCurve3D", 0))) != counts.get(
        "NurbsCurve3D", 0
    ):
        raise SurrogateSupervisionError(
            "profile_asset", "replacement_output_nurbs_mismatch", repr(report)
        )
    return asset, counts, replacement_count


def _validate_surface_asset(
    path: Path,
    *,
    expected_step: Path | None,
    expected_sample_id: str | None,
) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
            required = {
                "schema",
                "sample_id",
                "step_path",
                "points",
                "normals",
                "face_ids",
                "surface_type_ids",
                "face_areas",
                "face_centers",
                "face_normals",
                "face_surface_type_ids",
                "bbox_min",
                "bbox_max",
                "surface_type_names",
            }
            missing = sorted(required - keys)
            if missing:
                raise SurrogateSupervisionError(
                    "surface_validation", "missing_fields", f"{path}: {missing}"
                )
            schema = _scalar_string(archive["schema"])
            sample_id = _scalar_string(archive["sample_id"])
            source_step = Path(_scalar_string(archive["step_path"])).resolve()
    except SurrogateSupervisionError:
        raise
    except Exception as exc:
        raise SurrogateSupervisionError(
            "surface_validation", "unreadable_asset", f"{path}: {type(exc).__name__}:{exc}"
        ) from exc
    if schema != SURFACE_POINT_SCHEMA:
        raise SurrogateSupervisionError(
            "surface_validation",
            "schema_mismatch",
            f"{path}: expected={SURFACE_POINT_SCHEMA!r}, got={schema!r}",
        )
    if expected_sample_id is not None and sample_id != expected_sample_id:
        raise SurrogateSupervisionError(
            "surface_validation",
            "sample_id_mismatch",
            f"{path}: expected={expected_sample_id!r}, got={sample_id!r}",
        )
    if expected_step is not None and source_step != expected_step.resolve():
        raise SurrogateSupervisionError(
            "surface_validation",
            "step_provenance_mismatch",
            f"{path}: expected={expected_step.resolve()}, got={source_step}",
        )
    try:
        payload = load_surface_points(path)
    except Exception as exc:
        raise SurrogateSupervisionError(
            "surface_validation", "invalid_point_payload", f"{path}: {type(exc).__name__}:{exc}"
        ) from exc
    points = payload["points"]
    normals = payload["normals"]
    face_ids = payload["face_ids"]
    if points.shape[0] == 0:
        raise SurrogateSupervisionError(
            "surface_validation", "empty_point_cloud", path.as_posix()
        )
    if np.any(np.linalg.norm(normals, axis=1) < 0.5):
        raise SurrogateSupervisionError(
            "surface_validation", "zero_surface_normal", path.as_posix()
        )
    if np.any(face_ids < 0):
        raise SurrogateSupervisionError(
            "surface_validation", "missing_face_provenance", path.as_posix()
        )
    face_count = int(np.asarray(payload["face_areas"]).shape[0])
    if face_count < 1 or int(face_ids.max()) >= face_count:
        raise SurrogateSupervisionError(
            "surface_validation",
            "invalid_face_provenance",
            f"{path}: faces={face_count}, max_face_id={int(face_ids.max())}",
        )
    return payload


class FreeCADSurfaceRenderer:
    """One-job wrapper around the repository's real FreeCAD surface worker."""

    def __init__(
        self,
        *,
        freecad_cmd: str,
        config: SurfaceSamplingConfig | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.freecad_cmd = str(freecad_cmd)
        self.config = config or SurfaceSamplingConfig()
        self.config.validate()
        self.runner = runner
        self.source_root = Path(fusion_surface_worker.__file__).resolve().parents[2]

    def render(
        self,
        step_path: Path,
        output_path: Path,
        *,
        sample_id: str,
        work_dir: Path,
    ) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload_path = work_dir / "surface_payload.json"
        launcher_path = work_dir / "surface_launcher.py"
        summary_path = work_dir / "surface_summary.json"
        log_path = work_dir / "surface_worker.log"
        payload = {
            "jobs": [{
                "sample_id": sample_id,
                "step_path": step_path.resolve().as_posix(),
                "output_path": output_path.resolve().as_posix(),
                "seed": _stable_seed(sample_id, self.config.seed),
            }],
            "num_points": int(self.config.num_points),
            "deflection": float(self.config.deflection),
            "min_points_per_face": int(self.config.min_points_per_face),
            "overwrite": True,
            "summary_path": summary_path.resolve().as_posix(),
        }
        _atomic_json(payload_path, payload)
        launcher_path.write_text(
            "import sys\n"
            f"sys.path.insert(0, {self.source_root.as_posix()!r})\n"
            "from cad_foundation.data.fusion_surface_worker import run_payload\n"
            f"raise SystemExit(run_payload({payload_path.resolve().as_posix()!r}))\n",
            encoding="utf-8",
        )
        try:
            completed = self.runner(
                [self.freecad_cmd, launcher_path.resolve().as_posix()],
                check=False,
                capture_output=True,
                text=True,
                timeout=None if self.config.timeout <= 0 else self.config.timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            raise SurrogateSupervisionError(
                "surface_render", "freecad_process_failed", f"{type(exc).__name__}:{exc}"
            ) from exc
        log_path.write_text(
            str(completed.stdout or "")
            + "\n--- STDERR ---\n"
            + str(completed.stderr or ""),
            encoding="utf-8",
        )
        if not summary_path.is_file():
            raise SurrogateSupervisionError(
                "surface_render",
                "worker_summary_missing",
                f"returncode={completed.returncode}, log={log_path}",
            )
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SurrogateSupervisionError(
                "surface_render", "worker_summary_invalid", str(exc)
            ) from exc
        results = summary.get("results") or []
        matching = [item for item in results if str(item.get("sample_id")) == sample_id]
        if len(matching) != 1:
            raise SurrogateSupervisionError(
                "surface_render",
                "worker_result_cardinality",
                f"expected one result for {sample_id!r}, got {len(matching)}",
            )
        result = matching[0]
        if completed.returncode != 0 or result.get("status") not in {"ok", "skipped"}:
            raise SurrogateSupervisionError(
                "surface_render",
                "worker_failed",
                json.dumps(
                    {"returncode": completed.returncode, "result": result},
                    ensure_ascii=False,
                ),
            )
        if not output_path.is_file():
            raise SurrogateSupervisionError(
                "surface_render", "output_missing", output_path.as_posix()
            )
        points = _validate_surface_asset(
            output_path,
            expected_step=step_path,
            expected_sample_id=sample_id,
        )
        return {
            "implementation": "cad_foundation.data.fusion_surface_worker.run_payload",
            "freecad_cmd": self.freecad_cmd,
            "parameters": asdict(self.config),
            "payload_path": payload_path.resolve().as_posix(),
            "launcher_path": launcher_path.resolve().as_posix(),
            "summary_path": summary_path.resolve().as_posix(),
            "log_path": log_path.resolve().as_posix(),
            "returncode": int(completed.returncode),
            "worker_result": result,
            "point_count": int(points["points"].shape[0]),
            "face_count": int(np.asarray(points["face_areas"]).shape[0]),
        }


def _quality_flags(operation: str, metrics: Mapping[str, Any]) -> list[str]:
    removed = int(metrics.get("current_removed_count", 0))
    added = int(metrics.get("next_added_count", 0))
    removed_fraction = float(metrics.get("current_removed_fraction", 0.0))
    added_fraction = float(metrics.get("next_added_fraction", 0.0))
    flags: list[str] = []
    if removed + added == 0:
        flags.append("empty_change")
    if operation == "CutFeatureOperation" and added == 0:
        flags.append("cut_without_exposed_surface")
    if operation == "JoinFeatureOperation" and added == 0:
        flags.append("additive_without_added_surface")
    if removed_fraction > 0.95 and added_fraction > 0.95:
        flags.append("possible_coordinate_mismatch")
    return flags


def _build_delta(
    *,
    current: dict[str, np.ndarray],
    next_state: dict[str, np.ndarray],
    goal: dict[str, np.ndarray],
    output_path: Path,
    operation: str,
    config: DeltaLabelConfig,
) -> dict[str, Any]:
    arrays, metrics = build_change_supervision(
        current,
        next_state,
        goal_points=goal["points"],
        spacing_multiplier=config.spacing_multiplier,
        relative_distance_floor=config.relative_distance_floor,
        normal_angle_degrees=config.normal_angle_degrees,
    )
    goal_added, goal_confidence = build_goal_action_mask(
        goal,
        next_state,
        arrays["next_added_mask"],
        tolerance=float(metrics["distance_tolerance"]),
        normal_threshold=float(metrics["normal_threshold"]),
    )
    arrays["goal_added_mask"] = goal_added
    arrays["goal_added_confidence"] = np.asarray(goal_confidence, dtype=np.float32)
    metrics["goal_added_count"] = int(goal_added.sum())
    metrics["goal_added_confidence"] = float(goal_confidence)
    flags = _quality_flags(operation, metrics)
    fatal_flags = [
        flag
        for flag in flags
        if flag in {"empty_change", "possible_coordinate_mismatch"}
    ]
    warning_flags = [flag for flag in flags if flag not in fatal_flags]
    metrics["quality_flags"] = flags
    metrics["quality_warnings"] = warning_flags
    metrics["quality_fatal_flags"] = fatal_flags
    if fatal_flags:
        raise SurrogateSupervisionError(
            "delta_quality", "quality_gate_failed", ",".join(fatal_flags)
        )
    current_count = current["points"].shape[0]
    next_count = next_state["points"].shape[0]
    goal_count = goal["points"].shape[0]
    shape_contract = {
        "current_removed_mask": current_count,
        "current_unchanged_mask": current_count,
        "next_added_mask": next_count,
        "next_unchanged_mask": next_count,
        "goal_added_mask": goal_count,
    }
    for key, expected in shape_contract.items():
        value = np.asarray(arrays[key]).reshape(-1)
        if value.shape[0] != expected or not np.isin(value, [0, 1]).all():
            raise SurrogateSupervisionError(
                "delta_validation",
                "invalid_mask",
                f"{key}: shape={value.shape}, expected={expected}, binary={np.isin(value, [0, 1]).all()}",
            )
    for changed, unchanged in (
        ("current_removed_mask", "current_unchanged_mask"),
        ("next_added_mask", "next_unchanged_mask"),
    ):
        if not np.all(np.asarray(arrays[changed]) + np.asarray(arrays[unchanged]) == 1):
            raise SurrogateSupervisionError(
                "delta_validation", "non_complementary_masks", f"{changed}/{unchanged}"
            )
    save_change_supervision(output_path, arrays, metrics)
    return dict(metrics)


def _asset_block(row: Mapping[str, Any], role: str) -> Mapping[str, Any]:
    value = row.get(role)
    if not isinstance(value, Mapping):
        raise SurrogateSupervisionError(
            "manifest", "missing_state_block", role
        )
    return value


def build_surrogate_row(
    row: Mapping[str, Any],
    *,
    output_root: Path,
    run_id: str,
    allowed_curve_types: frozenset[str],
    replacement: ProfileCurveReplacementConfig,
    surface_renderer: SurfaceRenderer,
    delta_config: DeltaLabelConfig,
    compiler: StrictProfileCompiler | None = None,
    executor: CADExecutor | None = None,
    freecad_cmd: str = "freecadcmd",
    executor_timeout: int = 180,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one mutually consistent action/state/delta training row."""

    replacement.validate()
    delta_config.validate()
    if row.get("surrogate_supervision") is not None or row.get("original_next") is not None:
        raise SurrogateSupervisionError(
            "manifest", "already_surrogate_row", "refusing to nest surrogate supervision"
        )
    transition_id = str(row.get("transition_id") or row.get("sample_id") or "")
    if not transition_id:
        raise SurrogateSupervisionError(
            "manifest", "missing_transition_id", "transition_id/sample_id is required"
        )
    sample_root = output_root.resolve() / "samples" / _slug(transition_id) / run_id
    sample_root.mkdir(parents=True, exist_ok=True)

    current_block = _asset_block(row, "current")
    goal_block = _asset_block(row, "goal")
    original_next = copy.deepcopy(dict(_asset_block(row, "next")))
    current_step = _require_file(
        current_block.get("step_path"), stage="input_assets", code="missing_current_step"
    )
    current_surface_path = _require_file(
        current_block.get("surface_point_path"),
        stage="input_assets",
        code="missing_current_surface",
    )
    goal_step = _require_file(
        goal_block.get("step_path"), stage="input_assets", code="missing_goal_step"
    )
    goal_surface_path = _require_file(
        goal_block.get("surface_point_path"),
        stage="input_assets",
        code="missing_goal_surface",
    )
    original_next_step = _require_file(
        original_next.get("step_path"),
        stage="input_assets",
        code="missing_original_next_step",
    )
    original_next_surface_path = _require_file(
        original_next.get("surface_point_path"),
        stage="input_assets",
        code="missing_original_next_surface",
    )
    profile_target_path = _require_file(
        row.get("profile_target_path"),
        stage="input_assets",
        code="missing_profile_target",
    )
    original_change_path = _require_file(
        row.get("change_supervision_path"),
        stage="input_assets",
        code="missing_original_change_supervision",
    )
    current = _validate_surface_asset(
        current_surface_path,
        expected_step=current_step,
        expected_sample_id=(
            str(current_block.get("sample_id")) if current_block.get("sample_id") else None
        ),
    )
    goal = _validate_surface_asset(
        goal_surface_path,
        expected_step=goal_step,
        expected_sample_id=(
            str(goal_block.get("sample_id")) if goal_block.get("sample_id") else None
        ),
    )
    # The original next state is retained only as a read-only approximation
    # metric target.  It never supplies geometry to the compiler or renderer.
    _validate_surface_asset(
        original_next_surface_path,
        expected_step=original_next_step,
        expected_sample_id=(
            str(original_next.get("sample_id")) if original_next.get("sample_id") else None
        ),
    )
    asset, curve_counts, replacement_count = validate_profile_asset(
        profile_target_path,
        allowed_curve_types=allowed_curve_types,
        replacement=replacement,
    )
    if str(asset.get("transition_id") or "") != transition_id:
        raise SurrogateSupervisionError(
            "profile_asset",
            "transition_id_mismatch",
            f"row={transition_id!r}, asset={asset.get('transition_id')!r}",
        )
    row_replacement = row.get("profile_curve_replacement")
    if not isinstance(row_replacement, Mapping) or dict(row_replacement) != dict(
        asset["nurbs_replacement"]
    ):
        raise SurrogateSupervisionError(
            "profile_asset",
            "manifest_asset_replacement_audit_mismatch",
            "row.profile_curve_replacement must exactly match asset.nurbs_replacement",
        )
    if row.get("profile_target_schema") != PROFILE_TARGET_SCHEMA:
        raise SurrogateSupervisionError(
            "profile_asset",
            "manifest_profile_schema_mismatch",
            f"expected={PROFILE_TARGET_SCHEMA!r}, got={row.get('profile_target_schema')!r}",
        )
    _validate_profile_representation(
        row.get("profile_representation_contract"),
        row.get("profile_representation_sha256"),
        label="Profile manifest",
    )
    if (
        row.get("profile_representation_contract")
        != asset.get("profile_representation_contract")
        or row.get("profile_representation_sha256")
        != asset.get("profile_representation_sha256")
    ):
        raise SurrogateSupervisionError(
            "profile_representation",
            "manifest_asset_mismatch",
            "manifest and Profile target shared-vertex contracts differ",
        )
    _validate_cad_length_quantization(
        row.get("cad_length_quantization"),
        row.get("cad_length_quantization_sha256"),
        label="Profile manifest CAD length quantization contract",
    )
    if row.get("cad_length_quantization") != asset.get(
        "cad_length_quantization"
    ) or row.get("cad_length_quantization_sha256") != asset.get(
        "cad_length_quantization_sha256"
    ):
        raise SurrogateSupervisionError(
            "cad_quantization",
            "manifest_asset_mismatch",
            "manifest and Profile target CAD length quantization contracts differ",
        )
    cad_action = copy.deepcopy(dict(asset["cad_action_step"]))
    operation = validate_cad_action(cad_action, row)
    action_distance, _ = _extract_parameter(cad_action["extent_one"], "distance")
    try:
        asset_distance = float(asset.get("signed_distance_mm"))
    except (TypeError, ValueError) as exc:
        raise SurrogateSupervisionError(
            "action_contract", "invalid_asset_signed_distance", repr(asset.get("signed_distance_mm"))
        ) from exc
    if not math.isfinite(asset_distance) or action_distance is None or not math.isclose(
        action_distance,
        asset_distance,
        rel_tol=1.0e-9,
        abs_tol=1.0e-9,
    ):
        raise SurrogateSupervisionError(
            "action_contract",
            "signed_distance_mismatch",
            f"cad_action={action_distance!r}, asset={asset_distance!r}",
        )
    if row.get("signed_distance_mm") is not None:
        try:
            row_distance = float(row["signed_distance_mm"])
        except (TypeError, ValueError) as exc:
            raise SurrogateSupervisionError(
                "action_contract", "invalid_manifest_signed_distance", repr(row["signed_distance_mm"])
            ) from exc
        if not math.isfinite(row_distance) or not math.isclose(
            row_distance, asset_distance, rel_tol=1.0e-9, abs_tol=1.0e-9
        ):
            raise SurrogateSupervisionError(
                "action_contract",
                "manifest_signed_distance_mismatch",
                f"row={row_distance!r}, asset={asset_distance!r}",
            )
    try:
        profile_schema = ProfileSchema.from_profile_specs(
            asset["profile_specs"],
            source={
                "transition_id": transition_id,
                "profile_target_path": profile_target_path.as_posix(),
                "surrogate_supervision": True,
            },
        )
        active_compiler = compiler or StrictProfileCompiler(ProfileCompilerConfig(
            allowed_curve_types=tuple(sorted(allowed_curve_types))
        ))
        compiled = active_compiler.compile_action(
            profile_schema,
            cad_action=cad_action,
            action="extrude",
            diagnostics={
                "source": "audited_profile_target",
                "profile_target_path": profile_target_path.as_posix(),
                "geometry_replacement_performed_here": False,
            },
        )
    except SurrogateSupervisionError:
        raise
    except Exception as exc:
        raise SurrogateSupervisionError(
            "profile_compile", "strict_compile_failed", f"{type(exc).__name__}:{exc}"
        ) from exc
    compile_diag = (compiled.diagnostics or {}).get("profile_compilation") or {}
    kernel_quantization_audit = (compiled.diagnostics or {}).get(
        "cad_length_quantization"
    ) or {}
    asset_quantization_audit = asset.get("cad_length_quantization_audit")
    if isinstance(asset_quantization_audit, Mapping):
        if (
            asset_quantization_audit.get("canonical_tick_payload_sha256")
            != kernel_quantization_audit.get("canonical_tick_payload_sha256")
        ):
            raise SurrogateSupervisionError(
                "cad_quantization",
                "profile_target_tick_hash_mismatch",
                "Profile target audit and strict compiler resolved different ticks",
            )
    elif int((kernel_quantization_audit.get("summary") or {}).get(
        "changed_count", -1
    )) != 0:
        # Compatibility for hand-built unit fixtures only.  Production v5
        # targets always carry the authoritative audit generated by the
        # builder; without it, an off-grid value cannot be admitted.
        raise SurrogateSupervisionError(
            "cad_quantization",
            "off_grid_profile_target",
            "v5 Profile target has no tick audit and changed at the strict "
            "compiler boundary; rebuild Profile targets",
        )
    if compile_diag.get("primitive_fallback_used") is not False:
        raise SurrogateSupervisionError(
            "profile_compile", "compiler_fallback_contract_missing", repr(compile_diag)
        )
    if compile_diag.get("polyline_nurbs_fallback_used") is not False:
        raise SurrogateSupervisionError(
            "profile_compile", "compiler_curve_replacement_detected", repr(compile_diag)
        )
    expected_statistics = asset["statistics"]
    for key in (
        "profile_count",
        "loop_count",
        "outer_loop_count",
        "inner_loop_count",
        "curve_count",
    ):
        if key in expected_statistics and int(compile_diag.get(key, -1)) != int(
            expected_statistics[key]
        ):
            raise SurrogateSupervisionError(
                "profile_compile",
                "compiled_statistics_mismatch",
                f"{key}: expected={expected_statistics[key]}, got={compile_diag.get(key)}",
            )

    active_executor = executor or CompiledProfileFreeCADExecutor(
        freecad_cmd=freecad_cmd,
        timeout=executor_timeout,
        allowed_curve_types=allowed_curve_types,
    )
    context = ExecutionContext(
        current_step=current_step,
        # Read-only geometric approximation metric target.  The executor's
        # action/profile inputs remain entirely in ``compiled``.
        goal_step=original_next_step,
        output_root=sample_root / "executor",
        current_point_path=current_surface_path,
        goal_point_path=original_next_surface_path,
        # Do not pass optional fields whose values would only repeat the base
        # executor defaults.  Deployed CAD-VLA-POINTER revisions predate the
        # ``next_step`` and ``length_unit_scale`` dataclass fields, while the
        # current executor defaults them to ``None`` and ``1.0`` respectively.
        # Omitting them therefore preserves identical geometry semantics and
        # keeps this strict real-FreeCAD path compatible with both contracts.
        step_index=int(row.get("step_index") or 0),
        metadata={
            "source": SURROGATE_SUPERVISION_SCHEMA,
            "transition_id": transition_id,
            "original_next_is_read_only_metric_target": True,
            "original_next_is_not_geometry_source": True,
            "final_goal_surface_path": goal_surface_path.as_posix(),
        },
    )
    action_ir = CanonicalActionIR(
        action="extrude",
        dataset="fusion360",
        task="surrogate_next_state",
        enums={
            "operation": operation,
            "extent_type": SUPPORTED_EXTENT_TYPE,
        },
        metadata={"transition_id": transition_id, "gt_action_header": True},
    )
    try:
        execution = active_executor.execute(
            compiled,
            action_ir,
            context,
            candidate_id="surrogate",
        )
    except Exception as exc:
        raise SurrogateSupervisionError(
            "cad_execute", "executor_raised", f"{type(exc).__name__}:{exc}"
        ) from exc
    if not execution.executed or not execution.solid_valid:
        raise SurrogateSupervisionError(
            "cad_execute",
            "execution_failed",
            json.dumps(execution.to_json(), ensure_ascii=False, default=str),
        )
    if execution.metrics.get("profile_fallback_allowed") is not False:
        raise SurrogateSupervisionError(
            "cad_execute",
            "executor_fallback_contract_missing",
            repr(execution.metrics.get("profile_fallback_allowed")),
        )
    if execution.output_step is None or not execution.output_step.is_file():
        raise SurrogateSupervisionError(
            "cad_execute", "output_step_missing", repr(execution.output_step)
        )
    surrogate_step = execution.output_step.resolve()
    surrogate_sample_id = f"{transition_id}::surrogate_next"
    surrogate_surface = sample_root / "state" / "surrogate_next.surface.npz"
    render_provenance = surface_renderer.render(
        surrogate_step,
        surrogate_surface,
        sample_id=surrogate_sample_id,
        work_dir=sample_root / "surface_worker",
    )
    next_state = _validate_surface_asset(
        surrogate_surface,
        expected_step=surrogate_step,
        expected_sample_id=surrogate_sample_id,
    )
    delta_path = sample_root / "delta" / "surrogate_change.npz"
    delta_metrics = _build_delta(
        current=current,
        next_state=next_state,
        goal=goal,
        output_path=delta_path,
        operation=operation,
        config=delta_config,
    )
    state_path = sample_root / "state" / "surrogate_state.json"
    state_payload = {
        "schema": SURROGATE_STATE_SCHEMA,
        "cad_length_quantization": copy.deepcopy(
            CAD_LENGTH_QUANTIZATION_CONTRACT
        ),
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
        "profile_representation_contract": copy.deepcopy(
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        ),
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        "transition_id": transition_id,
        "sample_id": surrogate_sample_id,
        "representation": "surface_point_cloud_encoded_online",
        "step_path": surrogate_step.as_posix(),
        "step_sha256": _sha256(surrogate_step),
        "surface_point_path": surrogate_surface.resolve().as_posix(),
        "surface_point_sha256": _sha256(surrogate_surface),
        "point_count": int(next_state["points"].shape[0]),
        "face_count": int(np.asarray(next_state["face_areas"]).shape[0]),
        "cached_state_latent_path": None,
        "state_flow_endpoint_contract": (
            "FusionFlowMatchingDataset loads next.surface_point_path and the shared "
            "point encoder creates the next-state latent online"
        ),
    }
    _atomic_json(state_path, state_payload)

    original_change = copy.deepcopy(row.get("change_supervision"))
    audit = {
        "schema": SURROGATE_SUPERVISION_SCHEMA,
        "cad_length_quantization": copy.deepcopy(
            CAD_LENGTH_QUANTIZATION_CONTRACT
        ),
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
        "profile_representation_contract": copy.deepcopy(
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        ),
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        # ``ready`` is the formal Dataset admission token.  It is written only
        # after CAD execution, surface rendering, delta generation and all
        # strict gates above have succeeded.
        "status": "ready",
        "transition_id": transition_id,
        "run_id": run_id,
        "profile_target_path": profile_target_path.as_posix(),
        "profile_target_sha256": _sha256(profile_target_path),
        "profile_target_schema": PROFILE_TARGET_SCHEMA,
        "input_current_step_sha256": _sha256(current_step),
        "input_current_surface_sha256": _sha256(current_surface_path),
        "input_goal_step_sha256": _sha256(goal_step),
        "input_goal_surface_sha256": _sha256(goal_surface_path),
        "original_next_step_sha256": _sha256(original_next_step),
        "original_next_surface_sha256": _sha256(original_next_surface_path),
        "original_change_supervision_path": original_change_path.as_posix(),
        "original_change_supervision_sha256": _sha256(original_change_path),
        "configured_allowed_curve_types": sorted(allowed_curve_types),
        "compiled_curve_type_counts": curve_counts,
        "nurbs_replacement": copy.deepcopy(asset["nurbs_replacement"]),
        "replacement_count": replacement_count,
        "geometry_replacement_performed_here": False,
        "primitive_fallback_used": False,
        "gt_geometry_fallback_used": False,
        "original_next_used_for_geometry_generation": False,
        "original_next_used_as_executor_metric_target": True,
        "original_next_used_as_fallback": False,
        "compiler_diagnostics": copy.deepcopy(compiled.diagnostics),
        "execution": _json_safe(execution.to_json()),
        "surface_render": render_provenance,
        "state_descriptor_path": state_path.resolve().as_posix(),
        "state_descriptor_sha256": _sha256(state_path),
        "surrogate_step_path": surrogate_step.as_posix(),
        "surrogate_step_sha256": _sha256(surrogate_step),
        "surrogate_surface_path": surrogate_surface.resolve().as_posix(),
        "surrogate_surface_sha256": _sha256(surrogate_surface),
        "surrogate_delta_path": delta_path.resolve().as_posix(),
        "surrogate_delta_sha256": _sha256(delta_path),
        "delta_metrics": delta_metrics,
        "delta_parameters": asdict(delta_config),
    }
    report_path = sample_root / "report.json"
    audit["report_path"] = report_path.resolve().as_posix()
    _atomic_json(report_path, audit)

    output = copy.deepcopy(dict(row))
    output["original_next"] = original_next
    output["original_change_supervision_path"] = original_change_path.as_posix()
    if original_change is not None:
        output["original_change_supervision"] = original_change
    # Build a new state block instead of mutating a copy of ``original_next``.
    # In particular, an original OBJ/mesh path would point at different
    # geometry and must never survive under the surrogate ``next`` role.
    output["next"] = {
        "sample_id": surrogate_sample_id,
        "step_path": surrogate_step.as_posix(),
        "obj_path": None,
        "surface_point_path": surrogate_surface.resolve().as_posix(),
        "timeline": original_next.get("timeline"),
        "sequence_index": original_next.get("sequence_index"),
        "source_original_sample_id": original_next.get("sample_id"),
    }
    output["change_supervision_path"] = delta_path.resolve().as_posix()
    output["change_supervision"] = {
        "schema": POINT_DELTA_SCHEMA,
        **delta_metrics,
        "status": "ok",
        "source": SURROGATE_SUPERVISION_SCHEMA,
    }
    output["surrogate_supervision"] = audit
    return output, audit


def run_manifest(
    *,
    manifest: Path,
    output_root: Path,
    output_manifest: Path,
    allowed_curve_types: frozenset[str],
    replacement: ProfileCurveReplacementConfig,
    surface_renderer: SurfaceRenderer,
    delta_config: DeltaLabelConfig,
    compiler: StrictProfileCompiler | None = None,
    executor: CADExecutor | None = None,
    freecad_cmd: str = "freecadcmd",
    executor_timeout: int = 180,
    limit: int = 0,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Process a manifest while retaining structured evidence for every failure."""

    manifest = manifest.resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    replacement.validate()
    delta_config.validate()
    active_run_id = run_id or f"run_{time.time_ns()}_{os.getpid()}"
    output_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    seen = 0
    for row_index, row in enumerate(_iter_jsonl(manifest)):
        if limit > 0 and seen >= limit:
            break
        seen += 1
        transition_id = str(
            row.get("transition_id") or row.get("sample_id") or f"row_{row_index}"
        )
        try:
            output_row, _ = build_surrogate_row(
                row,
                output_root=output_root,
                run_id=active_run_id,
                allowed_curve_types=allowed_curve_types,
                replacement=replacement,
                surface_renderer=surface_renderer,
                delta_config=delta_config,
                compiler=compiler,
                executor=executor,
                freecad_cmd=freecad_cmd,
                executor_timeout=executor_timeout,
            )
            output_rows.append(output_row)
        except Exception as exc:
            if isinstance(exc, SurrogateSupervisionError):
                error = exc.to_json()
            else:
                error = {
                    "stage": "internal",
                    "code": "unexpected_exception",
                    "detail": f"{type(exc).__name__}:{exc}",
                }
            failure = {
                "schema": SURROGATE_SUPERVISION_SCHEMA,
                "cad_length_quantization": copy.deepcopy(
                    CAD_LENGTH_QUANTIZATION_CONTRACT
                ),
                "cad_length_quantization_sha256": (
                    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
                ),
                "profile_representation_contract": copy.deepcopy(
                    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
                ),
                "profile_representation_sha256": (
                    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
                ),
                "status": "failed",
                "row_index": row_index,
                "transition_id": transition_id,
                "run_id": active_run_id,
                "profile_target_path": row.get("profile_target_path"),
                "error": error,
                "traceback_tail": traceback.format_exc()[-4000:],
                "primitive_fallback_used": False,
                "gt_geometry_fallback_used": False,
            }
            failure_path = (
                output_root / "samples" / _slug(transition_id) / active_run_id / "report.json"
            )
            failure["report_path"] = failure_path.resolve().as_posix()
            _atomic_json(failure_path, failure)
            failures.append(failure)

    # Formal builds are transactional at the manifest boundary.  Successful
    # sample artifacts remain available for diagnosis/retry, but no partially
    # valid training manifest is published unless sample dropping was an
    # explicit, validated policy choice.
    emitted_rows = (
        output_rows if (not failures or replacement.allow_sample_drop) else []
    )
    _atomic_jsonl(output_manifest.resolve(), emitted_rows)
    failure_manifest = output_root / f"{active_run_id}.failures.jsonl"
    _atomic_jsonl(failure_manifest, failures)
    summary = {
        "schema": SURROGATE_BUILD_SUMMARY_SCHEMA,
        "cad_length_quantization": copy.deepcopy(
            CAD_LENGTH_QUANTIZATION_CONTRACT
        ),
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
        "profile_representation_contract": copy.deepcopy(
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        ),
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        "run_id": active_run_id,
        "source_manifest": manifest.as_posix(),
        "output_manifest": output_manifest.resolve().as_posix(),
        "failure_manifest": failure_manifest.resolve().as_posix(),
        "input_rows": seen,
        "successful_rows_built": len(output_rows),
        "output_rows": len(emitted_rows),
        "failed_rows": len(failures),
        "allow_sample_drop": replacement.allow_sample_drop,
        "profile_target_schema": PROFILE_TARGET_SCHEMA,
        "allowed_curve_types": sorted(allowed_curve_types),
        "profile_curve_replacement": replacement.to_dict(),
        "delta_parameters": asdict(delta_config),
        "training_manifest_committed": not failures or replacement.allow_sample_drop,
        "status": (
            "ok"
            if not failures
            else "partial"
            if replacement.allow_sample_drop
            else "failed"
        ),
    }
    summary_path = output_root / f"{active_run_id}.summary.json"
    summary["summary_path"] = summary_path.resolve().as_posix()
    _atomic_json(summary_path, summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument(
        "--freecad-cmd", type=str, default=os.environ.get("FREECAD_CMD", "freecadcmd")
    )
    parser.add_argument("--num-points", type=int, default=16384)
    parser.add_argument("--deflection", type=float, default=0.1)
    parser.add_argument("--min-points-per-face", type=int, default=24)
    parser.add_argument("--surface-seed", type=int, default=20260802)
    parser.add_argument("--surface-timeout", type=int, default=0)
    parser.add_argument("--executor-timeout", type=int, default=180)
    parser.add_argument("--spacing-multiplier", type=float, default=1.75)
    parser.add_argument("--relative-distance-floor", type=float, default=2.5e-4)
    parser.add_argument("--normal-angle-degrees", type=float, default=35.0)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = args.config.resolve()
    config = load_config(config_path)
    allowed_curve_types = configured_profile_curve_types(config)
    replacement = configured_curve_replacement(config)
    surface_config = SurfaceSamplingConfig(
        num_points=int(args.num_points),
        deflection=float(args.deflection),
        min_points_per_face=int(args.min_points_per_face),
        seed=int(args.surface_seed),
        timeout=int(args.surface_timeout),
    )
    delta_config = DeltaLabelConfig(
        spacing_multiplier=float(args.spacing_multiplier),
        relative_distance_floor=float(args.relative_distance_floor),
        normal_angle_degrees=float(args.normal_angle_degrees),
    )
    surface_config.validate()
    delta_config.validate()
    output_root = args.output_root.resolve()
    output_manifest = (
        args.output_manifest.resolve()
        if args.output_manifest is not None
        else output_root / "surrogate_manifest.jsonl"
    )
    renderer = FreeCADSurfaceRenderer(
        freecad_cmd=args.freecad_cmd,
        config=surface_config,
    )
    summary = run_manifest(
        manifest=args.manifest,
        output_root=output_root,
        output_manifest=output_manifest,
        allowed_curve_types=allowed_curve_types,
        replacement=replacement,
        surface_renderer=renderer,
        delta_config=delta_config,
        freecad_cmd=args.freecad_cmd,
        executor_timeout=int(args.executor_timeout),
        limit=int(args.limit),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["failed_rows"] and not replacement.allow_sample_drop:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SURROGATE_BUILD_SUMMARY_SCHEMA",
    "SURROGATE_STATE_SCHEMA",
    "SURROGATE_SUPERVISION_SCHEMA",
    "DeltaLabelConfig",
    "FreeCADSurfaceRenderer",
    "SurfaceSamplingConfig",
    "SurrogateSupervisionError",
    "build_surrogate_row",
    "run_manifest",
    "validate_cad_action",
    "validate_profile_asset",
]
