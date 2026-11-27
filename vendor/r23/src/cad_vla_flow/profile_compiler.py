"""Strict deterministic compiler for model-generated CAD profiles.

The profile flow predicts a :class:`~cad_vla_flow.profile_schema.ProfileSchema`
in support-plane ``(u, v)`` coordinates.  This module is the only production
path from that prediction to ``CompiledCADAction.profile_specs``.  Independent
kernel-facing lengths are first projected onto the formal 0.001 mm integer-tick
grid in local support-plane coordinates, then validated before lifting to 3D.
It never repairs an open loop, invents a primitive, clips topology, or replaces
a NURBS curve with line segments.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from cad_foundation.vla.compiler import CompiledCADAction

from cad_vla_flow.curve_contract import (
    ALL_PROFILE_CURVE_TYPES,
    normalize_profile_curve_types,
)
from cad_vla_flow.cad_quantization import (
    CADQuantizationError,
    TICKS_PER_MM,
    build_quantization_audit,
    quantize_mm,
    quantize_mm_with_audit,
    ticks_to_mm,
    canonical_sha256,
)
from cad_vla_flow.profile_geometry_contract import (
    PROFILE_GEOMETRY_FSQ_CONFIG_SHA256,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_ID,
    ArcCurveUV,
    CircleCurveUV,
    LineCurveUV,
    NurbsCurveUV,
    ProfileLoop,
    ProfileSchema,
    ProfileSchemaError,
    ProfileSpec,
)


PROFILE_COMPILER_ID = "cad_vla_flow.profile_compiler.v3"
PROFILE_GEOMETRY_FSQ_PROVENANCE_SCHEMA = (
    "cad_vla_flow.profile_geometry_fsq_provenance.v1"
)
EXECUTOR_CURVE_TYPES = frozenset(
    {"Line3D", "Circle3D", "Arc3D", "NurbsCurve3D"}
)


class ProfileCompilationError(ValueError):
    """A profile cannot satisfy the strict quantized CAD-kernel contract."""

    def __init__(self, code: str, path: str, detail: str) -> None:
        self.code = str(code)
        self.path = str(path)
        self.detail = str(detail)
        super().__init__(f"{self.code} at {self.path}: {self.detail}")


def _validate_profile_geometry_fsq_provenance(
    value: Mapping[str, Any],
    *,
    expected_contract_sha256: str,
) -> dict[str, Any]:
    """Validate the model-to-compiler binding without accepting raw geometry."""

    required = {
        "schema",
        "contract_sha256",
        "topology_payload_sha256",
        "code_payload_sha256",
        "decoded_profile_payload_sha256",
        "active_code_count",
        "reencode_codes_match",
        "raw_absolute_geometry_fallback_used",
    }
    if set(value) != required:
        raise ProfileCompilationError(
            "invalid_profile_geometry_fsq_provenance",
            "profile_geometry_fsq_provenance",
            f"required keys={sorted(required)}, got={sorted(value)}",
        )
    result = _json_round_trip(dict(value), path="profile_geometry_fsq_provenance")
    if result["schema"] != PROFILE_GEOMETRY_FSQ_PROVENANCE_SCHEMA:
        _fail(
            "invalid_profile_geometry_fsq_provenance",
            "profile_geometry_fsq_provenance.schema",
            repr(result["schema"]),
        )
    if result["contract_sha256"] != expected_contract_sha256:
        _fail(
            "profile_geometry_fsq_contract_mismatch",
            "profile_geometry_fsq_provenance.contract_sha256",
            repr(result["contract_sha256"]),
        )
    for name in (
        "topology_payload_sha256",
        "code_payload_sha256",
        "decoded_profile_payload_sha256",
    ):
        digest = result[name]
        if not isinstance(digest, str) or len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            _fail(
                "invalid_profile_geometry_fsq_provenance",
                f"profile_geometry_fsq_provenance.{name}",
                "expected lowercase SHA-256",
            )
    count = result["active_code_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        _fail(
            "invalid_profile_geometry_fsq_provenance",
            "profile_geometry_fsq_provenance.active_code_count",
            repr(count),
        )
    if result["reencode_codes_match"] is not True:
        _fail(
            "profile_geometry_fsq_reencode_mismatch",
            "profile_geometry_fsq_provenance.reencode_codes_match",
            repr(result["reencode_codes_match"]),
        )
    if result["raw_absolute_geometry_fallback_used"] is not False:
        _fail(
            "profile_geometry_raw_fallback_forbidden",
            "profile_geometry_fsq_provenance.raw_absolute_geometry_fallback_used",
            repr(result["raw_absolute_geometry_fallback_used"]),
        )
    return result


@dataclass(frozen=True)
class ProfileCompilerConfig:
    """Numerical tolerances for strict, scale-aware validation."""

    closure_tolerance: float = 1.0e-5
    radius_tolerance: float = 1.0e-5
    knot_tolerance: float = 1.0e-12
    max_nurbs_degree: int = 25
    require_single_outer_loop: bool = True
    allowed_curve_types: tuple[str, ...] = tuple(sorted(ALL_PROFILE_CURVE_TYPES))
    profile_geometry_fsq_contract_sha256: str = (
        PROFILE_GEOMETRY_FSQ_CONFIG_SHA256
    )

    def validate(self) -> None:
        for name, value in (
            ("closure_tolerance", self.closure_tolerance),
            ("radius_tolerance", self.radius_tolerance),
            ("knot_tolerance", self.knot_tolerance),
        ):
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.max_nurbs_degree, bool) or self.max_nurbs_degree < 1:
            raise ValueError("max_nurbs_degree must be a positive integer")
        normalize_profile_curve_types(self.allowed_curve_types)
        digest = self.profile_geometry_fsq_contract_sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(
                "profile_geometry_fsq_contract_sha256 must be lowercase SHA-256"
            )


@dataclass(frozen=True)
class ProfileCompilationDiagnostics:
    profile_count: int
    loop_count: int
    outer_loop_count: int
    inner_loop_count: int
    curve_count: int
    curve_type_counts: dict[str, int]
    cad_length_quantization: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        summary = self.cad_length_quantization.get("summary") or {}
        return {
            "compiler": PROFILE_COMPILER_ID,
            "profile_count": self.profile_count,
            "loop_count": self.loop_count,
            "outer_loop_count": self.outer_loop_count,
            "inner_loop_count": self.inner_loop_count,
            "curve_count": self.curve_count,
            "curve_type_counts": dict(self.curve_type_counts),
            "lossless_profile_compile": int(summary.get("changed_count", -1)) == 0,
            "lossless_topology_compile": True,
            "primitive_fallback_used": False,
            "polyline_nurbs_fallback_used": False,
            "profile_normal_contract": "support_plane.normal",
            "signed_distance_contract": "distance_along_support_plane_normal",
            "arc_metric_authority": (
                "quantized_start_mid_end_ticks; center_radius_derived"
            ),
            "cad_length_quantization": copy.deepcopy(
                self.cad_length_quantization
            ),
        }


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _scale(*points: Sequence[float]) -> float:
    return max(
        1.0,
        *(abs(float(value)) for point in points for value in point),
    )


def _fail(code: str, path: str, detail: str) -> None:
    raise ProfileCompilationError(code, path, detail)


def _validate_arc(curve: ArcCurveUV, path: str, config: ProfileCompilerConfig) -> None:
    radius = float(curve.radius)
    scale = max(1.0, radius, _scale(curve.start_uv, curve.end_uv, curve.center_uv))
    tolerance = config.radius_tolerance * scale
    for name, point in (("start_uv", curve.start_uv), ("end_uv", curve.end_uv)):
        measured = _distance(point, curve.center_uv)
        if abs(measured - radius) > tolerance:
            _fail(
                "arc_radius_mismatch",
                f"{path}.{name}",
                f"distance to center is {measured:.9g}, expected {radius:.9g}",
            )

    if curve.mid_uv is not None:
        measured = _distance(curve.mid_uv, curve.center_uv)
        if abs(measured - radius) > tolerance:
            _fail(
                "arc_radius_mismatch",
                f"{path}.mid_uv",
                f"distance to center is {measured:.9g}, expected {radius:.9g}",
            )
        # Three collinear points cannot uniquely determine an OCC circular arc.
        ax = float(curve.mid_uv[0]) - float(curve.start_uv[0])
        ay = float(curve.mid_uv[1]) - float(curve.start_uv[1])
        bx = float(curve.end_uv[0]) - float(curve.start_uv[0])
        by = float(curve.end_uv[1]) - float(curve.start_uv[1])
        twice_area = abs(ax * by - ay * bx)
        if twice_area <= config.radius_tolerance * scale * scale:
            _fail(
                "degenerate_arc",
                path,
                "start, midpoint and end are collinear",
            )
        return

    # The base executor can derive a midpoint from angular data, but deriving
    # one from just start/end would silently choose between the minor and major
    # arc.  Require the full orientation contract instead.
    angular = (
        curve.start_angle is not None
        and curve.end_angle is not None
        and curve.reference_uv is not None
    )
    if not angular:
        _fail(
            "ambiguous_arc_orientation",
            path,
            "mid_uv or (start_angle, end_angle, reference_uv) is required",
        )
    reference_length = math.hypot(*curve.reference_uv)
    reference = (
        float(curve.reference_uv[0]) / reference_length,
        float(curve.reference_uv[1]) / reference_length,
    )
    tangent = (
        -float(curve.normal_sign) * reference[1],
        float(curve.normal_sign) * reference[0],
    )
    for name, angle, point in (
        ("start_angle", float(curve.start_angle), curve.start_uv),
        ("end_angle", float(curve.end_angle), curve.end_uv),
    ):
        expected = (
            float(curve.center_uv[0])
            + radius * (math.cos(angle) * reference[0] + math.sin(angle) * tangent[0]),
            float(curve.center_uv[1])
            + radius * (math.cos(angle) * reference[1] + math.sin(angle) * tangent[1]),
        )
        mismatch = _distance(expected, point)
        if mismatch > tolerance:
            _fail(
                "arc_angle_endpoint_mismatch",
                f"{path}.{name}",
                f"angular endpoint differs by {mismatch:.9g}, tolerance={tolerance:.9g}",
            )


def _arc_mid_uv(curve: ArcCurveUV) -> tuple[float, float]:
    """Return the explicit or fully determined arc midpoint in local UV."""

    if curve.mid_uv is not None:
        return (float(curve.mid_uv[0]), float(curve.mid_uv[1]))
    # _validate_arc has already proved that all angular fields are present and
    # consistent with the endpoints.
    reference_length = math.hypot(*curve.reference_uv)  # type: ignore[arg-type]
    reference = (
        float(curve.reference_uv[0]) / reference_length,  # type: ignore[index]
        float(curve.reference_uv[1]) / reference_length,  # type: ignore[index]
    )
    tangent = (
        -float(curve.normal_sign) * reference[1],
        float(curve.normal_sign) * reference[0],
    )
    midpoint_angle = 0.5 * (float(curve.start_angle) + float(curve.end_angle))
    return (
        float(curve.center_uv[0])
        + float(curve.radius)
        * (math.cos(midpoint_angle) * reference[0] + math.sin(midpoint_angle) * tangent[0]),
        float(curve.center_uv[1])
        + float(curve.radius)
        * (math.cos(midpoint_angle) * reference[1] + math.sin(midpoint_angle) * tangent[1]),
    )


def _knot_groups(
    knots: Sequence[float],
    *,
    tolerance: float,
    path: str,
) -> tuple[list[float], list[int]]:
    unique: list[float] = []
    multiplicities: list[int] = []
    previous = -math.inf
    for index, value in enumerate(knots):
        knot = float(value)
        if not math.isfinite(knot):
            _fail("non_finite_knot", f"{path}[{index}]", repr(value))
        if knot < previous - tolerance:
            _fail("decreasing_knot_vector", f"{path}[{index}]", f"{knot} < {previous}")
        if unique and abs(knot - unique[-1]) <= tolerance:
            multiplicities[-1] += 1
        else:
            unique.append(knot)
            multiplicities.append(1)
        previous = knot
    if len(unique) < 2:
        _fail("degenerate_knot_vector", path, "at least two distinct knots are required")
    return unique, multiplicities


def _validate_nurbs(
    curve: NurbsCurveUV,
    path: str,
    config: ProfileCompilerConfig,
) -> None:
    degree = int(curve.degree)
    pole_count = len(curve.control_points_uv)
    if degree > config.max_nurbs_degree:
        _fail(
            "nurbs_degree_exceeds_kernel_limit",
            f"{path}.degree",
            f"{degree} > {config.max_nurbs_degree}",
        )
    _unique, multiplicities = _knot_groups(
        curve.knots,
        tolerance=config.knot_tolerance,
        path=f"{path}.knots",
    )
    for index, multiplicity in enumerate(multiplicities):
        limit = degree
        if not curve.periodic and index in {0, len(multiplicities) - 1}:
            limit = degree + 1
        if multiplicity < 1 or multiplicity > limit:
            _fail(
                "invalid_knot_multiplicity",
                f"{path}.knots",
                f"multiplicity {multiplicity} at unique knot {index} exceeds {limit}",
            )

    multiplicity_sum = sum(multiplicities)
    if curve.periodic:
        if multiplicities[0] != multiplicities[-1]:
            _fail(
                "periodic_endpoint_multiplicity_mismatch",
                f"{path}.knots",
                f"first={multiplicities[0]}, last={multiplicities[-1]}",
            )
        # OCCT Geom_BSplineCurve: for periodic curves the pole count equals
        # Sum(Mults) excluding either the first or the last multiplicity.
        expected_poles = multiplicity_sum - multiplicities[-1]
    else:
        # OCCT Geom_BSplineCurve: NbPoles = Sum(Mults) - Degree - 1.
        expected_poles = multiplicity_sum - degree - 1
    if pole_count != expected_poles:
        _fail(
            "nurbs_pole_knot_mismatch",
            path,
            f"poles={pole_count}, kernel contract requires {expected_poles}",
        )

    if curve.rational and len(curve.weights) != pole_count:
        _fail(
            "rational_weight_count_mismatch",
            f"{path}.weights",
            f"weights={len(curve.weights)}, poles={pole_count}",
        )
    if not curve.rational and curve.weights and any(
        abs(float(weight) - 1.0) > config.radius_tolerance for weight in curve.weights
    ):
        _fail(
            "non_rational_non_unit_weights",
            f"{path}.weights",
            "non-unit weights require rational=true",
        )
    for index, weight in enumerate(curve.weights):
        if not math.isfinite(float(weight)) or float(weight) <= 0.0:
            _fail(
                "invalid_nurbs_weight",
                f"{path}.weights[{index}]",
                "weights must be finite and positive",
            )


def _homogeneous_point(point: Sequence[float], weight: float) -> tuple[float, float, float]:
    return (float(point[0]) * weight, float(point[1]) * weight, weight)


def _de_boor_endpoint(curve: NurbsCurveUV, *, end: bool) -> tuple[float, float]:
    """Evaluate a non-periodic NURBS endpoint without geometric approximation."""

    degree = int(curve.degree)
    poles = curve.control_points_uv
    knots = tuple(float(value) for value in curve.knots)
    n = len(poles) - 1
    parameter = knots[n + 1] if end else knots[degree]
    span = n if end else degree
    weights = (
        tuple(float(value) for value in curve.weights)
        if curve.weights
        else (1.0,) * len(poles)
    )
    values = [
        list(_homogeneous_point(poles[span - degree + index], weights[span - degree + index]))
        for index in range(degree + 1)
    ]
    for level in range(1, degree + 1):
        for index in range(degree, level - 1, -1):
            pole_index = span - degree + index
            denominator = knots[pole_index + degree - level + 1] - knots[pole_index]
            alpha = 0.0 if abs(denominator) <= 1.0e-15 else (
                (parameter - knots[pole_index]) / denominator
            )
            values[index] = [
                (1.0 - alpha) * values[index - 1][component]
                + alpha * values[index][component]
                for component in range(3)
            ]
    xw, yw, weight = values[degree]
    if abs(weight) <= 1.0e-15:
        _fail("zero_homogeneous_weight", "nurbs.endpoint", "evaluation weight is zero")
    return (xw / weight, yw / weight)


def _curve_endpoints(
    curve: LineCurveUV | ArcCurveUV | NurbsCurveUV,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if isinstance(curve, (LineCurveUV, ArcCurveUV)):
        return curve.start_uv, curve.end_uv
    if curve.periodic:
        raise AssertionError("periodic NURBS has no sequence endpoint")
    return _de_boor_endpoint(curve, end=False), _de_boor_endpoint(curve, end=True)


def _validate_loop(loop: ProfileLoop, path: str, config: ProfileCompilerConfig) -> None:
    if not loop.curves:
        _fail("empty_loop", path, "a loop must contain at least one curve")
    for index, curve in enumerate(loop.curves):
        curve_path = f"{path}.curves[{index}]"
        if isinstance(curve, ArcCurveUV):
            _validate_arc(curve, curve_path, config)
        elif isinstance(curve, NurbsCurveUV):
            _validate_nurbs(curve, curve_path, config)

    if len(loop.curves) == 1:
        curve = loop.curves[0]
        if isinstance(curve, CircleCurveUV):
            return
        if isinstance(curve, NurbsCurveUV) and curve.periodic:
            return
        if isinstance(curve, (LineCurveUV, ArcCurveUV, NurbsCurveUV)):
            start, end = _curve_endpoints(curve)
            tolerance = config.closure_tolerance * _scale(start, end)
            gap = _distance(start, end)
            if gap <= tolerance:
                return
            _fail("open_loop", path, f"closure gap={gap:.9g}, tolerance={tolerance:.9g}")
        _fail("unsupported_curve_type", f"{path}.curves[0]", type(curve).__name__)

    endpoints: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for index, curve in enumerate(loop.curves):
        if isinstance(curve, CircleCurveUV) or (
            isinstance(curve, NurbsCurveUV) and curve.periodic
        ):
            _fail(
                "closed_curve_mixed_in_sequence",
                f"{path}.curves[{index}]",
                "a closed Circle/periodic NURBS must be the loop's only curve",
            )
        if not isinstance(curve, (LineCurveUV, ArcCurveUV, NurbsCurveUV)):
            _fail("unsupported_curve_type", f"{path}.curves[{index}]", type(curve).__name__)
        endpoints.append(_curve_endpoints(curve))

    for index, (_start, end) in enumerate(endpoints):
        next_start = endpoints[(index + 1) % len(endpoints)][0]
        tolerance = config.closure_tolerance * _scale(end, next_start)
        gap = _distance(end, next_start)
        if gap > tolerance:
            _fail(
                "loop_continuity_gap",
                f"{path}.curves[{index}]",
                f"gap to next curve={gap:.9g}, tolerance={tolerance:.9g}",
            )


def _coerce_schema(value: ProfileSchema | Mapping[str, Any]) -> ProfileSchema:
    if isinstance(value, ProfileSchema):
        return value
    if isinstance(value, Mapping):
        try:
            return ProfileSchema.from_dict(value)
        except ProfileSchemaError as exc:
            raise ProfileCompilationError("invalid_profile_schema", "profile_schema", str(exc)) from exc
    raise TypeError(f"profile schema must be ProfileSchema or mapping, got {type(value).__name__}")


def _json_round_trip(value: Any, *, path: str) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ProfileCompilationError(
            "non_json_executor_payload", path, str(exc)
        ) from exc


def _quantized_length(
    value: object,
    *,
    path: str,
    semantic: str,
    frame: str,
    fields: list[dict[str, object]],
) -> float:
    """Quantize one independent CAD length and retain its exact audit."""

    try:
        ticks, field = quantize_mm_with_audit(
            value,
            path=path,
            semantic=semantic,
            frame=frame,
        )
    except CADQuantizationError as exc:
        _fail("cad_length_quantization_failed", path, str(exc))
    fields.append(field)
    return ticks_to_mm(ticks)


def _quantized_uv(
    point: Sequence[float],
    *,
    path: str,
    semantic: str,
    fields: list[dict[str, object]],
) -> tuple[float, float]:
    return (
        _quantized_length(
            point[0],
            path=f"{path}[0]",
            semantic=f"{semantic}_u",
            frame="support_uv",
            fields=fields,
        ),
        _quantized_length(
            point[1],
            path=f"{path}[1]",
            semantic=f"{semantic}_v",
            frame="support_uv",
            fields=fields,
        ),
    )


def _circumcircle_from_grid_points(
    start: Sequence[float],
    middle: Sequence[float],
    end: Sequence[float],
    *,
    path: str,
) -> tuple[tuple[float, float], float]:
    """Derive Arc diagnostics from its three authoritative execution points.

    OpenCascade constructs ``Arc3D`` from start/mid/end.  Center and radius
    are redundant in that execution contract, so they must be derived after
    the three points are quantized rather than independently rounded.
    Integer tick arithmetic makes the collinearity decision exact.
    """

    try:
        ax, ay = (quantize_mm(start[0]), quantize_mm(start[1]))
        bx, by = (quantize_mm(middle[0]), quantize_mm(middle[1]))
        cx, cy = (quantize_mm(end[0]), quantize_mm(end[1]))
    except CADQuantizationError as exc:  # pragma: no cover - caller already quantized
        _fail("cad_length_quantization_failed", path, str(exc))
    denominator = 2 * (
        ax * (by - cy) + bx * (cy - ay) + cx * (ay - by)
    )
    if denominator == 0:
        _fail(
            "arc_collapsed_on_cad_grid",
            path,
            "quantized start, midpoint and end are collinear",
        )
    a_norm = ax * ax + ay * ay
    b_norm = bx * bx + by * by
    c_norm = cx * cx + cy * cy
    center_u_ticks = (
        a_norm * (by - cy)
        + b_norm * (cy - ay)
        + c_norm * (ay - by)
    ) / denominator
    center_v_ticks = (
        a_norm * (cx - bx)
        + b_norm * (ax - cx)
        + c_norm * (bx - ax)
    ) / denominator
    center = (
        center_u_ticks / float(TICKS_PER_MM),
        center_v_ticks / float(TICKS_PER_MM),
    )
    radius = math.hypot(
        (float(ax) - center_u_ticks) / float(TICKS_PER_MM),
        (float(ay) - center_v_ticks) / float(TICKS_PER_MM),
    )
    if not math.isfinite(radius) or radius <= 0.0:
        _fail("arc_collapsed_on_cad_grid", path, "derived radius is not positive")
    return center, radius


def quantize_profile_schema(
    schema: ProfileSchema | Mapping[str, Any],
) -> tuple[ProfileSchema, list[dict[str, object]]]:
    """Return a non-mutating Profile copy on the formal local-UV CAD grid.

    Only independent metric variables are quantized.  Support-plane origins
    and axes remain exact.  An Arc is executed by start/mid/end in the server
    renderer, so center/radius are recomputed from those three grid points.
    """

    value = _coerce_schema(schema)
    fields: list[dict[str, object]] = []
    profiles: list[ProfileSpec] = []
    for profile_index, profile in enumerate(value.profiles):
        loops: list[ProfileLoop] = []
        for loop_index, loop in enumerate(profile.loops):
            curves: list[
                LineCurveUV | CircleCurveUV | ArcCurveUV | NurbsCurveUV
            ] = []
            for curve_index, curve in enumerate(loop.curves):
                base = (
                    f"profile_schema.profiles[{profile_index}].loops[{loop_index}]"
                    f".curves[{curve_index}]"
                )
                if isinstance(curve, LineCurveUV):
                    curves.append(replace(
                        curve,
                        start_uv=_quantized_uv(
                            curve.start_uv,
                            path=f"{base}.start_uv",
                            semantic="line_start",
                            fields=fields,
                        ),
                        end_uv=_quantized_uv(
                            curve.end_uv,
                            path=f"{base}.end_uv",
                            semantic="line_end",
                            fields=fields,
                        ),
                    ))
                elif isinstance(curve, CircleCurveUV):
                    curves.append(replace(
                        curve,
                        center_uv=_quantized_uv(
                            curve.center_uv,
                            path=f"{base}.center_uv",
                            semantic="circle_center",
                            fields=fields,
                        ),
                        radius=_quantized_length(
                            curve.radius,
                            path=f"{base}.radius",
                            semantic="circle_radius",
                            frame="support_uv",
                            fields=fields,
                        ),
                    ))
                elif isinstance(curve, ArcCurveUV):
                    # Validate/materialise the raw orientation before any
                    # metric value is changed.  The resulting explicit middle
                    # point is the same authority used by Part.Arc.
                    raw_middle = _arc_mid_uv(curve)
                    start = _quantized_uv(
                        curve.start_uv,
                        path=f"{base}.start_uv",
                        semantic="arc_start",
                        fields=fields,
                    )
                    middle = _quantized_uv(
                        raw_middle,
                        path=f"{base}.mid_uv",
                        semantic="arc_execution_midpoint",
                        fields=fields,
                    )
                    end = _quantized_uv(
                        curve.end_uv,
                        path=f"{base}.end_uv",
                        semantic="arc_end",
                        fields=fields,
                    )
                    center, radius = _circumcircle_from_grid_points(
                        start, middle, end, path=base
                    )
                    curves.append(replace(
                        curve,
                        start_uv=start,
                        end_uv=end,
                        mid_uv=middle,
                        center_uv=center,
                        radius=radius,
                    ))
                elif isinstance(curve, NurbsCurveUV):
                    curves.append(replace(
                        curve,
                        control_points_uv=tuple(
                            _quantized_uv(
                                point,
                                path=f"{base}.control_points_uv[{point_index}]",
                                semantic="nurbs_control_point",
                                fields=fields,
                            )
                            for point_index, point in enumerate(
                                curve.control_points_uv
                            )
                        ),
                    ))
                else:  # pragma: no cover - protected by ProfileSchema
                    _fail("unsupported_curve_type", base, type(curve).__name__)
            loops.append(replace(loop, curves=tuple(curves)))
        # The pointer/support plane is intentionally preserved byte-for-byte.
        profiles.append(replace(profile, loops=tuple(loops)))
    return replace(value, profiles=tuple(profiles)), fields


def _quantize_cad_action(
    cad_action: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    result = copy.deepcopy(dict(cad_action))
    fields: list[dict[str, object]] = []
    for extent_name, parameter_name, semantic in (
        ("extent_one", "distance", "primary_extrusion_distance"),
        ("extent_two", "distance", "secondary_extrusion_distance"),
        ("start_extent", "offset", "profile_start_offset"),
    ):
        extent = result.get(extent_name)
        if extent is None:
            continue
        if not isinstance(extent, dict):
            _fail(
                "invalid_cad_length_container",
                f"cad_action.{extent_name}",
                f"expected object or null, got {type(extent).__name__}",
            )
        if parameter_name not in extent or extent.get(parameter_name) is None:
            continue
        parameter = extent.get(parameter_name)
        if not isinstance(parameter, dict) or parameter.get("value") is None:
            _fail(
                "invalid_cad_length_parameter",
                f"cad_action.{extent_name}.{parameter_name}",
                "expected an object containing a non-null value",
            )
        parameter["value"] = _quantized_length(
            parameter["value"],
            path=f"cad_action.{extent_name}.{parameter_name}.value",
            semantic=semantic,
            frame="support_normal",
            fields=fields,
        )
        parameter["unit"] = "mm"
    return result, fields


def _grid_endpoint_ticks(
    point: Sequence[float],
    *,
    path: str,
) -> tuple[int, int]:
    ticks: list[int] = []
    for axis, value in enumerate(point):
        try:
            tick = quantize_mm(value)
        except CADQuantizationError as exc:
            _fail("cad_length_quantization_failed", f"{path}[{axis}]", str(exc))
        if ticks_to_mm(tick) != float(value):
            _fail(
                "derived_endpoint_off_cad_grid",
                f"{path}[{axis}]",
                f"value={float(value)!r}, nearest_tick={tick}",
            )
        ticks.append(tick)
    return (ticks[0], ticks[1])


def _validate_grid_loop(loop: ProfileLoop, path: str) -> None:
    """Require shared loop vertices to be identical integer-tick vertices."""

    if len(loop.curves) == 1 and isinstance(loop.curves[0], CircleCurveUV):
        return
    if len(loop.curves) == 1 and isinstance(loop.curves[0], NurbsCurveUV):
        if loop.curves[0].periodic:
            _fail(
                "periodic_nurbs_unsupported_by_shared_vertex_contract",
                f"{path}.curves[0]",
                PROFILE_SHARED_VERTEX_REPRESENTATION_ID,
            )
    endpoints: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for index, curve in enumerate(loop.curves):
        if isinstance(curve, CircleCurveUV) or (
            isinstance(curve, NurbsCurveUV) and curve.periodic
        ):
            return  # _validate_loop emits the precise mixed-curve error.
        if not isinstance(curve, (LineCurveUV, ArcCurveUV, NurbsCurveUV)):
            return
        start, end = _curve_endpoints(curve)
        endpoints.append((
            _grid_endpoint_ticks(
                start, path=f"{path}.curves[{index}].evaluated_start_uv"
            ),
            _grid_endpoint_ticks(
                end, path=f"{path}.curves[{index}].evaluated_end_uv"
            ),
        ))
    for index, (_start, end) in enumerate(endpoints):
        next_start = endpoints[(index + 1) % len(endpoints)][0]
        if end != next_start:
            _fail(
                "quantized_loop_vertex_mismatch",
                f"{path}.curves[{index}]",
                f"end_ticks={end}, next_start_ticks={next_start}",
            )


class StrictProfileCompiler:
    """Compile complete typed profile schemas into real executor payloads."""

    def __init__(self, config: ProfileCompilerConfig | None = None) -> None:
        self.config = config or ProfileCompilerConfig()
        self.config.validate()
        self.allowed_curve_types = normalize_profile_curve_types(
            self.config.allowed_curve_types
        )

    def _validate_value(
        self,
        value: ProfileSchema,
        *,
        require_grid_vertices: bool,
    ) -> ProfileSchema:
        try:
            value.validate()
        except ProfileSchemaError as exc:
            raise ProfileCompilationError("invalid_profile_schema", "profile_schema", str(exc)) from exc

        reference_plane = value.profiles[0].plane
        for profile_index, profile in enumerate(value.profiles):
            profile_path = f"profile_schema.profiles[{profile_index}]"
            if profile_index:
                normal_alignment = sum(
                    float(a) * float(b)
                    for a, b in zip(
                        reference_plane.normal, profile.plane.normal, strict=True
                    )
                )
                plane_offset = abs(sum(
                    (float(profile.plane.origin[axis]) - float(reference_plane.origin[axis]))
                    * float(reference_plane.normal[axis])
                    for axis in range(3)
                ))
                plane_scale = max(
                    1.0,
                    *(abs(float(value)) for value in reference_plane.origin),
                    *(abs(float(value)) for value in profile.plane.origin),
                )
                if normal_alignment < 1.0 - self.config.closure_tolerance:
                    _fail(
                        "profile_plane_normal_mismatch",
                        f"{profile_path}.plane.normal",
                        f"alignment={normal_alignment:.9g}; all extruded profiles need one oriented normal",
                    )
                if plane_offset > self.config.closure_tolerance * plane_scale:
                    _fail(
                        "profile_plane_offset_mismatch",
                        f"{profile_path}.plane.origin",
                        f"offset={plane_offset:.9g}; all extruded profiles must be coplanar",
                    )
            outer_count = sum(1 for loop in profile.loops if loop.is_outer)
            if self.config.require_single_outer_loop and outer_count != 1:
                _fail(
                    "outer_loop_count",
                    f"{profile_path}.loops",
                    f"exactly one outer loop is required, got {outer_count}",
                )
            for loop_index, loop in enumerate(profile.loops):
                for curve_index, curve in enumerate(loop.curves):
                    if isinstance(curve, NurbsCurveUV) and curve.periodic:
                        _fail(
                            "periodic_nurbs_unsupported_by_shared_vertex_contract",
                            f"{profile_path}.loops[{loop_index}].curves[{curve_index}]",
                            PROFILE_SHARED_VERTEX_REPRESENTATION_ID,
                        )
                    if curve.type not in self.allowed_curve_types:
                        _fail(
                            "curve_type_disallowed_by_executor_contract",
                            f"{profile_path}.loops[{loop_index}].curves[{curve_index}]",
                            f"{curve.type}; allowed={sorted(self.allowed_curve_types)}; "
                            "no replacement is permitted",
                        )
                _validate_loop(
                    loop,
                    f"{profile_path}.loops[{loop_index}]",
                    self.config,
                )
                if require_grid_vertices:
                    _validate_grid_loop(
                        loop,
                        f"{profile_path}.loops[{loop_index}]",
                    )
        return value

    def _prepare(
        self,
        schema: ProfileSchema | Mapping[str, Any],
    ) -> tuple[ProfileSchema, dict[str, Any]]:
        raw = _coerce_schema(schema)
        # Validate the intended curve contract first.  This prevents
        # quantization from turning a malformed input into an apparently valid
        # curve and makes every subsequent change explicit in the audit.
        self._validate_value(raw, require_grid_vertices=False)
        quantized, fields = quantize_profile_schema(raw)
        self._validate_value(quantized, require_grid_vertices=True)
        return quantized, build_quantization_audit(fields)

    def validate(self, schema: ProfileSchema | Mapping[str, Any]) -> ProfileSchema:
        value, _audit = self._prepare(schema)
        return value

    @staticmethod
    def _diagnostics_prepared(
        value: ProfileSchema,
        audit: Mapping[str, Any],
    ) -> ProfileCompilationDiagnostics:
        type_counts = {curve_type: 0 for curve_type in sorted(EXECUTOR_CURVE_TYPES)}
        loops = [loop for profile in value.profiles for loop in profile.loops]
        for loop in loops:
            for curve in loop.curves:
                type_counts[curve.type] += 1
        return ProfileCompilationDiagnostics(
            profile_count=len(value.profiles),
            loop_count=len(loops),
            outer_loop_count=sum(1 for loop in loops if loop.is_outer),
            inner_loop_count=sum(1 for loop in loops if not loop.is_outer),
            curve_count=sum(len(loop.curves) for loop in loops),
            curve_type_counts=type_counts,
            cad_length_quantization=copy.deepcopy(dict(audit)),
        )

    def diagnostics(
        self, schema: ProfileSchema | Mapping[str, Any]
    ) -> ProfileCompilationDiagnostics:
        value, audit = self._prepare(schema)
        return self._diagnostics_prepared(value, audit)

    def compile_profile_specs(
        self, schema: ProfileSchema | Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """Lift all UV curves into 3D after strict kernel-facing validation."""

        value, _audit = self._prepare(schema)
        return self._compile_profile_specs_prepared(value)

    def _compile_profile_specs_prepared(
        self,
        value: ProfileSchema,
    ) -> list[dict[str, Any]]:
        specs = value.to_profile_specs()
        # The base FreeCAD renderer prioritises an explicit midpoint when
        # constructing Part.Arc.  Always materialise one from the lossless
        # angular contract so major/minor arc choice cannot change downstream.
        for profile, profile_spec in zip(value.profiles, specs, strict=True):
            support_normal = {
                "x": float(profile.plane.normal[0]),
                "y": float(profile.plane.normal[1]),
                "z": float(profile.plane.normal[2]),
            }
            for loop, loop_spec in zip(profile.loops, profile_spec["loops"], strict=True):
                compiled_curves = loop_spec["profile_curves"]
                for curve, compiled_curve in zip(loop.curves, compiled_curves, strict=True):
                    # FreeCADExecutor.profile_normal currently reads curves,
                    # not reference_plane.  Set the same support normal on
                    # every curve so a pure Line/NURBS profile cannot silently
                    # fall back to global +Z.  Arc winding is already fixed by
                    # its explicit midpoint; signed extrusion direction lives
                    # solely in cad_action.extent_one.distance.
                    compiled_curve["normal"] = dict(support_normal)
                    if isinstance(curve, ArcCurveUV) and "mid_point" not in compiled_curve:
                        midpoint = profile.plane.lift_point(_arc_mid_uv(curve))
                        compiled_curve["mid_point"] = {
                            "x": midpoint[0],
                            "y": midpoint[1],
                            "z": midpoint[2],
                        }
        payload = _json_round_trip(specs, path="profile_specs")

        # Assert the final executor contract as a separate boundary.  In
        # particular, this prevents a future schema converter from silently
        # emitting a polyline or dropping an unsupported curve.
        actual_types: list[str] = []
        for profile_index, profile in enumerate(payload):
            for loop_index, loop in enumerate(profile.get("loops") or []):
                curves = loop.get("profile_curves") or []
                if not curves:
                    _fail(
                        "empty_compiled_loop",
                        f"profile_specs[{profile_index}].loops[{loop_index}]",
                        "converter emitted no curves",
                    )
                for curve_index, curve in enumerate(curves):
                    curve_type = curve.get("type")
                    if curve_type not in self.allowed_curve_types:
                        _fail(
                            "unsupported_compiled_curve",
                            f"profile_specs[{profile_index}].loops[{loop_index}]."
                            f"profile_curves[{curve_index}]",
                            repr(curve_type),
                        )
                    actual_types.append(str(curve_type))

        expected_types = [
            curve.type
            for profile in value.profiles
            for loop in profile.loops
            for curve in loop.curves
        ]
        if actual_types != expected_types:
            _fail(
                "curve_sequence_changed",
                "profile_specs",
                f"expected {expected_types!r}, got {actual_types!r}",
            )
        return payload

    def attach(
        self,
        compiled: CompiledCADAction,
        schema: ProfileSchema | Mapping[str, Any],
    ) -> CompiledCADAction:
        """Return a new action carrying complete compiled profile geometry."""

        value, profile_audit = self._prepare(schema)
        specs = self._compile_profile_specs_prepared(value)
        diagnostics = self._diagnostics_prepared(
            value, profile_audit
        ).to_json()
        cad_action, action_fields = _quantize_cad_action(compiled.cad_action)
        combined_audit = build_quantization_audit([
            *list(profile_audit.get("fields") or []),
            *action_fields,
        ])
        cad_action["profile_refs"] = [profile.profile_id for profile in value.profiles]
        cad_action["sketch_refs"] = list(
            dict.fromkeys(
                profile.sketch_id
                for profile in value.profiles
                if profile.sketch_id is not None
            )
        )
        merged_diagnostics = copy.deepcopy(compiled.diagnostics)
        merged_diagnostics["profile_compilation"] = diagnostics
        # This top-level audit is the authoritative hash over every independent
        # Profile and action length actually supplied to the CAD kernel.
        merged_diagnostics["cad_length_quantization"] = combined_audit
        merged_diagnostics["kernel_length_authority"] = (
            "cad_vla_flow.cad_length_ticks.v1"
        )
        referenced = list(
            dict.fromkeys(
                [*compiled.referenced_entities]
                + cad_action["profile_refs"]
                + cad_action["sketch_refs"]
            )
        )
        return CompiledCADAction(
            action=compiled.action,
            cad_action=cad_action,
            profile_specs=specs,
            referenced_entities=referenced,
            diagnostics=merged_diagnostics,
            schema=compiled.schema,
        )

    def compile_action(
        self,
        schema: ProfileSchema | Mapping[str, Any],
        *,
        cad_action: Mapping[str, Any],
        action: str = "extrude",
        referenced_entities: Sequence[str] = (),
        diagnostics: Mapping[str, Any] | None = None,
    ) -> CompiledCADAction:
        """Compile a full action header and profile schema in one call."""

        header = CompiledCADAction(
            action=str(action),
            cad_action=_json_round_trip(dict(cad_action), path="cad_action"),
            referenced_entities=[str(value) for value in referenced_entities],
            diagnostics=_json_round_trip(dict(diagnostics or {}), path="diagnostics"),
        )
        return self.attach(header, schema)

    def compile_flow_action(
        self,
        schema: ProfileSchema | Mapping[str, Any],
        *,
        profile_geometry_fsq_provenance: Mapping[str, Any],
        cad_action: Mapping[str, Any],
        action: str = "extrude",
        referenced_entities: Sequence[str] = (),
        diagnostics: Mapping[str, Any] | None = None,
    ) -> CompiledCADAction:
        """Compile a model-generated action with verified FSQ provenance.

        This is the only formal rollout entry point.  Generic GT round-trip
        utilities may continue to call :meth:`compile_action`, but a learned
        Profile cannot reach FreeCAD unless its code/residual decode is bound
        to the exact compiler tick payload.
        """

        provenance = _validate_profile_geometry_fsq_provenance(
            profile_geometry_fsq_provenance,
            expected_contract_sha256=(
                self.config.profile_geometry_fsq_contract_sha256
            ),
        )
        decoded = _coerce_schema(schema)
        decoded_payload_sha256 = hashlib.sha256(
            json.dumps(
                decoded.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        if decoded_payload_sha256 != provenance["decoded_profile_payload_sha256"]:
            raise ProfileCompilationError(
                "profile_geometry_fsq_decoded_profile_hash_mismatch",
                "profile_geometry_fsq_provenance.decoded_profile_payload_sha256",
                f"expected {decoded_payload_sha256}, got "
                f"{provenance['decoded_profile_payload_sha256']}",
            )
        base_diagnostics = dict(diagnostics or {})
        if "profile_geometry_fsq_provenance" in base_diagnostics:
            raise ProfileCompilationError(
                "duplicate_profile_geometry_fsq_provenance",
                "diagnostics.profile_geometry_fsq_provenance",
                "provenance must use the typed compile_flow_action argument",
            )
        base_diagnostics["profile_geometry_fsq_provenance"] = provenance
        compiled = self.compile_action(
            schema,
            cad_action=cad_action,
            action=action,
            referenced_entities=referenced_entities,
            diagnostics=base_diagnostics,
        )
        diagnostics_out = copy.deepcopy(compiled.diagnostics)
        tick_payload_sha256 = (
            diagnostics_out.get("cad_length_quantization") or {}
        ).get("canonical_tick_payload_sha256")
        if not isinstance(tick_payload_sha256, str) or len(tick_payload_sha256) != 64:
            raise ProfileCompilationError(
                "missing_compiler_tick_binding",
                "diagnostics.cad_length_quantization",
                repr(tick_payload_sha256),
            )
        binding = {
            "schema": "cad_vla_flow.profile_geometry_fsq_compiler_binding.v1",
            "contract_sha256": provenance["contract_sha256"],
            "topology_payload_sha256": provenance["topology_payload_sha256"],
            "code_payload_sha256": provenance["code_payload_sha256"],
            "decoded_profile_payload_sha256": provenance[
                "decoded_profile_payload_sha256"
            ],
            "compiler_tick_payload_sha256": tick_payload_sha256,
        }
        verified = dict(provenance)
        verified.update(
            verified=True,
            compiler_tick_payload_sha256=tick_payload_sha256,
            binding_sha256=canonical_sha256(binding),
        )
        diagnostics_out["profile_geometry_fsq_provenance"] = verified
        diagnostics_out["profile_geometry_fsq_compiler_binding"] = binding
        return CompiledCADAction(
            action=compiled.action,
            cad_action=compiled.cad_action,
            profile_specs=compiled.profile_specs,
            referenced_entities=compiled.referenced_entities,
            diagnostics=diagnostics_out,
            schema=compiled.schema,
        )


# Clear public names used by rollout code and tests.
ProfileCompiler = StrictProfileCompiler


__all__ = [
    "PROFILE_COMPILER_ID",
    "PROFILE_GEOMETRY_FSQ_PROVENANCE_SCHEMA",
    "EXECUTOR_CURVE_TYPES",
    "ProfileCompilationError",
    "ProfileCompilerConfig",
    "ProfileCompilationDiagnostics",
    "quantize_profile_schema",
    "StrictProfileCompiler",
    "ProfileCompiler",
]
