"""Lossless, typed profile/sketch schema in canonical support-plane UV coordinates.

The CAD executor consumes Fusion-compatible ``profile_specs`` dictionaries,
while the profile flow needs a stable representation that is independent of a
global CAD coordinate frame.  This module is the contract between those two
parts of the system:

* every profile owns an orthonormal, right-handed support plane;
* all curve geometry is represented in that plane's local ``(u, v)`` frame;
* Line3D, Circle3D, Arc3D and NurbsCurve3D retain their full typed payload;
* JSON round trips preserve every schema field and all unrecognised metadata;
* tensorisation is fixed-capacity but never clips -- overflow is an error.

The profile schema is deliberately independent from the neural-network model.
It can therefore also be used by data preparation, GT round-trip checks and the
deterministic profile compiler.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence, TypeAlias

import torch

from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    TICKS_PER_MM,
    CADQuantizationError,
    canonical_sha256,
    quantize_mm,
    ticks_to_mm,
)
from cad_vla_flow.fusion_profile_frame import (
    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256,
    FUSION_PROFILE_COORDINATE_MARKER,
    FUSION_PROFILE_OUTPUT_SPACE,
)


PROFILE_SCHEMA_ID = "cad_vla_flow.profile_schema.v1"
PROFILE_SHARED_VERTEX_REPRESENTATION_ID = (
    "cad_vla_flow.profile_shared_vertices.v1"
)
PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT = {
    "schema": "cad_vla_flow.profile_shared_vertex_contract.v1",
    "representation_id": PROFILE_SHARED_VERTEX_REPRESENTATION_ID,
    "cad_length_quantization_sha256": (
        CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
    ),
    "junction_authority": "support_uv_signed_int64_ticks",
    "ticks_per_mm": TICKS_PER_MM,
    "loop_vertex_rule": {
        "ordinary_closed_loop": "one_start_vertex_per_ordered_curve",
        "circle": "no_junction_vertices",
        "periodic_nurbs": "unsupported_fail_closed",
    },
    "derived_legacy_fields": [
        "curve_geometry.start_uv",
        "curve_geometry.end_uv",
        "nonperiodic_nurbs.endpoint_control_points_uv",
    ],
    "canonicalization": {
        "curves": "minimum_tick_signature_over_rotation_and_reversal",
        "loops": "unique_outer_first_then_inner_tick_signature",
    },
}
PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256 = canonical_sha256(
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
)
SUPPORTED_CURVE_TYPES = ("Line3D", "Circle3D", "Arc3D", "NurbsCurve3D")
CURVE_TYPE_TO_ID = {
    "<pad>": 0,
    "Line3D": 1,
    "Circle3D": 2,
    "Arc3D": 3,
    "NurbsCurve3D": 4,
}
CURVE_ID_TO_TYPE = {value: key for key, value in CURVE_TYPE_TO_ID.items()}

# Dense curve parameters used by the continuous profile flow.  NURBS control
# points, knots and weights have separate masked tensors below.
CURVE_GEOMETRY_FIELDS = (
    "start_u",
    "start_v",
    "end_u",
    "end_v",
    "center_u",
    "center_v",
    "mid_u",
    "mid_v",
    "radius",
)

Vec2: TypeAlias = tuple[float, float]
Vec3: TypeAlias = tuple[float, float, float]


class ProfileSchemaError(ValueError):
    """Base exception for malformed profile schemas."""


class ProfileCapacityError(ProfileSchemaError):
    """Raised when a real profile cannot fit the requested model capacity."""


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProfileSchemaError(f"{path} must be an object, got {type(value).__name__}")
    return value


def _sequence(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ProfileSchemaError(f"{path} must be an array, got {type(value).__name__}")
    return value


def _finite(value: Any, path: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ProfileSchemaError(f"{path} must be a finite number") from exc
    if not math.isfinite(result):
        raise ProfileSchemaError(f"{path} must be a finite number")
    return result


def denormalize_cad_tensor_scalar(
    value: torch.Tensor,
    normalization_scale: float,
    *,
    path: str = "cad_metric",
) -> float:
    """Invert CAD normalization before leaving the tensor dtype contract."""

    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise ProfileSchemaError(f"{path} must be a scalar torch.Tensor")
    if value.dtype not in {torch.float32, torch.float64}:
        raise ProfileSchemaError(
            f"{path} uses unsupported kernel-facing dtype {value.dtype}; "
            "continuous CAD tensors must be float32 or float64"
        )
    scale = _finite(normalization_scale, f"{path}.normalization_scale")
    if scale <= 0.0:
        raise ProfileSchemaError(f"{path}.normalization_scale must be positive")
    detached = value.detach()
    scale_tensor = torch.as_tensor(
        scale,
        dtype=detached.dtype,
        device=detached.device,
    )
    return _finite((detached * scale_tensor).cpu().item(), path)


def _integer(value: Any, path: str) -> int:
    if isinstance(value, bool):
        raise ProfileSchemaError(f"{path} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ProfileSchemaError(f"{path} must be an integer") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ProfileSchemaError(f"{path} must be an integer")
    return result


def _vec2(value: Any, path: str) -> Vec2:
    values = _sequence(value, path)
    if len(values) != 2:
        raise ProfileSchemaError(f"{path} must contain exactly 2 values")
    return (_finite(values[0], f"{path}[0]"), _finite(values[1], f"{path}[1]"))


def _vec3(value: Any, path: str) -> Vec3:
    if isinstance(value, Mapping):
        try:
            values = (value["x"], value["y"], value["z"])
        except KeyError as exc:
            raise ProfileSchemaError(f"{path} must contain x, y and z") from exc
    else:
        values = _sequence(value, path)
        if len(values) != 3:
            raise ProfileSchemaError(f"{path} must contain exactly 3 values")
    return (
        _finite(values[0], f"{path}[0]"),
        _finite(values[1], f"{path}[1]"),
        _finite(values[2], f"{path}[2]"),
    )


def _add3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul3(value: float, vector: Vec3) -> Vec3:
    return (value * vector[0], value * vector[1], value * vector[2])


def _dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm3(value: Vec3) -> float:
    return math.sqrt(_dot3(value, value))


def _normalise3(value: Vec3, path: str) -> Vec3:
    length = _norm3(value)
    if length <= 1.0e-12:
        raise ProfileSchemaError(f"{path} must not be the zero vector")
    return _mul3(1.0 / length, value)


def _distance2(a: Vec2, b: Vec2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _json_copy(value: Any) -> Any:
    """Return an isolated JSON-compatible copy and reject non-JSON metadata."""

    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ProfileSchemaError("schema metadata must be finite and JSON serialisable") from exc


def _point_dict(value: Vec3, template: Any = None) -> dict[str, Any]:
    result = copy.deepcopy(template) if isinstance(template, Mapping) else {}
    result.update({"x": value[0], "y": value[1], "z": value[2]})
    return result


def _vector_dict(value: Vec3, template: Any = None) -> dict[str, Any]:
    result = _point_dict(value, template)
    if "length" in result:
        result["length"] = _norm3(value)
    return result


def _without_keys(value: Mapping[str, Any], keys: set[str]) -> dict[str, Any]:
    return _json_copy({key: item for key, item in value.items() if key not in keys})


@dataclass(frozen=True)
class SupportPlane:
    """Right-handed orthonormal support plane for canonical local UV geometry."""

    origin: Vec3
    axis_u: Vec3
    axis_v: Vec3
    normal: Vec3

    @classmethod
    def from_origin_normal(
        cls,
        origin_mm: Sequence[float],
        normal: Sequence[float],
    ) -> "SupportPlane":
        """Build a deterministic frame from a pointer origin and normal.

        The global axis least parallel to the normal is projected onto the
        plane.  This makes arbitrary BRep-face pointers deterministic while
        preserving the conventional world-X U axis for XY construction planes.
        """

        parsed_normal = _normalise3(_vec3(normal, "pointer.normal"), "pointer.normal")
        global_axes: tuple[Vec3, ...] = (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
        reference = min(global_axes, key=lambda axis: abs(_dot3(axis, parsed_normal)))
        projected_u = _sub3(reference, _mul3(_dot3(reference, parsed_normal), parsed_normal))
        return cls.canonical(
            origin=_vec3(origin_mm, "pointer.origin_mm"),
            axis_u=projected_u,
            normal=parsed_normal,
        )

    @classmethod
    def canonical(
        cls,
        *,
        origin: Sequence[float],
        axis_u: Sequence[float],
        axis_v: Sequence[float] | None = None,
        normal: Sequence[float] | None = None,
    ) -> "SupportPlane":
        o = _vec3(origin, "support_plane.origin")
        raw_u = _vec3(axis_u, "support_plane.axis_u")
        raw_v = _vec3(axis_v, "support_plane.axis_v") if axis_v is not None else None
        raw_n = _vec3(normal, "support_plane.normal") if normal is not None else None

        if raw_n is None:
            if raw_v is None:
                raise ProfileSchemaError("support plane requires axis_v or normal")
            raw_n = _cross3(raw_u, raw_v)
        n = _normalise3(raw_n, "support_plane.normal")
        u_projected = _sub3(raw_u, _mul3(_dot3(raw_u, n), n))
        u = _normalise3(u_projected, "support_plane.axis_u")
        v = _normalise3(_cross3(n, u), "support_plane.axis_v")

        # If no explicit normal is available, retain the orientation implied by
        # the supplied V axis.  With an explicit normal, right-handedness takes
        # precedence and V is the canonical cross product n x u.
        if normal is None and raw_v is not None and _dot3(v, raw_v) < 0.0:
            n = _mul3(-1.0, n)
            v = _mul3(-1.0, v)

        result = cls(origin=o, axis_u=u, axis_v=v, normal=n)
        result.validate()
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SupportPlane":
        data = _mapping(payload, "support_plane")
        required = {"origin", "axis_u", "axis_v", "normal"}
        missing = required - set(data)
        if missing:
            raise ProfileSchemaError(f"support_plane is missing {sorted(missing)}")
        unknown = set(data) - required
        if unknown:
            raise ProfileSchemaError(f"support_plane has unknown fields {sorted(unknown)}")
        result = cls(
            origin=_vec3(data["origin"], "support_plane.origin"),
            axis_u=_vec3(data["axis_u"], "support_plane.axis_u"),
            axis_v=_vec3(data["axis_v"], "support_plane.axis_v"),
            normal=_vec3(data["normal"], "support_plane.normal"),
        )
        result.validate()
        return result

    @classmethod
    def from_profile_spec(cls, profile: Mapping[str, Any]) -> "SupportPlane":
        reference = profile.get("reference_plane")
        reference_data = reference if isinstance(reference, Mapping) else {}
        nested_plane = reference_data.get("plane")
        plane = nested_plane if isinstance(nested_plane, Mapping) else reference_data
        transform = profile.get("transform")
        transform_data = transform if isinstance(transform, Mapping) else {}

        marker = profile.get(FUSION_PROFILE_COORDINATE_MARKER)
        if marker is not None:
            if marker != FUSION_PROFILE_COORDINATE_CONTRACT_SHA256:
                raise ProfileSchemaError(
                    f"profile.{FUSION_PROFILE_COORDINATE_MARKER} is {marker!r}, "
                    f"expected {FUSION_PROFILE_COORDINATE_CONTRACT_SHA256!r}"
                )
            if profile.get("profile_coordinate_space") != FUSION_PROFILE_OUTPUT_SPACE:
                raise ProfileSchemaError(
                    "coordinate-converted Fusion Profile must declare "
                    f"profile_coordinate_space={FUSION_PROFILE_OUTPUT_SPACE!r}"
                )
            required_transform = {"origin", "x_axis", "y_axis", "z_axis"}
            missing_transform = required_transform - set(transform_data)
            if missing_transform:
                raise ProfileSchemaError(
                    "coordinate-converted Fusion Profile transform is missing "
                    f"{sorted(missing_transform)}"
                )
            # For converted Fusion payloads Sketch.transform is the geometry
            # frame.  reference_plane is semantic provenance only and may be
            # a canonical plane or BRep face whose own payload is not a local
            # coordinate frame for the curve points.
            origin_raw = transform_data["origin"]
            u_raw = transform_data["x_axis"]
            v_raw = transform_data["y_axis"]
            n_raw = transform_data["z_axis"]
            source_path = "profile.transform"
        else:
            # Non-Fusion/compiler-authored Profile payloads retain the legacy
            # explicit-plane contract.  Raw Fusion data never reaches this
            # branch because its conversion boundary requires the marker.
            origin_raw = plane.get("origin") or transform_data.get("origin") or (0.0, 0.0, 0.0)
            u_raw = plane.get("u_direction") or transform_data.get("x_axis") or (1.0, 0.0, 0.0)
            v_raw = plane.get("v_direction") or transform_data.get("y_axis") or (0.0, 1.0, 0.0)
            n_raw = plane.get("normal") or transform_data.get("z_axis") or (0.0, 0.0, 1.0)
            source_path = "profile.reference_plane"
        return cls.canonical(
            origin=_vec3(origin_raw, f"{source_path}.origin"),
            axis_u=_vec3(u_raw, f"{source_path}.axis_u"),
            axis_v=_vec3(v_raw, f"{source_path}.axis_v"),
            normal=_vec3(n_raw, f"{source_path}.normal"),
        )

    def validate(self, tolerance: float = 1.0e-7) -> None:
        for name, vector in (
            ("axis_u", self.axis_u),
            ("axis_v", self.axis_v),
            ("normal", self.normal),
        ):
            if abs(_norm3(vector) - 1.0) > tolerance:
                raise ProfileSchemaError(f"support_plane.{name} must be unit length")
        if abs(_dot3(self.axis_u, self.axis_v)) > tolerance:
            raise ProfileSchemaError("support_plane axes U and V must be orthogonal")
        if abs(_dot3(self.axis_u, self.normal)) > tolerance or abs(
            _dot3(self.axis_v, self.normal)
        ) > tolerance:
            raise ProfileSchemaError("support_plane normal must be orthogonal to U and V")
        if _dot3(_cross3(self.axis_u, self.axis_v), self.normal) < 1.0 - tolerance:
            raise ProfileSchemaError("support_plane must be right handed (U x V = normal)")
        for index, value in enumerate(self.origin):
            _finite(value, f"support_plane.origin[{index}]")

    def project_point(self, point: Sequence[float], *, tolerance: float = 1.0e-5) -> Vec2:
        global_point = _vec3(point, "point")
        delta = _sub3(global_point, self.origin)
        residual = abs(_dot3(delta, self.normal))
        scale = max(1.0, _norm3(delta))
        if residual > tolerance * scale:
            raise ProfileSchemaError(
                f"point is not on support plane: residual={residual:.9g}, tolerance={tolerance * scale:.9g}"
            )
        return (_dot3(delta, self.axis_u), _dot3(delta, self.axis_v))

    def project_vector(self, vector: Sequence[float]) -> Vec2:
        global_vector = _vec3(vector, "vector")
        return (_dot3(global_vector, self.axis_u), _dot3(global_vector, self.axis_v))

    def lift_point(self, uv: Sequence[float]) -> Vec3:
        local = _vec2(uv, "uv")
        return _add3(self.origin, _add3(_mul3(local[0], self.axis_u), _mul3(local[1], self.axis_v)))

    def lift_vector(self, uv: Sequence[float]) -> Vec3:
        local = _vec2(uv, "uv")
        return _add3(_mul3(local[0], self.axis_u), _mul3(local[1], self.axis_v))

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": list(self.origin),
            "axis_u": list(self.axis_u),
            "axis_v": list(self.axis_v),
            "normal": list(self.normal),
        }


def _coerce_support_plane(value: SupportPlane | Mapping[str, Any]) -> SupportPlane:
    if isinstance(value, SupportPlane):
        value.validate()
        return value
    data = _mapping(value, "pointer_frame")
    if {"origin", "axis_u", "axis_v", "normal"} <= set(data):
        return SupportPlane.from_dict(data)
    origin = data.get("origin_mm", data.get("origin"))
    normal = data.get("normal")
    if origin is None or normal is None:
        raise ProfileSchemaError(
            "pointer_frame requires origin_mm/origin and normal, with optional axis_u/axis_v"
        )
    axis_u = data.get("axis_u", data.get("u_direction"))
    axis_v = data.get("axis_v", data.get("v_direction"))
    if axis_u is None:
        return SupportPlane.from_origin_normal(origin, normal)
    return SupportPlane.canonical(
        origin=_vec3(origin, "pointer_frame.origin_mm"),
        normal=_vec3(normal, "pointer_frame.normal"),
        axis_u=_vec3(axis_u, "pointer_frame.axis_u"),
        axis_v=(
            _vec3(axis_v, "pointer_frame.axis_v") if axis_v is not None else None
        ),
    )


def _require_support_plane_match(
    *,
    origin: Vec3,
    axis_u: Vec3,
    axis_v: Vec3,
    normal: Vec3,
    expected: SupportPlane,
    path: str,
) -> None:
    """Reject a tensor plane that conflicts with an explicit pointer frame.

    The tensor payload is normally float32, so equality must allow normal
    serialization error.  The tolerance is deliberately much smaller than any
    meaningful CAD displacement or frame rotation; an explicit support plane
    can therefore never silently override a different tensor frame.
    """

    for field_name, actual, target in (
        ("origin", origin, expected.origin),
        ("axis_u", axis_u, expected.axis_u),
        ("axis_v", axis_v, expected.axis_v),
        ("normal", normal, expected.normal),
    ):
        for index, (actual_value, target_value) in enumerate(
            zip(actual, target, strict=True)
        ):
            if not math.isclose(actual_value, target_value, rel_tol=1.0e-5, abs_tol=1.0e-6):
                raise ProfileSchemaError(
                    f"{path}.{field_name}[{index}] conflicts with support_plane: "
                    f"tensor={actual_value:.9g}, support_plane={target_value:.9g}"
                )


@dataclass(frozen=True)
class LineCurveUV:
    start_uv: Vec2
    end_uv: Vec2
    curve_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    type: ClassVar[str] = "Line3D"

    def validate(self) -> None:
        _vec2(self.start_uv, "line.start_uv")
        _vec2(self.end_uv, "line.end_uv")
        if _distance2(self.start_uv, self.end_uv) <= 1.0e-12:
            raise ProfileSchemaError("Line3D endpoints must be distinct")
        _json_copy(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "curve_id": self.curve_id,
            "start_uv": list(self.start_uv),
            "end_uv": list(self.end_uv),
            "metadata": _json_copy(self.metadata),
        }


@dataclass(frozen=True)
class CircleCurveUV:
    center_uv: Vec2
    radius: float
    normal_sign: int = 1
    curve_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    type: ClassVar[str] = "Circle3D"

    def validate(self) -> None:
        _vec2(self.center_uv, "circle.center_uv")
        if _finite(self.radius, "circle.radius") <= 0.0:
            raise ProfileSchemaError("Circle3D radius must be positive")
        if self.normal_sign not in {-1, 1}:
            raise ProfileSchemaError("Circle3D normal_sign must be -1 or 1")
        _json_copy(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "curve_id": self.curve_id,
            "center_uv": list(self.center_uv),
            "radius": self.radius,
            "normal_sign": self.normal_sign,
            "metadata": _json_copy(self.metadata),
        }


@dataclass(frozen=True)
class ArcCurveUV:
    start_uv: Vec2
    end_uv: Vec2
    center_uv: Vec2
    radius: float
    mid_uv: Vec2 | None = None
    start_angle: float | None = None
    end_angle: float | None = None
    reference_uv: Vec2 | None = None
    normal_sign: int = 1
    curve_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    type: ClassVar[str] = "Arc3D"

    def validate(self, tolerance: float = 1.0e-5) -> None:
        _vec2(self.start_uv, "arc.start_uv")
        _vec2(self.end_uv, "arc.end_uv")
        _vec2(self.center_uv, "arc.center_uv")
        if _distance2(self.start_uv, self.end_uv) <= 1.0e-12:
            raise ProfileSchemaError("Arc3D endpoints must be distinct")
        radius = _finite(self.radius, "arc.radius")
        if radius <= 0.0:
            raise ProfileSchemaError("Arc3D radius must be positive")
        for name, point in (("start", self.start_uv), ("end", self.end_uv)):
            measured = _distance2(point, self.center_uv)
            if abs(measured - radius) > tolerance * max(1.0, radius):
                raise ProfileSchemaError(
                    f"Arc3D {name} point radius {measured:.9g} disagrees with radius {radius:.9g}"
                )
        if self.mid_uv is not None:
            _vec2(self.mid_uv, "arc.mid_uv")
        if self.reference_uv is not None:
            _vec2(self.reference_uv, "arc.reference_uv")
            if math.hypot(*self.reference_uv) <= 1.0e-12:
                raise ProfileSchemaError("Arc3D reference_uv must not be zero")
        for name, value in (("start_angle", self.start_angle), ("end_angle", self.end_angle)):
            if value is not None:
                _finite(value, f"arc.{name}")
        if self.normal_sign not in {-1, 1}:
            raise ProfileSchemaError("Arc3D normal_sign must be -1 or 1")
        _json_copy(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "curve_id": self.curve_id,
            "start_uv": list(self.start_uv),
            "end_uv": list(self.end_uv),
            "center_uv": list(self.center_uv),
            "mid_uv": list(self.mid_uv) if self.mid_uv is not None else None,
            "radius": self.radius,
            "start_angle": self.start_angle,
            "end_angle": self.end_angle,
            "reference_uv": list(self.reference_uv) if self.reference_uv is not None else None,
            "normal_sign": self.normal_sign,
            "metadata": _json_copy(self.metadata),
        }


def _arc_effective_mid(curve: ArcCurveUV) -> Vec2:
    """Return an executable point on the intended arc, without approximation."""

    if curve.mid_uv is not None:
        return curve.mid_uv
    if (
        curve.start_angle is not None
        and curve.end_angle is not None
        and curve.reference_uv is not None
    ):
        reference_length = math.hypot(*curve.reference_uv)
        reference = (
            curve.reference_uv[0] / reference_length,
            curve.reference_uv[1] / reference_length,
        )
        tangent = (-reference[1] * curve.normal_sign, reference[0] * curve.normal_sign)
        angle = curve.start_angle + 0.5 * (curve.end_angle - curve.start_angle)
        direction = (
            math.cos(angle) * reference[0] + math.sin(angle) * tangent[0],
            math.cos(angle) * reference[1] + math.sin(angle) * tangent[1],
        )
        return (
            curve.center_uv[0] + curve.radius * direction[0],
            curve.center_uv[1] + curve.radius * direction[1],
        )

    start = (
        (curve.start_uv[0] - curve.center_uv[0]) / curve.radius,
        (curve.start_uv[1] - curve.center_uv[1]) / curve.radius,
    )
    end = (
        (curve.end_uv[0] - curve.center_uv[0]) / curve.radius,
        (curve.end_uv[1] - curve.center_uv[1]) / curve.radius,
    )
    direction = (start[0] + end[0], start[1] + end[1])
    length = math.hypot(*direction)
    if length <= 1.0e-12:
        direction = (-start[1] * curve.normal_sign, start[0] * curve.normal_sign)
    else:
        direction = (direction[0] / length, direction[1] / length)
    return (
        curve.center_uv[0] + curve.radius * direction[0],
        curve.center_uv[1] + curve.radius * direction[1],
    )


@dataclass(frozen=True)
class NurbsCurveUV:
    degree: int
    control_points_uv: tuple[Vec2, ...]
    knots: tuple[float, ...]
    weights: tuple[float, ...] = ()
    rational: bool = False
    periodic: bool = False
    curve_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    type: ClassVar[str] = "NurbsCurve3D"

    def validate(self) -> None:
        degree = _integer(self.degree, "nurbs.degree")
        if degree < 1:
            raise ProfileSchemaError("NurbsCurve3D degree must be at least 1")
        if len(self.control_points_uv) <= degree:
            raise ProfileSchemaError("NurbsCurve3D requires more control points than its degree")
        for index, point in enumerate(self.control_points_uv):
            _vec2(point, f"nurbs.control_points_uv[{index}]")
        previous = -math.inf
        unique_knots: list[float] = []
        multiplicities: list[int] = []
        for index, value in enumerate(self.knots):
            knot = _finite(value, f"nurbs.knots[{index}]")
            if knot < previous:
                raise ProfileSchemaError("NurbsCurve3D knots must be nondecreasing")
            if unique_knots and knot == unique_knots[-1]:
                multiplicities[-1] += 1
            else:
                unique_knots.append(knot)
                multiplicities.append(1)
            previous = knot
        if len(unique_knots) < 2:
            raise ProfileSchemaError("NurbsCurve3D requires at least two distinct knots")
        if self.periodic:
            if multiplicities[0] != multiplicities[-1]:
                raise ProfileSchemaError(
                    "periodic NurbsCurve3D requires equal first/last knot multiplicity"
                )
            if any(value > degree for value in multiplicities):
                raise ProfileSchemaError(
                    "periodic NurbsCurve3D knot multiplicities cannot exceed its degree"
                )
            periodic_pole_count = sum(multiplicities) - multiplicities[0]
            if periodic_pole_count != len(self.control_points_uv):
                raise ProfileSchemaError(
                    "periodic NurbsCurve3D pole/knot relation is invalid: "
                    f"expected {periodic_pole_count} poles from multiplicities, "
                    f"got {len(self.control_points_uv)}"
                )
        else:
            expected_knots = len(self.control_points_uv) + degree + 1
            if len(self.knots) != expected_knots:
                raise ProfileSchemaError(
                    f"NurbsCurve3D requires {expected_knots} expanded knots, got {len(self.knots)}"
                )
            if multiplicities[0] > degree + 1 or multiplicities[-1] > degree + 1:
                raise ProfileSchemaError(
                    "NurbsCurve3D endpoint knot multiplicity cannot exceed degree + 1"
                )
            if any(value > degree for value in multiplicities[1:-1]):
                raise ProfileSchemaError(
                    "NurbsCurve3D internal knot multiplicity cannot exceed its degree"
                )
        if self.weights and len(self.weights) != len(self.control_points_uv):
            raise ProfileSchemaError("NurbsCurve3D weights must match control point count")
        for index, value in enumerate(self.weights):
            if _finite(value, f"nurbs.weights[{index}]") <= 0.0:
                raise ProfileSchemaError("NurbsCurve3D weights must be positive")
        if self.rational and not self.weights:
            raise ProfileSchemaError("rational NurbsCurve3D requires one weight per control point")
        if not isinstance(self.rational, bool) or not isinstance(self.periodic, bool):
            raise ProfileSchemaError("NurbsCurve3D rational and periodic flags must be booleans")
        _json_copy(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "curve_id": self.curve_id,
            "degree": self.degree,
            "control_points_uv": [list(point) for point in self.control_points_uv],
            "knots": list(self.knots),
            "weights": list(self.weights),
            "rational": self.rational,
            "periodic": self.periodic,
            "metadata": _json_copy(self.metadata),
        }


CurveUV: TypeAlias = LineCurveUV | CircleCurveUV | ArcCurveUV | NurbsCurveUV


def _curve_from_schema_dict(payload: Mapping[str, Any], path: str) -> CurveUV:
    data = _mapping(payload, path)
    curve_type = data.get("type")
    common = {"type", "curve_id", "metadata"}
    curve_id = data.get("curve_id")
    if curve_id is not None and not isinstance(curve_id, str):
        raise ProfileSchemaError(f"{path}.curve_id must be a string or null")
    metadata = _json_copy(_mapping(data.get("metadata", {}), f"{path}.metadata"))

    if curve_type == "Line3D":
        allowed = common | {"start_uv", "end_uv"}
        result: CurveUV = LineCurveUV(
            start_uv=_vec2(data.get("start_uv"), f"{path}.start_uv"),
            end_uv=_vec2(data.get("end_uv"), f"{path}.end_uv"),
            curve_id=curve_id,
            metadata=metadata,
        )
    elif curve_type == "Circle3D":
        allowed = common | {"center_uv", "radius", "normal_sign"}
        result = CircleCurveUV(
            center_uv=_vec2(data.get("center_uv"), f"{path}.center_uv"),
            radius=_finite(data.get("radius"), f"{path}.radius"),
            normal_sign=_integer(data.get("normal_sign", 1), f"{path}.normal_sign"),
            curve_id=curve_id,
            metadata=metadata,
        )
    elif curve_type == "Arc3D":
        allowed = common | {
            "start_uv",
            "end_uv",
            "center_uv",
            "mid_uv",
            "radius",
            "start_angle",
            "end_angle",
            "reference_uv",
            "normal_sign",
        }
        result = ArcCurveUV(
            start_uv=_vec2(data.get("start_uv"), f"{path}.start_uv"),
            end_uv=_vec2(data.get("end_uv"), f"{path}.end_uv"),
            center_uv=_vec2(data.get("center_uv"), f"{path}.center_uv"),
            mid_uv=(
                _vec2(data["mid_uv"], f"{path}.mid_uv") if data.get("mid_uv") is not None else None
            ),
            radius=_finite(data.get("radius"), f"{path}.radius"),
            start_angle=(
                _finite(data["start_angle"], f"{path}.start_angle")
                if data.get("start_angle") is not None
                else None
            ),
            end_angle=(
                _finite(data["end_angle"], f"{path}.end_angle")
                if data.get("end_angle") is not None
                else None
            ),
            reference_uv=(
                _vec2(data["reference_uv"], f"{path}.reference_uv")
                if data.get("reference_uv") is not None
                else None
            ),
            normal_sign=_integer(data.get("normal_sign", 1), f"{path}.normal_sign"),
            curve_id=curve_id,
            metadata=metadata,
        )
    elif curve_type == "NurbsCurve3D":
        allowed = common | {
            "degree",
            "control_points_uv",
            "knots",
            "weights",
            "rational",
            "periodic",
        }
        controls = _sequence(data.get("control_points_uv"), f"{path}.control_points_uv")
        knots = _sequence(data.get("knots"), f"{path}.knots")
        weights = _sequence(data.get("weights", []), f"{path}.weights")
        rational = data.get("rational", False)
        periodic = data.get("periodic", False)
        if not isinstance(rational, bool) or not isinstance(periodic, bool):
            raise ProfileSchemaError(f"{path}.rational and periodic must be booleans")
        result = NurbsCurveUV(
            degree=_integer(data.get("degree"), f"{path}.degree"),
            control_points_uv=tuple(
                _vec2(point, f"{path}.control_points_uv[{index}]")
                for index, point in enumerate(controls)
            ),
            knots=tuple(_finite(value, f"{path}.knots[{index}]") for index, value in enumerate(knots)),
            weights=tuple(
                _finite(value, f"{path}.weights[{index}]") for index, value in enumerate(weights)
            ),
            rational=rational,
            periodic=periodic,
            curve_id=curve_id,
            metadata=metadata,
        )
    else:
        raise ProfileSchemaError(f"{path}.type is unsupported: {curve_type!r}")

    unknown = set(data) - allowed
    if unknown:
        raise ProfileSchemaError(f"{path} has unknown fields {sorted(unknown)}")
    result.validate()
    return result


def _normal_sign(curve: Mapping[str, Any], plane: SupportPlane) -> int:
    normal = curve.get("normal")
    if not isinstance(normal, Mapping):
        return 1
    parsed = _vec3(normal, "curve.normal")
    return -1 if _dot3(parsed, plane.normal) < 0.0 else 1


def _curve_from_profile_spec(
    payload: Mapping[str, Any],
    plane: SupportPlane,
    *,
    path: str,
    planarity_tolerance: float,
) -> CurveUV:
    data = _mapping(payload, path)
    curve_type = data.get("type")
    curve_id_raw = data.get("curve")
    curve_id = str(curve_id_raw) if curve_id_raw is not None else None

    def point(key: str) -> Vec2:
        return plane.project_point(
            _vec3(data.get(key), f"{path}.{key}"), tolerance=planarity_tolerance
        )

    common_consumed = {"type", "curve"}
    if curve_type == "Line3D":
        consumed = common_consumed | {"start_point", "end_point"}
        result: CurveUV = LineCurveUV(
            start_uv=point("start_point"),
            end_uv=point("end_point"),
            curve_id=curve_id,
            metadata=_without_keys(data, consumed),
        )
    elif curve_type == "Circle3D":
        consumed = common_consumed | {"center_point", "radius", "normal"}
        result = CircleCurveUV(
            center_uv=point("center_point"),
            radius=_finite(data.get("radius"), f"{path}.radius"),
            normal_sign=_normal_sign(data, plane),
            curve_id=curve_id,
            metadata=_without_keys(data, consumed),
        )
    elif curve_type == "Arc3D":
        consumed = common_consumed | {
            "start_point",
            "end_point",
            "center_point",
            "mid_point",
            "radius",
            "normal",
            "start_angle",
            "end_angle",
            "reference_vector",
        }
        reference = data.get("reference_vector")
        result = ArcCurveUV(
            start_uv=point("start_point"),
            end_uv=point("end_point"),
            center_uv=point("center_point"),
            mid_uv=point("mid_point") if data.get("mid_point") is not None else None,
            radius=_finite(data.get("radius"), f"{path}.radius"),
            start_angle=(
                _finite(data["start_angle"], f"{path}.start_angle")
                if data.get("start_angle") is not None
                else None
            ),
            end_angle=(
                _finite(data["end_angle"], f"{path}.end_angle")
                if data.get("end_angle") is not None
                else None
            ),
            reference_uv=(
                plane.project_vector(_vec3(reference, f"{path}.reference_vector"))
                if isinstance(reference, Mapping)
                else None
            ),
            normal_sign=_normal_sign(data, plane),
            curve_id=curve_id,
            metadata=_without_keys(data, consumed),
        )
    elif curve_type == "NurbsCurve3D":
        consumed = common_consumed | {
            "degree",
            "control_points",
            "poles",
            "knots",
            "weights",
            "rational",
            "periodic",
        }
        has_control_points = "control_points" in data
        has_poles = "poles" in data
        if not has_control_points and not has_poles:
            raise ProfileSchemaError(
                f"{path} must contain control_points or poles"
            )

        parsed_control_points = (
            tuple(
                _vec3(value, f"{path}.control_points[{index}]")
                for index, value in enumerate(
                    _sequence(data["control_points"], f"{path}.control_points")
                )
            )
            if has_control_points
            else None
        )
        parsed_poles = (
            tuple(
                _vec3(value, f"{path}.poles[{index}]")
                for index, value in enumerate(_sequence(data["poles"], f"{path}.poles"))
            )
            if has_poles
            else None
        )
        if (
            parsed_control_points is not None
            and parsed_poles is not None
            and parsed_control_points != parsed_poles
        ):
            raise ProfileSchemaError(
                f"{path}.control_points and {path}.poles are inconsistent"
            )
        controls = parsed_control_points if parsed_control_points is not None else parsed_poles
        assert controls is not None  # guarded by the required-field check above
        knots = _sequence(data.get("knots"), f"{path}.knots")
        weights = _sequence(data.get("weights", []), f"{path}.weights")
        rational = data.get("rational", False)
        periodic = data.get("periodic", False)
        if not isinstance(rational, bool) or not isinstance(periodic, bool):
            raise ProfileSchemaError(f"{path}.rational and periodic must be booleans")
        result = NurbsCurveUV(
            degree=_integer(data.get("degree"), f"{path}.degree"),
            control_points_uv=tuple(
                plane.project_point(
                    value,
                    tolerance=planarity_tolerance,
                )
                for value in controls
            ),
            knots=tuple(_finite(value, f"{path}.knots[{index}]") for index, value in enumerate(knots)),
            weights=tuple(
                _finite(value, f"{path}.weights[{index}]") for index, value in enumerate(weights)
            ),
            rational=rational,
            periodic=periodic,
            curve_id=curve_id,
            metadata=_without_keys(data, consumed),
        )
    else:
        raise ProfileSchemaError(f"{path}.type is unsupported: {curve_type!r}")
    result.validate()
    return result


def _curve_to_profile_spec(curve: CurveUV, plane: SupportPlane) -> dict[str, Any]:
    result = _json_copy(curve.metadata)
    result["type"] = curve.type
    if curve.curve_id is not None:
        result["curve"] = curve.curve_id

    if isinstance(curve, LineCurveUV):
        result["start_point"] = _point_dict(plane.lift_point(curve.start_uv))
        result["end_point"] = _point_dict(plane.lift_point(curve.end_uv))
    elif isinstance(curve, CircleCurveUV):
        result["center_point"] = _point_dict(plane.lift_point(curve.center_uv))
        result["radius"] = curve.radius
        result["normal"] = _vector_dict(_mul3(float(curve.normal_sign), plane.normal))
    elif isinstance(curve, ArcCurveUV):
        result["start_point"] = _point_dict(plane.lift_point(curve.start_uv))
        result["end_point"] = _point_dict(plane.lift_point(curve.end_uv))
        result["center_point"] = _point_dict(plane.lift_point(curve.center_uv))
        if curve.mid_uv is not None:
            result["mid_point"] = _point_dict(plane.lift_point(curve.mid_uv))
        result["radius"] = curve.radius
        result["normal"] = _vector_dict(_mul3(float(curve.normal_sign), plane.normal))
        if curve.start_angle is not None:
            result["start_angle"] = curve.start_angle
        if curve.end_angle is not None:
            result["end_angle"] = curve.end_angle
        if curve.reference_uv is not None:
            result["reference_vector"] = _vector_dict(plane.lift_vector(curve.reference_uv))
    elif isinstance(curve, NurbsCurveUV):
        result.update(
            {
                "degree": curve.degree,
                # ``control_points`` is the canonical executor-facing field.
                # Input ``poles`` carries the same NURBS pole semantics and is
                # normalised to this spelling at the schema boundary.
                "control_points": [
                    _point_dict(plane.lift_point(point))
                    for point in curve.control_points_uv
                ],
                "knots": list(curve.knots),
                "weights": list(curve.weights),
                "rational": curve.rational,
                "periodic": curve.periodic,
            }
        )
    else:  # pragma: no cover - protected by the closed CurveUV union
        raise ProfileSchemaError(f"unsupported curve class: {type(curve).__name__}")
    return result


@dataclass(frozen=True)
class ProfileLoop:
    loop_id: str
    is_outer: bool
    curves: tuple[CurveUV, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, path: str = "loop") -> "ProfileLoop":
        data = _mapping(payload, path)
        allowed = {"loop_id", "is_outer", "curves", "metadata"}
        unknown = set(data) - allowed
        if unknown:
            raise ProfileSchemaError(f"{path} has unknown fields {sorted(unknown)}")
        loop_id = data.get("loop_id")
        if not isinstance(loop_id, str) or not loop_id:
            raise ProfileSchemaError(f"{path}.loop_id must be a non-empty string")
        is_outer = data.get("is_outer")
        if not isinstance(is_outer, bool):
            raise ProfileSchemaError(f"{path}.is_outer must be a boolean")
        values = _sequence(data.get("curves"), f"{path}.curves")
        result = cls(
            loop_id=loop_id,
            is_outer=is_outer,
            curves=tuple(
                _curve_from_schema_dict(value, f"{path}.curves[{index}]")
                for index, value in enumerate(values)
            ),
            metadata=_json_copy(_mapping(data.get("metadata", {}), f"{path}.metadata")),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not isinstance(self.loop_id, str) or not self.loop_id:
            raise ProfileSchemaError("loop_id must be a non-empty string")
        if not isinstance(self.is_outer, bool):
            raise ProfileSchemaError("loop.is_outer must be a boolean")
        if not self.curves:
            raise ProfileSchemaError(f"loop {self.loop_id!r} must contain at least one curve")
        for curve in self.curves:
            if not isinstance(curve, (LineCurveUV, CircleCurveUV, ArcCurveUV, NurbsCurveUV)):
                raise ProfileSchemaError(f"loop contains unsupported curve class {type(curve).__name__}")
            curve.validate()
        _json_copy(self.metadata)

    def validate_closed(self, tolerance: float = 1.0e-5) -> None:
        self.validate()
        if len(self.curves) == 1:
            curve = self.curves[0]
            if isinstance(curve, CircleCurveUV):
                return
            if isinstance(curve, NurbsCurveUV) and (
                curve.periodic
                or _distance2(curve.control_points_uv[0], curve.control_points_uv[-1]) <= tolerance
            ):
                return
            raise ProfileSchemaError(f"loop {self.loop_id!r} is not closed")

        endpoints: list[tuple[Vec2, Vec2]] = []
        for curve in self.curves:
            if isinstance(curve, (LineCurveUV, ArcCurveUV)):
                endpoints.append((curve.start_uv, curve.end_uv))
            elif isinstance(curve, NurbsCurveUV):
                endpoints.append((curve.control_points_uv[0], curve.control_points_uv[-1]))
            else:
                raise ProfileSchemaError(
                    f"Circle3D cannot be mixed with other curves in loop {self.loop_id!r}"
                )
        for index, (_start, end) in enumerate(endpoints):
            next_start = endpoints[(index + 1) % len(endpoints)][0]
            gap = _distance2(end, next_start)
            if gap > tolerance:
                raise ProfileSchemaError(
                    f"loop {self.loop_id!r} has a continuity gap {gap:.9g} after curve {index}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_id": self.loop_id,
            "is_outer": self.is_outer,
            "curves": [curve.to_dict() for curve in self.curves],
            "metadata": _json_copy(self.metadata),
        }


def _uv_ticks(point: Sequence[float], path: str) -> tuple[int, int]:
    if len(point) != 2:
        raise ProfileSchemaError(f"{path} must contain exactly two coordinates")
    try:
        return (quantize_mm(point[0]), quantize_mm(point[1]))
    except CADQuantizationError as exc:
        raise ProfileSchemaError(f"{path} cannot be represented on the CAD grid: {exc}") from exc


def _ticks_uv(point: tuple[int, int]) -> Vec2:
    return (ticks_to_mm(point[0]), ticks_to_mm(point[1]))


def _curve_endpoint_ticks(
    curve: CurveUV,
    *,
    path: str,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if isinstance(curve, (LineCurveUV, ArcCurveUV)):
        return (
            _uv_ticks(curve.start_uv, f"{path}.start_uv"),
            _uv_ticks(curve.end_uv, f"{path}.end_uv"),
        )
    if isinstance(curve, NurbsCurveUV):
        if curve.periodic:
            return None
        return (
            _uv_ticks(
                curve.control_points_uv[0],
                f"{path}.control_points_uv[0]",
            ),
            _uv_ticks(
                curve.control_points_uv[-1],
                f"{path}.control_points_uv[-1]",
            ),
        )
    return None


def _arc_from_shared_vertices(
    curve: ArcCurveUV,
    start_ticks: tuple[int, int],
    end_ticks: tuple[int, int],
) -> ArcCurveUV:
    """Materialise an Arc from its shared endpoints and one execution point."""

    middle_ticks = _uv_ticks(_arc_effective_mid(curve), "arc.mid_uv")
    start = _ticks_uv(start_ticks)
    middle = _ticks_uv(middle_ticks)
    end = _ticks_uv(end_ticks)
    ax, ay = start
    bx, by = middle
    cx, cy = end
    denominator = 2.0 * (
        ax * (by - cy) + bx * (cy - ay) + cx * (ay - by)
    )
    if not math.isfinite(denominator) or abs(denominator) <= 1.0e-15:
        raise ProfileSchemaError(
            "Arc3D start/mid/end collapse on the formal 0.001 mm grid"
        )
    a_norm = ax * ax + ay * ay
    b_norm = bx * bx + by * by
    c_norm = cx * cx + cy * cy
    center = (
        (
            a_norm * (by - cy)
            + b_norm * (cy - ay)
            + c_norm * (ay - by)
        )
        / denominator,
        (
            a_norm * (cx - bx)
            + b_norm * (ax - cx)
            + c_norm * (bx - ax)
        )
        / denominator,
    )
    radius = math.hypot(ax - center[0], ay - center[1])
    if not math.isfinite(radius) or radius <= 0.0:
        raise ProfileSchemaError("Arc3D radius collapses on the CAD grid")
    orientation = (
        (ax - center[0]) * (by - center[1])
        - (ay - center[1]) * (bx - center[0])
    )
    if abs(orientation) <= 1.0e-15:
        orientation = (
            (bx - center[0]) * (cy - center[1])
            - (by - center[1]) * (cx - center[0])
        )
    if abs(orientation) <= 1.0e-15:
        raise ProfileSchemaError(
            "Arc3D orientation collapses on the formal 0.001 mm grid"
        )
    return replace(
        curve,
        start_uv=start,
        end_uv=end,
        center_uv=center,
        mid_uv=middle,
        radius=radius,
        # With an explicit execution midpoint this sign is a derived view of
        # the canonical curve traversal, not a second orientation authority.
        normal_sign=1 if orientation > 0.0 else -1,
        start_angle=None,
        end_angle=None,
        reference_uv=None,
    )


def _reverse_curve(curve: CurveUV) -> CurveUV:
    if isinstance(curve, LineCurveUV):
        return replace(curve, start_uv=curve.end_uv, end_uv=curve.start_uv)
    if isinstance(curve, ArcCurveUV):
        # Preserve the executable middle point explicitly.  Angle/reference
        # payloads are an alternative encoding and are no longer authoritative.
        return replace(
            curve,
            start_uv=curve.end_uv,
            end_uv=curve.start_uv,
            mid_uv=_arc_effective_mid(curve),
            start_angle=None,
            end_angle=None,
            reference_uv=None,
            normal_sign=-curve.normal_sign,
        )
    if isinstance(curve, NurbsCurveUV):
        if curve.periodic:
            raise ProfileSchemaError(
                "periodic NurbsCurve3D has no safe shared-vertex canonicalization"
            )
        low = curve.knots[0]
        high = curve.knots[-1]
        return replace(
            curve,
            control_points_uv=tuple(reversed(curve.control_points_uv)),
            knots=tuple(low + high - value for value in reversed(curve.knots)),
            weights=tuple(reversed(curve.weights)),
        )
    if isinstance(curve, CircleCurveUV):
        return curve
    raise ProfileSchemaError(
        f"unsupported curve class in canonical reversal: {type(curve).__name__}"
    )


def _materialize_shared_sequence(
    curves: Sequence[CurveUV],
    *,
    path: str,
) -> tuple[CurveUV, ...]:
    endpoints: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for index, curve in enumerate(curves):
        endpoint = _curve_endpoint_ticks(curve, path=f"{path}.curves[{index}]")
        if endpoint is None:
            if isinstance(curve, NurbsCurveUV) and curve.periodic:
                raise ProfileSchemaError(
                    "periodic NurbsCurve3D has no safe shared-vertex canonicalization"
                )
            raise ProfileSchemaError(
                "Circle3D cannot be mixed with other curves in a shared loop"
            )
        endpoints.append(endpoint)
    if not endpoints:
        raise ProfileSchemaError(f"{path} has no shared-vertex curves")
    for index, (_start, end) in enumerate(endpoints):
        next_start = endpoints[(index + 1) % len(endpoints)][0]
        if end != next_start:
            raise ProfileSchemaError(
                f"{path} junction {index} disagrees on the 0.001 mm grid: "
                f"end_ticks={end}, next_start_ticks={next_start}"
            )

    vertices = [start for start, _end in endpoints]
    materialized: list[CurveUV] = []
    for index, curve in enumerate(curves):
        start_ticks = vertices[index]
        end_ticks = vertices[(index + 1) % len(vertices)]
        start = _ticks_uv(start_ticks)
        end = _ticks_uv(end_ticks)
        if isinstance(curve, LineCurveUV):
            materialized.append(replace(curve, start_uv=start, end_uv=end))
        elif isinstance(curve, ArcCurveUV):
            materialized.append(
                _arc_from_shared_vertices(curve, start_ticks, end_ticks)
            )
        elif isinstance(curve, NurbsCurveUV):
            controls = [
                _ticks_uv(
                    _uv_ticks(
                        point,
                        f"{path}.curves[{index}].control_points_uv[{point_index}]",
                    )
                )
                for point_index, point in enumerate(curve.control_points_uv)
            ]
            controls[0] = start
            controls[-1] = end
            materialized.append(
                replace(curve, control_points_uv=tuple(controls))
            )
        else:  # pragma: no cover - guarded above
            raise ProfileSchemaError(
                f"unsupported shared-vertex curve {type(curve).__name__}"
            )
    return tuple(materialized)


def _curve_tick_signature(curve: CurveUV) -> tuple[Any, ...]:
    if isinstance(curve, LineCurveUV):
        return (
            CURVE_TYPE_TO_ID[curve.type],
            _uv_ticks(curve.start_uv, "line.start_uv"),
        )
    if isinstance(curve, ArcCurveUV):
        return (
            CURVE_TYPE_TO_ID[curve.type],
            _uv_ticks(curve.start_uv, "arc.start_uv"),
            _uv_ticks(_arc_effective_mid(curve), "arc.mid_uv"),
        )
    if isinstance(curve, CircleCurveUV):
        try:
            radius_ticks = quantize_mm(curve.radius)
        except CADQuantizationError as exc:
            raise ProfileSchemaError(
                f"circle.radius cannot be represented on the CAD grid: {exc}"
            ) from exc
        return (
            CURVE_TYPE_TO_ID[curve.type],
            _uv_ticks(curve.center_uv, "circle.center_uv"),
            radius_ticks,
        )
    if isinstance(curve, NurbsCurveUV):
        if curve.periodic:
            raise ProfileSchemaError(
                "periodic NurbsCurve3D has no safe shared-vertex canonicalization"
            )
        return (
            CURVE_TYPE_TO_ID[curve.type],
            curve.degree,
            tuple(
                _uv_ticks(point, f"nurbs.control_points_uv[{index}]")
                for index, point in enumerate(curve.control_points_uv)
            ),
            tuple(float(value).hex() for value in curve.knots),
            tuple(float(value).hex() for value in curve.weights),
            curve.rational,
        )
    raise ProfileSchemaError(
        f"unsupported curve class in canonical signature: {type(curve).__name__}"
    )


def _sequence_tick_signature(curves: Sequence[CurveUV]) -> tuple[Any, ...]:
    return tuple(_curve_tick_signature(curve) for curve in curves)


def _canonicalize_shared_loop(loop: ProfileLoop, *, path: str) -> ProfileLoop:
    # Do not use the historical floating-point closure tolerance here.  The
    # shared-vertex contract has exactly one closure authority: equality of
    # signed-int64 UV ticks on the 0.001 mm grid.  ``loop.validate`` still
    # checks every primitive's intrinsic geometry before tick materialisation.
    loop.validate()
    if len(loop.curves) == 1 and isinstance(loop.curves[0], CircleCurveUV):
        curve = loop.curves[0]
        center = _ticks_uv(_uv_ticks(curve.center_uv, f"{path}.circle.center_uv"))
        try:
            radius_ticks = quantize_mm(curve.radius)
        except CADQuantizationError as exc:
            raise ProfileSchemaError(
                f"{path}.circle.radius cannot be represented on the CAD grid: {exc}"
            ) from exc
        if radius_ticks <= 0:
            raise ProfileSchemaError(
                f"{path}.circle.radius collapses on the 0.001 mm grid"
            )
        canonical_circle = replace(
            curve,
            center_uv=center,
            radius=ticks_to_mm(radius_ticks),
            normal_sign=1 if loop.is_outer else -1,
        )
        return replace(loop, curves=(canonical_circle,))
    if any(
        isinstance(curve, NurbsCurveUV) and curve.periodic
        for curve in loop.curves
    ):
        raise ProfileSchemaError(
            f"{path}: periodic NurbsCurve3D is unsupported by "
            f"{PROFILE_SHARED_VERTEX_REPRESENTATION_ID}"
        )

    forward = _materialize_shared_sequence(loop.curves, path=path)
    reversed_curves = tuple(_reverse_curve(curve) for curve in reversed(loop.curves))
    backward = _materialize_shared_sequence(reversed_curves, path=path)
    candidates: list[tuple[CurveUV, ...]] = []
    for orientation in (forward, backward):
        for shift in range(len(orientation)):
            candidates.append(orientation[shift:] + orientation[:shift])
    chosen = min(candidates, key=_sequence_tick_signature)
    return replace(loop, curves=chosen)


def _shared_loop_vertex_ticks(loop: ProfileLoop, *, path: str) -> tuple[tuple[int, int], ...]:
    if len(loop.curves) == 1 and isinstance(loop.curves[0], CircleCurveUV):
        return ()
    materialized = _materialize_shared_sequence(loop.curves, path=path)
    return tuple(
        _curve_endpoint_ticks(curve, path=f"{path}.curves[{index}]")[0]  # type: ignore[index]
        for index, curve in enumerate(materialized)
    )


@dataclass(frozen=True)
class ProfileSpec:
    profile_id: str
    sketch_id: str | None
    plane: SupportPlane
    loops: tuple[ProfileLoop, ...]
    reference_plane: dict[str, Any] | None = None
    transform: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, path: str = "profile") -> "ProfileSpec":
        data = _mapping(payload, path)
        allowed = {
            "profile_id",
            "sketch_id",
            "plane",
            "loops",
            "reference_plane",
            "transform",
            "metadata",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ProfileSchemaError(f"{path} has unknown fields {sorted(unknown)}")
        profile_id = data.get("profile_id")
        sketch_id = data.get("sketch_id")
        if not isinstance(profile_id, str) or not profile_id:
            raise ProfileSchemaError(f"{path}.profile_id must be a non-empty string")
        if sketch_id is not None and not isinstance(sketch_id, str):
            raise ProfileSchemaError(f"{path}.sketch_id must be a string or null")
        loops = _sequence(data.get("loops"), f"{path}.loops")
        reference = data.get("reference_plane")
        transform = data.get("transform")
        if reference is not None:
            reference = _json_copy(_mapping(reference, f"{path}.reference_plane"))
        if transform is not None:
            transform = _json_copy(_mapping(transform, f"{path}.transform"))
        result = cls(
            profile_id=profile_id,
            sketch_id=sketch_id,
            plane=SupportPlane.from_dict(_mapping(data.get("plane"), f"{path}.plane")),
            loops=tuple(
                ProfileLoop.from_dict(value, path=f"{path}.loops[{index}]")
                for index, value in enumerate(loops)
            ),
            reference_plane=reference,
            transform=transform,
            metadata=_json_copy(_mapping(data.get("metadata", {}), f"{path}.metadata")),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id:
            raise ProfileSchemaError("profile_id must be a non-empty string")
        if self.sketch_id is not None and not isinstance(self.sketch_id, str):
            raise ProfileSchemaError("sketch_id must be a string or null")
        self.plane.validate()
        if not self.loops:
            raise ProfileSchemaError(f"profile {self.profile_id!r} must contain at least one loop")
        loop_ids: set[str] = set()
        for loop in self.loops:
            loop.validate()
            if loop.loop_id in loop_ids:
                raise ProfileSchemaError(
                    f"profile {self.profile_id!r} has duplicate loop_id {loop.loop_id!r}"
                )
            loop_ids.add(loop.loop_id)
        if not any(loop.is_outer for loop in self.loops):
            raise ProfileSchemaError(f"profile {self.profile_id!r} requires at least one outer loop")
        _json_copy(self.reference_plane)
        _json_copy(self.transform)
        _json_copy(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "sketch_id": self.sketch_id,
            "plane": self.plane.to_dict(),
            "loops": [loop.to_dict() for loop in self.loops],
            "reference_plane": _json_copy(self.reference_plane),
            "transform": _json_copy(self.transform),
            "metadata": _json_copy(self.metadata),
        }


def _update_plane_payload(
    reference_plane: dict[str, Any] | None,
    plane: SupportPlane,
) -> dict[str, Any]:
    result = copy.deepcopy(reference_plane) if reference_plane is not None else {}
    target = result.get("plane")
    if not isinstance(target, dict):
        if result and any(key in result for key in ("origin", "normal", "u_direction", "v_direction")):
            target = result
        else:
            target = {}
            result["plane"] = target
    target["origin"] = _point_dict(plane.origin, target.get("origin"))
    target["u_direction"] = _vector_dict(plane.axis_u, target.get("u_direction"))
    target["v_direction"] = _vector_dict(plane.axis_v, target.get("v_direction"))
    target["normal"] = _vector_dict(plane.normal, target.get("normal"))
    return result


def _update_transform_payload(
    transform: dict[str, Any] | None,
    plane: SupportPlane,
) -> dict[str, Any]:
    result = copy.deepcopy(transform) if transform is not None else {}
    result["origin"] = _point_dict(plane.origin, result.get("origin"))
    result["x_axis"] = _vector_dict(plane.axis_u, result.get("x_axis"))
    result["y_axis"] = _vector_dict(plane.axis_v, result.get("y_axis"))
    result["z_axis"] = _vector_dict(plane.normal, result.get("z_axis"))
    return result


@dataclass(frozen=True)
class ProfileCapacity:
    """Hard model limits.

    The names intentionally describe the hierarchical tensor axes.  A sample
    that exceeds any limit is rejected before allocation; limits never mean
    "keep the first N".
    """

    max_profiles: int
    max_loops: int
    max_curves: int
    max_control_points: int
    max_knots: int

    # Explicit compatibility properties keep call sites readable without
    # creating two capacity contracts.
    @property
    def max_loops_per_profile(self) -> int:
        return self.max_loops

    @property
    def max_curves_per_loop(self) -> int:
        return self.max_curves

    @property
    def max_nurbs_control_points(self) -> int:
        return self.max_control_points

    @property
    def max_nurbs_knots(self) -> int:
        return self.max_knots

    def validate(self) -> None:
        for name, value in (
            ("max_profiles", self.max_profiles),
            ("max_loops", self.max_loops),
            ("max_curves", self.max_curves),
            ("max_control_points", self.max_control_points),
            ("max_knots", self.max_knots),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ProfileCapacityError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ProfileTensors:
    """One schema in fixed-capacity tensors with explicit validity masks."""

    capacity: ProfileCapacity
    profile_count: torch.Tensor
    loop_count: torch.Tensor
    loop_role: torch.Tensor
    curve_count: torch.Tensor
    curve_type: torch.Tensor
    curve_order: torch.Tensor
    profile_mask: torch.Tensor
    plane: torch.Tensor
    loop_mask: torch.Tensor
    loop_is_outer: torch.Tensor
    loop_vertex_uv: torch.Tensor
    loop_vertex_mask: torch.Tensor
    curve_mask: torch.Tensor
    curve_type_ids: torch.Tensor
    curve_geometry: torch.Tensor
    curve_geometry_mask: torch.Tensor
    curve_normal_sign: torch.Tensor
    nurbs_degree: torch.Tensor
    nurbs_rational: torch.Tensor
    nurbs_periodic: torch.Tensor
    nurbs_control_count: torch.Tensor
    nurbs_knot_count: torch.Tensor
    nurbs_control_points: torch.Tensor
    nurbs_control_mask: torch.Tensor
    nurbs_knots: torch.Tensor
    nurbs_knot_mask: torch.Tensor
    nurbs_weights: torch.Tensor
    nurbs_weight_mask: torch.Tensor

    def to_dict(self) -> dict[str, torch.Tensor]:
        """Return the public tensor dictionary consumed by datasets/models."""

        return {
            "profile_count": self.profile_count,
            "loop_count": self.loop_count,
            "loop_role": self.loop_role,
            "curve_count": self.curve_count,
            "curve_type": self.curve_type,
            "curve_order": self.curve_order,
            "profile_mask": self.profile_mask,
            "plane": self.plane,
            "loop_mask": self.loop_mask,
            "loop_is_outer": self.loop_is_outer,
            "loop_vertex_uv": self.loop_vertex_uv,
            "loop_vertex_mask": self.loop_vertex_mask,
            "curve_mask": self.curve_mask,
            "curve_type_ids": self.curve_type_ids,
            "curve_geometry": self.curve_geometry,
            "geometry": self.curve_geometry,
            "curve_geometry_mask": self.curve_geometry_mask,
            "curve_normal_sign": self.curve_normal_sign,
            "nurbs_degree": self.nurbs_degree,
            "nurbs_rational": self.nurbs_rational,
            "nurbs_periodic": self.nurbs_periodic,
            "nurbs_control_count": self.nurbs_control_count,
            "nurbs_knot_count": self.nurbs_knot_count,
            "nurbs_control_points": self.nurbs_control_points,
            "nurbs_control_mask": self.nurbs_control_mask,
            "nurbs_knots": self.nurbs_knots,
            "nurbs_knot_mask": self.nurbs_knot_mask,
            "nurbs_weights": self.nurbs_weights,
            "nurbs_weight_mask": self.nurbs_weight_mask,
        }


# A descriptive alias for downstream modules and older design notes.
TensorizedProfileSchema = ProfileTensors
ProfileTensorCapacity = ProfileCapacity


@dataclass(frozen=True)
class ProfileSchema:
    profiles: tuple[ProfileSpec, ...]
    schema: str = PROFILE_SCHEMA_ID
    source: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_profile_specs(
        cls,
        profile_specs: Sequence[Mapping[str, Any]],
        *,
        source: Mapping[str, Any] | None = None,
        support_plane: SupportPlane | Mapping[str, Any] | None = None,
        planarity_tolerance: float = 1.0e-5,
    ) -> "ProfileSchema":
        values = _sequence(profile_specs, "profile_specs")
        pointer_plane = _coerce_support_plane(support_plane) if support_plane is not None else None
        profiles: list[ProfileSpec] = []
        for profile_index, payload in enumerate(values):
            path = f"profile_specs[{profile_index}]"
            data = _mapping(payload, path)
            # Training must pass the selected pointer frame here.  Falling back
            # to the GT reference plane is reserved for data conversion and
            # exact round-trip tools, never as an implicit model condition.
            plane = pointer_plane or SupportPlane.from_profile_spec(data)
            loop_values = _sequence(data.get("loops"), f"{path}.loops")
            loops: list[ProfileLoop] = []
            for loop_index, loop_payload in enumerate(loop_values):
                loop_path = f"{path}.loops[{loop_index}]"
                loop_data = _mapping(loop_payload, loop_path)
                curve_values = _sequence(loop_data.get("profile_curves"), f"{loop_path}.profile_curves")
                raw_loop_id = loop_data.get("loop_id", loop_index)
                loops.append(
                    ProfileLoop(
                        loop_id=str(raw_loop_id),
                        is_outer=bool(loop_data.get("is_outer", False)),
                        curves=tuple(
                            _curve_from_profile_spec(
                                curve_payload,
                                plane,
                                path=f"{loop_path}.profile_curves[{curve_index}]",
                                planarity_tolerance=planarity_tolerance,
                            )
                            for curve_index, curve_payload in enumerate(curve_values)
                        ),
                        metadata=_without_keys(
                            loop_data, {"loop_id", "is_outer", "profile_curves"}
                        ),
                    )
                )
            profile_id_raw = data.get("profile_id", f"profile_{profile_index}")
            sketch_id_raw = data.get("sketch_id")
            profiles.append(
                ProfileSpec(
                    profile_id=str(profile_id_raw),
                    sketch_id=str(sketch_id_raw) if sketch_id_raw is not None else None,
                    plane=plane,
                    loops=tuple(loops),
                    reference_plane=(
                        _json_copy(data["reference_plane"])
                        if isinstance(data.get("reference_plane"), Mapping)
                        else None
                    ),
                    transform=(
                        _json_copy(data["transform"])
                        if isinstance(data.get("transform"), Mapping)
                        else None
                    ),
                    metadata=_without_keys(
                        data,
                        {"profile_id", "sketch_id", "reference_plane", "transform", "loops"},
                    ),
                )
            )
        result = cls(profiles=tuple(profiles), source=_json_copy(source or {}))
        result.validate()
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProfileSchema":
        data = _mapping(payload, "profile_schema")
        allowed = {"schema", "source", "profiles"}
        unknown = set(data) - allowed
        if unknown:
            raise ProfileSchemaError(f"profile_schema has unknown fields {sorted(unknown)}")
        schema = data.get("schema")
        if schema != PROFILE_SCHEMA_ID:
            raise ProfileSchemaError(
                f"unsupported profile schema {schema!r}; expected {PROFILE_SCHEMA_ID!r}"
            )
        profiles = _sequence(data.get("profiles"), "profile_schema.profiles")
        result = cls(
            schema=schema,
            source=_json_copy(_mapping(data.get("source", {}), "profile_schema.source")),
            profiles=tuple(
                ProfileSpec.from_dict(value, path=f"profile_schema.profiles[{index}]")
                for index, value in enumerate(profiles)
            ),
        )
        result.validate()
        return result

    @classmethod
    def from_json(cls, payload: str | bytes | bytearray) -> "ProfileSchema":
        try:
            decoded = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProfileSchemaError("invalid profile schema JSON") from exc
        return cls.from_dict(_mapping(decoded, "profile_schema"))

    @classmethod
    def load(cls, path: str | Path) -> "ProfileSchema":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def canonicalize_shared_vertices(self) -> "ProfileSchema":
        """Return the formal tick-authoritative, order-stable Profile view.

        Closed-loop junctions are compared and materialised in integer CAD
        ticks.  A junction is never averaged or repaired: legacy endpoint
        aliases must quantize to exactly the same tick pair.  Curve start/end
        fields in the returned v1 schema are compatibility views derived from
        that one shared vertex table.
        """

        # Primitive validity is independent from junction validity.  In this
        # representation junctions are checked below by exact integer-tick
        # equality, never by the legacy floating-point closure tolerance.
        self.validate()
        profiles: list[ProfileSpec] = []
        for profile_index, profile in enumerate(self.profiles):
            canonical_loops = [
                _canonicalize_shared_loop(
                    loop,
                    path=(
                        f"profiles[{profile_index}].loops[{loop_index}]"
                    ),
                )
                for loop_index, loop in enumerate(profile.loops)
            ]
            outers = [loop for loop in canonical_loops if loop.is_outer]
            inners = [loop for loop in canonical_loops if not loop.is_outer]
            if len(outers) != 1:
                raise ProfileSchemaError(
                    f"profile {profile.profile_id!r} must contain exactly one "
                    "outer loop for shared-vertex canonicalization"
                )
            inners.sort(
                key=lambda loop: (
                    _sequence_tick_signature(loop.curves),
                    loop.loop_id,
                )
            )
            profiles.append(replace(profile, loops=(outers[0], *inners)))
        result = replace(self, profiles=tuple(profiles))
        result.validate(require_closed=True)
        return result

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, torch.Tensor] | ProfileTensors,
        *,
        normalization_scale: float = 1.0,
        support_plane: SupportPlane | Mapping[str, Any] | None = None,
        profile_ids: Sequence[str] | None = None,
        sketch_ids: Sequence[str | None] | None = None,
        source: Mapping[str, Any] | None = None,
    ) -> "ProfileSchema":
        """Reconstruct and strictly validate a schema from one tensor sample.

        Padding is read only through explicit masks.  Malformed hierarchy,
        missing parameters and unknown curve ids raise ``ProfileSchemaError``;
        the method never invents a fallback primitive.
        """

        values = tensors.to_dict() if isinstance(tensors, ProfileTensors) else tensors
        data: Mapping[str, Any] = _mapping(values, "profile_tensors")
        profile_mask_value = data.get("profile_mask")
        if isinstance(profile_mask_value, torch.Tensor) and profile_mask_value.ndim == 2:
            if profile_mask_value.shape[0] != 1:
                raise ProfileSchemaError(
                    "from_tensors reconstructs one schema; slice a multi-example batch first"
                )
            data = {
                key: (value.squeeze(0) if isinstance(value, torch.Tensor) and value.shape[:1] == (1,) else value)
                for key, value in data.items()
            }
        has_loop_vertex_uv = "loop_vertex_uv" in data
        has_loop_vertex_mask = "loop_vertex_mask" in data
        if has_loop_vertex_uv != has_loop_vertex_mask:
            raise ProfileSchemaError(
                "profile_tensors must provide loop_vertex_uv and "
                "loop_vertex_mask together"
            )
        has_shared_vertices = has_loop_vertex_uv and has_loop_vertex_mask
        required = {
            "profile_mask",
            "plane",
            "loop_mask",
            "loop_is_outer",
            "curve_mask",
            "curve_type_ids",
            "curve_geometry",
            "curve_geometry_mask",
            "curve_normal_sign",
            "nurbs_degree",
            "nurbs_rational",
            "nurbs_periodic",
            "nurbs_control_points",
            "nurbs_control_mask",
            "nurbs_knots",
            "nurbs_knot_mask",
            "nurbs_weights",
            "nurbs_weight_mask",
        }
        missing = required - set(data)
        if missing:
            raise ProfileSchemaError(f"profile_tensors is missing {sorted(missing)}")
        for key in required:
            if not isinstance(data[key], torch.Tensor):
                raise ProfileSchemaError(f"profile_tensors.{key} must be a torch.Tensor")

        scale = _finite(normalization_scale, "normalization_scale")
        if scale <= 0.0:
            raise ProfileSchemaError("normalization_scale must be positive")
        pointer_plane = _coerce_support_plane(support_plane) if support_plane is not None else None
        profile_mask = data["profile_mask"]
        plane_tensor = data["plane"]
        loop_mask = data["loop_mask"]
        loop_outer = data["loop_is_outer"]
        loop_vertex_uv = data.get("loop_vertex_uv")
        loop_vertex_mask = data.get("loop_vertex_mask")
        curve_mask = data["curve_mask"]
        curve_types = data["curve_type_ids"]
        geometry = data["curve_geometry"]
        geometry_mask = data["curve_geometry_mask"]
        normal_signs = data["curve_normal_sign"]
        degrees = data["nurbs_degree"]
        rational = data["nurbs_rational"]
        periodic = data["nurbs_periodic"]
        controls = data["nurbs_control_points"]
        control_mask = data["nurbs_control_mask"]
        knots = data["nurbs_knots"]
        knot_mask = data["nurbs_knot_mask"]
        weights = data["nurbs_weights"]
        weight_mask = data["nurbs_weight_mask"]

        if profile_mask.ndim != 1:
            raise ProfileSchemaError("profile_mask must have shape [P]")
        p = profile_mask.shape[0]
        if plane_tensor.shape != (p, 4, 3):
            raise ProfileSchemaError(f"plane must have shape [{p},4,3]")
        if loop_mask.ndim != 2 or loop_mask.shape[0] != p:
            raise ProfileSchemaError("loop_mask must have shape [P,L]")
        l = loop_mask.shape[1]
        if loop_outer.shape != (p, l):
            raise ProfileSchemaError(f"loop_is_outer must have shape [{p},{l}]")
        if curve_mask.ndim != 3 or curve_mask.shape[:2] != (p, l):
            raise ProfileSchemaError("curve_mask must have shape [P,L,C]")
        c = curve_mask.shape[2]
        plc = (p, l, c)
        if has_shared_vertices:
            if not isinstance(loop_vertex_uv, torch.Tensor) or not isinstance(
                loop_vertex_mask, torch.Tensor
            ):
                raise ProfileSchemaError(
                    "loop_vertex_uv and loop_vertex_mask must be torch.Tensor"
                )
            if loop_vertex_uv.shape != (p, l, c, 2):
                raise ProfileSchemaError(
                    f"loop_vertex_uv must have shape [{p},{l},{c},2]"
                )
            if loop_vertex_mask.shape != (p, l, c):
                raise ProfileSchemaError(
                    f"loop_vertex_mask must have shape [{p},{l},{c}]"
                )
            if loop_vertex_mask.dtype != torch.bool:
                raise ProfileSchemaError("loop_vertex_mask must use torch.bool")
        if curve_types.shape != plc or normal_signs.shape != plc:
            raise ProfileSchemaError(f"curve type/sign tensors must have shape {list(plc)}")
        if geometry.shape != (*plc, len(CURVE_GEOMETRY_FIELDS)):
            raise ProfileSchemaError(
                f"curve_geometry must have shape {list(plc) + [len(CURVE_GEOMETRY_FIELDS)]}"
            )
        if geometry_mask.shape != geometry.shape:
            raise ProfileSchemaError("curve_geometry_mask must match curve_geometry")
        for name, tensor in (
            ("nurbs_degree", degrees),
            ("nurbs_rational", rational),
            ("nurbs_periodic", periodic),
        ):
            if tensor.shape != plc:
                raise ProfileSchemaError(f"{name} must have shape {list(plc)}")
        if controls.ndim != 5 or controls.shape[:3] != plc or controls.shape[-1] != 2:
            raise ProfileSchemaError("nurbs_control_points must have shape [P,L,C,Q,2]")
        q = controls.shape[3]
        if control_mask.shape != (*plc, q):
            raise ProfileSchemaError("nurbs_control_mask must have shape [P,L,C,Q]")
        if knots.ndim != 4 or knots.shape[:3] != plc:
            raise ProfileSchemaError("nurbs_knots must have shape [P,L,C,K]")
        k = knots.shape[3]
        if knot_mask.shape != (*plc, k):
            raise ProfileSchemaError("nurbs_knot_mask must have shape [P,L,C,K]")
        if weights.shape != (*plc, q) or weight_mask.shape != (*plc, q):
            raise ProfileSchemaError("NURBS weight tensors must have shape [P,L,C,Q]")

        active_profile_indices = [index for index in range(p) if bool(profile_mask[index].item())]
        if active_profile_indices != list(range(len(active_profile_indices))):
            raise ProfileSchemaError("profile_mask must be a contiguous prefix")
        if profile_ids is not None and len(profile_ids) != len(active_profile_indices):
            raise ProfileSchemaError("profile_ids length must match active profile count")
        if sketch_ids is not None and len(sketch_ids) != len(active_profile_indices):
            raise ProfileSchemaError("sketch_ids length must match active profile count")

        geometry_index = {name: index for index, name in enumerate(CURVE_GEOMETRY_FIELDS)}
        metric_fields = set(CURVE_GEOMETRY_FIELDS)

        def bool_mask(tensor: torch.Tensor, indices: tuple[int, ...]) -> bool:
            return bool(tensor[indices].item())

        def scalar(tensor: torch.Tensor, indices: tuple[int, ...], path: str) -> float:
            return _finite(tensor[indices].detach().cpu().item(), path)

        def scaled_scalar(
            tensor: torch.Tensor,
            indices: tuple[int, ...],
            path: str,
        ) -> float:
            """Invert normalization in the tensor's own numeric contract.

            Extracting a float32 value with ``item()`` first and multiplying
            it by a Python float64 scale preserves the normalized quotient's
            few-micron rounding residue.  CAD topology is sensitive to that
            residue.  The encoder divided into the tensor dtype, so the
            inverse multiply must round in the same dtype before conversion
            to a kernel-facing Python float.
            """

            return denormalize_cad_tensor_scalar(
                tensor[indices],
                scale,
                path=path,
            )

        def geometry_value(
            pi: int,
            li: int,
            ci: int,
            name: str,
            *,
            required_value: bool = True,
        ) -> float | None:
            gi = geometry_index[name]
            if not bool_mask(geometry_mask, (pi, li, ci, gi)):
                if required_value:
                    raise ProfileSchemaError(
                        f"active curve [{pi},{li},{ci}] is missing geometry field {name!r}"
                    )
                return None
            path = f"curve[{pi},{li},{ci}].{name}"
            if name in metric_fields:
                return scaled_scalar(geometry, (pi, li, ci, gi), path)
            return scalar(geometry, (pi, li, ci, gi), path)

        def uv(pi: int, li: int, ci: int, prefix: str, *, required_value: bool = True) -> Vec2 | None:
            u = geometry_value(pi, li, ci, f"{prefix}_u", required_value=required_value)
            v = geometry_value(pi, li, ci, f"{prefix}_v", required_value=required_value)
            if u is None and v is None:
                return None
            if u is None or v is None:
                raise ProfileSchemaError(
                    f"curve [{pi},{li},{ci}] has only one component of {prefix}_uv"
                )
            return (u, v)

        def active_values(
            tensor: torch.Tensor,
            pi: int,
            li: int,
            ci: int,
            axis_size: int,
            path: str,
        ) -> list[int]:
            indices = [
                index for index in range(axis_size) if bool(tensor[pi, li, ci, index].item())
            ]
            if indices and indices != list(range(len(indices))):
                raise ProfileSchemaError(f"{path} mask must be a contiguous prefix")
            return indices

        profiles: list[ProfileSpec] = []
        for active_index, pi in enumerate(active_profile_indices):
            origin = tuple(
                scaled_scalar(
                    plane_tensor,
                    (pi, 0, axis),
                    f"plane[{pi}].origin[{axis}]",
                )
                for axis in range(3)
            )
            axis_u = tuple(
                scalar(plane_tensor, (pi, 1, axis), f"plane[{pi}].axis_u[{axis}]")
                for axis in range(3)
            )
            axis_v = tuple(
                scalar(plane_tensor, (pi, 2, axis), f"plane[{pi}].axis_v[{axis}]")
                for axis in range(3)
            )
            normal = tuple(
                scalar(plane_tensor, (pi, 3, axis), f"plane[{pi}].normal[{axis}]")
                for axis in range(3)
            )
            if pointer_plane is not None:
                _require_support_plane_match(
                    origin=origin,
                    axis_u=axis_u,
                    axis_v=axis_v,
                    normal=normal,
                    expected=pointer_plane,
                    path=f"plane[{pi}]",
                )
                support = pointer_plane
            else:
                support = SupportPlane.canonical(
                    origin=origin, axis_u=axis_u, axis_v=axis_v, normal=normal
                )
            loops: list[ProfileLoop] = []
            active_loop_indices = [
                index
                for index in range(l)
                if bool(loop_mask[pi, index].item())
            ]
            if active_loop_indices != list(range(len(active_loop_indices))):
                raise ProfileSchemaError(
                    f"loop_mask[{pi}] must be a contiguous prefix"
                )
            for li in range(l):
                loop_active = bool(loop_mask[pi, li].item())
                if not loop_active:
                    if bool(curve_mask[pi, li].any().item()):
                        raise ProfileSchemaError(f"inactive loop [{pi},{li}] contains active curves")
                    continue
                curves: list[CurveUV] = []
                active_curve_indices = [
                    index
                    for index in range(c)
                    if bool(curve_mask[pi, li, index].item())
                ]
                if active_curve_indices != list(range(len(active_curve_indices))):
                    raise ProfileSchemaError(
                        f"curve_mask[{pi},{li}] must be a contiguous prefix"
                    )
                for ci in range(c):
                    if not bool(curve_mask[pi, li, ci].item()):
                        continue
                    type_id = int(curve_types[pi, li, ci].item())
                    curve_type = CURVE_ID_TO_TYPE.get(type_id)
                    if curve_type in {None, "<pad>"}:
                        raise ProfileSchemaError(
                            f"active curve [{pi},{li},{ci}] has invalid type id {type_id}"
                        )
                    sign_token = int(normal_signs[pi, li, ci].item())
                    if sign_token not in {0, 1}:
                        raise ProfileSchemaError(
                            f"active curve [{pi},{li},{ci}] has invalid normal-sign token {sign_token}"
                        )
                    sign = 1 if sign_token == 1 else -1
                    if curve_type == "Line3D":
                        curves.append(
                            LineCurveUV(
                                start_uv=uv(pi, li, ci, "start"),  # type: ignore[arg-type]
                                end_uv=uv(pi, li, ci, "end"),  # type: ignore[arg-type]
                            )
                        )
                    elif curve_type == "Circle3D":
                        curves.append(
                            CircleCurveUV(
                                center_uv=uv(pi, li, ci, "center"),  # type: ignore[arg-type]
                                radius=geometry_value(pi, li, ci, "radius"),  # type: ignore[arg-type]
                                normal_sign=sign,
                            )
                        )
                    elif curve_type == "Arc3D":
                        curves.append(
                            ArcCurveUV(
                                start_uv=uv(pi, li, ci, "start"),  # type: ignore[arg-type]
                                end_uv=uv(pi, li, ci, "end"),  # type: ignore[arg-type]
                                center_uv=uv(pi, li, ci, "center"),  # type: ignore[arg-type]
                                mid_uv=uv(pi, li, ci, "mid"),
                                radius=geometry_value(pi, li, ci, "radius"),  # type: ignore[arg-type]
                                normal_sign=sign,
                            )
                        )
                    elif curve_type == "NurbsCurve3D":
                        control_indices = active_values(
                            control_mask,
                            pi,
                            li,
                            ci,
                            q,
                            f"nurbs_control[{pi},{li},{ci}]",
                        )
                        knot_indices = active_values(
                            knot_mask, pi, li, ci, k, f"nurbs_knot[{pi},{li},{ci}]"
                        )
                        weight_indices = active_values(
                            weight_mask, pi, li, ci, q, f"nurbs_weight[{pi},{li},{ci}]"
                        )
                        if weight_indices and len(weight_indices) != len(control_indices):
                            raise ProfileSchemaError(
                                f"NURBS [{pi},{li},{ci}] weight count must match controls"
                            )
                        curves.append(
                            NurbsCurveUV(
                                degree=int(degrees[pi, li, ci].item()),
                                control_points_uv=tuple(
                                    (
                                        scaled_scalar(
                                            controls,
                                            (pi, li, ci, index, 0),
                                            f"nurbs_control[{pi},{li},{ci},{index},0]",
                                        ),
                                        scaled_scalar(
                                            controls,
                                            (pi, li, ci, index, 1),
                                            f"nurbs_control[{pi},{li},{ci},{index},1]",
                                        ),
                                    )
                                    for index in control_indices
                                ),
                                knots=tuple(
                                    scalar(
                                        knots,
                                        (pi, li, ci, index),
                                        f"nurbs_knots[{pi},{li},{ci},{index}]",
                                    )
                                    for index in knot_indices
                                ),
                                weights=tuple(
                                    scalar(
                                        weights,
                                        (pi, li, ci, index),
                                        f"nurbs_weights[{pi},{li},{ci},{index}]",
                                    )
                                    for index in weight_indices
                                ),
                                rational=bool(rational[pi, li, ci].item()),
                                periodic=bool(periodic[pi, li, ci].item()),
                            )
                        )
                loops.append(
                    ProfileLoop(
                        loop_id=str(li),
                        is_outer=bool(loop_outer[pi, li].item()),
                        curves=tuple(curves),
                    )
                )
            profile_id = (
                str(profile_ids[active_index])
                if profile_ids is not None
                else f"predicted_profile_{active_index}"
            )
            sketch_id = (
                sketch_ids[active_index]
                if sketch_ids is not None
                else f"predicted_sketch_{active_index}"
            )
            profiles.append(
                ProfileSpec(
                    profile_id=profile_id,
                    sketch_id=sketch_id,
                    plane=support,
                    loops=tuple(loops),
                )
            )

        # Reject child masks beneath inactive profile slots.
        for pi in range(p):
            if not bool(profile_mask[pi].item()) and (
                bool(loop_mask[pi].any().item()) or bool(curve_mask[pi].any().item())
            ):
                raise ProfileSchemaError(f"inactive profile slot {pi} contains active children")

        result = cls(profiles=tuple(profiles), source=_json_copy(source or {}))
        result.validate()

        if has_shared_vertices:
            assert isinstance(loop_vertex_uv, torch.Tensor)
            assert isinstance(loop_vertex_mask, torch.Tensor)
            for pi in range(p):
                expected_loops = (
                    result.profiles[pi].loops
                    if pi < len(result.profiles)
                    else ()
                )
                for li in range(l):
                    expected_vertices = (
                        _shared_loop_vertex_ticks(
                            expected_loops[li],
                            path=f"profiles[{pi}].loops[{li}]",
                        )
                        if li < len(expected_loops)
                        else ()
                    )
                    for vi in range(c):
                        observed_active = bool(
                            loop_vertex_mask[pi, li, vi].item()
                        )
                        expected_active = vi < len(expected_vertices)
                        if observed_active != expected_active:
                            raise ProfileSchemaError(
                                "loop_vertex_mask is not the deterministic "
                                f"shared-vertex mask at [{pi},{li},{vi}]"
                            )
                        if expected_active:
                            observed_ticks: list[int] = []
                            for axis in range(2):
                                value_mm = scaled_scalar(
                                    loop_vertex_uv,
                                    (pi, li, vi, axis),
                                    f"loop_vertex_uv[{pi},{li},{vi},{axis}]",
                                )
                                try:
                                    observed_ticks.append(quantize_mm(value_mm))
                                except CADQuantizationError as exc:
                                    raise ProfileSchemaError(
                                        "loop_vertex_uv cannot be quantized at "
                                        f"[{pi},{li},{vi},{axis}]: {exc}"
                                    ) from exc
                            observed = (observed_ticks[0], observed_ticks[1])
                            if observed != expected_vertices[vi]:
                                raise ProfileSchemaError(
                                    "derived legacy endpoints disagree with "
                                    "authoritative shared vertex at "
                                    f"[{pi},{li},{vi}]: legacy_ticks="
                                    f"{expected_vertices[vi]}, shared_ticks={observed}"
                                )
                        elif loop_vertex_uv[pi, li, vi].abs().gt(1.0e-7).any():
                            raise ProfileSchemaError(
                                "inactive loop_vertex_uv padding must be zero at "
                                f"[{pi},{li},{vi}]"
                            )
        canonical = result.canonicalize_shared_vertices()
        return canonical

    def validate(self, *, require_closed: bool = False, closure_tolerance: float = 1.0e-5) -> None:
        if self.schema != PROFILE_SCHEMA_ID:
            raise ProfileSchemaError(f"schema must be {PROFILE_SCHEMA_ID!r}")
        if not self.profiles:
            raise ProfileSchemaError("profile schema must contain at least one profile")
        identities: set[tuple[str | None, str]] = set()
        for profile in self.profiles:
            profile.validate()
            identity = (profile.sketch_id, profile.profile_id)
            if identity in identities:
                raise ProfileSchemaError(f"duplicate profile identity {identity!r}")
            identities.add(identity)
            if require_closed:
                for loop in profile.loops:
                    loop.validate_closed(closure_tolerance)
        _json_copy(self.source)

    def validate_closed(self, tolerance: float = 1.0e-5) -> None:
        self.validate(require_closed=True, closure_tolerance=tolerance)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema": self.schema,
            "source": _json_copy(self.source),
            "profiles": [profile.to_dict() for profile in self.profiles],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, allow_nan=False, indent=indent, sort_keys=False
        )

    def save(self, path: str | Path, *, indent: int | None = 2) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")

    def to_profile_specs(self) -> list[dict[str, Any]]:
        self.validate()
        specs: list[dict[str, Any]] = []
        for profile in self.profiles:
            payload = _json_copy(profile.metadata)
            payload["profile_id"] = profile.profile_id
            if profile.sketch_id is not None:
                payload["sketch_id"] = profile.sketch_id
            if (
                profile.metadata.get(FUSION_PROFILE_COORDINATE_MARKER)
                == FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
                and profile.reference_plane is not None
            ):
                # Keep the Fusion reference entity as semantic provenance.
                # The actual geometry frame is carried by transform below.
                payload["reference_plane"] = _json_copy(profile.reference_plane)
            else:
                payload["reference_plane"] = _update_plane_payload(
                    profile.reference_plane, profile.plane
                )
            # The compiler receives an explicit pointer-frame transform even
            # when the source Fusion profile omitted one.  This prevents any
            # executor-side fallback to GT sketch orientation.
            payload["transform"] = _update_transform_payload(profile.transform, profile.plane)
            payload["loops"] = []
            for loop in profile.loops:
                loop_payload = _json_copy(loop.metadata)
                loop_payload["loop_id"] = loop.loop_id
                loop_payload["is_outer"] = loop.is_outer
                loop_payload["profile_curves"] = [
                    _curve_to_profile_spec(curve, profile.plane) for curve in loop.curves
                ]
                payload["loops"].append(loop_payload)
            specs.append(payload)
        return specs

    def reframe(
        self,
        support_plane: SupportPlane | Mapping[str, Any],
        *,
        planarity_tolerance: float = 1.0e-5,
    ) -> "ProfileSchema":
        """Express all profiles in the selected pointer frame."""

        return ProfileSchema.from_profile_specs(
            self.to_profile_specs(),
            source=self.source,
            support_plane=_coerce_support_plane(support_plane),
            planarity_tolerance=planarity_tolerance,
        )

    def _check_capacity(self, capacity: ProfileCapacity) -> None:
        validate_capacity = getattr(capacity, "validate", None)
        if callable(validate_capacity):
            validate_capacity()
        for name in (
            "max_profiles",
            "max_loops_per_profile",
            "max_curves_per_loop",
            "max_nurbs_control_points",
            "max_nurbs_knots",
        ):
            if not hasattr(capacity, name):
                raise ProfileCapacityError(f"capacity is missing required field {name}")
        violations: list[str] = []
        if len(self.profiles) > capacity.max_profiles:
            violations.append(
                f"profiles={len(self.profiles)} > max_profiles={capacity.max_profiles}"
            )
        for profile_index, profile in enumerate(self.profiles):
            if len(profile.loops) > capacity.max_loops_per_profile:
                violations.append(
                    f"profile[{profile_index}].loops={len(profile.loops)} > "
                    f"max_loops={capacity.max_loops}"
                )
            for loop_index, loop in enumerate(profile.loops):
                if len(loop.curves) > capacity.max_curves_per_loop:
                    violations.append(
                        f"profile[{profile_index}].loop[{loop_index}].curves={len(loop.curves)} > "
                        f"max_curves={capacity.max_curves}"
                    )
                for curve_index, curve in enumerate(loop.curves):
                    if not isinstance(curve, NurbsCurveUV):
                        continue
                    if len(curve.control_points_uv) > capacity.max_nurbs_control_points:
                        violations.append(
                            f"profile[{profile_index}].loop[{loop_index}].curve[{curve_index}]."
                            f"control_points={len(curve.control_points_uv)} > "
                            f"max_control_points={capacity.max_control_points}"
                        )
                    if len(curve.knots) > capacity.max_nurbs_knots:
                        violations.append(
                            f"profile[{profile_index}].loop[{loop_index}].curve[{curve_index}]."
                            f"knots={len(curve.knots)} > max_knots={capacity.max_knots}"
                        )
        if violations:
            raise ProfileCapacityError(
                "profile schema exceeds model capacity; no data was truncated: " + "; ".join(violations)
            )

    def _tensor_bundle(
        self,
        capacity: ProfileCapacity,
        *,
        normalization_scale: float = 1.0,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> ProfileTensors:
        """Convert a complete schema to masked model tensors without clipping."""

        # Preserve the public no-truncation contract: capacity overflow is
        # diagnosed before any representation-specific canonicalization.
        self._check_capacity(capacity)
        canonical = self.canonicalize_shared_vertices()
        canonical._check_capacity(capacity)
        scale = _finite(normalization_scale, "normalization_scale")
        if scale <= 0.0:
            raise ProfileSchemaError("normalization_scale must be positive")
        p = capacity.max_profiles
        l = capacity.max_loops_per_profile
        c = capacity.max_curves_per_loop
        q = capacity.max_nurbs_control_points
        k = capacity.max_nurbs_knots
        g = len(CURVE_GEOMETRY_FIELDS)

        profile_count = torch.tensor(
            len(canonical.profiles), dtype=torch.long, device=device
        )
        loop_count = torch.zeros(p, dtype=torch.long, device=device)
        loop_role = torch.zeros((p, l), dtype=torch.long, device=device)
        curve_count = torch.zeros((p, l), dtype=torch.long, device=device)
        curve_type = torch.zeros((p, l, c), dtype=torch.long, device=device)
        curve_order = torch.zeros((p, l, c), dtype=torch.long, device=device)
        profile_mask = torch.zeros(p, dtype=torch.bool, device=device)
        plane = torch.zeros((p, 4, 3), dtype=dtype, device=device)
        loop_mask = torch.zeros((p, l), dtype=torch.bool, device=device)
        loop_is_outer = torch.zeros((p, l), dtype=torch.bool, device=device)
        loop_vertex_uv = torch.zeros((p, l, c, 2), dtype=dtype, device=device)
        loop_vertex_mask = torch.zeros((p, l, c), dtype=torch.bool, device=device)
        curve_mask = torch.zeros((p, l, c), dtype=torch.bool, device=device)
        curve_type_ids = torch.zeros((p, l, c), dtype=torch.long, device=device)
        curve_geometry = torch.zeros((p, l, c, g), dtype=dtype, device=device)
        curve_geometry_mask = torch.zeros((p, l, c, g), dtype=torch.bool, device=device)
        # Public discrete token: 0 means -normal, 1 means +normal.  Inactive
        # slots are excluded by curve_count, so zero remains canonical padding.
        curve_normal_sign = torch.zeros((p, l, c), dtype=torch.long, device=device)
        nurbs_degree = torch.zeros((p, l, c), dtype=torch.long, device=device)
        nurbs_rational = torch.zeros((p, l, c), dtype=torch.bool, device=device)
        nurbs_periodic = torch.zeros((p, l, c), dtype=torch.bool, device=device)
        nurbs_control_count = torch.zeros((p, l, c), dtype=torch.long, device=device)
        nurbs_knot_count = torch.zeros((p, l, c), dtype=torch.long, device=device)
        nurbs_control_points = torch.zeros((p, l, c, q, 2), dtype=dtype, device=device)
        nurbs_control_mask = torch.zeros((p, l, c, q), dtype=torch.bool, device=device)
        nurbs_knots = torch.zeros((p, l, c, k), dtype=dtype, device=device)
        nurbs_knot_mask = torch.zeros((p, l, c, k), dtype=torch.bool, device=device)
        nurbs_weights = torch.zeros((p, l, c, q), dtype=dtype, device=device)
        nurbs_weight_mask = torch.zeros((p, l, c, q), dtype=torch.bool, device=device)
        geometry_index = {name: index for index, name in enumerate(CURVE_GEOMETRY_FIELDS)}

        def set_geometry(
            pi: int,
            li: int,
            ci: int,
            name: str,
            value: float,
            *,
            metric: bool = False,
        ) -> None:
            index = geometry_index[name]
            # Keep normalization in the requested tensor dtype.  Performing
            # the division as a Python float and only then assigning to a
            # float32 tensor can differ by one ULP from loop_vertex_uv, whose
            # normalization is tensor arithmetic.
            encoded = torch.as_tensor(value, dtype=dtype, device=device)
            curve_geometry[pi, li, ci, index] = (
                encoded / scale if metric else encoded
            )
            curve_geometry_mask[pi, li, ci, index] = True

        def set_uv(pi: int, li: int, ci: int, prefix: str, value: Vec2) -> None:
            set_geometry(pi, li, ci, f"{prefix}_u", value[0], metric=True)
            set_geometry(pi, li, ci, f"{prefix}_v", value[1], metric=True)

        with torch.no_grad():
            for pi, profile in enumerate(canonical.profiles):
                profile_mask[pi] = True
                loop_count[pi] = len(profile.loops)
                plane[pi, 0] = torch.as_tensor(profile.plane.origin, dtype=dtype, device=device) / scale
                plane[pi, 1] = torch.as_tensor(profile.plane.axis_u, dtype=dtype, device=device)
                plane[pi, 2] = torch.as_tensor(profile.plane.axis_v, dtype=dtype, device=device)
                plane[pi, 3] = torch.as_tensor(profile.plane.normal, dtype=dtype, device=device)
                for li, loop in enumerate(profile.loops):
                    loop_mask[pi, li] = True
                    loop_is_outer[pi, li] = loop.is_outer
                    loop_role[pi, li] = 0 if loop.is_outer else 1
                    curve_count[pi, li] = len(loop.curves)
                    shared_vertices = _shared_loop_vertex_ticks(
                        loop,
                        path=f"profiles[{pi}].loops[{li}]",
                    )
                    for vertex_index, vertex_ticks in enumerate(shared_vertices):
                        loop_vertex_uv[pi, li, vertex_index] = (
                            torch.as_tensor(
                                _ticks_uv(vertex_ticks),
                                dtype=dtype,
                                device=device,
                            )
                            / scale
                        )
                        loop_vertex_mask[pi, li, vertex_index] = True
                    for ci, curve in enumerate(loop.curves):
                        curve_mask[pi, li, ci] = True
                        curve_type_ids[pi, li, ci] = CURVE_TYPE_TO_ID[curve.type]
                        curve_type[pi, li, ci] = CURVE_TYPE_TO_ID[curve.type] - 1
                        curve_order[pi, li, ci] = ci
                        if not isinstance(curve, (CircleCurveUV, ArcCurveUV)):
                            curve_normal_sign[pi, li, ci] = 0
                        if isinstance(curve, LineCurveUV):
                            set_uv(pi, li, ci, "start", curve.start_uv)
                            set_uv(pi, li, ci, "end", curve.end_uv)
                        elif isinstance(curve, CircleCurveUV):
                            set_uv(pi, li, ci, "center", curve.center_uv)
                            set_geometry(pi, li, ci, "radius", curve.radius, metric=True)
                            curve_normal_sign[pi, li, ci] = 1 if curve.normal_sign > 0 else 0
                        elif isinstance(curve, ArcCurveUV):
                            set_uv(pi, li, ci, "start", curve.start_uv)
                            set_uv(pi, li, ci, "end", curve.end_uv)
                            set_uv(pi, li, ci, "center", curve.center_uv)
                            set_uv(pi, li, ci, "mid", _arc_effective_mid(curve))
                            set_geometry(pi, li, ci, "radius", curve.radius, metric=True)
                            curve_normal_sign[pi, li, ci] = 1 if curve.normal_sign > 0 else 0
                        elif isinstance(curve, NurbsCurveUV):
                            nurbs_degree[pi, li, ci] = curve.degree
                            nurbs_rational[pi, li, ci] = curve.rational
                            nurbs_periodic[pi, li, ci] = curve.periodic
                            control_count = len(curve.control_points_uv)
                            knot_count = len(curve.knots)
                            nurbs_control_count[pi, li, ci] = control_count
                            nurbs_knot_count[pi, li, ci] = knot_count
                            nurbs_control_points[pi, li, ci, :control_count] = torch.as_tensor(
                                curve.control_points_uv, dtype=dtype, device=device
                            ) / scale
                            nurbs_control_mask[pi, li, ci, :control_count] = True
                            nurbs_knots[pi, li, ci, :knot_count] = torch.as_tensor(
                                curve.knots, dtype=dtype, device=device
                            )
                            nurbs_knot_mask[pi, li, ci, :knot_count] = True
                            if curve.rational:
                                nurbs_weights[pi, li, ci, :control_count] = torch.as_tensor(
                                    curve.weights, dtype=dtype, device=device
                                )
                                nurbs_weight_mask[pi, li, ci, :control_count] = True

                    # loop_vertex_uv is the sole v5 junction authority.  The
                    # historical Line/Arc endpoint slots and non-periodic
                    # NURBS endpoint control points are derived views, so copy
                    # them from that tensor rather than independently
                    # re-normalizing the same CAD ticks.  Besides enforcing
                    # the representation contract, this prevents a one-ULP
                    # disagreement at non-trivial normalization scales.
                    if shared_vertices:
                        vertex_count = len(shared_vertices)
                        for ci, curve in enumerate(loop.curves):
                            start_vertex = loop_vertex_uv[pi, li, ci]
                            end_vertex = loop_vertex_uv[
                                pi, li, (ci + 1) % vertex_count
                            ]
                            if isinstance(curve, (LineCurveUV, ArcCurveUV)):
                                curve_geometry[
                                    pi, li, ci, geometry_index["start_u"]
                                ] = start_vertex[0]
                                curve_geometry[
                                    pi, li, ci, geometry_index["start_v"]
                                ] = start_vertex[1]
                                curve_geometry[
                                    pi, li, ci, geometry_index["end_u"]
                                ] = end_vertex[0]
                                curve_geometry[
                                    pi, li, ci, geometry_index["end_v"]
                                ] = end_vertex[1]
                            elif isinstance(curve, NurbsCurveUV):
                                control_count = len(curve.control_points_uv)
                                nurbs_control_points[pi, li, ci, 0] = start_vertex
                                nurbs_control_points[
                                    pi, li, ci, control_count - 1
                                ] = end_vertex

        return ProfileTensors(
            capacity=capacity,
            profile_count=profile_count,
            loop_count=loop_count,
            loop_role=loop_role,
            curve_count=curve_count,
            curve_type=curve_type,
            curve_order=curve_order,
            profile_mask=profile_mask,
            plane=plane,
            loop_mask=loop_mask,
            loop_is_outer=loop_is_outer,
            loop_vertex_uv=loop_vertex_uv,
            loop_vertex_mask=loop_vertex_mask,
            curve_mask=curve_mask,
            curve_type_ids=curve_type_ids,
            curve_geometry=curve_geometry,
            curve_geometry_mask=curve_geometry_mask,
            curve_normal_sign=curve_normal_sign,
            nurbs_degree=nurbs_degree,
            nurbs_rational=nurbs_rational,
            nurbs_periodic=nurbs_periodic,
            nurbs_control_count=nurbs_control_count,
            nurbs_knot_count=nurbs_knot_count,
            nurbs_control_points=nurbs_control_points,
            nurbs_control_mask=nurbs_control_mask,
            nurbs_knots=nurbs_knots,
            nurbs_knot_mask=nurbs_knot_mask,
            nurbs_weights=nurbs_weights,
            nurbs_weight_mask=nurbs_weight_mask,
        )

    def tensorize(
        self,
        capacity: ProfileCapacity,
        *,
        normalization_scale: float = 1.0,
        support_plane: SupportPlane | Mapping[str, Any] | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return model tensors in the selected pointer frame.

        Training code should always provide ``support_plane`` from the selected
        pointer entity.  Omitting it retains the schema frame for standalone GT
        conversion/round-trip tools.
        """

        schema = self.reframe(support_plane) if support_plane is not None else self
        return schema._tensor_bundle(
            capacity,
            normalization_scale=normalization_scale,
            dtype=dtype,
            device=device,
        ).to_dict()

    # Conventional naming used by dataset code.
    to_tensors = tensorize


__all__ = [
    "PROFILE_SCHEMA_ID",
    "PROFILE_SHARED_VERTEX_REPRESENTATION_ID",
    "PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT",
    "PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256",
    "SUPPORTED_CURVE_TYPES",
    "CURVE_TYPE_TO_ID",
    "CURVE_ID_TO_TYPE",
    "CURVE_GEOMETRY_FIELDS",
    "ProfileSchemaError",
    "ProfileCapacityError",
    "denormalize_cad_tensor_scalar",
    "SupportPlane",
    "LineCurveUV",
    "CircleCurveUV",
    "ArcCurveUV",
    "NurbsCurveUV",
    "CurveUV",
    "ProfileLoop",
    "ProfileSpec",
    "ProfileTensorCapacity",
    "ProfileCapacity",
    "ProfileTensors",
    "TensorizedProfileSchema",
    "ProfileSchema",
]
