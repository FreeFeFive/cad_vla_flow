"""Strict Fusion sketch-local to CAD model-space Profile conversion.

Fusion 360 Reconstruction JSON stores Profile curve geometry in the owning
Sketch's local coordinate system.  ``Sketch.transform`` is the authoritative
rigid transform from that local frame to model space.  The reference plane is
retained as semantic CAD provenance; it is not a replacement for the Sketch
transform and must not be used to interpret local curve points.

This module is the single raw-data boundary for that conversion.  It performs
exactly one local-cm -> model-cm rigid transform followed by the dataset's
cm -> mm unit conversion.  Converted payloads carry a content-addressed marker
so accidental double conversion fails closed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
import math
from typing import Any


FUSION_CENTIMETER_TO_STEP_MILLIMETER = 10.0
FUSION_PROFILE_COORDINATE_CONTRACT_SCHEMA = (
    "cad_vla_flow.fusion_profile_coordinate_contract.v1"
)
FUSION_PROFILE_COORDINATE_CONTRACT: dict[str, object] = {
    "schema": FUSION_PROFILE_COORDINATE_CONTRACT_SCHEMA,
    "source": {
        "curve_point_space": "sketch_local",
        "length_unit": "cm",
        "frame_authority": "sketch.transform",
    },
    "transform": {
        "point": "origin + x_axis*x + y_axis*y + z_axis*z",
        "vector": "x_axis*x + y_axis*y + z_axis*z",
        "rigid_right_handed_required": True,
        "translation_applies_to_vectors": False,
    },
    "output": {
        "curve_point_space": "model",
        "length_unit": "mm",
        "profile_geometry_plane_authority": "sketch.transform",
        "reference_plane_semantics": "semantic_reference_only",
    },
    "failure_policy": {
        "missing_transform": "reject",
        "malformed_transform": "reject",
        "non_rigid_transform": "reject",
        "double_conversion": "reject",
        "off_local_sketch_plane_point": "reject",
    },
}


def _canonical_sha256(value: Mapping[str, object]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


FUSION_PROFILE_COORDINATE_CONTRACT_SHA256 = _canonical_sha256(
    FUSION_PROFILE_COORDINATE_CONTRACT
)
FUSION_PROFILE_COORDINATE_MARKER = "fusion_profile_coordinate_contract_sha256"
FUSION_PROFILE_OUTPUT_SPACE = "model_space_mm"

_POINT_KEYS = {
    "origin",
    "start_point",
    "mid_point",
    "end_point",
    "center_point",
    "control_points",
    "fit_points",
    "poles",
}
_VECTOR_KEYS = {"normal", "reference_vector"}
_LENGTH_KEYS = {"radius", "major_radius", "minor_radius"}
_AXIS_KEYS = ("x_axis", "y_axis", "z_axis")
_RIGID_TOLERANCE = 1.0e-6
_LOCAL_PLANE_TOLERANCE_CM = 1.0e-7


class FusionProfileFrameError(ValueError):
    """Raised when a raw Fusion Profile violates its coordinate contract."""


def _finite_number(value: object, path: str) -> float:
    if isinstance(value, bool):
        raise FusionProfileFrameError(f"{path} must be a finite number, not bool")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise FusionProfileFrameError(f"{path} must be a finite number") from exc
    if not math.isfinite(result):
        raise FusionProfileFrameError(f"{path} must be finite")
    return result


def _xyz(value: object, path: str) -> tuple[float, float, float]:
    if not isinstance(value, Mapping):
        raise FusionProfileFrameError(f"{path} must be an x/y/z object")
    missing = [axis for axis in ("x", "y", "z") if axis not in value]
    if missing:
        raise FusionProfileFrameError(f"{path} is missing {missing}")
    return tuple(
        _finite_number(value[axis], f"{path}.{axis}")
        for axis in ("x", "y", "z")
    )  # type: ignore[return-value]


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(left, right, strict=True))


def _norm(value: Sequence[float]) -> float:
    return math.sqrt(_dot(value, value))


def _cross(
    left: Sequence[float], right: Sequence[float]
) -> tuple[float, float, float]:
    return (
        float(left[1]) * float(right[2]) - float(left[2]) * float(right[1]),
        float(left[2]) * float(right[0]) - float(left[0]) * float(right[2]),
        float(left[0]) * float(right[1]) - float(left[1]) * float(right[0]),
    )


def _validated_transform(
    profile: Mapping[str, Any], path: str
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    transform = profile.get("transform")
    if not isinstance(transform, Mapping):
        raise FusionProfileFrameError(
            f"{path}.transform is required for Fusion sketch-local Profile geometry"
        )
    origin = _xyz(transform.get("origin"), f"{path}.transform.origin")
    axes = tuple(
        _xyz(transform.get(key), f"{path}.transform.{key}")
        for key in _AXIS_KEYS
    )
    for key, axis in zip(_AXIS_KEYS, axes, strict=True):
        error = abs(_norm(axis) - 1.0)
        if error > _RIGID_TOLERANCE:
            raise FusionProfileFrameError(
                f"{path}.transform.{key} is not unit length: error={error:.9g}"
            )
    for left_index, right_index in ((0, 1), (0, 2), (1, 2)):
        product = abs(_dot(axes[left_index], axes[right_index]))
        if product > _RIGID_TOLERANCE:
            raise FusionProfileFrameError(
                f"{path}.transform axes are not orthogonal: dot={product:.9g}"
            )
    handedness = _dot(_cross(axes[0], axes[1]), axes[2])
    if handedness < 1.0 - _RIGID_TOLERANCE:
        raise FusionProfileFrameError(
            f"{path}.transform must be right handed: handedness={handedness:.9g}"
        )
    return origin, axes[0], axes[1], axes[2]


def _model_point(
    local: Sequence[float],
    *,
    origin: Sequence[float],
    axes: Sequence[Sequence[float]],
) -> tuple[float, float, float]:
    return tuple(
        float(origin[index])
        + sum(
            float(axes[axis][index]) * float(local[axis])
            for axis in range(3)
        )
        for index in range(3)
    )  # type: ignore[return-value]


def _model_vector(
    local: Sequence[float], *, axes: Sequence[Sequence[float]]
) -> tuple[float, float, float]:
    return tuple(
        sum(
            float(axes[axis][index]) * float(local[axis])
            for axis in range(3)
        )
        for index in range(3)
    )  # type: ignore[return-value]


def _assign_xyz(target: dict[str, Any], value: Sequence[float]) -> None:
    for axis, number in zip(("x", "y", "z"), value, strict=True):
        target[axis] = float(number)


def _transform_curve_geometry(
    value: Any,
    *,
    parent_key: str | None,
    path: str,
    origin: Sequence[float],
    axes: Sequence[Sequence[float]],
    visited: set[int],
) -> None:
    if isinstance(value, dict):
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        if parent_key in _POINT_KEYS and all(axis in value for axis in ("x", "y", "z")):
            local = _xyz(value, path)
            if abs(local[2]) > _LOCAL_PLANE_TOLERANCE_CM:
                raise FusionProfileFrameError(
                    f"{path} is outside the Fusion sketch-local XY plane: "
                    f"z={local[2]:.9g} cm"
                )
            _assign_xyz(
                value,
                _model_point(local, origin=origin, axes=axes),
            )
            return
        if parent_key in _VECTOR_KEYS and all(axis in value for axis in ("x", "y", "z")):
            _assign_xyz(value, _model_vector(_xyz(value, path), axes=axes))
            return
        for key, child in value.items():
            _transform_curve_geometry(
                child,
                parent_key=str(key),
                path=f"{path}.{key}",
                origin=origin,
                axes=axes,
                visited=visited,
            )
    elif isinstance(value, list):
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        for index, child in enumerate(value):
            _transform_curve_geometry(
                child,
                parent_key=parent_key,
                path=f"{path}[{index}]",
                origin=origin,
                axes=axes,
                visited=visited,
            )


def _scale_dimensional_fields(
    value: Any,
    *,
    parent_key: str | None = None,
    path: str = "profiles",
    scale: float,
    visited: set[int],
) -> None:
    if isinstance(value, dict):
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        if parent_key in _POINT_KEYS and all(axis in value for axis in ("x", "y", "z")):
            for axis in ("x", "y", "z"):
                value[axis] = _finite_number(value[axis], f"{path}.{axis}") * scale
            return
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in _LENGTH_KEYS and isinstance(child, (int, float)) and not isinstance(child, bool):
                value[key] = _finite_number(child, child_path) * scale
            else:
                _scale_dimensional_fields(
                    child,
                    parent_key=str(key),
                    path=child_path,
                    scale=scale,
                    visited=visited,
                )
    elif isinstance(value, list):
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        for index, child in enumerate(value):
            _scale_dimensional_fields(
                child,
                parent_key=parent_key,
                path=f"{path}[{index}]",
                scale=scale,
                visited=visited,
            )


def fusion_profiles_to_step_model_space(
    profiles: Sequence[Mapping[str, Any]],
    *,
    scale: float = FUSION_CENTIMETER_TO_STEP_MILLIMETER,
) -> list[dict[str, Any]]:
    """Convert raw Fusion Profile curves from sketch-local cm to model-space mm.

    The function is intentionally not heuristic: every profile must carry its
    owning Sketch transform, and an existing conversion marker is rejected.
    """

    numeric_scale = _finite_number(scale, "scale")
    if numeric_scale <= 0.0:
        raise FusionProfileFrameError("scale must be positive")
    if not isinstance(profiles, Sequence) or isinstance(profiles, (str, bytes)):
        raise FusionProfileFrameError("profiles must be a sequence")
    if not profiles:
        raise FusionProfileFrameError("profiles must not be empty")

    converted: list[dict[str, Any]] = []
    for profile_index, raw_profile in enumerate(profiles):
        path = f"profiles[{profile_index}]"
        if not isinstance(raw_profile, Mapping):
            raise FusionProfileFrameError(f"{path} must be an object")
        marker = raw_profile.get(FUSION_PROFILE_COORDINATE_MARKER)
        if marker is not None:
            raise FusionProfileFrameError(
                f"{path} is already coordinate-converted: marker={marker!r}"
            )
        profile = copy.deepcopy(dict(raw_profile))
        origin, axis_x, axis_y, axis_z = _validated_transform(profile, path)
        loops = profile.get("loops")
        if not isinstance(loops, list) or not loops:
            raise FusionProfileFrameError(f"{path}.loops must be a non-empty list")
        axes = (axis_x, axis_y, axis_z)
        transformed_objects: set[int] = set()
        for loop_index, loop in enumerate(loops):
            loop_path = f"{path}.loops[{loop_index}]"
            if not isinstance(loop, dict):
                raise FusionProfileFrameError(f"{loop_path} must be an object")
            curves = loop.get("profile_curves")
            if not isinstance(curves, list) or not curves:
                raise FusionProfileFrameError(
                    f"{loop_path}.profile_curves must be a non-empty list"
                )
            for curve_index, curve in enumerate(curves):
                curve_path = f"{loop_path}.profile_curves[{curve_index}]"
                if not isinstance(curve, dict):
                    raise FusionProfileFrameError(f"{curve_path} must be an object")
                _transform_curve_geometry(
                    curve,
                    parent_key=None,
                    path=curve_path,
                    origin=origin,
                    axes=axes,
                    visited=transformed_objects,
                )

        # Curve points now share the model-space coordinate system used by
        # Sketch.transform and reference-plane geometry.  Convert every
        # dimensional payload to millimetres exactly once.
        _scale_dimensional_fields(
            profile,
            path=path,
            scale=numeric_scale,
            visited=set(),
        )
        profile[FUSION_PROFILE_COORDINATE_MARKER] = (
            FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
        )
        profile["profile_coordinate_space"] = FUSION_PROFILE_OUTPUT_SPACE
        converted.append(profile)
    return converted


def assert_fusion_profile_coordinate_binding(
    profile: Mapping[str, Any], *, path: str
) -> None:
    """Validate the marker on an already-converted Profile payload."""

    marker = profile.get(FUSION_PROFILE_COORDINATE_MARKER)
    if marker != FUSION_PROFILE_COORDINATE_CONTRACT_SHA256:
        raise FusionProfileFrameError(
            f"{path}.{FUSION_PROFILE_COORDINATE_MARKER} is {marker!r}, expected "
            f"{FUSION_PROFILE_COORDINATE_CONTRACT_SHA256!r}"
        )
    if profile.get("profile_coordinate_space") != FUSION_PROFILE_OUTPUT_SPACE:
        raise FusionProfileFrameError(
            f"{path}.profile_coordinate_space must be "
            f"{FUSION_PROFILE_OUTPUT_SPACE!r}"
        )
    _validated_transform(profile, path)


def assert_fusion_profile_specs_coordinate_binding(
    profiles: object, *, path: str
) -> None:
    """Require every formal v6 Profile spec to carry the exact frame marker."""

    if not isinstance(profiles, Sequence) or isinstance(profiles, (str, bytes)):
        raise FusionProfileFrameError(f"{path} must be a sequence")
    if not profiles:
        raise FusionProfileFrameError(f"{path} must not be empty")
    for index, profile in enumerate(profiles):
        if not isinstance(profile, Mapping):
            raise FusionProfileFrameError(f"{path}[{index}] must be an object")
        assert_fusion_profile_coordinate_binding(
            profile, path=f"{path}[{index}]"
        )
