"""Strict Zero-to-CAD to Fusion-compatible Profile supervision adapter.

Only operations that are exactly expressible by the current CAD-VLA-FLOW
executor contract are admitted.  Unsupported operations are not renamed,
approximated, or silently dropped: they are written to ``quarantine.jsonl``
with a stable machine-readable reason.

The adapter consumes traces produced by :mod:`cad_vla_flow.zero2cad_trace_export`
and writes a synthetic Fusion-compatible reconstruction document.  Geometry
is still the original CadQuery geometry: millimetres are converted to Fusion's
raw centimetre convention, while the exact runtime workplane transform is
preserved.  The ordinary Profile target builder therefore applies the same
coordinate conversion and compiler used for native Fusion samples.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Iterator, Mapping, Sequence

from cad_vla_flow.fusion_profile_frame import fusion_profiles_to_step_model_space
from cad_vla_flow.profile_schema import ProfileSchema
from cad_vla_flow.zero_to_cad_strict_runtime import (
    STRICT_TRACE_SCHEMA,
    WORKPLANE_FRAME_SCHEMA,
)


ADAPTER_SCHEMA = "cad_vla_flow.zero_to_cad.profile_adapter.v1"
RAW_MANIFEST_SCHEMA = "cad_vla_flow.zero_to_cad.fusion_compat_raw_manifest.v1"
RECONSTRUCTION_SCHEMA = "cad_vla_flow.zero_to_cad.fusion_compat_reconstruction.v1"
QUARANTINE_SCHEMA = "cad_vla_flow.zero_to_cad.profile_quarantine.v1"
SUMMARY_SCHEMA = "cad_vla_flow.zero_to_cad.profile_adapter_summary.v1"
SURFACE_SAMPLING_CONTRACT_SCHEMA = "cad_vla_flow.surface_sampling_contract.v1"
SURFACE_ASSET_IDENTITY_SCHEMA = "cad_vla_flow.surface_asset_identity.v1"
DEFAULT_SURFACE_NUM_POINTS = 16384
DEFAULT_SURFACE_DEFLECTION = 0.1
DEFAULT_SURFACE_MIN_POINTS_PER_FACE = 24
DEFAULT_SURFACE_SAMPLER_REVISION = "cad_foundation.data.fusion_surface_worker.v1"
ALLOWED_PLANES = frozenset({"XY", "XZ", "YZ"})
SUPPORTED_PROFILE_OPS = frozenset(
    {
        "center",
        "move",
        "moveTo",
        "line",
        "lineTo",
        "hLine",
        "hLineTo",
        "vLine",
        "vLineTo",
        "polarLine",
        "polyline",
        "threePointArc",
        "rect",
        "circle",
        "close",
        "wire",
    }
)


class QuarantineError(ValueError):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = str(reason)
        self.detail = str(detail)


_MISSING = object()


def _finite(value: Any, *, field: str) -> float:
    if isinstance(value, bool):
        raise QuarantineError("invalid_numeric_parameter", f"{field} is boolean")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise QuarantineError(
            "invalid_numeric_parameter", f"{field} is not numeric: {value!r}"
        ) from exc
    if not math.isfinite(parsed):
        raise QuarantineError("invalid_numeric_parameter", f"{field} is non-finite")
    return parsed


def _boolean(value: Any, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise QuarantineError("invalid_boolean_parameter", f"{field} must be boolean")
    return value


def _point2(value: Any, *, field: str) -> tuple[float, float]:
    if isinstance(value, Mapping):
        value = (value.get("x"), value.get("y"))
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise QuarantineError("invalid_profile_point", f"{field} is not a 2D point")
    return (_finite(value[0], field=f"{field}.x"), _finite(value[1], field=f"{field}.y"))


def _point3(value: Any, *, field: str) -> tuple[float, float, float]:
    if isinstance(value, Mapping):
        value = (value.get("x"), value.get("y"), value.get("z"))
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise QuarantineError("invalid_workplane_frame", f"{field} is not a 3D vector")
    return tuple(
        _finite(component, field=f"{field}[{index}]")
        for index, component in enumerate(value)
    )  # type: ignore[return-value]


def _xyz(value: tuple[float, float, float], *, scale: float = 1.0) -> dict[str, float]:
    return {"x": value[0] * scale, "y": value[1] * scale, "z": value[2] * scale}


def _uv_point(value: tuple[float, float], *, scale: float = 0.1) -> dict[str, float]:
    return {"x": value[0] * scale, "y": value[1] * scale, "z": 0.0}


def _argument(
    call: Mapping[str, Any],
    name: str,
    position: int,
    *,
    default: Any = _MISSING,
) -> Any:
    arguments = call.get("arguments") or {}
    if isinstance(arguments, Mapping) and name in arguments:
        return arguments[name]
    raw_kwargs = call.get("raw_kwargs") or {}
    if isinstance(raw_kwargs, Mapping) and name in raw_kwargs:
        return raw_kwargs[name]
    raw_args = call.get("raw_args") or []
    if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes)):
        if position < len(raw_args):
            return raw_args[position]
    if default is not _MISSING:
        return default
    raise QuarantineError(
        "missing_profile_parameter", f"{call.get('op')}.{name} is missing"
    )


def _argument_alias(
    call: Mapping[str, Any],
    names: Sequence[str],
    position: int,
    *,
    default: Any = _MISSING,
) -> Any:
    arguments = call.get("arguments") or {}
    raw_kwargs = call.get("raw_kwargs") or {}
    for name in names:
        if isinstance(arguments, Mapping) and name in arguments:
            return arguments[name]
        if isinstance(raw_kwargs, Mapping) and name in raw_kwargs:
            return raw_kwargs[name]
    raw_args = call.get("raw_args") or []
    if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes)):
        if position < len(raw_args):
            return raw_args[position]
    if default is not _MISSING:
        return default
    raise QuarantineError(
        "missing_profile_parameter",
        f"{call.get('op')}.{('/'.join(names))} is missing",
    )


def _call_construction(call: Mapping[str, Any], position: int) -> bool:
    value = _argument(call, "forConstruction", position, default=False)
    return _boolean(value, field=f"{call.get('op')}.forConstruction")


def _add(left: tuple[float, float], right: tuple[float, float]) -> tuple[float, float]:
    return (left[0] + right[0], left[1] + right[1])


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return math.hypot(left[0] - right[0], left[1] - right[1])


def _line(start: tuple[float, float], end: tuple[float, float]) -> dict[str, Any]:
    if _distance(start, end) <= 1.0e-12:
        raise QuarantineError("degenerate_profile_curve", "Line3D endpoints coincide")
    return {
        "type": "Line3D",
        "start_point": _uv_point(start),
        "end_point": _uv_point(end),
    }


def _arc(
    start: tuple[float, float],
    middle: tuple[float, float],
    end: tuple[float, float],
) -> dict[str, Any]:
    determinant = 2.0 * (
        start[0] * (middle[1] - end[1])
        + middle[0] * (end[1] - start[1])
        + end[0] * (start[1] - middle[1])
    )
    scale = max(_distance(start, middle), _distance(middle, end), _distance(start, end), 1.0)
    if abs(determinant) <= 1.0e-12 * scale * scale:
        raise QuarantineError(
            "degenerate_profile_curve", "threePointArc control points are collinear"
        )
    start_sq = start[0] ** 2 + start[1] ** 2
    middle_sq = middle[0] ** 2 + middle[1] ** 2
    end_sq = end[0] ** 2 + end[1] ** 2
    center = (
        (
            start_sq * (middle[1] - end[1])
            + middle_sq * (end[1] - start[1])
            + end_sq * (start[1] - middle[1])
        )
        / determinant,
        (
            start_sq * (end[0] - middle[0])
            + middle_sq * (start[0] - end[0])
            + end_sq * (middle[0] - start[0])
        )
        / determinant,
    )
    radius = _distance(center, start)
    orientation = (
        (middle[0] - start[0]) * (end[1] - middle[1])
        - (middle[1] - start[1]) * (end[0] - middle[0])
    )
    return {
        "type": "Arc3D",
        "start_point": _uv_point(start),
        "mid_point": _uv_point(middle),
        "end_point": _uv_point(end),
        "center_point": _uv_point(center),
        "radius": radius * 0.1,
        "normal": {"x": 0.0, "y": 0.0, "z": 1.0 if orientation >= 0.0 else -1.0},
    }


class _ProfileParser:
    def __init__(self) -> None:
        self.offset = (0.0, 0.0)
        self.cursor = (0.0, 0.0)
        self.path_start: tuple[float, float] | None = None
        self.path_curves: list[dict[str, Any]] = []
        self.loops: list[list[dict[str, Any]]] = []

    def _absolute(self, value: Any, *, field: str) -> tuple[float, float]:
        return _add(self.offset, _point2(value, field=field))

    def _ensure_path(self) -> None:
        if self.path_start is None:
            self.path_start = self.cursor

    def _append_line(self, end: tuple[float, float]) -> None:
        self._ensure_path()
        self.path_curves.append(_line(self.cursor, end))
        self.cursor = end

    def _require_no_open_path(self, op: str) -> None:
        if self.path_curves:
            raise QuarantineError(
                "profile_path_not_closed", f"{op} begins before the current path is closed"
            )

    def _close(self) -> None:
        if not self.path_curves or self.path_start is None:
            raise QuarantineError("profile_close_without_path", "close() has no open path")
        if _distance(self.cursor, self.path_start) > 1.0e-10:
            self.path_curves.append(_line(self.cursor, self.path_start))
        curves = self.path_curves
        self.loops.append(curves)
        self.cursor = self.path_start
        self.path_start = None
        self.path_curves = []

    def consume(self, call: Mapping[str, Any]) -> None:
        op = str(call.get("op") or "")
        if op not in SUPPORTED_PROFILE_OPS:
            raise QuarantineError(
                f"unsupported_profile_op_{op or 'missing'}",
                f"Profile operation {op!r} has no exact Line/Arc/Circle decoder",
            )
        if op == "center":
            if self.path_curves:
                raise QuarantineError(
                    "center_inside_open_profile_path", "center() inside an open wire is ambiguous"
                )
            delta = (
                _finite(_argument(call, "x", 0), field="center.x"),
                _finite(_argument(call, "y", 1), field="center.y"),
            )
            self.offset = _add(self.offset, delta)
            self.cursor = self.offset
            return
        if op in {"move", "moveTo"}:
            if self.path_curves:
                raise QuarantineError(
                    "move_inside_open_profile_path", f"{op}() inside an open wire is unsupported"
                )
            point = (
                _finite(
                    _argument_alias(call, ("xDist", "x"), 0), field=f"{op}.x"
                ),
                _finite(
                    _argument_alias(call, ("yDist", "y"), 1), field=f"{op}.y"
                ),
            )
            self.cursor = _add(self.cursor, point) if op == "move" else _add(self.offset, point)
            return
        if op in {"line", "lineTo"}:
            if _boolean(
                _argument(call, "forConstruction", 2, default=False),
                field=f"{op}.forConstruction",
            ):
                return
            point = (
                _finite(
                    _argument_alias(call, ("xDist", "x"), 0), field=f"{op}.x"
                ),
                _finite(
                    _argument_alias(call, ("yDist", "y"), 1), field=f"{op}.y"
                ),
            )
            self._append_line(_add(self.cursor, point) if op == "line" else _add(self.offset, point))
            return
        if op in {"hLine", "hLineTo", "vLine", "vLineTo"}:
            if _boolean(
                _argument(call, "forConstruction", 1, default=False),
                field=f"{op}.forConstruction",
            ):
                return
            distance = _finite(
                _argument_alias(
                    call,
                    ("distance", "xCoord", "yCoord"),
                    0,
                ),
                field=f"{op}.distance",
            )
            if op == "hLine":
                end = (self.cursor[0] + distance, self.cursor[1])
            elif op == "hLineTo":
                end = (self.offset[0] + distance, self.cursor[1])
            elif op == "vLine":
                end = (self.cursor[0], self.cursor[1] + distance)
            else:
                end = (self.cursor[0], self.offset[1] + distance)
            self._append_line(end)
            return
        if op == "polarLine":
            if _boolean(
                _argument(call, "forConstruction", 2, default=False),
                field="polarLine.forConstruction",
            ):
                return
            length = _finite(_argument(call, "distance", 0), field="polarLine.distance")
            angle = math.radians(
                _finite(_argument(call, "angle", 1), field="polarLine.angle")
            )
            self._append_line(
                (self.cursor[0] + length * math.cos(angle), self.cursor[1] + length * math.sin(angle))
            )
            return
        if op == "polyline":
            points = _argument(call, "listOfXYTuple", 0)
            if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
                raise QuarantineError("invalid_polyline", "polyline points must be a sequence")
            parsed = [self._absolute(value, field=f"polyline[{index}]") for index, value in enumerate(points)]
            if _boolean(
                _argument(call, "forConstruction", 1, default=False),
                field="polyline.forConstruction",
            ):
                return
            include_current = _boolean(
                _argument(call, "includeCurrent", 2, default=False),
                field="polyline.includeCurrent",
            )
            if len(parsed) < (1 if include_current else 2):
                raise QuarantineError("invalid_polyline", "polyline has too few points")
            if include_current:
                self._ensure_path()
            else:
                if self.path_curves:
                    raise QuarantineError(
                        "polyline_inside_open_profile_path",
                        "polyline(includeCurrent=False) cannot replace an open path",
                    )
                self.cursor = parsed.pop(0)
                self.path_start = self.cursor
            for point in parsed:
                self._append_line(point)
            return
        if op == "threePointArc":
            if _call_construction(call, 2):
                return
            middle = self._absolute(_argument(call, "point1", 0), field="threePointArc.point1")
            end = self._absolute(_argument(call, "point2", 1), field="threePointArc.point2")
            self._ensure_path()
            self.path_curves.append(_arc(self.cursor, middle, end))
            self.cursor = end
            return
        if op == "rect":
            if _call_construction(call, 3):
                return
            self._require_no_open_path(op)
            width = _finite(_argument(call, "xLen", 0), field="rect.xLen")
            height = _finite(_argument(call, "yLen", 1), field="rect.yLen")
            if width <= 0.0 or height <= 0.0:
                raise QuarantineError("invalid_rect", "rectangle dimensions must be positive")
            centered = _argument(call, "centered", 2, default=True)
            if isinstance(centered, bool):
                center_x = center_y = centered
            elif isinstance(centered, (list, tuple)) and len(centered) == 2:
                center_x = _boolean(centered[0], field="rect.centered[0]")
                center_y = _boolean(centered[1], field="rect.centered[1]")
            else:
                raise QuarantineError("invalid_rect", "rect.centered has invalid type")
            x0 = self.cursor[0] - width / 2.0 if center_x else self.cursor[0]
            y0 = self.cursor[1] - height / 2.0 if center_y else self.cursor[1]
            vertices = [
                (x0, y0),
                (x0 + width, y0),
                (x0 + width, y0 + height),
                (x0, y0 + height),
            ]
            self.loops.append(
                [_line(vertex, vertices[(index + 1) % 4]) for index, vertex in enumerate(vertices)]
            )
            return
        if op == "circle":
            if _call_construction(call, 1):
                return
            self._require_no_open_path(op)
            radius = _finite(_argument(call, "radius", 0), field="circle.radius")
            if radius <= 0.0:
                raise QuarantineError("invalid_circle", "circle radius must be positive")
            self.loops.append(
                [
                    {
                        "type": "Circle3D",
                        "center_point": _uv_point(self.cursor),
                        "radius": radius * 0.1,
                        "normal": {"x": 0.0, "y": 0.0, "z": 1.0},
                    }
                ]
            )
            return
        if op == "close":
            self._close()
            return
        if op == "wire":
            if self.path_curves:
                raise QuarantineError(
                    "profile_path_not_closed", "wire() does not close an open profile path"
                )
            return
        raise AssertionError(op)

    def finish(self) -> list[dict[str, Any]]:
        if self.path_curves:
            raise QuarantineError(
                "profile_path_not_closed", "Profile ends with an open path; implicit closure is forbidden"
            )
        if not self.loops:
            raise QuarantineError("empty_extrusion_profile", "feature contains no non-construction loop")
        if len(self.loops) != 1:
            raise QuarantineError(
                "multiple_profile_loops_not_in_exact_contract",
                f"strict current-model adapter accepts one loop, got {len(self.loops)}",
            )
        return [{"is_outer": True, "profile_curves": self.loops[0]}]


def parse_profile(profile_ops: Any) -> list[dict[str, Any]]:
    if not isinstance(profile_ops, list) or not profile_ops:
        raise QuarantineError("missing_profile_ops", "feature has no captured Profile operations")
    parser = _ProfileParser()
    for index, call in enumerate(profile_ops):
        if not isinstance(call, Mapping):
            raise QuarantineError(
                "invalid_profile_op", f"profile_ops[{index}] is not an object"
            )
        parser.consume(call)
    return parser.finish()


def _frame(params: Mapping[str, Any]) -> dict[str, Any]:
    symbolic = str(params.get("workplane") or "").upper()
    if symbolic not in ALLOWED_PLANES:
        raise QuarantineError(
            "unsupported_construction_plane",
            f"workplane={symbolic!r}; allowed={sorted(ALLOWED_PLANES)}",
        )
    frame = params.get("workplane_frame") or {}
    if not isinstance(frame, Mapping) or frame.get("schema") != WORKPLANE_FRAME_SCHEMA:
        raise QuarantineError(
            "missing_strict_workplane_frame",
            "trace must be generated by cad_vla_flow.zero2cad_trace_export",
        )
    if frame.get("units") != "mm" or frame.get("inferred") not in (False, None):
        raise QuarantineError(
            "invalid_workplane_frame_contract", "workplane frame must be explicit millimetres"
        )
    origin = _point3(frame.get("origin"), field="workplane_frame.origin")
    axis_u = _point3(frame.get("x_axis"), field="workplane_frame.x_axis")
    axis_v = _point3(frame.get("y_axis"), field="workplane_frame.y_axis")
    normal = _point3(frame.get("normal"), field="workplane_frame.normal")
    return {
        "symbolic_plane": symbolic,
        "origin_mm": origin,
        "x_axis": axis_u,
        "y_axis": axis_v,
        "normal": normal,
    }


def _event_has_face_support(event: Mapping[str, Any]) -> bool:
    for pointer in event.get("pointer_targets") or []:
        role = str((pointer or {}).get("role") or "").upper()
        if "FACE_REF" in role or "SUPPORT_FACE" in role:
            return True
    return False


def surface_sampling_contract(
    *,
    num_points: int,
    deflection: float,
    min_points_per_face: int,
    sampler_revision: str,
) -> tuple[dict[str, Any], str]:
    if isinstance(num_points, bool) or int(num_points) != num_points or int(num_points) <= 0:
        raise ValueError("surface num_points must be a positive integer")
    if (
        isinstance(min_points_per_face, bool)
        or int(min_points_per_face) != min_points_per_face
        or int(min_points_per_face) <= 0
    ):
        raise ValueError("surface min_points_per_face must be a positive integer")
    parsed_deflection = float(deflection)
    if not math.isfinite(parsed_deflection) or parsed_deflection <= 0.0:
        raise ValueError("surface deflection must be finite and positive")
    revision = str(sampler_revision).strip()
    if not revision:
        raise ValueError("surface sampler_revision must be non-empty")
    contract = {
        "schema": SURFACE_SAMPLING_CONTRACT_SCHEMA,
        "num_points": int(num_points),
        "deflection": parsed_deflection,
        "min_points_per_face": int(min_points_per_face),
        "sampler_revision": revision,
    }
    payload = json.dumps(
        contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return contract, hashlib.sha256(payload).hexdigest()


def _file_sha256(
    path: Path, cache: dict[tuple[str, int, int], str]
) -> str:
    resolved = path.resolve()
    stat = resolved.stat()
    key = (resolved.as_posix(), int(stat.st_size), int(stat.st_mtime_ns))
    cached = cache.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    value = digest.hexdigest()
    cache[key] = value
    return value


def _action(event: Mapping[str, Any]) -> tuple[str, float]:
    action = str(event.get("action") or "")
    params = event.get("params") or {}
    arguments = params.get("arguments") or {}
    raw_args = params.get("raw_args") or []
    raw_kwargs = params.get("raw_kwargs") or {}
    call: dict[str, Any] = {
        "op": action,
        "arguments": arguments,
        "raw_args": raw_args,
        "raw_kwargs": raw_kwargs,
    }
    if action not in {"extrude", "cutBlind"}:
        raise QuarantineError(
            "unsupported_feature_action",
            f"action={action!r}; current model accepts extrude/cutBlind only",
        )
    if _event_has_face_support(event):
        raise QuarantineError(
            "unsupported_face_support",
            "current strict adapter accepts construction-plane support only",
        )
    both_position = 3 if action == "extrude" else 2
    taper_position = 4 if action == "extrude" else 3
    both = _boolean(_argument(call, "both", both_position, default=False), field=f"{action}.both")
    if both:
        raise QuarantineError("unsupported_two_sided_extent", f"{action}.both=True")
    taper = _finite(_argument(call, "taper", taper_position, default=0.0), field=f"{action}.taper")
    if taper != 0.0:
        raise QuarantineError("unsupported_nonzero_taper", f"{action}.taper={taper!r}")
    distance = _finite(_argument(call, "until", 0), field=f"{action}.until")
    if distance == 0.0:
        raise QuarantineError("zero_extrusion_distance", f"{action}.until is zero")
    if action == "cutBlind":
        return "CutFeatureOperation", distance
    combine = _argument(call, "combine", 1, default=True)
    if combine is True or (isinstance(combine, str) and combine.lower() in {"a", "add", "join"}):
        operation = "JoinFeatureOperation"
    elif isinstance(combine, str) and combine.lower() in {"s", "cut", "subtract"}:
        operation = "CutFeatureOperation"
    elif combine is False:
        raise QuarantineError(
            "unsupported_new_body_extrude", "extrude(combine=False) is not Join/Cut"
        )
    else:
        raise QuarantineError(
            "unsupported_extrude_combine", f"extrude.combine={combine!r}"
        )
    return operation, distance


def _asset(
    asset: Any,
    *,
    role: str,
    surface_root: Path,
    sampling_contract: Mapping[str, Any],
    sampling_contract_sha256: str,
    step_sha_cache: dict[tuple[str, int, int], str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(asset, Mapping):
        raise QuarantineError("missing_state_asset", f"{role} asset is missing")
    point_path = str(asset.get("point_path") or "")
    step_path = str(asset.get("step_path") or "")
    if not point_path or not Path(point_path).is_file():
        raise QuarantineError(
            "missing_state_point_cloud", f"{role}.point_path is missing: {point_path!r}"
        )
    if not step_path or not Path(step_path).is_file():
        raise QuarantineError(
            "missing_state_step", f"{role}.step_path is missing: {step_path!r}"
        )
    resolved_runtime_points = Path(point_path).resolve().as_posix()
    resolved_step = Path(step_path).resolve().as_posix()
    step_sha256 = _file_sha256(Path(resolved_step), step_sha_cache)
    state_key = str(asset.get("sample_id") or role)
    identity = {
        "schema": SURFACE_ASSET_IDENTITY_SCHEMA,
        "state_key": state_key,
        "step_sha256": step_sha256,
        "sampling_contract_sha256": str(sampling_contract_sha256),
    }
    identity_payload = json.dumps(
        identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256(identity_payload).hexdigest()
    surface_path = (surface_root / f"zero2cad_surface_{digest}.npz").resolve()
    return {
        "sample_id": asset.get("sample_id"),
        # The runtime tessellation has points/normals only.  The canonical
        # Flow input is materialized later by sample_fusion_surface_points and
        # includes face_ids/surface_type_ids for the BRep entity encoder.
        "surface_point_path": surface_path.as_posix(),
        "step_path": resolved_step,
        "summary": asset.get("summary") or {},
        "surface_materialization_required": not surface_path.is_file(),
        "step_sha256": step_sha256,
        "surface_sampling_contract_sha256": str(sampling_contract_sha256),
    }, {
        "role": role,
        "state_key": state_key,
        "step_path": resolved_step,
        "step_sha256": step_sha256,
        "original_runtime_point_path": resolved_runtime_points,
        "canonical_surface_point_path": surface_path.as_posix(),
        "surface_asset_identity": identity,
        "surface_sampling_contract": dict(sampling_contract),
        "surface_sampling_contract_sha256": str(sampling_contract_sha256),
    }


def _identity(event: Mapping[str, Any], episode_id: str) -> tuple[str, str, str]:
    event_index = int(event.get("event_index"))
    source_key = f"{episode_id}\x00{event_index}"
    digest = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:24]
    stable = f"zero2cad_transition_{digest}"
    design_digest = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:24]
    design_id = f"zero2cad_design_{design_digest}"
    return stable, design_id, source_key


def _event_hash(event: Mapping[str, Any]) -> str:
    payload = json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def adapt_event(
    trace: Mapping[str, Any],
    event: Mapping[str, Any],
    *,
    source_split: str,
    surface_root: Path,
    sampling_contract: Mapping[str, Any],
    sampling_contract_sha256: str,
    step_sha_cache: dict[tuple[str, int, int], str],
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    episode_id = str(trace.get("episode_id") or "")
    if not episode_id:
        raise QuarantineError("missing_episode_id", "trace.episode_id is empty")
    stable_id, design_id, source_key = _identity(event, episode_id)
    params = event.get("params") or {}
    if not isinstance(params, Mapping):
        raise QuarantineError("invalid_event_params", "event.params is not an object")
    for call in params.get("profile_ops") or []:
        if isinstance(call, Mapping) and str(call.get("op")) == "transformed":
            raise QuarantineError(
                "unsupported_transformed_workplane",
                "only direct XY/XZ/YZ construction planes are in the current action contract",
            )
    operation, distance_mm = _action(event)
    if int(event.get("event_index", -1)) <= 0:
        raise QuarantineError(
            "missing_nonempty_current_brep",
            "the first Zero-to-CAD feature has no current BRep and cannot train this conditional model",
        )
    frame = _frame(params)
    loops = parse_profile(params.get("profile_ops"))
    event_index = int(event.get("event_index"))
    sketch_id = f"S_{event_index:06d}"
    profile_id = f"P_{event_index:06d}"
    transform = {
        "origin": _xyz(frame["origin_mm"], scale=0.1),
        "x_axis": _xyz(frame["x_axis"]),
        "y_axis": _xyz(frame["y_axis"]),
        "z_axis": _xyz(frame["normal"]),
    }
    reference_plane = {
        "entity": frame["symbolic_plane"],
        "plane": {
            "origin": _xyz(frame["origin_mm"], scale=0.1),
            "u_direction": _xyz(frame["x_axis"]),
            "v_direction": _xyz(frame["y_axis"]),
            "normal": _xyz(frame["normal"]),
        },
        "source": "zero_to_cad_runtime_workplane",
    }
    profile = {
        "profile_id": profile_id,
        "sketch_id": sketch_id,
        "reference_plane": reference_plane,
        "transform": transform,
        "loops": loops,
    }
    # Exercise the exact same frame and typed-curve parser used downstream.
    # This is a structural gate; the later real-CAD round-trip remains the
    # authoritative execution gate.
    canonical = fusion_profiles_to_step_model_space([profile])
    ProfileSchema.from_profile_specs(
        canonical,
        source={"adapter": ADAPTER_SCHEMA, "transition_id": stable_id},
    )
    reconstruction = {
        "schema": RECONSTRUCTION_SCHEMA,
        "source_dataset": "zero_to_cad",
        "source_episode_id": episode_id,
        "source_event_indices": [event_index],
        "source_trace_schema": trace.get("schema"),
        "units": "fusion_raw_centimeter",
        "synthetic": True,
        "synthetic_semantics": "lossless_container_for_existing_fusion_profile_pipeline",
        "geometry_approximated": False,
        "entities": {
            sketch_id: {
                "type": "Sketch",
                "reference_plane": reference_plane,
                "transform": transform,
                "profiles": {profile_id: {"loops": loops}},
            }
        },
    }
    distance_cm = distance_mm * 0.1
    current, current_surface_provenance = _asset(
        event.get("current"),
        role="current",
        surface_root=surface_root,
        sampling_contract=sampling_contract,
        sampling_contract_sha256=sampling_contract_sha256,
        step_sha_cache=step_sha_cache,
    )
    next_asset, next_surface_provenance = _asset(
        event.get("next"),
        role="next",
        surface_root=surface_root,
        sampling_contract=sampling_contract,
        sampling_contract_sha256=sampling_contract_sha256,
        step_sha_cache=step_sha_cache,
    )
    goal, goal_surface_provenance = _asset(
        trace.get("goal"),
        role="goal",
        surface_root=surface_root,
        sampling_contract=sampling_contract,
        sampling_contract_sha256=sampling_contract_sha256,
        step_sha_cache=step_sha_cache,
    )
    row = {
        "schema": RAW_MANIFEST_SCHEMA,
        "dataset": "zero_to_cad",
        "source_dataset": "zero_to_cad",
        "source_split": source_split,
        "split": source_split,
        "sample_id": stable_id,
        "transition_id": stable_id,
        "design_id": design_id,
        "step_index": event_index,
        "instruction": str(
            trace.get("instruction")
            or "Reconstruct the target editable CAD model from the goal geometry."
        ),
        "current": current,
        "next": next_asset,
        "goal": goal,
        "macro_action": {
            "operation": operation,
            "extent_type": "OneSideFeatureExtentType",
        },
        "target_action": {
            "cad_action": {
                "operation": operation,
                "start_extent": {"type": "ProfilePlaneStartDefinition", "offset": None},
                "extent_type": "OneSideFeatureExtentType",
                "extent_one": {
                    "type": "DistanceExtentDefinition",
                    "distance": {"value": distance_cm, "unit": "cm"},
                },
                "extent_two": None,
                "sketch_refs": [sketch_id],
                "profile_refs": [profile_id],
            },
            "theta": {"distance_one": distance_cm, "taper_angle_one": 0.0},
            "geometry": {
                "sketch_origin_x": transform["origin"]["x"],
                "sketch_origin_y": transform["origin"]["y"],
                "sketch_origin_z": transform["origin"]["z"],
                "sketch_normal_x": transform["z_axis"]["x"],
                "sketch_normal_y": transform["z_axis"]["y"],
                "sketch_normal_z": transform["z_axis"]["z"],
            },
        },
        "source_provenance": {
            "schema": ADAPTER_SCHEMA,
            "episode_id": episode_id,
            "event_index": event_index,
            "event_action": event.get("action"),
            "event_source": event.get("source") or {},
            "source_metadata": trace.get("source_metadata") or {},
            "strict_trace_schema": STRICT_TRACE_SCHEMA,
            "workplane_frame_schema": WORKPLANE_FRAME_SCHEMA,
            "fusion_compatibility": "synthetic_container_lossless_geometry",
            "profile_approximation_used": False,
            "original_runtime_point_paths": {
                "current": current_surface_provenance[
                    "original_runtime_point_path"
                ],
                "next": next_surface_provenance["original_runtime_point_path"],
                "goal": goal_surface_provenance["original_runtime_point_path"],
            },
            "canonical_surface_sampling": {
                "contract": dict(sampling_contract),
                "contract_sha256": str(sampling_contract_sha256),
                "assets": {
                    "current": current_surface_provenance,
                    "next": next_surface_provenance,
                    "goal": goal_surface_provenance,
                },
            },
        },
        "signed_distance_mm": distance_mm,
        "downstream_requirements": {
            "point_delta_labels_required": True,
            "profile_target_build_required": True,
            "real_freecad_roundtrip_required": True,
        },
    }
    return row, reconstruction, source_key, _event_hash(event)


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: trace must be an object")
            yield value


def _quarantine(
    *,
    trace: Mapping[str, Any],
    event: Mapping[str, Any] | None,
    source_split: str,
    reason: str,
    detail: str,
) -> dict[str, Any]:
    episode = str(trace.get("episode_id") or "")
    event_index = int(event.get("event_index", -1)) if event is not None else -1
    return {
        "schema": QUARANTINE_SCHEMA,
        "source_dataset": "zero_to_cad",
        "source_split": source_split,
        "episode_id": episode,
        "event_index": event_index,
        "action": event.get("action") if event is not None else None,
        "reason": str(reason),
        "detail": str(detail),
        "source": event.get("source") if event is not None else None,
    }


def _atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    temporary.replace(path)
    return count


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def adapt_manifest(
    trace_manifest: Path,
    output_dir: Path,
    *,
    source_split: str,
    surface_num_points: int = DEFAULT_SURFACE_NUM_POINTS,
    surface_deflection: float = DEFAULT_SURFACE_DEFLECTION,
    surface_min_points_per_face: int = DEFAULT_SURFACE_MIN_POINTS_PER_FACE,
    surface_sampler_revision: str = DEFAULT_SURFACE_SAMPLER_REVISION,
) -> dict[str, Any]:
    trace_manifest = trace_manifest.resolve()
    output_dir = output_dir.resolve()
    accepted_path = output_dir / "raw_manifest.jsonl"
    quarantine_path = output_dir / "quarantine.jsonl"
    summary_path = output_dir / "summary.json"
    reconstruction_dir = output_dir / "fusion_compat" / "reconstruction"
    surface_root = output_dir / "fusion_compat" / "surface_points"
    reconstruction_dir.mkdir(parents=True, exist_ok=True)
    surface_root.mkdir(parents=True, exist_ok=True)
    sampling_contract, sampling_contract_sha256 = surface_sampling_contract(
        num_points=surface_num_points,
        deflection=surface_deflection,
        min_points_per_face=surface_min_points_per_face,
        sampler_revision=surface_sampler_revision,
    )
    step_sha_cache: dict[tuple[str, int, int], str] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / f".adapter.{os.getpid()}.sqlite3"
    database_path.unlink(missing_ok=True)
    reasons: Counter[str] = Counter()
    input_traces = input_events = duplicate_identical = duplicate_conflicts = 0
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            "CREATE TABLE accepted (source_key TEXT PRIMARY KEY, event_hash TEXT NOT NULL, row_json TEXT NOT NULL, reconstruction_json TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE quarantine (sort_key TEXT NOT NULL, payload_json TEXT NOT NULL)"
        )
        connection.execute("CREATE TABLE conflicts (source_key TEXT PRIMARY KEY)")
        for trace in _iter_jsonl(trace_manifest):
            input_traces += 1
            events = trace.get("events") or []
            if trace.get("schema") != STRICT_TRACE_SCHEMA:
                payload = _quarantine(
                    trace=trace,
                    event=None,
                    source_split=source_split,
                    reason="non_strict_trace_schema",
                    detail=f"got {trace.get('schema')!r}, required {STRICT_TRACE_SCHEMA!r}",
                )
                reasons[payload["reason"]] += 1
                connection.execute(
                    "INSERT INTO quarantine VALUES (?, ?)",
                    (f"{trace.get('episode_id')}\x00-1", json.dumps(payload, ensure_ascii=False)),
                )
                continue
            trace_split = "val" if str(trace.get("split")).lower() in {"val", "valid", "validation"} else str(trace.get("split")).lower()
            normalized_split = "val" if source_split.lower() in {"val", "valid", "validation"} else source_split.lower()
            if trace_split != normalized_split:
                payload = _quarantine(
                    trace=trace,
                    event=None,
                    source_split=normalized_split,
                    reason="source_split_mismatch",
                    detail=f"trace split={trace_split!r}, CLI split={normalized_split!r}",
                )
                reasons[payload["reason"]] += 1
                connection.execute(
                    "INSERT INTO quarantine VALUES (?, ?)",
                    (f"{trace.get('episode_id')}\x00-1", json.dumps(payload, ensure_ascii=False)),
                )
                continue
            if not isinstance(events, list):
                events = []
            for event in events:
                input_events += 1
                if not isinstance(event, Mapping):
                    payload = _quarantine(
                        trace=trace,
                        event=None,
                        source_split=normalized_split,
                        reason="invalid_event",
                        detail="event is not an object",
                    )
                    reasons[payload["reason"]] += 1
                    connection.execute(
                        "INSERT INTO quarantine VALUES (?, ?)",
                        (f"{trace.get('episode_id')}\x00invalid\x00{input_events}", json.dumps(payload, ensure_ascii=False)),
                    )
                    continue
                try:
                    row, reconstruction, source_key, event_hash = adapt_event(
                        trace,
                        event,
                        source_split=normalized_split,
                        surface_root=surface_root,
                        sampling_contract=sampling_contract,
                        sampling_contract_sha256=sampling_contract_sha256,
                        step_sha_cache=step_sha_cache,
                    )
                except QuarantineError as exc:
                    payload = _quarantine(
                        trace=trace,
                        event=event,
                        source_split=normalized_split,
                        reason=exc.reason,
                        detail=exc.detail,
                    )
                    reasons[exc.reason] += 1
                    connection.execute(
                        "INSERT INTO quarantine VALUES (?, ?)",
                        (
                            f"{trace.get('episode_id')}\x00{int(event.get('event_index', -1)):09d}\x00{input_events:09d}",
                            json.dumps(payload, ensure_ascii=False),
                        ),
                    )
                    continue
                except Exception as exc:
                    payload = _quarantine(
                        trace=trace,
                        event=event,
                        source_split=normalized_split,
                        reason=f"profile_contract_{type(exc).__name__}",
                        detail=str(exc),
                    )
                    reasons[payload["reason"]] += 1
                    connection.execute(
                        "INSERT INTO quarantine VALUES (?, ?)",
                        (
                            f"{trace.get('episode_id')}\x00{int(event.get('event_index', -1)):09d}\x00{input_events:09d}",
                            json.dumps(payload, ensure_ascii=False),
                        ),
                    )
                    continue
                if connection.execute(
                    "SELECT 1 FROM conflicts WHERE source_key=?", (source_key,)
                ).fetchone():
                    duplicate_conflicts += 1
                    continue
                existing = connection.execute(
                    "SELECT event_hash, row_json FROM accepted WHERE source_key=?",
                    (source_key,),
                ).fetchone()
                if existing is None:
                    connection.execute(
                        "INSERT INTO accepted VALUES (?, ?, ?, ?)",
                        (
                            source_key,
                            event_hash,
                            json.dumps(row, ensure_ascii=False),
                            json.dumps(reconstruction, ensure_ascii=False),
                        ),
                    )
                elif str(existing[0]) == event_hash:
                    duplicate_identical += 1
                else:
                    duplicate_conflicts += 1
                    connection.execute("DELETE FROM accepted WHERE source_key=?", (source_key,))
                    connection.execute("INSERT INTO conflicts VALUES (?)", (source_key,))
                    payload = _quarantine(
                        trace=trace,
                        event=event,
                        source_split=normalized_split,
                        reason="duplicate_transition_conflict",
                        detail="same episode/event index has different trace payloads",
                    )
                    reasons[payload["reason"]] += 1
                    connection.execute(
                        "INSERT INTO quarantine VALUES (?, ?)",
                        (source_key + "\x00conflict", json.dumps(payload, ensure_ascii=False)),
                    )
        connection.commit()

        def accepted_rows() -> Iterator[dict[str, Any]]:
            pending_design: str | None = None
            pending_rows: list[dict[str, Any]] = []
            pending_entities: dict[str, Any] = {}
            pending_episode = ""
            pending_event_indices: list[int] = []

            def flush() -> Iterator[dict[str, Any]]:
                if pending_design is None:
                    return iter(())
                reconstruction_path = reconstruction_dir / f"{pending_design}.json"
                reconstruction = {
                    "schema": RECONSTRUCTION_SCHEMA,
                    "source_dataset": "zero_to_cad",
                    "source_episode_id": pending_episode,
                    "source_event_indices": sorted(pending_event_indices),
                    "source_trace_schema": STRICT_TRACE_SCHEMA,
                    "units": "fusion_raw_centimeter",
                    "synthetic": True,
                    "synthetic_semantics": (
                        "lossless_container_for_existing_fusion_profile_pipeline"
                    ),
                    "geometry_approximated": False,
                    "entities": pending_entities,
                }
                _atomic_json(reconstruction_path, reconstruction)
                for pending_row in pending_rows:
                    pending_row["source_reconstruction"] = reconstruction_path.as_posix()
                    yield pending_row

            for row_json, reconstruction_json in connection.execute(
                "SELECT row_json, reconstruction_json FROM accepted ORDER BY source_key"
            ):
                row = json.loads(row_json)
                reconstruction_fragment = json.loads(reconstruction_json)
                design_id = str(row["design_id"])
                if pending_design is not None and design_id != pending_design:
                    yield from flush()
                    pending_rows = []
                    pending_entities = {}
                    pending_event_indices = []
                if pending_design != design_id:
                    pending_design = design_id
                    pending_episode = str(
                        (row.get("source_provenance") or {}).get("episode_id") or ""
                    )
                for entity_id, entity in (
                    reconstruction_fragment.get("entities") or {}
                ).items():
                    if entity_id in pending_entities:
                        raise RuntimeError(
                            f"duplicate synthetic reconstruction entity: {entity_id}"
                        )
                    pending_entities[entity_id] = entity
                pending_event_indices.extend(
                    int(value)
                    for value in reconstruction_fragment.get("source_event_indices") or []
                )
                pending_rows.append(row)
            yield from flush()

        accepted_count = _atomic_jsonl(accepted_path, accepted_rows())

        def quarantined_rows() -> Iterator[dict[str, Any]]:
            for (payload_json,) in connection.execute(
                "SELECT payload_json FROM quarantine ORDER BY sort_key, payload_json"
            ):
                yield json.loads(payload_json)

        quarantine_count = _atomic_jsonl(quarantine_path, quarantined_rows())
    finally:
        connection.close()
        database_path.unlink(missing_ok=True)
    summary = {
        "schema": SUMMARY_SCHEMA,
        "adapter_schema": ADAPTER_SCHEMA,
        "source_manifest": trace_manifest.as_posix(),
        "source_split": source_split,
        "output_manifest": accepted_path.as_posix(),
        "quarantine_manifest": quarantine_path.as_posix(),
        "synthetic_fusion_root": (output_dir / "fusion_compat").as_posix(),
        "input_traces": input_traces,
        "input_events": input_events,
        "accepted_rows": accepted_count,
        "quarantined_rows": quarantine_count,
        "quarantine_reasons": dict(sorted(reasons.items())),
        "duplicate_identical_rows_ignored": duplicate_identical,
        "duplicate_conflicts": duplicate_conflicts,
        "geometry_approximation_allowed": False,
        "profile_curve_contract": ["Arc3D", "Circle3D", "Line3D"],
        "operation_contract": ["CutFeatureOperation", "JoinFeatureOperation"],
        "extent_contract": "OneSideFeatureExtentType",
        "workplane_contract": sorted(ALLOWED_PLANES),
        "surface_sampling_contract": sampling_contract,
        "surface_sampling_contract_sha256": sampling_contract_sha256,
        "downstream_gates": [
            "point_delta_label_build",
            "profile_target_build",
            "real_freecad_roundtrip",
        ],
        "status": "ok",
    }
    _atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adapt strict Zero-to-CAD traces to Fusion-compatible Profile rows."
    )
    parser.add_argument("--trace-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-split", choices=("train", "val", "test"), required=True)
    parser.add_argument(
        "--surface-num-points",
        "--num-points",
        dest="surface_num_points",
        type=int,
        default=DEFAULT_SURFACE_NUM_POINTS,
    )
    parser.add_argument(
        "--surface-deflection",
        "--deflection",
        dest="surface_deflection",
        type=float,
        default=DEFAULT_SURFACE_DEFLECTION,
    )
    parser.add_argument(
        "--surface-min-points-per-face",
        "--min-points-per-face",
        dest="surface_min_points_per_face",
        type=int,
        default=DEFAULT_SURFACE_MIN_POINTS_PER_FACE,
    )
    parser.add_argument(
        "--surface-sampler-revision",
        "--sampler-revision",
        dest="surface_sampler_revision",
        default=DEFAULT_SURFACE_SAMPLER_REVISION,
    )
    args = parser.parse_args()
    adapt_manifest(
        args.trace_manifest.resolve(),
        args.output_dir.resolve(),
        source_split=args.source_split,
        surface_num_points=args.surface_num_points,
        surface_deflection=args.surface_deflection,
        surface_min_points_per_face=args.surface_min_points_per_face,
        surface_sampler_revision=args.surface_sampler_revision,
    )


if __name__ == "__main__":
    main()
