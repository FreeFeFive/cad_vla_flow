"""Typed, deterministic geometry tokenization for generic CAD parameters.

Fusion-specific sketch/profile geometry may use the existing learned/FSQ cache.
For operation parameters shared across datasets, this module provides a stable
parameter-free code interface.  The policy therefore always predicts discrete
geometry codes, while the original value and decoding context remain available
for executor reconstruction and auditing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any


@dataclass(frozen=True)
class GeometryGroupSpec:
    name: str
    codebook_size: int = 1024
    transform: str = "signed_asinh"
    default_scale: float = 1.0
    minimum: float | None = None
    maximum: float | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(payload: dict[str, Any]) -> "GeometryGroupSpec":
        return GeometryGroupSpec(**payload)


DEFAULT_GROUP_SPECS: dict[str, GeometryGroupSpec] = {
    "LENGTH": GeometryGroupSpec("LENGTH", transform="signed_asinh", default_scale=10.0),
    "COORDINATE": GeometryGroupSpec("COORDINATE", transform="signed_asinh", default_scale=10.0),
    "ANGLE": GeometryGroupSpec("ANGLE", transform="angle", default_scale=math.pi),
    "ANGLE_DEGREES": GeometryGroupSpec(
        "ANGLE_DEGREES",
        transform="linear",
        default_scale=180.0,
        minimum=-360.0,
        maximum=360.0,
    ),
    "RATIO": GeometryGroupSpec("RATIO", transform="linear", default_scale=1.0, minimum=-2.0, maximum=2.0),
    "POSITIVE": GeometryGroupSpec("POSITIVE", transform="positive_log", default_scale=1.0, minimum=0.0),
    "INTEGER": GeometryGroupSpec("INTEGER", transform="signed_asinh", default_scale=8.0),
    "GENERIC": GeometryGroupSpec("GENERIC", transform="signed_asinh", default_scale=1.0),
    "FUSION_EXECUTION": GeometryGroupSpec("FUSION_EXECUTION", codebook_size=1000, transform="identity_code"),
    "FUSION_PLANE": GeometryGroupSpec("FUSION_PLANE", codebook_size=1000, transform="identity_code"),
    "FUSION_BBOX": GeometryGroupSpec("FUSION_BBOX", codebook_size=1000, transform="identity_code"),
    "FUSION_CURVE": GeometryGroupSpec("FUSION_CURVE", codebook_size=1000, transform="identity_code"),
}


_LENGTH_WORDS = {
    "distance",
    "radius",
    "diameter",
    "length",
    "width",
    "height",
    "depth",
    "thickness",
    "offset",
    "spacing",
    "pitch",
    "size",
    "major_radius",
    "minor_radius",
    "len",
    "until",
    "cborediameter",
    "cboredepth",
    "cskdiameter",
}
_COORD_WORDS = {
    "x",
    "y",
    "z",
    "u",
    "v",
    "origin",
    "center",
    "start",
    "end",
    "point",
    "position",
    "translation",
    "vector",
    "vec",
    "axisstartpoint",
    "axisendpoint",
    "centerpoint",
    "pnt",
    "pntlist",
}
_ANGLE_WORDS = {"angle", "angledegrees", "rotation", "taper", "sweep"}
_RATIO_WORDS = {"ratio", "scale", "factor", "fraction", "normalized", "normal"}
_INTEGER_WORDS = {"count", "number", "instances", "copies", "teeth", "segments", "index"}
_POSITIVE_WORDS = {"area", "volume", "mass"}


def _path_words(path: str) -> set[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", path)
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", expanded).lower()
    return {item for item in normalized.split("_") if item}


def infer_geometry_group(path: str, value: Any | None = None) -> str:
    words = _path_words(path)
    if "angledegrees" in words or "degrees" in words or ({"angle", "degree"} <= words):
        return "ANGLE_DEGREES"
    if words & _ANGLE_WORDS:
        return "ANGLE"
    if words & _LENGTH_WORDS:
        return "LENGTH"
    if words & _COORD_WORDS:
        return "COORDINATE"
    if words & _RATIO_WORDS:
        return "RATIO"
    if words & _INTEGER_WORDS or isinstance(value, int):
        return "INTEGER"
    if words & _POSITIVE_WORDS:
        return "POSITIVE"
    return "GENERIC"


class TypedScalarQuantizer:
    def __init__(self, specs: dict[str, GeometryGroupSpec] | None = None) -> None:
        self.specs = dict(DEFAULT_GROUP_SPECS)
        if specs:
            self.specs.update({str(key).upper(): value for key, value in specs.items()})

    def spec(self, group: str) -> GeometryGroupSpec:
        key = str(group).upper()
        if key not in self.specs:
            self.specs[key] = GeometryGroupSpec(key)
        return self.specs[key]

    @staticmethod
    def _clamp_unit(value: float) -> float:
        return max(-1.0, min(1.0, value))

    def normalize(self, value: float, group: str, *, scale: float | None = None) -> float:
        spec = self.spec(group)
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Cannot quantize non-finite value {numeric} for {group}")
        if spec.transform == "identity_code":
            return numeric
        if spec.minimum is not None:
            numeric = max(spec.minimum, numeric)
        if spec.maximum is not None:
            numeric = min(spec.maximum, numeric)
        effective_scale = max(abs(float(scale if scale is not None else spec.default_scale)), 1.0e-8)
        if spec.transform == "signed_asinh":
            return self._clamp_unit(math.asinh(numeric / effective_scale) / 4.0)
        if spec.transform == "positive_log":
            normalized = math.log1p(max(0.0, numeric) / effective_scale) / 8.0
            return self._clamp_unit(2.0 * normalized - 1.0)
        if spec.transform == "angle":
            wrapped = ((numeric + math.pi) % (2.0 * math.pi)) - math.pi
            return self._clamp_unit(wrapped / math.pi)
        if spec.transform == "linear":
            low = spec.minimum if spec.minimum is not None else -effective_scale
            high = spec.maximum if spec.maximum is not None else effective_scale
            if high <= low:
                return 0.0
            return self._clamp_unit(2.0 * (numeric - low) / (high - low) - 1.0)
        raise ValueError(f"Unknown geometry transform {spec.transform!r}")

    def denormalize(self, normalized: float, group: str, *, scale: float | None = None) -> float:
        spec = self.spec(group)
        x = self._clamp_unit(float(normalized))
        effective_scale = max(abs(float(scale if scale is not None else spec.default_scale)), 1.0e-8)
        if spec.transform == "identity_code":
            return x
        if spec.transform == "signed_asinh":
            return math.sinh(x * 4.0) * effective_scale
        if spec.transform == "positive_log":
            return math.expm1(((x + 1.0) * 0.5) * 8.0) * effective_scale
        if spec.transform == "angle":
            return x * math.pi
        if spec.transform == "linear":
            low = spec.minimum if spec.minimum is not None else -effective_scale
            high = spec.maximum if spec.maximum is not None else effective_scale
            return low + ((x + 1.0) * 0.5) * (high - low)
        raise ValueError(f"Unknown geometry transform {spec.transform!r}")

    def encode(self, value: float, group: str, *, scale: float | None = None) -> int:
        spec = self.spec(group)
        if spec.transform == "identity_code":
            code = int(round(float(value)))
            if code < 0 or code >= spec.codebook_size:
                raise ValueError(f"Code {code} out of range for {group} ({spec.codebook_size})")
            return code
        normalized = self.normalize(value, group, scale=scale)
        position = (normalized + 1.0) * 0.5 * (spec.codebook_size - 1)
        return int(max(0, min(spec.codebook_size - 1, round(position))))

    def decode(self, code: int, group: str, *, scale: float | None = None) -> float:
        spec = self.spec(group)
        code = int(max(0, min(spec.codebook_size - 1, int(code))))
        if spec.transform == "identity_code":
            return float(code)
        normalized = 2.0 * code / max(spec.codebook_size - 1, 1) - 1.0
        return self.denormalize(normalized, group, scale=scale)

    def metadata(self) -> dict[str, Any]:
        return {name: spec.to_json() for name, spec in sorted(self.specs.items())}
