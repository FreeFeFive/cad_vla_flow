"""Deterministic CAD-length quantization at a 0.001 mm resolution.

The integer tick is the only authoritative representation defined here.  A
floating-point millimetre value is converted to its exact integer ratio and
rounded with integer arithmetic; platform ``round`` implementations never
participate.  Floating-point millimetres are derived from ticks only at the
CAD-kernel boundary.

The module is intentionally independent of Profile, compiler, and executor
code so that datasets, checkpoints, and runtime preflight checks can bind the
same small, content-addressed contract.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
from numbers import Integral
import re


CAD_LENGTH_QUANTIZATION_CONTRACT_SCHEMA = (
    "cad_vla_flow.cad_length_quantization_contract.v1"
)
CAD_LENGTH_QUANTIZATION_AUDIT_SCHEMA = (
    "cad_vla_flow.cad_length_quantization_audit.v1"
)
CAD_LENGTH_QUANTIZATION_FIELD_SCHEMA = (
    "cad_vla_flow.cad_length_quantization_field.v1"
)
CAD_LENGTH_TICK_PAYLOAD_SCHEMA = "cad_vla_flow.cad_length_tick_payload.v1"
CAD_LENGTH_TICK_CONTRACT_ID = "cad_vla_flow.cad_length_ticks.v1"

TICKS_PER_MM = 1000
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class CADQuantizationError(ValueError):
    """Raised when a value cannot satisfy the CAD length tick contract."""


def _make_contract() -> dict[str, object]:
    return {
        "schema": CAD_LENGTH_QUANTIZATION_CONTRACT_SCHEMA,
        "contract_id": CAD_LENGTH_TICK_CONTRACT_ID,
        "length_unit": "mm",
        "tick": {
            "numerator_mm": 1,
            "denominator": TICKS_PER_MM,
            "ticks_per_mm": TICKS_PER_MM,
        },
        "storage": {
            "kind": "signed_integer",
            "bits": 64,
            "minimum": INT64_MIN,
            "maximum": INT64_MAX,
            "canonical_zero": 0,
        },
        "rounding": {
            "mode": "nearest_ties_to_even",
            "arithmetic": "exact_integer_ratio",
            "tie_rule": "increment_magnitude_if_floor_is_odd",
        },
        "input": {
            "finite_required": True,
            "boolean_rejected": True,
        },
        "kernel_derivation": "float(ticks) / 1000.0 at CAD-kernel boundary",
        "canonical_tick_payload": {
            "schema": CAD_LENGTH_TICK_PAYLOAD_SCHEMA,
            "encoding": "utf-8",
            "object_keys": "lexicographically_sorted",
            "separators": [",", ":"],
            "floating_point_values": "forbidden",
        },
    }


def _canonical_value(value: object, *, path: str = "$") -> object:
    """Return a JSON-native tree while rejecting ambiguous numeric values."""

    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise CADQuantizationError(
                    f"canonical JSON key at {path} must be a string, got {type(key).__name__}"
                )
            result[key] = _canonical_value(child, path=f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _canonical_value(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    raise CADQuantizationError(
        f"canonical JSON value at {path} has unsupported type "
        f"{type(value).__name__}; floating-point values are forbidden"
    )


def canonical_json_bytes(value: object) -> bytes:
    """Encode a float-free JSON value with the contract's canonical settings."""

    canonical = _canonical_value(value)
    return json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: object) -> str:
    """Hash a value after strict, float-free canonical JSON encoding."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


# This is deliberately a plain JSON dictionary so it can be embedded directly
# in manifests and reports.  Validation reconstructs the expected dictionary,
# rather than trusting a possibly mutated imported object.
CAD_LENGTH_QUANTIZATION_CONTRACT: dict[str, object] = _make_contract()
CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256 = canonical_sha256(
    CAD_LENGTH_QUANTIZATION_CONTRACT
)


def assert_cad_length_quantization_contract(
    actual: Mapping[str, object],
    *,
    label: str = "CAD length quantization contract",
) -> None:
    """Require an embedded contract to exactly match this implementation."""

    if not isinstance(actual, Mapping):
        raise CADQuantizationError(f"{label} must be an object")
    expected = _make_contract()
    try:
        actual_digest = canonical_sha256(actual)
    except CADQuantizationError as exc:
        raise CADQuantizationError(f"{label} is not canonical: {exc}") from exc
    expected_digest = canonical_sha256(expected)
    if actual_digest != expected_digest or dict(actual) != expected:
        raise CADQuantizationError(
            f"{label} mismatch: expected {expected_digest}, got {actual_digest}"
        )


def round_ratio_ties_to_even(numerator: int, denominator: int) -> int:
    """Round an exact rational to the nearest integer, with ties to even.

    The implementation is symmetric about zero and uses only unbounded Python
    integer operations.  It therefore does not inherit host floating-point or
    language-specific rounding behaviour.
    """

    if isinstance(numerator, bool) or not isinstance(numerator, Integral):
        raise CADQuantizationError("numerator must be an integer")
    if isinstance(denominator, bool) or not isinstance(denominator, Integral):
        raise CADQuantizationError("denominator must be an integer")
    numerator = int(numerator)
    denominator = int(denominator)
    if denominator == 0:
        raise CADQuantizationError("denominator must not be zero")
    if denominator < 0:
        numerator = -numerator
        denominator = -denominator

    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    doubled_remainder = remainder * 2
    if doubled_remainder > denominator or (
        doubled_remainder == denominator and quotient % 2 == 1
    ):
        quotient += 1
    result = sign * quotient
    return 0 if result == 0 else result


def _checked_tick(value: object, *, label: str = "ticks") -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise CADQuantizationError(f"{label} must be an integer")
    ticks = int(value)
    if ticks < INT64_MIN or ticks > INT64_MAX:
        raise CADQuantizationError(
            f"{label}={ticks} is outside signed int64 "
            f"[{INT64_MIN}, {INT64_MAX}]"
        )
    return ticks


def quantize_mm_ratio(numerator: int, denominator: int) -> int:
    """Quantize an exact millimetre rational to a checked signed-int64 tick."""

    if isinstance(numerator, bool) or not isinstance(numerator, Integral):
        raise CADQuantizationError("millimetre numerator must be an integer")
    if isinstance(denominator, bool) or not isinstance(denominator, Integral):
        raise CADQuantizationError("millimetre denominator must be an integer")
    if int(denominator) == 0:
        raise CADQuantizationError("millimetre denominator must not be zero")
    ticks = round_ratio_ties_to_even(
        int(numerator) * TICKS_PER_MM,
        int(denominator),
    )
    return _checked_tick(ticks, label="quantized ticks")


def _value_ratio(value: object) -> tuple[int, int, str, dict[str, str]]:
    if isinstance(value, bool):
        raise CADQuantizationError("CAD length must not be boolean")
    if isinstance(value, Integral):
        integer = int(value)
        return integer, 1, "integer_mm", {"decimal": str(integer)}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CADQuantizationError("CAD length must be finite")
        numerator, denominator = value.as_integer_ratio()
        return numerator, denominator, "ieee754_binary64_mm", {
            "float_hex": value.hex()
        }
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise CADQuantizationError("CAD length must be finite")
        numerator, denominator = value.as_integer_ratio()
        return numerator, denominator, "decimal_mm", {
            "decimal_lexeme": str(value)
        }
    if isinstance(value, Fraction):
        return value.numerator, value.denominator, "rational_mm", {
            "fraction": f"{value.numerator}/{value.denominator}"
        }
    raise CADQuantizationError(
        "CAD length must be int, float, Decimal, or Fraction; "
        f"got {type(value).__name__}"
    )


def quantize_mm(value: object) -> int:
    """Quantize a finite millimetre value using its exact integer ratio."""

    numerator, denominator, _, _ = _value_ratio(value)
    return quantize_mm_ratio(numerator, denominator)


def ticks_to_mm(ticks: int) -> float:
    """Derive a float millimetre value for a CAD-kernel API boundary."""

    return _checked_tick(ticks) / float(TICKS_PER_MM)


def ticks_to_fixed_mm(ticks: int) -> str:
    """Return the exact human-readable millimetre value with three decimals."""

    checked = _checked_tick(ticks)
    sign = "-" if checked < 0 else ""
    magnitude = abs(checked)
    return (
        f"{sign}{magnitude // TICKS_PER_MM}."
        f"{magnitude % TICKS_PER_MM:03d}"
    )


def _reduced_ratio(numerator: int, denominator: int) -> dict[str, str]:
    if denominator <= 0:
        raise AssertionError("internal ratio denominator must be positive")
    common = math.gcd(abs(numerator), denominator)
    return {
        "numerator": str(numerator // common),
        "denominator": str(denominator // common),
    }


def quantize_mm_with_audit(
    value: object,
    *,
    path: str,
    semantic: str | None = None,
    frame: str | None = None,
) -> tuple[int, dict[str, object]]:
    """Quantize one value and return its exact, float-free audit field."""

    if not isinstance(path, str) or not path:
        raise CADQuantizationError("audit path must be a non-empty string")
    if semantic is not None and (not isinstance(semantic, str) or not semantic):
        raise CADQuantizationError("audit semantic must be a non-empty string")
    if frame is not None and (not isinstance(frame, str) or not frame):
        raise CADQuantizationError("audit frame must be a non-empty string")

    numerator, denominator, raw_kind, raw_representation = _value_ratio(value)
    if denominator < 0:
        numerator = -numerator
        denominator = -denominator
    ticks = quantize_mm_ratio(numerator, denominator)

    # quantized - raw, in millimetres
    error_numerator = ticks * denominator - numerator * TICKS_PER_MM
    error_denominator = TICKS_PER_MM * denominator
    abs_error_numerator = abs(error_numerator)

    _, scaled_remainder = divmod(abs(numerator * TICKS_PER_MM), denominator)
    tie = scaled_remainder * 2 == denominator
    half_margin_numerator = abs(scaled_remainder * 2 - denominator)
    half_margin_denominator = denominator * 2

    field: dict[str, object] = {
        "schema": CAD_LENGTH_QUANTIZATION_FIELD_SCHEMA,
        "path": path,
        "raw": {
            "kind": raw_kind,
            **raw_representation,
            "numerator_mm": str(numerator),
            "denominator_mm": str(denominator),
        },
        "quantized": {
            "ticks": ticks,
            "mm_fixed_3": ticks_to_fixed_mm(ticks),
        },
        "error": {
            "signed_mm": _reduced_ratio(error_numerator, error_denominator),
            "absolute_mm": _reduced_ratio(
                abs_error_numerator, error_denominator
            ),
            "within_half_tick": (
                abs_error_numerator * 2 * TICKS_PER_MM <= error_denominator
            ),
        },
        "rounding": {
            "tie": tie,
            "half_tick_margin_ticks": _reduced_ratio(
                half_margin_numerator, half_margin_denominator
            ),
        },
    }
    if semantic is not None:
        field["semantic"] = semantic
    if frame is not None:
        field["frame"] = frame
    return ticks, field


def _field_abs_error(field: Mapping[str, object]) -> Fraction:
    try:
        error = field["error"]
        if not isinstance(error, Mapping):
            raise TypeError
        absolute = error["absolute_mm"]
        if not isinstance(absolute, Mapping):
            raise TypeError
        return Fraction(
            int(str(absolute["numerator"])),
            int(str(absolute["denominator"])),
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise CADQuantizationError(
            f"audit field {field.get('path')!r} has invalid absolute error"
        ) from exc


def build_quantization_audit(
    fields: Iterable[Mapping[str, object]],
    *,
    source_sha256: str | None = None,
) -> dict[str, object]:
    """Build a deterministic audit and bind its canonical tick payload."""

    if source_sha256 is not None and not _SHA256_PATTERN.fullmatch(source_sha256):
        raise CADQuantizationError("source_sha256 must be lowercase SHA-256")

    collected: list[dict[str, object]] = []
    seen_paths: set[str] = set()
    tick_payload: dict[str, int] = {}
    changed_count = 0
    tie_count = 0
    max_error = Fraction(0, 1)
    max_error_path: str | None = None

    for raw_field in fields:
        if not isinstance(raw_field, Mapping):
            raise CADQuantizationError("every audit field must be an object")
        field = deepcopy(dict(raw_field))
        if field.get("schema") != CAD_LENGTH_QUANTIZATION_FIELD_SCHEMA:
            raise CADQuantizationError("audit field schema is missing or invalid")
        path = field.get("path")
        if not isinstance(path, str) or not path:
            raise CADQuantizationError("audit field path must be a non-empty string")
        if path in seen_paths:
            raise CADQuantizationError(f"duplicate audit field path: {path}")
        seen_paths.add(path)

        quantized = field.get("quantized")
        if not isinstance(quantized, Mapping):
            raise CADQuantizationError(f"audit field {path!r} has no quantized value")
        ticks = _checked_tick(quantized.get("ticks"), label=f"{path}.ticks")
        if quantized.get("mm_fixed_3") != ticks_to_fixed_mm(ticks):
            raise CADQuantizationError(
                f"audit field {path!r} has inconsistent mm_fixed_3"
            )
        tick_payload[path] = ticks

        error = field.get("error")
        rounding = field.get("rounding")
        if not isinstance(error, Mapping) or not isinstance(rounding, Mapping):
            raise CADQuantizationError(f"audit field {path!r} is incomplete")
        absolute_error = _field_abs_error(field)
        if absolute_error > max_error:
            max_error = absolute_error
            max_error_path = path
        if absolute_error != 0:
            changed_count += 1
        if rounding.get("tie") is True:
            tie_count += 1
        elif rounding.get("tie") is not False:
            raise CADQuantizationError(f"audit field {path!r} has invalid tie flag")
        collected.append(field)

    collected.sort(key=lambda field: str(field["path"]))
    max_error_json = _reduced_ratio(max_error.numerator, max_error.denominator)
    body: dict[str, object] = {
        "schema": CAD_LENGTH_QUANTIZATION_AUDIT_SCHEMA,
        "contract": _make_contract(),
        "contract_sha256": CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
        "canonical_tick_payload_sha256": canonical_tick_payload_sha256(
            tick_payload
        ),
        "fields": collected,
        "summary": {
            "field_count": len(collected),
            "changed_count": changed_count,
            "tie_count": tie_count,
            "max_absolute_error_mm": max_error_json,
            "max_absolute_error_path": max_error_path,
        },
    }
    if source_sha256 is not None:
        body["source_sha256"] = source_sha256
    result = dict(body)
    result["audit_sha256"] = canonical_sha256(body)
    return result


def _checked_tick_payload(value: object, *, path: str = "$") -> object:
    if isinstance(value, bool):
        return value
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, Integral):
        return _checked_tick(value, label=path)
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise CADQuantizationError(
                    f"tick payload key at {path} must be a string"
                )
            result[key] = _checked_tick_payload(child, path=f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _checked_tick_payload(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    raise CADQuantizationError(
        f"tick payload value at {path} has unsupported type {type(value).__name__}; "
        "floating-point values are forbidden"
    )


def canonical_tick_payload_sha256(payload: object) -> str:
    """Hash a tick payload together with its exact quantization contract."""

    checked_payload = _checked_tick_payload(payload)
    envelope = {
        "schema": CAD_LENGTH_TICK_PAYLOAD_SCHEMA,
        "contract_id": CAD_LENGTH_TICK_CONTRACT_ID,
        "contract_sha256": CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
        "payload": checked_payload,
    }
    return canonical_sha256(envelope)


__all__ = [
    "CAD_LENGTH_QUANTIZATION_AUDIT_SCHEMA",
    "CAD_LENGTH_QUANTIZATION_CONTRACT",
    "CAD_LENGTH_QUANTIZATION_CONTRACT_SCHEMA",
    "CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256",
    "CAD_LENGTH_QUANTIZATION_FIELD_SCHEMA",
    "CAD_LENGTH_TICK_CONTRACT_ID",
    "CAD_LENGTH_TICK_PAYLOAD_SCHEMA",
    "CADQuantizationError",
    "INT64_MAX",
    "INT64_MIN",
    "TICKS_PER_MM",
    "assert_cad_length_quantization_contract",
    "build_quantization_audit",
    "canonical_json_bytes",
    "canonical_sha256",
    "canonical_tick_payload_sha256",
    "quantize_mm",
    "quantize_mm_ratio",
    "quantize_mm_with_audit",
    "round_ratio_ties_to_even",
    "ticks_to_fixed_mm",
    "ticks_to_mm",
]
