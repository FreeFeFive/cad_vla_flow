"""Exact, type-tagged hashing for finite JSON-like diagnostic summaries.

CAD length payloads remain governed by :mod:`cad_vla_flow.cad_quantization`
and may never contain floating-point values. Reports and build summaries are
a different domain: they legitimately contain finite diagnostic floats. This
module projects those values to an unambiguous, float-free tree before using
the existing strict canonical encoder.

The projection distinguishes booleans, integers and floating-point values.
Every finite float is represented by its exact binary64 integer ratio, so the
digest never depends on a decimal pretty-printer. Negative zero is
canonicalised to ``0 / 1``. NaN and infinities fail closed.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from numbers import Integral, Real
from typing import Any

from cad_vla_flow.cad_quantization import canonical_sha256


SUMMARY_HASH_CONTRACT_SCHEMA = "cad_vla_flow.typed_finite_json_sha256.v1"
SUMMARY_HASH_PREIMAGE_SCHEMA = "cad_vla_flow.typed_finite_json_preimage.v1"

SUMMARY_HASH_CONTRACT: dict[str, Any] = {
    "schema": SUMMARY_HASH_CONTRACT_SCHEMA,
    "digest": "sha256",
    "canonical_encoder": "cad_vla_flow.float_free_sorted_json_utf8.v1",
    "type_projection": {
        "null": '["null"]',
        "boolean": '["bool",value]',
        "integer": '["int",value]',
        "string": '["string",value]',
        "array": '["array",projected_items]',
        "object": '["object",sorted_key_projected_value_pairs]',
        "finite_float": '["float64_ratio",numerator,denominator]',
    },
    "float_input": "finite_python_binary64_after_float_conversion",
    "float_encoding": "exact_integer_ratio",
    "negative_zero": "canonical_0_over_1",
    "non_finite_float": "forbidden",
    "object_keys": "unicode_lexicographic_order",
}
SUMMARY_HASH_CONTRACT_SHA256 = canonical_sha256(SUMMARY_HASH_CONTRACT)


class SummaryHashError(ValueError):
    """Raised when a diagnostic summary cannot enter the formal hash domain."""


def typed_finite_json_projection(value: Any, *, path: str = "$") -> list[Any]:
    """Project a finite JSON-like value to a type-tagged, float-free tree."""

    if value is None:
        return ["null"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, Integral):
        return ["int", int(value)]
    if isinstance(value, str):
        return ["string", value]
    if isinstance(value, Real):
        binary64 = float(value)
        if not math.isfinite(binary64):
            raise SummaryHashError(f"non-finite float at {path}")
        numerator, denominator = (
            (0, 1) if binary64 == 0.0 else binary64.as_integer_ratio()
        )
        return ["float64_ratio", numerator, denominator]
    if isinstance(value, Mapping):
        pairs: list[list[Any]] = []
        for key in sorted(value):
            if not isinstance(key, str):
                raise SummaryHashError(
                    f"summary key at {path} must be a string, got {type(key).__name__}"
                )
            pairs.append(
                [key, typed_finite_json_projection(value[key], path=f"{path}.{key}")]
            )
        return ["object", pairs]
    if isinstance(value, (list, tuple)):
        return [
            "array",
            [
                typed_finite_json_projection(child, path=f"{path}[{index}]")
                for index, child in enumerate(value)
            ],
        ]
    raise SummaryHashError(
        f"unsupported summary value at {path}: {type(value).__name__}"
    )


def summary_content_sha256(value: Any) -> str:
    """Hash *value* under the exact typed finite-JSON summary contract."""

    preimage = {
        "schema": SUMMARY_HASH_PREIMAGE_SCHEMA,
        "summary_hash_contract_sha256": SUMMARY_HASH_CONTRACT_SHA256,
        "projected_value": typed_finite_json_projection(value),
    }
    return canonical_sha256(preimage)


def summary_hash_metadata() -> dict[str, Any]:
    """Return immutable-by-copy metadata to embed beside a summary digest."""

    return {
        "summary_hash_contract": deepcopy(SUMMARY_HASH_CONTRACT),
        "summary_hash_contract_sha256": SUMMARY_HASH_CONTRACT_SHA256,
    }
