"""Formal typed contract for coarse-to-fine CAD length parameters.

This module deliberately does not depend on the legacy learned Joint FSQ.  A
scalar magnitude is first made scale-invariant, mapped monotonically through
an ``asinh`` transform, and assigned to an exact ordered bin.  A continuous
model is then responsible only for the within-bin unit residual.

The contract is fail-closed:

* unknown extent types and incompatible directions are rejected;
* values outside the declared magnitude domain are rejected, never clipped;
* residuals outside their exact bin domain are rejected, never clamped; and
* every encoded ground-truth value is decoded and re-encoded before return.

Bin intervals are lower-inclusive and upper-exclusive, except for the final
bin which includes the formal upper domain boundary.  This makes every valid
magnitude representation canonical.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum, IntEnum
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import torch


ORDERED_MAGNITUDE_FSQ_SCHEMA = "cad_vla_flow.ordered_magnitude_fsq.v1"
PARAMETER_EXECUTION_CONTRACT_SCHEMA = (
    "cad_vla_flow.parameter_execution_contract.v1"
)
CURRENT_EXECUTOR_EXTENT_TYPES = ("OneSideFeatureExtentType",)
CURRENT_EXECUTOR_OPERATIONS = (
    "JoinFeatureOperation",
    "CutFeatureOperation",
)
CURRENT_EXECUTOR_SCHEMA = "freecad.part.extrude_boolean.v2"


class ParameterContractError(ValueError):
    """Raised when a typed CAD parameter violates the formal contract."""


class Direction(IntEnum):
    """Direction relative to the canonical, pointer-oriented support normal."""

    NOT_APPLICABLE = 0
    PLUS = 1
    MINUS = 2
    BOTH = 3

    @property
    def label(self) -> str:
        return {
            Direction.NOT_APPLICABLE: "N/A",
            Direction.PLUS: "PLUS",
            Direction.MINUS: "MINUS",
            Direction.BOTH: "BOTH",
        }[self]

    @classmethod
    def parse(cls, value: "Direction | str | int") -> "Direction":
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            raise ParameterContractError("direction must not be boolean")
        if isinstance(value, int):
            try:
                return cls(value)
            except ValueError as exc:
                raise ParameterContractError(f"unknown direction id {value}") from exc
        normalized = str(value).strip().upper().replace("_", "-")
        aliases = {
            "N/A": cls.NOT_APPLICABLE,
            "NA": cls.NOT_APPLICABLE,
            "NOT-APPLICABLE": cls.NOT_APPLICABLE,
            "PLUS": cls.PLUS,
            "MINUS": cls.MINUS,
            "BOTH": cls.BOTH,
        }
        if normalized not in aliases:
            raise ParameterContractError(f"unknown direction {value!r}")
        return aliases[normalized]


class ExtentKind(str, Enum):
    ONE_SIDE = "ONE_SIDE"
    SYMMETRIC = "SYMMETRIC"
    TWO_SIDES = "TWO_SIDES"
    THROUGH_ALL = "THROUGH_ALL"
    TO_ENTITY = "TO_ENTITY"


@dataclass(frozen=True)
class ExtentRule:
    kind: ExtentKind
    magnitude_count: int
    allowed_directions: tuple[Direction, ...]

    @property
    def requires_magnitude(self) -> bool:
        return self.magnitude_count > 0

    def validate(self) -> None:
        if self.magnitude_count < 0:
            raise ParameterContractError("extent magnitude_count must be non-negative")
        if not self.allowed_directions:
            raise ParameterContractError("extent must allow at least one direction")
        if len(set(self.allowed_directions)) != len(self.allowed_directions):
            raise ParameterContractError("extent contains duplicate directions")


_EXTENT_ALIASES: dict[str, ExtentKind] = {
    "distanceextenttype": ExtentKind.ONE_SIDE,
    "onesideextenttype": ExtentKind.ONE_SIDE,
    "onesidefeatureextenttype": ExtentKind.ONE_SIDE,
    "symmetricextenttype": ExtentKind.SYMMETRIC,
    "symmetricfeatureextenttype": ExtentKind.SYMMETRIC,
    "twosidesextenttype": ExtentKind.TWO_SIDES,
    "twosidesfeatureextenttype": ExtentKind.TWO_SIDES,
    "throughallextenttype": ExtentKind.THROUGH_ALL,
    "throughallfeatureextenttype": ExtentKind.THROUGH_ALL,
    "toentityextenttype": ExtentKind.TO_ENTITY,
    "toentityfeatureextenttype": ExtentKind.TO_ENTITY,
    "uptofaceextenttype": ExtentKind.TO_ENTITY,
    "uptofacefeatureextenttype": ExtentKind.TO_ENTITY,
}

_EXTENT_RULES: dict[ExtentKind, ExtentRule] = {
    ExtentKind.ONE_SIDE: ExtentRule(
        ExtentKind.ONE_SIDE,
        1,
        (Direction.PLUS, Direction.MINUS),
    ),
    ExtentKind.SYMMETRIC: ExtentRule(
        ExtentKind.SYMMETRIC,
        1,
        (Direction.BOTH,),
    ),
    ExtentKind.TWO_SIDES: ExtentRule(
        ExtentKind.TWO_SIDES,
        2,
        (Direction.BOTH,),
    ),
    ExtentKind.THROUGH_ALL: ExtentRule(
        ExtentKind.THROUGH_ALL,
        0,
        (Direction.NOT_APPLICABLE,),
    ),
    ExtentKind.TO_ENTITY: ExtentRule(
        ExtentKind.TO_ENTITY,
        0,
        (Direction.NOT_APPLICABLE,),
    ),
}


def extent_rule(extent_type: str | ExtentKind) -> ExtentRule:
    """Return the exact parameter rule for a supported extent type."""

    if isinstance(extent_type, ExtentKind):
        kind = extent_type
    else:
        normalized = "".join(character for character in str(extent_type).lower() if character.isalnum())
        kind = _EXTENT_ALIASES.get(normalized)
        if kind is None:
            raise ParameterContractError(f"unsupported extent type {extent_type!r}")
    rule = _EXTENT_RULES[kind]
    rule.validate()
    return rule


@dataclass(frozen=True)
class ParameterExecutionContract:
    """Vocabulary-indexed parameter subset executable by the CAD backend.

    ``extent_rule`` describes the abstract parameter semantics of every known
    extent.  This contract is deliberately narrower: it binds those semantics
    to what the deployed compiler/executor can actually execute today.  An
    unsupported vocabulary entry remains present for stable token ids but has
    no valid logit and can never become a training target or sampled action.
    """

    vocabulary_operations: tuple[str, ...]
    supported_operations: tuple[str, ...]
    vocabulary_extent_types: tuple[str, ...]
    supported_extent_types: tuple[str, ...]
    distance_codebook_size: int
    executor_schema: str = CURRENT_EXECUTOR_SCHEMA
    schema: str = PARAMETER_EXECUTION_CONTRACT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != PARAMETER_EXECUTION_CONTRACT_SCHEMA:
            raise ParameterContractError(
                f"parameter execution schema is {self.schema!r}, expected "
                f"{PARAMETER_EXECUTION_CONTRACT_SCHEMA!r}"
            )
        if self.executor_schema != CURRENT_EXECUTOR_SCHEMA:
            raise ParameterContractError(
                f"unsupported executor schema {self.executor_schema!r}"
            )
        operations = tuple(str(value) for value in self.vocabulary_operations)
        supported_operations = tuple(
            str(value) for value in self.supported_operations
        )
        vocabulary = tuple(str(value) for value in self.vocabulary_extent_types)
        supported = tuple(str(value) for value in self.supported_extent_types)
        if not operations or len(set(operations)) != len(operations):
            raise ParameterContractError(
                "operation vocabulary must be non-empty and unique"
            )
        if not supported_operations or len(set(supported_operations)) != len(
            supported_operations
        ):
            raise ParameterContractError(
                "supported operations must be non-empty and unique"
            )
        unavailable_operations = set(supported_operations).difference(operations)
        if unavailable_operations:
            raise ParameterContractError(
                "configured executable operations are absent from vocabulary: "
                + repr(sorted(unavailable_operations))
            )
        undeployed_operations = set(supported_operations).difference(
            CURRENT_EXECUTOR_OPERATIONS
        )
        if undeployed_operations:
            raise ParameterContractError(
                "configured operations are not executable by the current CAD "
                f"backend: {sorted(undeployed_operations)}"
            )
        if not vocabulary or len(set(vocabulary)) != len(vocabulary):
            raise ParameterContractError(
                "vocabulary extent types must be non-empty and unique"
            )
        if not supported or len(set(supported)) != len(supported):
            raise ParameterContractError(
                "supported extent types must be non-empty and unique"
            )
        unavailable = set(supported).difference(vocabulary)
        if unavailable:
            raise ParameterContractError(
                "configured executable extents are absent from vocabulary: "
                + repr(sorted(unavailable))
            )
        undeployed = set(supported).difference(CURRENT_EXECUTOR_EXTENT_TYPES)
        if undeployed:
            raise ParameterContractError(
                "configured extents are not executable by the current CAD "
                f"backend: {sorted(undeployed)}"
            )
        count = _integer(
            self.distance_codebook_size, name="distance_codebook_size"
        )
        if count < 2:
            raise ParameterContractError(
                "distance_codebook_size must be at least two"
            )
        for extent_type in supported:
            rule = extent_rule(extent_type)
            if rule.kind is not ExtentKind.ONE_SIDE or rule.magnitude_count != 1:
                raise ParameterContractError(
                    f"current executor requires a one-sided single-distance "
                    f"extent, got {extent_type!r}"
                )
            if set(rule.allowed_directions) != {
                Direction.PLUS,
                Direction.MINUS,
            }:
                raise ParameterContractError(
                    f"current executor direction contract differs for {extent_type!r}"
                )
        object.__setattr__(self, "vocabulary_operations", operations)
        object.__setattr__(self, "supported_operations", supported_operations)
        object.__setattr__(self, "vocabulary_extent_types", vocabulary)
        object.__setattr__(self, "supported_extent_types", supported)
        object.__setattr__(self, "distance_codebook_size", count)

    @classmethod
    def from_config(
        cls,
        payload: Mapping[str, Any],
        *,
        vocabulary_operations: Sequence[str],
        vocabulary_extent_types: Sequence[str],
        distance_codebook_size: int,
    ) -> "ParameterExecutionContract":
        expected = {
            "schema",
            "executor_schema",
            "supported_operations",
            "supported_extent_types",
        }
        supplied = set(payload)
        if supplied != expected:
            raise ParameterContractError(
                "parameter execution config keys differ: "
                f"missing={sorted(expected - supplied)}, "
                f"extra={sorted(supplied - expected)}"
            )
        supported_operations = payload["supported_operations"]
        if not isinstance(supported_operations, Sequence) or isinstance(
            supported_operations, (str, bytes)
        ):
            raise ParameterContractError(
                "supported_operations must be a sequence"
            )
        supported = payload["supported_extent_types"]
        if not isinstance(supported, Sequence) or isinstance(
            supported, (str, bytes)
        ):
            raise ParameterContractError(
                "supported_extent_types must be a sequence"
            )
        return cls(
            vocabulary_operations=tuple(
                str(value) for value in vocabulary_operations
            ),
            supported_operations=tuple(
                str(value) for value in supported_operations
            ),
            vocabulary_extent_types=tuple(
                str(value) for value in vocabulary_extent_types
            ),
            supported_extent_types=tuple(str(value) for value in supported),
            distance_codebook_size=distance_codebook_size,
            executor_schema=str(payload["executor_schema"]),
            schema=str(payload["schema"]),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ParameterExecutionContract":
        expected = {
            "schema",
            "executor_schema",
            "vocabulary_operations",
            "supported_operations",
            "vocabulary_extent_types",
            "supported_extent_types",
            "distance_codebook_size",
            "unsupported_operation_policy",
            "unsupported_extent_policy",
        }
        supplied = set(payload)
        if supplied != expected:
            raise ParameterContractError(
                "parameter execution artifact keys differ: "
                f"missing={sorted(expected - supplied)}, "
                f"extra={sorted(supplied - expected)}"
            )
        if payload["unsupported_extent_policy"] != "mask_logits_and_reject_gt":
            raise ParameterContractError(
                "unsupported extent policy must be mask_logits_and_reject_gt"
            )
        if payload["unsupported_operation_policy"] != "mask_logits_and_reject_gt":
            raise ParameterContractError(
                "unsupported operation policy must be mask_logits_and_reject_gt"
            )
        operations = payload["vocabulary_operations"]
        supported_operations = payload["supported_operations"]
        vocabulary = payload["vocabulary_extent_types"]
        supported = payload["supported_extent_types"]
        if not isinstance(operations, Sequence) or isinstance(
            operations, (str, bytes)
        ):
            raise ParameterContractError("vocabulary_operations must be a sequence")
        if not isinstance(supported_operations, Sequence) or isinstance(
            supported_operations, (str, bytes)
        ):
            raise ParameterContractError("supported_operations must be a sequence")
        if not isinstance(vocabulary, Sequence) or isinstance(
            vocabulary, (str, bytes)
        ):
            raise ParameterContractError(
                "vocabulary_extent_types must be a sequence"
            )
        if not isinstance(supported, Sequence) or isinstance(
            supported, (str, bytes)
        ):
            raise ParameterContractError(
                "supported_extent_types must be a sequence"
            )
        return cls(
            vocabulary_operations=tuple(str(value) for value in operations),
            supported_operations=tuple(
                str(value) for value in supported_operations
            ),
            vocabulary_extent_types=tuple(str(value) for value in vocabulary),
            supported_extent_types=tuple(str(value) for value in supported),
            distance_codebook_size=_integer(
                payload["distance_codebook_size"],
                name="distance_codebook_size",
            ),
            executor_schema=str(payload["executor_schema"]),
            schema=str(payload["schema"]),
        )

    @property
    def executable_operation_mask(self) -> tuple[bool, ...]:
        supported = set(self.supported_operations)
        return tuple(value in supported for value in self.vocabulary_operations)

    @property
    def executable_extent_mask(self) -> tuple[bool, ...]:
        supported = set(self.supported_extent_types)
        return tuple(value in supported for value in self.vocabulary_extent_types)

    @property
    def direction_compatibility(self) -> tuple[tuple[bool, ...], ...]:
        supported = set(self.supported_extent_types)
        rows: list[tuple[bool, ...]] = []
        for extent_type in self.vocabulary_extent_types:
            allowed = (
                set(extent_rule(extent_type).allowed_directions)
                if extent_type in supported
                else set()
            )
            rows.append(tuple(Direction(index) in allowed for index in range(len(Direction))))
        return tuple(rows)

    @property
    def distance_valid_by_extent(self) -> tuple[bool, ...]:
        supported = set(self.supported_extent_types)
        return tuple(
            value in supported and extent_rule(value).requires_magnitude
            for value in self.vocabulary_extent_types
        )

    def assert_executable_operation(self, operation: str) -> int:
        value = str(operation)
        try:
            index = self.vocabulary_operations.index(value)
        except ValueError as exc:
            raise ParameterContractError(
                f"GT operation {value!r} is absent from the bound vocabulary"
            ) from exc
        if not self.executable_operation_mask[index]:
            raise ParameterContractError(
                f"GT operation {value!r} is not executable under this contract"
            )
        return index

    def assert_executable_gt(self, extent_type: str) -> int:
        value = str(extent_type)
        try:
            index = self.vocabulary_extent_types.index(value)
        except ValueError as exc:
            raise ParameterContractError(
                f"GT extent {value!r} is absent from the bound vocabulary"
            ) from exc
        if not self.executable_extent_mask[index]:
            raise ParameterContractError(
                f"GT extent {value!r} is not executable under this contract"
            )
        return index

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "executor_schema": self.executor_schema,
            "vocabulary_operations": list(self.vocabulary_operations),
            "supported_operations": list(self.supported_operations),
            "vocabulary_extent_types": list(self.vocabulary_extent_types),
            "supported_extent_types": list(self.supported_extent_types),
            "distance_codebook_size": self.distance_codebook_size,
            "unsupported_operation_policy": "mask_logits_and_reject_gt",
            "unsupported_extent_policy": "mask_logits_and_reject_gt",
        }

    @property
    def contract_sha256(self) -> str:
        encoded = json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.executable_operation_mask, dtype=torch.bool),
            torch.tensor(self.executable_extent_mask, dtype=torch.bool),
            torch.tensor(self.direction_compatibility, dtype=torch.bool),
            torch.tensor(self.distance_valid_by_extent, dtype=torch.bool),
        )


@dataclass(frozen=True)
class OrderedMagnitudeBin:
    """One exact interval of the monotonic transformed magnitude domain."""

    code: int
    lower_unit: float
    center_unit: float
    upper_unit: float
    lower_ratio: float
    center_ratio: float
    upper_ratio: float


@dataclass(frozen=True)
class EncodedMagnitude:
    """Canonical coarse bin and within-bin continuous target."""

    code: int
    unit_residual: float
    atanh_latent: float
    magnitude_ratio: float
    bin: OrderedMagnitudeBin


@dataclass(frozen=True)
class EncodedExtentParameters:
    """Typed GT representation for an extent and all of its length fields."""

    extent: ExtentKind
    direction: Direction
    magnitudes: tuple[EncodedMagnitude, ...]

    @property
    def codes(self) -> tuple[int, ...]:
        return tuple(value.code for value in self.magnitudes)

    @property
    def residuals(self) -> tuple[float, ...]:
        return tuple(value.unit_residual for value in self.magnitudes)

    @property
    def latents(self) -> tuple[float, ...]:
        return tuple(value.atanh_latent for value in self.magnitudes)


def _finite_real(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise ParameterContractError(f"{name} must not be boolean")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ParameterContractError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ParameterContractError(f"{name} must be finite")
    return result


def _integer(value: Any, *, name: str) -> int:
    if isinstance(value, bool):
        raise ParameterContractError(f"{name} must not be boolean")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ParameterContractError(f"{name} must be an integer") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ParameterContractError(f"{name} must be an integer")
    return result


@dataclass(frozen=True)
class OrderedMagnitudeFSQ:
    """Ordered scalar quantizer with an analytic, scale-invariant domain.

    ``max_magnitude_ratio`` bounds ``abs(distance_mm) / scale_mm``.  The asinh
    transform maps that closed physical domain to ``[0, 1]`` and ``bin_count``
    uniform, ordered intervals.  Unlike a learned codebook, every code has a
    deterministic center and exact lower/upper boundary.

    ``latent_contraction`` makes the atanh training target finite even for an
    exact bin boundary.  It is an invertible coordinate transform:

    ``latent = atanh(latent_contraction * unit_residual)``.

    It is not a clamp and does not change the decoded residual.
    """

    bin_count: int = 128
    max_magnitude_ratio: float = 32.0
    latent_contraction: float = 1.0 - 2.0**-12
    schema: str = ORDERED_MAGNITUDE_FSQ_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != ORDERED_MAGNITUDE_FSQ_SCHEMA:
            raise ParameterContractError(
                f"ordered magnitude FSQ schema is {self.schema!r}, "
                f"expected {ORDERED_MAGNITUDE_FSQ_SCHEMA!r}"
            )
        count = _integer(self.bin_count, name="bin_count")
        if count < 2:
            raise ParameterContractError("bin_count must be at least 2")
        maximum = _finite_real(self.max_magnitude_ratio, name="max_magnitude_ratio")
        if maximum <= 0.0:
            raise ParameterContractError("max_magnitude_ratio must be positive")
        contraction = _finite_real(self.latent_contraction, name="latent_contraction")
        if not 0.0 < contraction < 1.0:
            raise ParameterContractError("latent_contraction must lie strictly between 0 and 1")
        # Canonicalize accepted numeric subclasses once.  This keeps serialized
        # contracts and range operations deterministic even if callers supply
        # values such as ``128.0`` or a NumPy scalar.
        object.__setattr__(self, "bin_count", count)
        object.__setattr__(self, "max_magnitude_ratio", maximum)
        object.__setattr__(self, "latent_contraction", contraction)

    @property
    def asinh_max(self) -> float:
        return math.asinh(float(self.max_magnitude_ratio))

    @property
    def maximum_latent(self) -> float:
        return math.atanh(float(self.latent_contraction))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OrderedMagnitudeFSQ":
        expected = {"bin_count", "max_magnitude_ratio", "latent_contraction", "schema"}
        supplied = set(payload)
        missing = expected - supplied
        extra = supplied - expected
        if missing or extra:
            raise ParameterContractError(
                f"ordered magnitude FSQ keys differ: missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
        return cls(
            bin_count=_integer(payload["bin_count"], name="bin_count"),
            max_magnitude_ratio=_finite_real(
                payload["max_magnitude_ratio"], name="max_magnitude_ratio"
            ),
            latent_contraction=_finite_real(
                payload["latent_contraction"], name="latent_contraction"
            ),
            schema=str(payload["schema"]),
        )

    @property
    def contract_sha256(self) -> str:
        encoded = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _unit_to_ratio(self, unit: float) -> float:
        return math.sinh(unit * self.asinh_max)

    def bin_for_code(self, code: int) -> OrderedMagnitudeBin:
        index = _integer(code, name="code")
        if not 0 <= index < self.bin_count:
            raise ParameterContractError(
                f"code {index} outside [0, {self.bin_count - 1}]"
            )
        lower_unit = index / self.bin_count
        upper_unit = (index + 1) / self.bin_count
        center_unit = (2 * index + 1) / (2 * self.bin_count)
        return OrderedMagnitudeBin(
            code=index,
            lower_unit=lower_unit,
            center_unit=center_unit,
            upper_unit=upper_unit,
            lower_ratio=self._unit_to_ratio(lower_unit),
            center_ratio=self._unit_to_ratio(center_unit),
            upper_ratio=self._unit_to_ratio(upper_unit),
        )

    @staticmethod
    def _snap_exact_boundary(scaled_unit: float) -> float:
        """Canonicalize only machine-roundoff around an exact integer boundary."""

        nearest = round(scaled_unit)
        tolerance = 32.0 * math.ulp(max(abs(scaled_unit), 1.0))
        return float(nearest) if abs(scaled_unit - nearest) <= tolerance else scaled_unit

    def residual_to_latent(self, residual: float) -> float:
        value = _finite_real(residual, name="unit_residual")
        if not -1.0 <= value <= 1.0:
            raise ParameterContractError("unit_residual must lie in [-1, 1]")
        return math.atanh(self.latent_contraction * value)

    def latent_to_residual(self, latent: float) -> float:
        value = _finite_real(latent, name="atanh_latent")
        if not -self.maximum_latent <= value <= self.maximum_latent:
            raise ParameterContractError(
                "atanh_latent lies outside the formal finite latent domain"
            )
        if value == self.maximum_latent:
            return 1.0
        if value == -self.maximum_latent:
            return -1.0
        residual = math.tanh(value) / self.latent_contraction
        if not -1.0 <= residual <= 1.0:
            raise ParameterContractError("atanh_latent decoded outside [-1, 1]")
        return residual

    def encode_magnitude(self, magnitude_mm: float, *, scale_mm: float) -> EncodedMagnitude:
        magnitude = _finite_real(magnitude_mm, name="magnitude_mm")
        scale = _finite_real(scale_mm, name="scale_mm")
        if magnitude < 0.0:
            raise ParameterContractError("magnitude_mm must be non-negative")
        if scale <= 0.0:
            raise ParameterContractError("scale_mm must be positive")
        ratio = magnitude / scale
        if ratio > self.max_magnitude_ratio:
            raise ParameterContractError(
                f"magnitude ratio {ratio:.17g} exceeds formal maximum "
                f"{self.max_magnitude_ratio:.17g}"
            )
        if ratio == self.max_magnitude_ratio:
            unit = 1.0
        else:
            unit = math.asinh(ratio) / self.asinh_max
        if not 0.0 <= unit <= 1.0:
            raise ParameterContractError("magnitude transformed outside [0, 1]")
        scaled = self._snap_exact_boundary(unit * self.bin_count)
        if scaled == self.bin_count:
            code = self.bin_count - 1
            local = 1.0
        else:
            code = math.floor(scaled)
            local = scaled - code
        if not 0 <= code < self.bin_count or not 0.0 <= local <= 1.0:
            raise ParameterContractError("magnitude could not be assigned canonically")
        residual = 2.0 * local - 1.0
        bounds = self.bin_for_code(code)
        encoded = EncodedMagnitude(
            code=code,
            unit_residual=residual,
            atanh_latent=self.residual_to_latent(residual),
            magnitude_ratio=ratio,
            bin=bounds,
        )
        self.assert_reencoding_consistency(encoded, scale_mm=scale)
        return encoded

    def _validate_code_residual(self, code: int, residual: float) -> tuple[int, float]:
        index = _integer(code, name="code")
        if not 0 <= index < self.bin_count:
            raise ParameterContractError(
                f"code {index} outside [0, {self.bin_count - 1}]"
            )
        value = _finite_real(residual, name="unit_residual")
        if not -1.0 <= value <= 1.0:
            raise ParameterContractError("unit_residual must lie in [-1, 1]")
        if index < self.bin_count - 1 and value == 1.0:
            raise ParameterContractError(
                "upper bin boundary belongs to the next code; representation is non-canonical"
            )
        return index, value

    def decode_magnitude(
        self,
        code: int,
        unit_residual: float,
        *,
        scale_mm: float,
    ) -> float:
        index, residual = self._validate_code_residual(code, unit_residual)
        scale = _finite_real(scale_mm, name="scale_mm")
        if scale <= 0.0:
            raise ParameterContractError("scale_mm must be positive")
        local = (residual + 1.0) * 0.5
        unit = (index + local) / self.bin_count
        ratio = self._unit_to_ratio(unit)
        if ratio > self.max_magnitude_ratio:
            raise ParameterContractError("decoded magnitude exceeds formal domain")
        return ratio * scale

    def assert_reencoding_consistency(
        self,
        encoded: EncodedMagnitude,
        *,
        scale_mm: float,
    ) -> None:
        decoded = self.decode_magnitude(
            encoded.code,
            encoded.unit_residual,
            scale_mm=scale_mm,
        )
        # Re-run the primitive encoder without recursively validating it.
        ratio = decoded / _finite_real(scale_mm, name="scale_mm")
        unit = 1.0 if ratio == self.max_magnitude_ratio else math.asinh(ratio) / self.asinh_max
        scaled = self._snap_exact_boundary(unit * self.bin_count)
        if scaled == self.bin_count:
            code = self.bin_count - 1
            residual = 1.0
        else:
            code = math.floor(scaled)
            residual = 2.0 * (scaled - code) - 1.0
        if code != encoded.code or not math.isclose(
            residual,
            encoded.unit_residual,
            rel_tol=0.0,
            abs_tol=2.0e-12,
        ):
            raise ParameterContractError(
                "ordered magnitude encode/decode/re-encode is not canonical: "
                f"before=({encoded.code}, {encoded.unit_residual!r}), "
                f"after=({code}, {residual!r})"
            )

    def validate_encoded_magnitude(
        self,
        encoded: EncodedMagnitude,
        *,
        scale_mm: float,
    ) -> None:
        """Validate every redundant field in an encoded formal artifact."""

        if not isinstance(encoded, EncodedMagnitude):
            raise ParameterContractError("encoded magnitude has the wrong type")
        index, residual = self._validate_code_residual(
            encoded.code,
            encoded.unit_residual,
        )
        if encoded.bin != self.bin_for_code(index):
            raise ParameterContractError("encoded magnitude bin metadata differs from its code")
        expected_latent = self.residual_to_latent(residual)
        if not math.isclose(
            _finite_real(encoded.atanh_latent, name="atanh_latent"),
            expected_latent,
            rel_tol=0.0,
            abs_tol=2.0e-15,
        ):
            raise ParameterContractError("encoded magnitude latent differs from its residual")
        stored_ratio = _finite_real(encoded.magnitude_ratio, name="magnitude_ratio")
        if not 0.0 <= stored_ratio <= self.max_magnitude_ratio:
            raise ParameterContractError("encoded magnitude ratio lies outside the formal domain")
        scale = _finite_real(scale_mm, name="scale_mm")
        if scale <= 0.0:
            raise ParameterContractError("scale_mm must be positive")
        decoded_ratio = self.decode_magnitude(index, residual, scale_mm=scale) / scale
        if not math.isclose(
            stored_ratio,
            decoded_ratio,
            rel_tol=2.0e-14,
            abs_tol=2.0e-15,
        ):
            raise ParameterContractError("encoded magnitude ratio differs from code/residual")
        self.assert_reencoding_consistency(encoded, scale_mm=scale)

    @staticmethod
    def _coerce_distances(
        distances_mm: float | Sequence[float] | None,
    ) -> tuple[float, ...]:
        if distances_mm is None:
            return ()
        if isinstance(distances_mm, Sequence) and not isinstance(distances_mm, (str, bytes)):
            return tuple(
                _finite_real(value, name=f"distances_mm[{index}]")
                for index, value in enumerate(distances_mm)
            )
        return (_finite_real(distances_mm, name="distances_mm"),)

    def encode_gt(
        self,
        distances_mm: float | Sequence[float] | None,
        *,
        scale_mm: float,
        extent_type: str | ExtentKind,
        direction: Direction | str | int | None = None,
    ) -> EncodedExtentParameters:
        """Encode typed GT distances into ordered codes and bounded residuals.

        One-sided input is one signed distance.  Symmetric input is one
        strictly positive magnitude.  Two-sided input is ``(plus, minus)`` as
        two strictly positive magnitudes.  Extents without a distance require
        ``None`` or an empty sequence.
        """

        scale = _finite_real(scale_mm, name="scale_mm")
        if scale <= 0.0:
            raise ParameterContractError("scale_mm must be positive")
        rule = extent_rule(extent_type)
        distances = self._coerce_distances(distances_mm)
        if len(distances) != rule.magnitude_count:
            raise ParameterContractError(
                f"{rule.kind.value} requires {rule.magnitude_count} distance value(s), "
                f"got {len(distances)}"
            )

        if rule.kind is ExtentKind.ONE_SIDE:
            value = distances[0]
            if value == 0.0:
                raise ParameterContractError("one-sided extrusion distance must be non-zero")
            inferred = Direction.PLUS if value > 0.0 else Direction.MINUS
            magnitudes = (abs(value),)
        elif rule.kind is ExtentKind.SYMMETRIC:
            if distances[0] <= 0.0:
                raise ParameterContractError("symmetric extent magnitude must be positive")
            inferred = Direction.BOTH
            magnitudes = distances
        elif rule.kind is ExtentKind.TWO_SIDES:
            if any(value <= 0.0 for value in distances):
                raise ParameterContractError("two-sided extent magnitudes must be positive")
            inferred = Direction.BOTH
            magnitudes = distances
        else:
            inferred = Direction.NOT_APPLICABLE
            magnitudes = ()

        chosen = inferred if direction is None else Direction.parse(direction)
        if chosen != inferred or chosen not in rule.allowed_directions:
            raise ParameterContractError(
                f"direction {chosen.label} is incompatible with {rule.kind.value}; "
                f"expected {inferred.label}"
            )
        return EncodedExtentParameters(
            extent=rule.kind,
            direction=chosen,
            magnitudes=tuple(
                self.encode_magnitude(value, scale_mm=scale) for value in magnitudes
            ),
        )

    def decode_extent(
        self,
        encoded: EncodedExtentParameters,
        *,
        scale_mm: float,
    ) -> tuple[float, ...]:
        rule = extent_rule(encoded.extent)
        if encoded.direction not in rule.allowed_directions:
            raise ParameterContractError(
                f"direction {encoded.direction.label} is incompatible with {encoded.extent.value}"
            )
        if len(encoded.magnitudes) != rule.magnitude_count:
            raise ParameterContractError("encoded extent has the wrong magnitude count")
        for item in encoded.magnitudes:
            self.validate_encoded_magnitude(item, scale_mm=scale_mm)
        values = tuple(
            self.decode_magnitude(
                item.code,
                item.unit_residual,
                scale_mm=scale_mm,
            )
            for item in encoded.magnitudes
        )
        if encoded.direction is Direction.MINUS:
            return tuple(-value for value in values)
        return values

    @staticmethod
    def _validate_torch_batch(
        codes: torch.Tensor,
        values: torch.Tensor,
        scales_mm: torch.Tensor,
        directions: torch.Tensor,
    ) -> None:
        if not all(isinstance(value, torch.Tensor) for value in (codes, values, scales_mm, directions)):
            raise ParameterContractError("torch batch inputs must all be tensors")
        if not (codes.shape == values.shape == scales_mm.shape == directions.shape):
            raise ParameterContractError("torch batch inputs must have identical shapes")
        if not (codes.device == values.device == scales_mm.device == directions.device):
            raise ParameterContractError("torch batch inputs must use one device")
        if codes.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            raise ParameterContractError("codes must use an integer tensor dtype")
        if directions.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            raise ParameterContractError("directions must use an integer tensor dtype")
        if values.dtype not in {torch.float32, torch.float64}:
            raise ParameterContractError("residual/latent values must be float32 or float64")
        if scales_mm.dtype not in {torch.float32, torch.float64}:
            raise ParameterContractError("scales_mm must be float32 or float64")
        if not torch.isfinite(values).all().item() or not torch.isfinite(scales_mm).all().item():
            raise ParameterContractError("torch batch contains non-finite values")
        if not scales_mm.gt(0).all().item():
            raise ParameterContractError("all torch scales must be positive")

    def latent_to_residual_torch(self, latent: torch.Tensor) -> torch.Tensor:
        if not isinstance(latent, torch.Tensor) or latent.dtype not in {
            torch.float32,
            torch.float64,
        }:
            raise ParameterContractError("latent must be a float32 or float64 tensor")
        if not torch.isfinite(latent).all().item():
            raise ParameterContractError("latent tensor contains non-finite values")
        maximum = torch.as_tensor(
            self.maximum_latent,
            dtype=latent.dtype,
            device=latent.device,
        )
        if latent.abs().gt(maximum).any().item():
            raise ParameterContractError("latent tensor exceeds the formal atanh domain")
        contraction = torch.as_tensor(
            self.latent_contraction,
            dtype=latent.dtype,
            device=latent.device,
        )
        residual = torch.tanh(latent) / contraction
        residual = torch.where(latent.eq(maximum), torch.ones_like(residual), residual)
        residual = torch.where(latent.eq(-maximum), -torch.ones_like(residual), residual)
        if residual.abs().gt(1.0).any().item():
            raise ParameterContractError("latent tensor decoded outside [-1, 1]")
        return residual

    def decode_torch(
        self,
        codes: torch.Tensor,
        unit_residuals: torch.Tensor,
        scales_mm: torch.Tensor,
        directions: torch.Tensor,
    ) -> torch.Tensor:
        """Batch-decode canonical residuals to typed signed millimetres."""

        self._validate_torch_batch(codes, unit_residuals, scales_mm, directions)
        code_long = codes.long()
        direction_long = directions.long()
        if code_long.lt(0).any().item() or code_long.ge(self.bin_count).any().item():
            raise ParameterContractError("torch code lies outside the formal codebook")
        if unit_residuals.lt(-1.0).any().item() or unit_residuals.gt(1.0).any().item():
            raise ParameterContractError("torch residual lies outside [-1, 1]")
        non_final_upper = code_long.lt(self.bin_count - 1) & unit_residuals.eq(1.0)
        if non_final_upper.any().item():
            raise ParameterContractError("torch batch contains a non-canonical upper boundary")
        valid_directions = (
            direction_long.eq(int(Direction.PLUS))
            | direction_long.eq(int(Direction.MINUS))
            | direction_long.eq(int(Direction.BOTH))
        )
        if not valid_directions.all().item():
            raise ParameterContractError("distance batch contains N/A or unknown direction")
        local = (unit_residuals + 1.0) * 0.5
        unit = (code_long.to(unit_residuals.dtype) + local) / float(self.bin_count)
        asinh_max = torch.as_tensor(
            self.asinh_max,
            dtype=unit_residuals.dtype,
            device=unit_residuals.device,
        )
        magnitudes = torch.sinh(unit * asinh_max) * scales_mm.to(unit_residuals.dtype)
        signs = torch.where(
            direction_long.eq(int(Direction.MINUS)),
            -torch.ones_like(magnitudes),
            torch.ones_like(magnitudes),
        )
        return magnitudes * signs

    def decode_latent_torch(
        self,
        codes: torch.Tensor,
        atanh_latents: torch.Tensor,
        scales_mm: torch.Tensor,
        directions: torch.Tensor,
    ) -> torch.Tensor:
        """Batch-decode finite atanh coordinates without clipping them."""

        residuals = self.latent_to_residual_torch(atanh_latents)
        return self.decode_torch(codes, residuals, scales_mm, directions)


__all__ = [
    "CURRENT_EXECUTOR_EXTENT_TYPES",
    "CURRENT_EXECUTOR_OPERATIONS",
    "CURRENT_EXECUTOR_SCHEMA",
    "Direction",
    "EncodedExtentParameters",
    "EncodedMagnitude",
    "ExtentKind",
    "ExtentRule",
    "ORDERED_MAGNITUDE_FSQ_SCHEMA",
    "OrderedMagnitudeBin",
    "OrderedMagnitudeFSQ",
    "PARAMETER_EXECUTION_CONTRACT_SCHEMA",
    "ParameterExecutionContract",
    "ParameterContractError",
    "extent_rule",
]
