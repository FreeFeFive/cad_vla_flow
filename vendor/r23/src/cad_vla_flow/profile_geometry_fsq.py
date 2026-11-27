"""Formal coarse-to-fine quantization for canonical Profile geometry.

The five public scalar slots are, in order, the shared-vertex ``u`` and
``v`` coordinates, a typed auxiliary ``u`` and ``v`` coordinate, and a
positive radius.  A categorical code selects an interval of an analytic
``asinh`` compander; a continuous residual retains the exact within-cell
position.  Consequently the code is coarse geometry, not a lossy replacement
for the continuous target.

This module deliberately owns no configuration defaults.  Every serialized
contract must name its schema, slot kinds, bin count, physical domain, and
finite-atanh contraction explicitly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral
from typing import Any, NamedTuple

import torch


PROFILE_GEOMETRY_FSQ_SCHEMA = "cad_vla_flow.profile_geometry_fsq.v1"
SIGNED_SLOT_KIND = "signed"
POSITIVE_SLOT_KIND = "positive"
PROFILE_GEOMETRY_SLOT_KINDS = (
    SIGNED_SLOT_KIND,
    SIGNED_SLOT_KIND,
    SIGNED_SLOT_KIND,
    SIGNED_SLOT_KIND,
    POSITIVE_SLOT_KIND,
)
PROFILE_GEOMETRY_SLOT_COUNT = len(PROFILE_GEOMETRY_SLOT_KINDS)

_FLOAT_DTYPES = frozenset((torch.float32, torch.float64))
_INTEGER_DTYPES = frozenset(
    (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    )
)


class ProfileGeometryFSQError(ValueError):
    """Raised when a Profile geometry FSQ contract is not exact and valid."""


class ProfileGeometryFSQEncoding(NamedTuple):
    """Complete differentiable targets emitted by :meth:`encode_torch`."""

    codes: torch.Tensor
    residual_unit: torch.Tensor
    residual_latent: torch.Tensor
    interval_features: torch.Tensor


def _finite_real(value: object, *, name: str) -> float:
    if isinstance(value, bool):
        raise ProfileGeometryFSQError(f"{name} must not be boolean")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ProfileGeometryFSQError(
            f"{name} must be a finite real number"
        ) from exc
    if not math.isfinite(result):
        raise ProfileGeometryFSQError(f"{name} must be finite")
    return result


def _strict_integer(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ProfileGeometryFSQError(f"{name} must be an integer")
    return int(value)


def _slot_kind_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ProfileGeometryFSQError("slot_kinds must be an explicit list")
    result = tuple(value)
    if not all(isinstance(item, str) for item in result):
        raise ProfileGeometryFSQError("slot_kinds entries must be strings")
    if result != PROFILE_GEOMETRY_SLOT_KINDS:
        raise ProfileGeometryFSQError(
            "slot_kinds must be exactly "
            f"{PROFILE_GEOMETRY_SLOT_KINDS!r}, got {result!r}"
        )
    return result


@dataclass(frozen=True, init=False)
class ProfileGeometryFSQ:
    """Five-slot analytic Profile geometry FSQ with an explicit contract.

    Signed slots map ``[-maximum, maximum]`` monotonically to ``[0, 1]``::

        unit = 0.5 * (asinh(value) / asinh(maximum) + 1)

    The positive radius maps ``[0, maximum]`` to ``[0, 1]`` without the
    signed offset.  Both then use ``bin_count`` equal-width cells in companded
    space.  A non-final cell's upper endpoint belongs canonically to the next
    code and is therefore represented there with residual ``-1``.
    """

    schema: str
    slot_kinds: tuple[str, ...]
    bin_count: int
    max_normalized_magnitude: float
    latent_contraction: float

    def __init__(
        self,
        *,
        schema: str,
        slot_kinds: Sequence[str],
        bin_count: int,
        max_normalized_magnitude: float,
        latent_contraction: float,
    ) -> None:
        if not isinstance(schema, str) or schema != PROFILE_GEOMETRY_FSQ_SCHEMA:
            raise ProfileGeometryFSQError(
                f"schema must be {PROFILE_GEOMETRY_FSQ_SCHEMA!r}, got {schema!r}"
            )
        kinds = _slot_kind_tuple(slot_kinds)
        count = _strict_integer(bin_count, name="bin_count")
        if count < 2:
            raise ProfileGeometryFSQError("bin_count must be at least 2")
        maximum = _finite_real(
            max_normalized_magnitude,
            name="max_normalized_magnitude",
        )
        if maximum <= 0.0:
            raise ProfileGeometryFSQError(
                "max_normalized_magnitude must be positive"
            )
        contraction = _finite_real(
            latent_contraction,
            name="latent_contraction",
        )
        if not 0.0 < contraction < 1.0:
            raise ProfileGeometryFSQError(
                "latent_contraction must lie strictly between 0 and 1"
            )
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "slot_kinds", kinds)
        object.__setattr__(self, "bin_count", count)
        object.__setattr__(self, "max_normalized_magnitude", maximum)
        object.__setattr__(self, "latent_contraction", contraction)

    @property
    def mask_token(self) -> int:
        """Absorbing categorical token, deliberately outside physical codes."""

        return self.bin_count

    @property
    def asinh_max(self) -> float:
        return math.asinh(self.max_normalized_magnitude)

    @property
    def maximum_latent(self) -> float:
        return math.atanh(self.latent_contraction)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "slot_kinds": list(self.slot_kinds),
            "bin_count": self.bin_count,
            "max_normalized_magnitude": self.max_normalized_magnitude,
            "latent_contraction": self.latent_contraction,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProfileGeometryFSQ":
        if not isinstance(payload, Mapping):
            raise ProfileGeometryFSQError(
                "Profile geometry FSQ config must be a mapping"
            )
        expected = {
            "schema",
            "slot_kinds",
            "bin_count",
            "max_normalized_magnitude",
            "latent_contraction",
        }
        supplied = set(payload)
        missing = expected - supplied
        extra = supplied - expected
        if missing or extra:
            raise ProfileGeometryFSQError(
                "Profile geometry FSQ config keys differ: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        return cls(
            schema=payload["schema"],
            slot_kinds=payload["slot_kinds"],
            bin_count=payload["bin_count"],
            max_normalized_magnitude=payload["max_normalized_magnitude"],
            latent_contraction=payload["latent_contraction"],
        )

    @property
    def contract_sha256(self) -> str:
        encoded = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _validate_slot_kinds(self, slot_kinds: Sequence[str]) -> None:
        supplied = _slot_kind_tuple(slot_kinds)
        if supplied != self.slot_kinds:
            # The constructor currently requires the same public v1 tuple,
            # but keep this explicit comparison for future schema versions.
            raise ProfileGeometryFSQError(
                "runtime slot_kinds differ from the configured contract"
            )

    @staticmethod
    def _validate_active_mask(
        active_mask: torch.Tensor,
        *,
        shape: torch.Size,
        device: torch.device,
    ) -> None:
        if not isinstance(active_mask, torch.Tensor):
            raise ProfileGeometryFSQError("active_mask must be a torch.Tensor")
        if active_mask.dtype != torch.bool:
            raise ProfileGeometryFSQError("active_mask must have bool dtype")
        if active_mask.shape != shape:
            raise ProfileGeometryFSQError(
                "active_mask shape must exactly match the scalar tensor"
            )
        if active_mask.device != device:
            raise ProfileGeometryFSQError(
                "active_mask and scalar tensor must use one device"
            )

    @staticmethod
    def _validate_slot_shape(value: torch.Tensor, *, name: str) -> None:
        if value.ndim < 1 or value.shape[-1] != PROFILE_GEOMETRY_SLOT_COUNT:
            raise ProfileGeometryFSQError(
                f"{name} must end in the five canonical Profile slots"
            )

    def _kind_mask(self, reference: torch.Tensor) -> torch.Tensor:
        prefix = (1,) * (reference.ndim - 1)
        return torch.tensor(
            [kind == SIGNED_SLOT_KIND for kind in self.slot_kinds],
            dtype=torch.bool,
            device=reference.device,
        ).view(*prefix, PROFILE_GEOMETRY_SLOT_COUNT)

    def _validate_values(
        self,
        values: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> None:
        if not isinstance(values, torch.Tensor) or values.dtype not in _FLOAT_DTYPES:
            raise ProfileGeometryFSQError(
                "values must be a float32 or float64 torch.Tensor"
            )
        self._validate_slot_shape(values, name="values")
        self._validate_active_mask(
            active_mask,
            shape=values.shape,
            device=values.device,
        )
        if not torch.isfinite(values).all().item():
            raise ProfileGeometryFSQError("values contain a non-finite scalar")
        if values[~active_mask].ne(0).any().item():
            raise ProfileGeometryFSQError(
                "inactive Profile geometry values must be exact zero padding"
            )
        signed = self._kind_mask(values)
        positive = ~signed
        maximum = torch.as_tensor(
            self.max_normalized_magnitude,
            dtype=values.dtype,
            device=values.device,
        )
        signed_active = active_mask & signed
        positive_active = active_mask & positive
        if values[signed_active].abs().gt(maximum).any().item():
            raise ProfileGeometryFSQError(
                "signed Profile coordinate exceeds the formal normalized domain"
            )
        if (
            values[positive_active].lt(0).any().item()
            or values[positive_active].gt(maximum).any().item()
        ):
            raise ProfileGeometryFSQError(
                "positive Profile radius lies outside the formal normalized domain"
            )

    def _validate_codes(
        self,
        codes: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> None:
        if not isinstance(codes, torch.Tensor) or codes.dtype not in _INTEGER_DTYPES:
            raise ProfileGeometryFSQError("codes must use an integer tensor dtype")
        self._validate_slot_shape(codes, name="codes")
        self._validate_active_mask(
            active_mask,
            shape=codes.shape,
            device=codes.device,
        )
        code_long = codes.long()
        if (
            code_long[active_mask].lt(0).any().item()
            or code_long[active_mask].ge(self.bin_count).any().item()
        ):
            raise ProfileGeometryFSQError(
                "active code lies outside the physical Profile FSQ codebook"
            )
        if code_long[~active_mask].ne(0).any().item():
            raise ProfileGeometryFSQError(
                "inactive Profile FSQ codes must be canonical zero padding"
            )

    def _values_to_unit(self, values: torch.Tensor) -> torch.Tensor:
        signed = self._kind_mask(values)
        maximum = torch.as_tensor(
            self.max_normalized_magnitude,
            dtype=values.dtype,
            device=values.device,
        )
        asinh_max = torch.as_tensor(
            self.asinh_max,
            dtype=values.dtype,
            device=values.device,
        )
        transformed = torch.asinh(values) / asinh_max
        unit = torch.where(signed, 0.5 * (transformed + 1.0), transformed)
        # Preserve the exact closed-domain endpoints even when the transcendental
        # round trip is one ulp away from its mathematical value.
        unit = torch.where(signed & values.eq(-maximum), torch.zeros_like(unit), unit)
        unit = torch.where(values.eq(maximum), torch.ones_like(unit), unit)
        unit = torch.where((~signed) & values.eq(0), torch.zeros_like(unit), unit)
        return unit

    def _unit_to_values(self, unit: torch.Tensor) -> torch.Tensor:
        signed = self._kind_mask(unit)
        asinh_max = torch.as_tensor(
            self.asinh_max,
            dtype=unit.dtype,
            device=unit.device,
        )
        maximum = torch.as_tensor(
            self.max_normalized_magnitude,
            dtype=unit.dtype,
            device=unit.device,
        )
        argument = torch.where(signed, 2.0 * unit - 1.0, unit) * asinh_max
        values = torch.sinh(argument)
        values = torch.where(signed & unit.eq(0), -maximum, values)
        values = torch.where(unit.eq(1), maximum, values)
        values = torch.where((~signed) & unit.eq(0), torch.zeros_like(values), values)
        values = torch.where(signed & unit.eq(0.5), torch.zeros_like(values), values)
        return values

    @staticmethod
    def _snap_boundaries(scaled_unit: torch.Tensor) -> torch.Tensor:
        nearest = torch.round(scaled_unit)
        epsilon = torch.as_tensor(
            8.0 * torch.finfo(scaled_unit.dtype).eps,
            dtype=scaled_unit.dtype,
            device=scaled_unit.device,
        )
        tolerance = epsilon * scaled_unit.abs().clamp_min(1.0)
        return torch.where(
            (scaled_unit - nearest).abs().le(tolerance),
            nearest,
            scaled_unit,
        )

    def residual_to_latent_torch(
        self,
        residual_unit: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not isinstance(residual_unit, torch.Tensor)
            or residual_unit.dtype not in _FLOAT_DTYPES
        ):
            raise ProfileGeometryFSQError(
                "residual_unit must be a float32 or float64 tensor"
            )
        self._validate_slot_shape(residual_unit, name="residual_unit")
        self._validate_active_mask(
            active_mask,
            shape=residual_unit.shape,
            device=residual_unit.device,
        )
        if not torch.isfinite(residual_unit).all().item():
            raise ProfileGeometryFSQError("residual_unit contains non-finite values")
        if residual_unit[~active_mask].ne(0).any().item():
            raise ProfileGeometryFSQError(
                "inactive residual_unit values must be exact zero padding"
            )
        if residual_unit[active_mask].abs().gt(1.0).any().item():
            raise ProfileGeometryFSQError("residual_unit lies outside [-1, 1]")
        contraction = torch.as_tensor(
            self.latent_contraction,
            dtype=residual_unit.dtype,
            device=residual_unit.device,
        )
        latent = torch.atanh(contraction * residual_unit)
        latent = latent * active_mask.to(latent.dtype)
        if not torch.isfinite(latent).all().item():
            raise ProfileGeometryFSQError("residual-to-latent transform became non-finite")
        return latent

    def latent_to_residual_torch(
        self,
        residual_latent: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not isinstance(residual_latent, torch.Tensor)
            or residual_latent.dtype not in _FLOAT_DTYPES
        ):
            raise ProfileGeometryFSQError(
                "residual_latent must be a float32 or float64 tensor"
            )
        self._validate_slot_shape(residual_latent, name="residual_latent")
        self._validate_active_mask(
            active_mask,
            shape=residual_latent.shape,
            device=residual_latent.device,
        )
        if not torch.isfinite(residual_latent).all().item():
            raise ProfileGeometryFSQError("residual_latent contains non-finite values")
        if residual_latent[~active_mask].ne(0).any().item():
            raise ProfileGeometryFSQError(
                "inactive residual_latent values must be exact zero padding"
            )
        maximum = torch.as_tensor(
            self.maximum_latent,
            dtype=residual_latent.dtype,
            device=residual_latent.device,
        )
        if residual_latent[active_mask].abs().gt(maximum).any().item():
            raise ProfileGeometryFSQError(
                "residual_latent lies outside the formal finite atanh domain"
            )
        contraction = torch.as_tensor(
            self.latent_contraction,
            dtype=residual_latent.dtype,
            device=residual_latent.device,
        )
        residual = torch.tanh(residual_latent) / contraction
        residual = torch.where(
            residual_latent.eq(maximum),
            torch.ones_like(residual),
            residual,
        )
        residual = torch.where(
            residual_latent.eq(-maximum),
            -torch.ones_like(residual),
            residual,
        )
        residual = residual * active_mask.to(residual.dtype)
        if residual[active_mask].abs().gt(1.0).any().item():
            raise ProfileGeometryFSQError(
                "residual_latent decoded outside [-1, 1]"
            )
        return residual

    def encode_torch(
        self,
        values: torch.Tensor,
        slot_kinds: Sequence[str],
        active_mask: torch.Tensor,
    ) -> ProfileGeometryFSQEncoding:
        """Encode physical normalized scalars without discarding cell position."""

        self._validate_slot_kinds(slot_kinds)
        self._validate_values(values, active_mask)
        unit = self._values_to_unit(values)
        if (
            unit[active_mask].lt(0).any().item()
            or unit[active_mask].gt(1).any().item()
        ):
            raise ProfileGeometryFSQError(
                "asinh compander mapped an active value outside [0, 1]"
            )
        scaled = self._snap_boundaries(unit * float(self.bin_count))
        final_endpoint = scaled.eq(float(self.bin_count))
        code = torch.floor(scaled).long()
        code = torch.where(final_endpoint, self.bin_count - 1, code)
        local = scaled - code.to(scaled.dtype)
        local = torch.where(final_endpoint, torch.ones_like(local), local)
        if (
            code[active_mask].lt(0).any().item()
            or code[active_mask].ge(self.bin_count).any().item()
            or local[active_mask].lt(0).any().item()
            or local[active_mask].gt(1).any().item()
        ):
            raise ProfileGeometryFSQError(
                "active Profile geometry value could not be assigned canonically"
            )
        residual = (2.0 * local - 1.0) * active_mask.to(values.dtype)
        code = code * active_mask.long()
        latent = self.residual_to_latent_torch(residual, active_mask)
        intervals = self._interval_features_torch(
            code,
            active_mask,
            dtype=values.dtype,
        )
        # Fail closed if floating arithmetic has somehow produced a
        # non-canonical pair.  This also documents that code+residual, not the
        # bin center, is the complete target.
        reconstructed = self.decode_torch(
            code,
            residual,
            slot_kinds,
            active_mask,
        )
        tolerance = 64.0 * torch.finfo(values.dtype).eps
        scale = values.abs().clamp_min(1.0)
        if (
            (reconstructed[active_mask] - values[active_mask]).abs()
            .gt(tolerance * scale[active_mask])
            .any()
            .item()
        ):
            raise ProfileGeometryFSQError(
                "code plus within-cell residual did not reconstruct its input"
            )
        return ProfileGeometryFSQEncoding(
            codes=code,
            residual_unit=residual,
            residual_latent=latent,
            interval_features=intervals,
        )

    def _validate_decode_inputs(
        self,
        codes: torch.Tensor,
        residual_unit: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> None:
        self._validate_codes(codes, active_mask)
        if (
            not isinstance(residual_unit, torch.Tensor)
            or residual_unit.dtype not in _FLOAT_DTYPES
        ):
            raise ProfileGeometryFSQError(
                "residual_unit must be a float32 or float64 tensor"
            )
        if residual_unit.shape != codes.shape:
            raise ProfileGeometryFSQError(
                "codes and residual_unit must have identical shapes"
            )
        if residual_unit.device != codes.device:
            raise ProfileGeometryFSQError(
                "codes and residual_unit must use one device"
            )
        if not torch.isfinite(residual_unit).all().item():
            raise ProfileGeometryFSQError("residual_unit contains non-finite values")
        if residual_unit[~active_mask].ne(0).any().item():
            raise ProfileGeometryFSQError(
                "inactive residual_unit values must be exact zero padding"
            )
        if residual_unit[active_mask].abs().gt(1.0).any().item():
            raise ProfileGeometryFSQError("residual_unit lies outside [-1, 1]")
        nonfinal_upper = (
            active_mask
            & codes.long().lt(self.bin_count - 1)
            & residual_unit.eq(1.0)
        )
        if nonfinal_upper.any().item():
            raise ProfileGeometryFSQError(
                "a non-final upper boundary belongs to the next code"
            )

    def decode_torch(
        self,
        codes: torch.Tensor,
        residual_unit: torch.Tensor,
        slot_kinds: Sequence[str],
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Decode a canonical code/residual pair to normalized coordinates."""

        self._validate_slot_kinds(slot_kinds)
        self._validate_decode_inputs(codes, residual_unit, active_mask)
        local = (residual_unit + 1.0) * 0.5
        unit = (
            codes.to(residual_unit.dtype) + local
        ) / float(self.bin_count)
        values = self._unit_to_values(unit)
        values = values * active_mask.to(values.dtype)
        if not torch.isfinite(values).all().item():
            raise ProfileGeometryFSQError("Profile FSQ decode became non-finite")
        self._validate_values(values, active_mask)
        return values

    def decode_latent_torch(
        self,
        codes: torch.Tensor,
        residual_latent: torch.Tensor,
        slot_kinds: Sequence[str],
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.latent_to_residual_torch(
            residual_latent,
            active_mask,
        )
        return self.decode_torch(codes, residual, slot_kinds, active_mask)

    def _interval_features_torch(
        self,
        codes: torch.Tensor,
        active_mask: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if dtype not in _FLOAT_DTYPES:
            raise ProfileGeometryFSQError(
                "interval feature dtype must be float32 or float64"
            )
        self._validate_codes(codes, active_mask)
        code = codes.to(dtype)
        lower = code / float(self.bin_count)
        center = (code + 0.5) / float(self.bin_count)
        upper = (code + 1.0) / float(self.bin_count)
        units = torch.stack((lower, center, upper), dim=-1)
        # _unit_to_values expects the canonical slot dimension last.  Move the
        # interval axis in front temporarily, then restore [..., slot, 3].
        values = self._unit_to_values(units.movedim(-1, -2)).movedim(-2, -1)
        return values * active_mask.unsqueeze(-1).to(dtype)

    def interval_features_torch(
        self,
        codes: torch.Tensor,
        slot_kinds: Sequence[str],
        active_mask: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return physical ``[lower, center, upper]`` for every active cell."""

        self._validate_slot_kinds(slot_kinds)
        return self._interval_features_torch(codes, active_mask, dtype=dtype)


__all__ = [
    "POSITIVE_SLOT_KIND",
    "PROFILE_GEOMETRY_FSQ_SCHEMA",
    "PROFILE_GEOMETRY_SLOT_COUNT",
    "PROFILE_GEOMETRY_SLOT_KINDS",
    "SIGNED_SLOT_KIND",
    "ProfileGeometryFSQ",
    "ProfileGeometryFSQEncoding",
    "ProfileGeometryFSQError",
]
