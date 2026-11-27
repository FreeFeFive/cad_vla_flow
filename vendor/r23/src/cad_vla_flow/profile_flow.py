"""Typed hierarchical flow matching for executable CAD sketch profiles.

The public tensor contract is the one emitted by
``ProfileSchema.tensorize``.  Discrete absorbing-state CTMC variables first
describe profile/loop/curve topology.  A second absorbing CTMC selects a coarse
FSQ cell for each active canonical geometry scalar, then a bounded continuous
vector field predicts the exact within-cell residual.  The hierarchy is
therefore ``topology -> coarse geometry code -> bounded residual``.  The CAD
program is decoded only from the code plus residual pair; neither branch may
bypass the other.  No topology metadata is encoded as a floating-point prefix
and no over-capacity sample is truncated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from cad_vla_flow.profile_geometry_fsq import (
    PROFILE_GEOMETRY_SLOT_COUNT,
    PROFILE_GEOMETRY_SLOT_KINDS,
    ProfileGeometryFSQ,
)
from cad_vla_flow.profile_fsq_training import (
    factorized_topk_codes,
    geometry_code_training_losses,
)
from cad_vla_flow.recall_set_training import (
    branch_diversity_loss,
    branch_endpoint_errors,
    normalised_soft_best_of_k,
)


# Must match profile_schema.CURVE_GEOMETRY_FIELDS.  Kept local so this neural
# module remains importable without pulling CAD conversion dependencies.
CURVE_GEOMETRY_DIM = 9
LINE, CIRCLE, ARC, NURBS = 0, 1, 2, 3
CURVE_TYPE_NAME_TO_ID = {
    "Line3D": LINE,
    "Circle3D": CIRCLE,
    "Arc3D": ARC,
    "NurbsCurve3D": NURBS,
}
DEFAULT_PROFILE_CURVE_TYPES = ("Line3D", "Circle3D", "Arc3D")


def _masked_cross_entropy_or_zero(
    logits: torch.Tensor,
    target: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    """Return masked cross entropy or an exact graph-connected zero.

    Discrete legality masks may set forbidden classes to ``-inf``.  The empty
    supervision branch must consequently avoid reductions over the complete
    logits tensor: ``logits.sum() * 0`` is NaN whenever one forbidden class is
    present.  Summing the empty active slice preserves a zero-gradient graph
    connection without inspecting those values.
    """

    if active.any():
        return F.cross_entropy(logits[active].float(), target[active].long())
    return logits[active].sum()


def _normalize_curve_type_whitelist(values: object) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("allowed_curve_types must be a non-empty list of curve type names")
    names = tuple(str(value) for value in values)
    if len(set(names)) != len(names):
        raise ValueError("allowed_curve_types cannot contain duplicates")
    unknown = sorted(set(names) - set(CURVE_TYPE_NAME_TO_ID))
    if unknown:
        raise ValueError(f"unknown allowed_curve_types: {unknown}")
    # Head class indices always follow the canonical global type IDs, not YAML
    # list order.  The smoke contract is therefore exactly
    # Line=0, Circle=1, Arc=2; enabling NURBS appends class 3.
    return tuple(sorted(names, key=CURVE_TYPE_NAME_TO_ID.__getitem__))


def _time_embedding(tau: torch.Tensor, dim: int, maximum_period: int = 10_000) -> torch.Tensor:
    half = dim // 2
    frequency = torch.exp(
        -math.log(maximum_period)
        * torch.arange(half, device=tau.device, dtype=torch.float32)
        / max(half, 1)
    )
    angle = tau.float().unsqueeze(-1) * frequency.unsqueeze(0)
    result = torch.cat((torch.cos(angle), torch.sin(angle)), dim=-1)
    return F.pad(result, (0, dim - result.shape[-1]))


@dataclass(frozen=True)
class ProfileFlowCapacity:
    max_profiles: int
    max_loops_per_profile: int
    max_curves_per_loop: int
    max_nurbs_control_points: int
    max_nurbs_knots: int
    max_nurbs_degree: int = 8
    curve_geometry_dim: int = CURVE_GEOMETRY_DIM
    curve_type_count: int = 4
    loop_role_count: int = 2
    minimum_profiles: int = 1
    outer_loop_role: int = 0

    def __post_init__(self) -> None:
        for name in (
            "max_profiles",
            "max_loops_per_profile",
            "max_curves_per_loop",
            "max_nurbs_control_points",
            "max_nurbs_knots",
            "max_nurbs_degree",
            "curve_geometry_dim",
            "curve_type_count",
            "loop_role_count",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.curve_geometry_dim != CURVE_GEOMETRY_DIM:
            raise ValueError(f"curve_geometry_dim must be {CURVE_GEOMETRY_DIM}")
        if self.curve_type_count != 4:
            raise ValueError("typed profile flow currently requires Line/Circle/Arc/NURBS")
        if self.loop_role_count != 2 or self.outer_loop_role != 0:
            raise ValueError("typed profile flow requires loop roles outer=0 and inner=1")
        if not 0 <= self.minimum_profiles <= self.max_profiles:
            raise ValueError("minimum_profiles is outside profile capacity")
        if not 0 <= self.outer_loop_role < self.loop_role_count:
            raise ValueError("outer_loop_role is outside loop_role_count")
        if self.max_nurbs_control_points < 2:
            raise ValueError("NURBS capacity needs at least two control points")
        if self.max_nurbs_knots < 4:
            raise ValueError("NURBS capacity needs at least four knots")

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "ProfileFlowCapacity":
        aliases = {
            "max_loops": "max_loops_per_profile",
            "max_curves": "max_curves_per_loop",
            "max_control_points": "max_nurbs_control_points",
            "max_knots": "max_nurbs_knots",
        }
        normalized = {aliases.get(name, name): value for name, value in values.items()}
        unknown = sorted(set(normalized) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown profile capacity fields: {unknown}")
        return cls(**{name: int(value) for name, value in normalized.items()})

    @property
    def continuous_dim(self) -> int:
        return (
            2  # one shared start vertex per ordered curve; next vertex is its end
            + self.curve_geometry_dim
            + 2 * self.max_nurbs_control_points
            + self.max_nurbs_knots
            + self.max_nurbs_control_points
        )

    @property
    def vocab_sizes(self) -> dict[str, int]:
        return {
            "profile_count": self.max_profiles + 1,
            "loop_count": self.max_loops_per_profile + 1,
            "loop_role": self.loop_role_count,
            "curve_count": self.max_curves_per_loop + 1,
            "curve_type": self.curve_type_count,
            "curve_order": self.max_curves_per_loop,
            "curve_normal_sign": 2,
            "nurbs_degree": self.max_nurbs_degree + 1,
            "nurbs_rational": 2,
            "nurbs_periodic": 2,
            "nurbs_control_count": self.max_nurbs_control_points + 1,
            "nurbs_knot_count": self.max_nurbs_knots + 1,
        }

    @property
    def mask_tokens(self) -> dict[str, int]:
        return dict(self.vocab_sizes)

    @property
    def inner_loop_role(self) -> int:
        return 1


@dataclass(frozen=True)
class ProfileFlowConfig:
    capacity: ProfileFlowCapacity
    geometry_fsq: ProfileGeometryFSQ
    hidden_dim: int
    heads: int = 4
    dropout: float = 0.05
    delta_tokens: int = 4
    allowed_curve_types: tuple[str, ...] = DEFAULT_PROFILE_CURVE_TYPES

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "ProfileFlowConfig":
        capacity = values.get("capacity")
        if not isinstance(capacity, Mapping):
            raise ValueError("profile flow config requires a capacity mapping")
        known = {
            "capacity", "hidden_dim", "heads", "dropout", "delta_tokens",
            "allowed_curve_types", "geometry_fsq",
        }
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown profile flow config fields: {unknown}")
        geometry_fsq = values.get("geometry_fsq")
        if not isinstance(geometry_fsq, Mapping):
            raise ValueError(
                "profile flow config requires an explicit geometry_fsq mapping"
            )
        return cls(
            capacity=ProfileFlowCapacity.from_dict(capacity),
            geometry_fsq=ProfileGeometryFSQ.from_dict(geometry_fsq),
            hidden_dim=int(values["hidden_dim"]),
            heads=int(values.get("heads", 4)),
            dropout=float(values.get("dropout", 0.05)),
            delta_tokens=int(values.get("delta_tokens", 4)),
            allowed_curve_types=_normalize_curve_type_whitelist(
                values.get("allowed_curve_types", DEFAULT_PROFILE_CURVE_TYPES)
            ),
        )

    def build(self) -> "ProfileSketchFlow":
        return ProfileSketchFlow(
            self.capacity,
            geometry_fsq=self.geometry_fsq,
            hidden_dim=self.hidden_dim,
            heads=self.heads,
            dropout=self.dropout,
            delta_tokens=self.delta_tokens,
            allowed_curve_types=self.allowed_curve_types,
        )


@dataclass
class ProfileTopology:
    profile_count: torch.Tensor
    loop_count: torch.Tensor
    loop_role: torch.Tensor
    curve_count: torch.Tensor
    curve_type: torch.Tensor
    curve_order: torch.Tensor
    curve_normal_sign: torch.Tensor
    nurbs_degree: torch.Tensor
    nurbs_rational: torch.Tensor
    nurbs_periodic: torch.Tensor
    nurbs_control_count: torch.Tensor
    nurbs_knot_count: torch.Tensor

    def tensors(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_mapping(cls, values: Mapping[str, torch.Tensor]) -> "ProfileTopology":
        return cls(**{name: values[name] for name in cls.__dataclass_fields__})

    @property
    def batch_size(self) -> int:
        return int(self.profile_count.shape[0])

    def to(self, *args: object, **kwargs: object) -> "ProfileTopology":
        return ProfileTopology(**{
            name: value.to(*args, **kwargs) for name, value in self.tensors().items()
        })

    def valid_masks(self, capacity: ProfileFlowCapacity) -> dict[str, torch.Tensor]:
        device = self.profile_count.device
        profile = torch.arange(capacity.max_profiles, device=device)[None] < self.profile_count[:, None]
        loop = profile[:, :, None] & (
            torch.arange(capacity.max_loops_per_profile, device=device)[None, None]
            < self.loop_count[:, :, None]
        )
        curve = loop[:, :, :, None] & (
            torch.arange(capacity.max_curves_per_loop, device=device)[None, None, None]
            < self.curve_count[:, :, :, None]
        )
        nurbs = curve & self.curve_type.eq(NURBS)
        sign = curve & (self.curve_type.eq(CIRCLE) | self.curve_type.eq(ARC))
        control = nurbs[:, :, :, :, None] & (
            torch.arange(capacity.max_nurbs_control_points, device=device)[None, None, None, None]
            < self.nurbs_control_count[:, :, :, :, None]
        )
        knot = nurbs[:, :, :, :, None] & (
            torch.arange(capacity.max_nurbs_knots, device=device)[None, None, None, None]
            < self.nurbs_knot_count[:, :, :, :, None]
        )
        weight = control & self.nurbs_rational.bool()[:, :, :, :, None]
        geometry = curve_geometry_mask(self.curve_type, curve, capacity.curve_geometry_dim)
        return {
            "profile": profile,
            "loop": loop,
            "curve": curve,
            "sign": sign,
            "nurbs": nurbs,
            "curve_geometry": geometry,
            "nurbs_control": control,
            "nurbs_knot": knot,
            "nurbs_weight": weight,
        }

    def validate(self, capacity: ProfileFlowCapacity) -> None:
        p, l, c = (
            capacity.max_profiles,
            capacity.max_loops_per_profile,
            capacity.max_curves_per_loop,
        )
        plc = (self.batch_size, p, l, c)
        expected = {
            "profile_count": (self.batch_size,),
            "loop_count": (self.batch_size, p),
            "loop_role": (self.batch_size, p, l),
            "curve_count": (self.batch_size, p, l),
            "curve_type": plc,
            "curve_order": plc,
            "curve_normal_sign": plc,
            "nurbs_degree": plc,
            "nurbs_rational": plc,
            "nurbs_periodic": plc,
            "nurbs_control_count": plc,
            "nurbs_knot_count": plc,
        }
        integer_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool)
        for name, value in self.tensors().items():
            if value.shape != expected[name]:
                raise ValueError(f"{name} shape {tuple(value.shape)} != {expected[name]}")
            if value.dtype not in integer_dtypes:
                raise TypeError(f"{name} must contain discrete tokens")
        if ((self.profile_count < capacity.minimum_profiles) | (self.profile_count > p)).any():
            raise ValueError("profile_count exceeds capacity or violates minimum_profiles")
        masks = self.valid_masks(capacity)
        profile, loop, curve, nurbs = (
            masks["profile"], masks["loop"], masks["curve"], masks["nurbs"]
        )
        if ((self.loop_count[profile] < 1) | (self.loop_count[profile] > l)).any():
            raise ValueError("active profile has invalid loop_count")
        if self.loop_count[~profile].ne(0).any():
            raise ValueError("inactive profile must have loop_count=0")
        if ((self.curve_count[loop] < 1) | (self.curve_count[loop] > c)).any():
            raise ValueError("active loop has invalid curve_count")
        if self.curve_count[~loop].ne(0).any():
            raise ValueError("inactive loop must have curve_count=0")
        if ((self.loop_role[loop] < 0) | (self.loop_role[loop] >= capacity.loop_role_count)).any():
            raise ValueError("loop_role is outside its vocabulary")
        if self.loop_role[~loop].ne(0).any():
            raise ValueError("inactive loop padding must be zero")
        if ((self.curve_type[curve] < 0) | (self.curve_type[curve] >= 4)).any():
            raise ValueError("curve_type is outside Line/Circle/Arc/NURBS")
        if self.curve_type[~curve].ne(0).any():
            raise ValueError("inactive curve type padding must be zero")
        if ((self.curve_normal_sign[masks["sign"]] < 0) | (self.curve_normal_sign[masks["sign"]] > 1)).any():
            raise ValueError("curve_normal_sign token must be 0 (-1) or 1 (+1)")
        if self.curve_normal_sign[~masks["sign"]].ne(0).any():
            raise ValueError("normal sign is only active for circles and arcs")
        outer = loop & self.loop_role.eq(capacity.outer_loop_role)
        if (outer.sum(dim=2)[profile] != 1).any():
            raise ValueError("every profile must contain exactly one outer loop")
        if not self.loop_role[:, :, 0][profile].eq(capacity.outer_loop_role).all():
            raise ValueError("loop0 must be the unique outer loop of every profile")
        later_loops = loop.clone()
        later_loops[:, :, 0] = False
        if not self.loop_role[later_loops].eq(capacity.inner_loop_role).all():
            raise ValueError("all valid loops after loop0 must be inner loops")
        for name in ("nurbs_degree", "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count"):
            if getattr(self, name)[~nurbs].ne(0).any():
                raise ValueError(f"{name} is only valid for NURBS curves")
        if nurbs.any():
            degree = self.nurbs_degree[nurbs]
            controls = self.nurbs_control_count[nurbs]
            knots = self.nurbs_knot_count[nurbs]
            if self.nurbs_periodic[nurbs].bool().any():
                raise ValueError(
                    "periodic NURBS are unsupported by the shared-vertex "
                    "Profile Flow contract"
                )
            if ((degree < 1) | (degree > capacity.max_nurbs_degree)).any():
                raise ValueError("NURBS degree exceeds capacity")
            if ((controls <= degree) | (controls > capacity.max_nurbs_control_points)).any():
                raise ValueError("NURBS control count must exceed degree and fit capacity")
            if ((knots < 2) | (knots > capacity.max_nurbs_knots)).any():
                raise ValueError("NURBS knot count exceeds capacity")
            nonperiodic = nurbs & ~self.nurbs_periodic.bool()
            expected_knots = self.nurbs_control_count + self.nurbs_degree + 1
            if self.nurbs_knot_count[nonperiodic].ne(expected_knots[nonperiodic]).any():
                raise ValueError("non-periodic NURBS knot count must be controls + degree + 1")
        for bi in range(self.batch_size):
            for pi in range(int(self.profile_count[bi])):
                for li in range(int(self.loop_count[bi, pi])):
                    count = int(self.curve_count[bi, pi, li])
                    order = self.curve_order[bi, pi, li, :count].long()
                    if not torch.equal(torch.sort(order).values, torch.arange(count, device=order.device)):
                        raise ValueError("curve_order must be a permutation without duplicates")
                    types = self.curve_type[bi, pi, li, :count]
                    periodic = self.nurbs_periodic[bi, pi, li, :count].bool()
                    self_closed = types.eq(CIRCLE) | (types.eq(NURBS) & periodic)
                    if self_closed.any() and count != 1:
                        raise ValueError(
                            "Circle and periodic NURBS are self-closed loops and cannot be mixed with other curves"
                        )
                    if count == 1 and types[0] in (LINE, ARC):
                        raise ValueError("a single Line or Arc cannot be a non-degenerate closed loop")
        if self.curve_order[~curve].ne(0).any():
            raise ValueError("inactive curve order padding must be zero")


def curve_geometry_mask(
    curve_type: torch.Tensor,
    curve_valid: torch.Tensor,
    geometry_dim: int = CURVE_GEOMETRY_DIM,
) -> torch.Tensor:
    """Deterministic typed geometry mask; no GT optional-mask side channel."""

    if geometry_dim != CURVE_GEOMETRY_DIM:
        raise ValueError(f"geometry_dim must be {CURVE_GEOMETRY_DIM}")
    result = torch.zeros((*curve_type.shape, geometry_dim), dtype=torch.bool, device=curve_type.device)
    line = curve_valid & curve_type.eq(LINE)
    circle = curve_valid & curve_type.eq(CIRCLE)
    arc = curve_valid & curve_type.eq(ARC)
    result[..., 0] |= line | arc  # start_u
    result[..., 1] |= line | arc
    result[..., 2] |= line | arc  # end_u
    result[..., 3] |= line | arc
    result[..., 4] |= circle | arc  # center_u
    result[..., 5] |= circle | arc
    result[..., 6] |= arc  # effective mid_u
    result[..., 7] |= arc
    result[..., 8] |= circle | arc  # radius
    return result


@dataclass
class ProfileContinuous:
    curve_geometry: torch.Tensor
    nurbs_control_points: torch.Tensor
    nurbs_knots: torch.Tensor
    nurbs_weights: torch.Tensor

    def tensors(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass
class ProfileFlowCondition:
    geometry_memory: torch.Tensor
    geometry_memory_mask: torch.Tensor
    action_embedding: torch.Tensor
    pointer_embedding: torch.Tensor
    state_tokens: torch.Tensor
    delta_features: torch.Tensor
    delta_mask: torch.Tensor

    def validate(self, hidden_dim: int) -> None:
        if self.geometry_memory.ndim != 3 or self.geometry_memory.shape[-1] != hidden_dim:
            raise ValueError("geometry_memory must be [B,M,H]")
        batch = self.geometry_memory.shape[0]
        if self.geometry_memory_mask.shape != self.geometry_memory.shape[:2]:
            raise ValueError("geometry_memory_mask shape mismatch")
        if self.action_embedding.shape != (batch, hidden_dim):
            raise ValueError("action_embedding must be [B,H]")
        if self.pointer_embedding.shape != (batch, hidden_dim):
            raise ValueError("pointer_embedding must be [B,H]")
        if (
            self.state_tokens.ndim != 3
            or self.state_tokens.shape[0] != batch
            or self.state_tokens.shape[-1] != hidden_dim
            or self.state_tokens.shape[1] == 0
        ):
            raise ValueError("state_tokens must be non-empty [B,S,H]")
        if self.delta_features.ndim != 3 or self.delta_features.shape[::2] != (batch, hidden_dim):
            raise ValueError("delta_features must be [B,N,H]")
        if self.delta_mask.shape != self.delta_features.shape[:2]:
            raise ValueError("delta_mask shape mismatch")
        if not self.geometry_memory_mask.bool().any(1).all() or not self.delta_mask.bool().any(1).all():
            raise ValueError("each sample needs geometry and delta condition tokens")
        active_values = {
            "geometry_memory": self.geometry_memory[
                self.geometry_memory_mask.bool()
            ],
            "action_embedding": self.action_embedding,
            "pointer_embedding": self.pointer_embedding,
            "state_tokens": self.state_tokens,
            "delta_features": self.delta_features[self.delta_mask.bool()],
        }
        for name, values in active_values.items():
            if not torch.isfinite(values).all():
                raise ValueError(f"active {name} values must be finite")


@dataclass
class ProfileFlowSample:
    topology: ProfileTopology
    continuous: ProfileContinuous
    topology_log_probability: torch.Tensor
    geometry_code_log_probability: torch.Tensor
    geometry_codes: torch.Tensor
    geometry_active_mask: torch.Tensor
    geometry_residual_latent: torch.Tensor
    geometry_residual_unit: torch.Tensor
    geometry_interval_features: torch.Tensor
    geometry_fsq_contract_sha256: str

    @property
    def log_probability(self) -> torch.Tensor:
        """Total Profile log-probability with each discrete stage counted once."""

        return self.topology_log_probability + self.geometry_code_log_probability

    def to_schema_tensors(
        self,
        capacity: ProfileFlowCapacity,
        plane: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return topology_and_continuous_to_schema_tensors(
            self.topology, self.continuous, capacity, plane
        )


def _ensure_batched_schema_tensors(values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    profile_mask = values["profile_mask"]
    if profile_mask.ndim not in (1, 2):
        raise ValueError("profile_mask must be [P] or [B,P]")
    unbatched = profile_mask.ndim == 1
    return {name: tensor.unsqueeze(0) if unbatched else tensor for name, tensor in values.items()}


def _prefix_count(mask: torch.Tensor, name: str) -> torch.Tensor:
    mask = mask.bool()
    count = mask.long().sum(dim=-1)
    expected = torch.arange(mask.shape[-1], device=mask.device)
    canonical = expected.view(*([1] * (mask.ndim - 1)), -1) < count.unsqueeze(-1)
    if not torch.equal(mask, canonical):
        raise ValueError(f"{name} must be a contiguous prefix; reordering is not truncation-safe")
    return count


def topology_from_schema_tensors(
    tensors: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
) -> ProfileTopology:
    data = _ensure_batched_schema_tensors(tensors)
    required = {
        "profile_mask", "loop_mask", "loop_is_outer", "curve_mask", "curve_type_ids",
        "loop_vertex_uv", "loop_vertex_mask",
        "curve_normal_sign", "nurbs_degree", "nurbs_rational", "nurbs_periodic",
        "nurbs_control_mask", "nurbs_knot_mask", "nurbs_weight_mask",
    }
    missing = required - set(data)
    if missing:
        raise KeyError(f"schema profile tensors missing {sorted(missing)}")
    profile_count = _prefix_count(data["profile_mask"], "profile_mask")
    loop_count = _prefix_count(data["loop_mask"], "loop_mask")
    curve_count = _prefix_count(data["curve_mask"], "curve_mask")
    control_count = _prefix_count(data["nurbs_control_mask"], "nurbs_control_mask")
    knot_count = _prefix_count(data["nurbs_knot_mask"], "nurbs_knot_mask")
    weight_count = _prefix_count(data["nurbs_weight_mask"], "nurbs_weight_mask")
    curve = data["curve_mask"].bool()
    loop = data["loop_mask"].bool()
    type_ids = data["curve_type_ids"].long()
    if ((type_ids[curve] < 1) | (type_ids[curve] > 4)).any():
        raise ValueError("active schema curve_type_ids must be 1..4")
    curve_type = torch.where(curve, type_ids - 1, torch.zeros_like(type_ids))
    sign_value = data["curve_normal_sign"].long()
    sign_active = curve & (curve_type.eq(CIRCLE) | curve_type.eq(ARC))
    if ((sign_value[sign_active] < 0) | (sign_value[sign_active] > 1)).any():
        raise ValueError("circle/arc normal-sign token must be 0 or 1")
    sign_token = torch.where(sign_active, sign_value, torch.zeros_like(sign_value))
    nurbs = curve & curve_type.eq(NURBS)
    rational = data["nurbs_rational"].long() * nurbs.long()
    expected_weight_count = torch.where(rational.bool(), control_count, torch.zeros_like(control_count))
    if not torch.equal(weight_count, expected_weight_count):
        raise ValueError("NURBS weights must be present exactly for rational control points")
    curve_order = torch.arange(capacity.max_curves_per_loop, device=curve.device)
    curve_order = curve_order.view(1, 1, 1, -1).expand_as(type_ids) * curve.long()
    topology = ProfileTopology(
        profile_count=profile_count,
        loop_count=loop_count,
        loop_role=(~data["loop_is_outer"].bool()).long() * loop.long(),
        curve_count=curve_count,
        curve_type=curve_type,
        curve_order=curve_order,
        curve_normal_sign=sign_token,
        nurbs_degree=data["nurbs_degree"].long() * nurbs.long(),
        nurbs_rational=rational,
        nurbs_periodic=data["nurbs_periodic"].long() * nurbs.long(),
        nurbs_control_count=control_count * nurbs.long(),
        nurbs_knot_count=knot_count * nurbs.long(),
    )
    topology.validate(capacity)
    _validate_shared_vertex_fields(data, topology, capacity)
    return topology


def continuous_from_schema_tensors(
    tensors: Mapping[str, torch.Tensor],
    topology: ProfileTopology,
    capacity: ProfileFlowCapacity,
) -> ProfileContinuous:
    data = _ensure_batched_schema_tensors(tensors)
    required = {
        "loop_vertex_uv", "loop_vertex_mask",
        "curve_geometry", "curve_geometry_mask", "nurbs_control_points",
        "nurbs_control_mask", "nurbs_knots", "nurbs_knot_mask",
        "nurbs_weights", "nurbs_weight_mask",
    }
    missing = required - set(data)
    if missing:
        raise KeyError(f"schema profile tensors missing {sorted(missing)}")
    masks = topology.valid_masks(capacity)
    observed_masks = {
        "curve_geometry": data["curve_geometry_mask"].bool(),
        "nurbs_control": data["nurbs_control_mask"].bool(),
        "nurbs_knot": data["nurbs_knot_mask"].bool(),
        "nurbs_weight": data["nurbs_weight_mask"].bool(),
    }
    for name, observed in observed_masks.items():
        if not torch.equal(observed, masks[name]):
            raise ValueError(f"{name} does not match deterministic typed topology mask")
    continuous = ProfileContinuous(
        curve_geometry=data["curve_geometry"],
        nurbs_control_points=data["nurbs_control_points"],
        nurbs_knots=data["nurbs_knots"],
        nurbs_weights=data["nurbs_weights"],
    )
    _validate_continuous(continuous, masks, capacity)
    _validate_shared_vertex_fields(
        data,
        topology,
        capacity,
        continuous=continuous,
    )
    return continuous


def _expected_shared_vertex_mask(
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Return the formal v5 mask: one vertex per ordinary curve, none for Circle."""

    active_periodic = masks["nurbs"] & topology.nurbs_periodic.bool()
    if active_periodic.any():
        raise ValueError(
            "periodic NURBS are unsupported by the shared-vertex Profile Flow contract"
        )
    single_circle_loop = (
        masks["loop"]
        & topology.curve_count.eq(1)
        & topology.curve_type[..., 0].eq(CIRCLE)
    )
    return masks["curve"] & ~single_circle_loop.unsqueeze(-1)


def _shared_vertices_from_continuous(
    topology: ProfileTopology,
    continuous: ProfileContinuous,
    masks: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive v5 authoritative vertices from each primitive's real endpoint source."""

    vertex_mask = _expected_shared_vertex_mask(topology, masks)
    vertices = torch.zeros(
        (*masks["curve"].shape, 2),
        dtype=continuous.curve_geometry.dtype,
        device=continuous.curve_geometry.device,
    )
    line_or_arc = masks["curve"] & (
        topology.curve_type.eq(LINE) | topology.curve_type.eq(ARC)
    )
    vertices[line_or_arc] = continuous.curve_geometry[..., 0:2][line_or_arc]
    for bi, pi, li, ci in torch.nonzero(masks["nurbs"], as_tuple=False).tolist():
        vertices[bi, pi, li, ci] = continuous.nurbs_control_points[
            bi, pi, li, ci, 0
        ]

    # The end of each ordinary curve is not an independent v5 variable: it
    # must be exactly the next ordered shared vertex.  Exact equality is
    # intentional here because the dataset tensorizer derives both fields
    # from the same signed integer-tick authority.
    for bi in range(topology.batch_size):
        for pi in range(int(topology.profile_count[bi])):
            for li in range(int(topology.loop_count[bi, pi])):
                ordered = _ordered_curve_indices(topology, bi, pi, li)
                if len(ordered) == 1 and not bool(vertex_mask[bi, pi, li, ordered[0]]):
                    continue
                for position, ci in enumerate(ordered):
                    curve_type = int(topology.curve_type[bi, pi, li, ci])
                    if curve_type in (LINE, ARC):
                        end = continuous.curve_geometry[bi, pi, li, ci, 2:4]
                    elif curve_type == NURBS:
                        control_count = int(
                            topology.nurbs_control_count[bi, pi, li, ci]
                        )
                        end = continuous.nurbs_control_points[
                            bi, pi, li, ci, control_count - 1
                        ]
                    else:
                        raise ValueError(
                            "a Circle cannot be mixed into a shared-vertex loop"
                        )
                    next_ci = ordered[(position + 1) % len(ordered)]
                    next_vertex = vertices[bi, pi, li, next_ci]
                    if not torch.equal(end, next_vertex):
                        raise ValueError(
                            "derived legacy endpoint disagrees with the next "
                            "authoritative shared vertex at "
                            f"[{bi},{pi},{li},{ci}]"
                        )
    return vertices, vertex_mask


def _validate_shared_vertex_fields(
    data: Mapping[str, torch.Tensor],
    topology: ProfileTopology,
    capacity: ProfileFlowCapacity,
    *,
    continuous: ProfileContinuous | None = None,
) -> None:
    """Fail closed unless a training target carries the exact v5 representation."""

    vertex_uv = data["loop_vertex_uv"]
    vertex_mask = data["loop_vertex_mask"]
    expected_shape = (
        topology.batch_size,
        capacity.max_profiles,
        capacity.max_loops_per_profile,
        capacity.max_curves_per_loop,
    )
    if vertex_mask.shape != expected_shape:
        raise ValueError(
            f"loop_vertex_mask shape {tuple(vertex_mask.shape)} != {expected_shape}"
        )
    if vertex_mask.dtype != torch.bool:
        raise TypeError("loop_vertex_mask must be bool")
    if vertex_uv.shape != (*expected_shape, 2):
        raise ValueError(
            f"loop_vertex_uv shape {tuple(vertex_uv.shape)} != {(*expected_shape, 2)}"
        )
    if not vertex_uv.is_floating_point():
        raise TypeError("loop_vertex_uv must be floating point")
    masks = topology.valid_masks(capacity)
    expected_mask = _expected_shared_vertex_mask(topology, masks)
    if not torch.equal(vertex_mask, expected_mask):
        raise ValueError(
            "loop_vertex_mask does not match the v5 shared-vertex topology contract"
        )
    if not torch.isfinite(vertex_uv[vertex_mask]).all():
        raise ValueError("active loop_vertex_uv values must be finite")
    if vertex_uv[~vertex_mask].abs().gt(1.0e-7).any():
        raise ValueError("inactive loop_vertex_uv padding must be zero")
    if continuous is None:
        return
    if vertex_uv.dtype != continuous.curve_geometry.dtype:
        raise TypeError(
            "loop_vertex_uv and curve_geometry must use the same floating dtype"
        )
    derived_uv, derived_mask = _shared_vertices_from_continuous(
        topology,
        continuous,
        masks,
    )
    if not torch.equal(vertex_mask, derived_mask):
        raise AssertionError("shared-vertex mask validation is internally inconsistent")
    if not torch.equal(vertex_uv[vertex_mask], derived_uv[vertex_mask]):
        raise ValueError(
            "legacy curve endpoints disagree with authoritative loop_vertex_uv"
        )


def _validate_continuous(
    values: ProfileContinuous,
    masks: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
) -> None:
    curve_shape = masks["curve"].shape
    expected = {
        "curve_geometry": (*curve_shape, capacity.curve_geometry_dim),
        "nurbs_control_points": (*curve_shape, capacity.max_nurbs_control_points, 2),
        "nurbs_knots": (*curve_shape, capacity.max_nurbs_knots),
        "nurbs_weights": (*curve_shape, capacity.max_nurbs_control_points),
    }
    expanded_masks = {
        "curve_geometry": masks["curve_geometry"],
        "nurbs_control_points": masks["nurbs_control"][..., None].expand(expected["nurbs_control_points"]),
        "nurbs_knots": masks["nurbs_knot"],
        "nurbs_weights": masks["nurbs_weight"],
    }
    for name, tensor in values.tensors().items():
        if tensor.shape != expected[name]:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != {expected[name]}")
        active = expanded_masks[name]
        if not torch.isfinite(tensor[active]).all():
            raise ValueError(f"active {name} values must be finite")
        if tensor[~active].abs().gt(1.0e-7).any():
            raise ValueError(f"inactive {name} padding must be zero")


def topology_and_continuous_to_schema_tensors(
    topology: ProfileTopology,
    continuous: ProfileContinuous,
    capacity: ProfileFlowCapacity,
    plane: torch.Tensor,
) -> dict[str, torch.Tensor]:
    topology.validate(capacity)
    masks = topology.valid_masks(capacity)
    _validate_continuous(continuous, masks, capacity)
    expected_plane = (topology.batch_size, capacity.max_profiles, 4, 3)
    if plane.shape != expected_plane:
        raise ValueError(f"plane shape {tuple(plane.shape)} != {expected_plane}")
    sign = torch.zeros_like(topology.curve_normal_sign, dtype=torch.long)
    sign[masks["sign"]] = topology.curve_normal_sign[masks["sign"]].long()
    # NURBS junctions live in endpoint control points, while Line/Arc
    # junctions live in curve_geometry.  Keep that distinction here so Flow
    # export cannot silently turn an active NURBS vertex into zero.
    loop_vertex_uv, loop_vertex_mask = _shared_vertices_from_continuous(
        topology,
        continuous,
        masks,
    )
    result = {
        **topology.tensors(),
        "profile_mask": masks["profile"],
        "plane": plane,
        "loop_mask": masks["loop"],
        "loop_is_outer": masks["loop"] & topology.loop_role.eq(capacity.outer_loop_role),
        # One ordered vertex per curve is the sole learned loop-boundary
        # representation.  Curve end points are derived from the next vertex
        # by _from_flow_latent; they are not an independent prediction target.
        "loop_vertex_uv": loop_vertex_uv,
        "loop_vertex_mask": loop_vertex_mask,
        "curve_mask": masks["curve"],
        "curve_type_ids": torch.where(masks["curve"], topology.curve_type + 1, torch.zeros_like(topology.curve_type)),
        "curve_geometry": continuous.curve_geometry,
        "curve_geometry_mask": masks["curve_geometry"],
        "curve_normal_sign": sign,
        "nurbs_degree": topology.nurbs_degree,
        "nurbs_rational": topology.nurbs_rational.bool(),
        "nurbs_periodic": topology.nurbs_periodic.bool(),
        "nurbs_control_points": continuous.nurbs_control_points,
        "nurbs_control_mask": masks["nurbs_control"],
        "nurbs_knots": continuous.nurbs_knots,
        "nurbs_knot_mask": masks["nurbs_knot"],
        "nurbs_weights": continuous.nurbs_weights,
        "nurbs_weight_mask": masks["nurbs_weight"],
    }
    # Public alias used by the model configuration and profile_schema contract.
    result["geometry"] = continuous.curve_geometry
    return result


class _ConditionFusion(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, dropout: float, delta_tokens: int) -> None:
        super().__init__()
        self.delta_queries = nn.Parameter(torch.randn(1, delta_tokens, hidden_dim) * 0.02)
        self.delta_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.action = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.pointer = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.state = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, condition: ProfileFlowCondition) -> tuple[torch.Tensor, torch.Tensor]:
        batch = condition.geometry_memory.shape[0]
        query = self.delta_queries.expand(batch, -1, -1)
        delta, _ = self.delta_attention(
            query, condition.delta_features, condition.delta_features,
            key_padding_mask=~condition.delta_mask.bool(), need_weights=False,
        )
        state = self.state(condition.state_tokens)
        memory = torch.cat((
            condition.geometry_memory,
            self.action(condition.action_embedding)[:, None],
            self.pointer(condition.pointer_embedding)[:, None],
            state,
            delta,
        ), dim=1)
        extra = torch.ones(
            (batch, 2 + state.shape[1] + delta.shape[1]),
            dtype=torch.bool,
            device=memory.device,
        )
        mask = torch.cat((condition.geometry_memory_mask.bool(), extra), dim=1)
        return self.norm(memory), mask


class ProfileTopologyFlow(nn.Module):
    def __init__(
        self,
        capacity: ProfileFlowCapacity,
        *,
        hidden_dim: int,
        heads: int,
        dropout: float,
        curve_type_output_count: int,
    ) -> None:
        super().__init__()
        self.capacity = capacity
        sizes = capacity.vocab_sizes
        self.embeddings = nn.ModuleDict({name: nn.Embedding(size + 1, hidden_dim) for name, size in sizes.items()})
        self.profile_position = nn.Embedding(capacity.max_profiles, hidden_dim)
        self.loop_position = nn.Embedding(capacity.max_loops_per_profile, hidden_dim)
        self.curve_position = nn.Embedding(capacity.max_curves_per_loop, hidden_dim)
        self.time = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.profile_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.loop_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.curve_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.profile_norm = nn.LayerNorm(hidden_dim)
        self.loop_norm = nn.LayerNorm(hidden_dim)
        self.curve_norm = nn.LayerNorm(hidden_dim)
        self.curve_sequence = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        for name, size in sizes.items():
            output_size = curve_type_output_count if name == "curve_type" else size
            setattr(self, f"{name}_head", nn.Linear(hidden_dim, output_size))

    def forward(
        self,
        noisy: Mapping[str, torch.Tensor],
        tau: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cap, batch, hidden = self.capacity, tau.shape[0], memory.shape[-1]
        time = self.time(_time_embedding(tau, hidden))
        pids = torch.arange(cap.max_profiles, device=memory.device)
        profile_query = (
            self.profile_position(pids)[None]
            + self.embeddings["profile_count"](noisy["profile_count"])[:, None]
            + time[:, None]
        )
        attended, _ = self.profile_attention(profile_query, memory, memory, key_padding_mask=~memory_mask.bool(), need_weights=False)
        profile_hidden = self.profile_norm(profile_query + attended)
        lids = torch.arange(cap.max_loops_per_profile, device=memory.device)
        loop_query = (
            profile_hidden[:, :, None]
            + self.loop_position(lids)[None, None]
            + self.embeddings["loop_count"](noisy["loop_count"])[:, :, None]
            + self.embeddings["loop_role"](noisy["loop_role"])
            + time[:, None, None]
        )
        flat = loop_query.reshape(batch, -1, hidden)
        attended, _ = self.loop_attention(flat, memory, memory, key_padding_mask=~memory_mask.bool(), need_weights=False)
        loop_hidden = self.loop_norm(flat + attended).reshape_as(loop_query)
        cids = torch.arange(cap.max_curves_per_loop, device=memory.device)
        curve_query = (
            loop_hidden[:, :, :, None]
            + self.curve_position(cids)[None, None, None]
            + self.embeddings["curve_count"](noisy["curve_count"])[:, :, :, None]
            + time[:, None, None, None]
        )
        for name in (
            "curve_type", "curve_order", "curve_normal_sign", "nurbs_degree",
            "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count",
        ):
            curve_query = curve_query + self.embeddings[name](noisy[name])
        flat = curve_query.reshape(batch, -1, hidden)
        attended, _ = self.curve_attention(flat, memory, memory, key_padding_mask=~memory_mask.bool(), need_weights=False)
        curve_hidden = self.curve_norm(flat + attended).reshape_as(curve_query)
        shape = curve_hidden.shape
        sequenced, _ = self.curve_sequence(curve_hidden.reshape(-1, cap.max_curves_per_loop, hidden))
        curve_hidden = self.curve_norm(curve_hidden + sequenced.reshape(shape))
        output = {
            "profile_count_logits": self.profile_count_head(profile_hidden.mean(1)),
            "loop_count_logits": self.loop_count_head(profile_hidden),
            "loop_role_logits": self.loop_role_head(loop_hidden),
            "curve_count_logits": self.curve_count_head(loop_hidden),
        }
        for name in (
            "curve_type", "curve_order", "curve_normal_sign", "nurbs_degree",
            "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count",
        ):
            output[f"{name}_logits"] = getattr(self, f"{name}_head")(curve_hidden)
        output.update(profile_hidden=profile_hidden, loop_hidden=loop_hidden, curve_hidden=curve_hidden)
        return output


@dataclass(frozen=True)
class ProfileGeometryPrediction:
    """Within-cell residual velocity and its auxiliary clean endpoint."""

    velocity: torch.Tensor
    clean_endpoint: torch.Tensor


@dataclass(frozen=True)
class ProfileGeometryCodePrediction:
    """Sparse logits for the topology-derived active geometry slots."""

    active_indices: torch.Tensor
    logits: torch.Tensor


class ProfileGeometryCodeFlow(nn.Module):
    """Absorbing CTMC for coarse Profile geometry cells.

    Codes are predicted jointly: active slot embeddings are pooled into each
    curve and a curve-sequence GRU propagates loop context before categorical
    logits are emitted.  The implementation remains sparse over scalar slots,
    so padded hard capacity never allocates ``[..., slot, hidden]`` tensors.
    """

    def __init__(
        self,
        capacity: ProfileFlowCapacity,
        geometry_fsq: ProfileGeometryFSQ,
        *,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.capacity = capacity
        self.geometry_fsq = geometry_fsq
        self.code_embedding = nn.Embedding(geometry_fsq.bin_count + 1, hidden_dim)
        self.slot_embedding = nn.Embedding(PROFILE_GEOMETRY_SLOT_COUNT, hidden_dim)
        self.time = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.curve_joint = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU()
        )
        self.sequence = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim * 2, geometry_fsq.bin_count),
        )

    def predict(
        self,
        noisy_codes: torch.Tensor,
        tau: torch.Tensor,
        curve_context: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> ProfileGeometryCodePrediction:
        expected = (*curve_context.shape[:-1], PROFILE_GEOMETRY_SLOT_COUNT)
        if noisy_codes.shape != expected or active_mask.shape != expected:
            raise ValueError("Profile geometry code state/mask shape mismatch")
        if noisy_codes.dtype != torch.long or active_mask.dtype != torch.bool:
            raise ValueError("Profile geometry codes must be long and mask must be bool")
        if tau.shape != (curve_context.shape[0],):
            raise ValueError("Profile geometry code time must be [B]")
        indices = torch.nonzero(active_mask, as_tuple=False)
        if indices.numel() == 0:
            raise ValueError("Profile geometry code flow requires active scalar slots")
        index_tuple = tuple(indices.unbind(1))
        selected = noisy_codes[index_tuple]
        if selected.lt(0).any() or selected.gt(self.geometry_fsq.mask_token).any():
            raise ValueError("Profile geometry noisy code is outside codebook plus mask token")
        slot = indices[:, 4]
        token = self.code_embedding(selected) + self.slot_embedding(slot)
        batch, profiles, loops, curves, hidden = (*curve_context.shape[:-1], curve_context.shape[-1])
        flat_curve = (((indices[:, 0] * profiles + indices[:, 1]) * loops + indices[:, 2]) * curves + indices[:, 3])
        curve_count = batch * profiles * loops * curves
        pooled = torch.zeros((curve_count, hidden), dtype=token.dtype, device=token.device)
        pooled.index_add_(0, flat_curve, token)
        counts = torch.zeros((curve_count, 1), dtype=token.dtype, device=token.device)
        counts.index_add_(0, flat_curve, torch.ones((token.shape[0], 1), dtype=token.dtype, device=token.device))
        pooled = pooled / counts.clamp_min(1.0)
        joint = curve_context.reshape(curve_count, hidden) + self.curve_joint(pooled)
        joint = joint.reshape(batch * profiles * loops, curves, hidden)
        sequenced, _ = self.sequence(joint)
        joint = (joint + sequenced).reshape(curve_count, hidden)
        token = token + joint[flat_curve] + self.time(
            _time_embedding(tau, hidden)
        )[indices[:, 0]]
        return ProfileGeometryCodePrediction(indices, self.head(token))


class ProfileGeometryFlow(nn.Module):
    """Joint bounded residual Flow conditioned on the selected FSQ cells."""

    def __init__(
        self,
        capacity: ProfileFlowCapacity,
        geometry_fsq: ProfileGeometryFSQ,
        *,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.capacity = capacity
        self.geometry_fsq = geometry_fsq
        self.input = nn.Sequential(
            nn.Linear(PROFILE_GEOMETRY_SLOT_COUNT, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.interval = nn.Sequential(
            nn.Linear(PROFILE_GEOMETRY_SLOT_COUNT * 3, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.code_embedding = nn.Embedding(geometry_fsq.bin_count, hidden_dim)
        self.slot_embedding = nn.Embedding(PROFILE_GEOMETRY_SLOT_COUNT, hidden_dim)
        self.coarse = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.time = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.sequence = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.refine = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.velocity = nn.Linear(hidden_dim, PROFILE_GEOMETRY_SLOT_COUNT)
        self.clean_endpoint = nn.Linear(hidden_dim, PROFILE_GEOMETRY_SLOT_COUNT)

    def predict(
        self,
        flow_state: torch.Tensor,
        tau: torch.Tensor,
        curve_context: torch.Tensor,
        active_mask: torch.Tensor,
        geometry_codes: torch.Tensor,
        interval_features: torch.Tensor,
    ) -> ProfileGeometryPrediction:
        expected = (*curve_context.shape[:-1], PROFILE_GEOMETRY_SLOT_COUNT)
        if flow_state.shape != expected or active_mask.shape != expected:
            raise ValueError("Profile geometry residual state/mask shape mismatch")
        if geometry_codes.shape != expected or interval_features.shape != (*expected, 3):
            raise ValueError("Profile geometry code/cell feature shape mismatch")
        if active_mask.dtype != torch.bool or geometry_codes.dtype != torch.long:
            raise ValueError("Profile geometry residual mask/code dtype mismatch")
        if geometry_codes[active_mask].lt(0).any() or geometry_codes[active_mask].ge(self.geometry_fsq.bin_count).any():
            raise ValueError("active Profile geometry code lies outside the physical codebook")
        coarse = torch.zeros_like(curve_context)
        count = active_mask.sum(-1, keepdim=True).clamp_min(1).to(curve_context.dtype)
        for slot in range(PROFILE_GEOMETRY_SLOT_COUNT):
            slot_mask = active_mask[..., slot]
            embedded = self.code_embedding(geometry_codes[..., slot].clamp(0, self.geometry_fsq.bin_count - 1))
            embedded = embedded + self.slot_embedding.weight[slot]
            coarse = coarse + embedded * slot_mask.unsqueeze(-1).to(embedded.dtype)
        coarse = self.coarse(coarse / count)
        hidden = (
            self.input(flow_state)
            + self.interval(interval_features.flatten(-2))
            + coarse
            + curve_context
            + self.time(_time_embedding(tau, curve_context.shape[-1]))[
                :, None, None, None
            ]
        )
        shape = hidden.shape
        sequence, _ = self.sequence(
            hidden.reshape(-1, self.capacity.max_curves_per_loop, hidden.shape[-1])
        )
        hidden = hidden + sequence.reshape(shape)
        hidden = hidden + self.refine(hidden)
        mask = active_mask.to(hidden.dtype)
        maximum = float(self.geometry_fsq.maximum_latent)
        return ProfileGeometryPrediction(
            velocity=self.velocity(hidden) * mask,
            clean_endpoint=torch.tanh(self.clean_endpoint(hidden)) * maximum * mask,
        )

    def forward(
        self,
        flow_state: torch.Tensor,
        tau: torch.Tensor,
        curve_context: torch.Tensor,
        active_mask: torch.Tensor,
        geometry_codes: torch.Tensor,
        interval_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.predict(
            flow_state,
            tau,
            curve_context,
            active_mask,
            geometry_codes,
            interval_features,
        ).velocity


def _profile_residual_numerical_bound(
    reference: torch.Tensor,
    maximum_latent: float,
) -> torch.Tensor:
    mathematical = torch.as_tensor(
        float(maximum_latent), dtype=reference.dtype, device=reference.device
    )
    one = torch.ones((), dtype=reference.dtype, device=reference.device)
    zero = torch.zeros((), dtype=reference.dtype, device=reference.device)
    unit_predecessor = torch.nextafter(one, zero)
    contraction = torch.tanh(mathematical)
    safe = torch.atanh(contraction * unit_predecessor)
    return torch.nextafter(safe, zero)


def _bounded_profile_residual_step(
    state: torch.Tensor,
    velocity: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    dt: float,
    maximum_latent: float,
) -> torch.Tensor:
    """Boundary-preserving ODE step for an FSQ within-cell residual."""

    if state.shape != velocity.shape or state.shape != active_mask.shape:
        raise ValueError("Profile residual state, velocity, and mask shapes differ")
    if active_mask.dtype != torch.bool:
        raise ValueError("Profile residual active mask must be bool")
    if not math.isfinite(float(dt)) or float(dt) <= 0.0:
        raise ValueError("Profile residual integration dt must be finite and positive")
    numerical = _profile_residual_numerical_bound(state, maximum_latent)
    if not torch.isfinite(state).all() or not torch.isfinite(velocity).all():
        raise FloatingPointError("Profile residual flow contains non-finite values")
    if state[active_mask].abs().gt(numerical).any():
        raise ValueError("Profile residual state starts outside its FSQ cell")
    tiny = torch.as_tensor(torch.finfo(state.dtype).tiny, dtype=state.dtype, device=state.device)
    step = torch.as_tensor(float(dt), dtype=state.dtype, device=state.device)
    positive_room = numerical - state
    positive_rate = velocity.clamp_min(0.0) / positive_room.clamp_min(tiny)
    positive = state + positive_room * (-torch.expm1(-step * positive_rate))
    negative_room = numerical + state
    negative_rate = (-velocity).clamp_min(0.0) / negative_room.clamp_min(tiny)
    negative = state - negative_room * (-torch.expm1(-step * negative_rate))
    result = torch.where(velocity.ge(0.0), positive, negative)
    result = result * active_mask.to(result.dtype)
    if not torch.isfinite(result).all() or result[active_mask].abs().gt(numerical).any():
        raise FloatingPointError("Profile residual integrator violated the FSQ cell")
    return result


def _softplus_inverse(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp_min(1.0e-8)
    return value + torch.log(-torch.expm1(-value))


def _flow_layout(capacity: ProfileFlowCapacity) -> tuple[slice, slice, slice, slice, slice]:
    vertex = slice(0, 2)
    geometry = slice(vertex.stop, vertex.stop + capacity.curve_geometry_dim)
    controls = slice(geometry.stop, geometry.stop + 2 * capacity.max_nurbs_control_points)
    knots = slice(controls.stop, controls.stop + capacity.max_nurbs_knots)
    weights = slice(knots.stop, knots.stop + capacity.max_nurbs_control_points)
    return vertex, geometry, controls, knots, weights


def _ordered_curve_indices(topology: ProfileTopology, bi: int, pi: int, li: int) -> list[int]:
    count = int(topology.curve_count[bi, pi, li])
    return sorted(range(count), key=lambda ci: int(topology.curve_order[bi, pi, li, ci]))


def _public_curve_endpoints(
    continuous: ProfileContinuous,
    topology: ProfileTopology,
    bi: int,
    pi: int,
    li: int,
    ci: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    curve_type = int(topology.curve_type[bi, pi, li, ci])
    if curve_type in (LINE, ARC):
        geometry = continuous.curve_geometry[bi, pi, li, ci]
        return geometry[0:2], geometry[2:4]
    if curve_type == NURBS and not bool(topology.nurbs_periodic[bi, pi, li, ci]):
        count = int(topology.nurbs_control_count[bi, pi, li, ci])
        controls = continuous.nurbs_control_points[bi, pi, li, ci]
        return controls[0], controls[count - 1]
    return None


def _to_flow_latent(
    values: ProfileContinuous,
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
    *,
    closure_tolerance: float = 1.0e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert strict schema tensors to shared-vertex continuous coordinates."""

    shape = (*masks["curve"].shape, capacity.continuous_dim)
    target = torch.zeros(shape, dtype=values.curve_geometry.dtype, device=values.curve_geometry.device)
    active = torch.zeros(shape, dtype=torch.bool, device=values.curve_geometry.device)
    vertex_slice, geometry_slice, control_slice, knot_slice, weight_slice = _flow_layout(capacity)
    geometry_latent = target[..., geometry_slice]
    geometry_active = active[..., geometry_slice]
    controls_latent = target[..., control_slice].reshape(*shape[:-1], capacity.max_nurbs_control_points, 2)
    controls_active = active[..., control_slice].reshape_as(controls_latent)
    knots_latent = target[..., knot_slice]
    knots_active = active[..., knot_slice]
    weights_latent = target[..., weight_slice]
    weights_active = active[..., weight_slice]

    # Type-specific non-junction variables.
    circle = masks["curve"] & topology.curve_type.eq(CIRCLE)
    arc = masks["curve"] & topology.curve_type.eq(ARC)
    for index in (4, 5):
        geometry_latent[..., index] = values.curve_geometry[..., index]
        geometry_active[..., index] = circle
    geometry_latent[..., 8] = torch.where(
        circle,
        _softplus_inverse(values.curve_geometry[..., 8]),
        torch.zeros_like(values.curve_geometry[..., 8]),
    )
    geometry_active[..., 8] = circle
    for index in (6, 7):
        geometry_latent[..., index] = values.curve_geometry[..., index]
        geometry_active[..., index] = arc

    # A junction vertex is predicted once and reused by adjacent primitives.
    vertices = target[..., vertex_slice]
    vertex_active = active[..., vertex_slice]
    for bi in range(topology.batch_size):
        for pi in range(int(topology.profile_count[bi])):
            for li in range(int(topology.loop_count[bi, pi])):
                ordered = _ordered_curve_indices(topology, bi, pi, li)
                if not ordered:
                    continue
                if len(ordered) == 1 and _public_curve_endpoints(values, topology, bi, pi, li, ordered[0]) is None:
                    continue
                endpoints: list[tuple[torch.Tensor, torch.Tensor]] = []
                for ci in ordered:
                    pair = _public_curve_endpoints(values, topology, bi, pi, li, ci)
                    if pair is None:
                        raise ValueError("self-closed curve cannot be mixed into a shared-vertex loop")
                    endpoints.append(pair)
                for index, ci in enumerate(ordered):
                    start, end = endpoints[index]
                    next_start = endpoints[(index + 1) % len(ordered)][0]
                    error = torch.linalg.vector_norm(end.float() - next_start.float())
                    if float(error) > closure_tolerance:
                        raise ValueError(
                            f"GT profile loop is not closed at [{bi},{pi},{li},{ci}]: {float(error):.9g}"
                        )
                    vertices[bi, pi, li, ci] = start
                    vertex_active[bi, pi, li, ci] = True

    # NURBS endpoint poles are shared vertices; only free poles are flowed.
    for bi, pi, li, ci in torch.nonzero(masks["nurbs"], as_tuple=False).tolist():
        count = int(topology.nurbs_control_count[bi, pi, li, ci])
        periodic = bool(topology.nurbs_periodic[bi, pi, li, ci])
        begin, end = (0, count) if periodic else (1, count - 1)
        if end > begin:
            controls_latent[bi, pi, li, ci, begin:end] = values.nurbs_control_points[bi, pi, li, ci, begin:end]
            controls_active[bi, pi, li, ci, begin:end] = True
        knot_count = int(topology.nurbs_knot_count[bi, pi, li, ci])
        knot_values = values.nurbs_knots[bi, pi, li, ci, :knot_count]
        differences = knot_values[1:] - knot_values[:-1]
        if (differences < -1.0e-7).any():
            raise ValueError("GT NURBS knots must be nondecreasing")
        degree = int(topology.nurbs_degree[bi, pi, li, ci])
        if not periodic:
            start_clamp = knot_values[: degree + 1]
            end_clamp = knot_values[knot_count - degree - 1 :]
            if (
                (start_clamp - start_clamp[0]).abs().max() > 1.0e-7
                or (end_clamp - end_clamp[-1]).abs().max() > 1.0e-7
            ):
                raise ValueError(
                    "non-periodic NURBS in a shared-vertex loop must be endpoint-clamped; "
                    "the profile is rejected rather than approximated"
                )
        knots_latent[bi, pi, li, ci, 0] = knot_values[0]
        knots_active[bi, pi, li, ci, 0] = True
        if periodic:
            knots_active[bi, pi, li, ci, 1:knot_count] = True
            knots_latent[bi, pi, li, ci, 1:knot_count] = differences.clamp_min(0).sqrt()
        else:
            # Repeated endpoint knots are topology, not noisy geometry.  Flow
            # only predicts the free increments between the two clamped ends.
            free_start = degree + 1
            free_end = knot_count - degree
            knots_active[bi, pi, li, ci, free_start:free_end] = True
            knots_latent[bi, pi, li, ci, free_start:free_end] = (
                differences[free_start - 1 : free_end - 1].clamp_min(0).sqrt()
            )
        if bool(topology.nurbs_rational[bi, pi, li, ci]):
            weights = values.nurbs_weights[bi, pi, li, ci, :count]
            if (weights <= 0).any():
                raise ValueError("GT rational NURBS weights must be positive")
            weights_latent[bi, pi, li, ci, :count] = _softplus_inverse(weights)
            weights_active[bi, pi, li, ci, :count] = True
    return target, active


def _flow_mask_from_topology(
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
) -> torch.Tensor:
    shape = (*masks["curve"].shape, capacity.continuous_dim)
    active = torch.zeros(shape, dtype=torch.bool, device=topology.profile_count.device)
    vertex_slice, geometry_slice, control_slice, knot_slice, weight_slice = _flow_layout(capacity)
    vertices = active[..., vertex_slice]
    geometry = active[..., geometry_slice]
    controls = active[..., control_slice].reshape(*shape[:-1], capacity.max_nurbs_control_points, 2)
    knots = active[..., knot_slice]
    weights = active[..., weight_slice]
    circle = masks["curve"] & topology.curve_type.eq(CIRCLE)
    arc = masks["curve"] & topology.curve_type.eq(ARC)
    geometry[..., 4] = circle; geometry[..., 5] = circle; geometry[..., 8] = circle
    geometry[..., 6] = arc; geometry[..., 7] = arc
    for bi in range(topology.batch_size):
        for pi in range(int(topology.profile_count[bi])):
            for li in range(int(topology.loop_count[bi, pi])):
                ordered = _ordered_curve_indices(topology, bi, pi, li)
                if len(ordered) == 1:
                    ci = ordered[0]
                    curve_type = int(topology.curve_type[bi, pi, li, ci])
                    if curve_type == CIRCLE or (
                        curve_type == NURBS and bool(topology.nurbs_periodic[bi, pi, li, ci])
                    ):
                        continue
                for ci in ordered:
                    vertices[bi, pi, li, ci] = True
    for bi, pi, li, ci in torch.nonzero(masks["nurbs"], as_tuple=False).tolist():
        count = int(topology.nurbs_control_count[bi, pi, li, ci])
        periodic = bool(topology.nurbs_periodic[bi, pi, li, ci])
        begin, end = (0, count) if periodic else (1, count - 1)
        controls[bi, pi, li, ci, begin:end] = True
        knot_count = int(topology.nurbs_knot_count[bi, pi, li, ci])
        degree = int(topology.nurbs_degree[bi, pi, li, ci])
        knots[bi, pi, li, ci, 0] = True
        if periodic:
            knots[bi, pi, li, ci, 1:knot_count] = True
        else:
            knots[bi, pi, li, ci, degree + 1 : knot_count - degree] = True
        if bool(topology.nurbs_rational[bi, pi, li, ci]):
            weights[bi, pi, li, ci, :count] = True
    return active


def _profile_geometry_slot_mask_from_topology(
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
) -> torch.Tensor:
    """Return the five-slot FSQ authority mask derived only from topology."""

    if masks["nurbs"].any():
        raise ValueError(
            "Profile geometry FSQ v1 supports executable Line3D/Circle3D/Arc3D; "
            "NURBS targets must be replaced during canonical preprocessing"
        )
    packed = _flow_mask_from_topology(topology, masks, capacity)
    vertex_slice, geometry_slice, _, _, _ = _flow_layout(capacity)
    geometry = packed[..., geometry_slice]
    result = torch.zeros(
        (*masks["curve"].shape, PROFILE_GEOMETRY_SLOT_COUNT),
        dtype=torch.bool,
        device=topology.profile_count.device,
    )
    result[..., 0:2] = packed[..., vertex_slice]
    result[..., 2] = geometry[..., 4] | geometry[..., 6]
    result[..., 3] = geometry[..., 5] | geometry[..., 7]
    result[..., 4] = masks["curve"] & topology.curve_type.eq(CIRCLE)
    return result


def _to_profile_geometry_slots(
    continuous: ProfileContinuous,
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map public geometry to canonical FSQ slots without duplicated endpoints."""

    packed, packed_mask = _to_flow_latent(continuous, topology, masks, capacity)
    active = _profile_geometry_slot_mask_from_topology(topology, masks, capacity)
    vertex_slice, geometry_slice, _, _, _ = _flow_layout(capacity)
    geometry = packed[..., geometry_slice]
    values = torch.zeros(
        (*masks["curve"].shape, PROFILE_GEOMETRY_SLOT_COUNT),
        dtype=continuous.curve_geometry.dtype,
        device=continuous.curve_geometry.device,
    )
    values[..., 0:2] = packed[..., vertex_slice]
    circle = masks["curve"] & topology.curve_type.eq(CIRCLE)
    values[..., 2] = torch.where(circle, geometry[..., 4], geometry[..., 6])
    values[..., 3] = torch.where(circle, geometry[..., 5], geometry[..., 7])
    values[..., 4] = continuous.curve_geometry[..., 8] * circle
    values = values * active.to(values.dtype)
    if not torch.equal(active[..., 0:2], packed_mask[..., vertex_slice]):
        raise AssertionError("shared-vertex FSQ mask differs from canonical packed mask")
    return values, active


def _profile_geometry_slots_to_packed_latent(
    values: torch.Tensor,
    active_mask: torch.Tensor,
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
) -> torch.Tensor:
    """Construct the legacy packed latent solely as a deterministic decoder IR."""

    expected = (*masks["curve"].shape, PROFILE_GEOMETRY_SLOT_COUNT)
    if values.shape != expected or active_mask.shape != expected:
        raise ValueError("Profile geometry slot tensor/mask shape mismatch")
    authoritative = _profile_geometry_slot_mask_from_topology(topology, masks, capacity)
    if not torch.equal(active_mask, authoritative):
        raise ValueError("Profile geometry slot mask is not topology-derived")
    if not torch.isfinite(values).all() or values[~active_mask].ne(0).any():
        raise ValueError("Profile geometry slots must be finite with exact zero padding")
    packed = torch.zeros(
        (*masks["curve"].shape, capacity.continuous_dim),
        dtype=values.dtype,
        device=values.device,
    )
    vertex_slice, geometry_slice, _, _, _ = _flow_layout(capacity)
    packed[..., vertex_slice] = values[..., 0:2]
    geometry = packed[..., geometry_slice]
    circle = masks["curve"] & topology.curve_type.eq(CIRCLE)
    arc = masks["curve"] & topology.curve_type.eq(ARC)
    geometry[..., 4] = values[..., 2] * circle
    geometry[..., 5] = values[..., 3] * circle
    geometry[..., 6] = values[..., 2] * arc
    geometry[..., 7] = values[..., 3] * arc
    radius_raw = _softplus_inverse(values[..., 4])
    geometry[..., 8] = radius_raw * circle
    return packed


def _profile_geometry_slots_to_continuous(
    values: torch.Tensor,
    active_mask: torch.Tensor,
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
) -> tuple[ProfileContinuous, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    packed = _profile_geometry_slots_to_packed_latent(
        values, active_mask, topology, masks, capacity
    )
    continuous, valid, diagnostics = _from_flow_latent(
        packed, topology, masks, capacity
    )
    return continuous, valid, diagnostics, packed


def _circumcircle(
    start: torch.Tensor,
    mid: torch.Tensor,
    end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ax, ay = start.unbind(-1)
    bx, by = mid.unbind(-1)
    cx, cy = end.unbind(-1)
    determinant = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    safe = torch.where(determinant.abs() < 1.0e-10, torch.ones_like(determinant), determinant)
    a2, b2, c2 = ax.square() + ay.square(), bx.square() + by.square(), cx.square() + cy.square()
    center_u = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / safe
    center_v = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / safe
    center = torch.stack((center_u, center_v), dim=-1)
    radius = torch.linalg.vector_norm(start - center, dim=-1)
    return center, radius, determinant


def _from_flow_latent(
    latent: torch.Tensor,
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
    capacity: ProfileFlowCapacity,
) -> tuple[ProfileContinuous, torch.Tensor, dict[str, torch.Tensor]]:
    """Decode shared variables without endpoint snapping or fallback geometry."""

    vertex_slice, geometry_slice, control_slice, knot_slice, weight_slice = _flow_layout(capacity)
    vertices = latent[..., vertex_slice]
    geometry_raw = latent[..., geometry_slice]
    controls_raw = latent[..., control_slice].reshape(*latent.shape[:-1], capacity.max_nurbs_control_points, 2)
    knot_raw = latent[..., knot_slice]
    weight_raw = latent[..., weight_slice]
    geometry = torch.zeros((*masks["curve"].shape, capacity.curve_geometry_dim), dtype=latent.dtype, device=latent.device)
    controls = torch.zeros((*masks["curve"].shape, capacity.max_nurbs_control_points, 2), dtype=latent.dtype, device=latent.device)
    knots = torch.zeros((*masks["curve"].shape, capacity.max_nurbs_knots), dtype=latent.dtype, device=latent.device)
    weights = torch.zeros((*masks["curve"].shape, capacity.max_nurbs_control_points), dtype=latent.dtype, device=latent.device)
    valid = torch.ones(topology.batch_size, dtype=torch.bool, device=latent.device)
    diagnostics = {
        "minimum_line_length": torch.full((topology.batch_size,), float("inf"), device=latent.device),
        "minimum_arc_determinant": torch.full((topology.batch_size,), float("inf"), device=latent.device),
    }
    circle = masks["curve"] & topology.curve_type.eq(CIRCLE)
    geometry[..., 4:6] = geometry_raw[..., 4:6] * circle[..., None]
    geometry[..., 8] = F.softplus(geometry_raw[..., 8]) * circle
    for bi in range(topology.batch_size):
        circle_radii = geometry[..., 8][bi][circle[bi]]
        if circle_radii.numel() and (
            (~torch.isfinite(circle_radii)) | circle_radii.le(1.0e-7)
        ).any():
            valid[bi] = False
    for bi in range(topology.batch_size):
        for pi in range(int(topology.profile_count[bi])):
            for li in range(int(topology.loop_count[bi, pi])):
                ordered = _ordered_curve_indices(topology, bi, pi, li)
                for position, ci in enumerate(ordered):
                    curve_type = int(topology.curve_type[bi, pi, li, ci])
                    if curve_type in (CIRCLE,) or (
                        curve_type == NURBS and bool(topology.nurbs_periodic[bi, pi, li, ci])
                    ):
                        continue
                    next_ci = ordered[(position + 1) % len(ordered)]
                    start, end = vertices[bi, pi, li, ci], vertices[bi, pi, li, next_ci]
                    length = torch.linalg.vector_norm(end - start)
                    diagnostics["minimum_line_length"][bi] = torch.minimum(
                        diagnostics["minimum_line_length"][bi], length
                    )
                    if length <= 1.0e-7:
                        valid[bi] = False
                    if curve_type in (LINE, ARC):
                        geometry[bi, pi, li, ci, 0:2] = start
                        geometry[bi, pi, li, ci, 2:4] = end
                    if curve_type == ARC:
                        mid = geometry_raw[bi, pi, li, ci, 6:8]
                        center, radius, determinant = _circumcircle(start, mid, end)
                        geometry[bi, pi, li, ci, 4:6] = center
                        geometry[bi, pi, li, ci, 6:8] = mid
                        geometry[bi, pi, li, ci, 8] = radius
                        diagnostics["minimum_arc_determinant"][bi] = torch.minimum(
                            diagnostics["minimum_arc_determinant"][bi], determinant.abs()
                        )
                        if determinant.abs() <= 1.0e-7 or not torch.isfinite(radius) or radius <= 1.0e-7:
                            valid[bi] = False
                    elif curve_type == NURBS:
                        count = int(topology.nurbs_control_count[bi, pi, li, ci])
                        controls[bi, pi, li, ci, 0] = start
                        controls[bi, pi, li, ci, count - 1] = end
    for bi, pi, li, ci in torch.nonzero(masks["nurbs"], as_tuple=False).tolist():
        count = int(topology.nurbs_control_count[bi, pi, li, ci])
        periodic = bool(topology.nurbs_periodic[bi, pi, li, ci])
        begin, end = (0, count) if periodic else (1, count - 1)
        if end > begin:
            controls[bi, pi, li, ci, begin:end] = controls_raw[bi, pi, li, ci, begin:end]
        knot_count = int(topology.nurbs_knot_count[bi, pi, li, ci])
        degree = int(topology.nurbs_degree[bi, pi, li, ci])
        base = knot_raw[bi, pi, li, ci, 0]
        knots[bi, pi, li, ci, :knot_count] = base
        if periodic:
            increments = knot_raw[bi, pi, li, ci, 1:knot_count].square()
            knots[bi, pi, li, ci, 1:knot_count] = base + torch.cumsum(increments, dim=0)
        else:
            free_start = degree + 1
            free_end = knot_count - degree
            free_increments = knot_raw[
                bi, pi, li, ci, free_start:free_end
            ].square()
            if free_increments.numel():
                free_values = base + torch.cumsum(free_increments, dim=0)
                knots[bi, pi, li, ci, free_start:free_end] = free_values
                end_value = free_values[-1]
            else:
                # Bezier case: one positive span, parameterised by the first
                # otherwise-unused raw increment to avoid a zero knot domain.
                end_value = base + F.softplus(
                    knot_raw[bi, pi, li, ci, degree]
                ) + 1.0e-5
            knots[bi, pi, li, ci, free_end:knot_count] = end_value
        if bool(topology.nurbs_rational[bi, pi, li, ci]):
            weights[bi, pi, li, ci, :count] = F.softplus(
                weight_raw[bi, pi, li, ci, :count]
            )
    continuous = ProfileContinuous(
        geometry * masks["curve_geometry"],
        controls * masks["nurbs_control"][..., None],
        knots * masks["nurbs_knot"],
        weights * masks["nurbs_weight"],
    )
    return continuous, valid, diagnostics


def _constraint_losses(
    continuous: ProfileContinuous,
    topology: ProfileTopology,
    masks: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    # Keep an exact zero connected to the graph without reducing over values
    # that may be non-finite when a preceding numerical contract has failed.
    anchor = continuous.curve_geometry.reshape(-1)[:0].sum()
    continuity_values: list[torch.Tensor] = []
    closure_values: list[torch.Tensor] = []
    degeneracy_values: list[torch.Tensor] = []
    for bi in range(topology.batch_size):
        for pi in range(int(topology.profile_count[bi])):
            for li in range(int(topology.loop_count[bi, pi])):
                ordered = _ordered_curve_indices(topology, bi, pi, li)
                pairs = [
                    _public_curve_endpoints(continuous, topology, bi, pi, li, ci)
                    for ci in ordered
                ]
                if len(ordered) == 1 and pairs[0] is None:
                    continue
                concrete = [pair for pair in pairs if pair is not None]
                if len(concrete) != len(ordered):
                    degeneracy_values.append(anchor + 1.0)
                    continue
                for index, (_, end) in enumerate(concrete):
                    next_start = concrete[(index + 1) % len(concrete)][0]
                    value = (end - next_start).square().sum()
                    (closure_values if index == len(concrete) - 1 else continuity_values).append(value)
                for ci in ordered:
                    curve_type = int(topology.curve_type[bi, pi, li, ci])
                    if curve_type == LINE:
                        geometry = continuous.curve_geometry[bi, pi, li, ci]
                        length = torch.linalg.vector_norm(geometry[2:4] - geometry[0:2])
                        degeneracy_values.append(F.relu(1.0e-5 - length).square())
                    elif curve_type == ARC:
                        geometry = continuous.curve_geometry[bi, pi, li, ci]
                        _, _, determinant = _circumcircle(geometry[0:2], geometry[6:8], geometry[2:4])
                        degeneracy_values.append(F.relu(1.0e-6 - determinant.abs()).square())

    def mean_or_zero(values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(values).mean() if values else anchor

    radii = continuous.curve_geometry[..., 8][
        masks["curve"] & (topology.curve_type.eq(CIRCLE) | topology.curve_type.eq(ARC))
    ]
    radius_loss = F.relu(1.0e-6 - radii).square().mean() if radii.numel() else anchor
    weights = continuous.nurbs_weights[masks["nurbs_weight"]]
    weight_loss = F.relu(1.0e-6 - weights).square().mean() if weights.numel() else anchor
    knot_terms: list[torch.Tensor] = []
    for bi, pi, li, ci in torch.nonzero(masks["nurbs"], as_tuple=False).tolist():
        count = int(topology.nurbs_knot_count[bi, pi, li, ci])
        difference = (
            continuous.nurbs_knots[bi, pi, li, ci, 1:count]
            - continuous.nurbs_knots[bi, pi, li, ci, :count - 1]
        )
        knot_terms.append(F.relu(-difference).square().mean())
    return {
        "continuity": mean_or_zero(continuity_values),
        "closure": mean_or_zero(closure_values),
        "degeneracy": mean_or_zero(degeneracy_values),
        "radius_positive": radius_loss,
        "weight_positive": weight_loss,
        "knot_monotonic": mean_or_zero(knot_terms),
        # Count/degree relations are exact discrete constraints validated by
        # ProfileTopology and masked in the sampler before categorical draw.
        "occt_topology": anchor,
    }


def _cross_2d(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def _dihedral_vertex_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Shape-only vertex loss invariant to cyclic start and traversal.

    The coordinate/x0 objectives still use the unique canonical target.  This
    auxiliary term only asks whether the same closed polygon was recovered,
    so a geometrically correct intermediate prediction is not punished twice
    while it is still resolving its canonical start vertex and direction.
    """

    count = int(target.shape[0])
    variants: list[torch.Tensor] = []
    for reverse in (False, True):
        candidate = torch.flip(target, dims=(0,)) if reverse else target
        for shift in range(count):
            variants.append(torch.roll(candidate, shifts=shift, dims=0))
    errors = torch.stack(
        tuple((predicted - candidate).square().mean() for candidate in variants)
    )
    return errors.min()


def _polyline_boundary_points(
    vertices: torch.Tensor,
    *,
    samples_per_edge: int,
) -> torch.Tensor:
    count = max(int(samples_per_edge), 1)
    alpha = torch.arange(
        count, device=vertices.device, dtype=vertices.dtype
    ) / float(count)
    start = vertices[:, None, :]
    end = torch.roll(vertices, shifts=-1, dims=0)[:, None, :]
    return (
        start * (1.0 - alpha[None, :, None])
        + end * alpha[None, :, None]
    ).reshape(-1, 2)


def _proper_self_intersection_penalty(vertices: torch.Tensor) -> torch.Tensor:
    """Differentiable proper-intersection penalty for a closed polyline."""

    anchor = vertices.reshape(-1)[:0].sum()
    count = int(vertices.shape[0])
    if count < 4:
        return anchor
    values: list[torch.Tensor] = []

    def orientation(a: torch.Tensor, b: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
        edge = b - a
        ray = point - a
        scale = torch.linalg.vector_norm(edge) * torch.linalg.vector_norm(ray)
        return _cross_2d(edge, ray) / scale.clamp_min(1.0e-6)

    for left in range(count):
        left_next = (left + 1) % count
        a, b = vertices[left], vertices[left_next]
        for right in range(left + 1, count):
            right_next = (right + 1) % count
            # Adjacent edges share a legal junction and are not intersections.
            if (
                left == right
                or left_next == right
                or right_next == left
            ):
                continue
            c, d = vertices[right], vertices[right_next]
            opposite_left = F.relu(
                -orientation(a, b, c) * orientation(a, b, d)
            )
            opposite_right = F.relu(
                -orientation(c, d, a) * orientation(c, d, b)
            )
            values.append(opposite_left * opposite_right)
    return torch.stack(values).mean() if values else anchor


def _profile_shape_losses(
    predicted_latent: torch.Tensor,
    target_latent: torch.Tensor,
    topology: ProfileTopology,
    capacity: ProfileFlowCapacity,
    *,
    boundary_samples_per_edge: int,
) -> dict[str, torch.Tensor]:
    """Compare complete closed-loop geometry, not only individual numbers.

    Shared junction vertices are the authoritative representation, therefore
    these terms are exact for Line loops and provide a stable chord-level
    geometric objective for mixed Line/Arc/non-periodic-NURBS loops.  Circle
    loops have no arbitrary junction vertex and remain supervised by their
    center/radius x0 and velocity fields.
    """

    predicted_vertices = predicted_latent[..., 0:2].float()
    target_vertices = target_latent[..., 0:2].float()
    anchor = predicted_vertices.reshape(-1)[:0].sum()
    terms: dict[str, list[torch.Tensor]] = {
        "centroid": [],
        "bbox": [],
        "edge_vector": [],
        "edge_length": [],
        "signed_area": [],
        "turning_angle": [],
        "dihedral_vertex": [],
        "boundary_chamfer": [],
        "self_intersection": [],
    }
    for bi in range(topology.batch_size):
        for pi in range(int(topology.profile_count[bi])):
            for li in range(int(topology.loop_count[bi, pi])):
                ordered = _ordered_curve_indices(topology, bi, pi, li)
                if not ordered:
                    continue
                # A single Circle (or unsupported periodic NURBS) is
                # self-closed and deliberately has no arbitrary vertex.
                if len(ordered) == 1:
                    curve_type = int(topology.curve_type[bi, pi, li, ordered[0]])
                    if curve_type == CIRCLE or (
                        curve_type == NURBS
                        and bool(topology.nurbs_periodic[bi, pi, li, ordered[0]])
                    ):
                        continue
                predicted = predicted_vertices[bi, pi, li, ordered]
                target = target_vertices[bi, pi, li, ordered]
                if predicted.shape[0] < 2:
                    continue

                terms["centroid"].append(
                    F.smooth_l1_loss(predicted.mean(0), target.mean(0))
                )
                predicted_box = torch.cat(
                    (predicted.amin(0), predicted.amax(0)), dim=0
                )
                target_box = torch.cat((target.amin(0), target.amax(0)), dim=0)
                terms["bbox"].append(
                    F.smooth_l1_loss(predicted_box, target_box)
                )

                predicted_edges = torch.roll(predicted, shifts=-1, dims=0) - predicted
                target_edges = torch.roll(target, shifts=-1, dims=0) - target
                terms["edge_vector"].append(
                    F.smooth_l1_loss(predicted_edges, target_edges)
                )
                predicted_lengths = torch.linalg.vector_norm(
                    predicted_edges, dim=-1
                )
                target_lengths = torch.linalg.vector_norm(target_edges, dim=-1)
                terms["edge_length"].append(
                    F.smooth_l1_loss(predicted_lengths, target_lengths)
                )

                predicted_directions = predicted_edges / predicted_lengths[
                    :, None
                ].clamp_min(1.0e-6)
                target_directions = target_edges / target_lengths[:, None].clamp_min(
                    1.0e-6
                )
                predicted_turn = (
                    torch.roll(predicted_directions, shifts=1, dims=0)
                    * predicted_directions
                ).sum(-1)
                target_turn = (
                    torch.roll(target_directions, shifts=1, dims=0)
                    * target_directions
                ).sum(-1)
                terms["turning_angle"].append(
                    F.smooth_l1_loss(predicted_turn, target_turn)
                )
                terms["dihedral_vertex"].append(
                    _dihedral_vertex_loss(predicted, target)
                )

                line_only = all(
                    int(topology.curve_type[bi, pi, li, ci]) == LINE
                    for ci in ordered
                )
                if line_only:
                    # Shoelace area and straight-segment intersection are
                    # exact only for Line loops.  Arc/NURBS curvature remains
                    # supervised by its typed continuous x0/velocity fields.
                    predicted_area = 0.5 * _cross_2d(
                        predicted, torch.roll(predicted, shifts=-1, dims=0)
                    ).sum()
                    target_area = 0.5 * _cross_2d(
                        target, torch.roll(target, shifts=-1, dims=0)
                    ).sum()
                    terms["signed_area"].append(
                        F.smooth_l1_loss(predicted_area, target_area)
                    )
                    predicted_boundary = _polyline_boundary_points(
                        predicted,
                        samples_per_edge=boundary_samples_per_edge,
                    )
                    target_boundary = _polyline_boundary_points(
                        target,
                        samples_per_edge=boundary_samples_per_edge,
                    )
                    distance = torch.cdist(
                        predicted_boundary, target_boundary, p=2
                    ).square()
                    terms["boundary_chamfer"].append(
                        0.5
                        * (
                            distance.amin(dim=1).mean()
                            + distance.amin(dim=0).mean()
                        )
                    )
                    terms["self_intersection"].append(
                        _proper_self_intersection_penalty(predicted)
                    )

    return {
        name: torch.stack(values).mean() if values else anchor
        for name, values in terms.items()
    }


class ProfileSketchFlow(nn.Module):
    def __init__(
        self,
        capacity: ProfileFlowCapacity,
        *,
        geometry_fsq: ProfileGeometryFSQ,
        hidden_dim: int,
        heads: int = 4,
        dropout: float = 0.05,
        delta_tokens: int = 4,
        allowed_curve_types: tuple[str, ...] | list[str] = DEFAULT_PROFILE_CURVE_TYPES,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.capacity, self.hidden_dim = capacity, hidden_dim
        self.geometry_fsq = geometry_fsq
        self.allowed_curve_types = _normalize_curve_type_whitelist(allowed_curve_types)
        if "NurbsCurve3D" in self.allowed_curve_types:
            raise ValueError(
                "Profile geometry FSQ v1 does not permit NurbsCurve3D at model input; "
                "use the formal adaptive-polyline preprocessing contract"
            )
        allowed_type_ids = tuple(
            CURVE_TYPE_NAME_TO_ID[name] for name in self.allowed_curve_types
        )
        allowed_mask = torch.zeros(capacity.curve_type_count, dtype=torch.bool)
        local_to_global = torch.tensor(allowed_type_ids, dtype=torch.long)
        global_to_local = torch.full(
            (capacity.curve_type_count,), -1, dtype=torch.long
        )
        for local_id, global_id in enumerate(allowed_type_ids):
            allowed_mask[global_id] = True
            global_to_local[global_id] = local_id
        self.register_buffer("allowed_curve_type_mask", allowed_mask, persistent=True)
        self.register_buffer("curve_type_local_to_global", local_to_global, persistent=True)
        self.register_buffer("curve_type_global_to_local", global_to_local, persistent=True)
        self.condition_fusion = _ConditionFusion(hidden_dim, heads, dropout, delta_tokens)
        self.topology_flow = ProfileTopologyFlow(
            capacity,
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout,
            curve_type_output_count=len(allowed_type_ids),
        )
        self.geometry_code_flow = ProfileGeometryCodeFlow(
            capacity, geometry_fsq, hidden_dim=hidden_dim, dropout=dropout
        )
        self.geometry_flow = ProfileGeometryFlow(
            capacity, geometry_fsq, hidden_dim=hidden_dim, dropout=dropout
        )

    def _fuse(self, condition: ProfileFlowCondition) -> tuple[torch.Tensor, torch.Tensor]:
        condition.validate(self.hidden_dim)
        return self.condition_fusion(condition)

    def _validate_curve_type_whitelist(self, topology: ProfileTopology) -> None:
        curve_mask = topology.valid_masks(self.capacity)["curve"]
        allowed = self.allowed_curve_type_mask.to(topology.curve_type.device)
        invalid = curve_mask & ~allowed[topology.curve_type.clamp(0, self.capacity.curve_type_count - 1)]
        if invalid.any():
            invalid_ids = torch.unique(topology.curve_type[invalid]).detach().cpu().tolist()
            invalid_names = [
                name
                for name, type_id in CURVE_TYPE_NAME_TO_ID.items()
                if type_id in invalid_ids
            ]
            raise ValueError(
                "profile target contains curve types outside allowed_curve_types "
                f"{list(self.allowed_curve_types)}: {invalid_names}"
            )

    def _integrate_geometry_velocity(
        self,
        initial_state: torch.Tensor,
        curve_context: torch.Tensor,
        active_mask: torch.Tensor,
        geometry_codes: torch.Tensor,
        interval_features: torch.Tensor,
        *,
        steps: int,
    ) -> torch.Tensor:
        """Integrate the same velocity field used by deployment sampling.

        This method intentionally has no ``no_grad`` decorator: training calls
        it to backpropagate through a complete noise-to-profile trajectory,
        while ``sample`` invokes it inside its own no-grad context.
        """

        count = int(steps)
        if count <= 0:
            raise ValueError("profile geometry integration steps must be positive")
        state = initial_state * active_mask.to(initial_state.dtype)
        dt = 1.0 / float(count)
        for index in range(count):
            tau = torch.full(
                (state.shape[0],),
                index * dt,
                dtype=torch.float32,
                device=state.device,
            )
            velocity = self.geometry_flow(
                state,
                tau,
                curve_context,
                active_mask,
                geometry_codes,
                interval_features,
            )
            state = _bounded_profile_residual_step(
                state,
                velocity,
                active_mask,
                dt=dt,
                maximum_latent=self.geometry_fsq.maximum_latent,
            )
        return state

    def compute_loss(
        self,
        target_tensors: Mapping[str, torch.Tensor],
        geometry_memory: torch.Tensor,
        memory_mask: torch.Tensor,
        action_context: torch.Tensor,
        pointer_context: torch.Tensor,
        state_tokens: torch.Tensor,
        delta_context: torch.Tensor,
        delta_mask: torch.Tensor | None = None,
        **loss_kwargs: object,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        topology = topology_from_schema_tensors(target_tensors, self.capacity)
        continuous = continuous_from_schema_tensors(target_tensors, topology, self.capacity)
        if delta_mask is None:
            delta_mask = torch.ones(delta_context.shape[:2], dtype=torch.bool, device=delta_context.device)
        condition = ProfileFlowCondition(
            geometry_memory=geometry_memory,
            geometry_memory_mask=memory_mask,
            action_embedding=action_context,
            pointer_embedding=pointer_context,
            state_tokens=state_tokens,
            delta_features=delta_context,
            delta_mask=delta_mask,
        )
        return self.compute_losses(condition, topology, continuous, **loss_kwargs)

    def compute_losses(
        self,
        condition: ProfileFlowCondition,
        topology: ProfileTopology,
        continuous: ProfileContinuous,
        *,
        topology_weight: float = 1.0,
        geometry_weight: float = 1.0,
        geometry_fsq_weight: float = 1.0,
        geometry_fsq_ordinal_weight: float = 0.0,
        geometry_fsq_class_balance_power: float = 0.0,
        geometry_fsq_class_balance_max_weight: float = 1.0,
        geometry_fsq_topk_boundary: int = 8,
        geometry_fsq_topk_margin: float = 0.0,
        geometry_fsq_topk_margin_weight: float = 0.0,
        geometry_fsq_tolerance_bins: int = 0,
        geometry_fsq_tolerance_nll_weight: float = 0.0,
        geometry_fsq_tolerance_boundary_weight: float = 0.0,
        geometry_fsq_diversity_weight: float = 0.0,
        geometry_fsq_diversity_candidates: int = 3,
        geometry_fsq_diversity_max_logit_gap: float = 1.5,
        geometry_residual_weight: float = 1.0,
        cell_consistency_weight: float = 1.0,
        local_endpoint_weight: float = 0.25,
        clean_endpoint_weight: float = 0.5,
        rollout_endpoint_weight: float = 0.25,
        constraint_weight: float = 0.1,
        shape_weight: float = 0.25,
        shape_centroid_weight: float = 1.0,
        shape_bbox_weight: float = 1.0,
        shape_edge_vector_weight: float = 0.5,
        shape_edge_length_weight: float = 1.0,
        shape_signed_area_weight: float = 0.5,
        shape_turning_angle_weight: float = 0.25,
        shape_dihedral_vertex_weight: float = 0.25,
        shape_boundary_chamfer_weight: float = 1.0,
        shape_self_intersection_weight: float = 0.1,
        rollout_steps: int = 4,
        boundary_samples_per_edge: int = 4,
        recall_set_active: bool = False,
        residual_branch_count: int = 1,
        residual_best_of_k_temperature: float = 0.1,
        residual_best_of_k_weight: float = 0.0,
        residual_diversity_weight: float = 0.0,
        residual_diversity_margin: float = 0.04,
        anti_drift_weight: float = 0.0,
        anti_drift_step_fraction: float = 0.2,
        tau_topology: torch.Tensor | None = None,
        tau_geometry_fsq: torch.Tensor | None = None,
        tau_geometry: torch.Tensor | None = None,
        geometry_noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        weights = {
            "topology_weight": topology_weight,
            "geometry_weight": geometry_weight,
            "geometry_fsq_weight": geometry_fsq_weight,
            "geometry_fsq_ordinal_weight": geometry_fsq_ordinal_weight,
            "geometry_fsq_class_balance_power": (
                geometry_fsq_class_balance_power
            ),
            "geometry_fsq_class_balance_max_weight": (
                geometry_fsq_class_balance_max_weight
            ),
            "geometry_fsq_topk_margin": geometry_fsq_topk_margin,
            "geometry_fsq_topk_margin_weight": geometry_fsq_topk_margin_weight,
            "geometry_fsq_tolerance_nll_weight": (
                geometry_fsq_tolerance_nll_weight
            ),
            "geometry_fsq_tolerance_boundary_weight": (
                geometry_fsq_tolerance_boundary_weight
            ),
            "geometry_fsq_diversity_weight": geometry_fsq_diversity_weight,
            "geometry_fsq_diversity_max_logit_gap": (
                geometry_fsq_diversity_max_logit_gap
            ),
            "geometry_residual_weight": geometry_residual_weight,
            "cell_consistency_weight": cell_consistency_weight,
            "local_endpoint_weight": local_endpoint_weight,
            "clean_endpoint_weight": clean_endpoint_weight,
            "rollout_endpoint_weight": rollout_endpoint_weight,
            "constraint_weight": constraint_weight,
            "shape_weight": shape_weight,
            "shape_centroid_weight": shape_centroid_weight,
            "shape_bbox_weight": shape_bbox_weight,
            "shape_edge_vector_weight": shape_edge_vector_weight,
            "shape_edge_length_weight": shape_edge_length_weight,
            "shape_signed_area_weight": shape_signed_area_weight,
            "shape_turning_angle_weight": shape_turning_angle_weight,
            "shape_dihedral_vertex_weight": shape_dihedral_vertex_weight,
            "shape_boundary_chamfer_weight": shape_boundary_chamfer_weight,
            "shape_self_intersection_weight": shape_self_intersection_weight,
            "residual_best_of_k_temperature": residual_best_of_k_temperature,
            "residual_best_of_k_weight": residual_best_of_k_weight,
            "residual_diversity_weight": residual_diversity_weight,
            "residual_diversity_margin": residual_diversity_margin,
            "anti_drift_weight": anti_drift_weight,
        }
        for name, value in weights.items():
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if int(rollout_steps) <= 0:
            raise ValueError("rollout_steps must be positive")
        if int(geometry_fsq_topk_boundary) <= 0:
            raise ValueError("geometry_fsq_topk_boundary must be positive")
        if int(geometry_fsq_tolerance_bins) < 0:
            raise ValueError("geometry_fsq_tolerance_bins cannot be negative")
        if int(geometry_fsq_diversity_candidates) <= 1:
            raise ValueError("geometry_fsq_diversity_candidates must exceed one")
        if int(residual_branch_count) <= 0:
            raise ValueError("residual_branch_count must be positive")
        if int(boundary_samples_per_edge) <= 0:
            raise ValueError("boundary_samples_per_edge must be positive")
        if not 0.0 < float(anti_drift_step_fraction) < 1.0:
            raise ValueError("anti_drift_step_fraction must be in (0,1)")
        topology.validate(self.capacity)
        self._validate_curve_type_whitelist(topology)
        memory, memory_mask = self._fuse(condition)
        masks = topology.valid_masks(self.capacity)
        _validate_continuous(continuous, masks, self.capacity)
        batch, device = topology.batch_size, topology.profile_count.device
        tau_topology = (torch.rand(batch, device=device) if tau_topology is None else tau_topology.to(device)).clamp(1e-4, 1 - 1e-4)
        noisy, masked = self._corrupt(topology, tau_topology)
        output = self.topology_flow(noisy, tau_topology, memory, memory_mask)
        valid = {
            "profile_count": torch.ones_like(topology.profile_count, dtype=torch.bool),
            "loop_count": masks["profile"],
            "loop_role": masks["loop"],
            "curve_count": masks["loop"],
            "curve_type": masks["curve"],
            "curve_order": masks["curve"],
            "curve_normal_sign": masks["sign"],
            "nurbs_degree": masks["nurbs"],
            "nurbs_rational": masks["nurbs"],
            "nurbs_periodic": masks["nurbs"],
            "nurbs_control_count": masks["nurbs"],
            "nurbs_knot_count": masks["nurbs"],
        }
        losses: dict[str, torch.Tensor] = {}
        for name, target in topology.tensors().items():
            logits = output[f"{name}_logits"]
            active = masked[name] & valid[name]
            if name == "curve_type":
                target = self.curve_type_global_to_local[target]
                if (target[valid[name]] < 0).any():
                    raise AssertionError("curve whitelist validation did not map an active target")
            losses[name] = _masked_cross_entropy_or_zero(logits, target, active)
        topology_loss = torch.stack(tuple(losses.values())).sum()
        clean = self.topology_flow(topology.tensors(), torch.ones(batch, device=device), memory, memory_mask)
        target_values, geometry_active = _to_profile_geometry_slots(
            continuous, topology, masks, self.capacity
        )
        if not geometry_active.flatten(1).any(1).all():
            raise ValueError(
                "each profile training sample needs active continuous geometry"
            )
        encoded_geometry = self.geometry_fsq.encode_torch(
            target_values,
            PROFILE_GEOMETRY_SLOT_KINDS,
            geometry_active,
        )
        target_codes = encoded_geometry.codes
        target_residual = encoded_geometry.residual_latent
        interval_features = encoded_geometry.interval_features

        # The geometry code is its own learned absorbing CTMC.  During
        # training the residual branch is teacher-forced with the clean code;
        # inference instead conditions it on the sampled code below.
        tau_geometry_fsq = (
            torch.rand(batch, device=device)
            if tau_geometry_fsq is None
            else tau_geometry_fsq.to(device)
        ).clamp(1.0e-4, 1.0 - 1.0e-4)
        noisy_codes, code_masked = self._corrupt_geometry_codes(
            target_codes, geometry_active, tau_geometry_fsq
        )
        code_prediction = self.geometry_code_flow.predict(
            noisy_codes,
            tau_geometry_fsq,
            clean["curve_hidden"],
            geometry_active,
        )
        code_indices = tuple(code_prediction.active_indices.unbind(1))
        sparse_target_codes = target_codes[code_indices]
        sparse_masked = code_masked[code_indices]
        code_losses = geometry_code_training_losses(
            code_prediction.logits,
            sparse_target_codes,
            sparse_masked,
            code_prediction.active_indices[:, 4],
            bin_count=self.geometry_fsq.bin_count,
            ordinal_weight=float(geometry_fsq_ordinal_weight),
            class_balance_power=float(geometry_fsq_class_balance_power),
            class_balance_max_weight=float(
                geometry_fsq_class_balance_max_weight
            ),
            topk_boundary=int(geometry_fsq_topk_boundary),
            topk_margin=float(geometry_fsq_topk_margin),
            topk_margin_weight=float(geometry_fsq_topk_margin_weight),
            tolerance_bins=int(geometry_fsq_tolerance_bins),
            tolerance_nll_weight=float(geometry_fsq_tolerance_nll_weight),
            tolerance_boundary_weight=float(
                geometry_fsq_tolerance_boundary_weight
            ),
            diversity_weight=float(geometry_fsq_diversity_weight),
            diversity_candidates=int(geometry_fsq_diversity_candidates),
            diversity_max_logit_gap=float(
                geometry_fsq_diversity_max_logit_gap
            ),
        )
        code_loss = code_losses["total"]
        code_accuracy = code_losses["accuracy"]

        maximum = float(self.geometry_fsq.maximum_latent)
        if geometry_noise is None:
            numerical = _profile_residual_numerical_bound(
                target_residual, maximum
            )
            noise = (2.0 * torch.rand_like(target_residual) - 1.0) * numerical
        else:
            noise = geometry_noise.to(target_residual)
            if noise.shape != target_residual.shape:
                raise ValueError("geometry_noise must match the five-slot residual latent")
            if noise[geometry_active].abs().ge(maximum).any():
                raise ValueError("geometry_noise lies outside the finite FSQ residual domain")
        noise = noise * geometry_active.to(target_residual.dtype)
        tau_geometry = (torch.rand(batch, device=device) if tau_geometry is None else tau_geometry.to(device)).clamp(0, 1)
        tau_view = tau_geometry[:, None, None, None, None]
        state = (1 - tau_view) * noise + tau_view * target_residual
        target_velocity = (target_residual - noise) * geometry_active
        prediction = self.geometry_flow.predict(
            state,
            tau_geometry,
            clean["curve_hidden"],
            geometry_active,
            target_codes,
            interval_features,
        )
        velocity_loss = F.mse_loss(
            prediction.velocity[geometry_active].float(),
            target_velocity[geometry_active].float(),
        )
        local_endpoint = state + (1 - tau_view) * prediction.velocity
        local_endpoint_loss = F.smooth_l1_loss(
            local_endpoint[geometry_active].float(),
            target_residual[geometry_active].float(),
        )
        clean_endpoint_loss = F.smooth_l1_loss(
            prediction.clean_endpoint[geometry_active].float(),
            target_residual[geometry_active].float(),
        )

        anti_drift_loss = prediction.velocity[geometry_active].sum() * 0.0
        if float(anti_drift_weight) > 0.0:
            # Build a state that the model itself has moved off the ideal
            # interpolation path.  The first step is detached so this loss
            # teaches recovery from drift instead of rewarding the model for
            # manufacturing an easy perturbation.
            anti_step = float(anti_drift_step_fraction)
            anti_tau = tau_geometry * (1.0 - anti_step)
            anti_tau_view = anti_tau[:, None, None, None, None]
            anti_state = (
                (1.0 - anti_tau_view) * noise
                + anti_tau_view * target_residual
            )
            anti_initial = self.geometry_flow.predict(
                anti_state,
                anti_tau,
                clean["curve_hidden"],
                geometry_active,
                target_codes,
                interval_features,
            )
            drifted_state = _bounded_profile_residual_step(
                anti_state,
                anti_initial.velocity.detach(),
                geometry_active,
                dt=anti_step,
                maximum_latent=self.geometry_fsq.maximum_latent,
            )
            drifted_tau = anti_tau + anti_step
            recovery_prediction = self.geometry_flow.predict(
                drifted_state,
                drifted_tau,
                clean["curve_hidden"],
                geometry_active,
                target_codes,
                interval_features,
            )
            recovery_tau_view = drifted_tau[:, None, None, None, None]
            recovery_endpoint = drifted_state + (
                1.0 - recovery_tau_view
            ) * recovery_prediction.velocity
            anti_drift_loss = F.smooth_l1_loss(
                recovery_endpoint[geometry_active].float(),
                target_residual[geometry_active].float(),
            )

        # This is a genuine differentiable ODE rollout from the same noise and
        # through the same velocity field used at inference.  It is not a
        # one-step regression surrogate.
        rollout_endpoint = self._integrate_geometry_velocity(
            noise,
            clean["curve_hidden"],
            geometry_active,
            target_codes,
            interval_features,
            steps=int(rollout_steps),
        )
        residual_branches = [rollout_endpoint]
        if bool(recall_set_active) and int(residual_branch_count) > 1:
            for _ in range(int(residual_branch_count) - 1):
                branch_noise = (
                    (2.0 * torch.rand_like(target_residual) - 1.0)
                    * numerical
                    * geometry_active.to(target_residual.dtype)
                )
                residual_branches.append(
                    self._integrate_geometry_velocity(
                        branch_noise,
                        clean["curve_hidden"],
                        geometry_active,
                        target_codes,
                        interval_features,
                        steps=int(rollout_steps),
                    )
                )
        stacked_residual_branches = torch.stack(residual_branches, dim=1)
        residual_branch_errors = branch_endpoint_errors(
            stacked_residual_branches,
            target_residual,
            geometry_active,
        )
        residual_best_of_k_loss = normalised_soft_best_of_k(
            residual_branch_errors,
            temperature=float(residual_best_of_k_temperature),
        )
        residual_branch_diversity_loss = branch_diversity_loss(
            stacked_residual_branches,
            geometry_active,
            margin=float(residual_diversity_margin),
        )
        rollout_endpoint_loss = F.smooth_l1_loss(
            rollout_endpoint[geometry_active].float(),
            target_residual[geometry_active].float(),
        )

        clean_values = self.geometry_fsq.decode_latent_torch(
            target_codes,
            prediction.clean_endpoint,
            PROFILE_GEOMETRY_SLOT_KINDS,
            geometry_active,
        )
        rollout_values = self.geometry_fsq.decode_latent_torch(
            target_codes,
            rollout_endpoint,
            PROFILE_GEOMETRY_SLOT_KINDS,
            geometry_active,
        )
        decoded_rollout, _, _, rollout_packed = _profile_geometry_slots_to_continuous(
            rollout_values, geometry_active, topology, masks, self.capacity
        )
        constraint_losses = _constraint_losses(decoded_rollout, topology, masks)
        constraint_loss = torch.stack(tuple(constraint_losses.values())).sum()

        lower = interval_features[..., 0]
        upper = interval_features[..., 2]
        cell_consistency_loss = (
            F.relu(lower[geometry_active] - clean_values[geometry_active]).square().mean()
            + F.relu(clean_values[geometry_active] - upper[geometry_active]).square().mean()
        )

        clean_packed = _profile_geometry_slots_to_packed_latent(
            clean_values, geometry_active, topology, masks, self.capacity
        )
        target_packed = _profile_geometry_slots_to_packed_latent(
            target_values, geometry_active, topology, masks, self.capacity
        )

        clean_shape_losses = _profile_shape_losses(
            clean_packed,
            target_packed,
            topology,
            self.capacity,
            boundary_samples_per_edge=int(boundary_samples_per_edge),
        )
        rollout_shape_losses = _profile_shape_losses(
            rollout_packed,
            target_packed,
            topology,
            self.capacity,
            boundary_samples_per_edge=int(boundary_samples_per_edge),
        )
        shape_weights = {
            "centroid": float(shape_centroid_weight),
            "bbox": float(shape_bbox_weight),
            "edge_vector": float(shape_edge_vector_weight),
            "edge_length": float(shape_edge_length_weight),
            "signed_area": float(shape_signed_area_weight),
            "turning_angle": float(shape_turning_angle_weight),
            "dihedral_vertex": float(shape_dihedral_vertex_weight),
            "boundary_chamfer": float(shape_boundary_chamfer_weight),
            "self_intersection": float(shape_self_intersection_weight),
        }
        clean_shape_loss = torch.stack(
            tuple(
                shape_weights[name] * value
                for name, value in clean_shape_losses.items()
            )
        ).sum()
        rollout_shape_loss = torch.stack(
            tuple(
                shape_weights[name] * value
                for name, value in rollout_shape_losses.items()
            )
        ).sum()
        shape_loss = 0.5 * (clean_shape_loss + rollout_shape_loss)
        residual_loss = (
            velocity_loss
            + float(local_endpoint_weight) * local_endpoint_loss
            + float(clean_endpoint_weight) * clean_endpoint_loss
            + float(rollout_endpoint_weight) * rollout_endpoint_loss
            + float(constraint_weight) * constraint_loss
            + float(shape_weight) * shape_loss
            + float(residual_best_of_k_weight) * residual_best_of_k_loss
            + float(residual_diversity_weight)
            * residual_branch_diversity_loss
            + float(anti_drift_weight) * anti_drift_loss
        )
        geometry_loss = (
            float(geometry_fsq_weight) * code_loss
            + float(geometry_residual_weight) * residual_loss
            + float(cell_consistency_weight) * cell_consistency_loss
        )
        total = float(topology_weight) * topology_loss + float(geometry_weight) * geometry_loss
        metrics = {f"loss_profile_{name}": value.detach() for name, value in losses.items()}
        metrics.update({
            "loss_profile_topology": topology_loss.detach(),
            "loss_profile_geometry_fsq_code": code_loss.detach(),
            "loss_profile_geometry_fsq_cross_entropy": (
                code_losses["cross_entropy"].detach()
            ),
            "loss_profile_geometry_fsq_ordinal_w1": (
                code_losses["ordinal_w1"].detach()
            ),
            "acc_profile_geometry_fsq_code": code_accuracy.detach(),
            "acc_profile_geometry_fsq_top3": (
                code_losses["top3_accuracy"].detach()
            ),
            "acc_profile_geometry_fsq_top5": (
                code_losses["top5_accuracy"].detach()
            ),
            "acc_profile_geometry_fsq_top8": (
                code_losses["top8_accuracy"].detach()
            ),
            "acc_profile_geometry_fsq_top12": (
                code_losses["top12_accuracy"].detach()
            ),
            "loss_profile_geometry_fsq_topk_boundary": (
                code_losses["topk_boundary_margin"].detach()
            ),
            "loss_profile_geometry_fsq_tolerance_set_nll": (
                code_losses["tolerance_set_nll"].detach()
            ),
            "loss_profile_geometry_fsq_tolerance_boundary": (
                code_losses["tolerance_boundary_margin"].detach()
            ),
            "loss_profile_geometry_fsq_tolerance_diversity": (
                code_losses["tolerance_diversity"].detach()
            ),
            "recall_profile_geometry_fsq_tolerance_at3": (
                code_losses["tolerance_recall_at3"].detach()
            ),
            "acc_profile_geometry_fsq_within_1": (
                code_losses["within_1"].detach()
            ),
            "acc_profile_geometry_fsq_within_2": (
                code_losses["within_2"].detach()
            ),
            "acc_profile_geometry_fsq_within_4": (
                code_losses["within_4"].detach()
            ),
            "profile_geometry_fsq_mean_abs_bin_error": (
                code_losses["mean_abs_bin_error"].detach()
            ),
            "profile_geometry_fsq_mean_abs_bin_error_fraction": (
                code_losses["mean_abs_bin_error_fraction"].detach()
            ),
            "profile_geometry_fsq_far_error_rate": (
                code_losses["far_error_rate"].detach()
            ),
            "profile_geometry_fsq_reference_far_error_rate": (
                code_losses["reference_far_error_rate"].detach()
            ),
            "loss_profile_geometry_velocity": velocity_loss.detach(),
            "loss_profile_geometry_local_endpoint": local_endpoint_loss.detach(),
            "loss_profile_geometry_clean_endpoint": clean_endpoint_loss.detach(),
            "loss_profile_geometry_rollout_endpoint": rollout_endpoint_loss.detach(),
            "loss_profile_geometry_anti_drift": anti_drift_loss.detach(),
            "loss_profile_geometry_residual_best_of_k": (
                residual_best_of_k_loss.detach()
            ),
            "loss_profile_geometry_residual_diversity": (
                residual_branch_diversity_loss.detach()
            ),
            "profile_geometry_residual_best_branch_error": (
                residual_branch_errors.min(dim=1).values.mean().detach()
            ),
            "profile_geometry_residual_mean_branch_error": (
                residual_branch_errors.mean().detach()
            ),
            "profile_geometry_residual_branch_count": torch.as_tensor(
                len(residual_branches), device=device
            ),
            "loss_profile_geometry_constraints": constraint_loss.detach(),
            "loss_profile_geometry_clean_shape": clean_shape_loss.detach(),
            "loss_profile_geometry_rollout_shape": rollout_shape_loss.detach(),
            "loss_profile_geometry_shape": shape_loss.detach(),
            "loss_profile_geometry_residual": residual_loss.detach(),
            "loss_profile_geometry_cell_consistency": cell_consistency_loss.detach(),
            "loss_profile_geometry": geometry_loss.detach(),
            "loss_profile_total": total.detach(),
        })
        metrics.update({
            f"loss_profile_{name}": value.detach()
            for name, value in constraint_losses.items()
        })
        metrics.update({
            f"loss_profile_shape_clean_{name}": value.detach()
            for name, value in clean_shape_losses.items()
        })
        metrics.update({
            f"loss_profile_shape_rollout_{name}": value.detach()
            for name, value in rollout_shape_losses.items()
        })
        return total, metrics

    def _corrupt(self, topology: ProfileTopology, tau: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        cap, clean, masks = self.capacity, topology.tensors(), topology.valid_masks(self.capacity)
        noisy = {name: torch.full_like(value, cap.mask_tokens[name]) for name, value in clean.items()}
        reveal: dict[str, torch.Tensor] = {}
        reveal["profile_count"] = torch.rand_like(tau) < tau
        noisy["profile_count"] = torch.where(reveal["profile_count"], clean["profile_count"], noisy["profile_count"])
        reveal["loop_count"] = (torch.rand(clean["loop_count"].shape, device=tau.device) < tau[:, None]) & masks["profile"] & reveal["profile_count"][:, None]
        noisy["loop_count"] = torch.where(reveal["loop_count"], clean["loop_count"], noisy["loop_count"])
        parent_loop = masks["loop"] & reveal["loop_count"][:, :, None]
        for name in ("loop_role", "curve_count"):
            reveal[name] = (torch.rand(clean[name].shape, device=tau.device) < tau[:, None, None]) & parent_loop
            noisy[name] = torch.where(reveal[name], clean[name], noisy[name])
        parent_curve = masks["curve"] & reveal["curve_count"][:, :, :, None]
        for name in ("curve_type", "curve_order", "curve_normal_sign"):
            valid = masks["sign"] if name == "curve_normal_sign" else masks["curve"]
            reveal[name] = (torch.rand(clean[name].shape, device=tau.device) < tau[:, None, None, None]) & parent_curve & valid
            noisy[name] = torch.where(reveal[name], clean[name], noisy[name])
        parent_nurbs = masks["nurbs"] & reveal["curve_type"] & clean["curve_type"].eq(NURBS)
        for name in ("nurbs_degree", "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count"):
            reveal[name] = (torch.rand(clean[name].shape, device=tau.device) < tau[:, None, None, None]) & parent_nurbs
            noisy[name] = torch.where(reveal[name], clean[name], noisy[name])
        valid = {
            "profile_count": torch.ones_like(clean["profile_count"], dtype=torch.bool),
            "loop_count": masks["profile"], "loop_role": masks["loop"], "curve_count": masks["loop"],
            "curve_type": masks["curve"], "curve_order": masks["curve"], "curve_normal_sign": masks["sign"],
            "nurbs_degree": masks["nurbs"], "nurbs_rational": masks["nurbs"], "nurbs_periodic": masks["nurbs"],
            "nurbs_control_count": masks["nurbs"], "nurbs_knot_count": masks["nurbs"],
        }
        masked = {name: valid[name] & ~reveal[name] for name in clean}
        any_masked = torch.zeros(topology.batch_size, dtype=torch.bool, device=tau.device)
        for value in masked.values():
            any_masked |= value.reshape(topology.batch_size, -1).any(1)
        for row in torch.nonzero(~any_masked, as_tuple=False).flatten().tolist():
            for name in clean:
                noisy[name][row].fill_(cap.mask_tokens[name])
                masked[name][row] = valid[name][row]
        return noisy, masked

    def _corrupt_geometry_codes(
        self,
        clean_codes: torch.Tensor,
        active_mask: torch.Tensor,
        tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Absorbing-mask corruption for the learned coarse geometry CTMC."""

        if clean_codes.shape != active_mask.shape or clean_codes.shape[0] != tau.shape[0]:
            raise ValueError("Profile geometry code corruption shape mismatch")
        if clean_codes.dtype != torch.long or active_mask.dtype != torch.bool:
            raise ValueError("Profile geometry code corruption dtype mismatch")
        tau_view = tau.view(tau.shape[0], *([1] * (clean_codes.ndim - 1)))
        reveal = (torch.rand(clean_codes.shape, device=clean_codes.device) < tau_view) & active_mask
        noisy = torch.zeros_like(clean_codes)
        noisy[active_mask] = self.geometry_fsq.mask_token
        noisy = torch.where(reveal, clean_codes, noisy)
        masked = active_mask & ~reveal
        for row in torch.nonzero(~masked.flatten(1).any(1), as_tuple=False).flatten().tolist():
            indices = torch.nonzero(active_mask[row], as_tuple=False)
            if indices.numel() == 0:
                raise ValueError("each Profile needs at least one active geometry code")
            chosen = indices[torch.randint(indices.shape[0], (1,), device=indices.device).item()]
            index = (row, *chosen.tolist())
            noisy[index] = self.geometry_fsq.mask_token
            masked[index] = True
        return noisy, masked

    @torch.no_grad()
    def sample_topology(
        self,
        condition: ProfileFlowCondition,
        *,
        topology_steps: int = 12,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> tuple[ProfileTopology, torch.Tensor]:
        """Sample only the structured Profile topology CTMC.

        This explicit boundary lets inference branch on topology before it
        expands geometry-code and continuous-residual descendants.  It is a
        trajectory sampler, not an exact enumerator of the structured CTMC.
        """

        memory, memory_mask = self._fuse(condition)
        generator = torch.Generator(device=memory.device).manual_seed(int(seed))
        return self._sample_topology_from_memory(
            memory,
            memory_mask,
            topology_steps=topology_steps,
            temperature=temperature,
            generator=generator,
        )

    @torch.no_grad()
    def sample(
        self,
        condition: ProfileFlowCondition,
        *,
        topology_steps: int = 12,
        geometry_fsq_steps: int = 12,
        geometry_fsq_beam_width: int = 1,
        geometry_fsq_beam_rank: int = 0,
        geometry_residual_steps: int = 16,
        geometry_attempts: int = 8,
        temperature: float = 1.0,
        seed: int = 0,
        topology_override: ProfileTopology | None = None,
        topology_log_probability_override: torch.Tensor | None = None,
        online_trace: dict | None = None,
    ) -> ProfileFlowSample:
        memory, memory_mask = self._fuse(condition)
        batch, device = memory.shape[0], memory.device
        generator = torch.Generator(device=device).manual_seed(int(seed))
        if topology_override is None:
            if topology_log_probability_override is not None:
                raise ValueError(
                    "topology_log_probability_override requires topology_override"
                )
            topology, topology_logp = self._sample_topology_from_memory(
                memory,
                memory_mask,
                topology_steps=topology_steps,
                temperature=temperature,
                generator=generator,
            )
        else:
            topology_override.validate(self.capacity)
            self._validate_curve_type_whitelist(topology_override)
            if topology_override.batch_size != batch:
                raise ValueError("Profile topology override batch differs from condition")
            topology = topology_override
            if topology_log_probability_override is None:
                topology_logp = torch.zeros(batch, device=device)
            else:
                if topology_log_probability_override.shape != (batch,):
                    raise ValueError(
                        "Profile topology override log probability must be [batch]"
                    )
                topology_logp = topology_log_probability_override.to(device)
        masks = topology.valid_masks(self.capacity)
        context = self.topology_flow(topology.tensors(), torch.ones(batch, device=device), memory, memory_mask)
        geometry_active = _profile_geometry_slot_mask_from_topology(
            topology, masks, self.capacity
        )
        geometry_codes = torch.zeros_like(geometry_active, dtype=torch.long)
        geometry_codes[geometry_active] = self.geometry_fsq.mask_token
        geometry_code_logp = torch.zeros(batch, device=device)
        code_beam_width = int(geometry_fsq_beam_width)
        code_beam_rank = int(geometry_fsq_beam_rank)
        if code_beam_width <= 0 or not 0 <= code_beam_rank < code_beam_width:
            raise ValueError("Profile FSQ beam rank lies outside its beam width")
        if code_beam_width > 1:
            code_prediction = self.geometry_code_flow.predict(
                geometry_codes,
                torch.zeros(batch, device=device),
                context["curve_hidden"],
                geometry_active,
            )
            for row in range(batch):
                selected = code_prediction.active_indices[:, 0].eq(row)
                row_indices = code_prediction.active_indices[selected]
                row_codes, row_scores = factorized_topk_codes(
                    code_prediction.logits[selected]
                    / max(float(temperature), 1.0e-4),
                    code_beam_width,
                )
                geometry_codes[tuple(row_indices.unbind(1))] = row_codes[
                    code_beam_rank
                ]
                geometry_code_logp[row] = row_scores[code_beam_rank]
        else:
            code_steps = max(int(geometry_fsq_steps), 1)
            for index in range(code_steps):
                t0, t1 = index / code_steps, (index + 1) / code_steps
                code_prediction = self.geometry_code_flow.predict(
                    geometry_codes,
                    torch.full((batch,), t0, device=device),
                    context["curve_hidden"],
                    geometry_active,
                )
                indices = code_prediction.active_indices
                index_tuple = tuple(indices.unbind(1))
                still_masked = geometry_codes[index_tuple].eq(
                    self.geometry_fsq.mask_token
                )
                hazard = min(
                    1.0, (t1 - t0) / max(1.0 - t0, 1.0e-8)
                )
                reveal = (
                    torch.rand(
                        still_masked.shape,
                        device=device,
                        generator=generator,
                    )
                    < hazard
                ) & still_masked
                if index == code_steps - 1:
                    reveal = still_masked
                if reveal.any():
                    logits = code_prediction.logits[reveal].float() / max(
                        float(temperature), 1.0e-4
                    )
                    probability = torch.softmax(logits, dim=-1)
                    sampled = torch.multinomial(
                        probability, 1, generator=generator
                    ).squeeze(1)
                    selected_indices = indices[reveal]
                    geometry_codes[
                        tuple(selected_indices.unbind(1))
                    ] = sampled
                    selected_logp = torch.log(
                        probability.gather(1, sampled[:, None])
                        .squeeze(1)
                        .clamp_min(1.0e-12)
                    )
                    geometry_code_logp.index_add_(
                        0, selected_indices[:, 0], selected_logp
                    )
        if geometry_codes[geometry_active].eq(self.geometry_fsq.mask_token).any():
            raise AssertionError("Profile geometry FSQ sampler left an absorbing mask token")
        interval_features = self.geometry_fsq.interval_features_torch(
            geometry_codes,
            PROFILE_GEOMETRY_SLOT_KINDS,
            geometry_active,
            dtype=memory.dtype,
        )
        if online_trace is not None:
            online_trace.update({
                "geometry_codes": geometry_codes.detach().cpu().clone(),
                "geometry_active": geometry_active.detach().cpu().clone(),
            })
        continuous: ProfileContinuous | None = None
        accepted_residual = torch.zeros_like(geometry_active, dtype=memory.dtype)
        valid = torch.zeros(batch, dtype=torch.bool, device=device)
        for _ in range(max(int(geometry_attempts), 1)):
            numerical = _profile_residual_numerical_bound(
                memory, self.geometry_fsq.maximum_latent
            )
            state = (2.0 * torch.rand(
                (*masks["curve"].shape, PROFILE_GEOMETRY_SLOT_COUNT),
                device=device,
                generator=generator,
                dtype=memory.dtype,
            ) - 1.0) * numerical * geometry_active.to(memory.dtype)
            state = self._integrate_geometry_velocity(
                state,
                context["curve_hidden"],
                geometry_active,
                geometry_codes,
                interval_features,
                steps=max(int(geometry_residual_steps), 1),
            )
            if online_trace is not None:
                online_trace["geometry_residual"] = state.detach().cpu().clone()
            values = self.geometry_fsq.decode_latent_torch(
                geometry_codes,
                state,
                PROFILE_GEOMETRY_SLOT_KINDS,
                geometry_active,
            )
            candidate, candidate_valid, _, _ = _profile_geometry_slots_to_continuous(
                values, geometry_active, topology, masks, self.capacity
            )
            if continuous is None:
                continuous = candidate
            else:
                for name, value in continuous.tensors().items():
                    replacement = candidate.tensors()[name]
                    row_shape = (batch,) + (1,) * (value.ndim - 1)
                    setattr(
                        continuous,
                        name,
                        torch.where((~valid & candidate_valid).view(row_shape), replacement, value),
                    )
            residual_row_shape = (batch,) + (1,) * (state.ndim - 1)
            accepted_residual = torch.where(
                (~valid & candidate_valid).view(residual_row_shape),
                state,
                accepted_residual,
            )
            valid |= candidate_valid
            if valid.all():
                break
        if continuous is None or not valid.all():
            failed = torch.nonzero(~valid, as_tuple=False).flatten().tolist()
            raise RuntimeError(
                f"profile geometry rejection sampler found no valid candidate for batch rows {failed}"
            )
        residual_unit = self.geometry_fsq.latent_to_residual_torch(
            accepted_residual, geometry_active
        )
        return ProfileFlowSample(
            topology=topology,
            continuous=continuous,
            topology_log_probability=topology_logp,
            geometry_code_log_probability=geometry_code_logp,
            geometry_codes=geometry_codes,
            geometry_active_mask=geometry_active,
            geometry_residual_latent=accepted_residual,
            geometry_residual_unit=residual_unit,
            geometry_interval_features=interval_features,
            geometry_fsq_contract_sha256=self.geometry_fsq.contract_sha256,
        )

    def _sample_topology_from_memory(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        *,
        topology_steps: int,
        temperature: float,
        generator: torch.Generator,
    ) -> tuple[ProfileTopology, torch.Tensor]:
        batch, device = memory.shape[0], memory.device
        noisy = self._empty(batch, device)
        topology_logp = torch.zeros(batch, device=device)
        steps = max(int(topology_steps), 1)
        for index in range(steps):
            t0, t1 = index / steps, (index + 1) / steps
            output = self.topology_flow(
                noisy,
                torch.full((batch,), t0, device=device),
                memory,
                memory_mask,
            )
            hazard = min(1.0, (t1 - t0) / max(1.0 - t0, 1e-8))
            self._reveal(
                noisy,
                output,
                hazard,
                index == steps - 1,
                temperature,
                generator,
                topology_logp,
            )
        topology = self._canonical(noisy)
        topology.validate(self.capacity)
        self._validate_curve_type_whitelist(topology)
        return topology, topology_logp

    @torch.no_grad()
    def sample_tensors(
        self,
        geometry_memory: torch.Tensor,
        memory_mask: torch.Tensor,
        action_context: torch.Tensor,
        pointer_context: torch.Tensor,
        state_tokens: torch.Tensor,
        delta_context: torch.Tensor,
        plane: torch.Tensor,
        delta_mask: torch.Tensor | None = None,
        **sample_kwargs: object,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, object]]:
        if delta_mask is None:
            delta_mask = torch.ones(delta_context.shape[:2], dtype=torch.bool, device=delta_context.device)
        fsq_beam_width = int(sample_kwargs.get("geometry_fsq_beam_width", 1))
        fsq_beam_rank = int(sample_kwargs.get("geometry_fsq_beam_rank", 0))
        topology_overridden = sample_kwargs.get("topology_override") is not None
        sample = self.sample(ProfileFlowCondition(
            geometry_memory=geometry_memory,
            geometry_memory_mask=memory_mask,
            action_embedding=action_context,
            pointer_embedding=pointer_context,
            state_tokens=state_tokens,
            delta_features=delta_context,
            delta_mask=delta_mask,
        ), **sample_kwargs)
        diagnostics: dict[str, object] = {
            "profile_topology_log_probability": sample.topology_log_probability,
            "profile_geometry_fsq_log_probability": sample.geometry_code_log_probability,
            "profile_geometry_fsq_codes": sample.geometry_codes,
            "profile_geometry_fsq_active_mask": sample.geometry_active_mask,
            "profile_geometry_residual_latent": sample.geometry_residual_latent,
            "profile_geometry_residual_unit": sample.geometry_residual_unit,
            "profile_geometry_interval_features": sample.geometry_interval_features,
            "profile_geometry_fsq_contract_sha256": sample.geometry_fsq_contract_sha256,
            "profile_geometry_fsq_search": (
                "factorized_topk" if fsq_beam_width > 1 else "ctmc_sample"
            ),
            "profile_geometry_fsq_beam_width": fsq_beam_width,
            "profile_geometry_fsq_beam_rank": fsq_beam_rank,
            "profile_topology_search": (
                "fixed_parent_trajectory"
                if topology_overridden
                else "ctmc_sample"
            ),
            "raw_absolute_geometry_fallback_used": False,
        }
        return (
            sample.to_schema_tensors(self.capacity, plane),
            sample.log_probability,
            diagnostics,
        )

    def _empty(self, batch: int, device: torch.device) -> dict[str, torch.Tensor]:
        cap = self.capacity
        shapes = {
            "profile_count": (batch,), "loop_count": (batch, cap.max_profiles),
            "loop_role": (batch, cap.max_profiles, cap.max_loops_per_profile),
            "curve_count": (batch, cap.max_profiles, cap.max_loops_per_profile),
        }
        plc = (batch, cap.max_profiles, cap.max_loops_per_profile, cap.max_curves_per_loop)
        for name in (
            "curve_type", "curve_order", "curve_normal_sign", "nurbs_degree", "nurbs_rational",
            "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count",
        ):
            shapes[name] = plc
        return {name: torch.full(shape, cap.mask_tokens[name], dtype=torch.long, device=device) for name, shape in shapes.items()}

    @staticmethod
    def _draw(logits: torch.Tensor, temperature: float, generator: torch.Generator) -> tuple[int, torch.Tensor]:
        values = logits.float()
        if (
            torch.isnan(values).any()
            or torch.isposinf(values).any()
            or not torch.isfinite(values).any()
        ):
            raise ValueError(
                "categorical draw requires at least one finite logit and "
                "forbids NaN/+inf"
            )
        probability = torch.softmax(
            values / max(float(temperature), 1e-4),
            dim=-1,
        )
        value = int(torch.multinomial(probability, 1, generator=generator))
        return value, torch.log(probability[value].clamp_min(1e-12))

    @staticmethod
    def _coin(probability: float, final: bool, device: torch.device, generator: torch.Generator) -> bool:
        return final or bool(torch.rand((), device=device, generator=generator) < probability)

    def _reveal(
        self,
        noisy: dict[str, torch.Tensor],
        output: Mapping[str, torch.Tensor],
        probability: float,
        final: bool,
        temperature: float,
        generator: torch.Generator,
        logp: torch.Tensor,
    ) -> None:
        cap, device = self.capacity, noisy["profile_count"].device
        for bi in range(noisy["profile_count"].shape[0]):
            if noisy["profile_count"][bi] == cap.mask_tokens["profile_count"] and self._coin(probability, final, device, generator):
                logits = output["profile_count_logits"][bi].clone()
                logits[:cap.minimum_profiles] = -torch.inf
                value, lp = self._draw(logits, temperature, generator)
                noisy["profile_count"][bi], logp[bi] = value, logp[bi] + lp
            if noisy["profile_count"][bi] == cap.mask_tokens["profile_count"]:
                continue
            for pi in range(int(noisy["profile_count"][bi])):
                if noisy["loop_count"][bi, pi] == cap.mask_tokens["loop_count"] and self._coin(probability, final, device, generator):
                    logits = output["loop_count_logits"][bi, pi].clone(); logits[0] = -torch.inf
                    value, lp = self._draw(logits, temperature, generator)
                    noisy["loop_count"][bi, pi], logp[bi] = value, logp[bi] + lp
                if noisy["loop_count"][bi, pi] == cap.mask_tokens["loop_count"]:
                    continue
                for li in range(int(noisy["loop_count"][bi, pi])):
                    for name in ("loop_role", "curve_count"):
                        if noisy[name][bi, pi, li] != cap.mask_tokens[name] or not self._coin(probability, final, device, generator):
                            continue
                        logits = output[f"{name}_logits"][bi, pi, li].clone()
                        if name == "loop_role":
                            required_role = (
                                cap.outer_loop_role if li == 0 else cap.inner_loop_role
                            )
                            logits.fill_(-torch.inf)
                            logits[required_role] = 0
                        elif name == "curve_count": logits[0] = -torch.inf
                        value, lp = self._draw(logits, temperature, generator)
                        noisy[name][bi, pi, li], logp[bi] = value, logp[bi] + lp
                    if noisy["curve_count"][bi, pi, li] == cap.mask_tokens["curve_count"]:
                        continue
                    curve_count = int(noisy["curve_count"][bi, pi, li])
                    used = {int(x) for x in noisy["curve_order"][bi, pi, li, :curve_count] if int(x) != cap.mask_tokens["curve_order"]}
                    for ci in range(curve_count):
                        for name in ("curve_type", "curve_order"):
                            if noisy[name][bi, pi, li, ci] != cap.mask_tokens[name] or not self._coin(probability, final, device, generator): continue
                            logits = output[f"{name}_logits"][bi, pi, li, ci].clone()
                            if name == "curve_type":
                                allowed = torch.ones(
                                    self.curve_type_local_to_global.shape[0],
                                    dtype=torch.bool,
                                    device=device,
                                )
                                if curve_count > 1:
                                    local_circle = int(self.curve_type_global_to_local[CIRCLE])
                                    if local_circle >= 0:
                                        allowed[local_circle] = False
                                elif curve_count == 1:
                                    # One Line/Arc cannot form a non-degenerate closed wire.
                                    for global_id in (LINE, ARC):
                                        local_id = int(self.curve_type_global_to_local[global_id])
                                        if local_id >= 0:
                                            allowed[local_id] = False
                                if not allowed.any():
                                    raise RuntimeError(
                                        "allowed_curve_types has no curve type compatible "
                                        f"with a {curve_count}-curve closed loop"
                                    )
                                # This is a hard pre-draw mask.  Disallowed
                                # curve types have exactly zero probability and
                                # are never repaired or replaced after sampling.
                                logits[~allowed] = -torch.inf
                            elif name == "curve_order":
                                logits[curve_count:] = -torch.inf
                                if used: logits[list(used)] = -torch.inf
                            value, lp = self._draw(logits, temperature, generator)
                            stored_value = (
                                int(self.curve_type_local_to_global[value])
                                if name == "curve_type"
                                else value
                            )
                            noisy[name][bi, pi, li, ci], logp[bi] = stored_value, logp[bi] + lp
                            if name == "curve_order": used.add(stored_value)
                        if noisy["curve_type"][bi, pi, li, ci] == cap.mask_tokens["curve_type"]: continue
                        curve_type = int(noisy["curve_type"][bi, pi, li, ci])
                        if curve_type in (CIRCLE, ARC):
                            self._sample_field(noisy, output, "curve_normal_sign", (bi, pi, li, ci), probability, final, temperature, generator, logp)
                        if curve_type != NURBS: continue
                        for name in ("nurbs_degree", "nurbs_rational", "nurbs_periodic"):
                            logits_mask = None
                            if name == "nurbs_degree":
                                max_degree = min(
                                    cap.max_nurbs_degree,
                                    cap.max_nurbs_control_points - 1,
                                    (cap.max_nurbs_knots - 2) // 2,
                                )
                                logits_mask = torch.zeros(
                                    cap.vocab_sizes[name], dtype=torch.bool, device=device
                                )
                                logits_mask[1:max_degree + 1] = True
                            elif name == "nurbs_periodic":
                                logits_mask = torch.tensor(
                                    [True, False], dtype=torch.bool, device=device
                                )
                            self._sample_field(noisy, output, name, (bi, pi, li, ci), probability, final, temperature, generator, logp, logits_mask)
                        degree = int(noisy["nurbs_degree"][bi, pi, li, ci])
                        periodic = int(noisy["nurbs_periodic"][bi, pi, li, ci])
                        if degree == cap.mask_tokens["nurbs_degree"] or periodic == cap.mask_tokens["nurbs_periodic"]: continue
                        max_controls = min(cap.max_nurbs_control_points, cap.max_nurbs_knots - (1 if periodic else degree + 1))
                        allowed = torch.arange(cap.vocab_sizes["nurbs_control_count"], device=device) > degree
                        allowed &= torch.arange(cap.vocab_sizes["nurbs_control_count"], device=device) <= max_controls
                        self._sample_field(noisy, output, "nurbs_control_count", (bi, pi, li, ci), probability, final, temperature, generator, logp, allowed)
                        controls = int(noisy["nurbs_control_count"][bi, pi, li, ci])
                        if controls == cap.mask_tokens["nurbs_control_count"]: continue
                        required_knots = controls + (1 if periodic else degree + 1)
                        allowed_knots = torch.zeros(cap.vocab_sizes["nurbs_knot_count"], dtype=torch.bool, device=device)
                        allowed_knots[required_knots] = True
                        self._sample_field(noisy, output, "nurbs_knot_count", (bi, pi, li, ci), probability, final, temperature, generator, logp, allowed_knots)

    def _sample_field(
        self, noisy: dict[str, torch.Tensor], output: Mapping[str, torch.Tensor], name: str,
        index: tuple[int, int, int, int], probability: float, final: bool, temperature: float,
        generator: torch.Generator, logp: torch.Tensor, allowed: torch.Tensor | None = None,
    ) -> None:
        if noisy[name][index] != self.capacity.mask_tokens[name] or not self._coin(probability, final, noisy[name].device, generator): return
        logits = output[f"{name}_logits"][index].clone()
        if allowed is not None:
            if not allowed.any():
                raise RuntimeError(f"{name} has no admissible CTMC token")
            # A representation-level prohibition needs exactly zero sampling
            # probability; a large finite penalty can still win when every
            # admissible logit is smaller.
            logits[~allowed] = -torch.inf
        value, lp = self._draw(logits, temperature, generator)
        noisy[name][index], logp[index[0]] = value, logp[index[0]] + lp

    def _canonical(self, noisy: Mapping[str, torch.Tensor]) -> ProfileTopology:
        result = {name: value.clone() for name, value in noisy.items()}
        for bi in range(result["profile_count"].shape[0]):
            pc = int(result["profile_count"][bi])
            result["loop_count"][bi, pc:] = 0; result["loop_role"][bi, pc:] = 0; result["curve_count"][bi, pc:] = 0
            for name in ("curve_type", "curve_order", "curve_normal_sign", "nurbs_degree", "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count"): result[name][bi, pc:] = 0
            for pi in range(pc):
                lc = int(result["loop_count"][bi, pi]); result["loop_role"][bi, pi, lc:] = 0; result["curve_count"][bi, pi, lc:] = 0
                for name in ("curve_type", "curve_order", "curve_normal_sign", "nurbs_degree", "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count"): result[name][bi, pi, lc:] = 0
                for li in range(lc):
                    cc = int(result["curve_count"][bi, pi, li])
                    order = sorted(
                        range(cc),
                        key=lambda ci: int(result["curve_order"][bi, pi, li, ci]),
                    )
                    for name in (
                        "curve_type", "curve_normal_sign", "nurbs_degree",
                        "nurbs_rational", "nurbs_periodic", "nurbs_control_count",
                        "nurbs_knot_count",
                    ):
                        selected = result[name][bi, pi, li, order].clone()
                        result[name][bi, pi, li, :cc] = selected
                    result["curve_order"][bi, pi, li, :cc] = torch.arange(
                        cc, device=result["curve_order"].device
                    )
                    for name in ("curve_type", "curve_order", "curve_normal_sign", "nurbs_degree", "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count"): result[name][bi, pi, li, cc:] = 0
                    for ci in range(cc):
                        ct = int(result["curve_type"][bi, pi, li, ci])
                        if ct not in (CIRCLE, ARC): result["curve_normal_sign"][bi, pi, li, ci] = 0
                        if ct != NURBS:
                            for name in ("nurbs_degree", "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count"): result[name][bi, pi, li, ci] = 0
        return ProfileTopology.from_mapping(result)

__all__ = [
    "ProfileFlowCapacity", "ProfileFlowConfig", "ProfileTopology", "ProfileContinuous",
    "ProfileFlowCondition", "ProfileFlowSample", "ProfileTopologyFlow",
    "ProfileGeometryCodePrediction", "ProfileGeometryCodeFlow",
    "ProfileGeometryPrediction", "ProfileGeometryFlow",
    "ProfileSketchFlow", "curve_geometry_mask", "topology_from_schema_tensors",
    "continuous_from_schema_tensors", "topology_and_continuous_to_schema_tensors",
]
