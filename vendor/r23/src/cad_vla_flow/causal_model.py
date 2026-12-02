"""Causal CAD program decoder with typed coarse-to-fine flow matching.

The production dependency graph is deliberately encoded in the public API::

    geometry -> action skeleton -> profile topology -> profile geometry FSQ
             -> profile bounded residual -> extent -> direction/distance FSQ
             -> bounded distance residual -> full action verifier

The skeleton prior and the full-action verifier are different networks.  The
former is allowed to guide Profile generation; only the latter may score the
physical effect of an executable candidate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cad_foundation.vla.sonata_encoder import SonataPointEncoder
from cad_vla_flow.action_contract import (
    ACTION_SKELETON_SLOT_NAMES,
    PARAMETER_SCHEMA_SLOT_NAMES,
    ActionSpace,
)
from cad_vla_flow.exposure_robustness import (
    EXPOSURE_ROBUSTNESS_SCHEMA,
    add_context_noise,
    mix_rows,
    sample_alternative_from_mask,
)
from cad_vla_flow.geals_search import (
    GEALS_TRAINING_SCHEMA,
    topk_boundary_margin_loss,
    topk_set_recall,
)
from cad_vla_flow.parameter_contract import (
    Direction,
    OrderedMagnitudeFSQ,
)
from cad_vla_flow.profile_flow import (
    DEFAULT_PROFILE_CURVE_TYPES,
    ProfileFlowConfig,
    ProfileFlowCapacity,
    ProfileFlowCondition,
    ProfileTopology,
)
from cad_vla_flow.profile_fsq_training import ordered_code_training_losses
from cad_vla_flow.recall_set_training import (
    branch_diversity_loss,
    branch_endpoint_errors,
    normalise_recall_set_training,
    normalised_soft_best_of_k,
    positive_set_diversity_gap_loss,
)
from cad_vla_flow.self_recovery import (
    SELF_RECOVERY_SCHEMA,
    equivalent_skeleton_mask,
    normalise_self_recovery,
    self_recovery_for_step,
)
from cad_vla_flow.profile_schema import SupportPlane
from cad_vla_flow.pointercad_brep import (
    POINTERCAD_POINTER_DIM,
    PointerCADBRepEncoder,
)
from cad_vla_flow.dense1088_contract import validate_dense1088_model_config


def _time_embedding(
    tau: torch.Tensor,
    dim: int,
    maximum_period: int = 10_000,
) -> torch.Tensor:
    half = dim // 2
    frequencies = torch.exp(
        -math.log(maximum_period)
        * torch.arange(half, device=tau.device, dtype=torch.float32)
        / max(half, 1)
    )
    angles = tau.float().unsqueeze(-1) * frequencies.unsqueeze(0)
    result = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
    return F.pad(result, (0, dim - result.shape[-1]))


def _normalise_distance_fsq_training(
    value: object,
) -> dict[str, float]:
    if value is None:
        return {
            "ordinal_loss_weight": 0.0,
            "class_balance_power": 0.0,
            "class_balance_max_weight": 1.0,
            "loss_weight": 1.0,
            "topk_boundary": 8,
            "topk_margin": 0.0,
            "topk_margin_weight": 0.0,
            "tolerance_bins": 0,
            "tolerance_nll_weight": 0.0,
            "tolerance_boundary_weight": 0.0,
            "diversity_weight": 0.0,
            "diversity_candidates": 3,
            "diversity_max_logit_gap": 1.5,
        }
    if not isinstance(value, Mapping):
        raise ValueError("loss.distance_fsq_training must be a mapping")
    result = {
        "ordinal_loss_weight": float(value.get("ordinal_loss_weight", 0.0)),
        "class_balance_power": float(value.get("class_balance_power", 0.0)),
        "class_balance_max_weight": float(
            value.get("class_balance_max_weight", 1.0)
        ),
        "loss_weight": float(value.get("loss_weight", 1.0)),
        "topk_boundary": int(value.get("topk_boundary", 8)),
        "topk_margin": float(value.get("topk_margin", 0.0)),
        "topk_margin_weight": float(value.get("topk_margin_weight", 0.0)),
        "tolerance_bins": int(value.get("tolerance_bins", 0)),
        "tolerance_nll_weight": float(
            value.get("tolerance_nll_weight", 0.0)
        ),
        "tolerance_boundary_weight": float(
            value.get("tolerance_boundary_weight", 0.0)
        ),
        "diversity_weight": float(value.get("diversity_weight", 0.0)),
        "diversity_candidates": int(value.get("diversity_candidates", 3)),
        "diversity_max_logit_gap": float(
            value.get("diversity_max_logit_gap", 1.5)
        ),
    }
    if any(not math.isfinite(number) for number in result.values()):
        raise ValueError("distance FSQ training values must be finite")
    if result["ordinal_loss_weight"] < 0.0 or result["loss_weight"] <= 0.0:
        raise ValueError("distance FSQ ordinal/loss weights are invalid")
    if result["topk_boundary"] <= 0:
        raise ValueError("distance FSQ topk_boundary must be positive")
    if result["topk_margin"] < 0.0 or result["topk_margin_weight"] < 0.0:
        raise ValueError("distance FSQ Top-K margin values must be nonnegative")
    if result["tolerance_bins"] < 0 or result["diversity_candidates"] <= 1:
        raise ValueError("distance FSQ tolerance/diversity counts are invalid")
    for name in (
        "tolerance_nll_weight",
        "tolerance_boundary_weight",
        "diversity_weight",
    ):
        if result[name] < 0.0:
            raise ValueError(f"distance FSQ {name} must be nonnegative")
    if result["diversity_max_logit_gap"] <= 0.0:
        raise ValueError("distance FSQ diversity_max_logit_gap must be positive")
    if not 0.0 <= result["class_balance_power"] <= 1.0:
        raise ValueError("distance FSQ class_balance_power must lie in [0,1]")
    if result["class_balance_max_weight"] < 1.0:
        raise ValueError("distance FSQ maximum class weight must be at least 1")
    return result


def _dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    probability = torch.sigmoid(logits.float()) * mask.float()
    target = target.float() * mask.float()
    numerator = 2.0 * (probability * target).sum(dim=1) + 1.0
    denominator = probability.sum(dim=1) + target.sum(dim=1) + 1.0
    return (1.0 - numerator / denominator).mean()


def _corrupt_absorbing_path(
    clean_slots: torch.Tensor,
    mask_tokens: tuple[int, ...],
    tau: torch.Tensor,
    valid_slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a typed absorbing path and force at least one active mask."""

    if clean_slots.ndim != 2 or clean_slots.shape != valid_slots.shape:
        raise ValueError("clean_slots and valid_slots must be equal [batch,slot] tensors")
    if clean_slots.shape[1] != len(mask_tokens):
        raise ValueError("mask token count differs from slot count")
    valid = valid_slots.bool()
    if not valid.any(dim=1).all():
        raise ValueError("every categorical schema must have at least one valid slot")
    keep = (torch.rand(clean_slots.shape, device=clean_slots.device) < tau[:, None]) | ~valid
    masks = torch.tensor(mask_tokens, device=clean_slots.device).unsqueeze(0)
    noisy = torch.where(keep, clean_slots, masks)
    masked = ~keep & valid
    empty = ~masked.any(dim=1)
    if empty.any():
        rows = torch.nonzero(empty, as_tuple=False).flatten()
        scores = torch.rand((rows.shape[0], clean_slots.shape[1]), device=clean_slots.device)
        scores = scores.masked_fill(~valid[rows], -1.0)
        chosen = scores.argmax(dim=1)
        noisy[rows, chosen] = masks[0, chosen]
        masked[rows, chosen] = True
    return noisy, masked


def _bounded_residual_flow_step(
    state: torch.Tensor,
    velocity: torch.Tensor,
    *,
    dt: float,
    maximum_latent: float,
) -> torch.Tensor:
    """Integrate one residual-flow step without leaving the formal FSQ cell.

    The learned field is expressed in the physical finite-atanh coordinate.
    For an outward velocity, this step analytically integrates the local
    first-order field against the remaining distance to that boundary.  The
    exponential update is first-order equivalent to ``state + dt * velocity``
    in the interior, while the closed interval is invariant for every finite
    step size.  This is a boundary-preserving ODE integrator, not a post-hoc
    clamp and not an alternative absolute-distance predictor.

    One floating-point predecessor of the mathematical boundary is used as
    the numerical invariant set.  Consequently the strict FSQ decoder always
    receives a value inside its declared finite domain, including when a
    randomly initialized network emits a very large outward velocity.
    """

    if state.shape != velocity.shape:
        raise ValueError("residual state and velocity shapes differ")
    if isinstance(dt, bool) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
        raise ValueError("residual integration dt must be finite and positive")
    if (
        isinstance(maximum_latent, bool)
        or not math.isfinite(float(maximum_latent))
        or float(maximum_latent) <= 0.0
    ):
        raise ValueError("maximum_latent must be finite and positive")
    if not torch.isfinite(state).all().item():
        raise FloatingPointError("residual flow state is non-finite")
    if not torch.isfinite(velocity).all().item():
        raise FloatingPointError("residual flow velocity is non-finite")

    mathematical_bound = torch.as_tensor(
        float(maximum_latent), dtype=state.dtype, device=state.device
    )
    zero = torch.zeros((), dtype=state.dtype, device=state.device)
    numerical_bound = torch.nextafter(mathematical_bound, zero)
    if state.abs().gt(numerical_bound).any().item():
        raise ValueError("residual state starts outside the numerical FSQ domain")

    tiny = torch.as_tensor(
        torch.finfo(state.dtype).tiny,
        dtype=state.dtype,
        device=state.device,
    )
    step = torch.as_tensor(float(dt), dtype=state.dtype, device=state.device)

    positive_room = numerical_bound - state
    positive_rate = velocity.clamp_min(0.0) / positive_room.clamp_min(tiny)
    positive_fraction = -torch.expm1(-step * positive_rate)
    positive_state = state + positive_room * positive_fraction

    negative_room = numerical_bound + state
    negative_rate = (-velocity).clamp_min(0.0) / negative_room.clamp_min(tiny)
    negative_fraction = -torch.expm1(-step * negative_rate)
    negative_state = state - negative_room * negative_fraction

    updated = torch.where(velocity.ge(0.0), positive_state, negative_state)
    if not torch.isfinite(updated).all().item():
        raise FloatingPointError("bounded residual integration became non-finite")
    if updated.abs().gt(numerical_bound).any().item():
        raise AssertionError("bounded residual integrator violated its invariant")
    return updated


def _apply_exact_categorical_mask(
    logits: torch.Tensor,
    mask: torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    """Give prohibited classes exactly zero probability.

    A large finite negative number is not a contract: temperature scaling can
    make it sampleable again.  Every row must retain at least one legal class
    before prohibited logits are set to negative infinity.
    """

    valid = mask.to(device=logits.device, dtype=torch.bool)
    if valid.shape != logits.shape:
        raise ValueError(
            f"{name} mask shape {tuple(valid.shape)} differs from logits "
            f"{tuple(logits.shape)}"
        )
    if not valid.any(dim=-1).all().item():
        raise ValueError(f"{name} mask has a row with no legal class")
    return logits.masked_fill(~valid, -torch.inf)


class SurfaceTokenEncoder(nn.Module):
    def __init__(
        self,
        sonata_cfg: dict[str, Any],
        *,
        hidden_dim: int,
        num_tokens: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.backbone = SonataPointEncoder(sonata_cfg)
        self.project = nn.Sequential(
            nn.Linear(self.backbone.output_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.queries = nn.Parameter(torch.randn(1, num_tokens, hidden_dim) * 0.02)
        self.resampler = nn.MultiheadAttention(
            hidden_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def prepare_for_execution(self, device: torch.device) -> None:
        self.backbone.prepare_for_execution(device)

    def forward(
        self,
        points: torch.Tensor,
        normals: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.summarize(self.backbone(points, normals, mask), mask)

    def summarize(
        self, encoded: torch.Tensor, mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        point_features = self.project(encoded.to(self.project[0].weight.dtype))
        queries = self.queries.expand(encoded.shape[0], -1, -1)
        tokens, _ = self.resampler(
            queries,
            point_features,
            point_features,
            key_padding_mask=~mask.bool(),
            need_weights=False,
        )
        return point_features, self.norm(tokens + queries)


class GeometryConditionEncoder(nn.Module):
    """Encode current/goal geometry and an explicit desired-change stream."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        entity_feature_dim: int,
        depth: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.entity_project = nn.Sequential(
            nn.Linear(entity_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.cls = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.type_embedding = nn.Embedding(4, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim,
            heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        current_tokens: torch.Tensor,
        goal_tokens: torch.Tensor,
        entity_features: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entities = self.entity_project(entity_features)
        batch, token_count, _ = current_tokens.shape
        difference = goal_tokens - current_tokens
        memory = torch.cat(
            (self.cls.expand(batch, -1, -1), current_tokens, goal_tokens, difference, entities),
            dim=1,
        )
        type_ids = torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=memory.device),
                torch.ones(token_count, dtype=torch.long, device=memory.device),
                torch.full((token_count,), 2, dtype=torch.long, device=memory.device),
                torch.full((token_count,), 3, dtype=torch.long, device=memory.device),
                torch.zeros(entities.shape[1], dtype=torch.long, device=memory.device),
            )
        ).unsqueeze(0)
        memory = memory + self.type_embedding(type_ids)
        memory_mask = torch.cat(
            (
                torch.ones(
                    (batch, 1 + 3 * token_count),
                    dtype=torch.bool,
                    device=memory.device,
                ),
                entity_mask.bool(),
            ),
            dim=1,
        )
        memory = self.transformer(memory, src_key_padding_mask=~memory_mask)
        return self.norm(memory), memory_mask, entities


def _clean_masked_features(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    return value.masked_fill(~mask.bool(), 0.0)


class DensePointGeometryConditionEncoder(GeometryConditionEncoder):
    """R21: direct per-point memory plus auxiliary aligned summary differences.

    Sampled current/goal points are unordered; never subtract them by index.
    Eight *shared query* summaries are used only for the difference/state prior.
    All valid point tokens remain accessible to every downstream decoder.
    """

    def forward(self, current, goal, current_summary, goal_summary,
                current_mask, goal_mask, entity_features, entity_mask):
        entities = self.entity_project(_clean_masked_features(entity_features, entity_mask))
        entities = _clean_masked_features(entities, entity_mask)
        difference = goal_summary - current_summary
        batch = current.shape[0]
        values = (self.cls.expand(batch, -1, -1), current, goal, difference, entities)
        memory = torch.cat(values, dim=1)
        kinds = torch.cat([
            torch.full((value.shape[1],), kind, dtype=torch.long, device=memory.device)
            for value, kind in zip(values, (0, 1, 2, 3, 0))
        ])[None]
        mask = torch.cat((
            torch.ones((batch, 1), dtype=torch.bool, device=memory.device),
            current_mask.bool(), goal_mask.bool(),
            torch.ones(difference.shape[:2], dtype=torch.bool, device=memory.device),
            entity_mask.bool(),
        ), dim=1)
        memory = self.transformer(memory + self.type_embedding(kinds), src_key_padding_mask=~mask)
        return _clean_masked_features(self.norm(memory), mask), mask, entities


class PointerBRepEntityEncoder(nn.Module):
    """Encode candidate-local geometry, then propagate current-BRep adjacency."""

    def __init__(
        self,
        *,
        entity_feature_dim: int,
        local_geometry_dim: int,
        hidden_dim: int,
        message_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if message_layers <= 0:
            raise ValueError("pointer BRep message_layers must be positive")
        self.base_project = nn.Sequential(
            nn.LayerNorm(entity_feature_dim),
            nn.Linear(entity_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.local_project = nn.Sequential(
            nn.LayerNorm(local_geometry_dim),
            nn.Linear(local_geometry_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.entity_type = nn.Embedding(2, hidden_dim)
        self.geometry_fuse = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.message_layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(message_layers)
        ])
        self.message_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(message_layers)
        ])
        self.output_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _masked_pool(
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = mask.to(dtype=tokens.dtype).unsqueeze(-1)
        mean = (tokens * weights).sum(dim=2) / weights.sum(dim=2).clamp(min=1.0)
        maximum = tokens.masked_fill(~mask.unsqueeze(-1), -1.0e4).max(dim=2).values
        valid = mask.any(dim=2).unsqueeze(-1)
        maximum = torch.where(valid, maximum, torch.zeros_like(maximum))
        return mean, maximum

    def forward(
        self,
        entity_features: torch.Tensor,
        local_geometry: torch.Tensor,
        local_geometry_mask: torch.Tensor,
        adjacency: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> torch.Tensor:
        if local_geometry.ndim != 4 or local_geometry.shape[-1] != 7:
            raise ValueError(
                "face_local_geometry must be [batch,entities,samples,7]"
            )
        if adjacency.shape != (
            entity_features.shape[0],
            entity_features.shape[1],
            entity_features.shape[1],
        ):
            raise ValueError("entity_adjacency has an invalid shape")
        local_tokens = self.local_project(local_geometry)
        local_mean, local_max = self._masked_pool(
            local_tokens, local_geometry_mask.bool()
        )
        construction_plane = ~local_geometry_mask.bool().any(dim=2)
        hidden = self.geometry_fuse(torch.cat((
            self.base_project(entity_features),
            local_mean,
            local_max,
        ), dim=-1))
        hidden = hidden + self.entity_type(construction_plane.long())
        valid = entity_mask.bool()
        hidden = hidden * valid.unsqueeze(-1).to(hidden.dtype)

        graph = adjacency.bool()
        graph = graph & valid[:, :, None] & valid[:, None, :]
        weights = graph.to(hidden.dtype)
        degree = weights.sum(dim=-1, keepdim=True).clamp(min=1.0)
        for update, norm in zip(self.message_layers, self.message_norms):
            neighbors = torch.bmm(weights, hidden) / degree
            hidden = norm(hidden + update(torch.cat((hidden, neighbors), dim=-1)))
            hidden = hidden * valid.unsqueeze(-1).to(hidden.dtype)
        return self.output_norm(hidden) * valid.unsqueeze(-1).to(hidden.dtype)


class DiscreteActionSkeletonFlow(nn.Module):
    """Absorbing categorical flow for material operation and support pointer."""

    def __init__(
        self,
        space: ActionSpace,
        *,
        hidden_dim: int,
        depth: int,
        heads: int,
        dropout: float,
        model_dim: int | None = None,
        feedforward_dim: int | None = None,
        initialization: str = "pytorch_default",
    ) -> None:
        super().__init__()
        transformer_dim = hidden_dim if model_dim is None else int(model_dim)
        transformer_ffn = (
            transformer_dim * 4
            if feedforward_dim is None
            else int(feedforward_dim)
        )
        if transformer_dim <= 0 or transformer_ffn <= 0 or int(depth) <= 0:
            raise ValueError("Skeleton Transformer dimensions must be positive")
        if transformer_dim % int(heads):
            raise ValueError("Skeleton Transformer model_dim must divide heads")
        self.space = space
        self.input_dim = int(hidden_dim)
        self.model_dim = transformer_dim
        self.memory_projection = nn.Linear(hidden_dim, transformer_dim)
        self.entity_projection = nn.Linear(hidden_dim, transformer_dim)
        self.operation_embedding = nn.Embedding(
            space.operation_count + 1, transformer_dim
        )
        self.pointer_mask = nn.Parameter(torch.randn(transformer_dim) * 0.02)
        self.slot_embedding = nn.Embedding(
            len(ACTION_SKELETON_SLOT_NAMES), transformer_dim
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim),
            nn.SiLU(),
            nn.Linear(transformer_dim, transformer_dim),
        )
        layer = nn.TransformerDecoderLayer(
            transformer_dim,
            heads,
            dim_feedforward=transformer_ffn,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(transformer_dim)
        self.output_projection = nn.Linear(transformer_dim, hidden_dim)
        self.operation_head = nn.Linear(transformer_dim, space.operation_count)
        self.pointer_query = nn.Linear(transformer_dim, transformer_dim, bias=False)
        self.pointer_key = nn.Linear(transformer_dim, transformer_dim, bias=False)
        self.initialization = str(initialization)
        if self.initialization == "independent_xavier_v1":
            self._reset_independent_xavier()
        elif self.initialization != "pytorch_default":
            raise ValueError(
                "Skeleton Transformer initialization must be "
                "pytorch_default or independent_xavier_v1"
            )

    def _reset_independent_xavier(self) -> None:
        nn.init.normal_(self.operation_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pointer_mask, mean=0.0, std=0.02)

        root_modules = (
            self.memory_projection,
            self.entity_projection,
            *self.time_mlp,
            self.output_projection,
            self.operation_head,
            self.pointer_query,
            self.pointer_key,
        )
        for module in root_modules:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        for layer in self.decoder.layers:
            for name, parameter in layer.named_parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
                elif name.endswith("weight"):
                    nn.init.ones_(parameter)
                else:
                    nn.init.zeros_(parameter)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def embed_slots(self, slots: torch.Tensor, entities: torch.Tensor) -> torch.Tensor:
        if slots.ndim != 2 or slots.shape[1] != 2:
            raise ValueError("skeleton slots must be [batch,2]")
        projected_entities = self.entity_projection(entities)
        pointer_value = slots[:, 1]
        pointer_is_mask = pointer_value.eq(self.space.max_entities)
        safe_pointer = pointer_value.clamp(
            0, max(projected_entities.shape[1] - 1, 0)
        )
        pointer = projected_entities.gather(
            1,
            safe_pointer[:, None, None].expand(
                -1, 1, projected_entities.shape[-1]
            ),
        ).squeeze(1)
        pointer = torch.where(
            pointer_is_mask[:, None],
            self.pointer_mask[None, :].expand(slots.shape[0], -1),
            pointer,
        )
        values = torch.stack(
            (
                self.operation_embedding(
                    slots[:, 0].clamp(0, self.space.operation_count)
                ),
                pointer,
            ),
            dim=1,
        )
        slot_ids = torch.arange(2, device=slots.device).unsqueeze(0)
        return values + self.slot_embedding(slot_ids)

    def forward(
        self,
        noisy_slots: torch.Tensor,
        tau: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        entities: torch.Tensor,
        pointer_mask: torch.Tensor,
        operation_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        action = self.embed_slots(noisy_slots, entities)
        action = action + self.time_mlp(
            _time_embedding(tau, action.shape[-1])
        ).unsqueeze(1)
        projected_memory = self.memory_projection(memory)
        projected_entities = self.entity_projection(entities)
        hidden = self.norm(
            self.decoder(
                action,
                projected_memory,
                memory_key_padding_mask=~memory_mask,
            )
        )
        pointer_logits = torch.einsum(
            "bd,bed->be",
            self.pointer_query(hidden[:, 1]),
            self.pointer_key(projected_entities),
        ) / math.sqrt(hidden.shape[-1])
        pointer_logits = _apply_exact_categorical_mask(
            pointer_logits,
            pointer_mask,
            name="pointer",
        )
        operation_logits = self.operation_head(hidden[:, 0])
        operation_logits = _apply_exact_categorical_mask(
            operation_logits,
            operation_mask,
            name="operation",
        )
        return {
            "operation_logits": operation_logits,
            "pointer_logits": pointer_logits,
            "hidden": self.output_projection(hidden),
        }


class DirectActionSkeletonTransformer(nn.Module):
    """One-shot geometry-conditioned operation and pointer predictor."""

    def __init__(
        self,
        space: ActionSpace,
        *,
        hidden_dim: int,
        depth: int,
        heads: int,
        dropout: float,
        model_dim: int,
        feedforward_dim: int,
        initialization: str,
    ) -> None:
        super().__init__()
        if model_dim <= 0 or feedforward_dim <= 0 or depth <= 0:
            raise ValueError("Direct Skeleton Transformer dimensions must be positive")
        if model_dim % heads:
            raise ValueError("Direct Skeleton Transformer model_dim must divide heads")
        self.space = space
        self.input_dim = int(hidden_dim)
        self.model_dim = int(model_dim)
        self.memory_projection = nn.Linear(hidden_dim, model_dim)
        self.entity_projection = nn.Linear(hidden_dim, model_dim)
        self.query_tokens = nn.Parameter(torch.randn(1, 2, model_dim) * 0.02)
        self.slot_embedding = nn.Embedding(2, model_dim)
        layer = nn.TransformerDecoderLayer(
            model_dim,
            heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(model_dim)
        self.output_projection = nn.Linear(model_dim, hidden_dim)
        self.operation_head = nn.Linear(model_dim, space.operation_count)
        self.pointer_query = nn.Linear(
            model_dim, POINTERCAD_POINTER_DIM, bias=False
        )
        self.legacy_pointer_key = nn.Linear(
            model_dim, POINTERCAD_POINTER_DIM, bias=False
        )
        self.pointer_logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32)
        )
        self.initialization = str(initialization)
        if self.initialization != "independent_xavier_v1":
            raise ValueError(
                "Direct Skeleton Transformer requires independent_xavier_v1"
            )
        self._reset_independent_xavier()

    def _reset_independent_xavier(self) -> None:
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_embedding.weight, mean=0.0, std=0.02)
        for module in (
            self.memory_projection,
            self.entity_projection,
            self.output_projection,
            self.operation_head,
            self.pointer_query,
            self.legacy_pointer_key,
        ):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        for layer in self.decoder.layers:
            for name, parameter in layer.named_parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
                elif name.endswith("weight"):
                    nn.init.ones_(parameter)
                else:
                    nn.init.zeros_(parameter)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        entities: torch.Tensor,
        pointer_keys: torch.Tensor,
        pointer_mask: torch.Tensor,
        operation_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # R12 passes explicit 128-D Pointer-CAD keys.  Accept the historical
        # five-argument direct call only as a compatibility fallback.
        if operation_mask is None:
            operation_mask = pointer_mask
            pointer_mask = pointer_keys
            pointer_keys = entities
        batch = memory.shape[0]
        slots = torch.arange(2, device=memory.device)[None, :]
        queries = self.query_tokens.expand(batch, -1, -1)
        queries = queries + self.slot_embedding(slots)
        projected_memory = self.memory_projection(memory)
        hidden = self.norm(
            self.decoder(
                queries,
                projected_memory,
                memory_key_padding_mask=~memory_mask.bool(),
            )
        )
        operation_logits = _apply_exact_categorical_mask(
            self.operation_head(hidden[:, 0]),
            operation_mask,
            name="operation",
        )
        if pointer_keys.shape[-1] != POINTERCAD_POINTER_DIM:
            pointer_keys = self.legacy_pointer_key(
                self.entity_projection(pointer_keys)
            )
        pointer_logits = torch.einsum(
            "bd,bed->be",
            F.normalize(self.pointer_query(hidden[:, 1]), dim=-1),
            F.normalize(pointer_keys, dim=-1, eps=1.0e-6),
        ) * self.pointer_logit_scale.exp().clamp(max=100.0)
        pointer_logits = _apply_exact_categorical_mask(
            pointer_logits,
            pointer_mask,
            name="pointer",
        )
        return {
            "operation_logits": operation_logits,
            "pointer_logits": pointer_logits,
            "hidden": self.output_projection(hidden),
        }


class ActionSkeletonEncoder(nn.Module):
    """Encode only information that causally precedes Profile generation."""

    def __init__(self, space: ActionSpace, hidden_dim: int) -> None:
        super().__init__()
        self.space = space
        self.operation = nn.Embedding(space.operation_count, hidden_dim)
        self.slot = nn.Embedding(2, hidden_dim)
        self.feature_family = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        slots: torch.Tensor,
        entities: torch.Tensor,
        geometry_context: torch.Tensor,
    ) -> torch.Tensor:
        if slots.ndim != 2 or slots.shape[1] != 2:
            raise ValueError("skeleton slots must be [batch,2]")
        pointer = entities.gather(
            1,
            slots[:, 1]
            .clamp(0, max(entities.shape[1] - 1, 0))[:, None, None]
            .expand(-1, 1, entities.shape[-1]),
        ).squeeze(1)
        values = torch.stack(
            (
                self.operation(slots[:, 0].clamp(0, self.space.operation_count - 1)),
                pointer,
            ),
            dim=1,
        )
        slot_ids = torch.arange(2, device=slots.device).unsqueeze(0)
        return self.output(
            (values + self.slot(slot_ids)).mean(dim=1)
            + geometry_context
            + self.feature_family.unsqueeze(0)
        )


class StateVelocityField(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_tokens: int,
        depth: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.type_embedding = nn.Embedding(5, hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        layer = nn.TransformerEncoderLayer(
            hidden_dim,
            heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=depth,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.velocity = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        flow_state: torch.Tensor,
        current: torch.Tensor,
        goal: torch.Tensor,
        action_context: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        time = self.time_mlp(_time_embedding(tau, flow_state.shape[-1])).unsqueeze(1)
        tokens = torch.cat(
            (flow_state, current, goal, action_context.unsqueeze(1), time),
            dim=1,
        )
        type_ids = torch.cat(
            (
                torch.zeros(self.num_tokens, dtype=torch.long, device=tokens.device),
                torch.ones(self.num_tokens, dtype=torch.long, device=tokens.device),
                torch.full(
                    (self.num_tokens,), 2, dtype=torch.long, device=tokens.device
                ),
                torch.tensor([3, 4], dtype=torch.long, device=tokens.device),
            )
        ).unsqueeze(0)
        hidden = self.transformer(tokens + self.type_embedding(type_ids))
        return self.velocity(self.norm(hidden[:, : self.num_tokens]))


class PointDeltaHead(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        input_dim = hidden_dim * 2
        self.current = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.goal = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward_with_features(
        self,
        current_features: torch.Tensor,
        goal_features: torch.Tensor,
        action_context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        current_context = action_context[:, None, :].expand(
            -1, current_features.shape[1], -1
        )
        goal_context = action_context[:, None, :].expand(
            -1, goal_features.shape[1], -1
        )
        current_hidden = self.current[:-1](
            torch.cat((current_features, current_context), dim=-1)
        )
        goal_hidden = self.goal[:-1](
            torch.cat((goal_features, goal_context), dim=-1)
        )
        return (
            self.current[-1](current_hidden).squeeze(-1),
            self.goal[-1](goal_hidden).squeeze(-1),
            current_hidden,
            goal_hidden,
        )

    def forward(
        self,
        current_features: torch.Tensor,
        goal_features: torch.Tensor,
        action_context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        current, goal, _, _ = self.forward_with_features(
            current_features,
            goal_features,
            action_context,
        )
        return current, goal


class ProfileProgramEncoder(nn.Module):
    """Hierarchically encode typed topology and shared-vertex geometry.

    Curve tokens are pooled into loop tokens and loop tokens into profile
    tokens.  This avoids allocating a Transformer over the full hard capacity
    (which may contain thousands of padded curve slots) while retaining curve
    order through explicit position embeddings.
    """

    def __init__(
        self,
        capacity: ProfileFlowCapacity,
        *,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.capacity = capacity
        numeric_dim = 2 + capacity.curve_geometry_dim + 2 + 1 + 1
        self.numeric = nn.Sequential(
            nn.Linear(numeric_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.curve_type = nn.Embedding(capacity.curve_type_count + 1, hidden_dim)
        self.curve_position = nn.Embedding(capacity.max_curves_per_loop, hidden_dim)
        self.loop_role = nn.Embedding(capacity.loop_role_count, hidden_dim)
        self.loop_position = nn.Embedding(capacity.max_loops_per_profile, hidden_dim)
        self.profile_position = nn.Embedding(capacity.max_profiles, hidden_dim)
        self.loop_project = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.profile_project = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    @staticmethod
    def _masked_mean(
        values: torch.Tensor,
        mask: torch.Tensor,
        *,
        dim: int,
    ) -> torch.Tensor:
        weight = mask.to(values.dtype).unsqueeze(-1)
        return (values * weight).sum(dim=dim) / weight.sum(dim=dim).clamp_min(1.0)

    def forward(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        required = {
            "profile_mask",
            "loop_mask",
            "loop_is_outer",
            "curve_mask",
            "curve_type_ids",
            "curve_geometry",
            "nurbs_control_points",
            "nurbs_control_mask",
            "nurbs_knots",
            "nurbs_knot_mask",
            "nurbs_weights",
            "nurbs_weight_mask",
        }
        missing = sorted(required - set(tensors))
        if missing:
            raise KeyError(f"ProfileProgramEncoder missing tensors: {missing}")
        curve_mask = tensors["curve_mask"].bool()
        if curve_mask.ndim != 4:
            raise ValueError("batched curve_mask must be [B,P,L,C]")
        batch, profiles, loops, curves = curve_mask.shape
        if (
            profiles != self.capacity.max_profiles
            or loops != self.capacity.max_loops_per_profile
            or curves != self.capacity.max_curves_per_loop
        ):
            raise ValueError("Profile tensor capacity differs from ProfileProgramEncoder")

        if "loop_vertex_uv" in tensors:
            vertices = tensors["loop_vertex_uv"].float()
            vertex_mask = tensors.get("loop_vertex_mask")
            if vertex_mask is None:
                raise KeyError("loop_vertex_mask is required with loop_vertex_uv")
            vertices = vertices * vertex_mask.bool().unsqueeze(-1)
        else:
            # Legacy tensors are accepted only by unit tests/migration tools.
            # Production dataset contracts require loop_vertex_uv explicitly.
            vertices = tensors["curve_geometry"].float()[..., :2]

        controls = tensors["nurbs_control_points"].float()
        control_mask = tensors["nurbs_control_mask"].bool()
        control_mean = self._masked_mean(controls, control_mask, dim=-2)
        knots = tensors["nurbs_knots"].float()
        knot_mask = tensors["nurbs_knot_mask"].bool()
        knot_mean = self._masked_mean(knots.unsqueeze(-1), knot_mask, dim=-2)
        weights = tensors["nurbs_weights"].float()
        weight_mask = tensors["nurbs_weight_mask"].bool()
        weight_mean = self._masked_mean(
            weights.unsqueeze(-1), weight_mask, dim=-2
        )
        numeric = torch.cat(
            (
                vertices,
                tensors["curve_geometry"].float(),
                control_mean,
                knot_mean,
                weight_mean,
            ),
            dim=-1,
        )
        curve_ids = tensors["curve_type_ids"].long().clamp(
            0, self.capacity.curve_type_count
        )
        curve_positions = torch.arange(curves, device=curve_mask.device)
        curve_tokens = (
            self.numeric(numeric)
            + self.curve_type(curve_ids)
            + self.curve_position(curve_positions)[None, None, None, :, :]
        )
        loop_tokens = self._masked_mean(curve_tokens, curve_mask, dim=3)
        loop_role_ids = (~tensors["loop_is_outer"].bool()).long()
        loop_positions = torch.arange(loops, device=curve_mask.device)
        loop_tokens = self.loop_project(
            loop_tokens
            + self.loop_role(loop_role_ids)
            + self.loop_position(loop_positions)[None, None, :, :]
        )
        loop_mask = tensors["loop_mask"].bool()
        profile_tokens = self._masked_mean(loop_tokens, loop_mask, dim=2)
        profile_positions = torch.arange(profiles, device=curve_mask.device)
        profile_tokens = self.profile_project(
            profile_tokens
            + self.profile_position(profile_positions)[None, :, :]
        )
        profile_mask = tensors["profile_mask"].bool()
        return self.output(self._masked_mean(profile_tokens, profile_mask, dim=1))


class DiscreteParameterPlanFlow(nn.Module):
    """Typed categorical flow with the strict order extent -> direction/FSQ."""

    def __init__(
        self,
        space: ActionSpace,
        *,
        hidden_dim: int,
        depth: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.space = space
        self.extent_embedding = nn.Embedding(space.extent_count + 1, hidden_dim)
        self.direction_embedding = nn.Embedding(space.direction_count + 1, hidden_dim)
        self.distance_embedding = nn.Embedding(
            space.parameter_codebook_size + 1, hidden_dim
        )
        self.slot_embedding = nn.Embedding(3, hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        layer = nn.TransformerDecoderLayer(
            hidden_dim,
            heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(hidden_dim)
        self.extent_head = nn.Linear(hidden_dim, space.extent_count)
        self.direction_head = nn.Linear(hidden_dim, space.direction_count)
        self.distance_head = nn.Linear(hidden_dim, space.parameter_codebook_size)

    def _conditioned_memory(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        skeleton_context: torch.Tensor,
        profile_context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        extra = torch.stack((skeleton_context, profile_context), dim=1)
        extra_mask = torch.ones(
            extra.shape[:2], dtype=torch.bool, device=extra.device
        )
        return torch.cat((memory, extra), dim=1), torch.cat(
            (memory_mask, extra_mask), dim=1
        )

    def embed_slots(self, slots: torch.Tensor) -> torch.Tensor:
        if slots.ndim != 2 or slots.shape[1] != 3:
            raise ValueError("parameter slots must be [batch,3]")
        values = torch.stack(
            (
                self.extent_embedding(
                    slots[:, 0].clamp(0, self.space.extent_count)
                ),
                self.direction_embedding(
                    slots[:, 1].clamp(0, self.space.direction_count)
                ),
                self.distance_embedding(
                    slots[:, 2].clamp(0, self.space.parameter_codebook_size)
                ),
            ),
            dim=1,
        )
        positions = torch.arange(3, device=slots.device).unsqueeze(0)
        return values + self.slot_embedding(positions)

    def forward(
        self,
        noisy_slots: torch.Tensor,
        tau: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        skeleton_context: torch.Tensor,
        profile_context: torch.Tensor,
        *,
        extent_mask: torch.Tensor | None = None,
        direction_mask: torch.Tensor | None = None,
        distance_code_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        conditioned_memory, conditioned_mask = self._conditioned_memory(
            memory,
            memory_mask,
            skeleton_context,
            profile_context,
        )
        tokens = self.embed_slots(noisy_slots)
        tokens = tokens + self.time_mlp(
            _time_embedding(tau, tokens.shape[-1])
        ).unsqueeze(1)
        hidden = self.norm(
            self.decoder(
                tokens,
                conditioned_memory,
                memory_key_padding_mask=~conditioned_mask,
            )
        )
        extent_logits = self.extent_head(hidden[:, 0])
        direction_logits = self.direction_head(hidden[:, 1])
        distance_logits = self.distance_head(hidden[:, 2])
        if extent_mask is not None:
            extent_logits = _apply_exact_categorical_mask(
                extent_logits,
                extent_mask,
                name="extent",
            )
        if direction_mask is not None:
            direction_logits = _apply_exact_categorical_mask(
                direction_logits,
                direction_mask,
                name="direction",
            )
        if distance_code_mask is not None:
            distance_logits = _apply_exact_categorical_mask(
                distance_logits,
                distance_code_mask,
                name="distance code",
            )
        return {
            "extent_logits": extent_logits,
            "direction_logits": direction_logits,
            "distance_logits": distance_logits,
            "hidden": hidden,
        }


class ParameterPlanEncoder(nn.Module):
    def __init__(self, space: ActionSpace, hidden_dim: int) -> None:
        super().__init__()
        self.space = space
        self.extent = nn.Embedding(space.extent_count, hidden_dim)
        self.direction = nn.Embedding(space.direction_count, hidden_dim)
        self.distance = nn.Embedding(space.parameter_codebook_size, hidden_dim)
        self.slot = nn.Embedding(3, hidden_dim)
        self.numeric = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        slots: torch.Tensor,
        *,
        signed_anchor: torch.Tensor,
        lower_magnitude: torch.Tensor,
        upper_magnitude: torch.Tensor,
        residual_unit: torch.Tensor,
        residual_latent: torch.Tensor,
        exact_signed_distance: torch.Tensor,
    ) -> torch.Tensor:
        if slots.ndim != 2 or slots.shape[1] != 3:
            raise ValueError("parameter slots must be [batch,3]")
        categorical = torch.stack(
            (
                self.extent(slots[:, 0].clamp(0, self.space.extent_count - 1)),
                self.direction(
                    slots[:, 1].clamp(0, self.space.direction_count - 1)
                ),
                self.distance(
                    slots[:, 2].clamp(0, self.space.parameter_codebook_size - 1)
                ),
            ),
            dim=1,
        )
        positions = torch.arange(3, device=slots.device).unsqueeze(0)
        numbers = torch.cat(
            (
                signed_anchor,
                lower_magnitude,
                upper_magnitude,
                residual_unit,
                residual_latent,
                exact_signed_distance,
            ),
            dim=-1,
        )
        return self.output(
            (categorical + self.slot(positions)).mean(dim=1)
            + self.numeric(numbers.float())
        )


class CoarseParameterEncoder(nn.Module):
    """Encode only the categorical FSQ cell and its exact physical interval.

    This context is the parent of the residual flow.  It deliberately has no
    residual or exact-distance input, which prevents the teacher-forced target
    from leaking into its own velocity prediction.
    """

    def __init__(self, space: ActionSpace, hidden_dim: int) -> None:
        super().__init__()
        self.space = space
        self.extent = nn.Embedding(space.extent_count, hidden_dim)
        self.direction = nn.Embedding(space.direction_count, hidden_dim)
        self.distance = nn.Embedding(space.parameter_codebook_size, hidden_dim)
        self.slot = nn.Embedding(3, hidden_dim)
        self.interval = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        slots: torch.Tensor,
        interval_features: torch.Tensor,
    ) -> torch.Tensor:
        if slots.ndim != 2 or slots.shape[1] != 3:
            raise ValueError("parameter slots must be [batch,3]")
        if interval_features.shape != (slots.shape[0], 3):
            raise ValueError("interval_features must be [batch,3]")
        categorical = torch.stack(
            (
                self.extent(slots[:, 0].clamp(0, self.space.extent_count - 1)),
                self.direction(
                    slots[:, 1].clamp(0, self.space.direction_count - 1)
                ),
                self.distance(
                    slots[:, 2].clamp(
                        0, self.space.parameter_codebook_size - 1
                    )
                ),
            ),
            dim=1,
        )
        positions = torch.arange(3, device=slots.device).unsqueeze(0)
        return self.output(
            (categorical + self.slot(positions)).mean(dim=1)
            + self.interval(interval_features.float())
        )


class DistanceResidualVelocityField(nn.Module):
    """Flow only in atanh residual space; absolute distance is never generated."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.state = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.anchor = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.time = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.network = nn.Sequential(
            nn.LayerNorm(hidden_dim * 6),
            nn.Linear(hidden_dim * 6, hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        flow_state: torch.Tensor,
        tau: torch.Tensor,
        geometry_context: torch.Tensor,
        skeleton_context: torch.Tensor,
        profile_context: torch.Tensor,
        parameter_context: torch.Tensor,
        interval_features: torch.Tensor,
    ) -> torch.Tensor:
        if flow_state.ndim != 2 or flow_state.shape[1] != 1:
            raise ValueError("distance residual flow state must be [batch,1]")
        if interval_features.shape != (flow_state.shape[0], 3):
            raise ValueError("interval_features must be [batch,3]")
        time = self.time(_time_embedding(tau, geometry_context.shape[-1]))
        return self.network(
            torch.cat(
                (
                    self.state(flow_state),
                    self.anchor(interval_features.float()),
                    geometry_context,
                    skeleton_context,
                    profile_context,
                    parameter_context + time,
                ),
                dim=-1,
            )
        )


class FullActionEncoder(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim * 3),
            nn.GELU(),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        skeleton_context: torch.Tensor,
        profile_context: torch.Tensor,
        parameter_context: torch.Tensor,
        geometry_context: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(
            torch.cat(
                (
                    skeleton_context,
                    profile_context,
                    parameter_context,
                    geometry_context,
                ),
                dim=-1,
            )
        )


class BranchRecoveryHead(nn.Module):
    """Predict the earliest causal module to revisit for a generated branch."""

    CONTINUE = 0
    BACKTRACK_SKELETON = 1
    BACKTRACK_PROFILE = 2
    BACKTRACK_PARAMETER = 3
    LABELS = (
        "continue",
        "backtrack_skeleton",
        "backtrack_profile",
        "backtrack_parameter",
    )

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(self.LABELS)),
        )

    def forward(self, full_action_context: torch.Tensor) -> torch.Tensor:
        return self.network(full_action_context)


class CausalCADFlowMatchingModel(nn.Module):
    """Production causal decoder for one executable sketch feature.

    There is exactly one forward dependency graph::

        geometry
          -> skeleton(operation, pointer)
          -> skeleton effect prior
          -> typed profile
          -> extent -> direction -> ordered magnitude FSQ
          -> within-bin residual flow
          -> full action effect verifier

    The Profile branch has no parameter input.  The residual branch has no
    exact-distance input.  The full verifier is a terminal scoring model and
    its outputs cannot feed back into proposal generation in the same pass.
    """

    def __init__(self, cfg: dict[str, Any], action_space: ActionSpace) -> None:
        super().__init__()
        self.architecture_contract = validate_dense1088_model_config(cfg)
        self.dense_point_memory = self.architecture_contract is not None
        if self.dense_point_memory:
            # A persistent key makes accidental legacy checkpoint loading fail
            # even where a tensor happens to have the same shape.
            self.register_buffer("dense1088_contract_version", torch.tensor(1))
        hidden = int(cfg.get("hidden_dim", 192))
        heads = int(cfg.get("num_heads", 6))
        dropout = float(cfg.get("dropout", 0.05))
        num_tokens = int(cfg.get("num_state_tokens", 8))
        if action_space.direction_count != len(Direction):
            raise ValueError(
                "ActionSpace.direction_count must equal the formal Direction "
                f"vocabulary size {len(Direction)}"
            )

        fsq_payload = cfg.get("ordered_magnitude_fsq")
        if not isinstance(fsq_payload, Mapping):
            raise ValueError(
                "model.ordered_magnitude_fsq is required; legacy Joint-FSQ "
                "cannot define the causal distance contract"
            )
        self.ordered_magnitude_fsq = OrderedMagnitudeFSQ.from_dict(fsq_payload)
        if (
            action_space.parameter_codebook_size
            != self.ordered_magnitude_fsq.bin_count
        ):
            raise ValueError(
                "ActionSpace parameter codebook differs from the ordered "
                "magnitude FSQ contract"
            )

        profile_payload = cfg.get("profile_flow")
        if not isinstance(profile_payload, Mapping) or not bool(
            profile_payload.get("enabled", False)
        ):
            raise ValueError(
                "causal CAD decoding requires model.profile_flow.enabled=true"
            )
        profile_build = {
            key: value for key, value in profile_payload.items() if key != "enabled"
        }
        profile_build.setdefault("hidden_dim", hidden)
        profile_build.setdefault("heads", heads)
        profile_build.setdefault("dropout", dropout)
        profile_build.setdefault(
            "allowed_curve_types", list(DEFAULT_PROFILE_CURVE_TYPES)
        )
        profile_config = ProfileFlowConfig.from_dict(profile_build)

        self.action_space = action_space
        self.hidden_dim = hidden
        self.num_state_tokens = num_tokens
        self.surface_encoder = SurfaceTokenEncoder(
            cfg.get("sonata") or {"backend": "tiny", "output_dim": hidden},
            hidden_dim=hidden,
            num_tokens=num_tokens,
            heads=heads,
            dropout=dropout,
        )
        pointer_brep_cfg = cfg.get("pointer_brep_encoder") or {
            "enabled": True,
            "message_layers": 2,
        }
        if not isinstance(pointer_brep_cfg, Mapping) or not bool(
            pointer_brep_cfg.get("enabled", False)
        ):
            raise ValueError(
                "R5 requires model.pointer_brep_encoder.enabled=true"
            )
        pointer_architecture = str(
            pointer_brep_cfg.get("architecture", "local_face_graph_v1")
        )
        self.pointercad_faithful = (
            pointer_architecture == "pointercad_uvnet_edge_gnn_v1"
        )
        if self.pointercad_faithful:
            self.pointer_brep_encoder = PointerCADBRepEncoder(
                hidden_dim=hidden,
                graph_layers=int(pointer_brep_cfg.get("graph_layers", 2)),
                edge_attention_heads=int(
                    pointer_brep_cfg.get("edge_attention_heads", 8)
                ),
                dropout=float(pointer_brep_cfg.get("decoder_dropout", 0.3)),
            )
        elif pointer_architecture == "local_face_graph_v1":
            self.pointer_brep_encoder = PointerBRepEntityEncoder(
                entity_feature_dim=int(cfg.get("entity_feature_dim", 16)),
                local_geometry_dim=7,
                hidden_dim=hidden,
                message_layers=int(pointer_brep_cfg.get("message_layers", 2)),
                dropout=float(pointer_brep_cfg.get("dropout", dropout)),
            )
        else:
            raise ValueError(
                "unsupported pointer BRep architecture: "
                f"{pointer_architecture!r}"
            )
        self.pointer_loss_mode = str(
            pointer_brep_cfg.get("loss", "set_cross_entropy")
        )
        if self.pointercad_faithful and self.pointer_loss_mode != (
            "pointercad_multi_positive_bce"
        ):
            raise ValueError(
                "faithful Pointer-CAD requires pointercad_multi_positive_bce"
            )
        condition_class = DensePointGeometryConditionEncoder if self.dense_point_memory else GeometryConditionEncoder
        self.condition_encoder = condition_class(
            hidden_dim=hidden,
            entity_feature_dim=hidden,
            depth=int(cfg.get("condition_depth", 2)),
            heads=heads,
            dropout=dropout,
        )
        skeleton_cfg = cfg.get("skeleton_flow") or {
            "architecture": "legacy",
        }
        if not isinstance(skeleton_cfg, Mapping):
            raise ValueError("model.skeleton_flow must be a mapping")
        skeleton_architecture = str(
            skeleton_cfg.get("architecture", "legacy")
        )
        if skeleton_architecture in {
            "transformer_base",
            "transformer_base_direct",
        }:
            skeleton_model_dim = int(skeleton_cfg.get("model_dim", 512))
            skeleton_depth = int(skeleton_cfg.get("num_layers", 6))
            skeleton_heads = int(skeleton_cfg.get("num_heads", 8))
            skeleton_ffn = int(skeleton_cfg.get("feedforward_dim", 2048))
            expected_base = (512, 6, 8, 2048)
            experimental_capacity_scale = skeleton_cfg.get(
                "experimental_capacity_scale", False
            )
            if not isinstance(experimental_capacity_scale, bool):
                raise ValueError(
                    "skeleton_flow.experimental_capacity_scale must be boolean"
                )
            if (
                skeleton_model_dim,
                skeleton_depth,
                skeleton_heads,
                skeleton_ffn,
            ) != expected_base and not experimental_capacity_scale:
                raise ValueError(
                    "transformer_base Skeleton must use "
                    "model_dim=512, num_layers=6, num_heads=8, "
                    "feedforward_dim=2048 unless the isolated capacity-grid "
                    "experiment explicitly enables experimental_capacity_scale"
                )
            if skeleton_model_dim <= 0 or skeleton_depth <= 0:
                raise ValueError("scaled Skeleton dimensions must be positive")
            if skeleton_heads <= 0 or skeleton_model_dim % skeleton_heads != 0:
                raise ValueError(
                    "scaled Skeleton model_dim must be divisible by num_heads"
                )
            if skeleton_ffn < skeleton_model_dim:
                raise ValueError(
                    "scaled Skeleton feedforward_dim cannot be smaller than model_dim"
                )
        elif skeleton_architecture == "legacy":
            skeleton_model_dim = hidden
            skeleton_depth = int(cfg.get("action_flow_depth", 2))
            skeleton_heads = heads
            skeleton_ffn = hidden * 4
        else:
            raise ValueError(
                "model.skeleton_flow.architecture must be legacy or "
                "transformer_base/transformer_base_direct"
            )
        self.skeleton_generation_mode = (
            "direct"
            if skeleton_architecture == "transformer_base_direct"
            else "ctmc"
        )
        skeleton_type = (
            DirectActionSkeletonTransformer
            if self.skeleton_generation_mode == "direct"
            else DiscreteActionSkeletonFlow
        )
        self.skeleton_flow = skeleton_type(
            action_space,
            hidden_dim=hidden,
            depth=skeleton_depth,
            heads=skeleton_heads,
            dropout=float(skeleton_cfg.get("dropout", dropout)),
            model_dim=skeleton_model_dim,
            feedforward_dim=skeleton_ffn,
            initialization=str(
                skeleton_cfg.get("initialization", "pytorch_default")
            ),
        )
        self.skeleton_encoder = ActionSkeletonEncoder(action_space, hidden)

        state_kwargs = {
            "hidden_dim": hidden,
            "num_tokens": num_tokens,
            "depth": int(cfg.get("state_flow_depth", 2)),
            "heads": heads,
            "dropout": dropout,
        }
        self.skeleton_state_prior = StateVelocityField(**state_kwargs)
        self.skeleton_delta_prior = PointDeltaHead(hidden, dropout)

        self.profile_flow = profile_config.build()
        self.profile_program_encoder = ProfileProgramEncoder(
            profile_config.capacity,
            hidden_dim=hidden,
        )
        self.parameter_flow = DiscreteParameterPlanFlow(
            action_space,
            hidden_dim=hidden,
            depth=int(cfg.get("parameter_flow_depth", 2)),
            heads=heads,
            dropout=dropout,
        )
        self.coarse_parameter_encoder = CoarseParameterEncoder(
            action_space, hidden
        )
        self.distance_residual_flow = DistanceResidualVelocityField(
            hidden, dropout
        )
        self.parameter_encoder = ParameterPlanEncoder(action_space, hidden)
        self.full_action_encoder = FullActionEncoder(hidden)
        self.full_state_verifier = StateVelocityField(**state_kwargs)
        self.full_delta_verifier = PointDeltaHead(hidden, dropout)
        self.branch_recovery_head = BranchRecoveryHead(hidden, dropout)
        if self.dense_point_memory:
            self.surface_encoder.backbone.requires_grad_(False)
            self.surface_encoder.backbone.eval()

    def prepare_for_execution(self, device: torch.device) -> None:
        self.surface_encoder.prepare_for_execution(device)
        if self.dense_point_memory:
            self.surface_encoder.backbone.requires_grad_(False)
            self.surface_encoder.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.dense_point_memory:
            self.surface_encoder.backbone.eval()
        return self

    def _dense_surface(self, points, normals, mask):
        if points.ndim != 3 or points.shape[-1] != 3 or normals.shape != points.shape:
            raise ValueError("dense surface requires matching [B,P,3] xyz and normals")
        if mask.shape != points.shape[:2] or points.shape[1] == 0:
            raise ValueError("dense surface requires a matching [B,P] mask and at least one slot")
        if not torch.isfinite(points[mask]).all() or not torch.isfinite(normals[mask]).all():
            raise ValueError("active dense xyz/normal values must be finite")
        safe_mask = mask.bool().clone()
        safe_mask[~safe_mask.any(-1), 0] = True
        features, summary = self.surface_encoder(
            _clean_masked_features(points, mask), _clean_masked_features(normals, mask), safe_mask)
        return _clean_masked_features(features, mask), summary

    def _encode_dense_geometry(self, batch, *, include_next):
        current_mask = batch.get("current_point_mask", batch["point_mask"]).bool()
        goal_mask = batch.get("goal_point_mask", batch["point_mask"]).bool()
        if not goal_mask.any(-1).all():
            raise ValueError("dense1088 requires at least one valid target-cloud point per row")
        current, current_summary = self._dense_surface(batch["current_points"], batch["current_normals"], current_mask)
        goal, goal_summary = self._dense_surface(batch["goal_points"], batch["goal_normals"], goal_mask)
        entity_mask = batch["entity_mask"].bool()
        if not (batch["pointer_mask"].bool() & entity_mask).any(-1).all():
            raise ValueError("every sample must have a legal support entity")
        if (batch["pointer_mask"].bool() & ~entity_mask).any():
            raise ValueError("pointer_mask must be a subset of entity_mask")
        face_mask = batch["pointercad_face_mask"].bool() & entity_mask
        edge_faces = batch["pointercad_edge_faces"].long()
        safe_faces = edge_faces.clamp(0, entity_mask.shape[1] - 1)
        endpoints = face_mask.gather(1, safe_faces.flatten(1)).reshape_as(edge_faces).all(-1)
        edge_mask = (batch["pointercad_edge_mask"].bool() & endpoints
                     & edge_faces.ge(0).all(-1) & edge_faces.lt(entity_mask.shape[1]).all(-1))
        with torch.autocast(device_type=current.device.type, enabled=False):
            pointer_entities, pointer_keys = self.pointer_brep_encoder(
                _clean_masked_features(batch["pointercad_face_grids"].float(), face_mask), face_mask,
                _clean_masked_features(batch["pointercad_edge_grids"].float(), edge_mask),
                safe_faces, edge_mask, batch["pointercad_edge_reverse_index"], entity_mask)
        memory, memory_mask, entities = self.condition_encoder(
            current, goal, current_summary, goal_summary, current_mask, goal_mask,
            pointer_entities, entity_mask)
        result = dict(current_features=current, goal_features=goal,
                      current_tokens=current_summary, goal_tokens=goal_summary,
                      current_point_mask=current_mask, goal_point_mask=goal_mask,
                      memory=memory, memory_mask=memory_mask,
                      entities=entities, pointer_keys=pointer_keys)
        self.last_geometry_shapes = {key: list(value.shape) for key, value in result.items()}
        if include_next:
            next_mask = batch.get("next_point_mask", batch["point_mask"]).bool()
            _, result["next_tokens"] = self._dense_surface(batch["next_points"], batch["next_normals"], next_mask)
        return result

    @staticmethod
    def _profile_delta_mask(encoded):
        masks = []
        for side in ("current", "goal"):
            feature = encoded[f"{side}_features"]
            masks.append(encoded.get(f"{side}_point_mask", torch.ones(
                feature.shape[:2], dtype=torch.bool, device=feature.device)))
        return torch.cat(masks, dim=1).bool()

    def encode_geometry(
        self,
        batch: dict[str, torch.Tensor],
        *,
        include_next: bool,
    ) -> dict[str, torch.Tensor]:
        if self.dense_point_memory:
            return self._encode_dense_geometry(batch, include_next=include_next)
        point_mask = batch["point_mask"].bool()
        current_features, current_tokens = self.surface_encoder(
            batch["current_points"], batch["current_normals"], point_mask
        )
        goal_features, goal_tokens = self.surface_encoder(
            batch["goal_points"], batch["goal_normals"], point_mask
        )
        entity_features = batch["entity_features"]
        local_geometry = batch.get("face_local_geometry")
        local_geometry_mask = batch.get("face_local_geometry_mask")
        entity_adjacency = batch.get("entity_adjacency")
        if local_geometry is None or local_geometry_mask is None:
            local_geometry = entity_features.new_zeros(
                entity_features.shape[0], entity_features.shape[1], 1, 7
            )
            local_geometry_mask = torch.zeros(
                entity_features.shape[0],
                entity_features.shape[1],
                1,
                dtype=torch.bool,
                device=entity_features.device,
            )
        if entity_adjacency is None:
            entity_adjacency = torch.zeros(
                entity_features.shape[0],
                entity_features.shape[1],
                entity_features.shape[1],
                dtype=torch.bool,
                device=entity_features.device,
            )
        if self.pointercad_faithful:
            required = (
                "pointercad_face_grids",
                "pointercad_face_mask",
                "pointercad_edge_grids",
                "pointercad_edge_faces",
                "pointercad_edge_mask",
                "pointercad_edge_reverse_index",
            )
            missing = [name for name in required if name not in batch]
            if missing:
                raise ValueError(
                    f"Pointer-CAD batch is missing tensors: {missing}"
                )
            # CUDA scatter/index updates inside the Pointer-CAD BRep graph are
            # not consistently autocast-aware.  Keep this geometry branch in
            # FP32; the surrounding Sonata/Transformer path retains its
            # configured mixed-precision policy.
            pointer_device_type = batch["pointercad_face_grids"].device.type
            with torch.autocast(
                device_type=pointer_device_type,
                enabled=False,
            ):
                pointer_entities, pointer_keys = self.pointer_brep_encoder(
                    batch["pointercad_face_grids"].float(),
                    batch["pointercad_face_mask"],
                    batch["pointercad_edge_grids"].float(),
                    batch["pointercad_edge_faces"],
                    batch["pointercad_edge_mask"],
                    batch["pointercad_edge_reverse_index"],
                    batch["entity_mask"],
                )
        else:
            pointer_entities = self.pointer_brep_encoder(
                entity_features,
                local_geometry,
                local_geometry_mask,
                entity_adjacency,
                batch["entity_mask"],
            )
            pointer_keys = None
        memory, memory_mask, entities = self.condition_encoder(
            current_tokens,
            goal_tokens,
            pointer_entities,
            batch["entity_mask"],
        )
        result = {
            "current_features": current_features,
            "current_tokens": current_tokens,
            "goal_features": goal_features,
            "goal_tokens": goal_tokens,
            "memory": memory,
            "memory_mask": memory_mask,
            "entities": entities,
        }
        if pointer_keys is not None:
            result["pointer_keys"] = pointer_keys
        if include_next:
            _, next_tokens = self.surface_encoder(
                batch["next_points"], batch["next_normals"], point_mask
            )
            result["next_tokens"] = next_tokens
        return result

    def skeleton_condition(
        self,
        skeleton_slots: torch.Tensor,
        encoded: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        return self.skeleton_encoder(
            skeleton_slots,
            encoded["entities"],
            encoded["memory"][:, 0],
        )

    @staticmethod
    def pointer_condition(
        skeleton_slots: torch.Tensor,
        encoded: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        entities = encoded["entities"]
        if entities.shape[1] <= 0:
            raise ValueError("at least one BRep entity is required")
        return entities.gather(
            1,
            skeleton_slots[:, 1]
            .clamp(0, entities.shape[1] - 1)[:, None, None]
            .expand(-1, 1, entities.shape[-1]),
        ).squeeze(1)

    def _predict_skeleton_logits(
        self,
        encoded: Mapping[str, torch.Tensor],
        pointer_mask: torch.Tensor,
        operation_mask: torch.Tensor,
        *,
        noisy_slots: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if getattr(self, "skeleton_generation_mode", "ctmc") == "direct":
            return self.skeleton_flow(
                encoded["memory"],
                encoded["memory_mask"],
                encoded["entities"],
                encoded.get("pointer_keys", encoded["entities"]),
                pointer_mask,
                operation_mask,
            )
        if noisy_slots is None or tau is None:
            raise ValueError("Skeleton CTMC prediction requires noisy slots and tau")
        return self.skeleton_flow(
            noisy_slots,
            tau,
            encoded["memory"],
            encoded["memory_mask"],
            encoded["entities"],
            pointer_mask,
            operation_mask=operation_mask,
        )

    @torch.no_grad()
    def sample_skeleton_parents(
        self,
        encoded: Mapping[str, torch.Tensor],
        pointer_mask: torch.Tensor,
        operation_executable_mask: torch.Tensor,
        *,
        steps: int,
        temperature: float,
    ) -> torch.Tensor:
        """Sample one complete executable Skeleton parent for every row."""

        batch = encoded["memory"].shape[0]
        if pointer_mask.shape[0] != batch:
            raise ValueError("pointer_mask batch differs from encoded geometry")
        if operation_executable_mask.shape != (
            batch,
            self.action_space.operation_count,
        ):
            raise ValueError(
                "operation_executable_mask must be [batch,operation]"
            )
        if getattr(self, "skeleton_generation_mode", "ctmc") == "direct":
            output = self._predict_skeleton_logits(
                encoded,
                pointer_mask,
                operation_executable_mask,
            )
            selected = []
            scale = max(float(temperature), 1.0e-4)
            for name in ACTION_SKELETON_SLOT_NAMES:
                probability = torch.softmax(
                    output[f"{name}_logits"].float() / scale,
                    dim=-1,
                )
                selected.append(torch.multinomial(probability, 1).squeeze(1))
            return torch.stack(selected, dim=1)
        slots = torch.tensor(
            self.action_space.skeleton_mask_tokens,
            device=encoded["memory"].device,
            dtype=torch.long,
        )[None, :].expand(batch, -1).clone()
        count = max(int(steps), 1)
        for index in range(count):
            t0 = index / count
            t1 = (index + 1) / count
            output = self._predict_skeleton_logits(
                encoded,
                pointer_mask,
                operation_executable_mask,
                noisy_slots=slots,
                tau=torch.full((batch,), t0, device=slots.device),
            )
            hazard = min(1.0, (t1 - t0) / max(1.0 - t0, 1.0e-8))
            for slot, name in enumerate(ACTION_SKELETON_SLOT_NAMES):
                masked = slots[:, slot].eq(
                    self.action_space.skeleton_mask_tokens[slot]
                )
                if not masked.any():
                    continue
                reveal = torch.rand(batch, device=slots.device).lt(hazard) & masked
                if index == count - 1:
                    reveal = masked
                if not reveal.any():
                    continue
                probability = torch.softmax(
                    output[f"{name}_logits"][reveal].float()
                    / max(float(temperature), 1.0e-4),
                    dim=-1,
                )
                slots[reveal, slot] = torch.multinomial(
                    probability, 1
                ).squeeze(1)
        return slots

    @torch.no_grad()
    def topk_skeletons(
        self,
        encoded: Mapping[str, torch.Tensor],
        pointer_mask: torch.Tensor,
        *,
        operation_executable_mask: torch.Tensor,
        count: int,
        temperature: float,
        forced_pointer_id: int | None = None,
        forced_operation_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact conditioned operation/pointer Top-K from the masked state."""

        if encoded["memory"].shape[0] != 1 or pointer_mask.shape[0] != 1:
            raise ValueError("topk_skeletons expects one CAD state")
        if operation_executable_mask.shape != (
            self.action_space.operation_count,
        ):
            raise ValueError("operation_executable_mask has the wrong shape")
        requested = max(int(count), 1)
        operation_mask = operation_executable_mask[None, :]
        if getattr(self, "skeleton_generation_mode", "ctmc") == "direct":
            output = self._predict_skeleton_logits(
                encoded,
                pointer_mask,
                operation_mask,
            )
        else:
            slots = torch.tensor(
                self.action_space.skeleton_mask_tokens,
                device=encoded["memory"].device,
                dtype=torch.long,
            )[None, :]
            output = self.skeleton_flow(
                slots,
                torch.zeros(1, device=slots.device),
                encoded["memory"],
                encoded["memory_mask"],
                encoded["entities"],
                pointer_mask,
                operation_mask=operation_mask,
            )
        scale = max(float(temperature), 1.0e-4)
        operation_logp = torch.log_softmax(
            output["operation_logits"][0].float() / scale, dim=-1
        )
        if forced_operation_id is not None:
            operation_id = int(forced_operation_id)
            if not 0 <= operation_id < operation_logp.shape[0]:
                raise ValueError("forced_operation_id is outside the operation space")
            if not bool(operation_executable_mask[operation_id]):
                raise ValueError("forced_operation_id is not executable")
            operation_logp = torch.full_like(operation_logp, -torch.inf)
            # An externally supplied operation is a condition, not model
            # evidence, and therefore contributes zero policy log probability.
            operation_logp[operation_id] = 0.0
        pointer_logits = output["pointer_logits"][0].float().masked_fill(
            ~pointer_mask[0].bool(), -torch.inf
        )
        if forced_pointer_id is None:
            pointer_logp = torch.log_softmax(pointer_logits / scale, dim=-1)
        else:
            pointer_id = int(forced_pointer_id)
            if not 0 <= pointer_id < pointer_logits.shape[0]:
                raise ValueError("forced_pointer_id is outside the entity table")
            if not bool(pointer_mask[0, pointer_id]):
                raise ValueError("forced_pointer_id is not an eligible pointer")
            pointer_logp = torch.full_like(pointer_logits, -torch.inf)
            # This is p(operation | geometry, externally fixed pointer). The
            # intervention is not model evidence and contributes zero logp.
            pointer_logp[pointer_id] = 0.0
        joint = operation_logp[:, None] + pointer_logp[None, :]
        finite = torch.isfinite(joint)
        available = int(finite.sum().item())
        if available <= 0:
            raise RuntimeError("structured Skeleton beam has no finite pair")
        values, flat = joint.flatten().topk(min(requested, available))
        pointer_count = joint.shape[1]
        result = torch.stack(
            (flat.div(pointer_count, rounding_mode="floor"), flat % pointer_count),
            dim=1,
        )
        return result.long(), values

    @staticmethod
    def _profile_planes_for_skeleton(
        batch: Mapping[str, Any],
        skeleton_slots: torch.Tensor,
        *,
        max_profiles: int,
    ) -> torch.Tensor:
        entities = batch.get("entities")
        scales = batch.get("normalization_scale")
        if not isinstance(entities, list) or not isinstance(scales, torch.Tensor):
            raise ValueError(
                "exposure training requires entities and normalization_scale"
            )
        if len(entities) != skeleton_slots.shape[0]:
            raise ValueError("entity rows differ from Skeleton parent batch")
        result = torch.zeros(
            (skeleton_slots.shape[0], max_profiles, 4, 3),
            dtype=torch.float32,
            device=skeleton_slots.device,
        )
        for row, pointer in enumerate(skeleton_slots[:, 1].detach().cpu().tolist()):
            entity_table = entities[row]
            if not isinstance(entity_table, list) or not 0 <= pointer < len(entity_table):
                raise ValueError("sampled pointer is outside its entity table")
            entity = entity_table[pointer]
            plane = SupportPlane.from_origin_normal(
                entity["support_origin_mm"], entity["normal"]
            )
            value = torch.tensor(
                [plane.origin, plane.axis_u, plane.axis_v, plane.normal],
                dtype=torch.float32,
                device=skeleton_slots.device,
            )
            value[0] /= scales[row].float().clamp_min(1.0e-8)
            result[row] = value.unsqueeze(0).expand(max_profiles, -1, -1)
        return result

    @staticmethod
    def _mix_profile_rows(
        clean: Mapping[str, torch.Tensor],
        student: Mapping[str, torch.Tensor],
        chosen: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for name, clean_value in clean.items():
            student_value = student.get(name)
            if student_value is None or student_value.shape != clean_value.shape:
                raise ValueError(f"student Profile tensor differs for {name}")
            view = chosen.reshape(
                (chosen.shape[0],) + (1,) * (clean_value.ndim - 1)
            )
            result[name] = torch.where(view, student_value, clean_value)
        return result

    @staticmethod
    def _profile_target_tensors(
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        required = (
            "profile_mask",
            "plane",
            "loop_mask",
            "loop_is_outer",
            "loop_vertex_uv",
            "loop_vertex_mask",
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
        )
        missing = [name for name in required if f"profile_{name}" not in batch]
        if missing:
            raise KeyError(
                "causal Profile Flow requires the canonical shared-vertex "
                "contract; missing " + ", ".join(missing)
            )
        return {name: batch[f"profile_{name}"] for name in required}

    @staticmethod
    def _integrate_state_tokens(
        field: StateVelocityField,
        encoded: Mapping[str, torch.Tensor],
        action_context: torch.Tensor,
        *,
        steps: int,
    ) -> torch.Tensor:
        state = encoded["current_tokens"]
        current = encoded["current_tokens"]
        goal = encoded["goal_tokens"]
        count = max(int(steps), 1)
        dt = 1.0 / count
        for index in range(count):
            tau = torch.full(
                (state.shape[0],),
                index * dt,
                dtype=torch.float32,
                device=state.device,
            )
            state = state + dt * field(
                state, current, goal, action_context, tau
            )
        return state

    @staticmethod
    def _delta_loss(
        logits: torch.Tensor,
        target: torch.Tensor,
        point_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not point_mask.any():
            zero = logits[point_mask].sum()
            return zero, zero, zero
        bce = F.binary_cross_entropy_with_logits(
            logits[point_mask].float(), target[point_mask].float()
        )
        dice = _dice_loss(logits, target, point_mask)
        return bce + dice, bce, dice

    def _effect_training_loss(
        self,
        *,
        prefix: str,
        state_field: StateVelocityField,
        delta_head: PointDeltaHead,
        encoded: Mapping[str, torch.Tensor],
        action_context: torch.Tensor,
        batch: Mapping[str, torch.Tensor],
        endpoint_weight: float,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        batch_size = action_context.shape[0]
        tau = torch.rand(batch_size, device=action_context.device)
        tau_view = tau[:, None, None]
        current = encoded["current_tokens"].detach()
        target = encoded["next_tokens"].detach()
        goal = encoded["goal_tokens"].detach()
        state = (1.0 - tau_view) * current + tau_view * target
        target_velocity = target - current
        velocity = state_field(state, current, goal, action_context, tau)
        velocity_loss = F.mse_loss(
            velocity.float(), target_velocity.float()
        )
        endpoint = state + (1.0 - tau_view) * velocity
        endpoint_loss = F.mse_loss(endpoint.float(), target.float())

        (
            current_logits,
            goal_logits,
            current_features,
            goal_features,
        ) = delta_head.forward_with_features(
            encoded["current_features"],
            encoded["goal_features"],
            action_context,
        )
        point_mask = batch["point_mask"].bool()
        current_delta, current_bce, current_dice = self._delta_loss(
            current_logits,
            batch["current_change_target"],
            encoded.get("current_point_mask", point_mask),
        )
        goal_delta, goal_bce, goal_dice = self._delta_loss(
            goal_logits,
            batch["goal_change_target"],
            encoded.get("goal_point_mask", point_mask),
        )
        state_loss = velocity_loss + float(endpoint_weight) * endpoint_loss
        delta_loss = current_delta + goal_delta
        metrics = {
            f"loss_{prefix}_state_velocity": velocity_loss.detach(),
            f"loss_{prefix}_state_endpoint": endpoint_loss.detach(),
            f"loss_{prefix}_delta_current_bce": current_bce.detach(),
            f"loss_{prefix}_delta_current_dice": current_dice.detach(),
            f"loss_{prefix}_delta_goal_bce": goal_bce.detach(),
            f"loss_{prefix}_delta_goal_dice": goal_dice.detach(),
        }
        values = {
            "state_loss": state_loss,
            "delta_loss": delta_loss,
            "current_logits": current_logits,
            "goal_logits": goal_logits,
            "current_features": current_features,
            "goal_features": goal_features,
        }
        return state_loss + delta_loss, values, metrics

    @staticmethod
    def _slot_loss(
        logits: torch.Tensor,
        target: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        if active.any():
            return F.cross_entropy(
                logits[active].float(),
                target[active].long(),
            )
        # Execution-contract masks deliberately encode forbidden classes as
        # -inf.  Multiplying the full logits sum by zero would therefore make
        # an otherwise valid inactive slot produce ``-inf * 0 == NaN``.  An
        # empty indexed sum is an exact differentiable zero and never reads a
        # forbidden logit value.
        return logits[active].sum()

    @staticmethod
    def _pointer_set_loss(
        logits: torch.Tensor,
        positive_mask: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Maximize probability mass assigned to any equivalent pointer."""

        if positive_mask.shape != logits.shape:
            raise ValueError("pointer_positive_mask must match pointer logits")
        if active.any():
            selected_logits = logits[active].float()
            selected_positive = positive_mask[active].bool()
            if not selected_positive.any(dim=-1).all():
                raise ValueError("an active pointer row has no positive candidate")
            numerator = torch.logsumexp(
                selected_logits.masked_fill(~selected_positive, -torch.inf),
                dim=-1,
            )
            denominator = torch.logsumexp(selected_logits, dim=-1)
            return (denominator - numerator).mean()
        return logits[active].sum()

    @staticmethod
    def _pointercad_bce_loss(
        logits: torch.Tensor,
        positive_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Pointer-CAD BCE over every valid candidate and a multi-hot target."""

        if positive_mask.shape != logits.shape or candidate_mask.shape != logits.shape:
            raise ValueError("Pointer-CAD pointer masks must match pointer logits")
        row_losses: list[torch.Tensor] = []
        for row in torch.nonzero(active, as_tuple=False).flatten().tolist():
            valid = candidate_mask[row].bool() & torch.isfinite(logits[row])
            positives = positive_mask[row].bool() & valid
            if not valid.any() or not positives.any():
                raise ValueError("an active Pointer-CAD row has no valid positive")
            row_losses.append(F.binary_cross_entropy_with_logits(
                logits[row, valid].float(),
                positives[valid].float(),
            ))
        if row_losses:
            return torch.stack(row_losses).mean()
        return logits[active].sum()

    @staticmethod
    def _set_topk_accuracy(
        logits: torch.Tensor,
        positive_mask: torch.Tensor,
        active: torch.Tensor,
        k: int,
    ) -> torch.Tensor:
        if not active.any():
            return logits[active].sum().detach()
        count = min(int(k), logits.shape[-1])
        indices = logits[active].topk(count, dim=-1).indices
        positives = positive_mask[active].bool().gather(1, indices)
        return positives.any(dim=-1).float().mean()

    def _parameter_teacher_forcing_losses(
        self,
        clean: torch.Tensor,
        valid: torch.Tensor,
        encoded: Mapping[str, torch.Tensor],
        skeleton_context: torch.Tensor,
        profile_context: torch.Tensor,
        extent_executable_mask: torch.Tensor,
        extent_direction_compatibility: torch.Tensor,
        extent_distance_valid: torch.Tensor,
        *,
        parent_probability: float = 0.0,
        categorical_corruption_probability: float = 0.0,
        distance_fsq_training: Mapping[str, Any] | None = None,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        """Three independent passes enforce extent -> direction -> FSQ.

        Child targets are masked during a parent prediction.  During each
        child prediction its clean parents are teacher-forced.  Consequently
        no head can infer its target from a sibling's clean token.
        """

        batch = clean.shape[0]
        device = clean.device
        masks = torch.tensor(
            self.action_space.parameter_mask_tokens,
            device=device,
            dtype=torch.long,
        )[None, :].expand(batch, -1)
        losses: dict[str, torch.Tensor] = {}
        distance_metrics: dict[str, torch.Tensor] = {}
        distance_training = _normalise_distance_fsq_training(
            distance_fsq_training
        )
        if extent_executable_mask.shape != (
            batch,
            self.action_space.extent_count,
        ):
            raise ValueError("extent_executable_mask must be [batch,extent]")
        if extent_direction_compatibility.shape != (
            batch,
            self.action_space.extent_count,
            self.action_space.direction_count,
        ):
            raise ValueError(
                "extent_direction_compatibility must be [batch,extent,direction]"
            )
        if extent_distance_valid.shape != (
            batch,
            self.action_space.extent_count,
        ):
            raise ValueError("extent_distance_valid must be [batch,extent]")
        rows = torch.arange(batch, device=device)
        clean_extent = clean[:, 0]
        if not extent_executable_mask[rows, clean_extent].all():
            raise ValueError("parameter GT contains a non-executable extent")
        clean_direction_mask = extent_direction_compatibility[
            rows, clean_extent
        ]
        if not clean_direction_mask[rows, clean[:, 1]].all():
            raise ValueError("parameter GT direction is incompatible with extent")
        clean_distance_valid = extent_distance_valid[rows, clean_extent]
        if not torch.equal(clean_distance_valid, valid[:, 2].bool()):
            raise ValueError(
                "parameter distance validity differs from execution contract"
            )
        training_parents = clean.clone()
        parent_used = torch.zeros_like(clean, dtype=torch.bool)
        for slot, name in enumerate(PARAMETER_SCHEMA_SLOT_NAMES):
            tau = torch.rand(batch, device=device).clamp(1.0e-3, 1.0 - 1.0e-3)
            noisy = masks.clone()
            if slot:
                noisy[:, :slot] = training_parents[:, :slot]
            reveal = torch.rand(batch, device=device) < tau
            reveal |= ~valid[:, slot].bool()
            noisy[:, slot] = torch.where(reveal, clean[:, slot], masks[:, slot])
            active = ~reveal & valid[:, slot].bool()
            if valid[:, slot].any() and not active.any():
                row = torch.nonzero(valid[:, slot], as_tuple=False)[0, 0]
                noisy[row, slot] = masks[row, slot]
                active[row] = True
            selected_extent = (
                training_parents[:, 0] if slot else clean_extent
            )
            extent_mask = extent_executable_mask
            direction_mask = extent_direction_compatibility[
                rows, selected_extent
            ]
            if not direction_mask[rows, clean[:, 1]].all():
                raise ValueError(
                    "scheduled extent parent forbids the clean direction target"
                )
            selected_distance_valid = extent_distance_valid[
                rows, selected_extent
            ]
            if not torch.equal(selected_distance_valid, clean_distance_valid):
                raise ValueError(
                    "scheduled extent parent changes distance-slot validity"
                )
            distance_mask = torch.ones(
                (batch, self.action_space.parameter_codebook_size),
                dtype=torch.bool,
                device=device,
            )
            distance_mask[~selected_distance_valid, 1:] = False
            output = self.parameter_flow(
                noisy,
                tau,
                encoded["memory"],
                encoded["memory_mask"],
                skeleton_context,
                profile_context,
                extent_mask=extent_mask,
                direction_mask=direction_mask,
                distance_code_mask=distance_mask,
            )
            logits = output[f"{name}_logits"]
            if name == "distance":
                ordered_losses = ordered_code_training_losses(
                    logits,
                    clean[:, slot],
                    active,
                    torch.zeros(batch, dtype=torch.long, device=device),
                    bin_count=self.action_space.parameter_codebook_size,
                    ordinal_weight=float(
                        distance_training.get("ordinal_loss_weight", 0.0)
                    ),
                    class_balance_power=float(
                        distance_training.get("class_balance_power", 0.0)
                    ),
                    class_balance_max_weight=float(
                        distance_training.get("class_balance_max_weight", 1.0)
                    ),
                    topk_boundary=int(distance_training.get("topk_boundary", 8)),
                    topk_margin=float(distance_training.get("topk_margin", 0.0)),
                    topk_margin_weight=float(
                        distance_training.get("topk_margin_weight", 0.0)
                    ),
                    tolerance_bins=int(
                        distance_training.get("tolerance_bins", 0)
                    ),
                    tolerance_nll_weight=float(
                        distance_training.get("tolerance_nll_weight", 0.0)
                    ),
                    tolerance_boundary_weight=float(
                        distance_training.get(
                            "tolerance_boundary_weight", 0.0
                        )
                    ),
                    diversity_weight=float(
                        distance_training.get("diversity_weight", 0.0)
                    ),
                    diversity_candidates=int(
                        distance_training.get("diversity_candidates", 3)
                    ),
                    diversity_max_logit_gap=float(
                        distance_training.get(
                            "diversity_max_logit_gap", 1.5
                        )
                    ),
                )
                losses[name] = float(
                    distance_training.get("loss_weight", 1.0)
                ) * ordered_losses["total"]
                distance_metrics = {
                    f"parameter_distance_fsq_{key}": value.detach()
                    for key, value in ordered_losses.items()
                    if key != "total"
                }
            else:
                losses[name] = self._slot_loss(
                    logits, clean[:, slot], active
                )

            if slot >= 2 or (
                float(parent_probability) <= 0.0
                and float(categorical_corruption_probability) <= 0.0
            ):
                continue
            parent_input = masks.clone()
            if slot:
                parent_input[:, :slot] = training_parents[:, :slot]
            parent_output = self.parameter_flow(
                parent_input,
                torch.zeros(batch, device=device),
                encoded["memory"],
                encoded["memory_mask"],
                skeleton_context,
                profile_context,
                extent_mask=extent_mask,
                direction_mask=direction_mask,
                distance_code_mask=distance_mask,
            )
            predicted = parent_output[f"{name}_logits"].argmax(dim=-1)
            use_student = torch.rand(batch, device=device).lt(
                float(parent_probability)
            )
            use_corruption = torch.rand(batch, device=device).lt(
                float(categorical_corruption_probability)
            )
            if slot == 0:
                safe = extent_executable_mask.clone()
                clean_direction_index = clean[:, 1][:, None, None].expand(
                    -1, self.action_space.extent_count, 1
                )
                safe &= extent_direction_compatibility.gather(
                    2, clean_direction_index
                ).squeeze(2)
                safe &= extent_distance_valid.eq(
                    clean_distance_valid[:, None]
                )
            else:
                safe = direction_mask
            predicted_safe = safe[rows, predicted]
            use_student &= predicted_safe
            alternative = sample_alternative_from_mask(
                clean[:, slot], safe
            )
            selected = torch.where(use_student, predicted, clean[:, slot])
            selected = torch.where(use_corruption, alternative, selected)
            training_parents[:, slot] = selected
            parent_used[:, slot] = selected.ne(clean[:, slot])
        parent_metrics = {
            "parameter_parent_extent_changed": (
                parent_used[:, 0].float().mean().detach()
            ),
            "parameter_parent_direction_changed": (
                parent_used[:, 1].float().mean().detach()
            ),
        }
        return (
            torch.stack(tuple(losses.values())).sum(),
            losses,
            training_parents,
            parent_metrics,
            distance_metrics,
        )

    def compute_skeleton_pretrain_losses(
        self,
        batch: dict[str, torch.Tensor],
        *,
        operation_weight: float = 1.0,
        pointer_weight: float = 1.5,
        fully_masked_probability: float = 0.5,
        force_fully_masked: bool = False,
        topk_boundary: int = 8,
        topk_margin: float = 0.05,
        pointer_topk_weight: float = 0.0,
        pair_topk_weight: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Train the configured geometry-conditioned Skeleton predictor."""

        if operation_weight <= 0.0 or pointer_weight <= 0.0:
            raise ValueError("Skeleton pretrain loss weights must be positive")
        if not 0.0 <= fully_masked_probability <= 1.0:
            raise ValueError("fully_masked_probability must be in [0,1]")
        if int(topk_boundary) <= 0:
            raise ValueError("topk_boundary must be positive")
        if min(topk_margin, pointer_topk_weight, pair_topk_weight) < 0.0:
            raise ValueError("Top-K margin settings must be nonnegative")

        encoded = self.encode_geometry(batch, include_next=False)
        skeleton = batch["skeleton_slots"].long()
        valid = batch["skeleton_slot_valid"].bool()
        if skeleton.ndim != 2 or skeleton.shape[1] != 2:
            raise ValueError("dataset does not implement two Skeleton slots")

        batch_size = skeleton.shape[0]
        device = skeleton.device
        operation_mask = batch["operation_executable_mask"].bool()
        pointer_mask = batch["pointer_mask"].bool()
        if getattr(self, "skeleton_generation_mode", "ctmc") == "direct":
            output = self._predict_skeleton_logits(
                encoded,
                pointer_mask,
                operation_mask,
            )
            operation_active = valid[:, 0]
            pointer_active = valid[:, 1]
            fully_masked = torch.zeros(
                batch_size, dtype=torch.bool, device=device
            )
        else:
            mask_tokens = torch.tensor(
                self.action_space.skeleton_mask_tokens,
                device=device,
                dtype=torch.long,
            )[None, :].expand(batch_size, -1)
            tau = torch.rand(batch_size, device=device).clamp(
                1.0e-3, 1.0 - 1.0e-3
            )
            noisy, masked = _corrupt_absorbing_path(
                skeleton,
                self.action_space.skeleton_mask_tokens,
                tau,
                valid,
            )
            if force_fully_masked:
                fully_masked = torch.ones(
                    batch_size, dtype=torch.bool, device=device
                )
            else:
                fully_masked = torch.rand(batch_size, device=device).lt(
                    float(fully_masked_probability)
                )
            if fully_masked.any():
                noisy[fully_masked] = mask_tokens[fully_masked]
                masked[fully_masked] = valid[fully_masked]
                tau[fully_masked] = 0.0
            output = self._predict_skeleton_logits(
                encoded,
                pointer_mask,
                operation_mask,
                noisy_slots=noisy,
                tau=tau,
            )
            operation_active = masked[:, 0] & valid[:, 0]
            pointer_active = masked[:, 1] & valid[:, 1]
        operation_loss = self._slot_loss(
            output["operation_logits"], skeleton[:, 0], operation_active
        )
        pointer_positive_value = batch.get("pointer_positive_mask")
        pointer_positive = (
            pointer_positive_value.bool()
            if pointer_positive_value is not None
            else F.one_hot(
                skeleton[:, 1],
                num_classes=output["pointer_logits"].shape[-1],
            ).bool()
        )
        if self.pointer_loss_mode == "pointercad_multi_positive_bce":
            pointer_loss = self._pointercad_bce_loss(
                output["pointer_logits"],
                pointer_positive,
                pointer_mask,
                pointer_active,
            )
        else:
            pointer_loss = self._pointer_set_loss(
                output["pointer_logits"], pointer_positive, pointer_active
            )
        total = float(operation_weight) * operation_loss + float(
            pointer_weight
        ) * pointer_loss

        def topk_accuracy(
            logits: torch.Tensor,
            target: torch.Tensor,
            active: torch.Tensor,
            k: int,
        ) -> torch.Tensor:
            if not active.any():
                return logits[active].sum().detach()
            count = min(int(k), logits.shape[-1])
            topk = logits[active].topk(count, dim=-1).indices
            return topk.eq(target[active][:, None]).any(dim=-1).float().mean()

        pair_active = operation_active & pointer_active
        pair_scores = (
            output["operation_logits"][:, :, None]
            + output["pointer_logits"][:, None, :]
        ).flatten(1)
        pair_positive = (
            F.one_hot(
                skeleton[:, 0],
                num_classes=output["operation_logits"].shape[-1],
            ).bool()[:, :, None]
            & pointer_positive[:, None, :]
        ).flatten(1)
        pointer_topk_loss = topk_boundary_margin_loss(
            output["pointer_logits"],
            pointer_positive,
            k=int(topk_boundary),
            margin=float(topk_margin),
            active_mask=pointer_active,
        )
        pair_topk_loss = topk_boundary_margin_loss(
            pair_scores,
            pair_positive,
            k=int(topk_boundary),
            margin=float(topk_margin),
            active_mask=pair_active,
        )
        total = (
            total
            + float(pointer_topk_weight) * pointer_topk_loss
            + float(pair_topk_weight) * pair_topk_loss
        )
        metrics = {
            "loss_total": total.detach(),
            "loss_operation": operation_loss.detach(),
            "loss_pointer": pointer_loss.detach(),
            "loss_pointer_topk_boundary": pointer_topk_loss.detach(),
            "loss_pair_topk_boundary": pair_topk_loss.detach(),
            "acc_operation_top1": topk_accuracy(
                output["operation_logits"], skeleton[:, 0], operation_active, 1
            ).detach(),
            "acc_operation_top3": topk_accuracy(
                output["operation_logits"], skeleton[:, 0], operation_active, 3
            ).detach(),
            "acc_pointer_top1": self._set_topk_accuracy(
                output["pointer_logits"], pointer_positive, pointer_active, 1
            ).detach(),
            "acc_pointer_top3": self._set_topk_accuracy(
                output["pointer_logits"], pointer_positive, pointer_active, 3
            ).detach(),
            "recall_pointer_at4": self._set_topk_accuracy(
                output["pointer_logits"], pointer_positive, pointer_active, 4
            ).detach(),
            "recall_pointer_at8": self._set_topk_accuracy(
                output["pointer_logits"], pointer_positive, pointer_active, 8
            ).detach(),
            "recall_pointer_at12": self._set_topk_accuracy(
                output["pointer_logits"], pointer_positive, pointer_active, 12
            ).detach(),
            "recall_pointer_at16": self._set_topk_accuracy(
                output["pointer_logits"], pointer_positive, pointer_active, 16
            ).detach(),
            "recall_pointer_at24": self._set_topk_accuracy(
                output["pointer_logits"], pointer_positive, pointer_active, 24
            ).detach(),
            "recall_pointer_at36": self._set_topk_accuracy(
                output["pointer_logits"], pointer_positive, pointer_active, 36
            ).detach(),
            "acc_pair_top1": self._set_topk_accuracy(
                pair_scores,
                pair_positive,
                pair_active,
                1,
            ).detach(),
            "recall_pair_at8": self._set_topk_accuracy(
                pair_scores,
                pair_positive,
                pair_active,
                8,
            ).detach(),
            "recall_pair_at4": self._set_topk_accuracy(
                pair_scores, pair_positive, pair_active, 4
            ).detach(),
            "recall_pair_at12": self._set_topk_accuracy(
                pair_scores, pair_positive, pair_active, 12
            ).detach(),
            "pointer_positive_count": (
                pointer_positive.sum(dim=-1).float().mean().detach()
            ),
            "pointer_candidate_count": (
                pointer_mask.sum(dim=-1).float().mean().detach()
            ),
            "fully_masked_fraction": fully_masked.float().mean().detach(),
            "one_shot_fraction": torch.tensor(
                float(
                    getattr(self, "skeleton_generation_mode", "ctmc")
                    == "direct"
                ),
                device=device,
            ),
        }
        return total, metrics

    @staticmethod
    def _slice_tensor_mapping(
        values: Mapping[str, torch.Tensor],
        rows: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if rows.dtype != torch.bool or rows.ndim != 1:
            raise ValueError("row selector must be a one-dimensional bool tensor")
        result: dict[str, torch.Tensor] = {}
        for name, value in values.items():
            if not isinstance(value, torch.Tensor) or value.shape[0] != rows.shape[0]:
                raise ValueError(f"cannot row-slice tensor mapping field {name}")
            result[name] = value[rows]
        return result

    def _profile_training_loss(
        self,
        profile_targets: Mapping[str, torch.Tensor],
        encoded: Mapping[str, torch.Tensor],
        skeleton_context: torch.Tensor,
        pointer_context: torch.Tensor,
        state_tokens: torch.Tensor,
        delta_context: torch.Tensor,
        delta_mask: torch.Tensor,
        cfg: Mapping[str, Any],
        recall_set: Mapping[str, Any],
        *,
        recall_set_active: bool,
        anti_drift_weight: float,
        anti_drift_step_fraction: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.profile_flow.compute_loss(
            profile_targets,
            encoded["memory"],
            encoded["memory_mask"],
            skeleton_context,
            pointer_context,
            state_tokens,
            delta_context,
            delta_mask,
            topology_weight=float(cfg.get("profile_topology_weight", 1.0)),
            geometry_weight=float(cfg.get("profile_geometry_weight", 1.0)),
            geometry_fsq_weight=float(cfg.get("geometry_fsq_weight", 1.0)),
            geometry_fsq_ordinal_weight=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "ordinal_loss_weight", 0.0
                )
            ),
            geometry_fsq_class_balance_power=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "class_balance_power", 0.0
                )
            ),
            geometry_fsq_class_balance_max_weight=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "class_balance_max_weight", 1.0
                )
            ),
            geometry_fsq_topk_boundary=int(
                (cfg.get("profile_fsq_training") or {}).get(
                    "topk_boundary", 8
                )
            ),
            geometry_fsq_topk_margin=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "topk_margin", 0.0
                )
            ),
            geometry_fsq_topk_margin_weight=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "topk_margin_weight", 0.0
                )
            ),
            geometry_fsq_tolerance_bins=int(
                (cfg.get("profile_fsq_training") or {}).get(
                    "tolerance_bins", 0
                )
            ),
            geometry_fsq_tolerance_nll_weight=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "tolerance_nll_weight", 0.0
                )
            ),
            geometry_fsq_tolerance_boundary_weight=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "tolerance_boundary_weight", 0.0
                )
            ),
            geometry_fsq_diversity_weight=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "diversity_weight", 0.0
                )
            ),
            geometry_fsq_diversity_candidates=int(
                (cfg.get("profile_fsq_training") or {}).get(
                    "diversity_candidates", 3
                )
            ),
            geometry_fsq_diversity_max_logit_gap=float(
                (cfg.get("profile_fsq_training") or {}).get(
                    "diversity_max_logit_gap", 1.5
                )
            ),
            geometry_residual_weight=float(
                cfg.get("geometry_residual_weight", 1.0)
            ),
            cell_consistency_weight=float(
                cfg.get("cell_consistency_weight", 1.0)
            ),
            local_endpoint_weight=float(
                cfg.get("profile_local_endpoint_weight", 0.25)
            ),
            clean_endpoint_weight=float(
                cfg.get("profile_clean_endpoint_weight", 0.5)
            ),
            rollout_endpoint_weight=float(
                cfg.get("profile_rollout_endpoint_weight", 0.25)
            ),
            constraint_weight=float(
                cfg.get("profile_constraint_weight", 0.1)
            ),
            shape_weight=float(cfg.get("profile_shape_weight", 0.25)),
            shape_centroid_weight=float(
                cfg.get("profile_shape_centroid_weight", 1.0)
            ),
            shape_bbox_weight=float(
                cfg.get("profile_shape_bbox_weight", 1.0)
            ),
            shape_edge_vector_weight=float(
                cfg.get("profile_shape_edge_vector_weight", 0.5)
            ),
            shape_edge_length_weight=float(
                cfg.get("profile_shape_edge_length_weight", 1.0)
            ),
            shape_signed_area_weight=float(
                cfg.get("profile_shape_signed_area_weight", 0.5)
            ),
            shape_turning_angle_weight=float(
                cfg.get("profile_shape_turning_angle_weight", 0.25)
            ),
            shape_dihedral_vertex_weight=float(
                cfg.get("profile_shape_dihedral_vertex_weight", 0.25)
            ),
            shape_boundary_chamfer_weight=float(
                cfg.get("profile_shape_boundary_chamfer_weight", 1.0)
            ),
            shape_self_intersection_weight=float(
                cfg.get("profile_shape_self_intersection_weight", 0.1)
            ),
            rollout_steps=int(cfg.get("profile_rollout_steps", 4)),
            boundary_samples_per_edge=int(
                cfg.get("profile_boundary_samples_per_edge", 4)
            ),
            recall_set_active=recall_set_active,
            residual_branch_count=(
                int(recall_set.get("profile_residual_branches", 1))
                if recall_set_active
                else 1
            ),
            residual_best_of_k_temperature=float(
                recall_set.get("best_of_k_temperature", 0.1)
            ),
            residual_best_of_k_weight=(
                float(recall_set.get("profile_best_of_k_weight", 0.0))
                if recall_set_active
                else 0.0
            ),
            residual_diversity_weight=(
                float(recall_set.get("residual_diversity_weight", 0.0))
                if recall_set_active
                else 0.0
            ),
            residual_diversity_margin=float(
                recall_set.get("residual_diversity_margin", 0.04)
            ),
            anti_drift_weight=float(anti_drift_weight),
            anti_drift_step_fraction=float(anti_drift_step_fraction),
        )

    def compute_losses(
        self,
        batch: dict[str, torch.Tensor],
        loss_cfg: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cfg = loss_cfg or {}
        geals_training = cfg.get("geals_training") or {
            "schema": GEALS_TRAINING_SCHEMA,
            "enabled": False,
        }
        if not isinstance(geals_training, Mapping):
            raise ValueError("loss.geals_training must be a mapping")
        if geals_training.get("schema") != GEALS_TRAINING_SCHEMA:
            raise ValueError("loss.geals_training has the wrong schema")
        geals_training_enabled = bool(geals_training.get("enabled", False))
        recall_set = normalise_recall_set_training(
            cfg.get("recall_set_training")
        )
        exposure = cfg.get("exposure_robust") or {
            "schema": EXPOSURE_ROBUSTNESS_SCHEMA,
            "enabled": False,
        }
        if not isinstance(exposure, Mapping):
            raise ValueError("loss.exposure_robust must be a mapping")
        if exposure.get("schema") != EXPOSURE_ROBUSTNESS_SCHEMA:
            raise ValueError("loss.exposure_robust has the wrong schema")
        exposure_enabled = bool(exposure.get("enabled", False))
        self_recovery_contract = normalise_self_recovery(
            cfg.get("self_recovery")
        )
        self_recovery = self_recovery_for_step(
            self_recovery_contract,
            global_step=int(exposure.get("global_step", 0)),
            schedule_fraction=float(exposure.get("schedule_fraction", 0.0)),
        )
        if self_recovery.get("schema") != SELF_RECOVERY_SCHEMA:
            raise ValueError("loss.self_recovery has the wrong schema")
        recall_set_active = bool(recall_set.get("enabled", False)) and (
            int(exposure.get("global_step", 0))
            % int(recall_set.get("update_interval", 1))
            == 0
        )
        profile_recall_set_active = recall_set_active and (
            float(recall_set.get("profile_best_of_k_weight", 0.0)) > 0.0
            or float(recall_set.get("residual_diversity_weight", 0.0)) > 0.0
        )
        distance_recall_set_active = recall_set_active and (
            float(recall_set.get("distance_best_of_k_weight", 0.0)) > 0.0
            or float(recall_set.get("residual_diversity_weight", 0.0)) > 0.0
        )
        encoded = self.encode_geometry(batch, include_next=True)
        skeleton = batch["skeleton_slots"].long()
        skeleton_valid = batch["skeleton_slot_valid"].bool()
        parameter = batch["parameter_slots"].long()
        parameter_valid = batch["parameter_slot_valid"].bool()
        if skeleton.shape[1] != 2 or parameter.shape[1] != 3:
            raise ValueError("dataset does not implement causal action slots")

        operation_mask = batch["operation_executable_mask"].bool()
        if operation_mask.shape != (
            skeleton.shape[0],
            self.action_space.operation_count,
        ):
            raise ValueError(
                "operation_executable_mask must be [batch,operation]"
            )
        rows = torch.arange(skeleton.shape[0], device=skeleton.device)
        if not operation_mask[rows, skeleton[:, 0]].all():
            raise ValueError("skeleton GT contains a non-executable operation")
        if getattr(self, "skeleton_generation_mode", "ctmc") == "direct":
            masked_skeleton = skeleton_valid
            skeleton_output = self._predict_skeleton_logits(
                encoded,
                batch["pointer_mask"].bool(),
                operation_mask,
            )
        else:
            tau_skeleton = torch.rand(
                skeleton.shape[0], device=skeleton.device
            ).clamp(1.0e-3, 1.0 - 1.0e-3)
            noisy_skeleton, masked_skeleton = _corrupt_absorbing_path(
                skeleton,
                self.action_space.skeleton_mask_tokens,
                tau_skeleton,
                skeleton_valid,
            )
            skeleton_output = self._predict_skeleton_logits(
                encoded,
                batch["pointer_mask"].bool(),
                operation_mask,
                noisy_slots=noisy_skeleton,
                tau=tau_skeleton,
            )
        skeleton_losses: dict[str, torch.Tensor] = {}
        pointer_positive_value = batch.get("pointer_positive_mask")
        pointer_positive = (
            pointer_positive_value.bool()
            if pointer_positive_value is not None
            else F.one_hot(
                skeleton[:, 1],
                num_classes=skeleton_output["pointer_logits"].shape[-1],
            ).bool()
        )
        for slot, name in enumerate(ACTION_SKELETON_SLOT_NAMES):
            active = masked_skeleton[:, slot] & skeleton_valid[:, slot]
            if name == "pointer":
                if self.pointer_loss_mode == "pointercad_multi_positive_bce":
                    skeleton_losses[name] = self._pointercad_bce_loss(
                        skeleton_output["pointer_logits"],
                        pointer_positive,
                        batch["pointer_mask"].bool(),
                        active,
                    )
                else:
                    skeleton_losses[name] = self._pointer_set_loss(
                        skeleton_output["pointer_logits"],
                        pointer_positive,
                        active,
                    )
            else:
                skeleton_losses[name] = self._slot_loss(
                    skeleton_output[f"{name}_logits"],
                    skeleton[:, slot],
                    active,
                )
        operation_positive = F.one_hot(
            skeleton[:, 0],
            num_classes=skeleton_output["operation_logits"].shape[-1],
        ).bool()
        pair_scores = (
            skeleton_output["operation_logits"][:, :, None]
            + skeleton_output["pointer_logits"][:, None, :]
        ).flatten(1)
        pair_positive = (
            operation_positive[:, :, None] & pointer_positive[:, None, :]
        ).flatten(1)
        pointer_active = masked_skeleton[:, 1] & skeleton_valid[:, 1]
        pair_active = masked_skeleton.all(dim=1) & skeleton_valid.all(dim=1)
        pointer_topk_loss = topk_boundary_margin_loss(
            skeleton_output["pointer_logits"],
            pointer_positive,
            k=int(geals_training.get("topk_boundary", 8)),
            margin=float(geals_training.get("margin", 0.05)),
            active_mask=pointer_active,
        )
        pair_topk_loss = topk_boundary_margin_loss(
            pair_scores,
            pair_positive,
            k=int(geals_training.get("topk_boundary", 8)),
            margin=float(geals_training.get("margin", 0.05)),
            active_mask=pair_active,
        )
        equivalent_pointer_diversity = positive_set_diversity_gap_loss(
            skeleton_output["pointer_logits"],
            pointer_positive,
            minimum_candidates=2,
            maximum_logit_gap=float(
                recall_set.get("equivalent_pointer_max_logit_gap", 1.5)
            ),
        )
        equivalent_pair_diversity = positive_set_diversity_gap_loss(
            pair_scores,
            pair_positive,
            minimum_candidates=2,
            maximum_logit_gap=float(
                recall_set.get("equivalent_pointer_max_logit_gap", 1.5)
            ),
        )
        skeleton_loss = (
            float(cfg.get("skeleton_operation_weight", 1.0))
            * skeleton_losses["operation"]
            + float(cfg.get("skeleton_pointer_weight", 1.0))
            * skeleton_losses["pointer"]
        )
        if geals_training_enabled:
            skeleton_loss = (
                skeleton_loss
                + float(geals_training.get("pointer_topk_weight", 0.15))
                * pointer_topk_loss
                + float(geals_training.get("pair_topk_weight", 0.2))
                * pair_topk_loss
            )
        if recall_set_active:
            skeleton_loss = skeleton_loss + float(
                recall_set.get("equivalent_pointer_diversity_weight", 0.0)
            ) * (equivalent_pointer_diversity + equivalent_pair_diversity)

        # The prior itself retains truthful clean-action supervision.  A
        # separate sampled/corrupted parent path conditions downstream heads;
        # wrong actions are never labelled as if they caused the GT next state.
        clean_skeleton_context = self.skeleton_condition(skeleton, encoded)
        _, skeleton_effect, skeleton_effect_metrics = self._effect_training_loss(
            prefix="skeleton_prior",
            state_field=self.skeleton_state_prior,
            delta_head=self.skeleton_delta_prior,
            encoded=encoded,
            action_context=clean_skeleton_context,
            batch=batch,
            endpoint_weight=float(cfg.get("state_endpoint_weight", 0.5)),
        )
        parent_skeleton = skeleton
        skeleton_student_chosen = torch.zeros(
            skeleton.shape[0], dtype=torch.bool, device=skeleton.device
        )
        skeleton_corrupted = torch.zeros_like(skeleton, dtype=torch.bool)
        skeleton_student_probability = float(
            exposure.get("skeleton_student_probability", 0.0)
        )
        categorical_corruption_probability = float(
            exposure.get("categorical_corruption_probability", 0.0)
        )
        sampling = exposure.get("student_sampling") or {}
        if exposure_enabled and skeleton_student_probability > 0.0:
            sampled_skeleton = self.sample_skeleton_parents(
                encoded,
                batch["pointer_mask"].bool(),
                operation_mask,
                steps=int(sampling.get("skeleton_steps", 4)),
                temperature=float(sampling.get("temperature", 0.8)),
            )
            parent_skeleton, skeleton_student_chosen = mix_rows(
                skeleton, sampled_skeleton, skeleton_student_probability
            )
        else:
            parent_skeleton = skeleton.clone()
        if exposure_enabled and categorical_corruption_probability > 0.0:
            for slot, allowed in enumerate(
                (operation_mask, batch["pointer_mask"].bool())
            ):
                corrupt = torch.rand(
                    skeleton.shape[0], device=skeleton.device
                ).lt(categorical_corruption_probability)
                alternative = sample_alternative_from_mask(
                    skeleton[:, slot], allowed
                )
                parent_skeleton[:, slot] = torch.where(
                    corrupt, alternative, parent_skeleton[:, slot]
                )
                skeleton_corrupted[:, slot] = (
                    corrupt & parent_skeleton[:, slot].ne(skeleton[:, slot])
                )

        skeleton_parent_changed = parent_skeleton.ne(skeleton).any(dim=1)
        skeleton_compatible = equivalent_skeleton_mask(
            skeleton,
            parent_skeleton,
            pointer_positive,
        )
        if not bool(
            self_recovery.get("require_equivalent_skeleton", True)
        ):
            skeleton_compatible = torch.ones_like(skeleton_compatible)
        self_profile_rows = (
            skeleton_parent_changed
            & skeleton_compatible
            & torch.as_tensor(
                float(self_recovery.get("self_path_weight", 0.0)) > 0.0,
                device=skeleton.device,
            )
        )

        parent_skeleton_context = self.skeleton_condition(
            parent_skeleton, encoded
        )
        parent_skeleton_context = add_context_noise(
            parent_skeleton_context,
            float(exposure.get("context_noise_std", 0.0)),
        )
        skeleton_state_tokens = self._integrate_state_tokens(
            self.skeleton_state_prior,
            encoded,
            parent_skeleton_context,
            steps=int(cfg.get("profile_state_steps", 8)),
        )
        (
            parent_current_logits,
            parent_goal_logits,
            parent_current_features,
            parent_goal_features,
        ) = self.skeleton_delta_prior.forward_with_features(
            encoded["current_features"],
            encoded["goal_features"],
            parent_skeleton_context,
        )
        point_mask = batch["point_mask"].bool()
        skeleton_delta_context = torch.cat(
            (
                parent_current_features
                * (
                    1.0
                    + torch.sigmoid(parent_current_logits).unsqueeze(-1)
                ),
                parent_goal_features
                * (
                    1.0
                    + torch.sigmoid(parent_goal_logits).unsqueeze(-1)
                ),
            ),
            dim=1,
        )
        profile_targets = self._profile_target_tensors(batch)
        clean_skeleton_state_tokens = self._integrate_state_tokens(
            self.skeleton_state_prior,
            encoded,
            clean_skeleton_context,
            steps=int(cfg.get("profile_state_steps", 8)),
        )
        clean_skeleton_delta_context = torch.cat(
            (
                skeleton_effect["current_features"]
                * (
                    1.0
                    + torch.sigmoid(
                        skeleton_effect["current_logits"]
                    ).unsqueeze(-1)
                ),
                skeleton_effect["goal_features"]
                * (
                    1.0
                    + torch.sigmoid(
                        skeleton_effect["goal_logits"]
                    ).unsqueeze(-1)
                ),
            ),
            dim=1,
        )
        profile_delta_mask = (self._profile_delta_mask(encoded) if self.dense_point_memory
                              else torch.cat((point_mask, point_mask), dim=1))
        profile_anti_drift_weight = float(
            self_recovery.get("active_profile_anti_drift_weight", 0.0)
        )
        anti_drift_step_fraction = float(
            self_recovery.get("anti_drift_step_fraction", 0.2)
        )
        profile_loss, profile_metrics = self._profile_training_loss(
            profile_targets,
            encoded,
            clean_skeleton_context,
            self.pointer_condition(skeleton, encoded),
            clean_skeleton_state_tokens,
            clean_skeleton_delta_context,
            profile_delta_mask,
            cfg,
            recall_set,
            recall_set_active=profile_recall_set_active,
            anti_drift_weight=profile_anti_drift_weight,
            anti_drift_step_fraction=anti_drift_step_fraction,
        )
        self_profile_loss = profile_loss * 0.0
        self_profile_metrics: dict[str, torch.Tensor] = {}
        if self_profile_rows.any():
            self_encoded = self._slice_tensor_mapping(
                encoded, self_profile_rows
            )
            self_targets = self._slice_tensor_mapping(
                profile_targets, self_profile_rows
            )
            self_profile_loss, raw_self_profile_metrics = (
                self._profile_training_loss(
                    self_targets,
                    self_encoded,
                    parent_skeleton_context[self_profile_rows],
                    self.pointer_condition(
                        parent_skeleton, encoded
                    )[self_profile_rows],
                    skeleton_state_tokens[self_profile_rows],
                    skeleton_delta_context[self_profile_rows],
                    profile_delta_mask[self_profile_rows],
                    cfg,
                    recall_set,
                    recall_set_active=False,
                    anti_drift_weight=profile_anti_drift_weight,
                    anti_drift_step_fraction=anti_drift_step_fraction,
                )
            )
            self_profile_metrics = {
                f"self_{name}": value
                for name, value in raw_self_profile_metrics.items()
            }
            profile_loss = profile_loss + float(
                self_recovery.get("self_path_weight", 0.0)
            ) * self_profile_loss
        clean_profile_context = self.profile_program_encoder(profile_targets)
        parent_profile_tensors = profile_targets
        profile_student_chosen = torch.zeros(
            skeleton.shape[0], dtype=torch.bool, device=skeleton.device
        )
        profile_student_probability = float(
            exposure.get("profile_student_probability", 0.0)
        )
        if exposure_enabled and profile_student_probability > 0.0:
            profile_planes = self._profile_planes_for_skeleton(
                batch,
                parent_skeleton,
                max_profiles=profile_targets["plane"].shape[1],
            )
            student_profile_tensors, _, _ = self.sample_profiles(
                encoded,
                parent_skeleton,
                profile_planes,
                {
                    "skeleton_context": parent_skeleton_context,
                    "state_endpoint": skeleton_state_tokens,
                    "current_change_logits": parent_current_logits,
                    "goal_change_logits": parent_goal_logits,
                    "current_delta_features": parent_current_features,
                    "goal_delta_features": parent_goal_features,
                },
                topology_steps=int(
                    sampling.get("profile_topology_steps", 4)
                ),
                geometry_fsq_steps=int(
                    sampling.get("profile_geometry_fsq_steps", 4)
                ),
                geometry_residual_steps=int(
                    sampling.get("profile_geometry_residual_steps", 4)
                ),
                temperature=float(sampling.get("temperature", 0.8)),
                seed=int(exposure.get("global_step", 0)) + 91_003,
            )
            profile_student_chosen = torch.rand(
                skeleton.shape[0], device=skeleton.device
            ).lt(profile_student_probability)
            # A sampled Profile is only allowed to condition Parameter heads
            # when its Skeleton parent remains operation/pointer equivalent.
            # Incompatible branches are routed to the recovery head instead.
            profile_student_chosen &= skeleton_compatible
            parent_profile_tensors = self._mix_profile_rows(
                profile_targets,
                student_profile_tensors,
                profile_student_chosen,
            )
        parent_profile_context = self.profile_program_encoder(
            parent_profile_tensors
        )
        parent_profile_context = add_context_noise(
            parent_profile_context,
            float(exposure.get("context_noise_std", 0.0)),
        )
        profile_parent_changed = torch.zeros(
            skeleton.shape[0], dtype=torch.bool, device=skeleton.device
        )
        for name, clean_value in profile_targets.items():
            parent_value = parent_profile_tensors[name]
            profile_parent_changed |= parent_value.ne(clean_value).flatten(1).any(1)

        (
            parameter_loss,
            parameter_losses,
            parameter_parents,
            parameter_parent_metrics,
            parameter_distance_metrics,
        ) = self._parameter_teacher_forcing_losses(
            parameter,
            parameter_valid,
            encoded,
            clean_skeleton_context,
            clean_profile_context,
            batch["extent_executable_mask"].bool(),
            batch["extent_direction_compatibility"].bool(),
            batch["extent_distance_valid"].bool(),
            parent_probability=0.0,
            categorical_corruption_probability=0.0,
            distance_fsq_training=cfg.get("distance_fsq_training"),
        )
        parameter_loss = torch.stack(tuple(
            float(cfg.get(f"parameter_{name}_weight", 1.0)) * value
            for name, value in parameter_losses.items()
        )).sum()
        self_parameter_loss = parameter_loss * 0.0
        self_parameter_losses: dict[str, torch.Tensor] = {}
        self_parameter_rows = (
            skeleton_compatible
            & torch.as_tensor(
                float(self_recovery.get("self_path_weight", 0.0)) > 0.0,
                device=skeleton.device,
            )
        )
        if self_parameter_rows.any():
            self_parameter_encoded = self._slice_tensor_mapping(
                encoded, self_parameter_rows
            )
            (
                self_parameter_loss,
                raw_self_parameter_losses,
                sampled_parameter_parents,
                raw_self_parameter_parent_metrics,
                raw_self_parameter_distance_metrics,
            ) = self._parameter_teacher_forcing_losses(
                parameter[self_parameter_rows],
                parameter_valid[self_parameter_rows],
                self_parameter_encoded,
                parent_skeleton_context[self_parameter_rows],
                parent_profile_context[self_parameter_rows],
                batch["extent_executable_mask"].bool()[self_parameter_rows],
                batch["extent_direction_compatibility"].bool()[
                    self_parameter_rows
                ],
                batch["extent_distance_valid"].bool()[self_parameter_rows],
                parent_probability=float(
                    exposure.get("parameter_parent_probability", 0.0)
                ),
                categorical_corruption_probability=(
                    categorical_corruption_probability
                ),
                distance_fsq_training=cfg.get("distance_fsq_training"),
            )
            parameter_parents = parameter_parents.clone()
            parameter_parents[self_parameter_rows] = sampled_parameter_parents
            self_parameter_losses = {
                f"self_{name}": value
                for name, value in raw_self_parameter_losses.items()
            }
            parameter_parent_metrics = {
                **parameter_parent_metrics,
                **{
                    f"self_{name}": value
                    for name, value in raw_self_parameter_parent_metrics.items()
                },
            }
            parameter_distance_metrics = {
                **parameter_distance_metrics,
                **{
                    f"self_{name}": value
                    for name, value in raw_self_parameter_distance_metrics.items()
                },
            }
            parameter_loss = parameter_loss + float(
                self_recovery.get("self_path_weight", 0.0)
            ) * self_parameter_loss
        parameter_parent_changed = parameter_parents.ne(parameter).any(dim=1)

        interval = torch.stack(
            (
                batch["distance_anchor_normalized"].float(),
                batch["distance_lower_magnitude_normalized"].float(),
                batch["distance_upper_magnitude_normalized"].float(),
            ),
            dim=-1,
        )
        # A wrong FSQ cell cannot be repaired by the bounded residual.  Keep
        # the GT bin while exposing the residual field to noisy upstream
        # Skeleton/Profile and legal extent/direction parent variation.
        distance_parameter_parents = parameter_parents.clone()
        distance_parameter_parents[:, 2] = parameter[:, 2]
        distance_interval = interval.clone()
        distance_direction_sign = torch.where(
            distance_parameter_parents[:, 1].eq(int(Direction.MINUS)),
            -torch.ones_like(distance_interval[:, 0]),
            torch.ones_like(distance_interval[:, 0]),
        )
        distance_interval[:, 0] = (
            distance_interval[:, 0].abs() * distance_direction_sign
        )
        coarse_parameter_context = self.coarse_parameter_encoder(
            distance_parameter_parents, distance_interval
        )
        clean_coarse_parameter_context = self.coarse_parameter_encoder(
            parameter, interval
        )
        distance_valid = batch["signed_distance_valid"].bool()
        distance_target = batch["distance_residual_latent_target"].float()[:, None]
        maximum_latent = float(self.ordered_magnitude_fsq.maximum_latent)
        distance_noise = (
            torch.rand_like(distance_target) * 2.0 - 1.0
        ) * maximum_latent
        tau_distance = torch.rand(skeleton.shape[0], device=skeleton.device)
        tau_distance_view = tau_distance[:, None]
        distance_state = (
            (1.0 - tau_distance_view) * distance_noise
            + tau_distance_view * distance_target
        )
        distance_velocity_target = distance_target - distance_noise
        distance_velocity = self.distance_residual_flow(
            distance_state,
            tau_distance,
            encoded["memory"][:, 0],
            clean_skeleton_context,
            clean_profile_context,
            clean_coarse_parameter_context,
            interval,
        )
        distance_endpoint = distance_state + (
            1.0 - tau_distance_view
        ) * distance_velocity
        if distance_valid.any():
            distance_velocity_loss = F.mse_loss(
                distance_velocity[distance_valid].float(),
                distance_velocity_target[distance_valid].float(),
            )
            distance_endpoint_loss = F.smooth_l1_loss(
                distance_endpoint[distance_valid].float(),
                distance_target[distance_valid].float(),
            )
        else:
            distance_velocity_loss = distance_velocity.sum() * 0.0
            distance_endpoint_loss = distance_endpoint.sum() * 0.0

        distance_self_loss = distance_velocity.sum() * 0.0
        distance_self_rows = (
            skeleton_compatible
            & (
                skeleton_parent_changed
                | profile_student_chosen
                | parameter_parents[:, :2]
                .ne(parameter[:, :2])
                .any(dim=1)
            )
            & distance_valid
        )
        if (
            float(self_recovery.get("self_path_weight", 0.0)) > 0.0
            and distance_self_rows.any()
        ):
            self_distance_velocity = self.distance_residual_flow(
                distance_state[distance_self_rows],
                tau_distance[distance_self_rows],
                encoded["memory"][distance_self_rows, 0],
                parent_skeleton_context[distance_self_rows],
                parent_profile_context[distance_self_rows],
                coarse_parameter_context[distance_self_rows],
                distance_interval[distance_self_rows],
            )
            self_distance_endpoint = distance_state[distance_self_rows] + (
                1.0 - tau_distance_view[distance_self_rows]
            ) * self_distance_velocity
            distance_self_loss = F.mse_loss(
                self_distance_velocity.float(),
                distance_velocity_target[distance_self_rows].float(),
            ) + float(cfg.get("distance_endpoint_weight", 0.5)) * (
                F.smooth_l1_loss(
                    self_distance_endpoint.float(),
                    distance_target[distance_self_rows].float(),
                )
            )

        distance_anti_drift_loss = distance_velocity.sum() * 0.0
        distance_anti_drift_weight = float(
            self_recovery.get("active_distance_anti_drift_weight", 0.0)
        )
        if distance_anti_drift_weight > 0.0 and distance_valid.any():
            anti_step = float(
                self_recovery.get("anti_drift_step_fraction", 0.2)
            )
            anti_tau = tau_distance * (1.0 - anti_step)
            anti_tau_view = anti_tau[:, None]
            anti_state = (
                (1.0 - anti_tau_view) * distance_noise
                + anti_tau_view * distance_target
            )
            anti_initial_velocity = self.distance_residual_flow(
                anti_state,
                anti_tau,
                encoded["memory"][:, 0],
                clean_skeleton_context,
                clean_profile_context,
                clean_coarse_parameter_context,
                interval,
            )
            drifted_distance_state = _bounded_residual_flow_step(
                anti_state,
                anti_initial_velocity.detach(),
                dt=anti_step,
                maximum_latent=maximum_latent,
            )
            drifted_tau = anti_tau + anti_step
            recovery_velocity = self.distance_residual_flow(
                drifted_distance_state,
                drifted_tau,
                encoded["memory"][:, 0],
                clean_skeleton_context,
                clean_profile_context,
                clean_coarse_parameter_context,
                interval,
            )
            recovery_endpoint = drifted_distance_state + (
                1.0 - drifted_tau[:, None]
            ) * recovery_velocity
            distance_anti_drift_loss = F.smooth_l1_loss(
                recovery_endpoint[distance_valid].float(),
                distance_target[distance_valid].float(),
            )
        distance_branch_endpoints = [distance_endpoint]
        if distance_recall_set_active:
            distance_branch_endpoints = []
            branch_count = int(recall_set.get("distance_residual_branches", 1))
            rollout_steps = int(recall_set.get("residual_rollout_steps", 4))
            mathematical_bound = torch.as_tensor(
                maximum_latent,
                dtype=distance_target.dtype,
                device=distance_target.device,
            )
            numerical_bound = torch.nextafter(
                mathematical_bound, torch.zeros_like(mathematical_bound)
            )
            for _ in range(branch_count):
                branch_state = (
                    torch.rand_like(distance_target) * 2.0 - 1.0
                ) * numerical_bound
                dt = 1.0 / rollout_steps
                for rollout_index in range(rollout_steps):
                    rollout_tau = torch.full(
                        (skeleton.shape[0],),
                        rollout_index * dt,
                        dtype=distance_target.dtype,
                        device=skeleton.device,
                    )
                    branch_velocity = self.distance_residual_flow(
                        branch_state,
                        rollout_tau,
                        encoded["memory"][:, 0],
                        clean_skeleton_context,
                        clean_profile_context,
                        clean_coarse_parameter_context,
                        interval,
                    )
                    branch_state = _bounded_residual_flow_step(
                        branch_state,
                        branch_velocity,
                        dt=dt,
                        maximum_latent=maximum_latent,
                    )
                distance_branch_endpoints.append(branch_state)
        stacked_distance_branches = torch.stack(
            distance_branch_endpoints, dim=1
        )
        distance_branch_errors = branch_endpoint_errors(
            stacked_distance_branches,
            distance_target,
            distance_valid[:, None],
        )
        distance_best_of_k_loss = normalised_soft_best_of_k(
            distance_branch_errors,
            temperature=float(recall_set.get("best_of_k_temperature", 0.1)),
        )
        distance_branch_diversity_loss = branch_diversity_loss(
            stacked_distance_branches,
            distance_valid[:, None],
            margin=float(recall_set.get("residual_diversity_margin", 0.04)),
        )
        distance_loss = distance_velocity_loss + float(
            cfg.get("distance_endpoint_weight", 0.5)
        ) * distance_endpoint_loss + float(
            self_recovery.get("self_path_weight", 0.0)
        ) * distance_self_loss + distance_anti_drift_weight * (
            distance_anti_drift_loss
        )
        if distance_recall_set_active:
            distance_loss = (
                distance_loss
                + float(recall_set.get("distance_best_of_k_weight", 0.0))
                * distance_best_of_k_loss
                + float(recall_set.get("residual_diversity_weight", 0.0))
                * distance_branch_diversity_loss
            )

        residual_unit = batch["distance_residual_unit_target"].float()[:, None]
        residual_latent = batch["distance_residual_latent_target"].float()[:, None]
        exact_distance = batch["signed_distance_target"].float()[:, None]
        clean_parameter_context = self.parameter_encoder(
            parameter,
            signed_anchor=interval[:, 0:1],
            lower_magnitude=interval[:, 1:2],
            upper_magnitude=interval[:, 2:3],
            residual_unit=residual_unit,
            residual_latent=residual_latent,
            exact_signed_distance=exact_distance,
        )
        full_context = self.full_action_encoder(
            clean_skeleton_context,
            clean_profile_context,
            clean_parameter_context,
            encoded["memory"][:, 0],
        )
        _, full_effect, full_effect_metrics = self._effect_training_loss(
            prefix="full_verifier",
            state_field=self.full_state_verifier,
            delta_head=self.full_delta_verifier,
            encoded=encoded,
            action_context=full_context,
            batch=batch,
            endpoint_weight=float(cfg.get("state_endpoint_weight", 0.5)),
        )

        verifier_ranking_weight = float(
            exposure.get("verifier_ranking_weight", 0.0)
        )
        verifier_ranking_loss = full_context.sum() * 0.0
        recovery_decision_loss = full_context.sum() * 0.0
        recovery_decision_accuracy = full_context.sum() * 0.0
        recovery_target = torch.zeros(
            skeleton.shape[0], dtype=torch.long, device=skeleton.device
        )
        recovery_target[parameter_parent_changed] = (
            BranchRecoveryHead.BACKTRACK_PARAMETER
        )
        recovery_target[profile_parent_changed] = (
            BranchRecoveryHead.BACKTRACK_PROFILE
        )
        recovery_target[~skeleton_compatible] = (
            BranchRecoveryHead.BACKTRACK_SKELETON
        )
        verifier_negative = (
            skeleton_parent_changed
            | parameter_parent_changed
            | profile_parent_changed
        )
        clean_verifier_error = torch.zeros(
            skeleton.shape[0], device=skeleton.device
        )
        student_verifier_error = torch.zeros_like(clean_verifier_error)
        if (
            exposure_enabled
            and verifier_ranking_weight > 0.0
            and verifier_negative.any()
        ):
            student_interval = self.fsq_interval_features(
                distance_parameter_parents
            )
            student_sign = torch.where(
                distance_parameter_parents[:, 1:2].eq(int(Direction.MINUS)),
                -torch.ones_like(exact_distance),
                torch.ones_like(exact_distance),
            )
            student_parameter_context = self.parameter_encoder(
                distance_parameter_parents,
                signed_anchor=student_interval[:, 0:1],
                lower_magnitude=student_interval[:, 1:2],
                upper_magnitude=student_interval[:, 2:3],
                residual_unit=residual_unit,
                residual_latent=residual_latent,
                exact_signed_distance=exact_distance.abs() * student_sign,
            )
            student_full_context = self.full_action_encoder(
                parent_skeleton_context,
                parent_profile_context,
                student_parameter_context,
                encoded["memory"][:, 0],
            )
            verifier_steps = int(cfg.get("profile_state_steps", 8))
            clean_endpoint = self._integrate_state_tokens(
                self.full_state_verifier,
                encoded,
                full_context,
                steps=verifier_steps,
            )
            student_endpoint = self._integrate_state_tokens(
                self.full_state_verifier,
                encoded,
                student_full_context,
                steps=verifier_steps,
            )
            target_next = encoded["next_tokens"].detach()
            clean_verifier_error = (
                clean_endpoint - target_next
            ).float().pow(2).mean(dim=(1, 2))
            student_verifier_error = (
                student_endpoint - target_next
            ).float().pow(2).mean(dim=(1, 2))
            verifier_ranking_loss = F.relu(
                float(exposure.get("verifier_ranking_margin", 0.02))
                + clean_verifier_error
                - student_verifier_error
            )[verifier_negative].mean()
            clean_recovery_logits = self.branch_recovery_head(
                full_context.detach()
            )
            student_recovery_logits = self.branch_recovery_head(
                student_full_context.detach()
            )
            clean_recovery_target = torch.full_like(
                recovery_target, BranchRecoveryHead.CONTINUE
            )
            recovery_decision_loss = 0.5 * F.cross_entropy(
                clean_recovery_logits.float(), clean_recovery_target
            ) + 0.5 * F.cross_entropy(
                student_recovery_logits[verifier_negative].float(),
                recovery_target[verifier_negative],
            )
            recovery_prediction = torch.cat(
                (
                    clean_recovery_logits.argmax(dim=-1),
                    student_recovery_logits[verifier_negative].argmax(dim=-1),
                )
            )
            recovery_reference = torch.cat(
                (
                    clean_recovery_target,
                    recovery_target[verifier_negative],
                )
            )
            recovery_decision_accuracy = (
                recovery_prediction
                .eq(recovery_reference)
                .float()
                .mean()
            )

        total = (
            float(cfg.get("skeleton_action", cfg.get("action", 1.0)))
            * skeleton_loss
            + float(cfg.get("skeleton_state", 0.25))
            * skeleton_effect["state_loss"]
            + float(cfg.get("skeleton_delta", 0.25))
            * skeleton_effect["delta_loss"]
            + float(cfg.get("profile", 1.0)) * profile_loss
            + float(cfg.get("parameter", 1.0)) * parameter_loss
            + float(cfg.get("distance", 1.0)) * distance_loss
            + float(cfg.get("full_state", 1.0))
            * full_effect["state_loss"]
            + float(cfg.get("full_delta", 1.0))
            * full_effect["delta_loss"]
            + verifier_ranking_weight * verifier_ranking_loss
            + float(
                self_recovery.get("active_recovery_head_weight", 0.0)
            )
            * recovery_decision_loss
        )
        tensor_metrics: dict[str, torch.Tensor] = {
            "loss_skeleton_action": skeleton_loss.detach(),
            "loss_geals_pointer_topk_boundary": pointer_topk_loss.detach(),
            "loss_geals_pair_topk_boundary": pair_topk_loss.detach(),
            "loss_recall_set_equivalent_pointer_diversity": (
                equivalent_pointer_diversity.detach()
            ),
            "loss_recall_set_equivalent_pair_diversity": (
                equivalent_pair_diversity.detach()
            ),
            "recall_set_active": torch.as_tensor(
                float(recall_set_active), device=skeleton.device
            ),
            "loss_profile": profile_loss.detach(),
            "loss_parameter": parameter_loss.detach(),
            "loss_distance_velocity": distance_velocity_loss.detach(),
            "loss_distance_endpoint": distance_endpoint_loss.detach(),
            "loss_distance_residual_best_of_k": (
                distance_best_of_k_loss.detach()
            ),
            "loss_distance_residual_diversity": (
                distance_branch_diversity_loss.detach()
            ),
            "distance_residual_best_branch_error": (
                distance_branch_errors.min(dim=1).values.mean().detach()
            ),
            "distance_residual_mean_branch_error": (
                distance_branch_errors.mean().detach()
            ),
            "distance_residual_branch_count": torch.as_tensor(
                len(distance_branch_endpoints), device=skeleton.device
            ),
            "loss_distance": distance_loss.detach(),
            "loss_exposure_verifier_ranking": (
                verifier_ranking_loss.detach()
            ),
            "loss_self_recovery_decision": recovery_decision_loss.detach(),
            "acc_self_recovery_decision": (
                recovery_decision_accuracy.detach()
            ),
            "loss_self_profile": self_profile_loss.detach(),
            "loss_self_parameter": self_parameter_loss.detach(),
            "loss_self_distance": distance_self_loss.detach(),
            "loss_distance_anti_drift": distance_anti_drift_loss.detach(),
            "self_recovery_path_weight": torch.as_tensor(
                float(self_recovery.get("self_path_weight", 0.0)),
                device=skeleton.device,
            ),
            "self_recovery_skeleton_compatible": (
                skeleton_compatible.float().mean().detach()
            ),
            "self_recovery_profile_rows": (
                self_profile_rows.float().mean().detach()
            ),
            "self_recovery_distance_rows": (
                distance_self_rows.float().mean().detach()
            ),
            "self_recovery_target_skeleton": recovery_target.eq(
                BranchRecoveryHead.BACKTRACK_SKELETON
            ).float().mean().detach(),
            "self_recovery_target_profile": recovery_target.eq(
                BranchRecoveryHead.BACKTRACK_PROFILE
            ).float().mean().detach(),
            "self_recovery_target_parameter": recovery_target.eq(
                BranchRecoveryHead.BACKTRACK_PARAMETER
            ).float().mean().detach(),
            "exposure_schedule_fraction": torch.as_tensor(
                float(exposure.get("schedule_fraction", 0.0)),
                device=skeleton.device,
            ),
            "exposure_skeleton_student_selected": (
                skeleton_student_chosen.float().mean().detach()
            ),
            "exposure_skeleton_parent_changed": (
                parent_skeleton.ne(skeleton)
                .any(dim=1)
                .float()
                .mean()
                .detach()
            ),
            "exposure_skeleton_slots_corrupted": (
                skeleton_corrupted.float().mean().detach()
            ),
            "exposure_profile_student_selected": (
                profile_student_chosen.float().mean().detach()
            ),
            "exposure_verifier_negative_fraction": (
                verifier_negative.float().mean().detach()
            ),
            "exposure_clean_verifier_error": (
                clean_verifier_error.mean().detach()
            ),
            "exposure_student_verifier_error": (
                student_verifier_error.mean().detach()
            ),
            "loss_total": total.detach(),
            **skeleton_effect_metrics,
            **full_effect_metrics,
            **parameter_parent_metrics,
            **parameter_distance_metrics,
            **{
                f"loss_skeleton_{name}": value.detach()
                for name, value in skeleton_losses.items()
            },
            **{
                f"loss_parameter_{name}": value.detach()
                for name, value in parameter_losses.items()
            },
            **{
                name: value.detach() for name, value in profile_metrics.items()
            },
            **{
                name: value.detach()
                for name, value in self_profile_metrics.items()
            },
            **{
                f"loss_parameter_{name}": value.detach()
                for name, value in self_parameter_losses.items()
            },
        }
        for slot, name in enumerate(ACTION_SKELETON_SLOT_NAMES):
            if name == "pointer":
                predicted = skeleton_output["pointer_logits"].argmax(dim=-1)
                tensor_metrics["acc_skeleton_pointer"] = (
                    pointer_positive
                    .gather(1, predicted[:, None])
                    .squeeze(1)
                    .float()
                    .mean()
                    .detach()
                )
                tensor_metrics["pointer_positive_count"] = (
                    pointer_positive
                    .sum(dim=-1)
                    .float()
                    .mean()
                    .detach()
                )
            else:
                tensor_metrics[f"acc_skeleton_{name}"] = (
                    skeleton_output[f"{name}_logits"]
                    .argmax(dim=-1)
                    .eq(skeleton[:, slot])
                    .float()
                    .mean()
                    .detach()
                )
        for k in (4, 8, 12):
            tensor_metrics[f"recall_skeleton_pointer_at{k}"] = topk_set_recall(
                skeleton_output["pointer_logits"],
                pointer_positive,
                k=k,
                active_mask=skeleton_valid[:, 1],
            ).detach()
            tensor_metrics[f"recall_skeleton_pair_at{k}"] = topk_set_recall(
                pair_scores,
                pair_positive,
                k=k,
                active_mask=skeleton_valid.all(dim=1),
            ).detach()
        return total, {
            name: float(value.float().cpu())
            for name, value in tensor_metrics.items()
        }

    @torch.no_grad()
    def sample_skeletons(
        self,
        encoded: Mapping[str, torch.Tensor],
        pointer_mask: torch.Tensor,
        *,
        operation_executable_mask: torch.Tensor,
        num_samples: int,
        steps: int,
        temperature: float,
        seed: int,
        forced_pointer_id: int | None = None,
        forced_operation_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if encoded["memory"].shape[0] != 1:
            raise ValueError("sample_skeletons expects one CAD state")
        count = max(int(num_samples), 1)
        device = encoded["memory"].device
        generator = torch.Generator(device=device).manual_seed(int(seed))
        repeated = {
            key: value.expand(count, *value.shape[1:])
            for key, value in encoded.items()
        }
        repeated_pointer_mask = pointer_mask.expand(count, -1)
        pointer_id: int | None = None
        if forced_pointer_id is not None:
            pointer_id = int(forced_pointer_id)
            if not 0 <= pointer_id < pointer_mask.shape[1]:
                raise ValueError("forced_pointer_id is outside the entity table")
            if not bool(pointer_mask[0, pointer_id]):
                raise ValueError("forced_pointer_id is not an eligible pointer")
        if operation_executable_mask.shape != (
            self.action_space.operation_count,
        ):
            raise ValueError(
                "operation_executable_mask shape differs from operation space"
            )
        if not operation_executable_mask.bool().any():
            raise ValueError("execution contract permits no operation")
        operation_id: int | None = None
        if forced_operation_id is not None:
            operation_id = int(forced_operation_id)
            if not 0 <= operation_id < self.action_space.operation_count:
                raise ValueError("forced_operation_id is outside the operation space")
            if not bool(operation_executable_mask[operation_id]):
                raise ValueError("forced_operation_id is not executable")
        repeated_operation_mask = operation_executable_mask.to(device).bool()[
            None, :
        ].expand(count, -1)
        if getattr(self, "skeleton_generation_mode", "ctmc") == "direct":
            output = self._predict_skeleton_logits(
                repeated,
                repeated_pointer_mask,
                repeated_operation_mask,
            )
            selected = []
            log_probability = torch.zeros(count, device=device)
            scale = max(float(temperature), 1.0e-4)
            for name in ACTION_SKELETON_SLOT_NAMES:
                if name == "operation" and operation_id is not None:
                    selected.append(torch.full(
                        (count,), operation_id, dtype=torch.long, device=device
                    ))
                    continue
                if name == "pointer" and pointer_id is not None:
                    selected.append(torch.full(
                        (count,), pointer_id, dtype=torch.long, device=device
                    ))
                    continue
                probability = torch.softmax(
                    output[f"{name}_logits"].float() / scale,
                    dim=-1,
                )
                sampled = torch.multinomial(
                    probability, 1, generator=generator
                ).squeeze(1)
                selected.append(sampled)
                log_probability += torch.log(
                    probability.gather(1, sampled[:, None])
                    .squeeze(1)
                    .clamp_min(1.0e-12)
                )
            return torch.stack(selected, dim=1), log_probability
        slots = torch.tensor(
            self.action_space.skeleton_mask_tokens,
            device=device,
            dtype=torch.long,
        )[None, :].expand(count, -1).clone()
        log_probability = torch.zeros(count, device=device)
        step_count = max(int(steps), 1)
        for index in range(step_count):
            t0 = index / step_count
            t1 = (index + 1) / step_count
            output = self._predict_skeleton_logits(
                repeated,
                repeated_pointer_mask,
                repeated_operation_mask,
                noisy_slots=slots,
                tau=torch.full((count,), t0, device=device),
            )
            hazard = min(1.0, (t1 - t0) / max(1.0 - t0, 1.0e-8))
            for slot, name in enumerate(ACTION_SKELETON_SLOT_NAMES):
                masked = slots[:, slot].eq(
                    self.action_space.skeleton_mask_tokens[slot]
                )
                if not masked.any():
                    continue
                reveal = (
                    torch.rand(count, device=device, generator=generator)
                    < hazard
                ) & masked
                if index == step_count - 1:
                    reveal = masked
                if name == "operation" and operation_id is not None:
                    slots[reveal, slot] = operation_id
                    continue
                if name == "pointer" and pointer_id is not None:
                    slots[reveal, slot] = pointer_id
                    continue
                logits = output[f"{name}_logits"][reveal].float() / max(
                    float(temperature), 1.0e-4
                )
                probability = torch.softmax(logits, dim=-1)
                sampled = torch.multinomial(
                    probability, 1, generator=generator
                ).squeeze(1)
                slots[reveal, slot] = sampled
                log_probability[reveal] += torch.log(
                    probability.gather(1, sampled[:, None])
                    .squeeze(1)
                    .clamp_min(1.0e-12)
                )
        return slots, log_probability

    @torch.no_grad()
    def predict_skeleton_prior(
        self,
        encoded: Mapping[str, torch.Tensor],
        skeleton_slots: torch.Tensor,
        *,
        state_steps: int,
    ) -> dict[str, torch.Tensor]:
        context = self.skeleton_condition(skeleton_slots, encoded)
        current_logits, goal_logits, current_features, goal_features = (
            self.skeleton_delta_prior.forward_with_features(
                encoded["current_features"],
                encoded["goal_features"],
                context,
            )
        )
        endpoint = self._integrate_state_tokens(
            self.skeleton_state_prior,
            encoded,
            context,
            steps=state_steps,
        )
        return {
            "skeleton_context": context,
            "state_endpoint": endpoint,
            "current_change_logits": current_logits,
            "goal_change_logits": goal_logits,
            "current_delta_features": current_features,
            "goal_delta_features": goal_features,
        }

    @torch.no_grad()
    def sample_profile_topology(
        self,
        encoded: Mapping[str, torch.Tensor],
        skeleton_slots: torch.Tensor,
        skeleton_prior: Mapping[str, torch.Tensor],
        *,
        topology_steps: int,
        temperature: float,
        seed: int,
    ) -> tuple[ProfileTopology, torch.Tensor]:
        """Sample one conditional Profile-topology CTMC trajectory."""

        if self.profile_flow is None:
            raise RuntimeError("Profile Flow is disabled")
        point_count = encoded["current_features"].shape[1]
        delta_context = torch.cat(
            (
                skeleton_prior["current_delta_features"]
                * (
                    1.0
                    + torch.sigmoid(
                        skeleton_prior["current_change_logits"]
                    ).unsqueeze(-1)
                ),
                skeleton_prior["goal_delta_features"]
                * (
                    1.0
                    + torch.sigmoid(
                        skeleton_prior["goal_change_logits"]
                    ).unsqueeze(-1)
                ),
            ),
            dim=1,
        )
        delta_mask = self._profile_delta_mask(encoded)
        return self.profile_flow.sample_topology(
            ProfileFlowCondition(
                geometry_memory=encoded["memory"],
                geometry_memory_mask=encoded["memory_mask"],
                action_embedding=skeleton_prior["skeleton_context"],
                pointer_embedding=self.pointer_condition(
                    skeleton_slots, encoded
                ),
                state_tokens=skeleton_prior["state_endpoint"],
                delta_features=delta_context,
                delta_mask=delta_mask,
            ),
            topology_steps=topology_steps,
            temperature=temperature,
            seed=seed,
        )

    @torch.no_grad()
    def sample_profiles(
        self,
        encoded: Mapping[str, torch.Tensor],
        skeleton_slots: torch.Tensor,
        plane: torch.Tensor,
        skeleton_prior: Mapping[str, torch.Tensor],
        *,
        topology_steps: int,
        geometry_fsq_steps: int,
        geometry_residual_steps: int,
        temperature: float,
        seed: int,
        geometry_fsq_beam_width: int = 1,
        geometry_fsq_beam_rank: int = 0,
        topology_override: ProfileTopology | None = None,
        topology_log_probability_override: torch.Tensor | None = None,
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        dict[str, object],
    ]:
        point_count = encoded["current_features"].shape[1]
        delta_context = torch.cat(
            (
                skeleton_prior["current_delta_features"]
                * (
                    1.0
                    + torch.sigmoid(
                        skeleton_prior["current_change_logits"]
                    ).unsqueeze(-1)
                ),
                skeleton_prior["goal_delta_features"]
                * (
                    1.0
                    + torch.sigmoid(
                        skeleton_prior["goal_change_logits"]
                    ).unsqueeze(-1)
                ),
            ),
            dim=1,
        )
        delta_mask = self._profile_delta_mask(encoded)
        return self.profile_flow.sample_tensors(
            encoded["memory"],
            encoded["memory_mask"],
            skeleton_prior["skeleton_context"],
            self.pointer_condition(skeleton_slots, encoded),
            skeleton_prior["state_endpoint"],
            delta_context,
            plane,
            delta_mask,
            topology_steps=topology_steps,
            geometry_fsq_steps=geometry_fsq_steps,
            geometry_fsq_beam_width=geometry_fsq_beam_width,
            geometry_fsq_beam_rank=geometry_fsq_beam_rank,
            geometry_residual_steps=geometry_residual_steps,
            temperature=temperature,
            seed=seed,
            topology_override=topology_override,
            topology_log_probability_override=(
                topology_log_probability_override
            ),
        )

    def encode_profile(
        self, profile_tensors: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self.profile_program_encoder(profile_tensors)

    @staticmethod
    def _sample_categorical(
        logits: torch.Tensor,
        *,
        temperature: float,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probability = torch.softmax(
            logits.float() / max(float(temperature), 1.0e-4), dim=-1
        )
        sampled = torch.multinomial(
            probability, 1, generator=generator
        ).squeeze(1)
        return sampled, torch.log(
            probability.gather(1, sampled[:, None])
            .squeeze(1)
            .clamp_min(1.0e-12)
        )

    @torch.no_grad()
    def sample_parameter_plans(
        self,
        encoded: Mapping[str, torch.Tensor],
        skeleton_context: torch.Tensor,
        profile_context: torch.Tensor,
        *,
        extent_executable_mask: torch.Tensor,
        extent_direction_compatibility: torch.Tensor,
        extent_distance_valid: torch.Tensor,
        steps: int,
        temperature: float,
        seed: int,
        forced_slots: tuple[int | None, int | None, int | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strict ancestral sampling: extent, then direction, then FSQ.

        The compatibility tensors are built from the runtime vocabulary and
        :func:`parameter_contract.extent_rule`; unsupported extents therefore
        fail before sampling rather than silently receiving a generic mask.
        """

        batch = skeleton_context.shape[0]
        device = skeleton_context.device
        expected = (
            self.action_space.extent_count,
            self.action_space.direction_count,
        )
        if tuple(extent_direction_compatibility.shape) != expected:
            raise ValueError(
                "extent_direction_compatibility must be " + str(expected)
            )
        if extent_distance_valid.shape != (self.action_space.extent_count,):
            raise ValueError("extent_distance_valid shape differs from extent space")
        if extent_executable_mask.shape != (self.action_space.extent_count,):
            raise ValueError("extent_executable_mask shape differs from extent space")
        contract_executable = extent_executable_mask.bool()
        executable = contract_executable.clone()
        forced = forced_slots or (None, None, None)
        if len(forced) != 3:
            raise ValueError("forced parameter slots must contain extent/direction/distance")
        forced_extent, forced_direction, forced_distance = forced
        if forced_extent is not None:
            forced_extent = int(forced_extent)
            if not 0 <= forced_extent < self.action_space.extent_count:
                raise ValueError("forced extent is outside the extent space")
            restricted = torch.zeros_like(executable)
            restricted[forced_extent] = True
            executable &= restricted
        if forced_direction is not None:
            forced_direction = int(forced_direction)
            if not 0 <= forced_direction < self.action_space.direction_count:
                raise ValueError("forced direction is outside the direction space")
            executable &= extent_direction_compatibility[:, forced_direction].bool()
        if forced_distance is not None:
            forced_distance = int(forced_distance)
            if not 0 <= forced_distance < self.action_space.parameter_codebook_size:
                raise ValueError("forced distance code is outside ordered FSQ")
            if forced_distance != 0:
                executable &= extent_distance_valid.bool()
        if not executable.any():
            raise ValueError("parameter execution contract permits no extent")
        if not extent_direction_compatibility.bool()[contract_executable].any(dim=1).all():
            raise ValueError("every executable extent must permit a direction")
        if extent_direction_compatibility.bool()[~contract_executable].any():
            raise ValueError("unsupported extents must have no compatible direction")
        generator = torch.Generator(device=device).manual_seed(int(seed))
        slots = torch.tensor(
            self.action_space.parameter_mask_tokens,
            device=device,
            dtype=torch.long,
        )[None, :].expand(batch, -1).clone()
        log_probability = torch.zeros(batch, device=device)
        step_count = max(int(steps), 1)

        def reveal_slot(
            slot: int,
            name: str,
            *,
            class_mask: torch.Tensor | None = None,
        ) -> None:
            mask_token = self.action_space.parameter_mask_tokens[slot]
            forced_value = forced[slot]
            for index in range(step_count):
                t0 = index / step_count
                t1 = (index + 1) / step_count
                kwargs: dict[str, torch.Tensor] = {}
                if name == "extent" and class_mask is not None:
                    kwargs["extent_mask"] = class_mask
                if name == "direction" and class_mask is not None:
                    kwargs["direction_mask"] = class_mask
                if name == "distance" and class_mask is not None:
                    kwargs["distance_code_mask"] = class_mask
                output = self.parameter_flow(
                    slots,
                    torch.full((batch,), t0, device=device),
                    encoded["memory"],
                    encoded["memory_mask"],
                    skeleton_context,
                    profile_context,
                    **kwargs,
                )
                masked = slots[:, slot].eq(mask_token)
                if not masked.any():
                    break
                hazard = min(
                    1.0, (t1 - t0) / max(1.0 - t0, 1.0e-8)
                )
                reveal = (
                    torch.rand(batch, device=device, generator=generator)
                    < hazard
                ) & masked
                if index == step_count - 1:
                    reveal = masked
                if not reveal.any():
                    continue
                if forced_value is not None:
                    value = int(forced_value)
                    if class_mask is not None and not bool(
                        class_mask[reveal, value].all()
                    ):
                        raise ValueError(f"forced {name} violates its execution mask")
                    slots[reveal, slot] = value
                    continue
                sampled, sampled_logp = self._sample_categorical(
                    output[f"{name}_logits"][reveal],
                    temperature=temperature,
                    generator=generator,
                )
                slots[reveal, slot] = sampled
                log_probability[reveal] += sampled_logp

        reveal_slot(
            0,
            "extent",
            class_mask=executable.to(device)[None, :].expand(batch, -1),
        )
        extent = slots[:, 0]

        direction_mask = extent_direction_compatibility.to(device).bool()[extent]
        reveal_slot(1, "direction", class_mask=direction_mask)

        distance_valid = extent_distance_valid.to(device).bool()[extent]
        distance_mask = torch.ones(
            (batch, self.action_space.parameter_codebook_size),
            dtype=torch.bool,
            device=device,
        )
        distance_mask[~distance_valid, 1:] = False
        before_distance = log_probability.clone()
        reveal_slot(2, "distance", class_mask=distance_mask)
        # No-distance extents use the canonical padding code 0.  It is not a
        # probabilistic model decision and contributes no policy score.
        log_probability = torch.where(
            distance_valid,
            log_probability,
            before_distance,
        )
        slot_valid = torch.stack(
            (
                torch.ones_like(distance_valid),
                torch.ones_like(distance_valid),
                distance_valid,
            ),
            dim=1,
        )
        return slots, log_probability, slot_valid

    @torch.no_grad()
    def topk_parameter_plans(
        self,
        encoded: Mapping[str, torch.Tensor],
        skeleton_context: torch.Tensor,
        profile_context: torch.Tensor,
        *,
        extent_executable_mask: torch.Tensor,
        extent_direction_compatibility: torch.Tensor,
        extent_distance_valid: torch.Tensor,
        count: int,
        temperature: float,
        forced_slots: tuple[int | None, int | None, int | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact lazy beam for extent -> direction -> ordered distance code."""

        if skeleton_context.shape[0] != 1 or profile_context.shape[0] != 1:
            raise ValueError("topk_parameter_plans expects one Profile candidate")
        requested = max(1, int(count))
        device = skeleton_context.device
        scale = max(float(temperature), 1.0e-4)
        mask_tokens = torch.tensor(
            self.action_space.parameter_mask_tokens,
            dtype=torch.long,
            device=device,
        )
        forced = forced_slots or (None, None, None)
        if len(forced) != 3:
            raise ValueError("forced parameter slots must contain extent/direction/distance")
        forced_extent, forced_direction, forced_distance = forced

        def expand_encoded(size: int) -> dict[str, torch.Tensor]:
            result: dict[str, torch.Tensor] = {}
            for name, value in encoded.items():
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"encoded field {name!r} is not a tensor")
                if value.ndim > 0 and value.shape[0] == 1:
                    result[name] = value.expand(size, *value.shape[1:])
                else:
                    result[name] = value
            return result

        slots = mask_tokens[None, :].clone()
        executable = extent_executable_mask.to(device).bool()
        if forced_extent is not None:
            forced_extent = int(forced_extent)
            if not 0 <= forced_extent < self.action_space.extent_count:
                raise ValueError("forced extent is outside the extent space")
            restricted = torch.zeros_like(executable)
            restricted[forced_extent] = True
            executable &= restricted
        if forced_direction is not None:
            forced_direction = int(forced_direction)
            if not 0 <= forced_direction < self.action_space.direction_count:
                raise ValueError("forced direction is outside the direction space")
            executable &= extent_direction_compatibility[:, forced_direction].to(device).bool()
        if forced_distance is not None:
            forced_distance = int(forced_distance)
            if not 0 <= forced_distance < self.action_space.parameter_codebook_size:
                raise ValueError("forced distance code is outside ordered FSQ")
            if forced_distance != 0:
                executable &= extent_distance_valid.to(device).bool()
        if not executable.any():
            raise ValueError("forced parameter intervention permits no executable extent")
        output = self.parameter_flow(
            slots,
            torch.zeros(1, device=device),
            encoded["memory"],
            encoded["memory_mask"],
            skeleton_context,
            profile_context,
            extent_mask=executable[None, :],
        )
        extent_logits = output["extent_logits"][0].float().masked_fill(
            ~executable, -torch.inf
        )
        extent_logp = torch.log_softmax(extent_logits / scale, dim=-1)
        if forced_extent is not None:
            extent_logp = torch.full_like(extent_logp, -torch.inf)
            extent_logp[forced_extent] = 0.0
        extent_count = min(requested, int(torch.isfinite(extent_logp).sum()))
        extent_values, extents = extent_logp.topk(extent_count)

        slots = mask_tokens[None, :].expand(extent_count, -1).clone()
        slots[:, 0] = extents
        direction_mask = extent_direction_compatibility.to(device).bool()[extents]
        output = self.parameter_flow(
            slots,
            torch.zeros(extent_count, device=device),
            expand_encoded(extent_count)["memory"],
            expand_encoded(extent_count)["memory_mask"],
            skeleton_context.expand(extent_count, -1),
            profile_context.expand(extent_count, -1),
            direction_mask=direction_mask,
        )
        direction_logits = output["direction_logits"].float().masked_fill(
            ~direction_mask, -torch.inf
        )
        direction_logp = torch.log_softmax(direction_logits / scale, dim=-1)
        if forced_direction is not None:
            if not direction_mask[:, forced_direction].all():
                raise ValueError("forced direction violates an extent compatibility mask")
            direction_logp = torch.full_like(direction_logp, -torch.inf)
            direction_logp[:, forced_direction] = 0.0
        extent_direction_scores = extent_values[:, None] + direction_logp
        finite = torch.isfinite(extent_direction_scores)
        pair_count = min(requested, int(finite.sum()))
        pair_values, pair_flat = extent_direction_scores.flatten().topk(pair_count)
        direction_classes = extent_direction_scores.shape[1]
        extent_parent = pair_flat.div(direction_classes, rounding_mode="floor")
        directions = pair_flat.remainder(direction_classes)

        slots = mask_tokens[None, :].expand(pair_count, -1).clone()
        slots[:, 0] = extents[extent_parent]
        slots[:, 1] = directions
        distance_valid = extent_distance_valid.to(device).bool()[slots[:, 0]]
        distance_mask = torch.ones(
            (pair_count, self.action_space.parameter_codebook_size),
            dtype=torch.bool,
            device=device,
        )
        distance_mask[~distance_valid, 1:] = False
        encoded_pair = expand_encoded(pair_count)
        output = self.parameter_flow(
            slots,
            torch.zeros(pair_count, device=device),
            encoded_pair["memory"],
            encoded_pair["memory_mask"],
            skeleton_context.expand(pair_count, -1),
            profile_context.expand(pair_count, -1),
            distance_code_mask=distance_mask,
        )
        distance_logits = output["distance_logits"].float().masked_fill(
            ~distance_mask, -torch.inf
        )
        distance_logp = torch.log_softmax(distance_logits / scale, dim=-1)
        if (~distance_valid).any():
            distance_logp[~distance_valid] = -torch.inf
            distance_logp[~distance_valid, 0] = 0.0
        if forced_distance is not None:
            if not distance_mask[:, forced_distance].all():
                raise ValueError("forced distance code violates an extent distance mask")
            distance_logp = torch.full_like(distance_logp, -torch.inf)
            distance_logp[:, forced_distance] = 0.0
        full_scores = pair_values[:, None] + distance_logp
        finite = torch.isfinite(full_scores)
        result_count = min(requested, int(finite.sum()))
        values, flat = full_scores.flatten().topk(result_count)
        code_count = full_scores.shape[1]
        pair_parent = flat.div(code_count, rounding_mode="floor")
        codes = flat.remainder(code_count)
        result = slots[pair_parent].clone()
        result[:, 2] = codes
        valid = torch.stack(
            (
                torch.ones(result_count, dtype=torch.bool, device=device),
                torch.ones(result_count, dtype=torch.bool, device=device),
                distance_valid[pair_parent],
            ),
            dim=1,
        )
        return result, values, valid

    def fsq_interval_features(
        self,
        parameter_slots: torch.Tensor,
    ) -> torch.Tensor:
        codes = parameter_slots[:, 2].long()
        if codes.lt(0).any() or codes.ge(
            self.ordered_magnitude_fsq.bin_count
        ).any():
            raise ValueError("distance code is outside ordered FSQ")
        dtype = torch.float32
        device = parameter_slots.device
        count = float(self.ordered_magnitude_fsq.bin_count)
        lower_unit = codes.to(dtype) / count
        upper_unit = (codes.to(dtype) + 1.0) / count
        center_unit = (lower_unit + upper_unit) * 0.5
        scale = torch.as_tensor(
            self.ordered_magnitude_fsq.asinh_max,
            dtype=dtype,
            device=device,
        )
        lower = torch.sinh(lower_unit * scale)
        center = torch.sinh(center_unit * scale)
        upper = torch.sinh(upper_unit * scale)
        direction = parameter_slots[:, 1].long()
        sign = torch.where(
            direction.eq(int(Direction.MINUS)),
            -torch.ones_like(center),
            torch.ones_like(center),
        )
        return torch.stack((center * sign, lower, upper), dim=1)

    @torch.no_grad()
    def sample_distance_residual(
        self,
        encoded: Mapping[str, torch.Tensor],
        skeleton_context: torch.Tensor,
        profile_context: torch.Tensor,
        parameter_slots: torch.Tensor,
        normalization_scale_mm: torch.Tensor,
        distance_valid: torch.Tensor,
        *,
        steps: int,
        seed: int,
    ) -> dict[str, torch.Tensor]:
        if distance_valid.shape != (parameter_slots.shape[0],):
            raise ValueError("distance_valid must be [batch]")
        distance_valid = distance_valid.to(parameter_slots.device).bool()
        interval = self.fsq_interval_features(parameter_slots)
        interval = torch.where(
            distance_valid[:, None], interval, torch.zeros_like(interval)
        )
        coarse_context = self.coarse_parameter_encoder(parameter_slots, interval)
        batch = parameter_slots.shape[0]
        device = parameter_slots.device
        generator = torch.Generator(device=device).manual_seed(int(seed))
        maximum = float(self.ordered_magnitude_fsq.maximum_latent)
        mathematical_bound = torch.as_tensor(
            maximum, dtype=torch.float32, device=device
        )
        numerical_bound = torch.nextafter(
            mathematical_bound,
            torch.zeros((), dtype=torch.float32, device=device),
        )
        state = (
            torch.rand((batch, 1), device=device, generator=generator) * 2.0
            - 1.0
        ) * numerical_bound
        count = max(int(steps), 1)
        dt = 1.0 / count
        for index in range(count):
            tau = torch.full((batch,), index * dt, device=device)
            velocity = self.distance_residual_flow(
                state,
                tau,
                encoded["memory"][:, 0],
                skeleton_context,
                profile_context,
                coarse_context,
                interval,
            )
            state = _bounded_residual_flow_step(
                state,
                velocity,
                dt=dt,
                maximum_latent=maximum,
            )
        residual = torch.zeros(batch, device=device, dtype=torch.float32)
        distance_mm = torch.zeros(batch, device=device, dtype=torch.float32)
        if distance_valid.any():
            residual[distance_valid] = (
                self.ordered_magnitude_fsq.latent_to_residual_torch(
                    state[distance_valid, 0].float()
                )
            )
            distance_mm[distance_valid] = self.ordered_magnitude_fsq.decode_torch(
                parameter_slots[distance_valid, 2],
                residual[distance_valid],
                normalization_scale_mm[distance_valid].float(),
                parameter_slots[distance_valid, 1],
            )
        state = torch.where(
            distance_valid[:, None], state, torch.zeros_like(state)
        )
        return {
            "interval_features": interval,
            "residual_latent": state,
            "residual_unit": residual[:, None],
            "signed_distance_mm": distance_mm[:, None],
            "signed_distance_normalized": (
                distance_mm / normalization_scale_mm.float()
            )[:, None],
        }

    @torch.no_grad()
    def predict_full_effects(
        self,
        encoded: Mapping[str, torch.Tensor],
        skeleton_slots: torch.Tensor,
        profile_tensors: Mapping[str, torch.Tensor],
        parameter_slots: torch.Tensor,
        distance: Mapping[str, torch.Tensor],
        *,
        state_steps: int,
    ) -> dict[str, torch.Tensor]:
        skeleton_context = self.skeleton_condition(skeleton_slots, encoded)
        profile_context = self.profile_program_encoder(profile_tensors)
        interval = distance["interval_features"]
        parameter_context = self.parameter_encoder(
            parameter_slots,
            signed_anchor=interval[:, 0:1],
            lower_magnitude=interval[:, 1:2],
            upper_magnitude=interval[:, 2:3],
            residual_unit=distance["residual_unit"],
            residual_latent=distance["residual_latent"],
            exact_signed_distance=distance["signed_distance_normalized"],
        )
        context = self.full_action_encoder(
            skeleton_context,
            profile_context,
            parameter_context,
            encoded["memory"][:, 0],
        )
        current_logits, goal_logits = self.full_delta_verifier(
            encoded["current_features"], encoded["goal_features"], context
        )
        endpoint = self._integrate_state_tokens(
            self.full_state_verifier,
            encoded,
            context,
            steps=state_steps,
        )
        recovery_logits = self.branch_recovery_head(context)
        return {
            "full_action_context": context,
            "state_endpoint": endpoint,
            "state_goal_mse": (
                endpoint - encoded["goal_tokens"]
            ).float().pow(2).mean(dim=(1, 2)),
            "current_change_logits": current_logits,
            "goal_change_logits": goal_logits,
            "recovery_logits": recovery_logits,
            "recovery_probabilities": torch.softmax(
                recovery_logits.float(), dim=-1
            ),
            "recovery_decision": recovery_logits.argmax(dim=-1),
        }


# Retain the public class name used by the command-line entry points while
# making the checkpoint-breaking causal implementation unambiguous.
CADFlowMatchingSmokeModel = CausalCADFlowMatchingModel


__all__ = [
    "ActionSpace",
    "BranchRecoveryHead",
    "CADFlowMatchingSmokeModel",
    "CausalCADFlowMatchingModel",
    "CoarseParameterEncoder",
    "DirectActionSkeletonTransformer",
    "DiscreteActionSkeletonFlow",
    "DiscreteParameterPlanFlow",
    "DistanceResidualVelocityField",
    "FullActionEncoder",
    "ParameterPlanEncoder",
    "ProfileProgramEncoder",
]
