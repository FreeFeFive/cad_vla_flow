"""Unified typed autoregressive CAD-VLA model.

The model uses one causal action decoder and three typed output domains:
fixed CAD tokens, dynamic entity pointers, and typed geometry codes.  Point
clouds, B-Rep context, entity candidates, history, and optional instruction text
are fused into one context memory.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cad_foundation.models.brep_encoder import BRepGraphEncoder
from cad_foundation.vla.quantization import GeometryGroupSpec
from cad_foundation.vla.refinement import (
    ConditionalFlowRefiner,
    EffectValueHead,
    ScalarResidualExpert,
    masked_effect_loss,
)
from cad_foundation.vla.schema import TokenKind
from cad_foundation.vla.vocab import CADVLAVocabulary


def _scale_backbone_gradient(value: torch.Tensor, scale: float) -> torch.Tensor:
    """Keep the forward value unchanged while scaling gradients to its producer."""

    factor = max(float(scale), 0.0)
    if factor == 1.0:
        return value
    detached = value.detach()
    return detached + factor * (value - detached)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PointLatentBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn = FeedForward(dim, mlp_ratio, dropout)

    def forward(self, latent: torch.Tensor, point_features: torch.Tensor, point_mask: torch.Tensor) -> torch.Tensor:
        key_padding = ~point_mask.bool()
        cross, _ = self.cross(
            self.q_norm(latent),
            self.kv_norm(point_features),
            self.kv_norm(point_features),
            key_padding_mask=key_padding,
            need_weights=False,
        )
        latent = latent + cross
        self_out, _ = self.self_attn(
            self.self_norm(latent),
            self.self_norm(latent),
            self.self_norm(latent),
            need_weights=False,
        )
        latent = latent + self_out
        return latent + self.ffn(latent)


class PointStateEncoder(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        num_tokens: int,
        depth: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, dim),
            nn.LayerNorm(dim),
        )
        self.queries = nn.Parameter(torch.randn(num_tokens, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [PointLatentBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.empty_state = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, points: torch.Tensor, point_mask: torch.Tensor) -> torch.Tensor:
        features = self.point_mlp(points.float())
        latent = self.queries.unsqueeze(0).expand(points.shape[0], -1, -1)
        safe_mask = point_mask.bool().clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
            features = features.clone()
            features[empty, 0:1] = self.empty_state.to(
                device=features.device,
                dtype=features.dtype,
            )
        for block in self.blocks:
            latent = block(latent, features, safe_mask)
        return self.norm(latent)


class EntityTableEncoder(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int,
        num_entity_types: int,
        dim: int,
        depth: int,
        heads: int,
        dropout: float,
        max_entities: int,
        use_position_embedding: bool,
    ) -> None:
        super().__init__()
        self.feature_proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.type_embed = nn.Embedding(num_entity_types, dim)
        self.source_embed = nn.Embedding(8, dim)
        self.position_embed = nn.Embedding(max_entities, dim)
        self.use_position_embedding = bool(use_position_embedding)
        self.position_embed.weight.requires_grad_(self.use_position_embedding)
        self.parent_proj = nn.Linear(dim, dim, bias=False)
        self.parent_norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=max(1, depth))
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        features: torch.Tensor,
        type_ids: torch.Tensor,
        source_ids: torch.Tensor,
        parent_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        positions = torch.arange(features.shape[1], device=features.device).unsqueeze(0)
        hidden = (
            self.feature_proj(features.float())
            + self.type_embed(type_ids)
            + self.source_embed(source_ids.clamp(0, self.source_embed.num_embeddings - 1))
        )
        if self.use_position_embedding:
            hidden = hidden + self.position_embed(positions.clamp_max(self.position_embed.num_embeddings - 1))
        if hidden.shape[1] > 0:
            parent_valid = (parent_ids >= 0) & mask.bool()
            safe_parent = parent_ids.clamp(0, hidden.shape[1] - 1)
            parent_hidden = hidden.gather(1, safe_parent.unsqueeze(-1).expand_as(hidden))
            hidden = hidden + self.parent_proj(parent_hidden) * parent_valid.unsqueeze(-1).to(hidden.dtype)
            hidden = self.parent_norm(hidden)
        hidden = self.encoder(hidden, src_key_padding_mask=~mask.bool())
        return self.norm(hidden) * mask.unsqueeze(-1).to(hidden.dtype)


class CADVLAModel(nn.Module):
    def __init__(self, cfg: dict[str, Any], vocab: CADVLAVocabulary) -> None:
        super().__init__()
        self.vocab = vocab
        dim = int(cfg.get("hidden_dim", 1024))
        heads = int(cfg.get("num_heads", 16))
        dropout = float(cfg.get("dropout", 0.1))
        self.dim = dim
        self.max_action_tokens = int(cfg.get("max_action_tokens", 384))
        self.static_vocab_size = len(vocab.static_to_id)
        self.num_roles = len(vocab.pointer_role_to_id)
        self.num_groups = len(vocab.geometry_group_to_id)
        self.max_geometry_codes = vocab.max_geometry_codebook_size

        point_cfg = cfg.get("point_encoder", {})
        self.point_encoder = PointStateEncoder(
            dim=dim,
            num_tokens=int(point_cfg.get("num_tokens", 32)),
            depth=int(point_cfg.get("depth", 4)),
            heads=int(point_cfg.get("num_heads", heads)),
            mlp_ratio=float(point_cfg.get("mlp_ratio", 4.0)),
            dropout=float(point_cfg.get("dropout", dropout)),
        )
        self.point_type_embed = nn.Embedding(3, dim)

        text_cfg = cfg.get("text_encoder", {})
        self.text_embedding = nn.Embedding(int(text_cfg.get("hash_buckets", 32768)), dim, padding_idx=0)
        self.text_type_embed = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self.static_embedding = nn.Embedding(self.static_vocab_size, dim, padding_idx=vocab.static_to_id.get("<PAD>", 0))
        self.history_type_embed = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        entity_cfg = cfg.get("entity_encoder", {})
        self.entity_encoder = EntityTableEncoder(
            feature_dim=int(entity_cfg.get("feature_dim", 32)),
            num_entity_types=len(vocab.entity_type_to_id),
            dim=dim,
            depth=int(entity_cfg.get("depth", 2)),
            heads=int(entity_cfg.get("num_heads", heads)),
            dropout=float(entity_cfg.get("dropout", dropout)),
            max_entities=int(entity_cfg.get("max_entities", 256)),
            use_position_embedding=bool(entity_cfg.get("use_position_embedding", False)),
        )
        self.entity_type_context = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.contextualize_entities = bool(entity_cfg.get("contextualize_candidates", True))
        self.entity_context_norm = nn.LayerNorm(dim)
        self.entity_context_attention = nn.MultiheadAttention(
            dim,
            int(entity_cfg.get("num_heads", heads)),
            dropout=float(entity_cfg.get("dropout", dropout)),
            batch_first=True,
        )
        if not self.contextualize_entities:
            for module in (self.entity_context_norm, self.entity_context_attention):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)

        brep_cfg = cfg.get("brep_encoder", {})
        self.use_brep = bool(brep_cfg.get("enabled", True))
        if self.use_brep:
            self.brep_encoder = BRepGraphEncoder(
                hidden_dim=dim,
                num_heads=int(brep_cfg.get("num_heads", heads)),
                num_layers=int(brep_cfg.get("num_layers", 2)),
                message_layers=int(brep_cfg.get("message_layers", 2)),
                dropout=float(brep_cfg.get("dropout", dropout)),
            )
            self.brep_type_embed = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        else:
            self.brep_encoder = None

        self.context_cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        context_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * float(cfg.get("context_mlp_ratio", 4.0))),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(
            context_layer,
            num_layers=max(1, int(cfg.get("context_layers", 6))),
        )
        self.context_norm = nn.LayerNorm(dim)

        self.kind_embedding = nn.Embedding(3, dim)
        self.pointer_role_embedding = nn.Embedding(self.num_roles, dim)
        self.geometry_group_embedding = nn.Embedding(self.num_groups, dim)
        self.geometry_code_embedding = nn.Embedding(self.max_geometry_codes, dim)
        self.action_position_embedding = nn.Embedding(self.max_action_tokens, dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * float(cfg.get("decoder_mlp_ratio", 4.0))),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.action_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=max(1, int(cfg.get("decoder_layers", 12))),
        )
        self.action_norm = nn.LayerNorm(dim)

        self.static_head = nn.Linear(dim, self.static_vocab_size, bias=False)
        if bool(cfg.get("tie_static_embeddings", True)):
            self.static_head.weight = self.static_embedding.weight
        self.pointer_query = nn.Linear(dim, dim, bias=False)
        self.pointer_key = nn.Linear(dim, dim, bias=False)
        self.geometry_head = nn.Linear(dim, self.max_geometry_codes)

        refinement_cfg = cfg.get("continuous_refinement") or {}
        scalar_cfg = refinement_cfg.get("scalar_residual") or {}
        self.continuous_backbone_gradient_scale = float(
            refinement_cfg.get("backbone_gradient_scale", 0.10)
        )
        self.scalar_residual_expert: ScalarResidualExpert | None = None
        if bool(scalar_cfg.get("enabled", False)):
            self.scalar_residual_expert = ScalarResidualExpert(
                dim=dim,
                hidden_dim=int(scalar_cfg.get("hidden_dim", max(dim // 2, 64))),
                max_bin_residual=float(scalar_cfg.get("max_bin_residual", 2.0)),
                dropout=float(scalar_cfg.get("dropout", dropout)),
            )

        flow_cfg = refinement_cfg.get("structured_flow") or {}
        self.structured_refiner: ConditionalFlowRefiner | None = None
        if bool(flow_cfg.get("enabled", False)):
            self.structured_refiner = ConditionalFlowRefiner(
                condition_dim=dim,
                value_dim=int(flow_cfg.get("value_dim", 240)),
                hidden_dim=int(flow_cfg.get("hidden_dim", min(dim, 1024))),
                depth=int(flow_cfg.get("depth", 4)),
                dropout=float(flow_cfg.get("dropout", dropout)),
            )

        effect_cfg = cfg.get("effect_value_head") or {}
        self.effect_backbone_gradient_scale = float(effect_cfg.get("backbone_gradient_scale", 0.25))
        self.effect_value_head: EffectValueHead | None = None
        if bool(effect_cfg.get("enabled", False)):
            self.effect_value_head = EffectValueHead(
                dim=dim,
                hidden_dim=int(effect_cfg.get("hidden_dim", max(dim // 2, 128))),
                dropout=float(effect_cfg.get("dropout", dropout)),
            )
        self.action_condition_norm = nn.LayerNorm(dim)

        role_type_mask = torch.ones(self.num_roles, len(vocab.entity_type_to_id), dtype=torch.bool)
        for role, role_id in vocab.pointer_role_to_id.items():
            allowed = vocab.pointer_role_allowed_entity_types.get(role)
            if not allowed:
                continue
            role_type_mask[role_id].fill_(False)
            for entity_type in allowed:
                type_id = vocab.entity_type_to_id.get(entity_type)
                if type_id is not None:
                    role_type_mask[role_id, type_id] = True
        self.register_buffer("role_type_mask", role_type_mask, persistent=True)

        group_code_mask = torch.zeros(self.num_groups, self.max_geometry_codes, dtype=torch.bool)
        for group, group_id in vocab.geometry_group_to_id.items():
            size = vocab.geometry_specs[group].codebook_size
            group_code_mask[group_id, :size] = True
        self.register_buffer("group_code_mask", group_code_mask, persistent=True)

        self._reset_embedding_parameters(cfg.get("initialization") or {})
        if self.scalar_residual_expert is not None:
            final = self.scalar_residual_expert.network[-1]
            assert isinstance(final, nn.Linear)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def _reset_embedding_parameters(self, cfg: dict[str, Any]) -> None:
        """Use language-model-scale embeddings instead of PyTorch's unit variance default."""
        std = float(cfg.get("embedding_std", 0.02))
        if not math.isfinite(std) or std <= 0.0:
            raise ValueError(f"initialization.embedding_std must be finite and positive, got {std}")
        with torch.no_grad():
            for module in self.modules():
                if not isinstance(module, nn.Embedding):
                    continue
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()

    @staticmethod
    def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def encode_context(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current = self.point_encoder(batch["current_points"], batch["current_point_mask"])
        goal = self.point_encoder(batch["goal_points"], batch["goal_point_mask"])
        diff = goal - current
        current = current + self.point_type_embed.weight[0].view(1, 1, -1)
        goal = goal + self.point_type_embed.weight[1].view(1, 1, -1)
        diff = diff + self.point_type_embed.weight[2].view(1, 1, -1)
        point_mask = torch.ones(current.shape[:2], dtype=torch.bool, device=current.device)

        text = self.text_embedding(batch["text_ids"]) + self.text_type_embed
        text_mask = batch["text_mask"].bool()
        history = self.static_embedding(batch["history_ids"]) + self.history_type_embed
        history_mask = batch["history_mask"].bool()
        entity = self.entity_encoder(
            batch["entity_features"],
            batch["entity_type_ids"],
            batch["entity_source_ids"],
            batch["entity_parent_ids"],
            batch["entity_mask"],
        )
        entity_mask = batch["entity_mask"].bool()

        brep = None
        if self.use_brep and self.brep_encoder is not None and "brep_graph" in batch:
            brep = self.brep_encoder.entity_tokens(batch["brep_graph"]) + self.brep_type_embed

        if self.contextualize_entities and entity.shape[1] > 0:
            geometry_parts = [current, goal, diff]
            geometry_masks = [point_mask, point_mask, point_mask]
            if brep is not None:
                geometry_parts.append(brep)
                geometry_masks.append(torch.ones(brep.shape[:2], dtype=torch.bool, device=brep.device))
            geometry_context = torch.cat(geometry_parts, dim=1)
            geometry_mask = torch.cat(geometry_masks, dim=1)
            refined, _ = self.entity_context_attention(
                query=self.entity_context_norm(entity),
                key=geometry_context,
                value=geometry_context,
                key_padding_mask=~geometry_mask,
                need_weights=False,
            )
            entity = (entity + refined) * entity_mask.unsqueeze(-1).to(entity.dtype)
        entity_context = entity + self.entity_type_context

        context_parts = [self.context_cls.expand(current.shape[0], -1, -1), text, current, goal, diff, history, entity_context]
        mask_parts = [
            torch.ones((current.shape[0], 1), dtype=torch.bool, device=current.device),
            text_mask,
            point_mask,
            point_mask,
            point_mask,
            history_mask,
            entity_mask,
        ]
        if brep is not None:
            context_parts.append(brep)
            mask_parts.append(torch.ones(brep.shape[:2], dtype=torch.bool, device=brep.device))
        memory = torch.cat(context_parts, dim=1)
        memory_mask = torch.cat(mask_parts, dim=1)
        memory = self.context_encoder(memory, src_key_padding_mask=~memory_mask)
        return self.context_norm(memory), memory_mask, entity

    def embed_action_inputs(self, batch: dict[str, torch.Tensor], entity: torch.Tensor) -> torch.Tensor:
        kind = batch["input_kind"]
        value = batch["input_value"]
        aux = batch["input_aux"]
        _, length = kind.shape

        # Under FSDP mixed precision, context/entity activations can remain
        # float32 while embedding outputs are bf16/fp16. Use the static
        # embedding output as the dtype/device anchor, then explicitly cast
        # pointer context before combining it with typed embeddings.
        static_hidden = self.static_embedding(value.clamp(0, self.static_vocab_size - 1))
        hidden = torch.zeros_like(static_hidden)

        static_mask = kind == int(TokenKind.STATIC)
        if static_mask.any():
            hidden[static_mask] = static_hidden[static_mask]
        pointer_mask = kind == int(TokenKind.POINTER)
        if pointer_mask.any():
            safe = value.clamp(0, max(entity.shape[1] - 1, 0))
            gathered = entity.gather(1, safe.unsqueeze(-1).expand(-1, -1, self.dim)).to(hidden.dtype)
            pointer_hidden = gathered + self.pointer_role_embedding(aux.clamp(0, self.num_roles - 1))
            hidden[pointer_mask] = pointer_hidden[pointer_mask]
        geometry_mask = kind == int(TokenKind.GEOMETRY)
        if geometry_mask.any():
            geometry_hidden = (
                self.geometry_code_embedding(value.clamp(0, self.max_geometry_codes - 1))
                + self.geometry_group_embedding(aux.clamp(0, self.num_groups - 1))
            ).to(hidden.dtype)
            hidden[geometry_mask] = geometry_hidden[geometry_mask]
        safe_kind = kind.clamp(0, 2)
        hidden = hidden + self.kind_embedding(safe_kind).to(hidden.dtype)
        positions = torch.arange(length, device=hidden.device).unsqueeze(0)
        return hidden + self.action_position_embedding(positions).to(hidden.dtype)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        memory, memory_mask, entity = self.encode_context(batch)
        action = self.embed_action_inputs(batch, entity)
        action_mask = batch["action_mask"].bool()
        decoded = self.action_decoder(
            tgt=action,
            memory=memory,
            tgt_mask=self._causal_mask(action.shape[1], action.device),
            tgt_key_padding_mask=~action_mask,
            memory_key_padding_mask=~memory_mask,
        )
        hidden = self.action_norm(decoded)
        static_logits = self.static_head(hidden)

        # Teacher-forced training supplies target_aux. Free-running generation
        # supplies routing_aux derived only from the already generated slot token.
        # Keeping these separate prevents target-role/group leakage at inference.
        routing_aux = batch["routing_aux"] if "routing_aux" in batch else batch["target_aux"]
        target_roles = routing_aux.clamp(0, self.num_roles - 1)
        pointer_query = self.pointer_query(hidden + self.pointer_role_embedding(target_roles))
        pointer_key = self.pointer_key(entity)
        pointer_logits = torch.einsum("bld,bed->ble", pointer_query, pointer_key) / math.sqrt(self.dim)
        role_allowed_types = self.role_type_mask[target_roles]
        entity_types = batch["entity_type_ids"].unsqueeze(1).expand(-1, hidden.shape[1], -1)
        allowed = role_allowed_types.gather(2, entity_types.clamp(0, role_allowed_types.shape[-1] - 1))
        pointer_valid = allowed & batch["entity_mask"].unsqueeze(1).bool()
        pointer_logits = pointer_logits.masked_fill(~pointer_valid, -1.0e4)

        target_groups = routing_aux.clamp(0, self.num_groups - 1)
        geometry_hidden = hidden + self.geometry_group_embedding(target_groups)
        geometry_logits = self.geometry_head(geometry_hidden)
        geometry_valid = self.group_code_mask[target_groups]
        geometry_logits = geometry_logits.masked_fill(~geometry_valid, -1.0e4)
        denominator = action_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled_action = (hidden * action_mask.unsqueeze(-1).to(hidden.dtype)).sum(dim=1) / denominator
        action_condition = self.action_condition_norm(pooled_action + memory[:, 0].to(pooled_action.dtype))
        outputs = {
            "hidden": hidden,
            "memory": memory,
            "entity_tokens": entity,
            "action_condition": action_condition,
            "static_logits": static_logits,
            "pointer_logits": pointer_logits,
            "pointer_valid": pointer_valid,
            "geometry_logits": geometry_logits,
            "pointer_role_count": self.num_roles,
            "geometry_group_count": self.num_groups,
        }
        if self.scalar_residual_expert is not None:
            outputs["scalar_residual"] = self.scalar_residual_expert(
                _scale_backbone_gradient(geometry_hidden, self.continuous_backbone_gradient_scale)
            )
        if self.effect_value_head is not None:
            effect, value = self.effect_value_head(
                _scale_backbone_gradient(action_condition, self.effect_backbone_gradient_scale)
            )
            outputs["effect_predictions"] = effect
            outputs["candidate_value"] = value
        if self.structured_refiner is not None and "refinement_target" in batch:
            flow_loss, flow_metrics = self.structured_refiner.flow_matching_loss(
                target=batch["refinement_target"],
                mask=batch["refinement_mask"],
                condition=_scale_backbone_gradient(
                    action_condition,
                    self.continuous_backbone_gradient_scale,
                ),
            )
            outputs["structured_flow_loss"] = flow_loss
            outputs.update(flow_metrics)
        return outputs


def build_cad_vla_model(cfg: dict[str, Any], vocab: CADVLAVocabulary) -> nn.Module:
    """Build either the legacy custom backbone or the Qwen foundation backbone."""

    backbone_type = str((cfg.get("backbone") or {}).get("type", "custom")).lower()
    if backbone_type in {"qwen", "qwen3"}:
        from cad_foundation.vla.qwen_model import QwenCADVLAModel

        return QwenCADVLAModel(cfg, vocab)
    if backbone_type not in {"custom", "native", "cad_vla"}:
        raise ValueError(f"Unsupported CAD-VLA backbone type: {backbone_type}")
    return CADVLAModel(cfg, vocab)


def _selected_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not mask.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[mask].float(), targets[mask].long())


def _decode_scalar_codes(
    codes: torch.Tensor,
    spec: GeometryGroupSpec,
    scale: torch.Tensor,
) -> torch.Tensor:
    normalized = 2.0 * codes.float() / max(spec.codebook_size - 1, 1) - 1.0
    effective_scale = scale.float().abs().clamp_min(1.0e-8)
    if spec.transform == "signed_asinh":
        return torch.sinh(normalized * 4.0) * effective_scale
    if spec.transform == "positive_log":
        return torch.expm1(((normalized + 1.0) * 0.5) * 8.0) * effective_scale
    if spec.transform == "angle":
        return normalized * math.pi
    if spec.transform == "linear":
        low = float(spec.minimum) if spec.minimum is not None else -effective_scale
        high = float(spec.maximum) if spec.maximum is not None else effective_scale
        if isinstance(low, float) and isinstance(high, float):
            return low + ((normalized + 1.0) * 0.5) * (high - low)
        return low + ((normalized + 1.0) * 0.5) * (high - low)
    raise ValueError(f"Cannot decode non-scalar geometry transform {spec.transform!r}")


def _scalar_residual_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    geometry_mask: torch.Tensor,
    vocab: CADVLAVocabulary | None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    zero = outputs["geometry_logits"].sum() * 0.0
    if "scalar_residual" not in outputs or vocab is None or "target_raw_valid" not in batch:
        return zero, {
            "scalar_residual_tokens": zero.detach(),
            "scalar_coarse_abs_sum": zero.detach(),
            "scalar_refined_abs_sum": zero.detach(),
        }
    predicted = outputs["scalar_residual"].float()
    total_loss = zero
    total_count = zero.detach()
    coarse_abs = zero.detach()
    refined_abs = zero.detach()
    for group_id, group_name in enumerate(vocab.id_to_geometry_group):
        spec = vocab.geometry_specs[group_name]
        if spec.transform == "identity_code":
            continue
        mask = (
            geometry_mask
            & batch["target_aux"].eq(group_id)
            & batch["target_raw_valid"].bool()
        )
        if not mask.any():
            continue
        codes = batch["target_value"][mask].long()
        raw_scale = batch["target_raw_scale"][mask]
        scale_valid = batch["target_raw_scale_valid"][mask]
        scale = torch.where(
            scale_valid,
            raw_scale,
            torch.full_like(raw_scale, float(spec.default_scale)),
        )
        coarse = _decode_scalar_codes(codes, spec, scale)
        lower = _decode_scalar_codes((codes - 1).clamp_min(0), spec, scale)
        upper = _decode_scalar_codes((codes + 1).clamp_max(spec.codebook_size - 1), spec, scale)
        width = (upper - lower).abs().mul(0.5).clamp_min(1.0e-8)
        target_raw = batch["target_raw_value"][mask].float()
        delta = target_raw - coarse
        if spec.transform == "angle":
            delta = torch.atan2(torch.sin(delta), torch.cos(delta))
        target_residual = (delta / width).clamp(-4.0, 4.0)
        selected_prediction = predicted[mask]
        count = mask.sum().float()
        total_loss = total_loss + F.smooth_l1_loss(
            selected_prediction,
            target_residual,
            reduction="sum",
        )
        refined = coarse + selected_prediction * width
        if spec.transform == "angle":
            coarse_error = torch.atan2(torch.sin(coarse - target_raw), torch.cos(coarse - target_raw)).abs()
            refined_error = torch.atan2(torch.sin(refined - target_raw), torch.cos(refined - target_raw)).abs()
        else:
            coarse_error = (coarse - target_raw).abs()
            refined_error = (refined - target_raw).abs()
        total_count = total_count + count.detach()
        coarse_abs = coarse_abs + coarse_error.sum().detach()
        refined_abs = refined_abs + refined_error.sum().detach()
    loss = total_loss / total_count.clamp_min(1.0)
    return loss, {
        "scalar_residual_tokens": total_count,
        "scalar_coarse_abs_sum": coarse_abs,
        "scalar_refined_abs_sum": refined_abs,
    }


def compute_cad_vla_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    static_weight: float = 1.0,
    pointer_weight: float = 1.0,
    geometry_weight: float = 1.0,
    pointer_hard_negative_weight: float = 0.0,
    pointer_hard_negative_margin: float = 0.2,
    scalar_residual_weight: float = 0.0,
    structured_flow_weight: float = 0.0,
    effect_weight: float = 0.0,
    candidate_value_weight: float = 0.0,
    vocab: CADVLAVocabulary | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    active = batch["action_mask"].bool()
    target_kind = batch["target_kind"]
    static_mask = active & (target_kind == int(TokenKind.STATIC))
    pointer_mask = active & (target_kind == int(TokenKind.POINTER))
    geometry_mask = active & (target_kind == int(TokenKind.GEOMETRY))
    pointer_valid_all = outputs.get(
        "pointer_valid",
        torch.ones_like(outputs["pointer_logits"], dtype=torch.bool),
    )
    static_loss = _selected_cross_entropy(outputs["static_logits"], batch["target_value"], static_mask)
    pointer_loss = _selected_cross_entropy(outputs["pointer_logits"], batch["target_value"], pointer_mask)
    geometry_loss = _selected_cross_entropy(outputs["geometry_logits"], batch["target_value"], geometry_mask)
    scalar_residual_loss, scalar_metrics = _scalar_residual_loss(outputs, batch, geometry_mask, vocab)
    structured_flow_loss = outputs.get("structured_flow_loss", outputs["geometry_logits"].sum() * 0.0)
    effect_loss = outputs["geometry_logits"].sum() * 0.0
    effect_metrics: dict[str, torch.Tensor] = {}
    if "effect_predictions" in outputs and "effect_target" in batch:
        effect_loss, effect_metrics = masked_effect_loss(
            outputs["effect_predictions"],
            batch["effect_target"],
            batch["effect_mask"],
        )
    candidate_value_loss = outputs["geometry_logits"].sum() * 0.0
    value_tokens = outputs["geometry_logits"].new_zeros(())
    if "candidate_value" in outputs and "candidate_score_valid" in batch:
        value_mask = batch["candidate_score_valid"].bool()
        if value_mask.any():
            candidate_value_loss = F.smooth_l1_loss(
                outputs["candidate_value"][value_mask].float(),
                batch["candidate_score_target"][value_mask].float(),
            )
            value_tokens = value_mask.sum().detach().float()
    pointer_hard_negative = outputs["pointer_logits"].sum() * 0.0
    if pointer_mask.any() and pointer_hard_negative_weight > 0.0:
        selected_logits = outputs["pointer_logits"][pointer_mask].float()
        selected_valid = pointer_valid_all[pointer_mask].bool()
        selected_targets = batch["target_value"][pointer_mask].long()
        target_scores = selected_logits.gather(1, selected_targets.unsqueeze(1)).squeeze(1)
        negative_valid = selected_valid.clone()
        if "entity_parent_ids" in batch:
            candidate_parents = batch["entity_parent_ids"].unsqueeze(1).expand(
                -1, batch["target_kind"].shape[1], -1
            )[pointer_mask]
            target_parents = candidate_parents.gather(1, selected_targets.unsqueeze(1))
            same_parent = candidate_parents.eq(target_parents) & target_parents.ge(0)
            same_parent.scatter_(1, selected_targets.unsqueeze(1), False)
            has_same_parent_negative = (same_parent & selected_valid).any(dim=1, keepdim=True)
            negative_valid = torch.where(has_same_parent_negative, selected_valid & same_parent, selected_valid)
        negative_valid.scatter_(1, selected_targets.unsqueeze(1), False)
        has_negative = negative_valid.any(dim=1)
        if has_negative.any():
            hardest_negative = selected_logits.masked_fill(~negative_valid, -torch.inf).max(dim=1).values
            pointer_hard_negative = F.relu(
                float(pointer_hard_negative_margin) + hardest_negative[has_negative] - target_scores[has_negative]
            ).mean()
    total = (
        static_weight * static_loss
        + pointer_weight * pointer_loss
        + geometry_weight * geometry_loss
        + pointer_hard_negative_weight * pointer_hard_negative
        + scalar_residual_weight * scalar_residual_loss
        + structured_flow_weight * structured_flow_loss
        + effect_weight * effect_loss
        + candidate_value_weight * candidate_value_loss
    )

    def accuracy(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not mask.any():
            return logits.new_zeros(())
        return (logits[mask].argmax(dim=-1) == targets[mask]).float().mean()

    def correct_count(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not mask.any():
            return logits.new_zeros(())
        return (logits[mask].argmax(dim=-1) == targets[mask]).float().sum()

    metrics = {
        "loss_total": total.detach(),
        "loss_static": static_loss.detach(),
        "loss_pointer": pointer_loss.detach(),
        "loss_pointer_hard_negative": pointer_hard_negative.detach(),
        "loss_geometry": geometry_loss.detach(),
        "loss_scalar_residual": scalar_residual_loss.detach(),
        "loss_structured_flow": structured_flow_loss.detach(),
        "loss_effect": effect_loss.detach(),
        "loss_candidate_value": candidate_value_loss.detach(),
        "acc_static": accuracy(outputs["static_logits"], batch["target_value"], static_mask).detach(),
        "acc_pointer": accuracy(outputs["pointer_logits"], batch["target_value"], pointer_mask).detach(),
        "acc_geometry": accuracy(outputs["geometry_logits"], batch["target_value"], geometry_mask).detach(),
        "correct_static": correct_count(outputs["static_logits"], batch["target_value"], static_mask).detach(),
        "correct_pointer": correct_count(outputs["pointer_logits"], batch["target_value"], pointer_mask).detach(),
        "correct_geometry": correct_count(outputs["geometry_logits"], batch["target_value"], geometry_mask).detach(),
        "tokens_static": static_mask.sum().detach().float(),
        "tokens_pointer": pointer_mask.sum().detach().float(),
        "tokens_geometry": geometry_mask.sum().detach().float(),
        "memory_norm": outputs["memory"].detach().float().norm(dim=-1).mean(),
        "candidate_value_tokens": value_tokens,
    }
    metrics.update(scalar_metrics)
    metrics.update({key: value.detach() for key, value in effect_metrics.items()})
    for key in ("flow_velocity_rms", "flow_target_rms", "flow_values"):
        if key in outputs:
            metrics[key] = outputs[key].detach()
    if vocab is not None:
        static_predictions = outputs["static_logits"].argmax(dim=-1)
        action_ids = [
            token_id for token, token_id in vocab.static_to_id.items()
            if token.startswith("<ACTION:")
        ]
        operation_ids = [
            token_id for token, token_id in vocab.static_to_id.items()
            if token.startswith("<ENUM:OPERATION=")
        ]
        structure_count_ids = [
            token_id for token, token_id in vocab.static_to_id.items()
            if token.startswith("<COUNT:")
        ]
        action_position_mask = static_mask & torch.zeros_like(static_mask)
        operation_position_mask = static_mask & torch.zeros_like(static_mask)
        structure_count_position_mask = static_mask & torch.zeros_like(static_mask)
        for token_id in action_ids:
            action_position_mask |= static_mask & batch["target_value"].eq(token_id)
        for token_id in operation_ids:
            operation_position_mask |= static_mask & batch["target_value"].eq(token_id)
        for token_id in structure_count_ids:
            structure_count_position_mask |= static_mask & batch["target_value"].eq(token_id)
        metrics["static_action_tokens"] = action_position_mask.sum().detach().float()
        metrics["static_action_correct"] = (
            static_predictions[action_position_mask].eq(batch["target_value"][action_position_mask]).float().sum().detach()
            if action_position_mask.any()
            else outputs["static_logits"].new_zeros(())
        )
        metrics["static_operation_tokens"] = operation_position_mask.sum().detach().float()
        metrics["static_operation_correct"] = (
            static_predictions[operation_position_mask].eq(batch["target_value"][operation_position_mask]).float().sum().detach()
            if operation_position_mask.any()
            else outputs["static_logits"].new_zeros(())
        )
        metrics["static_structure_count_tokens"] = structure_count_position_mask.sum().detach().float()
        metrics["static_structure_count_correct"] = (
            static_predictions[structure_count_position_mask]
            .eq(batch["target_value"][structure_count_position_mask])
            .float()
            .sum()
            .detach()
            if structure_count_position_mask.any()
            else outputs["static_logits"].new_zeros(())
        )
        for token_id in operation_ids:
            class_mask = operation_position_mask & batch["target_value"].eq(token_id)
            metrics[f"operation_class_{token_id}_tokens"] = class_mask.sum().detach().float()
            metrics[f"operation_class_{token_id}_correct"] = (
                static_predictions[class_mask].eq(token_id).float().sum().detach()
                if class_mask.any()
                else outputs["static_logits"].new_zeros(())
            )
            metrics[f"operation_class_{token_id}_predicted"] = (
                static_predictions[operation_position_mask].eq(token_id).float().sum().detach()
                if operation_position_mask.any()
                else outputs["static_logits"].new_zeros(())
            )

    if pointer_mask.any():
        logits = outputs["pointer_logits"][pointer_mask].float()
        valid = pointer_valid_all[pointer_mask].bool()
        targets = batch["target_value"][pointer_mask].long()
        target_scores = logits.gather(1, targets.unsqueeze(1))
        ranks = ((logits > target_scores) & valid).sum(dim=1).float() + 1.0
        candidate_counts = valid.sum(dim=1).float()
        top_k = min(3, logits.shape[-1])
        top3 = logits.topk(top_k, dim=-1).indices.eq(targets.unsqueeze(1)).any(dim=1).float()
        indices = torch.arange(logits.shape[-1], device=logits.device).unsqueeze(0)
        first = torch.where(valid, indices, logits.shape[-1]).min(dim=1).values
        last = torch.where(valid, indices, -1).max(dim=1).values
        metrics.update({
            "pointer_top3_correct": top3.sum().detach(),
            "pointer_mrr_sum": ranks.reciprocal().sum().detach(),
            "pointer_candidate_sum": candidate_counts.sum().detach(),
            "pointer_first_correct": targets.eq(first).float().sum().detach(),
            "pointer_last_correct": targets.eq(last).float().sum().detach(),
            "pointer_candidates_1": candidate_counts.eq(1).float().sum().detach(),
            "pointer_candidates_2": candidate_counts.eq(2).float().sum().detach(),
            "pointer_candidates_3_4": ((candidate_counts >= 3) & (candidate_counts <= 4)).float().sum().detach(),
            "pointer_candidates_5_8": ((candidate_counts >= 5) & (candidate_counts <= 8)).float().sum().detach(),
            "pointer_candidates_9_plus": candidate_counts.ge(9).float().sum().detach(),
        })
        role_ids = batch["target_aux"][pointer_mask].long()
        predictions = logits.argmax(dim=-1)
        for role_id in range(int(outputs.get("pointer_role_count", 0))):
            role_mask = role_ids == role_id
            metrics[f"pointer_role_{role_id}_tokens"] = role_mask.sum().detach().float()
            metrics[f"pointer_role_{role_id}_correct"] = (
                predictions[role_mask].eq(targets[role_mask]).float().sum().detach()
                if role_mask.any()
                else logits.new_zeros(())
            )
            metrics[f"pointer_role_{role_id}_mrr_sum"] = (
                ranks[role_mask].reciprocal().sum().detach() if role_mask.any() else logits.new_zeros(())
            )
            metrics[f"pointer_role_{role_id}_candidate_sum"] = (
                candidate_counts[role_mask].sum().detach() if role_mask.any() else logits.new_zeros(())
            )
    else:
        zero = outputs["pointer_logits"].new_zeros(())
        for key in (
            "pointer_top3_correct", "pointer_mrr_sum", "pointer_candidate_sum",
            "pointer_first_correct", "pointer_last_correct", "pointer_candidates_1",
            "pointer_candidates_2", "pointer_candidates_3_4", "pointer_candidates_5_8",
            "pointer_candidates_9_plus",
        ):
            metrics[key] = zero
        for role_id in range(int(outputs.get("pointer_role_count", 0))):
            metrics[f"pointer_role_{role_id}_tokens"] = zero
            metrics[f"pointer_role_{role_id}_correct"] = zero
            metrics[f"pointer_role_{role_id}_mrr_sum"] = zero
            metrics[f"pointer_role_{role_id}_candidate_sum"] = zero

    geometry_predictions = outputs["geometry_logits"].argmax(dim=-1)
    geometry_group_ids = batch["target_aux"]
    for group_id in range(int(outputs.get("geometry_group_count", 0))):
        group_mask = geometry_mask & geometry_group_ids.eq(group_id)
        count = group_mask.sum().detach().float()
        metrics[f"geometry_group_{group_id}_tokens"] = count
        metrics[f"geometry_group_{group_id}_correct"] = (
            geometry_predictions[group_mask].eq(batch["target_value"][group_mask]).float().sum().detach()
            if group_mask.any()
            else outputs["geometry_logits"].new_zeros(())
        )
        metrics[f"geometry_group_{group_id}_code_abs_sum"] = (
            (geometry_predictions[group_mask] - batch["target_value"][group_mask]).abs().float().sum().detach()
            if group_mask.any()
            else outputs["geometry_logits"].new_zeros(())
        )
        decoded_count = outputs["geometry_logits"].new_zeros(())
        decoded_abs_sum = outputs["geometry_logits"].new_zeros(())
        if vocab is not None and group_id < len(vocab.id_to_geometry_group):
            group_name = vocab.id_to_geometry_group[group_id]
            spec = vocab.geometry_specs[group_name]
            raw_mask = group_mask & batch.get("target_raw_valid", torch.zeros_like(group_mask)).bool()
            if spec.transform != "identity_code" and raw_mask.any():
                raw_scale = batch["target_raw_scale"][raw_mask]
                scale_valid = batch["target_raw_scale_valid"][raw_mask]
                scale = torch.where(
                    scale_valid,
                    raw_scale,
                    torch.full_like(raw_scale, float(spec.default_scale)),
                )
                decoded = _decode_scalar_codes(geometry_predictions[raw_mask], spec, scale)
                target_raw = batch["target_raw_value"][raw_mask].float()
                if spec.transform == "angle":
                    error = torch.atan2(torch.sin(decoded - target_raw), torch.cos(decoded - target_raw)).abs()
                else:
                    error = (decoded - target_raw).abs()
                decoded_count = raw_mask.sum().detach().float()
                decoded_abs_sum = error.sum().detach()
        metrics[f"geometry_group_{group_id}_decoded_count"] = decoded_count
        metrics[f"geometry_group_{group_id}_decoded_abs_sum"] = decoded_abs_sum
    return total, metrics
