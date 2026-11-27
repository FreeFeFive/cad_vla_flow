"""Process-structured inverse-dynamics mapper for CAD action IR prediction."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from cad_foundation.models.prior_mapper import CountClassificationHead, ResidualParameterHead


class QueryDecoderBlock(nn.Module):
    """Small Transformer decoder block for staged process queries."""

    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        hidden = queries + self.dropout(self.self_attn(queries, queries, queries, need_weights=False)[0])
        hidden = self.self_norm(hidden)
        hidden = hidden + self.dropout(self.cross_attn(hidden, memory, memory, need_weights=False)[0])
        hidden = self.cross_norm(hidden)
        hidden = hidden + self.dropout(self.ffn(hidden))
        return self.ffn_norm(hidden)


class QueryDecoder(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, dropout: float, num_layers: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [QueryDecoderBlock(hidden_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        hidden = queries
        for block in self.blocks:
            hidden = block(hidden, memory)
        return hidden


class ProcessPriorMapper(nn.Module):
    """Structured mapper that decodes CAD process stages from grouped latent memories."""

    def __init__(
        self,
        head_dims: dict[str, int],
        count_keys: list[str],
        count_bins: int,
        latent_dim: int = 768,
        hidden_dim: int = 768,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
        memory_adapter_layers: int = 1,
        process_decoder_layers: int = 4,
        curve_decoder_layers: int = 2,
        theta_dim: int = 5,
        geometry_dim: int = 0,
        profile_curve_slots: int = 32,
        profile_curve_param_dim: int = 10,
        profile_curve_local_param_dim: int = 7,
        profile_curve_type_dim: int = 0,
        profile_curve_outer_dim: int = 0,
        loop_id_bins: int = 8,
        residual_scale: float = 1.0,
        max_state_tokens: int = 64,
        max_loops: int = 8,
        metadata_dim: int = 0,
        bbox_parameterization: str = "corners",
    ) -> None:
        super().__init__()
        self.head_dims = head_dims
        self.count_keys = count_keys
        self.count_bins = count_bins
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.theta_dim = theta_dim
        self.geometry_dim = geometry_dim
        self.profile_curve_slots = profile_curve_slots
        self.profile_curve_param_dim = profile_curve_param_dim
        self.profile_curve_local_param_dim = profile_curve_local_param_dim
        self.profile_curve_type_dim = profile_curve_type_dim
        self.profile_curve_outer_dim = profile_curve_outer_dim
        self.loop_id_bins = loop_id_bins
        self.residual_scale = residual_scale
        self.max_loops = max_loops
        self.metadata_dim = max(0, int(metadata_dim))
        self.bbox_parameterization = str(bbox_parameterization)

        self.input_proj = nn.Linear(latent_dim, hidden_dim)
        self.source_embed = nn.Embedding(5, hidden_dim)
        self.token_index_embed = nn.Embedding(max_state_tokens, hidden_dim)
        self.context_type_embed = nn.Embedding(4, hidden_dim)
        if memory_adapter_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=ffn_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.memory_adapter = nn.TransformerEncoder(encoder_layer, num_layers=memory_adapter_layers)
        else:
            self.memory_adapter = None
        self.metadata_proj = (
            nn.Sequential(
                nn.LayerNorm(self.metadata_dim * 2),
                nn.Linear(self.metadata_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if self.metadata_dim > 0
            else None
        )

        self.anchor_query = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.plane_query = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.profile_range_query = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.action_plan_query = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.count_query = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.exec_query = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.loop_queries = nn.Parameter(torch.randn(max_loops, hidden_dim) * 0.02)
        self.curve_queries = nn.Parameter(torch.randn(profile_curve_slots, hidden_dim) * 0.02)
        self.curve_index_embed = nn.Embedding(profile_curve_slots, hidden_dim)

        self.stage1_decoder = QueryDecoder(hidden_dim, num_heads, ffn_dim, dropout, process_decoder_layers)
        self.stage2_decoder = QueryDecoder(hidden_dim, num_heads, ffn_dim, dropout, process_decoder_layers)
        self.loop_decoder = QueryDecoder(hidden_dim, num_heads, ffn_dim, dropout, max(1, curve_decoder_layers))
        self.curve_decoder = QueryDecoder(hidden_dim, num_heads, ffn_dim, dropout, max(1, curve_decoder_layers))

        self.class_heads = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, num_classes) for name, num_classes in head_dims.items()}
        )
        self.theta_head = ResidualParameterHead(hidden_dim, theta_dim)
        self.geometry_head = (
            nn.Sequential(
                nn.LayerNorm(hidden_dim * 3),
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, geometry_dim),
            )
            if geometry_dim > 0
            else None
        )
        self.bbox_prior_head = ResidualParameterHead(hidden_dim, 4)
        self.bbox_residual_head = ResidualParameterHead(hidden_dim, 4)
        self.count_head = CountClassificationHead(hidden_dim, count_keys, count_bins)
        self.profile_curve_param_head = (
            nn.Linear(hidden_dim, profile_curve_param_dim)
            if profile_curve_param_dim > 0
            else None
        )
        self.profile_curve_local_param_raw_head = (
            nn.Linear(hidden_dim, profile_curve_local_param_dim)
            if profile_curve_local_param_dim > 0
            else None
        )
        self.profile_curve_local_param_residual_head = (
            nn.Linear(hidden_dim, profile_curve_local_param_dim)
            if profile_curve_local_param_dim > 0
            else None
        )
        self.profile_curve_type_head = (
            nn.Linear(hidden_dim, profile_curve_type_dim) if profile_curve_type_dim > 0 else None
        )
        self.profile_curve_outer_head = (
            nn.Linear(hidden_dim, profile_curve_outer_dim) if profile_curve_outer_dim > 0 else None
        )
        self.curve_valid_head = nn.Linear(hidden_dim, 1)
        self.curve_loop_id_head = nn.Linear(hidden_dim, loop_id_bins)

    def add_source_embedding(self, tokens: torch.Tensor, source_idx: int) -> torch.Tensor:
        projected = self.input_proj(tokens)
        positions = torch.arange(tokens.shape[1], device=tokens.device).clamp(
            max=self.token_index_embed.num_embeddings - 1,
        )
        source_ids = torch.full(
            (tokens.shape[0], tokens.shape[1]),
            source_idx,
            dtype=torch.long,
            device=tokens.device,
        )
        return projected + self.source_embed(source_ids) + self.token_index_embed(positions).unsqueeze(0)

    def adapt_memory(self, memory: torch.Tensor) -> torch.Tensor:
        if self.memory_adapter is None:
            return memory
        return self.memory_adapter(memory)

    def build_grouped_memory(
        self,
        current: torch.Tensor,
        next_tokens: torch.Tensor,
        goal: torch.Tensor,
        transition_delta_override: torch.Tensor | None = None,
        goal_delta_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        transition_delta = next_tokens - current if transition_delta_override is None else transition_delta_override
        goal_delta = goal - current if goal_delta_override is None else goal_delta_override
        state = self.add_source_embedding(current, 0)
        transition = torch.cat(
            [
                self.add_source_embedding(current, 0),
                self.add_source_embedding(next_tokens, 1),
                self.add_source_embedding(transition_delta, 3),
            ],
            dim=1,
        )
        goal_memory = torch.cat(
            [
                self.add_source_embedding(current, 0),
                self.add_source_embedding(goal, 2),
                self.add_source_embedding(goal_delta, 4),
            ],
            dim=1,
        )
        return self.adapt_memory(state), self.adapt_memory(transition), self.adapt_memory(goal_memory)

    @staticmethod
    def ordered_bbox(raw_bbox: torch.Tensor) -> torch.Tensor:
        mins = torch.minimum(raw_bbox[..., :2], raw_bbox[..., 2:])
        maxs = torch.maximum(raw_bbox[..., :2], raw_bbox[..., 2:])
        return torch.cat([mins, maxs], dim=-1)

    @staticmethod
    def center_size_to_corners(center_size: torch.Tensor) -> torch.Tensor:
        center = center_size[..., :2]
        size = center_size[..., 2:].clamp(min=1.0e-4)
        half = 0.5 * size
        return torch.cat([center - half, center + half], dim=-1)

    @staticmethod
    def corners_to_center_size(corners: torch.Tensor) -> torch.Tensor:
        mins = corners[..., :2]
        maxs = corners[..., 2:]
        center = 0.5 * (mins + maxs)
        size = (maxs - mins).clamp(min=1.0e-4)
        return torch.cat([center, size], dim=-1)

    @staticmethod
    def raw_to_center_size(raw_bbox: torch.Tensor) -> torch.Tensor:
        center = raw_bbox[..., :2]
        size = F.softplus(raw_bbox[..., 2:]) + 1.0e-4
        return torch.cat([center, size], dim=-1)

    def decode_bbox(
        self,
        profile_range_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bbox_prior_raw = self.bbox_prior_head(profile_range_hidden)
        bbox_residual = self.bbox_residual_head(profile_range_hidden)
        if self.bbox_parameterization == "center_size":
            center_size_prior = self.raw_to_center_size(bbox_prior_raw)
            residual = torch.tanh(bbox_residual)
            final_center = center_size_prior[..., :2] + self.residual_scale * residual[..., :2]
            final_size = center_size_prior[..., 2:] * torch.exp(self.residual_scale * residual[..., 2:])
            center_size_final = torch.cat([final_center, final_size.clamp(min=1.0e-4)], dim=-1)
            bbox_prior = self.center_size_to_corners(center_size_prior)
            bbox_final = self.center_size_to_corners(center_size_final)
            bbox_residual_corners = bbox_final - bbox_prior
            return (
                bbox_prior,
                bbox_residual_corners,
                bbox_final,
                center_size_prior,
                bbox_residual,
                center_size_final,
            )

        bbox_prior = self.ordered_bbox(bbox_prior_raw)
        bbox_final = self.ordered_bbox(bbox_prior + self.residual_scale * torch.tanh(bbox_residual))
        center_size_prior = self.corners_to_center_size(bbox_prior)
        center_size_final = self.corners_to_center_size(bbox_final)
        return bbox_prior, bbox_residual, bbox_final, center_size_prior, bbox_residual, center_size_final

    def curve_local_from_bbox(
        self,
        raw: torch.Tensor,
        residual: torch.Tensor,
        bbox: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mins = bbox[:, None, 0:2]
        maxs = bbox[:, None, 2:4]
        span = (maxs - mins).clamp(min=1.0e-4)
        sigmoid = torch.sigmoid(raw[..., :6]).reshape(raw.shape[0], raw.shape[1], 3, 2)
        point_prior = mins[:, :, None, :] + sigmoid * span[:, :, None, :]
        radius_prior = F.softplus(raw[..., 6:7])
        prior = torch.cat(
            [
                point_prior[:, :, 0, :],
                point_prior[:, :, 1, :],
                point_prior[:, :, 2, :],
                radius_prior,
            ],
            dim=-1,
        )
        final = prior + self.residual_scale * torch.tanh(residual)
        final = torch.cat([final[..., :6], F.softplus(final[..., 6:7])], dim=-1)
        return prior, residual, final

    def expand_queries(self, query: torch.Tensor, batch_size: int) -> torch.Tensor:
        return query.unsqueeze(0).expand(batch_size, -1, -1)

    def add_context_type(self, hidden: torch.Tensor, context_type: int) -> torch.Tensor:
        type_ids = torch.full(
            hidden.shape[:2],
            context_type,
            dtype=torch.long,
            device=hidden.device,
        )
        return hidden + self.context_type_embed(type_ids)

    def metadata_token(
        self,
        batch_size: int,
        device: torch.device,
        metadata: torch.Tensor | None,
        metadata_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.metadata_proj is None:
            return None
        if metadata is None:
            metadata = torch.zeros(batch_size, self.metadata_dim, dtype=torch.float32, device=device)
        else:
            metadata = metadata.to(device=device, dtype=torch.float32)
        if metadata_mask is None:
            metadata_mask = torch.zeros(batch_size, self.metadata_dim, dtype=torch.float32, device=device)
        else:
            metadata_mask = metadata_mask.to(device=device, dtype=torch.float32)
        if metadata.shape[-1] != self.metadata_dim:
            raise ValueError(f"Expected metadata dim {self.metadata_dim}, got {tuple(metadata.shape)}")
        token_input = torch.cat([metadata * metadata_mask, metadata_mask], dim=-1)
        return self.add_context_type(self.metadata_proj(token_input).unsqueeze(1), 1)

    def forward(
        self,
        current: torch.Tensor,
        next_tokens: torch.Tensor,
        goal: torch.Tensor,
        metadata: torch.Tensor | None = None,
        metadata_mask: torch.Tensor | None = None,
        transition_delta_override: torch.Tensor | None = None,
        goal_delta_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        if current.ndim != 3:
            raise ValueError(f"Expected [batch, tokens, dim], got {tuple(current.shape)}")
        batch_size = current.shape[0]
        state_memory, transition_memory, goal_memory = self.build_grouped_memory(
            current,
            next_tokens,
            goal,
            transition_delta_override=transition_delta_override,
            goal_delta_override=goal_delta_override,
        )

        stage1_queries = self.expand_queries(
            torch.cat([self.anchor_query, self.plane_query, self.profile_range_query], dim=0),
            batch_size,
        )
        stage1_hidden = self.stage1_decoder(stage1_queries, transition_memory)
        anchor_hidden = stage1_hidden[:, 0]
        plane_hidden = stage1_hidden[:, 1]
        profile_range_hidden = stage1_hidden[:, 2]

        stage1_context = self.add_context_type(stage1_hidden, 0)
        stage2_memory_parts = [state_memory, transition_memory, goal_memory, stage1_context]
        metadata_context = self.metadata_token(batch_size, current.device, metadata, metadata_mask)
        if metadata_context is not None:
            stage2_memory_parts.append(metadata_context)
        stage2_memory = torch.cat(stage2_memory_parts, dim=1)
        stage2_queries = self.expand_queries(
            torch.cat([self.action_plan_query, self.count_query, self.exec_query], dim=0),
            batch_size,
        )
        stage2_hidden = self.stage2_decoder(stage2_queries, stage2_memory)
        action_plan_hidden = stage2_hidden[:, 0]
        count_hidden = stage2_hidden[:, 1]
        exec_hidden = stage2_hidden[:, 2]

        (
            bbox_prior,
            bbox_residual,
            bbox_final,
            bbox_center_size_prior,
            bbox_center_size_residual,
            bbox_center_size_final,
        ) = self.decode_bbox(profile_range_hidden)

        stage2_context = self.add_context_type(stage2_hidden, 1)
        loop_memory = torch.cat([transition_memory, stage1_context, stage2_context], dim=1)
        loop_hidden = self.loop_decoder(self.expand_queries(self.loop_queries, batch_size), loop_memory)

        curve_positions = torch.arange(self.profile_curve_slots, device=current.device)
        curve_queries = self.expand_queries(
            self.curve_queries + self.curve_index_embed(curve_positions),
            batch_size,
        )
        curve_context = torch.cat(
            [
                transition_memory,
                self.add_context_type(stage1_hidden[:, 1:3], 2),
                self.add_context_type(stage2_hidden[:, 1:2], 2),
                self.add_context_type(loop_hidden, 3),
            ],
            dim=1,
        )
        curve_hidden = self.curve_decoder(curve_queries, curve_context)

        outputs: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "class_logits": {name: head(action_plan_hidden) for name, head in self.class_heads.items()},
            "theta": self.theta_head(exec_hidden),
            "profile_bbox_prior_local": bbox_prior,
            "profile_bbox_residual_local": bbox_residual,
            "profile_bbox_final_local": bbox_final,
            "profile_bbox_center_size_prior_local": bbox_center_size_prior,
            "profile_bbox_center_size_residual_local": bbox_center_size_residual,
            "profile_bbox_center_size_final_local": bbox_center_size_final,
            "count_logits": self.count_head(count_hidden),
            "curve_valid_logits": self.curve_valid_head(curve_hidden).squeeze(-1),
            "curve_loop_id_logits": self.curve_loop_id_head(curve_hidden),
        }
        if self.geometry_head is not None:
            outputs["geometry"] = self.geometry_head(torch.cat([plane_hidden, profile_range_hidden, count_hidden], dim=-1))
        if self.profile_curve_param_head is not None:
            outputs["profile_curve_params"] = self.profile_curve_param_head(curve_hidden)
        if self.profile_curve_local_param_raw_head is not None and self.profile_curve_local_param_residual_head is not None:
            raw = self.profile_curve_local_param_raw_head(curve_hidden)
            residual = self.profile_curve_local_param_residual_head(curve_hidden)
            prior, curve_residual, final = self.curve_local_from_bbox(raw, residual, bbox_final)
            outputs["profile_curve_params_local_prior"] = prior
            outputs["profile_curve_params_local_residual"] = curve_residual
            outputs["profile_curve_params_local"] = final
        if self.profile_curve_type_head is not None:
            outputs["profile_curve_type_logits"] = self.profile_curve_type_head(curve_hidden)
        if self.profile_curve_outer_head is not None:
            outputs["profile_curve_outer_logits"] = self.profile_curve_outer_head(curve_hidden)
        return outputs
