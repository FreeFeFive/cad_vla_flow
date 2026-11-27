"""Query-based inverse-dynamics mapper with latent geometry priors."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class CountClassificationHead(nn.Module):
    def __init__(self, hidden_dim: int, count_keys: list[str], num_bins: int) -> None:
        super().__init__()
        self.count_keys = count_keys
        self.num_bins = num_bins
        self.heads = nn.ModuleDict({key: nn.Linear(hidden_dim, num_bins) for key in count_keys})

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        return {key: head(hidden) for key, head in self.heads.items()}


class ResidualParameterHead(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


class LatentGeometryPriorHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        count_keys: list[str],
        count_bins: int,
        contour_points: int = 0,
    ) -> None:
        super().__init__()
        self.bbox_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        self.count_head = CountClassificationHead(hidden_dim, count_keys, count_bins)
        self.contour_points = contour_points
        self.contour_head = (
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, contour_points * 2),
            )
            if contour_points > 0
            else None
        )

    def forward(self, bbox_hidden: torch.Tensor, count_hidden: torch.Tensor, contour_hidden: torch.Tensor) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        raw_bbox = self.bbox_head(bbox_hidden)
        mins = torch.minimum(raw_bbox[..., :2], raw_bbox[..., 2:])
        maxs = torch.maximum(raw_bbox[..., :2], raw_bbox[..., 2:])
        outputs: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "profile_bbox_prior_local": torch.cat([mins, maxs], dim=-1),
            "count_logits": self.count_head(count_hidden),
        }
        if self.contour_head is not None:
            outputs["contour_points_prior"] = self.contour_head(contour_hidden).reshape(
                contour_hidden.shape[0],
                self.contour_points,
                2,
            )
        return outputs


class SketchBasisConstraintLoss(nn.Module):
    """Geometric regularizer for predicted normal/u/v sketch basis vectors."""

    def forward(self, basis: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if basis.shape[-1] != 9:
            raise ValueError(f"Expected [..., 9] basis tensor, got {tuple(basis.shape)}")
        n = basis[..., 0:3]
        u = basis[..., 3:6]
        v = basis[..., 6:9]
        losses = torch.stack(
            [
                (n.norm(dim=-1) - 1.0).pow(2),
                (u.norm(dim=-1) - 1.0).pow(2),
                (v.norm(dim=-1) - 1.0).pow(2),
                (u * v).sum(dim=-1).pow(2),
                (u * n).sum(dim=-1).pow(2),
                (v * n).sum(dim=-1).pow(2),
                (v - torch.cross(n, u, dim=-1)).pow(2).mean(dim=-1),
            ],
            dim=-1,
        ).mean(dim=-1)
        if mask is not None:
            valid = mask.float()
            return (losses * valid).sum() / valid.sum().clamp(min=1.0)
        return losses.mean()


class PriorConditionedMapper(nn.Module):
    """Predict structured CAD action IR fields from token-level transition latents."""

    def __init__(
        self,
        head_dims: dict[str, int],
        count_keys: list[str],
        count_bins: int,
        latent_dim: int = 768,
        hidden_dim: int = 768,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        theta_dim: int = 5,
        geometry_dim: int = 0,
        profile_curve_slots: int = 32,
        profile_curve_param_dim: int = 10,
        profile_curve_local_param_dim: int = 7,
        profile_curve_type_dim: int = 0,
        profile_curve_outer_dim: int = 0,
        contour_points: int = 0,
        residual_scale: float = 1.0,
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
        self.residual_scale = residual_scale

        self.input_proj = nn.Linear(latent_dim, hidden_dim)
        self.source_embed = nn.Embedding(5, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.memory_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        query_count = 4 + profile_curve_slots
        self.queries = nn.Parameter(torch.randn(query_count, hidden_dim) * 0.02)
        self.query_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.query_norm = nn.LayerNorm(hidden_dim)

        self.class_heads = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, num_classes) for name, num_classes in head_dims.items()}
        )
        self.theta_head = ResidualParameterHead(hidden_dim, theta_dim)
        self.geometry_head = nn.Linear(hidden_dim, geometry_dim) if geometry_dim > 0 else None
        self.bbox_residual_head = ResidualParameterHead(hidden_dim, 4)
        self.prior_head = LatentGeometryPriorHead(
            hidden_dim=hidden_dim,
            count_keys=count_keys,
            count_bins=count_bins,
            contour_points=contour_points,
        )

        self.profile_curve_param_head = (
            ResidualParameterHead(hidden_dim, profile_curve_slots * profile_curve_param_dim)
            if profile_curve_slots * profile_curve_param_dim > 0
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

    def build_memory(self, current: torch.Tensor, next_tokens: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        sources = [
            current,
            next_tokens,
            goal,
            next_tokens - current,
            goal - current,
        ]
        encoded = []
        for source_idx, tokens in enumerate(sources):
            projected = self.input_proj(tokens)
            source_ids = torch.full(
                (tokens.shape[0], tokens.shape[1]),
                source_idx,
                dtype=torch.long,
                device=tokens.device,
            )
            encoded.append(projected + self.source_embed(source_ids))
        return torch.cat(encoded, dim=1)

    @staticmethod
    def ordered_bbox(raw_bbox: torch.Tensor) -> torch.Tensor:
        mins = torch.minimum(raw_bbox[..., :2], raw_bbox[..., 2:])
        maxs = torch.maximum(raw_bbox[..., :2], raw_bbox[..., 2:])
        return torch.cat([mins, maxs], dim=-1)

    def curve_local_from_bbox(self, raw: torch.Tensor, residual: torch.Tensor, bbox: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

    def forward(
        self,
        current: torch.Tensor,
        next_tokens: torch.Tensor,
        goal: torch.Tensor,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        if current.ndim != 3:
            raise ValueError(f"Expected [batch, tokens, dim], got {tuple(current.shape)}")
        memory = self.memory_encoder(self.build_memory(current, next_tokens, goal))
        queries = self.queries.unsqueeze(0).expand(current.shape[0], -1, -1)
        query_hidden, _ = self.query_attention(queries, memory, memory, need_weights=False)
        query_hidden = self.query_norm(query_hidden + queries)

        action_hidden = query_hidden[:, 0]
        bbox_hidden = query_hidden[:, 1]
        count_hidden = query_hidden[:, 2]
        contour_hidden = query_hidden[:, 3]
        curve_hidden = query_hidden[:, 4 : 4 + self.profile_curve_slots]

        prior_outputs = self.prior_head(bbox_hidden, count_hidden, contour_hidden)
        bbox_prior = prior_outputs["profile_bbox_prior_local"]
        if not isinstance(bbox_prior, torch.Tensor):
            raise TypeError("profile_bbox_prior_local must be a tensor")
        bbox_residual = self.bbox_residual_head(bbox_hidden)
        bbox_final = self.ordered_bbox(bbox_prior + self.residual_scale * torch.tanh(bbox_residual))

        outputs: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "class_logits": {name: head(action_hidden) for name, head in self.class_heads.items()},
            "theta": self.theta_head(action_hidden),
            "profile_bbox_prior_local": bbox_prior,
            "profile_bbox_residual_local": bbox_residual,
            "profile_bbox_final_local": bbox_final,
            "count_logits": prior_outputs["count_logits"],
        }
        if "contour_points_prior" in prior_outputs:
            outputs["contour_points_prior"] = prior_outputs["contour_points_prior"]
        if self.geometry_head is not None:
            outputs["geometry"] = self.geometry_head(action_hidden)
        if self.profile_curve_param_head is not None:
            outputs["profile_curve_params"] = self.profile_curve_param_head(action_hidden).reshape(
                action_hidden.shape[0],
                self.profile_curve_slots,
                self.profile_curve_param_dim,
            )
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
