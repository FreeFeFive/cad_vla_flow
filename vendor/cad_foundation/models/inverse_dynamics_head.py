"""MLP inverse-dynamics head for structured CAD action prediction."""

from __future__ import annotations

import torch
from torch import nn


class InverseDynamicsMLP(nn.Module):
    """Predict CAD action labels from current, next, and goal state tokens."""

    def __init__(
        self,
        head_dims: dict[str, int],
        latent_dim: int = 768,
        hidden_dim: int = 1024,
        depth: int = 3,
        dropout: float = 0.1,
        theta_dim: int = 5,
        geometry_dim: int = 0,
        profile_curve_slots: int = 0,
        profile_curve_param_dim: int = 0,
        profile_curve_type_dim: int = 0,
        profile_curve_outer_dim: int = 0,
    ) -> None:
        super().__init__()
        self.head_dims = head_dims
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.theta_dim = theta_dim
        self.geometry_dim = geometry_dim
        self.profile_curve_slots = profile_curve_slots
        self.profile_curve_param_dim = profile_curve_param_dim
        self.profile_curve_type_dim = profile_curve_type_dim
        self.profile_curve_outer_dim = profile_curve_outer_dim

        input_dim = latent_dim * 5
        layers: list[nn.Module] = []
        for layer_idx in range(depth):
            layers.extend(
                [
                    nn.Linear(input_dim if layer_idx == 0 else hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
        self.trunk = nn.Sequential(*layers)
        self.class_heads = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, num_classes) for name, num_classes in head_dims.items()}
        )
        self.theta_head = nn.Linear(hidden_dim, theta_dim)
        self.geometry_head = nn.Linear(hidden_dim, geometry_dim) if geometry_dim > 0 else None
        curve_output_dim = profile_curve_slots * profile_curve_param_dim
        self.profile_curve_param_head = nn.Linear(hidden_dim, curve_output_dim) if curve_output_dim > 0 else None
        type_output_dim = profile_curve_slots * profile_curve_type_dim
        self.profile_curve_type_head = nn.Linear(hidden_dim, type_output_dim) if type_output_dim > 0 else None
        outer_output_dim = profile_curve_slots * profile_curve_outer_dim
        self.profile_curve_outer_head = nn.Linear(hidden_dim, outer_output_dim) if outer_output_dim > 0 else None

    @staticmethod
    def pool(tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError(f"Expected [batch, tokens, dim], got {tuple(tokens.shape)}")
        return tokens.mean(dim=1)

    def forward(
        self,
        current: torch.Tensor,
        next_tokens: torch.Tensor,
        goal: torch.Tensor,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        current_pool = self.pool(current)
        next_pool = self.pool(next_tokens)
        goal_pool = self.pool(goal)
        features = torch.cat(
            [
                current_pool,
                next_pool,
                goal_pool,
                next_pool - current_pool,
                goal_pool - current_pool,
            ],
            dim=-1,
        )
        hidden = self.trunk(features)
        outputs: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "class_logits": {name: head(hidden) for name, head in self.class_heads.items()},
            "theta": self.theta_head(hidden),
        }
        if self.geometry_head is not None:
            outputs["geometry"] = self.geometry_head(hidden)
        if self.profile_curve_param_head is not None:
            outputs["profile_curve_params"] = self.profile_curve_param_head(hidden).reshape(
                hidden.shape[0],
                self.profile_curve_slots,
                self.profile_curve_param_dim,
            )
        if self.profile_curve_type_head is not None:
            outputs["profile_curve_type_logits"] = self.profile_curve_type_head(hidden).reshape(
                hidden.shape[0],
                self.profile_curve_slots,
                self.profile_curve_type_dim,
            )
        if self.profile_curve_outer_head is not None:
            outputs["profile_curve_outer_logits"] = self.profile_curve_outer_head(hidden).reshape(
                hidden.shape[0],
                self.profile_curve_slots,
                self.profile_curve_outer_dim,
            )
        return outputs
