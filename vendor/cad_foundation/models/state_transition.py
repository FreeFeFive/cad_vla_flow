"""Explicit CAD latent state transition models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cad_foundation.models.trajectory_dit import SigLIPTextConditioner


class StateTransitionTransformer(nn.Module):
    """Predict next state tokens as a residual update from current tokens."""

    def __init__(
        self,
        siglip_path: str | Path,
        num_state_tokens: int = 32,
        latent_dim: int = 768,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        freeze_text_encoder: bool = True,
        residual_scale: float = 1.0,
        zero_init_output: bool = True,
    ) -> None:
        super().__init__()
        self.num_state_tokens = num_state_tokens
        self.latent_dim = latent_dim
        self.residual_scale = residual_scale
        self.sequence_length = num_state_tokens * 2 + 1

        self.text_conditioner = SigLIPTextConditioner(
            siglip_path=siglip_path,
            latent_dim=latent_dim,
            freeze=freeze_text_encoder,
        )
        self.type_embedding = nn.Embedding(3, latent_dim)
        self.position_embedding = nn.Parameter(torch.randn(1, self.sequence_length, latent_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=int(latent_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        try:
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth, enable_nested_tensor=False)
        except TypeError:
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.final_norm = nn.LayerNorm(latent_dim)
        self.delta_head = nn.Linear(latent_dim, latent_dim)
        if zero_init_output:
            nn.init.zeros_(self.delta_head.weight)
            nn.init.zeros_(self.delta_head.bias)

    def _type_ids(self, batch_size: int, device: torch.device) -> torch.Tensor:
        ids = torch.cat(
            [
                torch.zeros(self.num_state_tokens, dtype=torch.long, device=device),
                torch.ones(self.num_state_tokens, dtype=torch.long, device=device),
                torch.full((1,), 2, dtype=torch.long, device=device),
            ],
            dim=0,
        )
        return ids.unsqueeze(0).expand(batch_size, -1)

    def forward(
        self,
        current: torch.Tensor,
        goal: torch.Tensor,
        condition_text: list[str],
    ) -> dict[str, torch.Tensor]:
        if current.shape[1] != self.num_state_tokens or goal.shape[1] != self.num_state_tokens:
            raise ValueError("Current and goal token counts must match num_state_tokens.")

        device = current.device
        text_token = self.text_conditioner(condition_text, device)
        tokens = torch.cat([current, goal, text_token], dim=1)
        type_ids = self._type_ids(tokens.shape[0], device)
        tokens = tokens + self.type_embedding(type_ids) + self.position_embedding[:, : tokens.shape[1]]
        hidden = self.transformer(tokens)
        predicted_delta = self.delta_head(self.final_norm(hidden[:, : self.num_state_tokens])) * self.residual_scale
        predicted_next = current + predicted_delta
        return {
            "predicted_delta": predicted_delta,
            "predicted_next": predicted_next,
        }


def per_item_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() - b.float()).pow(2).mean(dim=(1, 2))


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.any():
        return values[mask].mean()
    return values.new_zeros(())


def transition_losses(
    model: StateTransitionTransformer,
    current: torch.Tensor,
    next_tokens: torch.Tensor,
    goal: torch.Tensor,
    condition_text: list[str],
    *,
    state_weight: float = 1.0,
    delta_weight: float = 1.0,
    delta_direction_weight: float = 0.0,
    current_contrastive_weight: float = 0.2,
    goal_contrastive_weight: float = 0.05,
    contrastive_margin: float = 5.0e-4,
    contrastive_mask_threshold: float = 1.0e-4,
    direction_mask_threshold: float | None = None,
    direction_norm_eps: float = 1.0e-2,
) -> tuple[torch.Tensor, dict[str, float]]:
    outputs = model(current, goal, condition_text)
    predicted_next = outputs["predicted_next"]
    predicted_delta = outputs["predicted_delta"]
    target_delta = next_tokens - current

    state_loss = F.mse_loss(predicted_next.float(), next_tokens.float())
    delta_loss = F.mse_loss(predicted_delta.float(), target_delta.float())

    direction_threshold = (
        contrastive_mask_threshold if direction_mask_threshold is None else direction_mask_threshold
    )
    predicted_delta_flat = predicted_delta.float().flatten(1)
    target_delta_flat = target_delta.float().flatten(1)
    target_delta_mse = target_delta_flat.pow(2).mean(dim=1)
    direction_mask = target_delta_mse > direction_threshold
    predicted_delta_norm = predicted_delta_flat.norm(dim=1).clamp_min(direction_norm_eps)
    target_delta_norm = target_delta_flat.norm(dim=1).clamp_min(direction_norm_eps)
    delta_cosine = (
        (predicted_delta_flat * target_delta_flat).sum(dim=1)
        / (predicted_delta_norm * target_delta_norm)
    ).clamp(-1.0, 1.0)
    delta_direction_loss = masked_mean((1.0 - delta_cosine).clamp_min(0.0), direction_mask)

    pred_to_next = per_item_mse(predicted_next, next_tokens)
    pred_to_current = per_item_mse(predicted_next, current)
    pred_to_goal = per_item_mse(predicted_next, goal)
    next_to_current = per_item_mse(next_tokens, current)
    next_to_goal = per_item_mse(next_tokens, goal)

    current_mask = next_to_current > contrastive_mask_threshold
    goal_mask = next_to_goal > contrastive_mask_threshold
    current_contrast = masked_mean(
        F.relu(pred_to_next + contrastive_margin - pred_to_current),
        current_mask,
    )
    goal_contrast = masked_mean(
        F.relu(pred_to_next + contrastive_margin - pred_to_goal),
        goal_mask,
    )

    total = (
        state_weight * state_loss
        + delta_weight * delta_loss
        + delta_direction_weight * delta_direction_loss
        + current_contrastive_weight * current_contrast
        + goal_contrastive_weight * goal_contrast
    )

    with torch.no_grad():
        distances = torch.stack([pred_to_current, pred_to_next, pred_to_goal], dim=1)
        nearest = distances.argmin(dim=1)
        current_rate = (nearest == 0).float().mean()
        next_rate = (nearest == 1).float().mean()
        goal_rate = (nearest == 2).float().mean()

    return total, {
        "state_mse": state_loss.detach().float().item(),
        "delta_mse": delta_loss.detach().float().item(),
        "delta_direction": delta_direction_loss.detach().float().item(),
        "delta_cosine": masked_mean(delta_cosine, direction_mask).detach().float().item(),
        "current_contrastive": current_contrast.detach().float().item(),
        "goal_contrastive": goal_contrast.detach().float().item(),
        "pred_to_current_mse": pred_to_current.mean().detach().float().item(),
        "pred_to_next_mse": pred_to_next.mean().detach().float().item(),
        "pred_to_goal_mse": pred_to_goal.mean().detach().float().item(),
        "nearest_current_rate": current_rate.detach().float().item(),
        "nearest_next_rate": next_rate.detach().float().item(),
        "nearest_goal_rate": goal_rate.detach().float().item(),
        "delta_direction_active_rate": direction_mask.float().mean().detach().float().item(),
        "current_contrastive_active_rate": current_mask.float().mean().detach().float().item(),
        "goal_contrastive_active_rate": goal_mask.float().mean().detach().float().item(),
        "total": total.detach().float().item(),
    }
