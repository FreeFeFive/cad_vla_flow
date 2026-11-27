"""Latent flow-matching next-state transition models."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from cad_foundation.models.trajectory_dit import SigLIPTextConditioner, TimestepEmbedder


class StateTransitionFlowTransformer(nn.Module):
    """DiT-style velocity field over CAD state latent tokens."""

    def __init__(
        self,
        siglip_path: str | Path,
        num_state_tokens: int = 32,
        latent_dim: int = 768,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        freeze_text_encoder: bool = True,
        time_embed_scale: float = 1000.0,
        zero_init_output: bool = True,
    ) -> None:
        super().__init__()
        self.num_state_tokens = num_state_tokens
        self.latent_dim = latent_dim
        self.time_embed_scale = time_embed_scale
        self.sequence_length = num_state_tokens * 3 + 2

        self.text_conditioner = SigLIPTextConditioner(
            siglip_path=siglip_path,
            latent_dim=latent_dim,
            freeze=freeze_text_encoder,
        )
        self.timestep_embedder = TimestepEmbedder(latent_dim)
        self.type_embedding = nn.Embedding(5, latent_dim)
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
        self.velocity_head = nn.Linear(latent_dim, latent_dim)
        if zero_init_output:
            nn.init.zeros_(self.velocity_head.weight)
            nn.init.zeros_(self.velocity_head.bias)

    def _type_ids(self, batch_size: int, device: torch.device) -> torch.Tensor:
        ids = torch.cat(
            [
                torch.zeros(self.num_state_tokens, dtype=torch.long, device=device),
                torch.ones(self.num_state_tokens, dtype=torch.long, device=device),
                torch.full((self.num_state_tokens,), 2, dtype=torch.long, device=device),
                torch.full((1,), 3, dtype=torch.long, device=device),
                torch.full((1,), 4, dtype=torch.long, device=device),
            ],
            dim=0,
        )
        return ids.unsqueeze(0).expand(batch_size, -1)

    def forward(
        self,
        flow_state: torch.Tensor,
        current: torch.Tensor,
        goal: torch.Tensor,
        condition_text: list[str],
        tau: torch.Tensor,
    ) -> torch.Tensor:
        if flow_state.shape[1] != self.num_state_tokens:
            raise ValueError(f"Expected {self.num_state_tokens} flow tokens, got {flow_state.shape[1]}")
        if current.shape[1] != self.num_state_tokens or goal.shape[1] != self.num_state_tokens:
            raise ValueError("Current and goal token counts must match num_state_tokens.")

        device = flow_state.device
        text_token = self.text_conditioner(condition_text, device)
        time_token = self.timestep_embedder(tau.float() * self.time_embed_scale).unsqueeze(1)
        tokens = torch.cat([flow_state, current, goal, text_token, time_token], dim=1)

        type_ids = self._type_ids(tokens.shape[0], device)
        tokens = tokens + self.type_embedding(type_ids) + self.position_embedding[:, : tokens.shape[1]]
        hidden = self.transformer(tokens)
        velocity = self.velocity_head(self.final_norm(hidden[:, : self.num_state_tokens]))
        return velocity


def per_item_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() - b.float()).pow(2).mean(dim=(1, 2))


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.any():
        return values[mask].mean()
    return values.new_zeros(())


@torch.no_grad()
def euler_integrate_flow(
    model: StateTransitionFlowTransformer,
    current: torch.Tensor,
    goal: torch.Tensor,
    condition_text: list[str],
    *,
    steps: int = 8,
    start_state: torch.Tensor | None = None,
    start_noise_scale: float = 0.0,
) -> torch.Tensor:
    steps = max(1, int(steps))
    state = current.float() if start_state is None else start_state.float()
    if start_noise_scale > 0:
        state = state + torch.randn_like(state) * float(start_noise_scale)

    dt = 1.0 / steps
    batch_size = current.shape[0]
    for step in range(steps):
        tau_value = step / steps
        tau = torch.full((batch_size,), tau_value, dtype=torch.float32, device=current.device)
        velocity = model(state, current, goal, condition_text, tau).float()
        state = state + dt * velocity
    return state.float()


def flow_matching_losses(
    model: StateTransitionFlowTransformer,
    current: torch.Tensor,
    next_tokens: torch.Tensor,
    goal: torch.Tensor,
    condition_text: list[str],
    *,
    velocity_weight: float = 1.0,
    endpoint_weight: float = 0.5,
    current_contrastive_weight: float = 0.2,
    goal_contrastive_weight: float = 0.5,
    contrastive_margin: float = 1.0e-3,
    contrastive_mask_threshold: float = 1.0e-4,
    flow_noise_scale: float = 0.0,
    self_correction_rate: float = 0.0,
    self_correction_steps: int = 4,
    self_correction_noise_scale: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch_size = current.shape[0]
    device = current.device

    source = current
    self_correction_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    if model.training and self_correction_rate > 0 and self_correction_steps > 0:
        rollout = euler_integrate_flow(
            model,
            current,
            goal,
            condition_text,
            steps=self_correction_steps,
            start_noise_scale=self_correction_noise_scale,
        )
        self_correction_mask = torch.rand(batch_size, device=device) < float(self_correction_rate)
        mask_shape = (batch_size,) + (1,) * (current.ndim - 1)
        source = torch.where(self_correction_mask.reshape(mask_shape), rollout.detach(), current)

    tau = torch.rand(batch_size, device=device, dtype=torch.float32)
    tau_shape = (batch_size,) + (1,) * (current.ndim - 1)
    tau_view = tau.reshape(tau_shape)
    target_velocity = next_tokens.float() - source.float()
    flow_state = (1.0 - tau_view) * source.float() + tau_view * next_tokens.float()
    if flow_noise_scale > 0:
        noise_scale = float(flow_noise_scale) * torch.sqrt((tau_view * (1.0 - tau_view)).clamp_min(0.0))
        flow_state = flow_state + torch.randn_like(flow_state) * noise_scale

    predicted_velocity = model(flow_state, current, goal, condition_text, tau)
    velocity_loss = F.mse_loss(predicted_velocity.float(), target_velocity.float())
    predicted_endpoint = flow_state.float() + (1.0 - tau_view) * predicted_velocity.float()
    endpoint_loss = F.mse_loss(predicted_endpoint.float(), next_tokens.float())

    pred_to_next = per_item_mse(predicted_endpoint, next_tokens)
    pred_to_current = per_item_mse(predicted_endpoint, current)
    pred_to_goal = per_item_mse(predicted_endpoint, goal)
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
        velocity_weight * velocity_loss
        + endpoint_weight * endpoint_loss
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
        "velocity_mse": velocity_loss.detach().float().item(),
        "endpoint_mse": endpoint_loss.detach().float().item(),
        "current_contrastive": current_contrast.detach().float().item(),
        "goal_contrastive": goal_contrast.detach().float().item(),
        "pred_to_current_mse": pred_to_current.mean().detach().float().item(),
        "pred_to_next_mse": pred_to_next.mean().detach().float().item(),
        "pred_to_goal_mse": pred_to_goal.mean().detach().float().item(),
        "nearest_current_rate": current_rate.detach().float().item(),
        "nearest_next_rate": next_rate.detach().float().item(),
        "nearest_goal_rate": goal_rate.detach().float().item(),
        "current_contrastive_active_rate": current_mask.float().mean().detach().float().item(),
        "goal_contrastive_active_rate": goal_mask.float().mean().detach().float().item(),
        "self_correction_rate": float(self_correction_rate),
        "self_correction_active_rate": self_correction_mask.float().mean().detach().float().item(),
        "total": total.detach().float().item(),
    }
