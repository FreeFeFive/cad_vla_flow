"""Point-conditioned DiT model for CAD latent trajectory diffusion."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps.float()[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.mlp(timestep_embedding(timesteps, self.hidden_dim))


class SigLIPTextConditioner(nn.Module):
    """Frozen SigLIP text encoder that returns one projected condition token."""

    def __init__(self, siglip_path: str | Path, latent_dim: int = 768, freeze: bool = True) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError("transformers is required for SigLIP text conditioning.") from exc

        self.processor = AutoProcessor.from_pretrained(str(siglip_path), local_files_only=True, use_fast=False)
        self.siglip = AutoModel.from_pretrained(str(siglip_path), local_files_only=True)
        self.freeze = freeze
        tokenizer_max_length = getattr(getattr(self.processor, "tokenizer", None), "model_max_length", None)
        self.max_text_length = (
            int(tokenizer_max_length)
            if isinstance(tokenizer_max_length, int) and tokenizer_max_length < 10000
            else 64
        )

        siglip_dim = self._siglip_feature_dim(self.siglip.config)
        self.projection = nn.Sequential(
            nn.Linear(siglip_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        if freeze:
            for parameter in self.siglip.parameters():
                parameter.requires_grad = False
            self.siglip.eval()

    @staticmethod
    def _siglip_feature_dim(config: Any) -> int:
        projection_dim = getattr(config, "projection_dim", None)
        if projection_dim is not None:
            return int(projection_dim)
        text_config = getattr(config, "text_config", None)
        hidden_size = getattr(text_config, "hidden_size", None)
        if hidden_size is not None:
            return int(hidden_size)
        raise ValueError("Could not infer SigLIP feature dimension from config.")

    def train(self, mode: bool = True) -> "SigLIPTextConditioner":
        super().train(mode)
        if self.freeze:
            self.siglip.eval()
        return self

    def forward(self, text: list[str], device: torch.device) -> torch.Tensor:
        inputs = self.processor(
            text=text,
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )
        text_kwargs = {
            key: value.to(device)
            for key, value in inputs.items()
            if key in {"input_ids", "attention_mask", "position_ids"}
        }
        if self.freeze:
            with torch.no_grad():
                features = self.siglip.get_text_features(**text_kwargs)
        else:
            features = self.siglip.get_text_features(**text_kwargs)
        return self.projection(features.float()).unsqueeze(1)


class TrajectoryDiT(nn.Module):
    """DiT over state tokens, current-state context, goal point tokens, and text."""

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
    ) -> None:
        super().__init__()
        self.num_state_tokens = num_state_tokens
        self.latent_dim = latent_dim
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
        self.output = nn.Linear(latent_dim, latent_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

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
        noisy_next: torch.Tensor,
        current: torch.Tensor,
        goal: torch.Tensor,
        condition_text: list[str],
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        if noisy_next.shape[1] != self.num_state_tokens:
            raise ValueError(f"Expected {self.num_state_tokens} noisy tokens, got {noisy_next.shape[1]}")
        if current.shape[1] != self.num_state_tokens or goal.shape[1] != self.num_state_tokens:
            raise ValueError("Current and goal token counts must match num_state_tokens.")

        device = noisy_next.device
        text_token = self.text_conditioner(condition_text, device)
        timestep_token = self.timestep_embedder(timesteps).unsqueeze(1)
        tokens = torch.cat([noisy_next, current, goal, text_token, timestep_token], dim=1)

        type_ids = self._type_ids(tokens.shape[0], device)
        tokens = tokens + self.type_embedding(type_ids) + self.position_embedding[:, : tokens.shape[1]]
        hidden = self.transformer(tokens)
        predicted_noise = self.output(self.final_norm(hidden[:, : self.num_state_tokens]))
        return predicted_noise


class DiffusionSchedule:
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1.0e-4,
        beta_end: float = 0.02,
        device: torch.device | None = None,
    ) -> None:
        self.timesteps = timesteps
        self.device = device or torch.device("cpu")
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32, device=self.device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def to(self, device: torch.device) -> "DiffusionSchedule":
        return DiffusionSchedule(
            timesteps=self.timesteps,
            beta_start=float(self.betas[0].detach().cpu()),
            beta_end=float(self.betas[-1].detach().cpu()),
            device=device,
        )

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.randint(0, self.timesteps, (batch_size,), device=device, dtype=torch.long)

    def q_sample(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        shape = (x_start.shape[0],) + (1,) * (x_start.ndim - 1)
        sqrt_alpha = self.sqrt_alphas_cumprod[timesteps].reshape(shape)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[timesteps].reshape(shape)
        return sqrt_alpha * x_start + sqrt_one_minus * noise

    def predict_x0_from_eps(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        shape = (x_t.shape[0],) + (1,) * (x_t.ndim - 1)
        sqrt_alpha = self.sqrt_alphas_cumprod[timesteps].reshape(shape)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[timesteps].reshape(shape)
        return (x_t - sqrt_one_minus * eps) / sqrt_alpha.clamp(min=1.0e-8)


def diffusion_losses(
    model: TrajectoryDiT,
    schedule: DiffusionSchedule,
    current: torch.Tensor,
    next_tokens: torch.Tensor,
    goal: torch.Tensor,
    condition_text: list[str],
    noise_weight: float = 1.0,
    state_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    noise = torch.randn_like(next_tokens)
    timesteps = schedule.sample_timesteps(next_tokens.shape[0], next_tokens.device)
    noisy_next = schedule.q_sample(next_tokens, timesteps, noise)
    predicted_noise = model(noisy_next, current, goal, condition_text, timesteps)
    noise_loss = F.mse_loss(predicted_noise.float(), noise.float())

    predicted_x0 = schedule.predict_x0_from_eps(noisy_next, timesteps, predicted_noise)
    state_loss = F.mse_loss(predicted_x0.float(), next_tokens.float())
    total = noise_weight * noise_loss + state_weight * state_loss
    return total, {
        "noise_mse": noise_loss.detach().float().item(),
        "state_mse": state_loss.detach().float().item(),
        "total": total.detach().float().item(),
    }
