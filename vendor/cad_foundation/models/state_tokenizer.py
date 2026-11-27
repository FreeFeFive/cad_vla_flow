"""Geometry state tokenizer for CAD point-cloud states."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PointFeatureEncoder(nn.Module):
    """Point-wise MLP that keeps per-point features for cross attention."""

    def __init__(self, feature_dim: int = 768) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, feature_dim),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.net(points)


class StateTokenBlock(nn.Module):
    """Latent query block: cross-attend to point features, then self-attend."""

    def __init__(
        self,
        latent_dim: int = 768,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(latent_dim)
        self.point_norm = nn.LayerNorm(latent_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.self_norm = nn.LayerNorm(latent_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        hidden_dim = int(latent_dim * mlp_ratio)
        self.ffn = FeedForward(latent_dim, hidden_dim, dropout=dropout)

    def forward(self, tokens: torch.Tensor, point_features: torch.Tensor) -> torch.Tensor:
        cross_out, _ = self.cross_attn(
            query=self.query_norm(tokens),
            key=self.point_norm(point_features),
            value=self.point_norm(point_features),
            need_weights=False,
        )
        tokens = tokens + cross_out

        self_out, _ = self.self_attn(
            query=self.self_norm(tokens),
            key=self.self_norm(tokens),
            value=self.self_norm(tokens),
            need_weights=False,
        )
        tokens = tokens + self_out
        return tokens + self.ffn(tokens)


class GeometryStateTokenizer(nn.Module):
    """Encode a CAD point cloud into latent state tokens and decode points."""

    def __init__(
        self,
        num_latent_tokens: int = 32,
        latent_dim: int = 768,
        num_heads: int = 8,
        encoder_depth: int = 4,
        points_per_token: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_latent_tokens = num_latent_tokens
        self.latent_dim = latent_dim
        self.points_per_token = points_per_token
        self.num_output_points = num_latent_tokens * points_per_token

        self.point_encoder = PointFeatureEncoder(latent_dim)
        self.latent_queries = nn.Parameter(torch.randn(num_latent_tokens, latent_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                StateTokenBlock(
                    latent_dim=latent_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(encoder_depth)
            ]
        )
        self.token_norm = nn.LayerNorm(latent_dim)
        self.decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, points_per_token * 3),
        )

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        point_features = self.point_encoder(points)
        tokens = self.latent_queries.unsqueeze(0).expand(points.shape[0], -1, -1)
        for block in self.blocks:
            tokens = block(tokens, point_features)
        return self.token_norm(tokens)

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        point_chunks = self.decoder(tokens)
        return point_chunks.reshape(tokens.shape[0], self.num_output_points, 3)

    def forward(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self.encode(points)
        reconstructed = self.decode(tokens)
        return {"tokens": tokens, "reconstructed": reconstructed}


def random_subsample(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if max_points <= 0 or points.shape[1] <= max_points:
        return points
    indices = torch.randperm(points.shape[1], device=points.device)[:max_points]
    return points[:, indices]


def chamfer_distance(
    predicted: torch.Tensor,
    target: torch.Tensor,
    max_points: int = 1024,
) -> torch.Tensor:
    predicted = random_subsample(predicted.float(), max_points)
    target = random_subsample(target.float(), max_points)
    distances = torch.cdist(predicted, target, p=2).pow(2)
    pred_to_target = distances.min(dim=2).values.mean(dim=1)
    target_to_pred = distances.min(dim=1).values.mean(dim=1)
    return (pred_to_target + target_to_pred).mean()


def latent_l2_loss(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.float().pow(2).mean()


def reconstruction_metrics(predicted: torch.Tensor, target: torch.Tensor, max_points: int = 1024) -> dict[str, float]:
    loss = chamfer_distance(predicted, target, max_points=max_points)
    return {"chamfer": loss.detach().float().item()}
