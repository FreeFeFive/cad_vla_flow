"""Auxiliary loop-topology heads for inverse-dynamics mapper training."""

from __future__ import annotations

import torch
from torch import nn


class LoopTopologyAuxHead(nn.Module):
    """Predict pairwise loop relations from per-curve hidden states.

    ``same_loop_logits`` is symmetrized because the relation is undirected.
    ``next_curve_logits`` remains directed and is used with a fallback slot-order
    adjacency target when explicit next-curve labels are unavailable.
    """

    def __init__(self, hidden_dim: int, *, dropout: float = 0.1) -> None:
        super().__init__()
        self.loop_context = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        pair_dim = hidden_dim * 4
        self.same_loop_head = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.next_curve_head = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _pair_features(self, hidden: torch.Tensor) -> torch.Tensor:
        left = hidden[:, :, None, :]
        right = hidden[:, None, :, :]
        left_expand = left.expand(-1, -1, hidden.shape[1], -1)
        right_expand = right.expand(-1, hidden.shape[1], -1, -1)
        return torch.cat(
            [
                left_expand,
                right_expand,
                (left_expand - right_expand).abs(),
                left_expand * right_expand,
            ],
            dim=-1,
        )

    def forward(self, curve_hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        context = self.loop_context(curve_hidden)
        pair_features = self._pair_features(context)
        same_logits_raw = self.same_loop_head(pair_features).squeeze(-1)
        same_logits = 0.5 * (same_logits_raw + same_logits_raw.transpose(-1, -2))
        next_logits = self.next_curve_head(pair_features).squeeze(-1)
        return {
            "same_loop_logits": same_logits,
            "same_loop_logits_raw": same_logits_raw,
            "next_curve_logits": next_logits,
            "loop_context": context,
        }
