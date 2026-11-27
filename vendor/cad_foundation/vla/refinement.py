"""Continuous refiners for the hybrid CAD-VLA action representation.

Small scalar parameters use a residual in local quantization-bin units.  Large
structured sketch/profile blocks use conditional rectified flow.  Both experts
are deliberately downstream of the proposal decoder so their losses can be
weighted or frozen without changing the typed token contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class StructuredRefinementLayout:
    sketch_dim: int = 12
    bbox_dim: int = 4
    curve_slots: int = 32
    curve_dim: int = 7

    @property
    def sketch_slice(self) -> slice:
        return slice(0, self.sketch_dim)

    @property
    def bbox_slice(self) -> slice:
        return slice(self.sketch_slice.stop, self.sketch_slice.stop + self.bbox_dim)

    @property
    def curve_slice(self) -> slice:
        return slice(self.bbox_slice.stop, self.bbox_slice.stop + self.curve_slots * self.curve_dim)

    @property
    def total_dim(self) -> int:
        return self.curve_slice.stop

    def default_scales(self) -> list[float]:
        # Origin/curve coordinates use CAD length units; basis vectors are unit
        # scale.  asinh normalization remains well behaved for outliers.
        sketch = [10.0, 10.0, 10.0] + [1.0] * 9
        bbox = [10.0] * self.bbox_dim
        curve = []
        for _ in range(self.curve_slots):
            curve.extend([10.0] * self.curve_dim)
        return sketch + bbox + curve


DEFAULT_REFINEMENT_LAYOUT = StructuredRefinementLayout()


def normalize_structured_values(
    values: list[float],
    mask: list[bool],
    *,
    layout: StructuredRefinementLayout = DEFAULT_REFINEMENT_LAYOUT,
) -> tuple[list[float], list[float], list[bool]]:
    scales = layout.default_scales()
    padded_values = list(values[: layout.total_dim])
    padded_mask = list(mask[: layout.total_dim])
    padded_values.extend([0.0] * (layout.total_dim - len(padded_values)))
    padded_mask.extend([False] * (layout.total_dim - len(padded_mask)))
    normalized = [
        math.asinh(float(value) / max(float(scale), 1.0e-8)) if valid and math.isfinite(float(value)) else 0.0
        for value, scale, valid in zip(padded_values, scales, padded_mask, strict=True)
    ]
    return normalized, scales, padded_mask


def denormalize_structured_values(values: list[float], scales: list[float]) -> list[float]:
    return [
        math.sinh(max(-8.0, min(8.0, float(value)))) * max(float(scale), 1.0e-8)
        for value, scale in zip(values, scales, strict=True)
    ]


class ScalarResidualExpert(nn.Module):
    """Predict a bounded correction measured in coarse-code bin widths."""

    def __init__(self, dim: int, hidden_dim: int, max_bin_residual: float, dropout: float) -> None:
        super().__init__()
        self.max_bin_residual = float(max_bin_residual)
        self.network = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.network(hidden).squeeze(-1)) * self.max_bin_residual


class EffectValueHead(nn.Module):
    """Predict execution/effect signals used for cheap candidate prescoring."""

    TARGET_NAMES = (
        "execution_success",
        "goal_improvement",
        "goal_distance_after",
        "constraint_satisfaction",
        "program_cost",
    )

    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.effect = nn.Linear(hidden_dim, len(self.TARGET_NAMES))
        self.value = nn.Linear(hidden_dim, 1)

    def forward(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(condition)
        return self.effect(hidden), self.value(hidden).squeeze(-1)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.projection = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = max(self.dim // 2, 1)
        frequency = torch.exp(
            torch.arange(half, device=time.device, dtype=time.dtype)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        angle = time.unsqueeze(-1) * frequency.unsqueeze(0)
        embedding = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
        if embedding.shape[-1] < self.dim:
            embedding = F.pad(embedding, (0, self.dim - embedding.shape[-1]))
        return self.projection(embedding[..., : self.dim])


class ConditionalFlowRefiner(nn.Module):
    """Masked rectified-flow expert for complete sketch/profile parameter blocks."""

    def __init__(
        self,
        *,
        condition_dim: int,
        value_dim: int,
        hidden_dim: int,
        depth: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.value_dim = int(value_dim)
        self.time_embedding = TimeEmbedding(hidden_dim)
        self.condition_projection = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, hidden_dim),
        )
        self.input_projection = nn.Linear(self.value_dim * 2, hidden_dim)
        blocks: list[nn.Module] = []
        for _ in range(max(int(depth), 1)):
            blocks.extend(
                [
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                ]
            )
        self.blocks = nn.ModuleList(blocks)
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, self.value_dim))

    def velocity(
        self,
        value: torch.Tensor,
        time: torch.Tensor,
        condition: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        value = value.float()
        mask_value = mask.float()
        hidden = (
            self.input_projection(torch.cat([value * mask_value, mask_value], dim=-1))
            + self.time_embedding(time.float())
            + self.condition_projection(condition.float())
        )
        # ModuleList is arranged in five-layer residual groups.
        for index in range(0, len(self.blocks), 5):
            residual = hidden
            for layer in self.blocks[index:index + 5]:
                hidden = layer(hidden)
            hidden = hidden + residual
        return self.output(hidden) * mask_value

    def flow_matching_loss(
        self,
        *,
        target: torch.Tensor,
        mask: torch.Tensor,
        condition: torch.Tensor,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target = target.float()
        mask = mask.bool()
        batch = target.shape[0]
        noise = torch.randn_like(target) if noise is None else noise.float()
        time = torch.rand(batch, device=target.device) if time is None else time.float()
        x_t = (1.0 - time[:, None]) * noise + time[:, None] * target
        target_velocity = target - noise
        predicted = self.velocity(x_t, time, condition, mask)
        squared = (predicted - target_velocity).square() * mask.float()
        denominator = mask.float().sum().clamp_min(1.0)
        loss = squared.sum() / denominator
        return loss, {
            "flow_velocity_rms": predicted.detach().square().mean().sqrt(),
            "flow_target_rms": (target.detach().square() * mask.float()).sum().div(denominator).sqrt(),
            "flow_values": mask.detach().float().sum(),
        }

    @torch.no_grad()
    def sample(
        self,
        *,
        condition: torch.Tensor,
        mask: torch.Tensor,
        steps: int = 24,
        initial: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> torch.Tensor:
        batch = condition.shape[0]
        generator = None
        if seed is not None:
            generator = torch.Generator(device=condition.device)
            generator.manual_seed(int(seed))
        if initial is None:
            value = torch.randn(
                (batch, self.value_dim),
                device=condition.device,
                dtype=torch.float32,
                generator=generator,
            )
        else:
            value = initial.float().clone()
        mask = mask.bool()
        count = max(int(steps), 1)
        dt = 1.0 / count
        for index in range(count):
            time = torch.full((batch,), (index + 0.5) / count, device=condition.device)
            value = value + dt * self.velocity(value, time, condition, mask)
            value = value.clamp(-8.0, 8.0)
        return value * mask.float()


def masked_effect_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mask = mask.bool()
    if not mask.any():
        zero = predictions.sum() * 0.0
        return zero, {"effect_values": zero.detach()}
    per_value = F.smooth_l1_loss(predictions.float(), targets.float(), reduction="none")
    # The success dimension is a logit and benefits from calibrated BCE.
    success_mask = mask[:, 0]
    if success_mask.any():
        per_value[success_mask, 0] = F.binary_cross_entropy_with_logits(
            predictions[success_mask, 0].float(),
            targets[success_mask, 0].float(),
            reduction="none",
        )
    loss = (per_value * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
    return loss, {"effect_values": mask.detach().float().sum()}
