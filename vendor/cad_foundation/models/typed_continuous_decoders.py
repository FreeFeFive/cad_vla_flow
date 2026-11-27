"""Split continuous decoders for typed-tokenized inverse dynamics v2."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def normalize_curve_params_by_bbox(
    curve_params: torch.Tensor,
    bbox: torch.Tensor,
    *,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """Normalize local curve params into bbox-relative coordinates.

    The first six values are three 2D points normalized by bbox min/size.
    Radius is normalized by the mean of bbox width/height, matching the
    existing training loss convention.
    """

    mins = torch.minimum(bbox[..., :2], bbox[..., 2:4])
    maxs = torch.maximum(bbox[..., :2], bbox[..., 2:4])
    span = (maxs - mins).clamp(min=eps)
    radius_scale = span.mean(dim=-1, keepdim=True).clamp(min=eps)
    points = curve_params[..., :6].reshape(curve_params.shape[0], curve_params.shape[1], 3, 2)
    points_norm = (points - mins[:, None, None, :]) / span[:, None, None, :]
    radius_norm = curve_params[..., 6:7] / radius_scale[:, None, :]
    return torch.cat(
        [
            points_norm[:, :, 0, :],
            points_norm[:, :, 1, :],
            points_norm[:, :, 2, :],
            radius_norm,
        ],
        dim=-1,
    )


def denormalize_curve_params_by_bbox(
    curve_params_relative: torch.Tensor,
    bbox: torch.Tensor,
    *,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    mins = torch.minimum(bbox[..., :2], bbox[..., 2:4])
    maxs = torch.maximum(bbox[..., :2], bbox[..., 2:4])
    span = (maxs - mins).clamp(min=eps)
    radius_scale = span.mean(dim=-1, keepdim=True).clamp(min=eps)
    points = curve_params_relative[..., :6].reshape(
        curve_params_relative.shape[0],
        curve_params_relative.shape[1],
        3,
        2,
    )
    points_local = mins[:, None, None, :] + points * span[:, None, None, :]
    radius_local = curve_params_relative[..., 6:7] * radius_scale[:, None, :]
    return torch.cat(
        [
            points_local[:, :, 0, :],
            points_local[:, :, 1, :],
            points_local[:, :, 2, :],
            radius_local,
        ],
        dim=-1,
    )


class PlacementDecoder(nn.Module):
    """Minimal placement branch for theta, sketch plane and bbox refinement."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        theta_dim: int,
        geometry_dim: int,
        max_bbox_residual: float = 4.0,
        discrete_dim: int = 0,
        topology_dim: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_bbox_residual = float(max_bbox_residual)
        input_dim = hidden_dim * 3 + max(0, int(discrete_dim)) + max(0, int(topology_dim))
        self.shared = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.theta_head = nn.Linear(hidden_dim, theta_dim)
        self.geometry_head = nn.Linear(hidden_dim, geometry_dim) if geometry_dim > 0 else None
        self.bbox_delta_head = nn.Linear(hidden_dim, 4)
        self.bbox_gate_head = nn.Linear(hidden_dim, 4)

    @staticmethod
    def corners_to_center_size(bbox: torch.Tensor) -> torch.Tensor:
        mins = bbox[..., :2]
        maxs = bbox[..., 2:4]
        center = 0.5 * (mins + maxs)
        size = (maxs - mins).clamp(min=1.0e-4)
        return torch.cat([center, size], dim=-1)

    def forward(
        self,
        *,
        plane_hidden: torch.Tensor,
        profile_range_hidden: torch.Tensor,
        exec_hidden: torch.Tensor,
        bbox_prior: torch.Tensor,
        discrete_token: torch.Tensor | None = None,
        topology_token: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pieces = [plane_hidden, profile_range_hidden, exec_hidden]
        if discrete_token is not None:
            pieces.append(discrete_token.to(profile_range_hidden.dtype))
        if topology_token is not None:
            pieces.append(topology_token.to(profile_range_hidden.dtype))
        hidden = self.shared(torch.cat(pieces, dim=-1))
        delta = torch.tanh(self.bbox_delta_head(hidden)) * self.max_bbox_residual
        gate = torch.sigmoid(self.bbox_gate_head(hidden))
        gated_delta = gate * delta
        bbox_final = bbox_prior + gated_delta
        return {
            "theta": self.theta_head(hidden),
            "geometry": self.geometry_head(hidden) if self.geometry_head is not None else None,
            "bbox_delta": delta,
            "bbox_gate": gate,
            "bbox_gated_delta": gated_delta,
            "bbox_final": bbox_final,
            "bbox_center_size_final": self.corners_to_center_size(bbox_final),
        }


class ProfileShapeDecoder(nn.Module):
    """Profile-shape branch that predicts bbox-relative curve parameters."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        local_param_dim: int,
        topology_dim: int = 0,
        use_bbox_relative: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.local_param_dim = int(local_param_dim)
        self.use_bbox_relative = bool(use_bbox_relative)
        self.topology_dim = max(0, int(topology_dim))
        self.loop_context_dim = hidden_dim
        input_dim = hidden_dim + self.topology_dim + self.loop_context_dim
        self.decoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.local_param_dim),
        )

    def _relative_params(self, raw: torch.Tensor) -> torch.Tensor:
        if self.local_param_dim != 7:
            return raw
        return torch.cat(
            [
                torch.sigmoid(raw[..., 0:2]),
                torch.sigmoid(raw[..., 2:4]),
                torch.sigmoid(raw[..., 4:6]),
                F.softplus(raw[..., 6:7]),
            ],
            dim=-1,
        )

    def forward(
        self,
        *,
        curve_hidden: torch.Tensor,
        bbox: torch.Tensor,
        topology_curve_tokens: torch.Tensor | None = None,
        loop_context: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if topology_curve_tokens is None:
            topology_curve_tokens = curve_hidden.new_zeros(
                curve_hidden.shape[0],
                curve_hidden.shape[1],
                self.topology_dim,
            )
        if loop_context is None:
            loop_context = curve_hidden.new_zeros(
                curve_hidden.shape[0],
                curve_hidden.shape[1],
                self.loop_context_dim,
            )
        raw = self.decoder(torch.cat([curve_hidden, topology_curve_tokens.to(curve_hidden.dtype), loop_context], dim=-1))
        if self.use_bbox_relative and self.local_param_dim == 7:
            relative = self._relative_params(raw)
            local = denormalize_curve_params_by_bbox(relative, bbox)
        else:
            relative = raw
            local = raw
        return {
            "profile_curve_params_relative": relative,
            "profile_curve_params_local": local,
        }
