"""ReACT equations 2, 6, 7 and undiscounted return-to-go.

Coordinates and every tolerance must use the same normalized world frame.
Geometry comes from demonstrations offline or from predicted CAD at inference;
these functions never fetch a ground-truth next state.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class RewardConfig:
    # The supplied main paper leaves these numerical settings unspecified.
    alignment_epsilon: float = 0.05
    sketch_epsilon: float = 0.02
    height_epsilon: float = 0.01
    step_penalty: float = 0.01
    terminal_bonus: float = 1.0
    terminal_alignment_threshold: float = 1.9  # Eq. 7 has range [0, 2].


def _nearest_distance(source: Tensor, target: Tensor, chunk_size: int = 512) -> Tensor:
    if source.ndim != 3 or target.ndim != 3 or source.shape[0] != target.shape[0]:
        raise ValueError("point sets must have shapes [B,N,3] and [B,M,3]")
    if source.shape[-1] != 3 or target.shape[-1] != 3 or not target.shape[1]:
        raise ValueError("nearest distances require nonempty xyz target points")
    return torch.cat([
        torch.cdist(chunk, target).amin(-1)
        for chunk in source.split(chunk_size, dim=1)
    ], dim=1)


def local_barrel_points(points: Tensor, contour: Tensor, origin: Tensor,
                        axis: Tensor, height: Tensor, *, sketch_epsilon: float,
                        height_epsilon: float) -> Tensor:
    """Eq. 2: target points near a loop's extrusion sidewall.

    ``contour`` is a densely sampled *world-coordinate* closed loop, [B,M,3].
    Signed extrusion heights are supported by reversing the slab bounds; this
    is the continuation adapter's extension of the paper's positive height.
    Multiple loops are combined by OR by the codec, before scaffold update.
    """
    if sketch_epsilon <= 0 or height_epsilon < 0:
        raise ValueError("LBP tolerances require sketch_epsilon > 0 and height_epsilon >= 0")
    if points.ndim != 3 or points.shape[-1] != 3 or not points.shape[1]:
        raise ValueError("points must be nonempty [B,N,3]")
    if origin.shape != (points.shape[0], 3) or axis.shape != origin.shape:
        raise ValueError("origin and axis must be [B,3]")
    if height.numel() != points.shape[0] or not torch.isfinite(height).all():
        raise ValueError("height must contain one finite value per batch member")
    norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    if not (norm > 0).all():
        raise ValueError("extrusion axis must be nonzero")
    normal = axis / norm
    signed = ((points - origin[:, None]) * normal[:, None]).sum(-1)
    projected = points - signed[..., None] * normal[:, None]
    distance = _nearest_distance(projected, contour)
    height = height.reshape(-1, 1)
    lower = torch.minimum(height, torch.zeros_like(height)) - height_epsilon
    upper = torch.maximum(height, torch.zeros_like(height)) + height_epsilon
    return (signed >= lower) & (signed <= upper) & (distance <= sketch_epsilon)


def scaffold_before_actions(lbp_masks: Tensor, initial: Tensor | None = None) -> Tensor:
    """Exclusive cumulative union: G_t contains B_i only for i < t."""
    if lbp_masks.ndim != 3:
        raise ValueError("LBP masks must be [B,T,N]")
    masks = lbp_masks.bool()
    if initial is None:
        initial = torch.zeros_like(masks[:, 0])
    if initial.shape != (masks.shape[0], masks.shape[2]):
        raise ValueError("initial scaffold must be [B,N]")
    cumulative = masks.long().cumsum(1).bool()
    return torch.cat((initial[:, None], cumulative[:, :-1] | initial[:, None]), dim=1)


def robust_alignment(reconstructed: Tensor, target: Tensor, epsilon: float) -> Tensor:
    """Eq. 7, sum of the two mean soft inlier scores (not negated CD)."""
    if epsilon <= 0:
        raise ValueError("alignment epsilon must be positive")
    if reconstructed.ndim != 3 or target.ndim != 3:
        raise ValueError("point clouds must have three dimensions")
    if not reconstructed.shape[1]:
        return target.new_zeros(target.shape[0])
    if not target.shape[1]:
        raise ValueError("target point cloud must not be empty")
    forward = (1 - _nearest_distance(reconstructed, target) / epsilon).clamp_min(0).mean(1)
    backward = (1 - _nearest_distance(target, reconstructed) / epsilon).clamp_min(0).mean(1)
    return forward + backward


def geometric_reward(reconstructed: Tensor, target: Tensor, current_lbp: Tensor,
                     terminated: Tensor, config: RewardConfig = RewardConfig()) -> dict[str, Tensor]:
    """Offline demonstration reward or inference reward from own predicted CAD.

    The coverage uses the current loop's B_t, never the accumulated G_t. A
    terminal bonus requires both END and the explicit configured alignment
    threshold; the main paper does not give its numeric completion criterion.
    """
    if current_lbp.shape != target.shape[:2]:
        raise ValueError("LBP mask must align with the target point population")
    align = robust_alignment(reconstructed, target, config.alignment_epsilon)
    coverage = current_lbp.float().mean(-1)
    terminal = terminated.bool().reshape(-1)
    if terminal.shape != align.shape:
        raise ValueError("terminated must be [B]")
    time = torch.full_like(align, -config.step_penalty)
    time = time + (terminal & (align >= config.terminal_alignment_threshold)) * config.terminal_bonus
    return {"alignment": align, "lbp_coverage": coverage, "time": time,
            "reward": align + coverage + time}


def returns_to_go(rewards: Tensor, valid: Tensor | None = None) -> Tensor:
    """Equation 1's undiscounted sum of rewards from t through the end."""
    if rewards.ndim != 2 or not torch.isfinite(rewards).all():
        raise ValueError("rewards must be finite [B,T]")
    if valid is None:
        valid = torch.ones_like(rewards, dtype=torch.bool)
    if valid.shape != rewards.shape:
        raise ValueError("valid must match rewards")
    masked = rewards * valid
    return masked.flip(1).cumsum(1).flip(1) * valid
