"""Set-valued objectives for recall-first CAD Action generation."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from cad_vla_flow.geals_search import (
    soft_best_of_k_loss,
    topk_boundary_margin_loss,
    topk_set_recall,
)


RECALL_SET_TRAINING_SCHEMA = "cad_vla_flow.recall_set_training.v1"


def _differentiable_zero(value: Tensor) -> Tensor:
    """Return zero without reading possibly masked infinite logits."""

    return value.reshape(-1)[:0].sum()


def _finite(raw: Mapping[str, Any], name: str, default: float) -> float:
    value = float(raw.get(name, default))
    if not math.isfinite(value):
        raise ValueError(f"recall-set {name} must be finite")
    return value


def _positive_int(raw: Mapping[str, Any], name: str, default: int) -> int:
    value = int(raw.get(name, default))
    if isinstance(raw.get(name, default), bool) or value <= 0:
        raise ValueError(f"recall-set {name} must be a positive integer")
    return value


def normalise_recall_set_training(value: object) -> dict[str, Any]:
    if value is None:
        return {
            "schema": RECALL_SET_TRAINING_SCHEMA,
            "enabled": False,
        }
    if not isinstance(value, Mapping):
        raise ValueError("loss.recall_set_training must be a mapping")
    if value.get("schema") != RECALL_SET_TRAINING_SCHEMA:
        raise ValueError("loss.recall_set_training has the wrong schema")
    enabled = value.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("recall-set enabled must be boolean")
    if not enabled:
        return {
            "schema": RECALL_SET_TRAINING_SCHEMA,
            "enabled": False,
        }
    result = {
        "schema": RECALL_SET_TRAINING_SCHEMA,
        "enabled": True,
        "update_interval": _positive_int(value, "update_interval", 2),
        "profile_residual_branches": _positive_int(
            value, "profile_residual_branches", 3
        ),
        "distance_residual_branches": _positive_int(
            value, "distance_residual_branches", 3
        ),
        "residual_rollout_steps": _positive_int(
            value, "residual_rollout_steps", 4
        ),
        "best_of_k_temperature": _finite(
            value, "best_of_k_temperature", 0.1
        ),
        "profile_best_of_k_weight": _finite(
            value, "profile_best_of_k_weight", 0.15
        ),
        "distance_best_of_k_weight": _finite(
            value, "distance_best_of_k_weight", 0.15
        ),
        "residual_diversity_weight": _finite(
            value, "residual_diversity_weight", 0.02
        ),
        "residual_diversity_margin": _finite(
            value, "residual_diversity_margin", 0.04
        ),
        "equivalent_pointer_diversity_weight": _finite(
            value, "equivalent_pointer_diversity_weight", 0.05
        ),
        "equivalent_pointer_max_logit_gap": _finite(
            value, "equivalent_pointer_max_logit_gap", 1.5
        ),
    }
    for name in (
        "best_of_k_temperature",
        "residual_diversity_margin",
        "equivalent_pointer_max_logit_gap",
    ):
        if result[name] <= 0.0:
            raise ValueError(f"recall-set {name} must be positive")
    for name in (
        "profile_best_of_k_weight",
        "distance_best_of_k_weight",
        "residual_diversity_weight",
        "equivalent_pointer_diversity_weight",
    ):
        if result[name] < 0.0:
            raise ValueError(f"recall-set {name} must be nonnegative")
    return result


def ordered_tolerance_mask(targets: Tensor, classes: int, tolerance: int) -> Tensor:
    if targets.ndim != 1 or targets.dtype != torch.long:
        raise ValueError("ordered tolerance targets must be a long vector")
    if classes <= 1 or tolerance < 0:
        raise ValueError("ordered tolerance class count/tolerance is invalid")
    indices = torch.arange(classes, device=targets.device)[None, :]
    return indices.sub(targets[:, None]).abs().le(int(tolerance))


def positive_set_nll(logits: Tensor, positive_mask: Tensor) -> Tensor:
    if logits.shape != positive_mask.shape or logits.ndim != 2:
        raise ValueError("set NLL inputs must share [batch, classes]")
    active = positive_mask.bool().any(dim=-1)
    if not bool(active.any()):
        return _differentiable_zero(logits)
    values = logits.float()
    positive_log_mass = torch.logsumexp(
        values.masked_fill(~positive_mask.bool(), float("-inf")), dim=-1
    )
    total_log_mass = torch.logsumexp(values, dim=-1)
    return (total_log_mass - positive_log_mass)[active].mean()


def positive_set_diversity_gap_loss(
    logits: Tensor,
    positive_mask: Tensor,
    *,
    minimum_candidates: int,
    maximum_logit_gap: float,
) -> Tensor:
    if logits.shape != positive_mask.shape or logits.ndim != 2:
        raise ValueError("diversity inputs must share [batch, classes]")
    count = int(minimum_candidates)
    if count <= 1 or maximum_logit_gap <= 0.0:
        raise ValueError("diversity count/gap is invalid")
    positives = positive_mask.bool()
    active = positives.sum(dim=-1).ge(count)
    if not bool(active.any()):
        return _differentiable_zero(logits)
    ordered = logits.float().masked_fill(~positives, float("-inf")).sort(
        dim=-1, descending=True
    ).values
    gap = ordered[:, 0] - ordered[:, count - 1]
    return F.relu(gap - float(maximum_logit_gap))[active].mean()


def ordered_tolerance_training_losses(
    logits: Tensor,
    targets: Tensor,
    *,
    tolerance: int,
    boundary_k: int,
    boundary_margin: float,
    diversity_candidates: int,
    diversity_max_logit_gap: float,
) -> dict[str, Tensor]:
    positives = ordered_tolerance_mask(targets, logits.shape[-1], tolerance)
    return {
        "set_nll": positive_set_nll(logits, positives),
        "boundary": topk_boundary_margin_loss(
            logits,
            positives,
            k=int(boundary_k),
            margin=float(boundary_margin),
        ),
        "diversity": positive_set_diversity_gap_loss(
            logits,
            positives,
            minimum_candidates=int(diversity_candidates),
            maximum_logit_gap=float(diversity_max_logit_gap),
        ),
        "recall_at1": topk_set_recall(logits, positives, k=1),
        "recall_at3": topk_set_recall(logits, positives, k=3),
        "recall_at8": topk_set_recall(logits, positives, k=8),
    }


def branch_endpoint_errors(
    branches: Tensor,
    target: Tensor,
    active: Tensor,
) -> Tensor:
    if branches.ndim != target.ndim + 1 or branches.shape[0] != target.shape[0]:
        raise ValueError("branches must be [batch, K, ...target_shape]")
    if branches.shape[2:] != target.shape[1:] or active.shape != target.shape:
        raise ValueError("branch target/active shapes differ")
    expanded_target = target[:, None].expand_as(branches)
    element = F.smooth_l1_loss(
        branches.float(), expanded_target.float(), reduction="none"
    )
    weights = active[:, None].to(element.dtype)
    dimensions = tuple(range(2, branches.ndim))
    denominator = weights.sum(dim=dimensions).clamp_min(1.0)
    return (element * weights).sum(dim=dimensions) / denominator


def normalised_soft_best_of_k(errors: Tensor, *, temperature: float) -> Tensor:
    if errors.ndim != 2 or errors.shape[1] <= 0:
        raise ValueError("Best-of-K errors must be [batch, K]")
    return soft_best_of_k_loss(errors, temperature=temperature) + (
        float(temperature) * math.log(int(errors.shape[1]))
    )


def branch_diversity_loss(
    branches: Tensor,
    active: Tensor,
    *,
    margin: float,
) -> Tensor:
    if branches.ndim != active.ndim + 1 or branches.shape[1] <= 1:
        return _differentiable_zero(branches)
    distances = []
    dimensions = tuple(range(1, active.ndim))
    denominator = active.float().sum(dim=dimensions).clamp_min(1.0)
    for left in range(branches.shape[1]):
        for right in range(left + 1, branches.shape[1]):
            difference = (
                branches[:, left].float() - branches[:, right].float()
            ).abs() * active.float()
            distances.append(difference.sum(dim=dimensions) / denominator)
    pairwise = torch.stack(distances, dim=1)
    return F.relu(float(margin) - pairwise).mean()


__all__ = [
    "RECALL_SET_TRAINING_SCHEMA",
    "branch_diversity_loss",
    "branch_endpoint_errors",
    "normalise_recall_set_training",
    "normalised_soft_best_of_k",
    "ordered_tolerance_training_losses",
    "positive_set_diversity_gap_loss",
]
