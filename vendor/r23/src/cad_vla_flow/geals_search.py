from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F


GEALS_SEARCH_SCHEMA = "cad_vla_flow.geals_search.v1"
GEALS_TRAINING_SCHEMA = "cad_vla_flow.geals_training.v1"


@dataclass(frozen=True)
class AdaptiveTopKPolicy:
    choices: tuple[int, ...] = (1, 4, 8, 12)
    entropy_thresholds: tuple[float, ...] = (0.18, 0.42, 0.68)

    def __post_init__(self) -> None:
        if not self.choices or any(value <= 0 for value in self.choices):
            raise ValueError("choices must contain positive integers")
        if tuple(sorted(set(self.choices))) != self.choices:
            raise ValueError("choices must be strictly increasing")
        if len(self.entropy_thresholds) != len(self.choices) - 1:
            raise ValueError("entropy_thresholds must have len(choices) - 1 entries")
        if tuple(sorted(self.entropy_thresholds)) != self.entropy_thresholds:
            raise ValueError("entropy_thresholds must be non-decreasing")


@dataclass
class EffectCandidate:
    candidate_id: str
    score: float
    effect_signature: Tensor
    payload: Any
    parent_id: str | None = None


def normalized_entropy(log_scores: Tensor) -> Tensor:
    """Return entropy in [0, 1] along the final dimension."""
    if log_scores.ndim == 0:
        raise ValueError("log_scores must have at least one dimension")
    classes = int(log_scores.shape[-1])
    if classes <= 1:
        return torch.zeros(log_scores.shape[:-1], device=log_scores.device)
    probabilities = torch.softmax(log_scores.float(), dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    return entropy / math.log(classes)


def adaptive_top_k(
    log_scores: Tensor,
    *,
    policy: AdaptiveTopKPolicy = AdaptiveTopKPolicy(),
    maximum: int | None = None,
) -> int | Tensor:
    entropy = normalized_entropy(log_scores)
    result = torch.full_like(entropy, policy.choices[-1], dtype=torch.long)
    lower_bound = torch.zeros_like(entropy)
    for choice, upper_bound in zip(policy.choices[:-1], policy.entropy_thresholds):
        selected = (entropy >= lower_bound) & (entropy < upper_bound)
        result = torch.where(selected, torch.full_like(result, choice), result)
        lower_bound = torch.full_like(entropy, upper_bound)
    if maximum is not None:
        result = result.clamp_max(max(1, int(maximum)))
    result = result.clamp_max(int(log_scores.shape[-1]))
    if result.ndim == 0:
        return int(result.item())
    return result


def effect_signature_from_prediction(prediction: dict[str, Tensor], index: int) -> Tensor:
    endpoint = prediction["state_endpoint"][index].float()
    if endpoint.ndim == 1:
        endpoint = endpoint.unsqueeze(0)
    pooled = [endpoint.mean(dim=0), endpoint.std(dim=0, unbiased=False)]

    for key in ("current_change_logits", "goal_change_logits"):
        logits = prediction.get(key)
        if logits is None:
            continue
        probabilities = torch.sigmoid(logits[index].float().reshape(-1))
        if probabilities.numel() == 0:
            pooled.append(torch.zeros(3, device=endpoint.device))
            continue
        top_count = min(8, int(probabilities.numel()))
        pooled.append(
            torch.stack(
                (
                    probabilities.mean(),
                    probabilities.max(),
                    probabilities.topk(top_count).values.mean(),
                )
            )
        )

    state_goal_mse = prediction.get("state_goal_mse")
    if state_goal_mse is not None:
        pooled.append(state_goal_mse[index].float().reshape(1))

    signature = torch.cat([value.reshape(-1) for value in pooled], dim=0)
    return F.normalize(signature, p=2, dim=0, eps=1e-8).detach().cpu()


def effect_distance(left: Tensor, right: Tensor) -> float:
    left = F.normalize(left.float().reshape(-1), p=2, dim=0, eps=1e-8)
    right = F.normalize(right.float().reshape(-1), p=2, dim=0, eps=1e-8)
    return float((1.0 - torch.dot(left, right).clamp(-1.0, 1.0)).item())


def prune_effect_equivalent(
    candidates: Iterable[EffectCandidate],
    *,
    beam_width: int,
    distance_threshold: float,
    minimum_candidates: int = 1,
) -> tuple[list[EffectCandidate], dict[str, Any]]:
    if beam_width <= 0:
        raise ValueError("beam_width must be positive")
    if distance_threshold < 0:
        raise ValueError("distance_threshold must be non-negative")

    ordered = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    selected: list[EffectCandidate] = []
    deferred: list[EffectCandidate] = []
    cluster_sizes: list[int] = []

    for candidate in ordered:
        nearest_index = None
        nearest_distance = float("inf")
        for index, representative in enumerate(selected):
            distance = effect_distance(candidate.effect_signature, representative.effect_signature)
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_index = index
        if nearest_index is not None and nearest_distance <= distance_threshold:
            cluster_sizes[nearest_index] += 1
            deferred.append(candidate)
            continue
        selected.append(candidate)
        cluster_sizes.append(1)
        if len(selected) >= beam_width:
            break

    target = min(beam_width, max(1, minimum_candidates), len(ordered))
    selected_ids = {candidate.candidate_id for candidate in selected}
    if len(selected) < target:
        for candidate in deferred + ordered:
            if candidate.candidate_id in selected_ids:
                continue
            selected.append(candidate)
            selected_ids.add(candidate.candidate_id)
            if len(selected) >= target:
                break

    selected = sorted(selected, key=lambda candidate: candidate.score, reverse=True)[:beam_width]
    return selected, {
        "schema": GEALS_SEARCH_SCHEMA,
        "input_candidates": len(ordered),
        "selected_candidates": len(selected),
        "effect_clusters": len(cluster_sizes),
        "cluster_sizes": cluster_sizes,
        "distance_threshold": float(distance_threshold),
        "beam_width": int(beam_width),
    }


def topk_boundary_margin_loss(
    logits: Tensor,
    positive_mask: Tensor,
    *,
    k: int,
    margin: float,
    active_mask: Tensor | None = None,
) -> Tensor:
    if logits.shape != positive_mask.shape:
        raise ValueError("logits and positive_mask must have identical shapes")
    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, classes]")
    if k <= 0:
        raise ValueError("k must be positive")

    positive_mask = positive_mask.bool()
    if active_mask is None:
        active_mask = positive_mask.any(dim=-1)
    else:
        active_mask = active_mask.bool() & positive_mask.any(dim=-1)
    if not bool(active_mask.any()):
        return logits.reshape(-1)[:0].sum()

    positive_score = logits.masked_fill(~positive_mask, float("-inf")).amax(dim=-1)
    negative_logits = logits.masked_fill(positive_mask, float("-inf"))
    negative_count = (~positive_mask).sum(dim=-1).clamp_min(1)
    effective_k = torch.minimum(
        negative_count,
        torch.full_like(negative_count, int(k)),
    )
    sorted_negative = negative_logits.sort(dim=-1, descending=True).values
    row_indices = torch.arange(logits.shape[0], device=logits.device)
    boundary_score = sorted_negative[row_indices, effective_k - 1]
    losses = F.relu(float(margin) + boundary_score - positive_score)
    return losses[active_mask].mean()


def topk_set_recall(
    logits: Tensor,
    positive_mask: Tensor,
    *,
    k: int,
    active_mask: Tensor | None = None,
) -> Tensor:
    positive_mask = positive_mask.bool()
    if active_mask is None:
        active_mask = positive_mask.any(dim=-1)
    else:
        active_mask = active_mask.bool() & positive_mask.any(dim=-1)
    if not bool(active_mask.any()):
        return logits.reshape(-1)[:0].sum()
    k = min(max(1, int(k)), int(logits.shape[-1]))
    indices = logits.topk(k, dim=-1).indices
    hits = positive_mask.gather(dim=-1, index=indices).any(dim=-1).float()
    return hits[active_mask].mean()


def soft_best_of_k_loss(errors: Tensor, *, temperature: float = 0.1) -> Tensor:
    if errors.ndim != 2:
        raise ValueError("errors must have shape [batch, candidates]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return (-float(temperature) * torch.logsumexp(-errors / float(temperature), dim=-1)).mean()


def unique_payloads(
    candidates: Sequence[EffectCandidate],
    *,
    key,
) -> list[EffectCandidate]:
    selected: list[EffectCandidate] = []
    seen: set[Any] = set()
    for candidate in sorted(candidates, key=lambda value: value.score, reverse=True):
        identity = key(candidate.payload)
        if identity in seen:
            continue
        seen.add(identity)
        selected.append(candidate)
    return selected
