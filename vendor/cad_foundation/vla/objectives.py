"""Set-valued imitation and executor-preference objectives."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from cad_foundation.vla.schema import TokenKind


SEQUENCE_FIELDS = (
    "input_kind", "input_value", "input_aux", "target_kind", "target_value", "target_aux",
    "target_raw_value", "target_raw_scale", "target_raw_valid", "target_raw_scale_valid", "action_mask",
)


def sequence_view(batch: dict[str, Any], prefix: str, index: int) -> dict[str, Any]:
    result = dict(batch)
    for field in SEQUENCE_FIELDS:
        result[field] = batch[f"{prefix}_{field}"][:, index]
    result.pop("routing_aux", None)
    # Auxiliary candidate scoring should not repeat the structured flow loss.
    result.pop("refinement_target", None)
    result.pop("refinement_mask", None)
    result.pop("refinement_scale", None)
    return result


def per_sample_typed_nll(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    static_weight: float,
    pointer_weight: float,
    geometry_weight: float,
) -> torch.Tensor:
    active = batch["action_mask"].bool()
    target_kind = batch["target_kind"]
    result = outputs["static_logits"].new_zeros(active.shape[0], dtype=torch.float32)
    for kind, logits, weight in (
        (TokenKind.STATIC, outputs["static_logits"], static_weight),
        (TokenKind.POINTER, outputs["pointer_logits"], pointer_weight),
        (TokenKind.GEOMETRY, outputs["geometry_logits"], geometry_weight),
    ):
        mask = active & target_kind.eq(int(kind))
        if not mask.any():
            continue
        safe_targets = batch["target_value"].long().clamp(0, logits.shape[-1] - 1)
        token_nll = F.cross_entropy(
            logits.float().transpose(1, 2),
            safe_targets,
            reduction="none",
        )
        count = mask.float().sum(dim=1).clamp_min(1.0)
        result = result + float(weight) * (token_nll * mask.float()).sum(dim=1) / count
    return result


def _distributed_any(value: bool, device: torch.device) -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return value
    tensor = torch.tensor(int(value), dtype=torch.int32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return bool(tensor.item())


def multi_positive_marginal_loss(
    model: nn.Module,
    batch: dict[str, Any],
    primary_outputs: dict[str, torch.Tensor],
    *,
    static_weight: float = 1.0,
    pointer_weight: float = 1.0,
    geometry_weight: float = 1.0,
    normalize_by_positive_count: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    valid = batch.get("positive_valid")
    zero = primary_outputs["static_logits"].sum() * 0.0
    if valid is None:
        return zero, {"multi_positive_samples": zero.detach(), "multi_positive_paths": zero.detach()}
    has_alternatives = bool(valid[:, 1:].any().item()) if valid.shape[1] > 1 else False
    if not _distributed_any(has_alternatives, valid.device):
        return zero, {"multi_positive_samples": zero.detach(), "multi_positive_paths": valid[:, :1].sum().detach().float()}

    nll_values: list[torch.Tensor] = []
    for index in range(valid.shape[1]):
        candidate_batch = sequence_view(batch, "positive", index)
        outputs = primary_outputs if index == 0 else model(candidate_batch)
        nll_values.append(per_sample_typed_nll(
            outputs,
            candidate_batch,
            static_weight=static_weight,
            pointer_weight=pointer_weight,
            geometry_weight=geometry_weight,
        ))
    nll = torch.stack(nll_values, dim=1)
    nll = nll.masked_fill(~valid, torch.inf)
    path_count = valid.float().sum(dim=1).clamp_min(1.0)
    marginal = -torch.logsumexp(-nll, dim=1)
    if normalize_by_positive_count:
        marginal = marginal + path_count.log()
    sample_mask = valid.sum(dim=1) > 1
    loss = marginal[sample_mask].mean() if sample_mask.any() else zero
    return loss, {
        "multi_positive_samples": sample_mask.sum().detach().float(),
        "multi_positive_paths": valid[sample_mask].sum().detach().float(),
        "multi_positive_best_nll": nll[sample_mask].min(dim=1).values.mean().detach() if sample_mask.any() else zero.detach(),
    }


def executor_preference_loss(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    temperature: float = 0.5,
    pairwise_margin: float = 0.2,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    valid = batch.get("preference_valid")
    anchor = next(model.parameters())
    zero = anchor.reshape(-1)[0] * 0.0
    if valid is None:
        return zero, {"preference_samples": zero.detach(), "preference_candidates": zero.detach()}
    active_samples = valid.sum(dim=1) >= 2
    if not _distributed_any(bool(active_samples.any().item()), valid.device):
        return zero, {"preference_samples": zero.detach(), "preference_candidates": valid.sum().detach().float()}

    predicted: list[torch.Tensor] = []
    for index in range(valid.shape[1]):
        candidate_batch = sequence_view(batch, "preference", index)
        outputs = model(candidate_batch)
        if "candidate_value" not in outputs:
            raise ValueError("Executor preference loss requires model.effect_value_head.enabled=true")
        predicted.append(outputs["candidate_value"].float())
    logits = torch.stack(predicted, dim=1)
    scores = batch["preference_score"].float()
    # Some ranks can have no preference rows while another rank does. Give
    # inactive rows one finite dummy entry so distributed training never
    # evaluates softmax([-inf, ...]) and creates NaN intermediates.
    safe_valid = valid.clone()
    safe_valid[~active_samples, 0] = True
    masked_logits = logits.masked_fill(~safe_valid, -torch.inf)
    masked_scores = (scores / max(float(temperature), 1.0e-6)).masked_fill(~safe_valid, -torch.inf)
    target_distribution = torch.softmax(masked_scores, dim=1)
    listwise = -(target_distribution * torch.log_softmax(masked_logits, dim=1)).masked_fill(~safe_valid, 0.0).sum(dim=1)

    pairwise_total = zero
    pairwise_count = zero.detach()
    for left in range(valid.shape[1]):
        for right in range(left + 1, valid.shape[1]):
            pair_valid = valid[:, left] & valid[:, right] & scores[:, left].ne(scores[:, right])
            if not pair_valid.any():
                continue
            sign = torch.sign(scores[pair_valid, left] - scores[pair_valid, right])
            difference = sign * (logits[pair_valid, left] - logits[pair_valid, right])
            pairwise_total = pairwise_total + F.relu(float(pairwise_margin) - difference).sum()
            pairwise_count = pairwise_count + pair_valid.sum().detach().float()
    pairwise = pairwise_total / pairwise_count.clamp_min(1.0)
    loss = listwise[active_samples].mean() + pairwise
    top_pred = masked_logits.argmax(dim=1)
    top_target = masked_scores.argmax(dim=1)
    accuracy = top_pred[active_samples].eq(top_target[active_samples]).float().mean()
    return loss, {
        "preference_samples": active_samples.sum().detach().float(),
        "preference_candidates": valid[active_samples].sum().detach().float(),
        "preference_pairs": pairwise_count,
        "preference_top1_correct": accuracy.detach() * active_samples.sum().detach().float(),
    }
