"""Profile geometry FSQ training and factorized search helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from typing import Any

import torch
import torch.nn.functional as F

from cad_vla_flow.geals_search import topk_boundary_margin_loss
from cad_vla_flow.recall_set_training import ordered_tolerance_training_losses


PROFILE_FSQ_TRAINING_SCHEMA = "cad_vla_flow.profile_fsq_training.v1"


def _finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def normalise_profile_fsq_training(
    training: Mapping[str, Any],
) -> dict[str, Any]:
    raw = training.get("profile_fsq_training")
    if not isinstance(raw, Mapping):
        raise ValueError("training.profile_fsq_training must be a mapping")
    if raw.get("schema") != PROFILE_FSQ_TRAINING_SCHEMA:
        raise ValueError(
            "training.profile_fsq_training.schema must be "
            f"{PROFILE_FSQ_TRAINING_SCHEMA!r}"
        )
    enabled = raw.get("enabled", True)
    source_balance_enabled = raw.get("source_balance_enabled", True)
    if not isinstance(enabled, bool) or not isinstance(
        source_balance_enabled, bool
    ):
        raise ValueError("Profile FSQ enable flags must be boolean")
    values = {
        "ordinal_loss_weight": _finite_number(
            raw.get("ordinal_loss_weight", 0.5),
            label="ordinal_loss_weight",
        ),
        "class_balance_power": _finite_number(
            raw.get("class_balance_power", 0.5),
            label="class_balance_power",
        ),
        "class_balance_max_weight": _finite_number(
            raw.get("class_balance_max_weight", 4.0),
            label="class_balance_max_weight",
        ),
        "source_balance_power": _finite_number(
            raw.get("source_balance_power", 0.5),
            label="source_balance_power",
        ),
        "source_balance_max_weight": _finite_number(
            raw.get("source_balance_max_weight", 3.0),
            label="source_balance_max_weight",
        ),
        "focus_geometry_fsq_weight": _finite_number(
            raw.get("focus_geometry_fsq_weight", 4.0),
            label="focus_geometry_fsq_weight",
        ),
        "profile_geometry_fsq_weight": _finite_number(
            raw.get("profile_geometry_fsq_weight", 2.0),
            label="profile_geometry_fsq_weight",
        ),
        "joint_geometry_fsq_weight": _finite_number(
            raw.get("joint_geometry_fsq_weight", 2.0),
            label="joint_geometry_fsq_weight",
        ),
        "topk_boundary": int(raw.get("topk_boundary", 8)),
        "topk_margin": _finite_number(
            raw.get("topk_margin", 0.05),
            label="topk_margin",
        ),
        "topk_margin_weight": _finite_number(
            raw.get("topk_margin_weight", 0.1),
            label="topk_margin_weight",
        ),
        "tolerance_bins": int(raw.get("tolerance_bins", 0)),
        "tolerance_nll_weight": _finite_number(
            raw.get("tolerance_nll_weight", 0.0),
            label="tolerance_nll_weight",
        ),
        "tolerance_boundary_weight": _finite_number(
            raw.get("tolerance_boundary_weight", 0.0),
            label="tolerance_boundary_weight",
        ),
        "diversity_weight": _finite_number(
            raw.get("diversity_weight", 0.0),
            label="diversity_weight",
        ),
        "diversity_candidates": int(raw.get("diversity_candidates", 3)),
        "diversity_max_logit_gap": _finite_number(
            raw.get("diversity_max_logit_gap", 1.5),
            label="diversity_max_logit_gap",
        ),
    }
    if values["ordinal_loss_weight"] < 0.0:
        raise ValueError("ordinal_loss_weight must be nonnegative")
    if values["topk_boundary"] <= 0:
        raise ValueError("topk_boundary must be positive")
    if values["topk_margin"] < 0.0 or values["topk_margin_weight"] < 0.0:
        raise ValueError("Top-K margin values must be nonnegative")
    if values["tolerance_bins"] < 0 or values["diversity_candidates"] <= 1:
        raise ValueError("Profile tolerance/diversity counts are invalid")
    for name in (
        "tolerance_nll_weight",
        "tolerance_boundary_weight",
        "diversity_weight",
    ):
        if values[name] < 0.0:
            raise ValueError(f"{name} must be nonnegative")
    if values["diversity_max_logit_gap"] <= 0.0:
        raise ValueError("diversity_max_logit_gap must be positive")
    for name in ("class_balance_power", "source_balance_power"):
        if not 0.0 <= values[name] <= 1.0:
            raise ValueError(f"{name} must lie in [0,1]")
    for name in ("class_balance_max_weight", "source_balance_max_weight"):
        if values[name] < 1.0:
            raise ValueError(f"{name} must be at least 1")
    for name in (
        "focus_geometry_fsq_weight",
        "profile_geometry_fsq_weight",
        "joint_geometry_fsq_weight",
    ):
        if values[name] <= 0.0:
            raise ValueError(f"{name} must be positive")
    return {
        "schema": PROFILE_FSQ_TRAINING_SCHEMA,
        "enabled": enabled,
        **values,
        "source_balance_enabled": source_balance_enabled,
        "class_balance_policy": "per_slot_inverse_frequency_in_batch",
        "ordinal_loss": "normalized_categorical_wasserstein_1",
        "quantizer_policy": "fixed_analytic_profile_geometry_fsq_v1",
    }


def profile_fsq_training_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _balanced_sample_weights(
    targets: torch.Tensor,
    slots: torch.Tensor,
    selected: torch.Tensor,
    *,
    bin_count: int,
    balance_power: float,
    maximum_weight: float,
) -> torch.Tensor:
    weights = torch.ones(
        int(selected.sum().item()),
        dtype=torch.float32,
        device=targets.device,
    )
    if balance_power <= 0.0 or weights.numel() == 0:
        return weights
    selected_targets = targets[selected]
    selected_slots = slots[selected]
    for slot in torch.unique(slots, sorted=True).tolist():
        all_for_slot = slots.eq(int(slot))
        chosen_for_slot = selected_slots.eq(int(slot))
        if not chosen_for_slot.any():
            continue
        counts = torch.bincount(
            targets[all_for_slot], minlength=int(bin_count)
        ).float()
        present = counts.gt(0)
        class_weights = torch.zeros_like(counts)
        class_weights[present] = counts[present].pow(-float(balance_power))
        slot_weights = class_weights[selected_targets[chosen_for_slot]]
        slot_weights = slot_weights / slot_weights.mean().clamp_min(1.0e-8)
        slot_weights = slot_weights.clamp(max=float(maximum_weight))
        slot_weights = slot_weights / slot_weights.mean().clamp_min(1.0e-8)
        weights[chosen_for_slot] = slot_weights
    return weights


def ordered_code_training_losses(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masked: torch.Tensor,
    class_groups: torch.Tensor,
    *,
    bin_count: int,
    ordinal_weight: float,
    class_balance_power: float,
    class_balance_max_weight: float,
    topk_boundary: int = 8,
    topk_margin: float = 0.0,
    topk_margin_weight: float = 0.0,
    tolerance_bins: int = 0,
    tolerance_nll_weight: float = 0.0,
    tolerance_boundary_weight: float = 0.0,
    diversity_weight: float = 0.0,
    diversity_candidates: int = 3,
    diversity_max_logit_gap: float = 1.5,
) -> dict[str, torch.Tensor]:
    """Return balanced CE, ordered W1 and code-distance diagnostics.

    ``class_groups`` separates class-frequency estimates for semantically
    distinct slots. Profile geometry passes its scalar-slot id, while the
    ordered distance code uses one shared group. Counts deliberately use all
    targets in the minibatch so weights are less sensitive to CTMC masking.
    """

    if logits.ndim != 2 or logits.shape[1] != int(bin_count):
        raise ValueError("ordered code logits must be [active, bin_count]")
    expected = (logits.shape[0],)
    if any(value.shape != expected for value in (targets, masked, class_groups)):
        raise ValueError("ordered code sparse target shapes differ")
    if targets.dtype != torch.long or class_groups.dtype != torch.long:
        raise ValueError("ordered code targets and class groups must be long")
    if masked.dtype != torch.bool:
        raise ValueError("ordered code masked selector must be bool")
    if targets.lt(0).any() or targets.ge(int(bin_count)).any():
        raise ValueError("ordered code target lies outside the codebook")
    if not masked.any():
        zero = logits.sum() * 0.0
        return {
            "total": zero,
            "cross_entropy": zero,
            "ordinal_w1": zero,
            "accuracy": zero,
            "top3_accuracy": zero,
            "top5_accuracy": zero,
            "top8_accuracy": zero,
            "top12_accuracy": zero,
            "topk_boundary_margin": zero,
            "tolerance_set_nll": zero,
            "tolerance_boundary_margin": zero,
            "tolerance_diversity": zero,
            "tolerance_recall_at1": zero,
            "tolerance_recall_at3": zero,
            "tolerance_recall_at8": zero,
            "within_1": zero,
            "within_2": zero,
            "within_4": zero,
            "mean_abs_bin_error": zero,
            "mean_abs_bin_error_fraction": zero,
            "far_error_rate": zero,
            "reference_far_error_rate": zero,
        }

    selected_logits = logits[masked].float()
    selected_targets = targets[masked]
    sample_weights = _balanced_sample_weights(
        targets,
        class_groups,
        masked,
        bin_count=int(bin_count),
        balance_power=float(class_balance_power),
        maximum_weight=float(class_balance_max_weight),
    )
    denominator = sample_weights.sum().clamp_min(1.0e-8)
    cross_entropy_values = F.cross_entropy(
        selected_logits, selected_targets, reduction="none"
    )
    cross_entropy = (cross_entropy_values * sample_weights).sum() / denominator

    probability = torch.softmax(selected_logits, dim=-1)
    predicted_cdf = probability.cumsum(dim=-1)[:, :-1]
    boundaries = torch.arange(
        int(bin_count) - 1,
        device=selected_logits.device,
    )[None, :]
    target_cdf = boundaries.ge(selected_targets[:, None]).to(
        selected_logits.dtype
    )
    ordinal_values = (predicted_cdf - target_cdf).abs().mean(dim=-1)
    ordinal = (ordinal_values * sample_weights).sum() / denominator
    selected_positive = F.one_hot(
        selected_targets, num_classes=int(bin_count)
    ).bool()
    boundary_margin = topk_boundary_margin_loss(
        selected_logits,
        selected_positive,
        k=int(topk_boundary),
        margin=float(topk_margin),
    )
    if int(tolerance_bins) > 0:
        tolerance_losses = ordered_tolerance_training_losses(
            selected_logits,
            selected_targets,
            tolerance=int(tolerance_bins),
            boundary_k=int(topk_boundary),
            boundary_margin=float(topk_margin),
            diversity_candidates=int(diversity_candidates),
            diversity_max_logit_gap=float(diversity_max_logit_gap),
        )
    else:
        zero = selected_logits.sum() * 0.0
        tolerance_losses = {
            "set_nll": zero,
            "boundary": zero,
            "diversity": zero,
            "recall_at1": zero,
            "recall_at3": zero,
            "recall_at8": zero,
        }
    total = (
        cross_entropy
        + float(ordinal_weight) * ordinal
        + float(topk_margin_weight) * boundary_margin
        + float(tolerance_nll_weight) * tolerance_losses["set_nll"]
        + float(tolerance_boundary_weight) * tolerance_losses["boundary"]
        + float(diversity_weight) * tolerance_losses["diversity"]
    )

    prediction = selected_logits.argmax(dim=-1)
    absolute_error = prediction.sub(selected_targets).abs().float()
    reference_far_bins = max(1, int(round(int(bin_count) / 32.0)))
    top3 = selected_logits.topk(min(3, int(bin_count)), dim=-1).indices
    top5 = selected_logits.topk(min(5, int(bin_count)), dim=-1).indices
    top8 = selected_logits.topk(min(8, int(bin_count)), dim=-1).indices
    top12 = selected_logits.topk(min(12, int(bin_count)), dim=-1).indices
    return {
        "total": total,
        "cross_entropy": cross_entropy,
        "ordinal_w1": ordinal,
        "accuracy": prediction.eq(selected_targets).float().mean(),
        "top3_accuracy": top3.eq(selected_targets[:, None]).any(1).float().mean(),
        "top5_accuracy": top5.eq(selected_targets[:, None]).any(1).float().mean(),
        "top8_accuracy": top8.eq(selected_targets[:, None]).any(1).float().mean(),
        "top12_accuracy": top12.eq(selected_targets[:, None]).any(1).float().mean(),
        "topk_boundary_margin": boundary_margin,
        "tolerance_set_nll": tolerance_losses["set_nll"],
        "tolerance_boundary_margin": tolerance_losses["boundary"],
        "tolerance_diversity": tolerance_losses["diversity"],
        "tolerance_recall_at1": tolerance_losses["recall_at1"],
        "tolerance_recall_at3": tolerance_losses["recall_at3"],
        "tolerance_recall_at8": tolerance_losses["recall_at8"],
        "within_1": absolute_error.le(1).float().mean(),
        "within_2": absolute_error.le(2).float().mean(),
        "within_4": absolute_error.le(4).float().mean(),
        "mean_abs_bin_error": absolute_error.mean(),
        "mean_abs_bin_error_fraction": (
            absolute_error.mean() / float(bin_count)
        ),
        "far_error_rate": absolute_error.gt(4).float().mean(),
        "reference_far_error_rate": (
            absolute_error.gt(reference_far_bins).float().mean()
        ),
    }


def geometry_code_training_losses(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masked: torch.Tensor,
    slots: torch.Tensor,
    *,
    bin_count: int,
    ordinal_weight: float,
    class_balance_power: float,
    class_balance_max_weight: float,
    topk_boundary: int = 8,
    topk_margin: float = 0.0,
    topk_margin_weight: float = 0.0,
    tolerance_bins: int = 0,
    tolerance_nll_weight: float = 0.0,
    tolerance_boundary_weight: float = 0.0,
    diversity_weight: float = 0.0,
    diversity_candidates: int = 3,
    diversity_max_logit_gap: float = 1.5,
) -> dict[str, torch.Tensor]:
    """Profile-specific compatibility wrapper for ordered FSQ supervision."""

    return ordered_code_training_losses(
        logits,
        targets,
        masked,
        slots,
        bin_count=bin_count,
        ordinal_weight=ordinal_weight,
        class_balance_power=class_balance_power,
        class_balance_max_weight=class_balance_max_weight,
        topk_boundary=topk_boundary,
        topk_margin=topk_margin,
        topk_margin_weight=topk_margin_weight,
        tolerance_bins=tolerance_bins,
        tolerance_nll_weight=tolerance_nll_weight,
        tolerance_boundary_weight=tolerance_boundary_weight,
        diversity_weight=diversity_weight,
        diversity_candidates=diversity_candidates,
        diversity_max_logit_gap=diversity_max_logit_gap,
    )


def factorized_topk_codes(
    logits: torch.Tensor,
    beam_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Top-K assignments under the factorized categorical logits."""

    if logits.ndim != 2 or logits.shape[0] <= 0 or logits.shape[1] <= 1:
        raise ValueError("factorized FSQ logits must be [active, classes]")
    width = int(beam_width)
    if width <= 0:
        raise ValueError("Profile FSQ beam width must be positive")
    log_probability = torch.log_softmax(logits.float(), dim=-1)
    beam_codes = torch.empty(
        (1, 0), dtype=torch.long, device=logits.device
    )
    beam_scores = torch.zeros(1, dtype=torch.float32, device=logits.device)
    for position in range(log_probability.shape[0]):
        combined = beam_scores[:, None] + log_probability[position][None, :]
        count = min(width, combined.numel())
        values, flat_indices = combined.flatten().topk(count)
        parent = torch.div(
            flat_indices, combined.shape[1], rounding_mode="floor"
        )
        code = flat_indices.remainder(combined.shape[1])
        beam_codes = torch.cat((beam_codes[parent], code[:, None]), dim=1)
        beam_scores = values
    if torch.unique(beam_codes, dim=0).shape[0] != beam_codes.shape[0]:
        raise AssertionError("factorized Profile FSQ Top-K returned duplicates")
    return beam_codes, beam_scores


def source_name(row: Mapping[str, Any]) -> str:
    for key in ("source_dataset", "dataset_source", "dataset"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    provenance = row.get("source_provenance")
    if isinstance(provenance, Mapping):
        value = provenance.get("dataset")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unspecified"


def authoritative_dataset_rows(dataset: Any) -> list[Mapping[str, Any]]:
    """Return the stable manifest rows exposed by a wrapped dataset."""

    base = getattr(dataset, "base", None)
    rows = getattr(base, "rows", None)
    if rows is None or isinstance(rows, (str, bytes)):
        raise ValueError(
            "source-balanced sampling requires authoritative dataset rows"
        )
    try:
        row_count = len(rows)
    except TypeError as error:
        raise ValueError(
            "source-balanced sampling requires authoritative dataset rows"
        ) from error
    if row_count != len(dataset):
        raise ValueError(
            "source-balanced sampling requires authoritative dataset rows"
        )
    result: list[Mapping[str, Any]] = []
    for index in range(row_count):
        try:
            row = rows[index]
        except (IndexError, KeyError, TypeError) as error:
            raise ValueError(
                "authoritative dataset rows are not stably indexable"
            ) from error
        if not isinstance(row, Mapping):
            raise ValueError(
                f"authoritative dataset row {index} is not a mapping"
            )
        result.append(row)
    return result


def source_balanced_weights(
    rows: Sequence[Mapping[str, Any]],
    *,
    power: float,
    maximum_weight: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if not rows:
        raise ValueError("source-balanced sampling requires rows")
    labels = [source_name(row) for row in rows]
    counts = Counter(labels)
    raw = torch.tensor(
        [float(counts[label]) ** -float(power) for label in labels],
        dtype=torch.double,
    )
    raw = raw / raw.mean().clamp_min(1.0e-12)
    raw = raw.clamp(max=float(maximum_weight))
    raw = raw / raw.mean().clamp_min(1.0e-12)
    expected = Counter()
    for label, weight in zip(labels, raw.tolist(), strict=True):
        expected[label] += float(weight)
    total = sum(expected.values())
    return raw, {
        "schema": "cad_vla_flow.source_balanced_sampler.v1",
        "enabled": True,
        "rows_by_source": dict(sorted(counts.items())),
        "expected_fraction_by_source": {
            key: value / total for key, value in sorted(expected.items())
        },
        "power": float(power),
        "maximum_weight": float(maximum_weight),
    }


def combine_sample_weights(
    values: Sequence[torch.Tensor | None],
) -> torch.Tensor | None:
    present = [value.double() for value in values if value is not None]
    if not present:
        return None
    shape = present[0].shape
    if any(value.shape != shape for value in present):
        raise ValueError("sample weight vectors differ in shape")
    result = torch.ones(shape, dtype=torch.double)
    for value in present:
        if not torch.isfinite(value).all() or value.le(0).any():
            raise ValueError("sample weights must be finite and positive")
        result *= value.cpu()
    return result / result.mean().clamp_min(1.0e-12)


__all__ = [
    "PROFILE_FSQ_TRAINING_SCHEMA",
    "authoritative_dataset_rows",
    "combine_sample_weights",
    "factorized_topk_codes",
    "geometry_code_training_losses",
    "ordered_code_training_losses",
    "normalise_profile_fsq_training",
    "profile_fsq_training_sha256",
    "source_balanced_weights",
    "source_name",
]
