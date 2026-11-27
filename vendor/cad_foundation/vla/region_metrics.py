"""Streaming region-localization metrics for point-delta policies."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.distributed as dist


def _validate_unit_interval(values: list[float], *, name: str) -> tuple[float, ...]:
    normalized = tuple(sorted({float(value) for value in values}))
    if not normalized:
        raise ValueError(f"{name} must contain at least one value")
    if any(not 0.0 < value < 1.0 for value in normalized):
        raise ValueError(f"{name} values must be strictly between 0 and 1")
    return normalized


def _percentage_tag(value: float) -> str:
    percentage = 100.0 * float(value)
    if math.isclose(percentage, round(percentage), abs_tol=1.0e-8):
        return f"{int(round(percentage)):02d}pct"
    return f"{percentage:.1f}pct"


def _threshold_tag(value: float) -> str:
    return f"{float(value):.2f}"


@dataclass(frozen=True)
class RegionMetricSettings:
    """Configuration for threshold-independent and threshold-sweep metrics."""

    thresholds: tuple[float, ...]
    topk_fractions: tuple[float, ...]
    histogram_bins: int

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "RegionMetricSettings":
        payload = cfg or {}
        thresholds = _validate_unit_interval(
            list(
                payload.get("thresholds")
                or [index / 20.0 for index in range(1, 20)]
            ),
            name="region metric thresholds",
        )
        topk_fractions = _validate_unit_interval(
            list(payload.get("topk_fractions") or [0.05, 0.10, 0.20, 0.30, 0.40]),
            name="region metric top-k fractions",
        )
        histogram_bins = int(payload.get("histogram_bins", 512))
        if histogram_bins < 16:
            raise ValueError("region metric histogram_bins must be at least 16")
        return cls(
            thresholds=thresholds,
            topk_fractions=topk_fractions,
            histogram_bins=histogram_bins,
        )


class _BinaryRegionAccumulator:
    def __init__(
        self,
        *,
        name: str,
        device: torch.device,
        settings: RegionMetricSettings,
    ) -> None:
        self.name = str(name)
        self.device = device
        self.settings = settings
        threshold_count = len(settings.thresholds)
        topk_count = len(settings.topk_fractions)
        self.state: dict[str, torch.Tensor] = {
            "valid_points": torch.zeros((), dtype=torch.float64, device=device),
            "positive_points": torch.zeros((), dtype=torch.float64, device=device),
            "score_sum": torch.zeros((), dtype=torch.float64, device=device),
            "samples": torch.zeros((), dtype=torch.float64, device=device),
            "positive_samples": torch.zeros((), dtype=torch.float64, device=device),
            "threshold_tp": torch.zeros(threshold_count, dtype=torch.float64, device=device),
            "threshold_fp": torch.zeros(threshold_count, dtype=torch.float64, device=device),
            "threshold_fn": torch.zeros(threshold_count, dtype=torch.float64, device=device),
            "threshold_predicted": torch.zeros(
                threshold_count,
                dtype=torch.float64,
                device=device,
            ),
            "topk_intersection": torch.zeros(topk_count, dtype=torch.float64, device=device),
            "topk_union": torch.zeros(topk_count, dtype=torch.float64, device=device),
            "topk_sample_iou": torch.zeros(topk_count, dtype=torch.float64, device=device),
            "topk_samples": torch.zeros(topk_count, dtype=torch.float64, device=device),
            "oracle_intersection": torch.zeros((), dtype=torch.float64, device=device),
            "oracle_union": torch.zeros((), dtype=torch.float64, device=device),
            "oracle_sample_iou": torch.zeros((), dtype=torch.float64, device=device),
            "oracle_samples": torch.zeros((), dtype=torch.float64, device=device),
            "histogram_positive": torch.zeros(
                settings.histogram_bins,
                dtype=torch.float64,
                device=device,
            ),
            "histogram_negative": torch.zeros(
                settings.histogram_bins,
                dtype=torch.float64,
                device=device,
            ),
        }
        self._thresholds = torch.tensor(
            settings.thresholds,
            dtype=torch.float32,
            device=device,
        )

    @torch.no_grad()
    def update(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
    ) -> None:
        scores = torch.sigmoid(logits.detach().float())
        target_mask = target.detach().bool()
        valid_mask = valid.detach().bool()
        if scores.shape != target_mask.shape or scores.shape != valid_mask.shape:
            raise ValueError(
                f"{self.name} region tensors must have identical shapes, got "
                f"{tuple(scores.shape)}, {tuple(target_mask.shape)}, "
                f"{tuple(valid_mask.shape)}"
            )

        target_mask &= valid_mask
        valid_count = valid_mask.sum()
        positive_count = target_mask.sum()
        self.state["valid_points"] += valid_count.double()
        self.state["positive_points"] += positive_count.double()
        self.state["score_sum"] += scores[valid_mask].double().sum()

        sample_valid = valid_mask.any(dim=1)
        sample_positive = target_mask.any(dim=1)
        self.state["samples"] += sample_valid.sum().double()
        self.state["positive_samples"] += (sample_valid & sample_positive).sum().double()

        threshold_prediction = (
            scores.unsqueeze(0)
            >= self._thresholds.view(-1, 1, 1)
        ) & valid_mask.unsqueeze(0)
        expanded_target = target_mask.unsqueeze(0)
        self.state["threshold_tp"] += (
            threshold_prediction & expanded_target
        ).sum(dim=(1, 2)).double()
        self.state["threshold_fp"] += (
            threshold_prediction & ~expanded_target
        ).sum(dim=(1, 2)).double()
        self.state["threshold_fn"] += (
            ~threshold_prediction & expanded_target
        ).sum(dim=(1, 2)).double()
        self.state["threshold_predicted"] += threshold_prediction.sum(
            dim=(1, 2)
        ).double()

        valid_scores = scores[valid_mask]
        valid_targets = target_mask[valid_mask]
        bin_index = torch.floor(
            valid_scores * float(self.settings.histogram_bins)
        ).long().clamp_(0, self.settings.histogram_bins - 1)
        if bool(valid_targets.any().item()):
            self.state["histogram_positive"] += torch.bincount(
                bin_index[valid_targets],
                minlength=self.settings.histogram_bins,
            ).double()
        negative_mask = ~valid_targets
        if bool(negative_mask.any().item()):
            self.state["histogram_negative"] += torch.bincount(
                bin_index[negative_mask],
                minlength=self.settings.histogram_bins,
            ).double()

        for sample_index in range(scores.shape[0]):
            sample_mask = valid_mask[sample_index]
            number_valid = int(sample_mask.sum().item())
            if number_valid <= 0:
                continue
            ordered_target = target_mask[sample_index][sample_mask][
                torch.argsort(scores[sample_index][sample_mask], descending=True)
            ].to(dtype=torch.float64)
            cumulative_positive = ordered_target.cumsum(0)
            number_positive = int(ordered_target.sum().item())

            for fraction_index, fraction in enumerate(self.settings.topk_fractions):
                selected = min(
                    max(int(math.ceil(number_valid * float(fraction))), 1),
                    number_valid,
                )
                intersection = cumulative_positive[selected - 1]
                union = float(selected + number_positive) - intersection
                self.state["topk_intersection"][fraction_index] += intersection
                self.state["topk_union"][fraction_index] += union
                self.state["topk_sample_iou"][fraction_index] += (
                    intersection / union.clamp_min(1.0)
                )
                self.state["topk_samples"][fraction_index] += 1.0

            if number_positive > 0:
                oracle_intersection = cumulative_positive[number_positive - 1]
                oracle_union = float(2 * number_positive) - oracle_intersection
                self.state["oracle_intersection"] += oracle_intersection
                self.state["oracle_union"] += oracle_union
                self.state["oracle_sample_iou"] += (
                    oracle_intersection / oracle_union.clamp_min(1.0)
                )
                self.state["oracle_samples"] += 1.0

    def _reduced_state(self) -> dict[str, torch.Tensor]:
        names = sorted(self.state)
        flattened = [self.state[name].reshape(-1) for name in names]
        sizes = [value.numel() for value in flattened]
        packed = torch.cat(flattened)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        reduced: dict[str, torch.Tensor] = {}
        offset = 0
        for name, size in zip(names, sizes, strict=True):
            reduced[name] = packed[offset : offset + size].reshape(
                self.state[name].shape
            )
            offset += size
        return reduced

    def compute(self) -> dict[str, float]:
        reduced = self._reduced_state()
        prefix = f"region/{self.name}"
        valid_points = float(reduced["valid_points"].item())
        positive_points = float(reduced["positive_points"].item())
        samples = float(reduced["samples"].item())
        positive_samples = float(reduced["positive_samples"].item())
        report: dict[str, float] = {
            f"{prefix}/valid_points": valid_points,
            f"{prefix}/positive_points": positive_points,
            f"{prefix}/prevalence": positive_points / max(valid_points, 1.0),
            f"{prefix}/mean_score": float(reduced["score_sum"].item())
            / max(valid_points, 1.0),
            f"{prefix}/samples": samples,
            f"{prefix}/positive_sample_rate": positive_samples / max(samples, 1.0),
        }

        best_iou = -1.0
        best_iou_threshold = self.settings.thresholds[0]
        best_f1 = -1.0
        best_f1_threshold = self.settings.thresholds[0]
        for index, threshold in enumerate(self.settings.thresholds):
            tp = float(reduced["threshold_tp"][index].item())
            fp = float(reduced["threshold_fp"][index].item())
            fn = float(reduced["threshold_fn"][index].item())
            precision = tp / max(tp + fp, 1.0)
            recall = tp / max(tp + fn, 1.0)
            iou = tp / max(tp + fp + fn, 1.0)
            f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
            predicted_rate = float(reduced["threshold_predicted"][index].item()) / max(
                valid_points,
                1.0,
            )
            tag = _threshold_tag(threshold)
            report[f"{prefix}/threshold/{tag}/precision"] = precision
            report[f"{prefix}/threshold/{tag}/recall"] = recall
            report[f"{prefix}/threshold/{tag}/iou"] = iou
            report[f"{prefix}/threshold/{tag}/f1"] = f1
            report[f"{prefix}/threshold/{tag}/predicted_positive_rate"] = predicted_rate
            if iou > best_iou:
                best_iou = iou
                best_iou_threshold = threshold
            if f1 > best_f1:
                best_f1 = f1
                best_f1_threshold = threshold

        report[f"{prefix}/best_threshold_iou"] = best_iou
        report[f"{prefix}/best_iou_threshold"] = float(best_iou_threshold)
        report[f"{prefix}/best_threshold_f1"] = best_f1
        report[f"{prefix}/best_f1_threshold"] = float(best_f1_threshold)

        for index, fraction in enumerate(self.settings.topk_fractions):
            intersection = float(reduced["topk_intersection"][index].item())
            union = float(reduced["topk_union"][index].item())
            sample_iou = float(reduced["topk_sample_iou"][index].item())
            sample_count = float(reduced["topk_samples"][index].item())
            tag = _percentage_tag(fraction)
            report[f"{prefix}/topk/{tag}/micro_iou"] = intersection / max(union, 1.0)
            report[f"{prefix}/topk/{tag}/mean_iou"] = sample_iou / max(
                sample_count,
                1.0,
            )

        oracle_intersection = float(reduced["oracle_intersection"].item())
        oracle_union = float(reduced["oracle_union"].item())
        oracle_samples = float(reduced["oracle_samples"].item())
        report[f"{prefix}/oracle_k/micro_iou"] = oracle_intersection / max(
            oracle_union,
            1.0,
        )
        report[f"{prefix}/oracle_k/mean_iou"] = float(
            reduced["oracle_sample_iou"].item()
        ) / max(oracle_samples, 1.0)

        positive_histogram = torch.flip(reduced["histogram_positive"], dims=(0,))
        negative_histogram = torch.flip(reduced["histogram_negative"], dims=(0,))
        true_positive = positive_histogram.cumsum(0)
        false_positive = negative_histogram.cumsum(0)
        total_positive = true_positive[-1].clamp_min(1.0)
        precision = true_positive / (true_positive + false_positive).clamp_min(1.0)
        recall = true_positive / total_positive
        recall_increment = torch.cat((recall[:1], recall[1:] - recall[:-1]))
        average_precision = (recall_increment * precision).sum()
        report[f"{prefix}/auprc"] = float(average_precision.item())
        report[f"{prefix}/auprc_histogram_bins"] = float(
            self.settings.histogram_bins
        )
        return report


class PointRegionMetricAccumulator:
    """Accumulate current/goal point-region metrics without storing predictions."""

    def __init__(
        self,
        *,
        device: torch.device,
        settings: RegionMetricSettings,
    ) -> None:
        self.settings = settings
        self.current = _BinaryRegionAccumulator(
            name="current",
            device=device,
            settings=settings,
        )
        self.goal = _BinaryRegionAccumulator(
            name="goal",
            device=device,
            settings=settings,
        )

    @classmethod
    def from_config(
        cls,
        *,
        device: torch.device,
        cfg: dict[str, Any] | None,
    ) -> "PointRegionMetricAccumulator":
        return cls(
            device=device,
            settings=RegionMetricSettings.from_config(cfg),
        )

    @torch.no_grad()
    def update(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> None:
        valid = batch["point_mask"]
        self.current.update(
            outputs["current_change_logits"],
            batch["current_change_target"],
            valid,
        )
        self.goal.update(
            outputs["goal_change_logits"],
            batch["goal_change_target"],
            valid,
        )

    def compute(self) -> dict[str, float]:
        return {
            **self.current.compute(),
            **self.goal.compute(),
        }
