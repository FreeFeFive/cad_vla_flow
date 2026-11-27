"""Finite-value collapse sentinels for long-running foundation-model training.

Numerical fail-fast catches NaN/Inf.  This monitor catches a different failure
mode: every value remains finite, but the model has converged to a degenerate
constant/default-index solution (for example all-zero logits -> argmax index 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CollapseAlert:
    name: str
    consecutive_windows: int
    evidence: dict[str, float]


class CollapseMonitor:
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.patience = max(1, int(cfg.get("patience", 3)))
        self.abort_on_alert = bool(cfg.get("abort_on_alert", True))
        self.warmup_steps = max(0, int(cfg.get("warmup_steps", 100)))
        self.operation_max_share = float(cfg.get("operation_max_share", 0.98))
        self.operation_zero_logits_fraction = float(cfg.get("operation_zero_logits_fraction", 0.90))
        self.operation_logits_std_min = float(cfg.get("operation_logits_std_min", 1.0e-6))
        self.fusion_zero_fraction = float(cfg.get("fusion_zero_fraction", 0.95))
        self.fusion_norm_min = float(cfg.get("fusion_norm_min", 1.0e-6))
        self.curve_target_positive_min = float(cfg.get("curve_target_positive_min", 0.01))
        self.curve_pred_positive_max = float(cfg.get("curve_pred_positive_max", 0.001))
        self.curve_positive_recall_max = float(cfg.get("curve_positive_recall_max", 0.01))
        self.vq_target_max_share = float(cfg.get("vq_target_max_share", 0.95))
        self.vq_active_ratio_min = float(cfg.get("vq_active_ratio_min", 0.01))
        self.vq_encoder_variance_min = float(cfg.get("vq_encoder_variance_min", 1.0e-6))
        self.vq_warmup_steps = max(self.warmup_steps, int(cfg.get("vq_warmup_steps", self.warmup_steps)))
        self.router_groups = tuple(
            str(item)
            for item in cfg.get(
                "router_groups",
                ["operation", "discrete", "topology", "continuous_geometry", "curve_continuous"],
            )
        )
        self.router_exact_uniform_fraction = float(cfg.get("router_exact_uniform_fraction", 0.95))
        self.router_logits_std_min = float(cfg.get("router_logits_std_min", 1.0e-7))
        self._consecutive: dict[str, int] = {}

    @staticmethod
    def _metric(metrics: dict[str, float], key: str) -> float | None:
        value = metrics.get(key)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _record(self, name: str, triggered: bool, evidence: dict[str, float]) -> CollapseAlert | None:
        self._consecutive[name] = self._consecutive.get(name, 0) + 1 if triggered else 0
        if triggered and self._consecutive[name] >= self.patience:
            return CollapseAlert(name, self._consecutive[name], evidence)
        return None

    def update(self, metrics: dict[str, float], *, global_step: int) -> list[CollapseAlert]:
        if not self.enabled or global_step < self.warmup_steps:
            return []
        alerts: list[CollapseAlert] = []

        operation_max_share = self._metric(metrics, "operation_pred_max_share")
        operation_zero_rows = self._metric(metrics, "operation_zero_logits_row_fraction")
        operation_logits_std = self._metric(metrics, "operation_logits_std")
        operation_triggered = (
            operation_max_share is not None
            and operation_max_share >= self.operation_max_share
            and (
                (operation_zero_rows is not None and operation_zero_rows >= self.operation_zero_logits_fraction)
                or (operation_logits_std is not None and operation_logits_std <= self.operation_logits_std_min)
            )
        )
        alert = self._record(
            "operation_default_index_collapse",
            operation_triggered,
            {
                "operation_pred_max_share": operation_max_share or 0.0,
                "operation_zero_logits_row_fraction": operation_zero_rows or 0.0,
                "operation_logits_std": operation_logits_std or 0.0,
            },
        )
        if alert is not None:
            alerts.append(alert)

        fusion_zero = self._metric(metrics, "fusion_memory_zero_fraction")
        fusion_norm = self._metric(metrics, "fusion_memory_norm")
        fusion_triggered = (
            (fusion_zero is not None and fusion_zero >= self.fusion_zero_fraction)
            or (fusion_norm is not None and fusion_norm <= self.fusion_norm_min)
        )
        alert = self._record(
            "fusion_zero_representation_collapse",
            fusion_triggered,
            {
                "fusion_memory_zero_fraction": fusion_zero or 0.0,
                "fusion_memory_norm": fusion_norm or 0.0,
            },
        )
        if alert is not None:
            alerts.append(alert)

        curve_target_positive = self._metric(metrics, "curve_valid_target_positive_rate")
        curve_pred_positive = self._metric(metrics, "curve_valid_pred_positive_rate")
        curve_recall = self._metric(metrics, "curve_valid_positive_recall")
        curve_triggered = (
            curve_target_positive is not None
            and curve_target_positive >= self.curve_target_positive_min
            and curve_pred_positive is not None
            and curve_pred_positive <= self.curve_pred_positive_max
            and curve_recall is not None
            and curve_recall <= self.curve_positive_recall_max
        )
        alert = self._record(
            "curve_valid_all_invalid_collapse",
            curve_triggered,
            {
                "curve_valid_target_positive_rate": curve_target_positive or 0.0,
                "curve_valid_pred_positive_rate": curve_pred_positive or 0.0,
                "curve_valid_positive_recall": curve_recall or 0.0,
            },
        )
        if alert is not None:
            alerts.append(alert)

        code_max_share = self._metric(metrics, "typed_continuous_target_code_max_share")
        code_active_ratio = self._metric(metrics, "typed_continuous_target_code_active_ratio")
        encoder_variance = self._metric(metrics, "typed_continuous_z_e_variance")
        metric_inconsistency = self._metric(metrics, "typed_continuous_code_metric_inconsistency")
        vq_triggered = global_step >= self.vq_warmup_steps and (
            (code_max_share is not None and code_max_share >= self.vq_target_max_share)
            or (code_active_ratio is not None and code_active_ratio <= self.vq_active_ratio_min)
            or (encoder_variance is not None and encoder_variance <= self.vq_encoder_variance_min)
            or (metric_inconsistency is not None and metric_inconsistency >= 0.5)
        )
        alert = self._record(
            "continuous_vq_codebook_collapse",
            vq_triggered,
            {
                "typed_continuous_target_code_max_share": code_max_share or 0.0,
                "typed_continuous_target_code_active_ratio": code_active_ratio or 0.0,
                "typed_continuous_z_e_variance": encoder_variance or 0.0,
                "typed_continuous_code_metric_inconsistency": metric_inconsistency or 0.0,
            },
        )
        if alert is not None:
            alerts.append(alert)

        for group in self.router_groups:
            uniform_fraction = self._metric(metrics, f"{group}_router_exact_uniform_fraction")
            logits_std = self._metric(metrics, f"{group}_router_logits_std")
            router_triggered = (
                uniform_fraction is not None
                and uniform_fraction >= self.router_exact_uniform_fraction
                and logits_std is not None
                and logits_std <= self.router_logits_std_min
            )
            alert = self._record(
                f"{group}_router_uniform_collapse",
                router_triggered,
                {
                    f"{group}_router_exact_uniform_fraction": uniform_fraction or 0.0,
                    f"{group}_router_logits_std": logits_std or 0.0,
                },
            )
            if alert is not None:
                alerts.append(alert)

        return alerts
