"""Feature-step grammar heads for constrained CAD action decoding."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from cad_foundation.models.numerics import bounded_tensor


class FeatureStepGrammarHead(nn.Module):
    """Grammar-constrained SketchFeature + SolidExtrudeFeature curve decoder.

    The head keeps the existing parallel mapper interface but decodes profile
    geometry through type-specific curve heads. The assembled local curve tensor
    keeps the legacy [start_u, start_v, end_u, end_v, center_u, center_v, radius]
    layout so downstream losses and CAD Action IR conversion remain compatible.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        line_type_index: int,
        circle_type_index: int,
        arc_type_index: int,
        ellipse_type_index: int | None = None,
        dropout: float = 0.1,
        radius_max_norm: float = 1.5,
        valid_threshold: float = 0.5,
        padding_ratio: float = 0.02,
        min_bbox_size: float = 1.0e-4,
        use_gt_types_during_training: bool = True,
        use_gt_valid_during_training: bool = True,
        predict_curve_params: bool = True,
    ) -> None:
        super().__init__()
        self.line_type_index = int(line_type_index)
        self.circle_type_index = int(circle_type_index)
        self.arc_type_index = int(arc_type_index)
        self.ellipse_type_index = int(ellipse_type_index) if ellipse_type_index is not None else None
        self.radius_max_norm = max(float(radius_max_norm), 1.0e-6)
        self.valid_threshold = float(valid_threshold)
        self.padding_ratio = max(float(padding_ratio), 0.0)
        self.min_bbox_size = max(float(min_bbox_size), 1.0e-8)
        self.use_gt_types_during_training = bool(use_gt_types_during_training)
        self.use_gt_valid_during_training = bool(use_gt_valid_during_training)
        self.predict_curve_params = bool(predict_curve_params)

        self.step_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )
        self.line_head = self._make_curve_head(hidden_dim, 4, dropout)
        self.circle_head = self._make_curve_head(hidden_dim, 3, dropout)
        self.arc_head = self._make_curve_head(hidden_dim, 7, dropout)
        self.ellipse_head = self._make_curve_head(hidden_dim, 4, dropout)

    @staticmethod
    def _make_curve_head(hidden_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    @staticmethod
    def _bbox_parts(bbox: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ordered = torch.cat(
            [
                torch.minimum(bbox[..., :2], bbox[..., 2:4]),
                torch.maximum(bbox[..., :2], bbox[..., 2:4]),
            ],
            dim=-1,
        )
        mins = ordered[..., :2]
        maxs = ordered[..., 2:4]
        span = (maxs - mins).clamp(min=1.0e-4)
        radius_scale = span.mean(dim=-1, keepdim=True).clamp(min=1.0e-4)
        return mins, span, radius_scale

    @classmethod
    def _denormalize_points(
        cls,
        points_norm: torch.Tensor,
        bbox: torch.Tensor,
    ) -> torch.Tensor:
        mins, span, _ = cls._bbox_parts(bbox)
        return mins[:, None, None, :] + points_norm * span[:, None, None, :]

    @classmethod
    def _denormalize_radius(
        cls,
        radius_norm: torch.Tensor,
        bbox: torch.Tensor,
    ) -> torch.Tensor:
        _, _, radius_scale = cls._bbox_parts(bbox)
        return radius_norm * radius_scale[:, None, :]

    def _decode_line(self, raw: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        points = self._denormalize_points(torch.sigmoid(raw).view(raw.shape[0], raw.shape[1], 2, 2), bbox)
        start = points[:, :, 0, :]
        end = points[:, :, 1, :]
        center = 0.5 * (start + end)
        radius = torch.zeros_like(center[..., :1])
        return torch.cat([start, end, center, radius], dim=-1)

    def _decode_circle(self, raw: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        center = self._denormalize_points(torch.sigmoid(raw[..., :2]).unsqueeze(2), bbox).squeeze(2)
        radius = self._denormalize_radius(torch.sigmoid(raw[..., 2:3]) * self.radius_max_norm, bbox)
        return torch.cat([center, center, center, radius], dim=-1)

    def _decode_arc(self, raw: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        points = self._denormalize_points(torch.sigmoid(raw[..., :6]).view(raw.shape[0], raw.shape[1], 3, 2), bbox)
        radius = self._denormalize_radius(torch.sigmoid(raw[..., 6:7]) * self.radius_max_norm, bbox)
        return torch.cat([points[:, :, 0, :], points[:, :, 1, :], points[:, :, 2, :], radius], dim=-1)

    def _decode_ellipse(self, raw: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        center = self._denormalize_points(torch.sigmoid(raw[..., :2]).unsqueeze(2), bbox).squeeze(2)
        axes = self._denormalize_radius(torch.sigmoid(raw[..., 2:4]) * self.radius_max_norm, bbox)
        radius = axes.mean(dim=-1, keepdim=True)
        return torch.cat([center, center, center, radius], dim=-1)

    def _type_masks(
        self,
        *,
        curve_type_logits: torch.Tensor | None,
        curve_type_targets: torch.Tensor | None,
        batch_shape: tuple[int, int],
        device: torch.device,
        type_source: str | None = None,
        gt_type_prob: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        source = str(type_source or "config").lower()
        has_gt = isinstance(curve_type_targets, torch.Tensor) and tuple(curve_type_targets.shape[:2]) == batch_shape
        has_pred = isinstance(curve_type_logits, torch.Tensor)
        gt_ids = curve_type_targets.to(device=device) if has_gt else None
        pred_ids = curve_type_logits.float().argmax(dim=-1) if has_pred else None
        if source == "gt" and gt_ids is not None:
            type_ids = gt_ids
        elif source in {"pred", "predicted"} and pred_ids is not None:
            type_ids = pred_ids
        elif (
            source == "scheduled"
            and gt_ids is not None
            and pred_ids is not None
            and self.training
        ):
            prob = 1.0 if gt_type_prob is None else float(gt_type_prob)
            prob = max(0.0, min(1.0, prob))
            use_gt = torch.rand(batch_shape, device=device) < prob
            type_ids = torch.where(use_gt, gt_ids, pred_ids)
        elif (
            self.training
            and self.use_gt_types_during_training
            and gt_ids is not None
        ):
            type_ids = gt_ids
        elif pred_ids is not None:
            type_ids = pred_ids
        else:
            type_ids = torch.full(batch_shape, self.line_type_index, dtype=torch.long, device=device)
        line = type_ids == self.line_type_index
        circle = type_ids == self.circle_type_index
        arc = type_ids == self.arc_type_index
        if self.ellipse_type_index is None:
            ellipse = torch.zeros_like(line)
        else:
            ellipse = type_ids == self.ellipse_type_index
        supported = line | circle | arc | ellipse
        fallback = ~(supported)
        return line, circle, arc, ellipse, supported, fallback

    def _valid_mask(
        self,
        *,
        curve_valid_logits: torch.Tensor | None,
        curve_valid_targets: torch.Tensor | None,
        batch_shape: tuple[int, int],
        device: torch.device,
        valid_source: str | None = None,
        gt_valid_prob: float | None = None,
    ) -> torch.Tensor:
        source = str(valid_source or "config").lower()
        has_gt = isinstance(curve_valid_targets, torch.Tensor) and tuple(curve_valid_targets.shape[:2]) == batch_shape
        has_pred = isinstance(curve_valid_logits, torch.Tensor)
        gt_mask = curve_valid_targets.to(device=device).bool() if has_gt else None
        pred_mask = torch.sigmoid(curve_valid_logits.float()) > self.valid_threshold if has_pred else None
        if source == "gt" and gt_mask is not None:
            return gt_mask
        if source in {"pred", "predicted"} and pred_mask is not None:
            return pred_mask
        if source == "scheduled" and gt_mask is not None and pred_mask is not None and self.training:
            prob = 1.0 if gt_valid_prob is None else float(gt_valid_prob)
            prob = max(0.0, min(1.0, prob))
            use_gt = torch.rand(batch_shape, device=device) < prob
            return torch.where(use_gt, gt_mask, pred_mask)
        if self.training and self.use_gt_valid_during_training and gt_mask is not None:
            return gt_mask
        if pred_mask is not None:
            return pred_mask
        return torch.ones(batch_shape, dtype=torch.bool, device=device)

    def _bbox_from_type_curves(
        self,
        *,
        line_params: torch.Tensor,
        circle_params: torch.Tensor,
        arc_params: torch.Tensor,
        ellipse_params: torch.Tensor,
        anchor_bbox: torch.Tensor,
        line_mask: torch.Tensor,
        circle_mask: torch.Tensor,
        arc_mask: torch.Tensor,
        ellipse_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        radius = circle_params[..., 6:7].clamp(min=0.0)
        zeros = torch.zeros_like(radius)
        circle_radius_u = torch.cat([radius, zeros], dim=-1)
        circle_radius_v = torch.cat([zeros, radius], dim=-1)
        circle_center = circle_params[..., 4:6]

        arc_radius = arc_params[..., 6:7].clamp(min=0.0)
        arc_radius_u = torch.cat([arc_radius, zeros], dim=-1)
        arc_radius_v = torch.cat([zeros, arc_radius], dim=-1)
        arc_center = arc_params[..., 4:6]
        ellipse_radius = ellipse_params[..., 6:7].clamp(min=0.0)
        ellipse_radius_u = torch.cat([ellipse_radius, zeros], dim=-1)
        ellipse_radius_v = torch.cat([zeros, ellipse_radius], dim=-1)
        ellipse_center = ellipse_params[..., 4:6]

        points = torch.stack(
            [
                line_params[..., 0:2],
                line_params[..., 2:4],
                circle_center + circle_radius_u,
                circle_center - circle_radius_u,
                circle_center + circle_radius_v,
                circle_center - circle_radius_v,
                arc_params[..., 0:2],
                arc_params[..., 2:4],
                arc_center,
                arc_center + arc_radius_u,
                arc_center - arc_radius_u,
                arc_center + arc_radius_v,
                arc_center - arc_radius_v,
                ellipse_center + ellipse_radius_u,
                ellipse_center - ellipse_radius_u,
                ellipse_center + ellipse_radius_v,
                ellipse_center - ellipse_radius_v,
            ],
            dim=2,
        )
        point_mask = torch.stack(
            [
                line_mask,
                line_mask,
                circle_mask,
                circle_mask,
                circle_mask,
                circle_mask,
                arc_mask,
                arc_mask,
                arc_mask,
                arc_mask,
                arc_mask,
                arc_mask,
                arc_mask,
                ellipse_mask,
                ellipse_mask,
                ellipse_mask,
                ellipse_mask,
            ],
            dim=2,
        ) & valid_mask.unsqueeze(-1)
        flat_points = points.reshape(points.shape[0], -1, 2)
        flat_mask = point_mask.reshape(point_mask.shape[0], -1)
        has_points = flat_mask.any(dim=1)
        inf = torch.full_like(flat_points, float("inf"))
        neg_inf = torch.full_like(flat_points, float("-inf"))
        mins = torch.where(flat_mask[..., None], flat_points, inf).amin(dim=1)
        maxs = torch.where(flat_mask[..., None], flat_points, neg_inf).amax(dim=1)
        anchor = torch.cat(
            [
                torch.minimum(anchor_bbox[..., :2], anchor_bbox[..., 2:4]),
                torch.maximum(anchor_bbox[..., :2], anchor_bbox[..., 2:4]),
            ],
            dim=-1,
        ).float()
        bbox = torch.cat([mins, maxs], dim=-1)
        bbox = torch.where(has_points[:, None], bbox, anchor)
        center = 0.5 * (bbox[..., :2] + bbox[..., 2:4])
        size = (bbox[..., 2:4] - bbox[..., :2]).clamp(min=self.min_bbox_size)
        if self.padding_ratio > 0.0:
            size = size * (1.0 + 2.0 * self.padding_ratio)
        half = 0.5 * size
        bbox = torch.cat([center - half, center + half], dim=-1)
        return bbox.to(anchor_bbox.dtype), has_points

    def forward(
        self,
        *,
        action_hidden: torch.Tensor,
        plane_hidden: torch.Tensor,
        profile_hidden: torch.Tensor,
        exec_hidden: torch.Tensor,
        curve_hidden: torch.Tensor,
        bbox_anchor: torch.Tensor,
        curve_type_logits: torch.Tensor | None = None,
        curve_valid_logits: torch.Tensor | None = None,
        curve_type_targets: torch.Tensor | None = None,
        curve_valid_targets: torch.Tensor | None = None,
        type_source: str | None = None,
        valid_source: str | None = None,
        gt_type_prob: float | None = None,
        gt_valid_prob: float | None = None,
        curve_params_override: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        batch_shape = (curve_hidden.shape[0], curve_hidden.shape[1])
        step_logits = self.step_head(torch.cat([action_hidden, plane_hidden, profile_hidden, exec_hidden], dim=-1)).view(
            curve_hidden.shape[0],
            2,
            2,
        )
        use_override = (
            not self.predict_curve_params
            and isinstance(curve_params_override, torch.Tensor)
            and tuple(curve_params_override.shape[:2]) == batch_shape
        )
        if use_override:
            override = bounded_tensor(curve_params_override.to(dtype=curve_hidden.dtype))
            line_params = override
            circle_params = override
            arc_params = override
            ellipse_params = override
        else:
            line_params = self._decode_line(self.line_head(curve_hidden), bbox_anchor)
            circle_params = self._decode_circle(self.circle_head(curve_hidden), bbox_anchor)
            arc_params = self._decode_arc(self.arc_head(curve_hidden), bbox_anchor)
            ellipse_params = self._decode_ellipse(self.ellipse_head(curve_hidden), bbox_anchor)
        line_mask, circle_mask, arc_mask, ellipse_mask, supported_mask, fallback_mask = self._type_masks(
            curve_type_logits=curve_type_logits,
            curve_type_targets=curve_type_targets,
            batch_shape=batch_shape,
            device=curve_hidden.device,
            type_source=type_source,
            gt_type_prob=gt_type_prob,
        )
        valid_mask = self._valid_mask(
            curve_valid_logits=curve_valid_logits,
            curve_valid_targets=curve_valid_targets,
            batch_shape=batch_shape,
            device=curve_hidden.device,
            valid_source=valid_source,
            gt_valid_prob=gt_valid_prob,
        )
        if use_override:
            assembled = line_params
        else:
            assembled = (
                line_params * line_mask.unsqueeze(-1).to(line_params.dtype)
                + circle_params * circle_mask.unsqueeze(-1).to(circle_params.dtype)
                + ellipse_params * ellipse_mask.unsqueeze(-1).to(ellipse_params.dtype)
                + arc_params * (arc_mask | fallback_mask).unsqueeze(-1).to(arc_params.dtype)
            )
        bbox_from_curves, has_points = self._bbox_from_type_curves(
            line_params=line_params,
            circle_params=circle_params,
            arc_params=arc_params,
            ellipse_params=ellipse_params,
            anchor_bbox=bbox_anchor,
            line_mask=line_mask,
            circle_mask=circle_mask,
            arc_mask=arc_mask | fallback_mask,
            ellipse_mask=ellipse_mask,
            valid_mask=valid_mask,
        )
        return {
            "feature_step_logits": step_logits,
            "feature_curve_params_by_type": {
                "line": line_params,
                "circle": circle_params,
                "arc": arc_params,
                "ellipse": ellipse_params,
            },
            "feature_curve_params_local": assembled,
            "feature_bbox_from_curves_local": bbox_from_curves,
            "feature_grammar_valid_mask": supported_mask & valid_mask,
            "feature_illegal_slot_mask": fallback_mask & valid_mask,
            "feature_bbox_has_points": has_points,
            "feature_curve_params_from_override": torch.full(
                (curve_hidden.shape[0],),
                1.0 if use_override else 0.0,
                dtype=curve_hidden.dtype,
                device=curve_hidden.device,
            ),
            "feature_curve_type_masks": {
                "line": line_mask,
                "circle": circle_mask,
                "arc": arc_mask,
                "ellipse": ellipse_mask,
                "supported": supported_mask,
                "valid": valid_mask,
            },
        }
