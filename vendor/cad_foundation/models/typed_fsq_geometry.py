from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn


def _mlp(input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


def _ordered_bbox(bbox: torch.Tensor, min_size: float) -> torch.Tensor:
    low = torch.minimum(bbox[..., :2], bbox[..., 2:])
    high = torch.maximum(bbox[..., :2], bbox[..., 2:])
    high = torch.maximum(high, low + min_size)
    return torch.cat([low, high], dim=-1)


def _normalize_vector(value: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    return value / value.norm(dim=-1, keepdim=True).clamp_min(eps)


@dataclass(frozen=True)
class GeometryTokenLayout:
    execution_tokens: int
    plane_tokens: int
    bbox_tokens: int
    curve_slots: int
    curve_tokens_per_slot: int

    @property
    def execution_slice(self) -> slice:
        return slice(0, self.execution_tokens)

    @property
    def plane_slice(self) -> slice:
        start = self.execution_slice.stop
        return slice(start, start + self.plane_tokens)

    @property
    def bbox_slice(self) -> slice:
        start = self.plane_slice.stop
        return slice(start, start + self.bbox_tokens)

    @property
    def curve_slice(self) -> slice:
        start = self.bbox_slice.stop
        return slice(start, start + self.curve_slots * self.curve_tokens_per_slot)

    @property
    def total_tokens(self) -> int:
        return self.curve_slice.stop

    def stream_for_position(self, position: int) -> str:
        if position < self.execution_slice.stop:
            return "execution"
        if position < self.plane_slice.stop:
            return "plane"
        if position < self.bbox_slice.stop:
            return "bbox"
        return "curve"


class FiniteScalarQuantizer(nn.Module):
    """Parameter-free FSQ with a mixed-radix integer token interface."""

    def __init__(self, levels: Iterable[int]) -> None:
        super().__init__()
        level_values = tuple(int(value) for value in levels)
        if not level_values or any(value < 2 for value in level_values):
            raise ValueError(f"FSQ levels must all be >= 2, got {level_values}")
        self.levels = level_values
        self.dim = len(level_values)
        self.codebook_size = math.prod(level_values)
        levels_tensor = torch.tensor(level_values, dtype=torch.long)
        radix = torch.ones_like(levels_tensor)
        for index in range(1, len(level_values)):
            radix[index] = radix[index - 1] * levels_tensor[index - 1]
        self.register_buffer("levels_tensor", levels_tensor, persistent=True)
        self.register_buffer("radix", radix, persistent=True)
        all_indices = torch.arange(self.codebook_size, dtype=torch.long)
        self.register_buffer(
            "implicit_codebook",
            self.indices_to_codes(all_indices),
            persistent=False,
        )

    def _bounded_digits(self, inputs: torch.Tensor) -> torch.Tensor:
        levels = self.levels_tensor.to(device=inputs.device, dtype=inputs.dtype)
        return (torch.tanh(inputs) + 1.0) * 0.5 * (levels - 1.0)

    def quantize(self, inputs: torch.Tensor, *, straight_through: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs.shape[-1] != self.dim:
            raise ValueError(f"Expected FSQ dim {self.dim}, got {tuple(inputs.shape)}")
        digits_continuous = self._bounded_digits(inputs.float())
        digits_rounded = digits_continuous.round()
        if straight_through:
            digits = digits_continuous + (digits_rounded - digits_continuous).detach()
        else:
            digits = digits_rounded
        levels = self.levels_tensor.to(device=inputs.device, dtype=digits.dtype)
        codes = 2.0 * digits / (levels - 1.0) - 1.0
        indices = self.digits_to_indices(digits_rounded.long())
        return codes.to(inputs.dtype), indices

    def bounded(self, inputs: torch.Tensor) -> torch.Tensor:
        digits = self._bounded_digits(inputs.float())
        levels = self.levels_tensor.to(device=inputs.device, dtype=digits.dtype)
        return (2.0 * digits / (levels - 1.0) - 1.0).to(inputs.dtype)

    def digits_to_indices(self, digits: torch.Tensor) -> torch.Tensor:
        if digits.shape[-1] != self.dim:
            raise ValueError(f"Expected digit dim {self.dim}, got {tuple(digits.shape)}")
        levels = self.levels_tensor.to(digits.device)
        digits = torch.minimum(torch.maximum(digits.long(), torch.zeros_like(digits)), levels - 1)
        return (digits * self.radix.to(digits.device)).sum(dim=-1)

    def indices_to_codes(self, indices: torch.Tensor) -> torch.Tensor:
        indices = indices.long().clamp(0, self.codebook_size - 1)
        digits = []
        for level, radix in zip(self.levels, self.radix.tolist()):
            digits.append(torch.div(indices, int(radix), rounding_mode="floor") % int(level))
        stacked = torch.stack(digits, dim=-1).float()
        levels = self.levels_tensor.to(device=stacked.device, dtype=stacked.dtype)
        return 2.0 * stacked / (levels - 1.0) - 1.0

    def codes_from_logits(
        self,
        logits: torch.Tensor,
        *,
        hard: bool,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.shape[-1] != self.codebook_size:
            raise ValueError(
                f"Expected {self.codebook_size} FSQ logits, got {tuple(logits.shape)}"
            )
        indices = logits.float().argmax(dim=-1)
        if hard:
            return self.indices_to_codes(indices).to(logits.dtype), indices
        probabilities = torch.softmax(logits.float() / max(float(temperature), 1.0e-4), dim=-1)
        codebook = self.implicit_codebook.to(device=logits.device, dtype=probabilities.dtype)
        soft_codes = probabilities @ codebook
        return soft_codes.to(logits.dtype), indices


class TypedFSQGeometryTokenizer(nn.Module):
    """Target-side typed geometry autoencoder with fixed-position FSQ tokens."""

    def __init__(
        self,
        *,
        curve_slots: int = 32,
        theta_dim: int = 5,
        sketch_dim: int = 12,
        local_param_dim: int = 7,
        levels: Iterable[int] = (8, 5, 5, 5),
        hidden_dim: int = 256,
        type_vocab_size: int = 16,
        type_embedding_dim: int = 32,
        type_indices: dict[str, int] | None = None,
        execution_tokens: int = 1,
        plane_tokens: int = 2,
        bbox_tokens: int = 1,
        curve_tokens_per_slot: int = 2,
        coordinate_scale: float = 10.0,
        theta_scale: float = 10.0,
        theta_angle_scale: float = 1.0,
        radius_max_norm: float = 1.5,
        min_bbox_size: float = 1.0e-4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.curve_slots = int(curve_slots)
        self.theta_dim = int(theta_dim)
        self.sketch_dim = int(sketch_dim)
        self.local_param_dim = int(local_param_dim)
        if self.sketch_dim != 12:
            raise ValueError("Typed FSQ v6 currently requires sketch_dim=12")
        if self.local_param_dim != 7:
            raise ValueError("Typed FSQ v6 currently requires local_param_dim=7")
        self.coordinate_scale = max(float(coordinate_scale), 1.0e-6)
        self.theta_scale = max(float(theta_scale), 1.0e-6)
        self.theta_angle_scale = max(float(theta_angle_scale), 1.0e-6)
        self.radius_max_norm = max(float(radius_max_norm), 1.0e-4)
        self.min_bbox_size = max(float(min_bbox_size), 1.0e-8)
        self.fsq = FiniteScalarQuantizer(levels)
        self.layout = GeometryTokenLayout(
            execution_tokens=int(execution_tokens),
            plane_tokens=int(plane_tokens),
            bbox_tokens=int(bbox_tokens),
            curve_slots=self.curve_slots,
            curve_tokens_per_slot=int(curve_tokens_per_slot),
        )
        self.type_indices = {
            "line": 2,
            "circle": 3,
            "arc": 4,
            "ellipse": 5,
            **(type_indices or {}),
        }
        self.type_embedding = nn.Embedding(int(type_vocab_size), int(type_embedding_dim))
        fsq_dim = self.fsq.dim
        self.execution_encoder = _mlp(
            self.theta_dim * 2,
            hidden_dim,
            self.layout.execution_tokens * fsq_dim,
            dropout,
        )
        self.plane_encoder = _mlp(
            self.sketch_dim * 2,
            hidden_dim,
            self.layout.plane_tokens * fsq_dim,
            dropout,
        )
        self.bbox_encoder = _mlp(
            8,
            hidden_dim,
            self.layout.bbox_tokens * fsq_dim,
            dropout,
        )
        self.curve_encoder = _mlp(
            self.local_param_dim * 2 + int(type_embedding_dim),
            hidden_dim,
            self.layout.curve_tokens_per_slot * fsq_dim,
            dropout,
        )
        self.execution_decoder = _mlp(
            self.layout.execution_tokens * fsq_dim,
            hidden_dim,
            self.theta_dim,
            dropout,
        )
        self.plane_decoder = _mlp(
            self.layout.plane_tokens * fsq_dim,
            hidden_dim,
            self.sketch_dim,
            dropout,
        )
        self.bbox_decoder = _mlp(
            self.layout.bbox_tokens * fsq_dim,
            hidden_dim,
            4,
            dropout,
        )
        curve_decode_dim = self.layout.curve_tokens_per_slot * fsq_dim + int(type_embedding_dim)
        self.line_decoder = _mlp(curve_decode_dim, hidden_dim, 4, dropout)
        self.circle_decoder = _mlp(curve_decode_dim, hidden_dim, 3, dropout)
        self.arc_decoder = _mlp(curve_decode_dim, hidden_dim, 7, dropout)
        self.ellipse_decoder = _mlp(curve_decode_dim, hidden_dim, 7, dropout)
        self.other_decoder = _mlp(curve_decode_dim, hidden_dim, 7, dropout)
        nn.init.normal_(self.type_embedding.weight, mean=0.0, std=0.02)

    @property
    def codebook_size(self) -> int:
        return self.fsq.codebook_size

    @property
    def fsq_dim(self) -> int:
        return self.fsq.dim

    @property
    def total_tokens(self) -> int:
        return self.layout.total_tokens

    def _theta_distance_scale(self, bbox: torch.Tensor) -> torch.Tensor:
        _, _, size = self._bbox_center_size(bbox)
        return size.mean(dim=-1, keepdim=True).clamp_min(self.min_bbox_size)

    def _canonical_theta(self, theta: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        value = theta.float()
        distance_scale = self._theta_distance_scale(bbox)
        return torch.cat(
            [
                torch.asinh(value[..., 0:1] / distance_scale),
                torch.asinh(value[..., 1:2] / self.theta_angle_scale),
                torch.asinh(value[..., 2:3] / distance_scale),
                torch.asinh(value[..., 3:4] / self.theta_angle_scale),
                torch.asinh(value[..., 4:5] / distance_scale),
            ],
            dim=-1,
        )

    def _decode_theta(self, canonical: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        value = torch.sinh(canonical.float().clamp(-8.0, 8.0))
        distance_scale = self._theta_distance_scale(bbox)
        return torch.cat(
            [
                value[..., 0:1] * distance_scale,
                value[..., 1:2] * self.theta_angle_scale,
                value[..., 2:3] * distance_scale,
                value[..., 3:4] * self.theta_angle_scale,
                value[..., 4:5] * distance_scale,
            ],
            dim=-1,
        )

    def _canonical_sketch(self, sketch: torch.Tensor) -> torch.Tensor:
        origin = torch.asinh(sketch[..., :3].float() / self.coordinate_scale)
        normal = _normalize_vector(sketch[..., 3:6].float())
        axis_u = _normalize_vector(sketch[..., 6:9].float())
        axis_v = _normalize_vector(sketch[..., 9:12].float())
        return torch.cat([origin, normal, axis_u, axis_v], dim=-1)

    def _decode_sketch(self, canonical: torch.Tensor) -> torch.Tensor:
        origin = torch.sinh(canonical[..., :3].float().clamp(-8.0, 8.0)) * self.coordinate_scale
        normal = _normalize_vector(canonical[..., 3:6].float())
        axis_u = _normalize_vector(canonical[..., 6:9].float())
        raw_v = canonical[..., 9:12].float()
        raw_v = raw_v - (raw_v * axis_u).sum(dim=-1, keepdim=True) * axis_u
        axis_v = _normalize_vector(raw_v)
        return torch.cat([origin, normal, axis_u, axis_v], dim=-1)

    def _bbox_center_size(self, bbox: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ordered = _ordered_bbox(bbox.float(), self.min_bbox_size)
        center = 0.5 * (ordered[..., :2] + ordered[..., 2:])
        size = (ordered[..., 2:] - ordered[..., :2]).clamp_min(self.min_bbox_size)
        return ordered, center, size

    def _canonical_bbox(self, bbox: torch.Tensor) -> torch.Tensor:
        _, center, size = self._bbox_center_size(bbox)
        return torch.cat(
            [
                torch.asinh(center / self.coordinate_scale),
                torch.log1p(size / self.coordinate_scale),
            ],
            dim=-1,
        )

    def _decode_bbox(self, canonical: torch.Tensor) -> torch.Tensor:
        center = torch.sinh(canonical[..., :2].float().clamp(-8.0, 8.0)) * self.coordinate_scale
        size = torch.expm1(canonical[..., 2:].float().clamp(0.0, 8.0)) * self.coordinate_scale
        size = size.clamp_min(self.min_bbox_size)
        return torch.cat([center - 0.5 * size, center + 0.5 * size], dim=-1)

    def curves_to_bbox_relative(self, curves: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        ordered, _, size = self._bbox_center_size(bbox)
        low = ordered[..., :2].unsqueeze(-2)
        size = size.unsqueeze(-2)
        start = (curves[..., 0:2].float() - low) / size
        end = (curves[..., 2:4].float() - low) / size
        center = (curves[..., 4:6].float() - low) / size
        radius_scale = size.mean(dim=-1, keepdim=True).clamp_min(self.min_bbox_size)
        radius = curves[..., 6:7].float() / radius_scale
        return torch.cat([start, end, center, radius], dim=-1)

    def bbox_relative_to_curves(self, relative: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        ordered, _, size = self._bbox_center_size(bbox)
        low = ordered[..., :2].unsqueeze(-2)
        size = size.unsqueeze(-2)
        start = low + relative[..., 0:2] * size
        end = low + relative[..., 2:4] * size
        center = low + relative[..., 4:6] * size
        radius_scale = size.mean(dim=-1, keepdim=True).clamp_min(self.min_bbox_size)
        radius = relative[..., 6:7].clamp_min(0.0) * radius_scale
        return torch.cat([start, end, center, radius], dim=-1)

    def _curve_type_mask(self, type_ids: torch.Tensor, name: str) -> torch.Tensor:
        return type_ids.long() == int(self.type_indices.get(name, -9999))

    def _curve_token_mask(
        self,
        curve_valid_mask: torch.Tensor,
        curve_param_mask: torch.Tensor,
    ) -> torch.Tensor:
        active = curve_valid_mask.bool() & curve_param_mask.bool().any(dim=-1)
        return active.unsqueeze(-1).expand(-1, -1, self.layout.curve_tokens_per_slot)

    def token_mask(
        self,
        *,
        theta_mask: torch.Tensor,
        sketch_mask: torch.Tensor,
        bbox_mask: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        curve_param_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch = theta_mask.shape[0]
        execution = theta_mask.bool().any(dim=-1, keepdim=True).expand(batch, self.layout.execution_tokens)
        plane = sketch_mask.bool().any(dim=-1, keepdim=True).expand(batch, self.layout.plane_tokens)
        bbox = bbox_mask.bool().any(dim=-1, keepdim=True).expand(batch, self.layout.bbox_tokens)
        curve = self._curve_token_mask(curve_valid_mask, curve_param_mask).reshape(batch, -1)
        return torch.cat([execution, plane, bbox, curve], dim=-1)

    def encode(
        self,
        *,
        theta: torch.Tensor,
        theta_mask: torch.Tensor,
        sketch: torch.Tensor,
        sketch_mask: torch.Tensor,
        bbox_local: torch.Tensor,
        bbox_local_mask: torch.Tensor,
        curve_params_local: torch.Tensor,
        curve_param_local_mask: torch.Tensor,
        curve_type_ids: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        quantize: bool,
    ) -> dict[str, torch.Tensor]:
        batch = theta.shape[0]
        theta_canonical = self._canonical_theta(theta, bbox_local)
        sketch_canonical = self._canonical_sketch(sketch)
        bbox_canonical = self._canonical_bbox(bbox_local)
        curve_relative = self.curves_to_bbox_relative(curve_params_local, bbox_local)
        type_ids = curve_type_ids.long().clamp(0, self.type_embedding.num_embeddings - 1)
        type_embedding = self.type_embedding(type_ids)
        execution_z = self.execution_encoder(
            torch.cat([theta_canonical * theta_mask, theta_mask.float()], dim=-1)
        ).view(batch, self.layout.execution_tokens, self.fsq_dim)
        plane_z = self.plane_encoder(
            torch.cat([sketch_canonical * sketch_mask, sketch_mask.float()], dim=-1)
        ).view(batch, self.layout.plane_tokens, self.fsq_dim)
        bbox_z = self.bbox_encoder(
            torch.cat([bbox_canonical * bbox_local_mask, bbox_local_mask.float()], dim=-1)
        ).view(batch, self.layout.bbox_tokens, self.fsq_dim)
        curve_z = self.curve_encoder(
            torch.cat(
                [
                    curve_relative * curve_param_local_mask,
                    curve_param_local_mask.float(),
                    type_embedding,
                ],
                dim=-1,
            )
        ).view(batch, self.curve_slots, self.layout.curve_tokens_per_slot, self.fsq_dim)
        z = torch.cat(
            [execution_z, plane_z, bbox_z, curve_z.reshape(batch, -1, self.fsq_dim)],
            dim=1,
        )
        if quantize:
            codes, indices = self.fsq.quantize(z, straight_through=True)
        else:
            codes = self.fsq.bounded(z)
            _, indices = self.fsq.quantize(z, straight_through=False)
        mask = self.token_mask(
            theta_mask=theta_mask,
            sketch_mask=sketch_mask,
            bbox_mask=bbox_local_mask,
            curve_valid_mask=curve_valid_mask,
            curve_param_mask=curve_param_local_mask,
        )
        return {
            "pre_fsq": z,
            "codes": codes,
            "token_indices": indices,
            "token_mask": mask,
            "target_theta_canonical": theta_canonical,
            "target_sketch_canonical": sketch_canonical,
            "target_bbox_canonical": bbox_canonical,
            "target_curve_relative": curve_relative,
        }

    def _decode_relative_curves(self, curve_codes: torch.Tensor, curve_type_ids: torch.Tensor) -> torch.Tensor:
        batch, slots = curve_codes.shape[:2]
        type_ids = curve_type_ids.long().clamp(0, self.type_embedding.num_embeddings - 1)
        decoder_input = torch.cat(
            [curve_codes.reshape(batch, slots, -1), self.type_embedding(type_ids)],
            dim=-1,
        )
        line = torch.sigmoid(self.line_decoder(decoder_input))
        line_value = torch.cat(
            [line[..., 0:2], line[..., 2:4], 0.5 * (line[..., 0:2] + line[..., 2:4]), line[..., :1] * 0.0],
            dim=-1,
        )
        circle = self.circle_decoder(decoder_input)
        circle_center = torch.sigmoid(circle[..., 0:2])
        circle_radius = torch.sigmoid(circle[..., 2:3]) * self.radius_max_norm
        circle_value = torch.cat(
            [circle_center, circle_center, circle_center, circle_radius],
            dim=-1,
        )
        arc = self.arc_decoder(decoder_input)
        arc_value = torch.cat(
            [
                torch.sigmoid(arc[..., 0:2]),
                torch.sigmoid(arc[..., 2:4]),
                torch.sigmoid(arc[..., 4:6]),
                torch.sigmoid(arc[..., 6:7]) * self.radius_max_norm,
            ],
            dim=-1,
        )
        ellipse = self.ellipse_decoder(decoder_input)
        ellipse_value = torch.cat(
            [
                torch.sigmoid(ellipse[..., 0:2]),
                torch.sigmoid(ellipse[..., 2:4]),
                torch.sigmoid(ellipse[..., 4:6]),
                torch.sigmoid(ellipse[..., 6:7]) * self.radius_max_norm,
            ],
            dim=-1,
        )
        other = self.other_decoder(decoder_input)
        other_value = torch.cat(
            [
                torch.sigmoid(other[..., 0:2]),
                torch.sigmoid(other[..., 2:4]),
                torch.sigmoid(other[..., 4:6]),
                torch.sigmoid(other[..., 6:7]) * self.radius_max_norm,
            ],
            dim=-1,
        )
        result = other_value
        for name, value in (
            ("line", line_value),
            ("circle", circle_value),
            ("arc", arc_value),
            ("ellipse", ellipse_value),
        ):
            result = torch.where(self._curve_type_mask(type_ids, name).unsqueeze(-1), value, result)
        return result

    def decode_codes(
        self,
        codes: torch.Tensor,
        *,
        curve_type_ids: torch.Tensor,
        curve_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if codes.ndim != 3 or codes.shape[1:] != (self.total_tokens, self.fsq_dim):
            raise ValueError(
                f"Expected FSQ codes [B,{self.total_tokens},{self.fsq_dim}], got {tuple(codes.shape)}"
            )
        batch = codes.shape[0]
        execution_codes = codes[:, self.layout.execution_slice].reshape(batch, -1)
        plane_codes = codes[:, self.layout.plane_slice].reshape(batch, -1)
        bbox_codes = codes[:, self.layout.bbox_slice].reshape(batch, -1)
        curve_codes = codes[:, self.layout.curve_slice].reshape(
            batch,
            self.curve_slots,
            self.layout.curve_tokens_per_slot,
            self.fsq_dim,
        )
        theta_canonical = self.execution_decoder(execution_codes)
        sketch_canonical = self.plane_decoder(plane_codes)
        bbox_raw = self.bbox_decoder(bbox_codes)
        bbox_canonical = torch.cat(
            [bbox_raw[..., :2], F.softplus(bbox_raw[..., 2:])],
            dim=-1,
        )
        sketch = self._decode_sketch(sketch_canonical)
        bbox = _ordered_bbox(self._decode_bbox(bbox_canonical), self.min_bbox_size)
        theta = self._decode_theta(theta_canonical, bbox)
        curve_relative = self._decode_relative_curves(curve_codes, curve_type_ids)
        curves = self.bbox_relative_to_curves(curve_relative, bbox)
        if curve_valid_mask is not None:
            curves = curves * curve_valid_mask.bool().unsqueeze(-1).to(curves.dtype)
        return {
            "theta": theta,
            "sketch": sketch,
            "bbox_local": bbox,
            "curve_params_relative": curve_relative,
            "curve_params_local": curves,
            "decoded_theta_canonical": theta_canonical,
            "decoded_sketch_canonical": sketch_canonical,
            "decoded_bbox_canonical": bbox_canonical,
        }

    def decode_indices(
        self,
        indices: torch.Tensor,
        *,
        curve_type_ids: torch.Tensor,
        curve_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.decode_codes(
            self.fsq.indices_to_codes(indices).to(self.type_embedding.weight.dtype),
            curve_type_ids=curve_type_ids,
            curve_valid_mask=curve_valid_mask,
        )

    def decode_logits(
        self,
        logits: torch.Tensor,
        *,
        curve_type_ids: torch.Tensor,
        curve_valid_mask: torch.Tensor | None = None,
        hard: bool,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        codes, indices = self.fsq.codes_from_logits(logits, hard=hard, temperature=temperature)
        outputs = self.decode_codes(
            codes,
            curve_type_ids=curve_type_ids,
            curve_valid_mask=curve_valid_mask,
        )
        outputs["token_indices"] = indices
        outputs["codes"] = codes
        return outputs

    def forward(
        self,
        *,
        theta: torch.Tensor,
        theta_mask: torch.Tensor,
        sketch: torch.Tensor,
        sketch_mask: torch.Tensor,
        bbox_local: torch.Tensor,
        bbox_local_mask: torch.Tensor,
        curve_params_local: torch.Tensor,
        curve_param_local_mask: torch.Tensor,
        curve_type_ids: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        quantize: bool = True,
    ) -> dict[str, torch.Tensor]:
        encoded = self.encode(
            theta=theta,
            theta_mask=theta_mask,
            sketch=sketch,
            sketch_mask=sketch_mask,
            bbox_local=bbox_local,
            bbox_local_mask=bbox_local_mask,
            curve_params_local=curve_params_local,
            curve_param_local_mask=curve_param_local_mask,
            curve_type_ids=curve_type_ids,
            curve_valid_mask=curve_valid_mask,
            quantize=quantize,
        )
        decoded = self.decode_codes(
            encoded["codes"],
            curve_type_ids=curve_type_ids,
            curve_valid_mask=curve_valid_mask,
        )
        return {**encoded, **decoded}


class TypedFSQCodePredictor(nn.Module):
    """Map typed mapper hidden states to fixed-position FSQ token logits."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        layout: GeometryTokenLayout,
        codebook_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.codebook_size = int(codebook_size)
        self.execution_slot_embed = nn.Parameter(torch.empty(layout.execution_tokens, hidden_dim))
        self.plane_slot_embed = nn.Parameter(torch.empty(layout.plane_tokens, hidden_dim))
        self.bbox_slot_embed = nn.Parameter(torch.empty(layout.bbox_tokens, hidden_dim))
        self.curve_slot_embed = nn.Parameter(torch.empty(layout.curve_tokens_per_slot, hidden_dim))
        for parameter in (
            self.execution_slot_embed,
            self.plane_slot_embed,
            self.bbox_slot_embed,
            self.curve_slot_embed,
        ):
            nn.init.normal_(parameter, std=0.02)
        self.execution_head = _mlp(hidden_dim, hidden_dim, self.codebook_size, dropout)
        self.plane_head = _mlp(hidden_dim, hidden_dim, self.codebook_size, dropout)
        self.bbox_head = _mlp(hidden_dim, hidden_dim, self.codebook_size, dropout)
        self.curve_head = _mlp(hidden_dim, hidden_dim, self.codebook_size, dropout)

    @staticmethod
    def _expand_slots(hidden: torch.Tensor, slot_embedding: torch.Tensor) -> torch.Tensor:
        return hidden.unsqueeze(1) + slot_embedding.unsqueeze(0).to(hidden.dtype)

    def forward(
        self,
        *,
        exec_hidden: torch.Tensor,
        plane_hidden: torch.Tensor,
        bbox_hidden: torch.Tensor,
        curve_hidden: torch.Tensor,
    ) -> torch.Tensor:
        batch, slots, _ = curve_hidden.shape
        if slots != self.layout.curve_slots:
            raise ValueError(f"Expected {self.layout.curve_slots} curve slots, got {slots}")
        execution_logits = self.execution_head(
            self._expand_slots(exec_hidden, self.execution_slot_embed)
        )
        plane_logits = self.plane_head(self._expand_slots(plane_hidden, self.plane_slot_embed))
        bbox_logits = self.bbox_head(self._expand_slots(bbox_hidden, self.bbox_slot_embed))
        curve_hidden = curve_hidden.unsqueeze(2) + self.curve_slot_embed.view(1, 1, -1, curve_hidden.shape[-1])
        curve_logits = self.curve_head(curve_hidden).reshape(
            batch,
            self.layout.curve_slots * self.layout.curve_tokens_per_slot,
            self.codebook_size,
        )
        return torch.cat([execution_logits, plane_logits, bbox_logits, curve_logits], dim=1)


def masked_fsq_cross_entropy(
    logits: torch.Tensor,
    target_indices: torch.Tensor,
    token_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.shape[:-1] != target_indices.shape or target_indices.shape != token_mask.shape:
        raise ValueError(
            "FSQ CE shape mismatch: "
            f"logits={tuple(logits.shape)}, targets={tuple(target_indices.shape)}, mask={tuple(token_mask.shape)}"
        )
    active = token_mask.bool()
    if not bool(active.any().item()):
        zero = logits.sum() * 0.0
        return zero, zero
    active_logits = logits.float()[active]
    active_targets = target_indices.long()[active]
    loss = F.cross_entropy(active_logits, active_targets)
    accuracy = (active_logits.argmax(dim=-1) == active_targets).float().mean()
    return loss, accuracy
