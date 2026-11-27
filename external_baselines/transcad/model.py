"""Paper-based TransCAD hierarchy with a deterministic probability loop refiner.

Source: TransCAD, arXiv:2407.12702v2, sections 3/4 and appendix C.
See README.md for disclosed implementation choices and task adaptations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pointnet import PointNetPlusPlus

LOOP, EXTRUSION, EOS = 0, 1, 2


@dataclass(frozen=True)
class TransCADConfig:
    bins: int = 256
    max_steps: int = 16
    max_primitives: int = 16
    d_model: int = 256
    heads: int = 8
    decoder_layers: int = 4
    feedforward: int = 512
    dropout: float = 0.1
    npoints: tuple[int, ...] = (512, 256, 128, 16)
    radii: tuple[float, ...] = (0.1, 0.2, 0.4, 0.8)
    nsamples: tuple[int, ...] = (64, 64, 64, 32)
    point_channels: tuple[tuple[int, ...], ...] | None = (
        (32, 32, 64), (64, 64, 128), (128, 128, 256), (256, 256, 16))
    task_vocab: int = 31

    def __post_init__(self):
        if self.d_model % self.heads or min(self.max_steps, self.max_primitives) < 1 or self.bins < 2:
            raise ValueError("invalid sequence capacity, bins, or attention width")

    @classmethod
    def smoke(cls, **overrides) -> "TransCADConfig":
        values = dict(max_steps=5, max_primitives=4, d_model=32, heads=4,
                      decoder_layers=1, feedforward=64, dropout=0.0,
                      npoints=(16, 8, 4, 2), nsamples=(8, 8, 4, 2),
                      point_channels=((8, 8, 16), (16, 16, 24),
                                      (24, 24, 32), (32, 32, 32)))
        values.update(overrides)
        return cls(**values)


def _mlp(input_width: int, hidden_width: int, output_width: int, layers: int) -> nn.Sequential:
    modules: list[nn.Module] = []
    for i in range(layers):
        modules.append(nn.Linear(input_width if i == 0 else hidden_width,
                                 output_width if i == layers - 1 else hidden_width))
        if i != layers - 1:
            modules.append(nn.ReLU())
    return nn.Sequential(*modules)


def _decoder(config: TransCADConfig) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(
        config.d_model, config.heads, config.feedforward, config.dropout,
        batch_first=True, activation="relu")
    return nn.TransformerDecoder(layer, config.decoder_layers)


def _truncate_at_eos(types: Tensor) -> Tensor:
    # The first EOS and all following slots are EOS. No type is repaired.
    ended = (types == EOS).cumsum(-1) > 0
    return types.masked_fill(ended, EOS)


class TransCAD(nn.Module):
    """Nonautoregressive high-level/loop hierarchy and native 11-slot extrusion.

    Training explicitly passes target_types to route loop/extrusion features.
    sample never accepts targets and routes exclusively from predicted types.
    Loop queries attend jointly to every routed loop feature in the example.
    """
    def __init__(self, config: TransCADConfig | None = None):
        super().__init__()
        self.config = config or TransCADConfig()
        c = self.config
        self.point_encoder = PointNetPlusPlus(
            c.d_model, c.npoints, c.radii, c.nsamples, c.point_channels)
        # Current/goal role and optional fixed task words are task adaptations.
        self.cloud_role = nn.Parameter(torch.empty(2, c.d_model))
        self.point_position = nn.Linear(3, c.d_model)
        self.task_embedding = nn.Embedding(c.task_vocab, c.d_model, padding_idx=0)
        self.high_queries = nn.Parameter(torch.empty(c.max_steps, c.d_model))
        self.primitive_queries = nn.Parameter(
            torch.empty(c.max_steps * c.max_primitives, c.d_model))
        for parameter in (self.cloud_role, self.high_queries, self.primitive_queries):
            nn.init.normal_(parameter, std=0.02)
        self.high_decoder = _decoder(c)
        self.type_head = _mlp(c.d_model, c.d_model, 3, 3)
        self.loop_decoder = _decoder(c)
        self.loop_classifier = nn.Linear(c.d_model, 6 * (c.bins + 1))
        self.extrusion_decoder = _mlp(c.d_model, c.d_model, 11 * c.bins, 3)
        # Four unconstrained linear layers; no diffusion, flow, tanh, or clamp.
        self.loop_refiner = _mlp(c.d_model + 6 * (c.bins + 1), c.d_model, 6, 4)

    def encode_condition(self, current_points: Tensor, goal_points: Tensor,
                         task_tokens: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if current_points.shape[0] != goal_points.shape[0]:
            raise ValueError("current/goal batch sizes differ")
        current, current_xyz = self.point_encoder(current_points, return_xyz=True)
        goal, goal_xyz = self.point_encoder(goal_points, return_xyz=True)
        current = current + self.point_position(current_xyz) + self.cloud_role[0]
        goal = goal + self.point_position(goal_xyz) + self.cloud_role[1]
        memory = torch.cat((current, goal), dim=1)
        if task_tokens is not None:
            if task_tokens.ndim != 2 or task_tokens.shape[0] != memory.shape[0]:
                raise ValueError("task_tokens must have shape [B, words]")
            mask = task_tokens != 0
            words = self.task_embedding(task_tokens)
            language = (words * mask.unsqueeze(-1)).sum(1)
            language = language / mask.sum(1, keepdim=True).clamp_min(1)
            memory = memory + language.unsqueeze(1)
        return memory, memory.mean(1)

    def forward(self, current_points: Tensor, goal_points: Tensor, *,
                task_tokens: Tensor | None = None,
                target_types: Tensor | None = None) -> dict[str, Tensor]:
        c = self.config
        memory, condition = self.encode_condition(current_points, goal_points, task_tokens)
        batch = memory.shape[0]
        high = self.high_decoder(self.high_queries.unsqueeze(0).expand(batch, -1, -1), memory)
        type_logits = self.type_head(high)
        if target_types is None:
            routing = type_logits.argmax(-1)
        else:
            if target_types.shape != (batch, c.max_steps):
                raise ValueError("target_types must match [B, max_steps]")
            routing = target_types.to(device=high.device, dtype=torch.long)
            routing = routing.masked_fill(routing == -100, EOS)
            if not ((routing >= LOOP) & (routing <= EOS)).all():
                raise ValueError("invalid native high-level token")
        routing = _truncate_at_eos(routing)
        extrusion_logits = self.extrusion_decoder(high).view(batch, c.max_steps, 11, c.bins)
        loop_logits = high.new_zeros(batch, c.max_steps, c.max_primitives, 6, c.bins + 1)
        loop_offsets = high.new_zeros(batch, c.max_steps, c.max_primitives, 6)
        for b in range(batch):
            locations = (routing[b] == LOOP).nonzero(as_tuple=False).flatten()
            count = locations.numel()
            if count == 0:
                continue
            loop_memory = high[b:b + 1, locations]
            queries = self.primitive_queries[:count * c.max_primitives].unsqueeze(0)
            primitive = self.loop_decoder(queries, loop_memory)
            logits = self.loop_classifier(primitive).view(count, c.max_primitives, 6, c.bins + 1)
            probabilities = logits.softmax(-1)
            repeated_loop = loop_memory.squeeze(0).unsqueeze(1).expand(-1, c.max_primitives, -1)
            refiner_input = torch.cat((repeated_loop, probabilities.flatten(-2)), -1)
            loop_logits[b, locations] = logits
            # Regress normalized 2-D offsets; expose bin-unit geometry to the
            # common codec. The paper does not publish this numeric convention.
            loop_offsets[b, locations] = self.loop_refiner(refiner_input) * (c.bins - 1)
        quantized = loop_logits.argmax(-1)
        quantized = quantized.masked_fill(quantized == c.bins, -1)
        refined = quantized.to(high.dtype) + loop_offsets
        refined = torch.where(quantized >= 0, refined, refined.new_full((), -1))
        return dict(type_logits=type_logits, loop_logits=loop_logits,
                    extrusion_logits=extrusion_logits, loop_offsets=loop_offsets,
                    loop_coords_quantized=quantized, refined_loops=refined,
                    routed_types=routing, condition_embedding=condition,
                    high_embeddings=high)

    def loss(self, outputs: dict[str, Tensor], targets: dict[str, Tensor]) -> dict[str, Tensor]:
        """Four paper losses, equal weights, with explicit inactive-slot masks.

        Targets: types[B,H] (ignore=-100), loop_coords[B,H,P,6] (dummy=-1),
        loop_coords_float[B,H,P,6] in bin units, extrusion_params[B,H,11].
        Offset MSE is measured in normalized [0,1] sketch-coordinate units.
        Padded primitives in active loops learn an all-dummy coordinate vector;
        inactive high-level branches contribute no parameter losses.
        """
        c = self.config
        types = targets["types"].long()
        zero = outputs["high_embeddings"].sum() * 0
        valid_type = types != -100
        type_loss = (F.cross_entropy(outputs["type_logits"][valid_type], types[valid_type])
                     if valid_type.any() else zero)
        routing = _truncate_at_eos(types.masked_fill(~valid_type, EOS))
        if not torch.equal(outputs["routed_types"], routing):
            raise ValueError("training loss requires GT type routing in forward")
        loop_mask, ext_mask = routing == LOOP, routing == EXTRUSION
        loop_loss = refiner_loss = extrusion_loss = zero
        if loop_mask.any():
            quantized = targets["loop_coords"][loop_mask].long()
            if not ((quantized >= -1) & (quantized < c.bins)).all():
                raise ValueError("loop coordinate targets must be -1 or a valid bin")
            category = quantized.masked_fill(quantized < 0, c.bins)
            loop_loss = F.cross_entropy(outputs["loop_logits"][loop_mask].flatten(0, -2),
                                        category.flatten())
            float_target = targets["loop_coords_float"][loop_mask]
            coordinate_mask = quantized >= 0
            if coordinate_mask.any():
                base = outputs["loop_coords_quantized"][loop_mask].detach().to(float_target.dtype)
                target_offset = float_target - base
                refiner_loss = F.mse_loss(outputs["loop_offsets"][loop_mask][coordinate_mask] / (c.bins - 1),
                                         target_offset[coordinate_mask] / (c.bins - 1))
        if ext_mask.any():
            extrusion_loss = F.cross_entropy(outputs["extrusion_logits"][ext_mask].flatten(0, -2),
                                             targets["extrusion_params"][ext_mask].long().flatten())
        total = type_loss + loop_loss + extrusion_loss + refiner_loss
        return dict(loss=total, type_loss=type_loss, loop_loss=loop_loss,
                    extrusion_loss=extrusion_loss, refiner_loss=refiner_loss)

    @torch.no_grad()
    def sample(self, current_points: Tensor, goal_points: Tensor, *,
               task_tokens: Tensor | None = None) -> dict[str, Tensor]:
        """Free decode with predicted routing and deterministic loop refinement."""
        was_training = self.training
        self.eval()
        try:
            output = self(current_points, goal_points, task_tokens=task_tokens)
            quantized = output["loop_coords_quantized"].clone()
            refined = output["refined_loops"].clone()
            active_loops = output["routed_types"] == LOOP
            quantized[~active_loops] = -1
            refined[~active_loops] = -1
            # Primitive kinds are inferred from coordinates, never classified.
            padding = (quantized == -1).all(-1)
            ended = padding.cumsum(-1) > 0
            line = (quantized[..., 2:4] == -1).all(-1)
            circle = (quantized[..., :2] == quantized[..., 4:]).all(-1) & ~line
            kinds = torch.where(line, 0, torch.where(circle, 2, 1))
            kinds = kinds.masked_fill(ended | ~active_loops.unsqueeze(-1), -1)
            quantized[ended] = -1
            refined[ended] = -1
            extrusion = output["extrusion_logits"].argmax(-1)
            extrusion[output["routed_types"] != EXTRUSION] = -1
            return dict(types=output["routed_types"], loop_coords=refined,
                        loop_coords_quantized=quantized, primitive_kinds=kinds,
                        extrusion_params=extrusion,
                        condition_embedding=output["condition_embedding"])
        finally:
            self.train(was_training)
