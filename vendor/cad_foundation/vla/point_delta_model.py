"""Sequential point-only CAD-VLA policy.

The model follows the causal CAD decision order:

1. Qwen predicts the high-level operation.
2. The operation conditions extent prediction and point-region localization.
3. The selected current/goal regions condition geometric parameter recovery.

This avoids three independent heads competing over an unconditioned shared
latent while retaining differentiable, end-to-end training.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
from cad_foundation.vla.qwen_model import (
    ModalityProjector,
    MultimodalResampler,
    RMSNorm,
    _apply_lora,
    _load_qwen_backbone,
    _unfreeze_top_decoder_layers,
)
from cad_foundation.vla.sonata_encoder import SonataPointEncoder


class TinyPlanningBackbone(nn.Module):
    """Small causal-prefix stand-in used only for local integration tests."""

    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=int(hidden_size),
            use_cache=False,
            model_type="tiny_point_delta",
            num_hidden_layers=1,
        )
        self.embedding = nn.Embedding(int(vocab_size), int(hidden_size))
        self.network = nn.Sequential(
            nn.LayerNorm(int(hidden_size)),
            nn.Linear(int(hidden_size), int(hidden_size)),
            nn.GELU(),
            nn.Linear(int(hidden_size), int(hidden_size)),
        )

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def forward(self, *, inputs_embeds: torch.Tensor, **_: Any) -> SimpleNamespace:
        cumulative = torch.cumsum(inputs_embeds, dim=1)
        divisor = torch.arange(
            1,
            inputs_embeds.shape[1] + 1,
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        ).view(1, -1, 1)
        return SimpleNamespace(last_hidden_state=self.network(cumulative / divisor))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


class BidirectionalPointDeltaBlock(nn.Module):
    """Cross-attend current and goal points before action prediction."""

    def __init__(self, dim: int, heads: int, dropout: float, mlp_ratio: float) -> None:
        super().__init__()
        self.current_norm = nn.LayerNorm(dim)
        self.goal_norm = nn.LayerNorm(dim)
        self.current_to_goal = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.goal_to_current = nn.MultiheadAttention(
            dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.current_ffn_norm = nn.LayerNorm(dim)
        self.goal_ffn_norm = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio))
        self.current_ffn = FeedForward(dim, hidden, dropout)
        self.goal_ffn = FeedForward(dim, hidden, dropout)

    def forward(
        self,
        current: torch.Tensor,
        goal: torch.Tensor,
        current_mask: torch.Tensor,
        goal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized_current = self.current_norm(current)
        normalized_goal = self.goal_norm(goal)
        current_delta, _ = self.current_to_goal(
            normalized_current,
            normalized_goal,
            normalized_goal,
            key_padding_mask=~goal_mask.bool(),
            need_weights=False,
        )
        goal_delta, _ = self.goal_to_current(
            normalized_goal,
            normalized_current,
            normalized_current,
            key_padding_mask=~current_mask.bool(),
            need_weights=False,
        )
        current = current + current_delta
        goal = goal + goal_delta
        current = current + self.current_ffn(self.current_ffn_norm(current))
        goal = goal + self.goal_ffn(self.goal_ffn_norm(goal))
        current = current * current_mask.unsqueeze(-1).to(current.dtype)
        goal = goal * goal_mask.unsqueeze(-1).to(goal.dtype)
        return current, goal


class ActionConditionedLocationDecoder(nn.Module):
    """Use the predicted action as the query for current/goal point selection."""

    def __init__(self, qwen_dim: int, point_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.action_to_point = nn.Sequential(
            RMSNorm(qwen_dim),
            nn.Linear(qwen_dim, point_dim),
        )
        self.removed_query = nn.Parameter(torch.randn(1, 1, point_dim) * 0.02)
        self.added_query = nn.Parameter(torch.randn(1, 1, point_dim) * 0.02)
        self.query_norm = nn.LayerNorm(point_dim)
        self.point_norm = nn.LayerNorm(point_dim)
        self.current_attention = nn.MultiheadAttention(
            point_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.goal_attention = nn.MultiheadAttention(
            point_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.current_key = nn.Linear(point_dim, point_dim, bias=False)
        self.goal_key = nn.Linear(point_dim, point_dim, bias=False)
        self.query_projection = nn.Linear(point_dim, point_dim, bias=False)
        self.output_norm = nn.LayerNorm(point_dim)

    def forward(
        self,
        action_context: torch.Tensor,
        current: torch.Tensor,
        goal: torch.Tensor,
        current_mask: torch.Tensor,
        goal_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = action_context.shape[0]
        action = self.action_to_point(action_context).unsqueeze(1)
        current_query = self.removed_query.expand(batch_size, -1, -1) + action
        goal_query = self.added_query.expand(batch_size, -1, -1) + action
        current_attended, _ = self.current_attention(
            self.query_norm(current_query),
            self.point_norm(current),
            self.point_norm(current),
            key_padding_mask=~current_mask.bool(),
            need_weights=False,
        )
        goal_attended, _ = self.goal_attention(
            self.query_norm(goal_query),
            self.point_norm(goal),
            self.point_norm(goal),
            key_padding_mask=~goal_mask.bool(),
            need_weights=False,
        )
        current_query = self.output_norm(current_query + current_attended)
        goal_query = self.output_norm(goal_query + goal_attended)
        current_logits = torch.einsum(
            "bnd,bqd->bn",
            self.current_key(current),
            self.query_projection(current_query),
        ) / math.sqrt(current.shape[-1])
        goal_logits = torch.einsum(
            "bnd,bqd->bn",
            self.goal_key(goal),
            self.query_projection(goal_query),
        ) / math.sqrt(goal.shape[-1])
        current_logits = current_logits.masked_fill(~current_mask.bool(), -1.0e4)
        goal_logits = goal_logits.masked_fill(~goal_mask.bool(), -1.0e4)

        current_probability = torch.sigmoid(current_logits) * current_mask.to(current_logits.dtype)
        goal_probability = torch.sigmoid(goal_logits) * goal_mask.to(goal_logits.dtype)
        current_pool = (
            current * current_probability.unsqueeze(-1)
        ).sum(dim=1) / current_probability.sum(dim=1, keepdim=True).clamp_min(1.0e-6)
        goal_pool = (
            goal * goal_probability.unsqueeze(-1)
        ).sum(dim=1) / goal_probability.sum(dim=1, keepdim=True).clamp_min(1.0e-6)
        return {
            "current_change_logits": current_logits,
            "goal_change_logits": goal_logits,
            "current_region": current_pool,
            "goal_region": goal_pool,
            "current_location_query": current_query[:, 0],
            "goal_location_query": goal_query[:, 0],
        }


class ConditionalGeometryDecoder(nn.Module):
    """Recover precise action geometry after action and region selection."""

    def __init__(
        self,
        qwen_dim: int,
        point_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.region_projector = nn.Sequential(
            nn.LayerNorm(point_dim * 2),
            nn.Linear(point_dim * 2, qwen_dim),
            nn.GELU(),
        )
        self.network = nn.Sequential(
            RMSNorm(qwen_dim),
            nn.Linear(qwen_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, qwen_dim),
            nn.GELU(),
            RMSNorm(qwen_dim),
        )
        self.axis_head = nn.Linear(qwen_dim, 3)
        self.origin_head = nn.Linear(qwen_dim, 3)
        self.distance_head = nn.Linear(qwen_dim, 1)
        self.distance_log_scale_head = nn.Linear(qwen_dim, 1)
        self.taper_head = nn.Linear(qwen_dim, 1)
        self.primitive_head = nn.Linear(qwen_dim, 2)

    def reset_output_biases(self) -> None:
        nn.init.zeros_(self.distance_head.weight)
        nn.init.constant_(self.distance_head.bias, -2.0)
        nn.init.zeros_(self.distance_log_scale_head.weight)
        nn.init.constant_(self.distance_log_scale_head.bias, -1.5)

    def forward(
        self,
        action_context: torch.Tensor,
        current_region: torch.Tensor,
        goal_region: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        region = self.region_projector(torch.cat([current_region, goal_region], dim=-1))
        hidden = self.network(action_context + region)
        raw_axis = self.axis_head(hidden)
        axis = F.normalize(raw_axis, dim=-1, eps=1.0e-6)
        return {
            "geometry_hidden": hidden,
            "axis": axis,
            "origin": self.origin_head(hidden),
            "distance": F.softplus(self.distance_head(hidden)).squeeze(-1),
            "distance_log_scale": self.distance_log_scale_head(hidden).squeeze(-1).clamp(-6.0, 3.0),
            "taper": self.taper_head(hidden).squeeze(-1),
            "primitive_logits": self.primitive_head(hidden),
        }


class QwenSonataPointDeltaPolicy(nn.Module):
    """Point-only CAD-VLA policy with sequential conditional decoding."""

    def __init__(
        self,
        cfg: dict[str, Any],
        vocab: FusionPointDeltaVocabulary,
        *,
        qwen_backbone: nn.Module | None = None,
        sonata_backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        backbone_cfg = dict(cfg.get("backbone") or {})
        backbone_type = str(backbone_cfg.get("type", "qwen")).lower()
        if qwen_backbone is not None:
            self.qwen = qwen_backbone
        elif backbone_type == "tiny":
            self.qwen = TinyPlanningBackbone(
                int(backbone_cfg.get("hidden_size", 64)),
                int(backbone_cfg.get("vocab_size", 8192)),
            )
        else:
            self.qwen = _load_qwen_backbone(backbone_cfg)
        if not hasattr(self.qwen, "config") or not hasattr(self.qwen.config, "hidden_size"):
            raise TypeError("Qwen backbone must expose config.hidden_size")
        self.qwen_dim = int(self.qwen.config.hidden_size)
        if hasattr(self.qwen.config, "use_cache"):
            self.qwen.config.use_cache = False
        if bool(backbone_cfg.get("freeze_base", True)):
            for parameter in self.qwen.parameters():
                parameter.requires_grad_(False)
        if backbone_type == "tiny" and bool((backbone_cfg.get("lora") or {}).get("enabled", False)):
            raise ValueError("The tiny debug backbone does not support LoRA")
        self.qwen = _apply_lora(self.qwen, backbone_cfg)
        self.train_top_layers = _unfreeze_top_decoder_layers(
            self.qwen,
            int(backbone_cfg.get("train_top_layers", 0)),
        )
        if bool(backbone_cfg.get("gradient_checkpointing", False)):
            enable = getattr(self.qwen, "gradient_checkpointing_enable", None)
            if callable(enable):
                try:
                    enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    enable()

        sonata_cfg = dict(cfg.get("sonata") or {})
        self.sonata = SonataPointEncoder(sonata_cfg, backbone=sonata_backbone)
        point_dim = int(cfg.get("point_hidden_dim", 384))
        dropout = float(cfg.get("dropout", 0.05))
        point_heads = int(cfg.get("point_num_heads", 8))
        self.point_projector = nn.Sequential(
            nn.LayerNorm(self.sonata.output_dim),
            nn.Linear(self.sonata.output_dim, point_dim),
            nn.GELU(),
            nn.LayerNorm(point_dim),
        )
        self.coordinate_embedding = nn.Sequential(
            nn.Linear(6, point_dim),
            nn.GELU(),
            nn.Linear(point_dim, point_dim),
        )
        self.surface_type_embedding = nn.Embedding(
            int(cfg.get("surface_type_count", 16)),
            point_dim,
        )
        self.current_type = nn.Parameter(torch.randn(1, 1, point_dim) * 0.02)
        self.goal_type = nn.Parameter(torch.randn(1, 1, point_dim) * 0.02)
        self.delta_blocks = nn.ModuleList(
            [
                BidirectionalPointDeltaBlock(
                    point_dim,
                    point_heads,
                    dropout,
                    float(cfg.get("point_mlp_ratio", 4.0)),
                )
                for _ in range(int(cfg.get("point_delta_depth", 2)))
            ]
        )

        resampler_cfg = cfg.get("multimodal_resampler") or {}
        self.point_resampler = MultimodalResampler(
            dim=point_dim,
            num_tokens=int(resampler_cfg.get("num_tokens", 32)),
            depth=int(resampler_cfg.get("depth", 2)),
            heads=int(resampler_cfg.get("num_heads", point_heads)),
            mlp_ratio=float(resampler_cfg.get("mlp_ratio", 4.0)),
            dropout=float(resampler_cfg.get("dropout", dropout)),
        )
        projector_cfg = cfg.get("projector") or {}
        self.point_to_qwen = ModalityProjector(
            point_dim,
            self.qwen_dim,
            int(projector_cfg.get("hidden_dim", max(point_dim * 2, self.qwen_dim // 2))),
            float(projector_cfg.get("gate_init", 0.10)),
        )
        self.context_begin = nn.Parameter(torch.randn(1, 1, self.qwen_dim) * 0.02)
        self.geometry_type = nn.Parameter(torch.randn(1, 1, self.qwen_dim) * 0.02)
        self.text_type = nn.Parameter(torch.randn(1, 1, self.qwen_dim) * 0.02)
        self.planner_query = nn.Parameter(torch.randn(1, 1, self.qwen_dim) * 0.02)

        self.operation_head = nn.Linear(self.qwen_dim, len(vocab.operations))
        self.operation_embedding = nn.Embedding(len(vocab.operations), self.qwen_dim)
        self.extent_transition = FeedForward(
            self.qwen_dim,
            int(cfg.get("decision_hidden_dim", self.qwen_dim * 2)),
            dropout,
        )
        self.extent_norm = RMSNorm(self.qwen_dim)
        self.extent_head = nn.Linear(self.qwen_dim, len(vocab.extent_types))
        self.extent_embedding = nn.Embedding(len(vocab.extent_types), self.qwen_dim)
        self.action_norm = RMSNorm(self.qwen_dim)

        self.location_decoder = ActionConditionedLocationDecoder(
            self.qwen_dim,
            point_dim,
            point_heads,
            dropout,
        )
        geometry_cfg = cfg.get("geometry_decoder") or {}
        self.geometry_decoder = ConditionalGeometryDecoder(
            self.qwen_dim,
            point_dim,
            int(geometry_cfg.get("hidden_dim", 1024)),
            float(geometry_cfg.get("dropout", dropout)),
        )
        self._initialize_policy_weights(
            float((cfg.get("initialization") or {}).get("std", 0.02))
        )
        self.geometry_decoder.reset_output_biases()

    def _initialize_policy_weights(self, std: float) -> None:
        """Initialize new adapters without touching pretrained backbones."""

        for name, module in self.named_modules():
            if name == "qwen" or name.startswith("qwen."):
                continue
            if name == "sonata" or name.startswith("sonata."):
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=float(std))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=float(std))
            elif isinstance(module, (nn.LayerNorm, RMSNorm)):
                weight = getattr(module, "weight", None)
                if weight is not None:
                    nn.init.ones_(weight)
                bias = getattr(module, "bias", None)
                if bias is not None:
                    nn.init.zeros_(bias)

    def train(self, mode: bool = True) -> "QwenSonataPointDeltaPolicy":
        super().train(mode)
        if self.sonata.freeze_backbone:
            self.sonata.backbone.eval()
        return self

    def _qwen_dtype(self) -> torch.dtype:
        return self.qwen.get_input_embeddings().weight.dtype

    @staticmethod
    def _condition_embedding(
        logits: torch.Tensor,
        embedding: nn.Embedding,
        targets: torch.Tensor | None,
        teacher_forcing_probability: float,
        *,
        hard_prediction: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probability = torch.softmax(logits.float(), dim=-1).to(embedding.weight.dtype)
        predicted_ids = logits.argmax(dim=-1)
        predicted = (
            embedding(predicted_ids)
            if hard_prediction
            else probability @ embedding.weight
        )
        if targets is None or teacher_forcing_probability <= 0.0:
            return predicted, predicted_ids
        ground_truth = embedding(targets)
        if teacher_forcing_probability >= 1.0:
            return ground_truth, predicted_ids
        use_ground_truth = (
            torch.rand((logits.shape[0], 1), device=logits.device)
            < float(teacher_forcing_probability)
        )
        return torch.where(use_ground_truth, ground_truth, predicted), predicted_ids

    def _encode_points(
        self,
        points: torch.Tensor,
        normals: torch.Tensor,
        surface_type_ids: torch.Tensor,
        mask: torch.Tensor,
        type_embedding: torch.Tensor,
    ) -> torch.Tensor:
        sonata = self.sonata(points, normals, mask).to(self.point_projector[1].weight.dtype)
        hidden = self.point_projector(sonata)
        hidden = hidden + self.coordinate_embedding(torch.cat([points, normals], dim=-1))
        hidden = hidden + self.surface_type_embedding(
            surface_type_ids.clamp(0, self.surface_type_embedding.num_embeddings - 1)
        )
        hidden = hidden + type_embedding
        return hidden * mask.unsqueeze(-1).to(hidden.dtype)

    def encode_context(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        point_mask = batch["point_mask"].bool()
        current = self._encode_points(
            batch["current_points"],
            batch["current_normals"],
            batch["current_surface_type_ids"],
            point_mask,
            self.current_type,
        )
        goal = self._encode_points(
            batch["goal_points"],
            batch["goal_normals"],
            batch["goal_surface_type_ids"],
            point_mask,
            self.goal_type,
        )
        for block in self.delta_blocks:
            current, goal = block(current, goal, point_mask, point_mask)
        point_context = torch.cat([current, goal], dim=1)
        point_context_mask = torch.cat([point_mask, point_mask], dim=1)
        compressed = self.point_resampler(point_context, point_context_mask)
        geometry_prefix = self.point_to_qwen(compressed) + self.geometry_type
        text = self.qwen.get_input_embeddings()(batch["text_ids"]) + self.text_type
        text_mask = batch["text_mask"].bool()
        batch_size = current.shape[0]
        prefix = torch.cat(
            [
                self.context_begin.expand(batch_size, -1, -1),
                text,
                geometry_prefix,
                self.planner_query.expand(batch_size, -1, -1),
            ],
            dim=1,
        )
        prefix_mask = torch.cat(
            [
                torch.ones((batch_size, 1), dtype=torch.bool, device=current.device),
                text_mask,
                torch.ones(geometry_prefix.shape[:2], dtype=torch.bool, device=current.device),
                torch.ones((batch_size, 1), dtype=torch.bool, device=current.device),
            ],
            dim=1,
        )
        return (
            prefix.to(self._qwen_dtype()),
            prefix_mask,
            current,
            goal,
            point_mask,
        )

    def encode_planner(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        prefix, prefix_mask, current, goal, point_mask = self.encode_context(batch)
        position_ids = prefix_mask.long().cumsum(dim=1) - 1
        position_ids = position_ids.masked_fill(~prefix_mask, 0)
        qwen_output = self.qwen(
            inputs_embeds=prefix,
            attention_mask=prefix_mask.long(),
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        hidden = (
            qwen_output.last_hidden_state
            if hasattr(qwen_output, "last_hidden_state")
            else qwen_output[0]
        )
        planner = hidden[:, -1].to(self.operation_head.weight.dtype)
        return {
            "planner_hidden": planner,
            "current_features": current,
            "goal_features": goal,
            "point_mask": point_mask,
            "operation_logits": self.operation_head(planner),
        }

    def decode_from_planner(
        self,
        encoded: dict[str, torch.Tensor],
        *,
        operation_targets: torch.Tensor | None = None,
        extent_targets: torch.Tensor | None = None,
        teacher_forcing_probability: float = 0.0,
        hard_conditioning: bool = True,
    ) -> dict[str, torch.Tensor]:
        planner = encoded["planner_hidden"]
        current = encoded["current_features"]
        goal = encoded["goal_features"]
        point_mask = encoded["point_mask"]
        operation_logits = encoded["operation_logits"]
        operation_context, operation_ids = self._condition_embedding(
            operation_logits,
            self.operation_embedding,
            operation_targets,
            teacher_forcing_probability,
            hard_prediction=hard_conditioning,
        )
        extent_hidden = self.extent_norm(
            planner + operation_context + self.extent_transition(planner + operation_context)
        )
        extent_logits = self.extent_head(extent_hidden)
        extent_context, extent_ids = self._condition_embedding(
            extent_logits,
            self.extent_embedding,
            extent_targets,
            teacher_forcing_probability,
            hard_prediction=hard_conditioning,
        )
        action_context = self.action_norm(planner + operation_context + extent_context)
        location = self.location_decoder(
            action_context,
            current,
            goal,
            point_mask,
            point_mask,
        )
        geometry = self.geometry_decoder(
            action_context,
            location["current_region"],
            location["goal_region"],
        )
        return {
            "planner_hidden": planner,
            "action_context": action_context,
            "operation_logits": operation_logits,
            "extent_logits": extent_logits,
            "operation_ids": operation_ids,
            "extent_ids": extent_ids,
            **location,
            **geometry,
        }

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        teacher_forcing_probability: float = 1.0,
        hard_conditioning: bool = False,
    ) -> dict[str, torch.Tensor]:
        encoded = self.encode_planner(batch)
        return self.decode_from_planner(
            encoded,
            operation_targets=batch.get("operation_target"),
            extent_targets=batch.get("extent_target"),
            teacher_forcing_probability=teacher_forcing_probability,
            hard_conditioning=hard_conditioning,
        )

    def backbone_info(self) -> dict[str, Any]:
        return {
            "qwen_model_type": str(getattr(self.qwen.config, "model_type", "unknown")),
            "qwen_hidden_size": self.qwen_dim,
            "qwen_layers": int(getattr(self.qwen.config, "num_hidden_layers", 0)),
            "qwen_train_top_layers": self.train_top_layers,
            "sonata_backend": self.sonata.backend,
            "sonata_output_dim": self.sonata.output_dim,
            "sonata_frozen": self.sonata.freeze_backbone,
            "sonata_force_fp32": self.sonata.force_fp32,
        }


def _focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    *,
    alpha: float,
    gamma: float,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    base = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    probability = torch.sigmoid(logits.float())
    probability_target = probability * targets + (1.0 - probability) * (1.0 - targets)
    alpha_target = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_target * (1.0 - probability_target).pow(gamma) * base
    weight = valid.float()
    if sample_weight is not None:
        weight = weight * sample_weight.float().unsqueeze(-1)
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


def _dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    probability = torch.sigmoid(logits.float()) * valid.float()
    target = targets.float() * valid.float()
    intersection = (probability * target).sum(dim=1)
    denominator = probability.sum(dim=1) + target.sum(dim=1)
    loss = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    if sample_weight is None:
        return loss.mean()
    weight = sample_weight.float()
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


def _masked_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    if not bool(valid.any().item()):
        return prediction.sum() * 0.0
    return F.smooth_l1_loss(prediction[valid].float(), target[valid].float())


def compute_point_delta_policy_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    *,
    operation_class_weights: torch.Tensor | None = None,
    extent_class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    point_mask = batch["point_mask"].bool()
    focal_alpha = float(cfg.get("mask_focal_alpha", 0.75))
    focal_gamma = float(cfg.get("mask_focal_gamma", 2.0))
    current_focal = _focal_bce(
        outputs["current_change_logits"],
        batch["current_change_target"],
        point_mask,
        alpha=focal_alpha,
        gamma=focal_gamma,
    )
    current_dice = _dice_loss(
        outputs["current_change_logits"],
        batch["current_change_target"],
        point_mask,
    )
    goal_weight = batch["goal_change_confidence"].clamp_min(
        float(cfg.get("goal_confidence_floor", 0.05))
    )
    goal_focal = _focal_bce(
        outputs["goal_change_logits"],
        batch["goal_change_target"],
        point_mask,
        alpha=focal_alpha,
        gamma=focal_gamma,
        sample_weight=goal_weight,
    )
    goal_dice = _dice_loss(
        outputs["goal_change_logits"],
        batch["goal_change_target"],
        point_mask,
        sample_weight=goal_weight,
    )

    operation = F.cross_entropy(
        outputs["operation_logits"].float(),
        batch["operation_target"].long(),
        weight=operation_class_weights,
        label_smoothing=float(cfg.get("operation_label_smoothing", 0.02)),
    )
    extent = F.cross_entropy(
        outputs["extent_logits"].float(),
        batch["extent_target"].long(),
        weight=extent_class_weights,
        label_smoothing=float(cfg.get("extent_label_smoothing", 0.02)),
    )

    axis_valid = batch["axis_valid"].bool()
    if axis_valid.any():
        cosine = torch.abs(
            (outputs["axis"][axis_valid].float() * batch["axis_target"][axis_valid].float()).sum(-1)
        ).clamp(0.0, 1.0)
        axis_loss = (1.0 - cosine).mean()
    else:
        axis_loss = outputs["axis"].sum() * 0.0
    origin_loss = _masked_smooth_l1(
        outputs["origin"],
        batch["origin_target"],
        batch["origin_valid"].bool(),
    )
    distance_valid = batch["distance_valid"].bool()
    distance_loss = _masked_smooth_l1(
        torch.log1p(outputs["distance"]),
        torch.log1p(batch["distance_target"].clamp_min(0.0)),
        distance_valid,
    )
    if distance_valid.any():
        error = (
            torch.log1p(outputs["distance"][distance_valid])
            - torch.log1p(batch["distance_target"][distance_valid])
        ).abs()
        scale = outputs["distance_log_scale"][distance_valid]
        distance_nll = (error * torch.exp(-scale) + scale).mean()
    else:
        distance_nll = outputs["distance_log_scale"].sum() * 0.0
    taper_loss = _masked_smooth_l1(
        outputs["taper"],
        batch["taper_target"],
        batch["taper_valid"].bool(),
    )

    losses = {
        "operation": operation,
        "extent": extent,
        "current_mask_focal": current_focal,
        "current_mask_dice": current_dice,
        "goal_mask_focal": goal_focal,
        "goal_mask_dice": goal_dice,
        "axis": axis_loss,
        "origin": origin_loss,
        "distance": distance_loss,
        "distance_nll": distance_nll,
        "taper": taper_loss,
    }
    total = sum(
        float(cfg.get(name, 1.0)) * value
        for name, value in losses.items()
    )

    with torch.no_grad():
        current_prediction = (
            torch.sigmoid(outputs["current_change_logits"]) >= 0.5
        ) & point_mask
        goal_prediction = (
            torch.sigmoid(outputs["goal_change_logits"]) >= 0.5
        ) & point_mask
        current_target = batch["current_change_target"].bool() & point_mask
        goal_target = batch["goal_change_target"].bool() & point_mask

        def mask_stats(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            true_positive = (prediction & target).sum().float()
            union = (prediction | target).sum().float()
            denominator = prediction.sum().float() + target.sum().float()
            iou = true_positive / union.clamp_min(1.0)
            f1 = 2.0 * true_positive / denominator.clamp_min(1.0)
            return iou, f1

        current_iou, current_f1 = mask_stats(current_prediction, current_target)
        goal_iou, goal_f1 = mask_stats(goal_prediction, goal_target)
        operation_correct = (
            outputs["operation_logits"].argmax(-1) == batch["operation_target"]
        ).sum().float()
        extent_correct = (
            outputs["extent_logits"].argmax(-1) == batch["extent_target"]
        ).sum().float()
        axis_cosine_sum = torch.tensor(0.0, device=total.device)
        if axis_valid.any():
            axis_cosine_sum = torch.abs(
                (
                    outputs["axis"][axis_valid].float()
                    * batch["axis_target"][axis_valid].float()
                ).sum(-1)
            ).sum()
        distance_relative_sum = torch.tensor(0.0, device=total.device)
        if distance_valid.any():
            distance_relative_sum = (
                (
                    outputs["distance"][distance_valid]
                    - batch["distance_target"][distance_valid]
                ).abs()
                / batch["distance_target"][distance_valid].abs().clamp_min(1.0e-6)
            ).sum()

    metrics = {
        "loss_total": total.detach(),
        **{f"loss_{name}": value.detach() for name, value in losses.items()},
        "samples": torch.tensor(float(batch["operation_target"].shape[0]), device=total.device),
        "operation_correct": operation_correct,
        "extent_correct": extent_correct,
        "current_mask_iou": current_iou,
        "current_mask_f1": current_f1,
        "goal_mask_iou": goal_iou,
        "goal_mask_f1": goal_f1,
        "axis_cosine_sum": axis_cosine_sum,
        "axis_count": axis_valid.sum().float(),
        "distance_relative_sum": distance_relative_sum,
        "distance_count": distance_valid.sum().float(),
        "current_positive_rate": current_target.float().mean(),
        "goal_positive_rate": goal_target.float().mean(),
        "predicted_current_positive_rate": current_prediction.float().mean(),
        "predicted_goal_positive_rate": goal_prediction.float().mean(),
    }
    return total, metrics
