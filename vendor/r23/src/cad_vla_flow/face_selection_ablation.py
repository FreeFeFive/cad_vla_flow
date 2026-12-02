"""Observation-only Skeleton models for the A--E face selection ablation.

A is the existing 8 x 192 resampler / geometry encoder / Direct Pointer.
B replaces the current and goal summaries by their 512 x 192 point features.
C uses the same dense path at 1088 channels, including all fusion attention.
D replaces only the pointer scorer with target-conditioned per-face attention.
E adds bidirectional, observation-derived change evidence to D's face reader.

The eight learned-summary differences are retained in every variant: their
queries are shared between the two surfaces. Unordered point arrays are NEVER
subtracted by index. The model constructs no Profile, parameter or next-state
heads and reads no target actions, positive masks or next-state observations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cad_vla_flow.action_contract import ActionSpace
from cad_vla_flow.causal_model import (
    DirectActionSkeletonTransformer,
    GeometryConditionEncoder,
    SurfaceTokenEncoder,
)
from cad_vla_flow.pointercad_brep import PointerCADBRepEncoder


def _clean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Remove padded values *before* projection, including NaN/Inf padding."""
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    return value.masked_fill(~mask.bool(), 0.0)


def _masked_softmax(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """FP32 softmax which also handles an entirely absent opposite surface."""
    scores = logits.float().masked_fill(~valid, torch.finfo(torch.float32).min)
    weights = scores.softmax(dim=-1) * valid.to(scores.dtype)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)


class DenseGeometryConditionEncoder(GeometryConditionEncoder):
    """Same fusion stack as A; only current/goal tokenization changes."""

    def forward(
        self,
        current_points: torch.Tensor,
        goal_points: torch.Tensor,
        current_summary: torch.Tensor,
        goal_summary: torch.Tensor,
        current_mask: torch.Tensor,
        goal_mask: torch.Tensor,
        entity_features: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entities = self.entity_project(_clean(entity_features, entity_mask))
        batch, current_count, _ = current_points.shape
        goal_count = goal_points.shape[1]
        # Resampler queries have semantic correspondence; sampled points do not.
        difference = goal_summary - current_summary
        memory = torch.cat(
            (self.cls.expand(batch, -1, -1), current_points, goal_points,
             difference, entities), dim=1,
        )
        counts = (1, current_count, goal_count, difference.shape[1], entities.shape[1])
        type_ids = torch.cat([
            torch.full((count,), kind, dtype=torch.long, device=memory.device)
            for count, kind in zip(counts, (0, 1, 2, 3, 0))
        ])[None]
        memory_mask = torch.cat((
            torch.ones((batch, 1), dtype=torch.bool, device=memory.device),
            current_mask.bool(), goal_mask.bool(),
            torch.ones(difference.shape[:2], dtype=torch.bool, device=memory.device),
            entity_mask.bool(),
        ), dim=1)
        memory = self.transformer(
            memory + self.type_embedding(type_ids),
            src_key_padding_mask=~memory_mask,
        )
        return _clean(self.norm(memory), memory_mask), memory_mask, entities


class ObservationChangeEvidence(nn.Module):
    """Bidirectional soft matching and geometry-derived change hints.

    The optional auxiliary target is a detached distance/normal mismatch
    estimate computed from current and goal only. It is not a true change mask
    and no correspondence or selected-face label is consumed here.
    """

    def __init__(self, dim: int, *, bandwidth: float = 0.05) -> None:
        super().__init__()
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("change_bandwidth must be finite and positive")
        self.bandwidth = float(bandwidth)
        self.match_projection = nn.Linear(dim, 64, bias=False)
        self.evidence_head = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))
        self.residual = nn.Sequential(
            nn.Linear(dim * 2 + 6, dim), nn.GELU(), nn.LayerNorm(dim),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def _direction(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        source_xyz: torch.Tensor,
        target_xyz: torch.Tensor,
        source_normal: torch.Tensor,
        target_normal: torch.Tensor,
        source_mask: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = F.normalize(self.match_projection(source).float(), dim=-1)
        key = F.normalize(self.match_projection(target).float(), dim=-1)
        distance = torch.cdist(source_xyz.float(), target_xyz.float())
        valid = source_mask[:, :, None] & target_mask[:, None, :]
        score = torch.bmm(query, key.transpose(1, 2)) / 0.1 - distance / self.bandwidth
        matching = _masked_softmax(score, valid)
        matched = torch.bmm(matching.to(target.dtype), target)
        normals = F.normalize(source_normal.float(), dim=-1, eps=1.0e-6)
        other_normals = F.normalize(target_normal.float(), dim=-1, eps=1.0e-6)
        normal_agreement = torch.bmm(normals, other_normals.transpose(1, 2)).clamp(-1, 1)
        nearest_distance, nearest_index = distance.masked_fill(~valid, float("inf")).min(dim=-1)
        opposite_exists = target_mask.any(dim=1)[:, None].expand_as(source_mask)
        nearest_distance = torch.where(opposite_exists, nearest_distance, torch.zeros_like(nearest_distance))
        nearest_distance = _clean(nearest_distance, source_mask)
        nearest_normal = normal_agreement.gather(-1, nearest_index[..., None]).squeeze(-1)
        nearest_normal = torch.where(opposite_exists, nearest_normal, torch.zeros_like(nearest_normal))
        evidence = torch.stack((
            torch.log1p(nearest_distance / self.bandwidth),
            torch.log1p((matching * distance).sum(-1) / self.bandwidth),
            ((1.0 - normal_agreement) * matching).sum(-1) * 0.5,
            (source.float() - matched.float()).square().mean(-1),
            matching.amax(dim=-1),
            (~opposite_exists).float(),
        ), dim=-1)
        evidence = _clean(evidence, source_mask)
        logits = self.evidence_head(evidence.to(source.dtype)).squeeze(-1)
        # Nonzero uncertainty remains possible even with good nearest matches;
        # this is only weak, observation-derived supervision, not a CAD oracle.
        pseudo_target = 1.0 - torch.exp(-nearest_distance / self.bandwidth) * (
            (nearest_normal + 1.0) * 0.5
        )
        pseudo_target = torch.where(opposite_exists, pseudo_target, torch.ones_like(pseudo_target))
        pseudo_target = _clean(pseudo_target.clamp(0, 1).detach(), source_mask)
        residual = self.residual(torch.cat((source, source - matched, evidence.to(source.dtype)), -1))
        residual = residual * self.residual_scale.tanh()
        return _clean(residual, source_mask), _clean(logits, source_mask), pseudo_target

    def forward(
        self,
        current: torch.Tensor,
        goal: torch.Tensor,
        current_xyz: torch.Tensor,
        goal_xyz: torch.Tensor,
        current_normal: torch.Tensor,
        goal_normal: torch.Tensor,
        current_mask: torch.Tensor,
        goal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        left = self._direction(current, goal, current_xyz, goal_xyz, current_normal,
                               goal_normal, current_mask, goal_mask)
        right = self._direction(goal, current, goal_xyz, current_xyz, goal_normal,
                                current_normal, goal_mask, current_mask)
        residual = torch.cat((left[0], right[0]), 1)
        logits = torch.cat((left[1], right[1]), 1)
        targets = torch.cat((left[2], right[2]), 1)
        mask = torch.cat((current_mask, goal_mask), 1)
        loss = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
        auxiliary_loss = (loss * mask).sum() / mask.sum().clamp_min(1)
        return residual, logits, auxiliary_loss


class TargetConditionedFaceScorer(nn.Module):
    """Every current entity reads the contextualized current/goal point tokens."""

    def __init__(self, dim: int, *, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.query_norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.relative_bias = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, heads))
        self.change_bias = nn.Linear(1, heads, bias=False)
        self.output = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.score = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1),
        )

    @staticmethod
    def relative_geometry(
        points: torch.Tensor,
        normals: torch.Tensor,
        entity_features: torch.Tensor,
    ) -> torch.Tensor:
        """Use the normalized dataset.aggregate_face_entities schema.

        xyz = features[0:3], normal = [3:6], surface type / 32 = [10].
        Type 0 is a planar BRep face, and type 31 marks XY/YZ/XZ references.
        Curves/surfaces with varying normals get center distance only; their
        stored mean normal is never treated as a global supporting plane.
        Local u/v are a deterministic tangent basis, NOT CAD UV parameters.
        """
        if entity_features.shape[-1] < 11:
            raise ValueError("per-face scoring requires the >=11-channel entity feature schema")
        center = entity_features[..., :3].float()
        normal = F.normalize(entity_features[..., 3:6].float(), dim=-1, eps=1.0e-6)
        kind = (entity_features[..., 10].float() * 32).round().long()
        construction = kind.eq(31)
        planar = kind.eq(0) | construction
        normal_valid = entity_features[..., 3:6].float().norm(dim=-1) > 1.0e-6
        planar = planar & normal_valid
        reference = F.one_hot(normal.abs().argmin(dim=-1), num_classes=3).float()
        u = F.normalize(torch.cross(normal, reference, dim=-1), dim=-1, eps=1.0e-6)
        v = torch.cross(normal, u, dim=-1)
        delta = points[:, None].float() - center[:, :, None]
        signed = (delta * normal[:, :, None]).sum(-1) * planar[..., None]
        local_u = (delta * u[:, :, None]).sum(-1) * planar[..., None]
        local_v = (delta * v[:, :, None]).sum(-1) * planar[..., None]
        cosine = (F.normalize(normals.float(), dim=-1, eps=1.0e-6)[:, None]
                  * normal[:, :, None]).sum(-1) * planar[..., None]
        return torch.stack((
            signed, signed.abs(), local_u, local_v, delta.norm(dim=-1), cosine,
            planar[..., None].expand_as(signed).float(),
            construction[..., None].expand_as(signed).float(),
        ), -1)

    def forward(
        self,
        contextual_entities: torch.Tensor,
        entities: torch.Tensor,
        point_memory: torch.Tensor,
        point_mask: torch.Tensor,
        xyz: torch.Tensor,
        normals: torch.Tensor,
        entity_features: torch.Tensor,
        entity_mask: torch.Tensor,
        change_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, count, dim = entities.shape
        point_count = point_memory.shape[1]
        query = self.query_norm(contextual_entities + entities)
        q = self.query(query).reshape(batch, count, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(point_memory).reshape(batch, point_count, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(point_memory).reshape(batch, point_count, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
        relations = self.relative_geometry(xyz, normals, entity_features)
        bias = self.relative_bias(relations.to(query.dtype)).permute(0, 3, 1, 2)
        scores = scores + bias.float()
        if change_logits is not None:
            # A finite additive bias plus a residual path: no point is dropped
            # because the change detector was uncertain or wrong.
            scores = scores + self.change_bias(change_logits.sigmoid()[..., None].to(query.dtype)).permute(0, 2, 1)[:, :, None].float()
        valid = point_mask[:, None, None, :] & entity_mask[:, None, :, None]
        weights = self.dropout(_masked_softmax(scores, valid)).to(v.dtype)
        attended = torch.matmul(weights, v).transpose(1, 2).reshape(batch, count, dim)
        updated = self.norm(query + self.dropout(self.output(attended)))
        logits = self.score(torch.cat((query, updated), -1)).squeeze(-1)
        return logits.masked_fill(~entity_mask, float("-inf"))


class FaceSelectionAblationModel(nn.Module):
    """Skeleton-only A--E experiment model; see module docstring for contrasts."""

    def __init__(
        self,
        model_config: dict[str, Any],
        action_space: ActionSpace,
        variant: str,
        dense_parent: str = "B",
    ) -> None:
        super().__init__()
        self.variant = str(variant).upper()
        self.dense_parent = str(dense_parent).upper()
        if self.variant not in "ABCDE" or len(self.variant) != 1:
            raise ValueError("variant must be A, B, C, D or E")
        if self.dense_parent not in ("B", "C"):
            raise ValueError("dense_parent must be B or C")
        if int(model_config.get("hidden_dim", 192)) != 192:
            raise ValueError("the A/B baseline hidden_dim must be 192; C is widened internally")
        if int(model_config.get("num_state_tokens", 8)) != 8:
            raise ValueError("the controlled experiment requires 8 baseline summary tokens")
        cfg = dict(model_config)
        self.action_space = action_space
        self.hidden_dim = 1088 if self.variant == "C" or (
            self.variant in ("D", "E") and self.dense_parent == "C"
        ) else 192
        self.num_heads = 16 if self.hidden_dim == 1088 else int(cfg.get("num_heads", 6))
        if self.num_heads != (16 if self.hidden_dim == 1088 else 6):
            raise ValueError("the controlled experiment uses 6 heads at 192 and 16 heads at 1088")
        self.num_state_tokens = 8
        self.dropout_probability = float(cfg.get("dropout", 0.05))
        self.initialization_seed = int(cfg.get("ablation_init_seed", 20260909))
        sonata_cfg = dict(cfg.get("sonata") or {"backend": "tiny", "output_dim": 1088})
        if int(sonata_cfg.get("output_dim", 1088)) != 1088:
            raise ValueError("all ablations require the same 1088-channel Sonata output")
        sonata_cfg.update(freeze=True, train_last_stages=0)
        with torch.random.fork_rng(devices=[]):
            # These modules are constructed on CPU. torch.manual_seed would
            # also overwrite CUDA/MPS RNGs not covered by fork_rng(devices=[]).
            torch.random.default_generator.manual_seed(self.initialization_seed + 11)
            self.surface_encoder = SurfaceTokenEncoder(
                sonata_cfg, hidden_dim=192, num_tokens=8, heads=6,
                dropout=self.dropout_probability,
            )
        if self.surface_encoder.backbone.output_dim != 1088:
            raise ValueError("Sonata backbone output_dim must be 1088")
        if self.hidden_dim == 1088:
            # Build the canonical-width object first to keep identical frozen
            # backbone initialization, then widen *all* trainable surface ops.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.initialization_seed + 12)
                self.surface_encoder.project = nn.Sequential(
                    nn.Linear(1088, 1088), nn.GELU(), nn.LayerNorm(1088),
                )
                self.surface_encoder.queries = nn.Parameter(torch.randn(1, 8, 1088) * 0.02)
                self.surface_encoder.resampler = nn.MultiheadAttention(
                    1088, 16, dropout=self.dropout_probability, batch_first=True,
                )
                self.surface_encoder.norm = nn.LayerNorm(1088)
        brep = cfg.get("pointer_brep_encoder") or {}
        if not isinstance(brep, Mapping) or not brep.get("enabled", True):
            raise ValueError("the ablation requires enabled Pointer-CAD BRep encoding")
        if brep.get("architecture", "pointercad_uvnet_edge_gnn_v1") != "pointercad_uvnet_edge_gnn_v1":
            raise ValueError("the ablation requires pointercad_uvnet_edge_gnn_v1")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.initialization_seed + 23)
            self.pointer_brep_encoder = PointerCADBRepEncoder(
                hidden_dim=192, graph_layers=int(brep.get("graph_layers", 2)),
                edge_attention_heads=int(brep.get("edge_attention_heads", 8)),
                dropout=float(brep.get("decoder_dropout", 0.3)),
            )
        if self.hidden_dim == 1088:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.initialization_seed + 24)
                output_layer = nn.Linear(256, 1088)
                nn.init.kaiming_uniform_(output_layer.weight)
                nn.init.zeros_(output_layer.bias)
                self.pointer_brep_encoder.face_decoder.network[-1] = output_layer
                self.pointer_brep_encoder.standard_plane_feature = nn.Parameter(torch.randn(3, 1088))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.initialization_seed + 37)
            condition_cls = GeometryConditionEncoder if self.variant == "A" else DenseGeometryConditionEncoder
            self.condition_encoder = condition_cls(
                hidden_dim=self.hidden_dim, entity_feature_dim=self.hidden_dim,
                depth=int(cfg.get("condition_depth", 2)), heads=self.num_heads,
                dropout=self.dropout_probability,
            )
        skeleton = cfg.get("skeleton_flow") or {}
        if skeleton.get("architecture", "transformer_base_direct") != "transformer_base_direct":
            raise ValueError("the A--E ablation requires transformer_base_direct")
        decoder_dim = int(skeleton.get("model_dim", 512))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.initialization_seed + 47)
            self.skeleton_flow = DirectActionSkeletonTransformer(
                action_space, hidden_dim=192, model_dim=decoder_dim,
                depth=int(skeleton.get("num_layers", 6)), heads=int(skeleton.get("num_heads", 8)),
                feedforward_dim=int(skeleton.get("feedforward_dim", 2048)),
                dropout=float(skeleton.get("dropout", self.dropout_probability)),
                initialization=str(skeleton.get("initialization", "independent_xavier_v1")),
            )
        if self.hidden_dim == 1088:
            # Only interfaces change width. Identically-shaped decoder and op
            # head weights retain the same initialization in A/B/C/D/E.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.initialization_seed + 48)
                self.skeleton_flow.input_dim = 1088
                for name, in_dim, out_dim in (
                    ("memory_projection", 1088, decoder_dim),
                    ("entity_projection", 1088, decoder_dim),
                    ("output_projection", decoder_dim, 1088),
                ):
                    module = nn.Linear(in_dim, out_dim)
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
                    setattr(self.skeleton_flow, name, module)
        self.face_scorer: TargetConditionedFaceScorer | None = None
        self.change_encoder: ObservationChangeEvidence | None = None
        if self.variant in ("D", "E"):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.initialization_seed + 59)
                self.face_scorer = TargetConditionedFaceScorer(
                    self.hidden_dim, heads=self.num_heads, dropout=self.dropout_probability,
                )
        if self.variant == "E":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.initialization_seed + 71)
                self.change_encoder = ObservationChangeEvidence(
                    self.hidden_dim, bandwidth=float(cfg.get("change_bandwidth", 0.05)),
                )
        self.surface_encoder.backbone.requires_grad_(False)
        self.surface_encoder.backbone.eval()

    def prepare_for_execution(self, device: torch.device) -> None:
        self.surface_encoder.prepare_for_execution(device)
        self.surface_encoder.backbone.requires_grad_(False)
        self.surface_encoder.backbone.eval()

    def train(self, mode: bool = True) -> "FaceSelectionAblationModel":
        super().train(mode)
        self.surface_encoder.backbone.eval()
        return self

    def _surface(
        self, points: torch.Tensor, normals: torch.Tensor, mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if points.shape[1] == 0:
            raise ValueError("point arrays require at least one padded slot")
        # SurfaceTokenEncoder's MHA needs one safe key even for an absent
        # surface. This synthetic zero slot is masked out on the dense path.
        safe_mask = mask.clone()
        safe_mask[~mask.any(dim=1), 0] = True
        features, summary = self.surface_encoder(
            _clean(points, mask), _clean(normals, mask), safe_mask,
        )
        return _clean(features, mask), summary

    def _sample_encoded_surface(
        self, points: torch.Tensor, normals: torch.Tensor, mask: torch.Tensor,
        indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.surface_encoder.backbone(points, normals, mask)
        safe_indices = indices.clamp_min(0)
        valid = indices.ge(0) & mask.gather(1, safe_indices)
        selected = encoded.gather(1, safe_indices.unsqueeze(-1).expand(-1, -1, encoded.shape[-1]))
        safe_mask = valid.clone()
        safe_mask[~valid.any(dim=1), 0] = True
        features, summary = self.surface_encoder.summarize(_clean(selected, valid), safe_mask)
        return _clean(features, valid), summary, valid

    def forward(
        self, batch: Mapping[str, torch.Tensor], *,
        encoded_point_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        entity_mask = batch["entity_mask"].bool()
        pointer_mask = batch["pointer_mask"].bool() & entity_mask
        operation_mask = batch[
            "operation_executable_mask" if "operation_executable_mask" in batch else "operation_mask"
        ].bool()
        if not pointer_mask.any(dim=1).all():
            raise ValueError("every sample must have a legal support-face candidate")
        if not operation_mask.any(dim=1).all():
            raise ValueError("every sample must have a legal operation")
        current_mask = batch.get("current_point_mask", batch["point_mask"]).bool()
        goal_mask = batch.get("goal_point_mask", batch["point_mask"]).bool()
        current_xyz = _clean(batch["current_points"], current_mask)
        goal_xyz = _clean(batch["goal_points"], goal_mask)
        current_normals = _clean(batch["current_normals"], current_mask)
        goal_normals = _clean(batch["goal_normals"], goal_mask)
        if encoded_point_indices is None:
            current, current_summary = self._surface(current_xyz, current_normals, current_mask)
            goal, goal_summary = self._surface(goal_xyz, goal_normals, goal_mask)
        else:
            if self.variant != "C":
                raise ValueError("Post-Sonata sampling requires the dense R20-C frontend")
            current, current_summary, current_mask = self._sample_encoded_surface(
                current_xyz, current_normals, current_mask, encoded_point_indices[0],
            )
            goal, goal_summary, goal_mask = self._sample_encoded_surface(
                goal_xyz, goal_normals, goal_mask, encoded_point_indices[1],
            )
        face_mask = batch["pointercad_face_mask"].bool() & entity_mask
        edge_mask = batch["pointercad_edge_mask"].bool()
        # Exclude edges touching invalid face slots before the graph sees them.
        edge_faces = batch["pointercad_edge_faces"].long()
        safe_edge_faces = edge_faces.clamp(0, entity_mask.shape[1] - 1)
        endpoints_valid = face_mask.gather(1, safe_edge_faces.flatten(1)).reshape_as(edge_faces).all(-1)
        edge_mask = edge_mask & endpoints_valid & edge_faces.ge(0).all(-1) & edge_faces.lt(entity_mask.shape[1]).all(-1)
        device_type = current_xyz.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            pointer_entities, pointer_keys = self.pointer_brep_encoder(
                _clean(batch["pointercad_face_grids"].float(), face_mask), face_mask,
                _clean(batch["pointercad_edge_grids"].float(), edge_mask),
                safe_edge_faces, edge_mask, batch["pointercad_edge_reverse_index"], entity_mask,
            )
        if self.variant == "A":
            memory, memory_mask, entities = self.condition_encoder(
                current_summary, goal_summary, pointer_entities, entity_mask,
            )
            current_tokens, goal_tokens = current_summary, goal_summary
        else:
            memory, memory_mask, entities = self.condition_encoder(
                current, goal, current_summary, goal_summary, current_mask, goal_mask,
                pointer_entities, entity_mask,
            )
            current_tokens, goal_tokens = current, goal
        output = self.skeleton_flow(
            memory, memory_mask, entities, pointer_keys, pointer_mask, operation_mask,
        )
        diagnostics = {
            "variant": self.variant,
            "dense_parent": self.dense_parent if self.variant in ("D", "E") else None,
            "point_token_count": int(current_tokens.shape[1]),
            "point_feature_dim": self.hidden_dim,
            "current_token_shape": list(current_tokens.shape),
            "goal_token_shape": list(goal_tokens.shape),
            "memory_shape": list(memory.shape),
            "summary_difference_token_count": 8,
            "fusion_heads": self.num_heads,
            "face_conditioned": self.face_scorer is not None,
            "explicit_change": self.change_encoder is not None,
            "change_aux_target": "observation_distance_normal_pseudo_target" if self.change_encoder is not None else None,
        }
        if self.face_scorer is not None:
            point_count = current.shape[1] + goal.shape[1]
            point_memory = memory[:, 1:1 + point_count]
            change_logits = None
            if self.change_encoder is not None:
                residual, change_logits, auxiliary_loss = self.change_encoder(
                    current, goal, current_xyz, goal_xyz, current_normals, goal_normals,
                    current_mask, goal_mask,
                )
                point_memory = point_memory + residual
                output["change_logits"] = change_logits
                output["change_aux_loss"] = auxiliary_loss
            logits = self.face_scorer(
                memory[:, -entity_mask.shape[1]:], entities, point_memory,
                torch.cat((current_mask, goal_mask), 1),
                torch.cat((current_xyz, goal_xyz), 1), torch.cat((current_normals, goal_normals), 1),
                _clean(batch["entity_features"], entity_mask), entity_mask, change_logits,
            )
            output["pointer_logits"] = logits.masked_fill(~pointer_mask, float("-inf"))
        output["diagnostics"] = diagnostics
        return output
