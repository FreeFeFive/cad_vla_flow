"""Data-type routed MoE mapper for CAD inverse dynamics.

This variant keeps the process-structured memory/decoder from
ProcessPriorMapper, then routes hidden states by target data type:
discrete labels, topology/counts, continuous framework geometry, and
continuous curve parameters.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from cad_foundation.models.action_expert_router import ActionRoutedExpertMixer
from cad_foundation.models.brep_encoder import BRepGraphEncoder, BRepSetEncoder
from cad_foundation.models.feature_step_grammar import FeatureStepGrammarHead
from cad_foundation.models.multimodal_fusion import IntentEvidenceEncoder, MultimodalFusionMemory
from cad_foundation.models.process_prior_mapper import ProcessPriorMapper
from cad_foundation.models.process_prior_mapper_moe import (
    ContextSoftMoE,
    _aggregate_moe_debug,
    _group_config,
    _make_context,
)
from cad_foundation.models.profile_encoder import BBoxIRAutoEncoder, ProfileGeometryVQAutoEncoder, ProfileIRAutoEncoder
from cad_foundation.models.loop_topology_aux import LoopTopologyAuxHead
from cad_foundation.models.typed_continuous_decoders import PlacementDecoder, ProfileShapeDecoder
from cad_foundation.models.numerics import bounded_tensor
from cad_foundation.models.typed_tokenizers import (
    ContinuousGeometryTokenizer,
    DiscreteActionTokenizer,
    TopologyTokenizer,
)
from cad_foundation.models.typed_fsq_geometry import (
    TypedFSQCodePredictor,
    TypedFSQGeometryTokenizer,
)


def _finite_hidden(value: torch.Tensor, clip: float | None = None) -> torch.Tensor:
    # Kept as a compatibility wrapper.  Unlike V4 it never replaces NaN/Inf.
    return bounded_tensor(value, clip=clip)


def _finite_optional(value: torch.Tensor | None) -> torch.Tensor | None:
    return _finite_hidden(value) if isinstance(value, torch.Tensor) and value.is_floating_point() else value


def _sanitize_output_tree(value: Any) -> Any:
    # Historical name retained for compatibility.  V5 intentionally returns the
    # tree unchanged: NaN/Inf must propagate to the strict loss/optimizer checks.
    return value


def _select_condition_tensor(
    predicted: torch.Tensor | None,
    teacher: torch.Tensor | None,
    *,
    source: str,
    gt_probability: float,
    training: bool,
    use_gt_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Select GT/predicted conditioning without breaking mapper supervision.

    Teacher tensors are detached *only* at the conditioning boundary.  The
    tokenizer outputs themselves remain in the output tree and can still receive
    reconstruction/VQ losses.  In scheduled mode the selector is sampled per
    example and can be reused by global/slot-level tokens so one example never
    receives contradictory topology conditions.
    """

    source = str(source).strip().lower()
    if source not in {"gt", "pred", "scheduled"}:
        raise ValueError(f"Unknown typed conditioning source {source!r}; expected gt, pred, or scheduled")

    teacher_detached = teacher.detach() if isinstance(teacher, torch.Tensor) else None
    if source == "gt":
        return (teacher_detached if teacher_detached is not None else predicted), use_gt_mask
    if source == "pred" or not training:
        return (predicted if predicted is not None else teacher_detached), use_gt_mask
    if predicted is None:
        return teacher_detached, use_gt_mask
    if teacher_detached is None:
        return predicted, use_gt_mask

    probability = min(max(float(gt_probability), 0.0), 1.0)
    if use_gt_mask is None:
        mask_shape = (predicted.shape[0],) + (1,) * (predicted.ndim - 1)
        use_gt_mask = torch.rand(mask_shape, device=predicted.device) < probability
    else:
        while use_gt_mask.ndim < predicted.ndim:
            use_gt_mask = use_gt_mask.unsqueeze(-1)
    return torch.where(use_gt_mask, teacher_detached.to(predicted.dtype), predicted), use_gt_mask


class ProcessPriorMapperDTypeMoE(ProcessPriorMapper):
    """ProcessPriorMapper with fixed data-type MoE refiners before heads."""

    def __init__(
        self,
        *args: Any,
        dtype_moe_cfg: dict[str, Any] | None = None,
        profile_encoder_cfg: dict[str, Any] | None = None,
        bbox_encoder_cfg: dict[str, Any] | None = None,
        use_bbox_normalized_curve_params: bool = False,
        use_hierarchical_curve_conditioning: bool = False,
        curve_local_param_mode: str = "bbox_normalized",
        curve_normalized_residual_scale: float = 0.25,
        curve_relative_delta_scale: float = 1.5,
        curve_anchor_coordinate_scale: float = 10.0,
        bbox_tokenization_cfg: dict[str, Any] | None = None,
        curve_relative_tokenization_cfg: dict[str, Any] | None = None,
        bbox_geometry_calculator_cfg: dict[str, Any] | None = None,
        profile_geometry_vq_cfg: dict[str, Any] | None = None,
        typed_tokenizers_cfg: dict[str, Any] | None = None,
        typed_tokenized_v2_cfg: dict[str, Any] | None = None,
        typed_fsq_geometry_cfg: dict[str, Any] | None = None,
        typed_conditioning_cfg: dict[str, Any] | None = None,
        action_expert_router_cfg: dict[str, Any] | None = None,
        intent_evidence_cfg: dict[str, Any] | None = None,
        multimodal_fusion_cfg: dict[str, Any] | None = None,
        feature_step_grammar_cfg: dict[str, Any] | None = None,
        brep_encoder_cfg: dict[str, Any] | None = None,
        temporal_history_cfg: dict[str, Any] | None = None,
        class_keys: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        dtype_moe_cfg = dtype_moe_cfg or {}
        profile_encoder_cfg = profile_encoder_cfg or {}
        bbox_encoder_cfg = bbox_encoder_cfg or {}
        bbox_tokenization_cfg = bbox_tokenization_cfg or {}
        curve_relative_tokenization_cfg = curve_relative_tokenization_cfg or {}
        bbox_geometry_calculator_cfg = bbox_geometry_calculator_cfg or {}
        profile_geometry_vq_cfg = profile_geometry_vq_cfg or {}
        typed_tokenizers_cfg = typed_tokenizers_cfg or {}
        typed_tokenized_v2_cfg = typed_tokenized_v2_cfg or {}
        typed_fsq_geometry_cfg = typed_fsq_geometry_cfg or {}
        typed_conditioning_cfg = typed_conditioning_cfg or {}
        action_expert_router_cfg = action_expert_router_cfg or {}
        intent_evidence_cfg = intent_evidence_cfg or {}
        multimodal_fusion_cfg = multimodal_fusion_cfg or {}
        feature_step_grammar_cfg = feature_step_grammar_cfg or {}
        brep_encoder_cfg = brep_encoder_cfg or {}
        temporal_history_cfg = temporal_history_cfg or {}
        self.dtype_moe_cfg = dtype_moe_cfg
        self.use_bbox_normalized_curve_params = bool(use_bbox_normalized_curve_params)
        self.use_hierarchical_curve_conditioning = bool(use_hierarchical_curve_conditioning)
        self.curve_local_param_mode = str(curve_local_param_mode)
        self.curve_normalized_residual_scale = float(curve_normalized_residual_scale)
        self.curve_relative_delta_scale = float(curve_relative_delta_scale)
        self.curve_anchor_coordinate_scale = max(float(curve_anchor_coordinate_scale), 1.0e-6)
        self.bbox_tokenization_enabled = bool(bbox_tokenization_cfg.get("enabled", False))
        self.bbox_token_num_bins = int(bbox_tokenization_cfg.get("num_bins", 256))
        self.bbox_token_coordinate_scale = max(float(bbox_tokenization_cfg.get("coordinate_scale", 10.0)), 1.0e-6)
        self.bbox_token_center_range = tuple(float(v) for v in bbox_tokenization_cfg.get("center_range", [-4.0, 4.0]))
        self.bbox_token_size_range = tuple(float(v) for v in bbox_tokenization_cfg.get("size_range", [0.0, 4.0]))
        self.bbox_token_residual_scale = float(bbox_tokenization_cfg.get("residual_scale", 0.25))
        self.curve_relative_tokenization_enabled = bool(curve_relative_tokenization_cfg.get("enabled", False))
        self.curve_relative_token_num_bins = int(curve_relative_tokenization_cfg.get("num_bins", 256))
        self.curve_relative_token_residual_scale = float(
            curve_relative_tokenization_cfg.get("residual_scale", self.curve_normalized_residual_scale)
        )
        self.curve_relative_token_range_cfg = {
            "start": tuple(float(v) for v in curve_relative_tokenization_cfg.get("start_range", [0.0, 1.0])),
            "delta": tuple(float(v) for v in curve_relative_tokenization_cfg.get("delta_range", [-1.5, 1.5])),
            "center_offset": tuple(
                float(v) for v in curve_relative_tokenization_cfg.get("center_offset_range", [-1.5, 1.5])
            ),
            "radius": tuple(float(v) for v in curve_relative_tokenization_cfg.get("radius_range", [0.0, 1.5])),
        }
        self.bbox_geometry_calculator_enabled = bool(bbox_geometry_calculator_cfg.get("enabled", False))
        self.bbox_geometry_valid_threshold = float(bbox_geometry_calculator_cfg.get("valid_threshold", 0.5))
        self.bbox_geometry_padding_ratio = max(float(bbox_geometry_calculator_cfg.get("padding_ratio", 0.02)), 0.0)
        self.bbox_geometry_min_size = max(float(bbox_geometry_calculator_cfg.get("min_size", 1.0e-4)), 1.0e-6)
        self.bbox_geometry_residual_scale = max(float(bbox_geometry_calculator_cfg.get("residual_scale", 0.1)), 0.0)
        self.bbox_geometry_use_gt_valid_during_training = bool(
            bbox_geometry_calculator_cfg.get("use_gt_valid_during_training", False)
        )
        self.bbox_geometry_include_arc_extrema = bool(bbox_geometry_calculator_cfg.get("include_arc_extrema", True))
        type_indices = bbox_geometry_calculator_cfg.get("curve_type_indices", {})
        self.bbox_geometry_line_type_index = int(type_indices.get("line", 2))
        self.bbox_geometry_circle_type_index = int(type_indices.get("circle", 3))
        self.bbox_geometry_arc_type_index = int(type_indices.get("arc", 4))
        self.profile_geometry_vq_enabled = bool(profile_geometry_vq_cfg.get("enabled", False))
        self.profile_geometry_vq_use_decoded_geometry = bool(profile_geometry_vq_cfg.get("use_decoded_geometry", True))
        self.profile_geometry_vq: ProfileGeometryVQAutoEncoder | None = None
        self.profile_geometry_code_head: nn.Module | None = None
        self.typed_tokenizers_cfg = typed_tokenizers_cfg
        self.typed_tokenized_v2_cfg = typed_tokenized_v2_cfg
        self.typed_fsq_geometry_cfg = typed_fsq_geometry_cfg
        self.typed_conditioning_cfg = typed_conditioning_cfg
        self.typed_condition_source = str(typed_conditioning_cfg.get("source", "pred")).lower()
        self.typed_condition_gt_probability = float(typed_conditioning_cfg.get("gt_probability", 1.0))
        self.action_expert_router_cfg = action_expert_router_cfg
        self.action_expert_route_source = str(action_expert_router_cfg.get("route_source", "pred"))
        self.action_expert_gt_route_prob = float(action_expert_router_cfg.get("gt_route_prob", 0.5))
        self.intent_evidence_cfg = intent_evidence_cfg
        self.multimodal_fusion_cfg = multimodal_fusion_cfg
        self.feature_step_grammar_cfg = feature_step_grammar_cfg
        self.brep_encoder_enabled = bool(brep_encoder_cfg.get("enabled", False))
        self.brep_encoder_kind = str(brep_encoder_cfg.get("kind", "set")).lower()
        self.brep_fusion_mode = str(brep_encoder_cfg.get("fusion_mode", "grouped")).lower()
        self.brep_use_grouped_memory = bool(
            brep_encoder_cfg.get("use_grouped_memory", self.brep_fusion_mode != "early")
        )
        self.brep_use_goal = bool(brep_encoder_cfg.get("use_goal", True))
        self.brep_entity_memory = bool(brep_encoder_cfg.get("entity_memory", self.brep_encoder_kind == "graph"))
        self.brep_encoder: BRepSetEncoder | BRepGraphEncoder | None = None
        self.brep_source_embed: nn.Embedding | None = None
        self.brep_delta_proj: nn.Module | None = None
        self.brep_history_fusion_proj: nn.Module | None = None
        self.temporal_history_enabled = bool(temporal_history_cfg.get("enabled", False))
        self.history_size = int(temporal_history_cfg.get("history_size", 4))
        self.history_temporal_embed: nn.Embedding | None = None
        self.typed_class_keys = list(class_keys or self.head_dims.keys())
        self.typed_discrete_tokenizer: DiscreteActionTokenizer | None = None
        self.typed_topology_tokenizer: TopologyTokenizer | None = None
        self.typed_continuous_tokenizer: ContinuousGeometryTokenizer | None = None
        self.typed_discrete_mapper_head: nn.Module | None = None
        self.typed_topology_global_mapper_head: nn.Module | None = None
        self.typed_topology_curve_mapper_head: nn.Module | None = None
        self.typed_continuous_code_head: nn.Module | None = None
        self.typed_fsq_geometry_tokenizer: TypedFSQGeometryTokenizer | None = None
        self.typed_fsq_code_predictor: TypedFSQCodePredictor | None = None
        self.typed_fsq_geometry_enabled = bool(typed_fsq_geometry_cfg.get("enabled", False))
        self.typed_fsq_tokenizer_frozen = bool(typed_fsq_geometry_cfg.get("freeze_tokenizer", True))
        self.typed_fsq_decode_temperature = float(typed_fsq_geometry_cfg.get("decode_temperature", 1.0))
        self.typed_continuous_use_decoded_geometry = bool(
            (typed_tokenizers_cfg.get("continuous") or {}).get("use_decoded_geometry", True)
        )
        self.typed_v2_enabled = bool(typed_tokenized_v2_cfg.get("enabled", False))
        self.loop_aux_enabled = self.typed_v2_enabled and bool(
            (typed_tokenized_v2_cfg.get("loop_aux") or {}).get("enabled", False)
        )
        self.bbox_gate_enabled = self.typed_v2_enabled and bool(
            (typed_tokenized_v2_cfg.get("bbox_gate") or {}).get("enabled", False)
        )
        continuous_split_cfg = typed_tokenized_v2_cfg.get("continuous_split") or {}
        profile_shape_cfg = typed_tokenized_v2_cfg.get("profile_shape") or {}
        self.continuous_split_enabled = self.typed_v2_enabled and bool(continuous_split_cfg.get("enabled", False))
        self.placement_branch_enabled = self.continuous_split_enabled and bool(
            continuous_split_cfg.get("placement_branch", True)
        )
        self.profile_shape_branch_enabled = self.continuous_split_enabled and bool(
            continuous_split_cfg.get("profile_shape_branch", True)
        )
        self.profile_shape_use_bbox_relative = bool(profile_shape_cfg.get("use_bbox_relative", True))
        self.feature_step_grammar_enabled = bool(feature_step_grammar_cfg.get("enabled", False))
        self.feature_step_use_grammar_outputs = bool(feature_step_grammar_cfg.get("use_grammar_outputs", True))
        self.feature_step_derive_bbox_from_curves = bool(feature_step_grammar_cfg.get("derive_bbox_from_curves", True))
        self.feature_step_use_codebook_geometry = bool(feature_step_grammar_cfg.get("use_codebook_geometry", False))
        self.feature_step_use_fsq_geometry = bool(feature_step_grammar_cfg.get("use_fsq_geometry", False))
        self.loop_topology_aux_head: LoopTopologyAuxHead | None = None
        self.placement_decoder: PlacementDecoder | None = None
        self.profile_shape_decoder: ProfileShapeDecoder | None = None
        self.action_expert_router: ActionRoutedExpertMixer | None = None
        self.intent_evidence_encoder: IntentEvidenceEncoder | None = None
        self.multimodal_fusion: MultimodalFusionMemory | None = None
        self.feature_step_grammar_head: FeatureStepGrammarHead | None = None
        top_k = int(dtype_moe_cfg.get("top_k", 2))
        router_temperature = float(dtype_moe_cfg.get("router_temperature", 1.0))
        use_load_balance_loss = bool(dtype_moe_cfg.get("use_load_balance_loss", False))
        default_ffn_dim = int(dtype_moe_cfg.get("expert_ffn_dim", self.hidden_dim * 4))
        default_num_experts = int(dtype_moe_cfg.get("num_experts", 4))

        def make_group(name: str, context_slots: int, *, enabled_default: bool = True) -> ContextSoftMoE:
            group = _group_config(dtype_moe_cfg, name)
            return ContextSoftMoE(
                hidden_dim=self.hidden_dim,
                context_slots=context_slots,
                enabled=bool(group.get("enabled", enabled_default)),
                num_experts=int(group.get("num_experts", default_num_experts)),
                expert_ffn_dim=int(group.get("expert_ffn_dim", default_ffn_dim)),
                top_k=int(group.get("top_k", top_k)),
                dropout=float(group.get("dropout", dtype_moe_cfg.get("dropout", 0.1))),
                router_temperature=float(group.get("router_temperature", router_temperature)),
                use_load_balance_loss=bool(group.get("use_load_balance_loss", use_load_balance_loss)),
                router_logit_clip=float(
                    group.get("router_logit_clip", dtype_moe_cfg.get("router_logit_clip", 30.0))
                ),
                conditioned_clip=float(group.get("conditioned_clip", dtype_moe_cfg.get("conditioned_clip", 100.0))),
            )

        self.discrete_moe = make_group("discrete", 4)
        self.topology_moe = make_group("topology", 3)
        self.continuous_geometry_moe = make_group("continuous_geometry", 4)
        self.curve_continuous_moe = make_group("curve_continuous", 4)
        self.constraint_consistency_moe = make_group("constraint_consistency", 4, enabled_default=False)
        if bool(action_expert_router_cfg.get("enabled", False)):
            operation_dim = int(self.head_dims.get("operation", 0))
            self.action_expert_router = ActionRoutedExpertMixer(
                hidden_dim=self.hidden_dim,
                operation_dim=operation_dim,
                num_experts=int(action_expert_router_cfg.get("num_experts", operation_dim or 4)),
                expert_ffn_dim=int(action_expert_router_cfg.get("expert_ffn_dim", default_ffn_dim)),
                top_k=int(action_expert_router_cfg.get("top_k", top_k)),
                dropout=float(action_expert_router_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1))),
                router_temperature=float(action_expert_router_cfg.get("router_temperature", router_temperature)),
                router_logit_clip=float(
                    action_expert_router_cfg.get("router_logit_clip", dtype_moe_cfg.get("router_logit_clip", 30.0))
                ),
                hidden_clip=float(action_expert_router_cfg.get("hidden_clip", dtype_moe_cfg.get("conditioned_clip", 100.0))),
            )
        if bool(intent_evidence_cfg.get("enabled", False)):
            self.intent_evidence_encoder = IntentEvidenceEncoder(
                latent_dim=self.latent_dim,
                hidden_dim=self.hidden_dim,
                metadata_dim=self.metadata_dim,
                brep_global_dim=int(intent_evidence_cfg.get("brep_global_dim", brep_encoder_cfg.get("global_dim", 12))),
                dropout=float(intent_evidence_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1))),
                hidden_clip=float(intent_evidence_cfg.get("hidden_clip", dtype_moe_cfg.get("conditioned_clip", 100.0))),
            )
        if bool(multimodal_fusion_cfg.get("enabled", False)):
            self.multimodal_fusion = MultimodalFusionMemory(
                hidden_dim=self.hidden_dim,
                num_heads=int(multimodal_fusion_cfg.get("num_heads", max(1, min(8, self.hidden_dim // 64)))),
                ffn_dim=int(multimodal_fusion_cfg.get("ffn_dim", self.hidden_dim * 4)),
                num_layers=int(multimodal_fusion_cfg.get("num_layers", 2)),
                dropout=float(multimodal_fusion_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1))),
                hidden_clip=float(multimodal_fusion_cfg.get("hidden_clip", dtype_moe_cfg.get("conditioned_clip", 100.0))),
            )
        if self.brep_encoder_enabled:
            brep_encoder_cls = BRepGraphEncoder if self.brep_encoder_kind == "graph" else BRepSetEncoder
            brep_kwargs: dict[str, Any] = {}
            if brep_encoder_cls is BRepGraphEncoder:
                brep_kwargs["message_layers"] = int(brep_encoder_cfg.get("message_layers", 2))
            self.brep_encoder = brep_encoder_cls(
                hidden_dim=self.hidden_dim,
                global_dim=int(brep_encoder_cfg.get("global_dim", 12)),
                face_dim=int(brep_encoder_cfg.get("face_dim", 22)),
                edge_dim=int(brep_encoder_cfg.get("edge_dim", 18)),
                vertex_dim=int(brep_encoder_cfg.get("vertex_dim", 3)),
                num_heads=int(brep_encoder_cfg.get("num_heads", max(1, min(8, self.hidden_dim // 64)))),
                num_layers=int(brep_encoder_cfg.get("num_layers", 2)),
                dropout=float(brep_encoder_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1))),
                hidden_clip=float(brep_encoder_cfg.get("hidden_clip", 50.0)),
                **brep_kwargs,
            )
            self.brep_source_embed = nn.Embedding(5, self.hidden_dim)
            self.brep_delta_proj = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 3),
                nn.Linear(self.hidden_dim * 3, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(float(brep_encoder_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            if self.brep_fusion_mode == "early":
                self.brep_history_fusion_proj = nn.Sequential(
                    nn.LayerNorm(self.hidden_dim * 2),
                    nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(float(brep_encoder_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                )
        if self.temporal_history_enabled:
            self.history_temporal_embed = nn.Embedding(max(self.history_size, 1), self.hidden_dim)
        if self.profile_geometry_vq_enabled:
            vq_hidden_dim = int(profile_geometry_vq_cfg.get("hidden_dim", 256))
            vq_code_dim = int(profile_geometry_vq_cfg.get("code_dim", 256))
            vq_num_codebooks = int(profile_geometry_vq_cfg.get("num_codebooks", 4))
            vq_codebook_size = int(profile_geometry_vq_cfg.get("codebook_size", 1024))
            vq_dropout = float(profile_geometry_vq_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))
            self.profile_geometry_vq = ProfileGeometryVQAutoEncoder(
                slots=self.profile_curve_slots,
                local_param_dim=self.profile_curve_local_param_dim,
                type_dim=self.profile_curve_type_dim,
                outer_dim=self.profile_curve_outer_dim,
                loop_id_bins=self.loop_id_bins,
                count_keys=self.count_keys,
                count_bins=self.count_bins,
                hidden_dim=vq_hidden_dim,
                code_dim=vq_code_dim,
                num_codebooks=vq_num_codebooks,
                codebook_size=vq_codebook_size,
                num_heads=int(profile_geometry_vq_cfg.get("num_heads", 8)),
                num_layers=int(profile_geometry_vq_cfg.get("num_layers", 2)),
                dropout=vq_dropout,
                coordinate_scale=float(profile_geometry_vq_cfg.get("coordinate_scale", 10.0)),
                commitment_weight=float(profile_geometry_vq_cfg.get("commitment_weight", 0.25)),
            )
            self.profile_geometry_code_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 5),
                nn.Linear(self.hidden_dim * 5, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(vq_dropout),
                nn.Linear(self.hidden_dim, vq_num_codebooks * vq_codebook_size),
            )
        typed_discrete_cfg = typed_tokenizers_cfg.get("discrete") or {}
        typed_topology_cfg = typed_tokenizers_cfg.get("topology") or {}
        typed_continuous_cfg = typed_tokenizers_cfg.get("continuous") or {}
        typed_dropout = float(typed_tokenizers_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))
        typed_discrete_dim = int(typed_discrete_cfg.get("embedding_dim", 256))
        typed_topology_dim = int(typed_topology_cfg.get("embedding_dim", 256))
        typed_continuous_hidden_dim = int(typed_continuous_cfg.get("hidden_dim", typed_continuous_cfg.get("embedding_dim", 256)))
        if bool(typed_discrete_cfg.get("enabled", False)):
            self.typed_discrete_tokenizer = DiscreteActionTokenizer(
                head_dims=self.head_dims,
                class_keys=self.typed_class_keys,
                embedding_dim=typed_discrete_dim,
                hidden_dim=int(typed_discrete_cfg.get("hidden_dim", typed_discrete_dim)),
                dropout=float(typed_discrete_cfg.get("dropout", typed_dropout)),
            )
            self.typed_discrete_mapper_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 2),
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(float(typed_discrete_cfg.get("dropout", typed_dropout))),
                nn.Linear(self.hidden_dim, typed_discrete_dim),
            )
        if bool(typed_topology_cfg.get("enabled", False)):
            self.typed_topology_tokenizer = TopologyTokenizer(
                count_keys=self.count_keys,
                count_bins=self.count_bins,
                curve_slots=self.profile_curve_slots,
                type_dim=self.profile_curve_type_dim,
                outer_dim=self.profile_curve_outer_dim,
                loop_id_bins=self.loop_id_bins,
                embedding_dim=typed_topology_dim,
                hidden_dim=int(typed_topology_cfg.get("hidden_dim", typed_topology_dim)),
                num_heads=int(typed_topology_cfg.get("num_heads", 8)),
                num_layers=int(typed_topology_cfg.get("num_layers", 2)),
                dropout=float(typed_topology_cfg.get("dropout", typed_dropout)),
                discrete_embedding_dim=typed_discrete_dim if self.typed_discrete_tokenizer is not None else None,
            )
            global_input_dim = self.hidden_dim * 3 + (
                typed_discrete_dim if self.typed_discrete_mapper_head is not None else 0
            )
            curve_input_dim = self.hidden_dim * 2 + (
                typed_discrete_dim if self.typed_discrete_mapper_head is not None else 0
            )
            self.typed_topology_global_mapper_head = nn.Sequential(
                nn.LayerNorm(global_input_dim),
                nn.Linear(global_input_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(float(typed_topology_cfg.get("dropout", typed_dropout))),
                nn.Linear(self.hidden_dim, typed_topology_dim),
            )
            self.typed_topology_curve_mapper_head = nn.Sequential(
                nn.LayerNorm(curve_input_dim),
                nn.Linear(curve_input_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(float(typed_topology_cfg.get("dropout", typed_dropout))),
                nn.Linear(self.hidden_dim, typed_topology_dim),
            )
        if bool(typed_continuous_cfg.get("enabled", False)):
            typed_code_dim = int(typed_continuous_cfg.get("code_dim", 256))
            typed_num_codebooks = int(typed_continuous_cfg.get("num_codebooks", 4))
            typed_codebook_size = int(typed_continuous_cfg.get("codebook_size", 1024))
            self.typed_continuous_tokenizer = ContinuousGeometryTokenizer(
                slots=self.profile_curve_slots,
                local_param_dim=self.profile_curve_local_param_dim,
                theta_dim=self.theta_dim,
                sketch_dim=int(typed_continuous_cfg.get("sketch_dim", 12)),
                topology_embedding_dim=typed_topology_dim,
                hidden_dim=typed_continuous_hidden_dim,
                code_dim=typed_code_dim,
                num_codebooks=typed_num_codebooks,
                codebook_size=typed_codebook_size,
                num_heads=int(typed_continuous_cfg.get("num_heads", 8)),
                num_layers=int(typed_continuous_cfg.get("num_layers", 2)),
                dropout=float(typed_continuous_cfg.get("dropout", typed_dropout)),
                coordinate_scale=float(typed_continuous_cfg.get("coordinate_scale", 10.0)),
                commitment_weight=float(typed_continuous_cfg.get("commitment_weight", 0.25)),
            )
            continuous_summary_dim = self.hidden_dim * 5
            if self.typed_discrete_mapper_head is not None:
                continuous_summary_dim += typed_discrete_dim
            if self.typed_topology_global_mapper_head is not None:
                continuous_summary_dim += typed_topology_dim
            self.typed_continuous_code_head = nn.Sequential(
                nn.LayerNorm(continuous_summary_dim),
                nn.Linear(continuous_summary_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(float(typed_continuous_cfg.get("dropout", typed_dropout))),
                nn.Linear(self.hidden_dim, typed_num_codebooks * typed_codebook_size),
            )
        if self.typed_fsq_geometry_enabled:
            fsq_type_indices = dict(typed_fsq_geometry_cfg.get("curve_type_indices") or {})
            self.typed_fsq_geometry_tokenizer = TypedFSQGeometryTokenizer(
                curve_slots=self.profile_curve_slots,
                theta_dim=self.theta_dim,
                sketch_dim=int(typed_fsq_geometry_cfg.get("sketch_dim", 12)),
                local_param_dim=self.profile_curve_local_param_dim,
                levels=typed_fsq_geometry_cfg.get("levels", [8, 5, 5, 5]),
                hidden_dim=int(typed_fsq_geometry_cfg.get("tokenizer_hidden_dim", 256)),
                type_vocab_size=max(
                    int(typed_fsq_geometry_cfg.get("type_vocab_size", self.profile_curve_type_dim)),
                    self.profile_curve_type_dim,
                    1,
                ),
                type_embedding_dim=int(typed_fsq_geometry_cfg.get("type_embedding_dim", 32)),
                type_indices=fsq_type_indices,
                execution_tokens=int(typed_fsq_geometry_cfg.get("execution_tokens", 1)),
                plane_tokens=int(typed_fsq_geometry_cfg.get("plane_tokens", 2)),
                bbox_tokens=int(typed_fsq_geometry_cfg.get("bbox_tokens", 1)),
                curve_tokens_per_slot=int(typed_fsq_geometry_cfg.get("curve_tokens_per_slot", 2)),
                coordinate_scale=float(typed_fsq_geometry_cfg.get("coordinate_scale", 10.0)),
                theta_scale=float(typed_fsq_geometry_cfg.get("theta_scale", 10.0)),
                theta_angle_scale=float(typed_fsq_geometry_cfg.get("theta_angle_scale", 1.0)),
                radius_max_norm=float(typed_fsq_geometry_cfg.get("radius_max_norm", 1.5)),
                min_bbox_size=float(typed_fsq_geometry_cfg.get("min_bbox_size", 1.0e-4)),
                dropout=float(typed_fsq_geometry_cfg.get("dropout", typed_dropout)),
            )
            self.typed_fsq_code_predictor = TypedFSQCodePredictor(
                hidden_dim=self.hidden_dim,
                layout=self.typed_fsq_geometry_tokenizer.layout,
                codebook_size=self.typed_fsq_geometry_tokenizer.codebook_size,
                dropout=float(typed_fsq_geometry_cfg.get("dropout", typed_dropout)),
            )
            if self.typed_fsq_tokenizer_frozen:
                self.typed_fsq_geometry_tokenizer.requires_grad_(False)
                self.typed_fsq_geometry_tokenizer.eval()
        if self.loop_aux_enabled:
            loop_aux_cfg = typed_tokenized_v2_cfg.get("loop_aux") or {}
            self.loop_topology_aux_head = LoopTopologyAuxHead(
                self.hidden_dim,
                dropout=float(loop_aux_cfg.get("dropout", typed_dropout)),
            )
        if self.placement_branch_enabled or self.bbox_gate_enabled:
            bbox_gate_cfg = typed_tokenized_v2_cfg.get("bbox_gate") or {}
            placement_dropout = float((typed_tokenized_v2_cfg.get("continuous_split") or {}).get("dropout", typed_dropout))
            self.placement_decoder = PlacementDecoder(
                hidden_dim=self.hidden_dim,
                theta_dim=self.theta_dim,
                geometry_dim=self.geometry_dim,
                max_bbox_residual=float(bbox_gate_cfg.get("max_residual", 4.0)),
                discrete_dim=typed_discrete_dim if self.typed_discrete_mapper_head is not None else 0,
                topology_dim=typed_topology_dim if self.typed_topology_global_mapper_head is not None else 0,
                dropout=placement_dropout,
            )
        if self.profile_shape_branch_enabled:
            shape_dropout = float((typed_tokenized_v2_cfg.get("profile_shape") or {}).get("dropout", typed_dropout))
            self.profile_shape_decoder = ProfileShapeDecoder(
                hidden_dim=self.hidden_dim,
                local_param_dim=self.profile_curve_local_param_dim,
                topology_dim=typed_topology_dim if self.typed_topology_curve_mapper_head is not None else self.hidden_dim,
                use_bbox_relative=self.profile_shape_use_bbox_relative,
                dropout=shape_dropout,
            )
        if self.feature_step_grammar_enabled:
            type_indices = feature_step_grammar_cfg.get("curve_type_indices", {})
            self.feature_step_grammar_head = FeatureStepGrammarHead(
                hidden_dim=self.hidden_dim,
                line_type_index=int(type_indices.get("line", 4)),
                circle_type_index=int(type_indices.get("circle", 3)),
                arc_type_index=int(type_indices.get("arc", 2)),
                ellipse_type_index=type_indices.get("ellipse"),
                dropout=float(feature_step_grammar_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1))),
                radius_max_norm=float(feature_step_grammar_cfg.get("radius_max_norm", 1.5)),
                valid_threshold=float(feature_step_grammar_cfg.get("valid_threshold", 0.5)),
                padding_ratio=float(feature_step_grammar_cfg.get("padding_ratio", 0.02)),
                min_bbox_size=float(feature_step_grammar_cfg.get("min_bbox_size", 1.0e-4)),
                use_gt_types_during_training=bool(
                    feature_step_grammar_cfg.get("use_gt_types_during_training", True)
                ),
                use_gt_valid_during_training=bool(
                    feature_step_grammar_cfg.get("use_gt_valid_during_training", True)
                ),
                predict_curve_params=bool(feature_step_grammar_cfg.get("predict_curve_params", True)),
            )
        self.profile_encoder_enabled = bool(profile_encoder_cfg.get("enabled", False))
        self.profile_encoder: ProfileIRAutoEncoder | None = None
        self.profile_embedding_head: nn.Module | None = None
        self.profile_bbox_token_embedding_head: nn.Module | None = None
        self.profile_count_token_embedding_head: nn.Module | None = None
        self.profile_curve_token_embedding_head: nn.Module | None = None
        if self.profile_encoder_enabled:
            embedding_dim = int(profile_encoder_cfg.get("embedding_dim", 256))
            encoder_hidden_dim = int(profile_encoder_cfg.get("hidden_dim", 256))
            structured_embedding_dim = int(profile_encoder_cfg.get("structured_embedding_dim", embedding_dim))
            dropout = float(profile_encoder_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))
            self.profile_encoder = ProfileIRAutoEncoder(
                slots=self.profile_curve_slots,
                local_param_dim=self.profile_curve_local_param_dim,
                type_dim=self.profile_curve_type_dim,
                outer_dim=self.profile_curve_outer_dim,
                loop_id_bins=self.loop_id_bins,
                count_keys=self.count_keys,
                count_bins=self.count_bins,
                hidden_dim=encoder_hidden_dim,
                embedding_dim=embedding_dim,
                structured_embedding_dim=structured_embedding_dim,
                num_heads=int(profile_encoder_cfg.get("num_heads", 8)),
                num_layers=int(profile_encoder_cfg.get("num_layers", 2)),
                dropout=dropout,
                coordinate_scale=float(profile_encoder_cfg.get("coordinate_scale", 10.0)),
            )
            self.profile_embedding_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 5),
                nn.Linear(self.hidden_dim * 5, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, embedding_dim),
            )
            self.profile_bbox_token_embedding_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 3),
                nn.Linear(self.hidden_dim * 3, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, structured_embedding_dim),
            )
            self.profile_count_token_embedding_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 3),
                nn.Linear(self.hidden_dim * 3, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, structured_embedding_dim),
            )
            self.profile_curve_token_embedding_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 3),
                nn.Linear(self.hidden_dim * 3, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, structured_embedding_dim),
            )
        self.bbox_encoder_enabled = bool(bbox_encoder_cfg.get("enabled", False))
        self.bbox_encoder: BBoxIRAutoEncoder | None = None
        self.bbox_embedding_head: nn.Module | None = None
        if self.bbox_encoder_enabled:
            bbox_embedding_dim = int(bbox_encoder_cfg.get("embedding_dim", 128))
            self.bbox_encoder = BBoxIRAutoEncoder(
                count_keys=self.count_keys,
                count_bins=self.count_bins,
                hidden_dim=int(bbox_encoder_cfg.get("hidden_dim", 128)),
                embedding_dim=bbox_embedding_dim,
                dropout=float(bbox_encoder_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1))),
                coordinate_scale=float(bbox_encoder_cfg.get("coordinate_scale", 10.0)),
            )
            self.bbox_embedding_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 3),
                nn.Linear(self.hidden_dim * 3, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(float(bbox_encoder_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))),
                nn.Linear(self.hidden_dim, bbox_embedding_dim),
            )
        self.bbox_token_logits_head: nn.Module | None = None
        self.bbox_token_residual_head: nn.Module | None = None
        if self.bbox_tokenization_enabled:
            if self.bbox_token_num_bins < 2:
                raise ValueError("bbox_tokenization.num_bins must be at least 2")
            dropout = float(bbox_tokenization_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))
            self.bbox_token_logits_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 4 * self.bbox_token_num_bins),
            )
            self.bbox_token_residual_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 4),
            )
        self.curve_relative_token_logits_head: nn.Module | None = None
        self.curve_relative_token_residual_head: nn.Module | None = None
        if self.curve_relative_tokenization_enabled:
            if self.curve_relative_token_num_bins < 2:
                raise ValueError("curve_relative_tokenization.num_bins must be at least 2")
            if self.profile_curve_local_param_dim != 7:
                raise ValueError("curve relative tokenization expects profile_curve.local_param_dim == 7")
            dropout = float(curve_relative_tokenization_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))
            self.curve_relative_token_logits_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, self.profile_curve_local_param_dim * self.curve_relative_token_num_bins),
            )
            self.curve_relative_token_residual_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, self.profile_curve_local_param_dim),
            )
        self.bbox_geometry_residual_head: nn.Module | None = None
        if self.bbox_geometry_calculator_enabled and self.bbox_geometry_residual_scale > 0.0:
            dropout = float(bbox_geometry_calculator_cfg.get("dropout", dtype_moe_cfg.get("dropout", 0.1)))
            self.bbox_geometry_residual_head = nn.Sequential(
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 4),
            )
        if self.bbox_tokenization_enabled:
            for module in (self.bbox_prior_head, self.bbox_residual_head):
                for parameter in module.parameters():
                    parameter.requires_grad = False
        if self.curve_relative_tokenization_enabled and self.curve_local_param_mode == "bbox_relative":
            for module in (self.profile_curve_local_param_raw_head, self.profile_curve_local_param_residual_head):
                if module is None:
                    continue
                for parameter in module.parameters():
                    parameter.requires_grad = False
        if self.profile_geometry_vq_enabled and self.profile_geometry_vq_use_decoded_geometry:
            for module in (self.profile_curve_local_param_raw_head, self.profile_curve_local_param_residual_head):
                if module is None:
                    continue
                for parameter in module.parameters():
                    parameter.requires_grad = False
        if self.typed_continuous_tokenizer is not None and self.typed_continuous_use_decoded_geometry:
            for module in (self.profile_curve_local_param_raw_head, self.profile_curve_local_param_residual_head):
                if module is None:
                    continue
                for parameter in module.parameters():
                    parameter.requires_grad = False
        if self.profile_shape_decoder is not None:
            for module in (self.profile_curve_local_param_raw_head, self.profile_curve_local_param_residual_head):
                if module is None:
                    continue
                for parameter in module.parameters():
                    parameter.requires_grad = False
            if self.curve_relative_token_logits_head is not None:
                for parameter in self.curve_relative_token_logits_head.parameters():
                    parameter.requires_grad = False
            if self.curve_relative_token_residual_head is not None:
                for parameter in self.curve_relative_token_residual_head.parameters():
                    parameter.requires_grad = False
        if self.bbox_gate_enabled:
            for module in (self.bbox_residual_head,):
                for parameter in module.parameters():
                    parameter.requires_grad = False
        if self.placement_decoder is not None:
            for module in (self.theta_head, self.geometry_head):
                if module is None:
                    continue
                for parameter in module.parameters():
                    parameter.requires_grad = False
        self.curve_anchor_proj: nn.Module | None = None
        self.curve_hierarchy_fusion: nn.Module | None = None
        if self.use_hierarchical_curve_conditioning:
            dropout = float(dtype_moe_cfg.get("dropout", 0.1))
            self.curve_anchor_proj = nn.Sequential(
                nn.LayerNorm(8),
                nn.Linear(8, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            self.curve_hierarchy_fusion = nn.Sequential(
                nn.LayerNorm(self.hidden_dim * 2),
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )

    def train(self, mode: bool = True) -> "ProcessPriorMapperDTypeMoE":
        super().train(mode)
        # The target tokenizer defines the geometry token language. Its dropout
        # must remain disabled while the mapper learns against frozen targets.
        if self.typed_fsq_tokenizer_frozen and self.typed_fsq_geometry_tokenizer is not None:
            self.typed_fsq_geometry_tokenizer.eval()
        return self

    @staticmethod
    def token_expected_value(logits: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        bins = logits.shape[-1]
        values = torch.linspace(0.0, 1.0, bins, device=logits.device, dtype=logits.dtype)
        values = low.unsqueeze(-1) + values * (high - low).unsqueeze(-1)
        expected = (torch.softmax(logits.float(), dim=-1) * values.float()).sum(dim=-1)
        return expected.to(logits.dtype)

    def bbox_token_ranges(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        low = torch.tensor(
            [
                self.bbox_token_center_range[0],
                self.bbox_token_center_range[0],
                self.bbox_token_size_range[0],
                self.bbox_token_size_range[0],
            ],
            device=device,
            dtype=dtype,
        )
        high = torch.tensor(
            [
                self.bbox_token_center_range[1],
                self.bbox_token_center_range[1],
                self.bbox_token_size_range[1],
                self.bbox_token_size_range[1],
            ],
            device=device,
            dtype=dtype,
        )
        return low, high

    def bbox_center_size_from_token_space(self, token_space: torch.Tensor) -> torch.Tensor:
        center = torch.sinh(token_space[..., :2]) * self.bbox_token_coordinate_scale
        size = torch.expm1(token_space[..., 2:].clamp(min=0.0)) * self.bbox_token_coordinate_scale
        return torch.cat([center, size.clamp(min=1.0e-4)], dim=-1)

    def decode_bbox_tokenized(
        self,
        profile_range_hidden: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.bbox_token_logits_head is None or self.bbox_token_residual_head is None:
            raise RuntimeError("bbox tokenization is not enabled")
        logits = self.bbox_token_logits_head(profile_range_hidden).view(
            profile_range_hidden.shape[0],
            4,
            self.bbox_token_num_bins,
        )
        low, high = self.bbox_token_ranges(profile_range_hidden.device, profile_range_hidden.dtype)
        prior_token_space = self.token_expected_value(logits, low, high)
        residual_token_space = self.bbox_token_residual_scale * torch.tanh(
            self.bbox_token_residual_head(profile_range_hidden)
        )
        final_token_space = (prior_token_space + residual_token_space).clamp(min=low, max=high)
        center_size_prior = self.bbox_center_size_from_token_space(prior_token_space)
        center_size_final = self.bbox_center_size_from_token_space(final_token_space)
        bbox_prior = self.center_size_to_corners(center_size_prior)
        bbox_final = self.center_size_to_corners(center_size_final)
        return {
            "bbox_prior": bbox_prior,
            "bbox_residual": bbox_final - bbox_prior,
            "bbox_final": bbox_final,
            "bbox_center_size_prior": center_size_prior,
            "bbox_center_size_residual": center_size_final - center_size_prior,
            "bbox_center_size_final": center_size_final,
            "bbox_token_logits": logits,
            "bbox_token_prior": prior_token_space,
            "bbox_token_residual": residual_token_space,
            "bbox_token_final": final_token_space,
            "bbox_token_range_low": low,
            "bbox_token_range_high": high,
            "bbox_token_coordinate_scale": profile_range_hidden.new_tensor(self.bbox_token_coordinate_scale),
        }

    def curve_relative_token_ranges(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        ranges = self.curve_relative_token_range_cfg
        low = torch.tensor(
            [
                ranges["start"][0],
                ranges["start"][0],
                ranges["delta"][0],
                ranges["delta"][0],
                ranges["center_offset"][0],
                ranges["center_offset"][0],
                ranges["radius"][0],
            ],
            device=device,
            dtype=dtype,
        )
        high = torch.tensor(
            [
                ranges["start"][1],
                ranges["start"][1],
                ranges["delta"][1],
                ranges["delta"][1],
                ranges["center_offset"][1],
                ranges["center_offset"][1],
                ranges["radius"][1],
            ],
            device=device,
            dtype=dtype,
        )
        return low, high

    @staticmethod
    def curve_relative_to_normalized(relative: torch.Tensor) -> torch.Tensor:
        start = relative[..., 0:2]
        end = start + relative[..., 2:4]
        center = 0.5 * (start + end) + relative[..., 4:6]
        radius = relative[..., 6:7]
        return torch.cat([start, end, center, radius], dim=-1)

    @staticmethod
    def denormalize_curve_params(norm_params: torch.Tensor, bbox: torch.Tensor) -> torch.Tensor:
        mins = bbox[:, None, 0:2]
        maxs = bbox[:, None, 2:4]
        span = (maxs - mins).clamp(min=1.0e-4)
        radius_scale = span.mean(dim=-1, keepdim=True).clamp(min=1.0e-4)
        points = norm_params[..., :6].reshape(norm_params.shape[0], norm_params.shape[1], 3, 2)
        points_local = mins[:, :, None, :] + points * span[:, :, None, :]
        radius_local = norm_params[..., 6:7] * radius_scale
        return torch.cat(
            [
                points_local[:, :, 0, :],
                points_local[:, :, 1, :],
                points_local[:, :, 2, :],
                radius_local,
            ],
            dim=-1,
        )

    def curve_local_from_bbox_relative_tokenized(
        self,
        curve_hidden: torch.Tensor,
        bbox: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.curve_relative_token_logits_head is None or self.curve_relative_token_residual_head is None:
            raise RuntimeError("curve relative tokenization is not enabled")
        logits = self.curve_relative_token_logits_head(curve_hidden).view(
            curve_hidden.shape[0],
            curve_hidden.shape[1],
            self.profile_curve_local_param_dim,
            self.curve_relative_token_num_bins,
        )
        low, high = self.curve_relative_token_ranges(curve_hidden.device, curve_hidden.dtype)
        prior_relative = self.token_expected_value(logits, low, high)
        residual_relative = self.curve_relative_token_residual_scale * torch.tanh(
            self.curve_relative_token_residual_head(curve_hidden)
        )
        final_relative = (prior_relative + residual_relative).clamp(min=low, max=high)
        prior_norm = self.curve_relative_to_normalized(prior_relative)
        final_norm = self.curve_relative_to_normalized(final_relative)
        prior = self.denormalize_curve_params(prior_norm, bbox)
        final = self.denormalize_curve_params(final_norm, bbox)
        return {
            "prior": prior,
            "residual": final - prior,
            "final": final,
            "prior_norm": prior_norm,
            "residual_relative": final_relative - prior_relative,
            "final_norm": final_norm,
            "relative": final_relative,
            "relative_prior": prior_relative,
            "relative_token_logits": logits,
            "relative_token_range_low": low,
            "relative_token_range_high": high,
        }

    def bbox_from_curve_geometry(
        self,
        curve_params_local: torch.Tensor,
        anchor_bbox: torch.Tensor,
        curve_valid_logits: torch.Tensor | None = None,
        curve_type_logits: torch.Tensor | None = None,
        gt_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pred = curve_params_local.float()
        start = pred[..., 0:2]
        end = pred[..., 2:4]
        center = pred[..., 4:6]
        radius = pred[..., 6:7].clamp(min=0.0)
        zeros = torch.zeros_like(radius)
        radius_u = torch.cat([radius, zeros], dim=-1)
        radius_v = torch.cat([zeros, radius], dim=-1)
        points = torch.stack(
            [
                start,
                end,
                center,
                center + radius_u,
                center - radius_u,
                center + radius_v,
                center - radius_v,
            ],
            dim=2,
        )

        if (
            self.bbox_geometry_use_gt_valid_during_training
            and isinstance(gt_valid_mask, torch.Tensor)
            and gt_valid_mask.shape == pred.shape[:2]
        ):
            curve_valid_mask = gt_valid_mask.bool()
            valid_scores = curve_valid_mask.float()
        elif isinstance(curve_valid_logits, torch.Tensor):
            valid_scores = torch.sigmoid(curve_valid_logits.float())
            curve_valid_mask = valid_scores > self.bbox_geometry_valid_threshold
        else:
            valid_scores = pred.new_ones(pred.shape[:2])
            curve_valid_mask = torch.ones(pred.shape[:2], dtype=torch.bool, device=pred.device)

        has_valid_curve = curve_valid_mask.any(dim=1)
        fallback_index = valid_scores.argmax(dim=1)
        fallback_mask = F.one_hot(fallback_index, num_classes=curve_valid_mask.shape[1]).bool()
        curve_valid_mask = torch.where(has_valid_curve[:, None], curve_valid_mask, fallback_mask)

        if isinstance(curve_type_logits, torch.Tensor):
            type_ids = curve_type_logits.float().argmax(dim=-1)
            line_mask = type_ids == self.bbox_geometry_line_type_index
            circle_mask = type_ids == self.bbox_geometry_circle_type_index
            arc_mask = type_ids == self.bbox_geometry_arc_type_index
            known_curve_mask = line_mask | circle_mask | arc_mask
            start_end_mask = curve_valid_mask & (line_mask | arc_mask | ~known_curve_mask)
            arc_extrema_mask = curve_valid_mask & (circle_mask | arc_mask) & self.bbox_geometry_include_arc_extrema
        else:
            start_end_mask = curve_valid_mask
            arc_extrema_mask = torch.zeros_like(curve_valid_mask)

        point_mask = torch.stack(
            [
                start_end_mask,
                start_end_mask,
                arc_extrema_mask,
                arc_extrema_mask,
                arc_extrema_mask,
                arc_extrema_mask,
                arc_extrema_mask,
            ],
            dim=2,
        )
        flat_points = points.reshape(points.shape[0], -1, 2)
        flat_mask = point_mask.reshape(point_mask.shape[0], -1)
        has_points = flat_mask.any(dim=1)

        inf = torch.full_like(flat_points, float("inf"))
        neg_inf = torch.full_like(flat_points, float("-inf"))
        mins = torch.where(flat_mask[..., None], flat_points, inf).amin(dim=1)
        maxs = torch.where(flat_mask[..., None], flat_points, neg_inf).amax(dim=1)
        calculated_bbox = torch.cat([mins, maxs], dim=-1)
        anchor_bbox = self.ordered_bbox(anchor_bbox.float())
        calculated_bbox = torch.where(has_points[:, None], calculated_bbox, anchor_bbox)

        center_size = self.corners_to_center_size(calculated_bbox)
        center = center_size[..., :2]
        size = center_size[..., 2:].clamp(min=self.bbox_geometry_min_size)
        if self.bbox_geometry_padding_ratio > 0.0:
            size = size * (1.0 + 2.0 * self.bbox_geometry_padding_ratio)
        calculated_bbox = self.center_size_to_corners(torch.cat([center, size], dim=-1))
        return {
            "bbox": calculated_bbox.to(curve_params_local.dtype),
            "center_size": torch.cat([center, size], dim=-1).to(curve_params_local.dtype),
            "has_points": has_points,
            "curve_valid_mask": curve_valid_mask,
            "point_mask": point_mask,
        }

    def apply_calculated_bbox_residual(
        self,
        calculated_bbox: torch.Tensor,
        profile_range_hidden: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        center_size = self.corners_to_center_size(calculated_bbox.float())
        if self.bbox_geometry_residual_head is None or self.bbox_geometry_residual_scale <= 0.0:
            return {
                "bbox": calculated_bbox,
                "center_size": center_size.to(calculated_bbox.dtype),
                "residual": torch.zeros_like(calculated_bbox),
                "center_size_residual": torch.zeros_like(center_size).to(calculated_bbox.dtype),
            }
        raw = torch.tanh(self.bbox_geometry_residual_head(profile_range_hidden).float())
        size = center_size[..., 2:].clamp(min=self.bbox_geometry_min_size)
        center_delta = self.bbox_geometry_residual_scale * raw[..., :2] * size
        size_scale = torch.exp(self.bbox_geometry_residual_scale * raw[..., 2:])
        final_center_size = torch.cat(
            [
                center_size[..., :2] + center_delta,
                (size * size_scale).clamp(min=self.bbox_geometry_min_size),
            ],
            dim=-1,
        )
        final_bbox = self.center_size_to_corners(final_center_size)
        return {
            "bbox": final_bbox.to(calculated_bbox.dtype),
            "center_size": final_center_size.to(calculated_bbox.dtype),
            "residual": (final_bbox - calculated_bbox.float()).to(calculated_bbox.dtype),
            "center_size_residual": (final_center_size - center_size).to(calculated_bbox.dtype),
        }

    def bbox_anchor_features(self, bbox_center_size: torch.Tensor) -> torch.Tensor:
        center = bbox_center_size[..., :2]
        size = bbox_center_size[..., 2:].clamp(min=1.0e-4)
        scaled_center = torch.asinh(center / self.curve_anchor_coordinate_scale)
        scaled_size = torch.asinh(size / self.curve_anchor_coordinate_scale)
        log_size = torch.log1p(size / self.curve_anchor_coordinate_scale)
        aspect = torch.log(size[..., 0:1] / size[..., 1:2].clamp(min=1.0e-4)).clamp(min=-10.0, max=10.0)
        area = torch.log1p((size[..., 0:1] * size[..., 1:2]) / (self.curve_anchor_coordinate_scale**2))
        return torch.cat([scaled_center, scaled_size, log_size, aspect, area], dim=-1)

    def curve_anchor_hidden(self, bbox_center_size: torch.Tensor) -> torch.Tensor | None:
        if self.curve_anchor_proj is None:
            return None
        return self.curve_anchor_proj(self.bbox_anchor_features(bbox_center_size))

    def apply_hierarchical_curve_condition(
        self,
        curve_hidden: torch.Tensor,
        anchor_hidden: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.curve_hierarchy_fusion is None or anchor_hidden is None:
            return curve_hidden
        anchor = anchor_hidden[:, None, :].expand(-1, curve_hidden.shape[1], -1)
        return curve_hidden + self.curve_hierarchy_fusion(torch.cat([curve_hidden, anchor], dim=-1))

    def curve_local_from_bbox_normalized(
        self,
        raw: torch.Tensor,
        residual: torch.Tensor,
        bbox: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mins = bbox[:, None, 0:2]
        maxs = bbox[:, None, 2:4]
        span = (maxs - mins).clamp(min=1.0e-4)
        radius_scale = span.mean(dim=-1, keepdim=True).clamp(min=1.0e-4)
        point_prior_norm = torch.sigmoid(raw[..., :6]).reshape(raw.shape[0], raw.shape[1], 3, 2)
        radius_prior_norm = F.softplus(raw[..., 6:7])
        prior_norm = torch.cat(
            [
                point_prior_norm[:, :, 0, :],
                point_prior_norm[:, :, 1, :],
                point_prior_norm[:, :, 2, :],
                radius_prior_norm,
            ],
            dim=-1,
        )
        residual_norm = self.curve_normalized_residual_scale * torch.tanh(residual)
        final_points_norm = prior_norm[..., :6] + residual_norm[..., :6]
        final_radius_norm = F.softplus(raw[..., 6:7] + residual_norm[..., 6:7])
        final_norm = torch.cat([final_points_norm, final_radius_norm], dim=-1)

        def denormalize(norm_params: torch.Tensor) -> torch.Tensor:
            points = norm_params[..., :6].reshape(norm_params.shape[0], norm_params.shape[1], 3, 2)
            points_local = mins[:, :, None, :] + points * span[:, :, None, :]
            radius_local = norm_params[..., 6:7] * radius_scale
            return torch.cat(
                [
                    points_local[:, :, 0, :],
                    points_local[:, :, 1, :],
                    points_local[:, :, 2, :],
                    radius_local,
                ],
                dim=-1,
            )

        prior = denormalize(prior_norm)
        final = denormalize(final_norm)
        return prior, final - prior, final, prior_norm, residual_norm, final_norm

    def curve_local_from_bbox_relative(
        self,
        raw: torch.Tensor,
        residual: torch.Tensor,
        bbox: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mins = bbox[:, None, 0:2]
        maxs = bbox[:, None, 2:4]
        span = (maxs - mins).clamp(min=1.0e-4)
        radius_scale = span.mean(dim=-1, keepdim=True).clamp(min=1.0e-4)

        prior_relative = torch.cat(
            [
                torch.sigmoid(raw[..., 0:2]),
                self.curve_relative_delta_scale * torch.tanh(raw[..., 2:4]),
                self.curve_relative_delta_scale * torch.tanh(raw[..., 4:6]),
                F.softplus(raw[..., 6:7]),
            ],
            dim=-1,
        )
        final_raw = raw + self.curve_normalized_residual_scale * torch.tanh(residual)
        final_relative = torch.cat(
            [
                torch.sigmoid(final_raw[..., 0:2]),
                self.curve_relative_delta_scale * torch.tanh(final_raw[..., 2:4]),
                self.curve_relative_delta_scale * torch.tanh(final_raw[..., 4:6]),
                F.softplus(final_raw[..., 6:7]),
            ],
            dim=-1,
        )

        def relative_to_normalized(relative: torch.Tensor) -> torch.Tensor:
            start = relative[..., 0:2]
            end = start + relative[..., 2:4]
            center = 0.5 * (start + end) + relative[..., 4:6]
            radius = relative[..., 6:7]
            return torch.cat([start, end, center, radius], dim=-1)

        def denormalize(norm_params: torch.Tensor) -> torch.Tensor:
            points = norm_params[..., :6].reshape(norm_params.shape[0], norm_params.shape[1], 3, 2)
            points_local = mins[:, :, None, :] + points * span[:, :, None, :]
            radius_local = norm_params[..., 6:7] * radius_scale
            return torch.cat(
                [
                    points_local[:, :, 0, :],
                    points_local[:, :, 1, :],
                    points_local[:, :, 2, :],
                    radius_local,
                ],
                dim=-1,
            )

        prior_norm = relative_to_normalized(prior_relative)
        final_norm = relative_to_normalized(final_relative)
        prior = denormalize(prior_norm)
        final = denormalize(final_norm)
        return prior, final - prior, final, prior_norm, final_relative - prior_relative, final_norm

    def _encode_brep_state(self, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.brep_encoder is None:
            raise RuntimeError("BRep encoder is not enabled.")
        return _finite_hidden(self.brep_encoder(graph))

    def _encode_brep_entities(self, graph: dict[str, torch.Tensor]) -> torch.Tensor | None:
        if self.brep_encoder is None or not self.brep_entity_memory:
            return None
        entity_tokens = getattr(self.brep_encoder, "entity_tokens", None)
        if entity_tokens is None:
            return None
        return _finite_hidden(entity_tokens(graph))

    def _encode_brep_state_and_entities(
        self,
        graph: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.brep_encoder is None:
            raise RuntimeError("BRep encoder is not enabled.")
        if isinstance(self.brep_encoder, BRepGraphEncoder) and self.brep_entity_memory:
            entities = _finite_hidden(self.brep_encoder.entity_tokens(graph))
            state = _finite_hidden(self.brep_encoder.output_proj(entities.flatten(start_dim=1)))
            return state, entities
        return self._encode_brep_state(graph), None

    def _brep_token_with_source(self, token: torch.Tensor, source_idx: int) -> torch.Tensor:
        if self.brep_source_embed is None:
            return token
        source_ids = torch.full((token.shape[0],), source_idx, dtype=torch.long, device=token.device)
        return token + self.brep_source_embed(source_ids)

    def _brep_tokens_with_source(self, tokens: torch.Tensor, source_idx: int) -> torch.Tensor:
        if self.brep_source_embed is None:
            return tokens
        source_ids = torch.full(
            (tokens.shape[0], tokens.shape[1]),
            source_idx,
            dtype=torch.long,
            device=tokens.device,
        )
        return tokens + self.brep_source_embed(source_ids)

    def _history_token_with_time(self, tokens: torch.Tensor, history_index: int) -> torch.Tensor:
        hidden = self.add_source_embedding(tokens, 0)
        if self.history_temporal_embed is None:
            return hidden
        time_ids = torch.full(
            (tokens.shape[0], tokens.shape[1]),
            min(history_index, self.history_temporal_embed.num_embeddings - 1),
            dtype=torch.long,
            device=tokens.device,
        )
        return hidden + self.history_temporal_embed(time_ids)

    def build_temporal_history_memory(
        self,
        history_tokens: torch.Tensor | None,
        history_mask: torch.Tensor | None = None,
        brep_graphs: dict[str, dict[str, torch.Tensor]] | None = None,
    ) -> torch.Tensor | None:
        if not self.temporal_history_enabled:
            return None
        if history_tokens is None:
            return None
        if history_tokens.ndim != 4:
            raise ValueError(f"Expected history tokens [batch, history, tokens, dim], got {tuple(history_tokens.shape)}")
        batch_size, history_size, _, _ = history_tokens.shape
        if history_mask is None:
            history_mask = torch.ones(batch_size, history_size, dtype=torch.bool, device=history_tokens.device)
        else:
            history_mask = history_mask.to(device=history_tokens.device, dtype=torch.bool)
        brep_history: list[torch.Tensor | None] = [None] * history_size
        if (
            self.brep_encoder_enabled
            and self.brep_fusion_mode == "early"
            and self.brep_history_fusion_proj is not None
            and isinstance(brep_graphs, dict)
            and isinstance(brep_graphs.get("history"), list)
        ):
            encoded_history = [
                self._brep_history_token_with_time(self._encode_brep_state(graph), history_index)
                for history_index, graph in enumerate(brep_graphs["history"][:history_size])
            ]
            for history_index, token in enumerate(encoded_history):
                brep_history[history_index] = token
        pieces: list[torch.Tensor] = []
        for history_index in range(history_size):
            hidden = self._history_token_with_time(history_tokens[:, history_index], history_index)
            brep_token = brep_history[history_index]
            if brep_token is not None and self.brep_history_fusion_proj is not None:
                expanded_brep = brep_token[:, None, :].expand(-1, hidden.shape[1], -1)
                hidden = hidden + self.brep_history_fusion_proj(torch.cat([hidden, expanded_brep], dim=-1))
            hidden = hidden * history_mask[:, history_index].to(dtype=hidden.dtype).view(batch_size, 1, 1)
            pieces.append(hidden)
        return self.adapt_memory(torch.cat(pieces, dim=1))

    def _brep_history_token_with_time(self, token: torch.Tensor, history_index: int) -> torch.Tensor:
        hidden = self._brep_token_with_source(token, 0)
        if self.history_temporal_embed is None:
            return hidden
        time_ids = torch.full(
            (token.shape[0],),
            min(history_index, self.history_temporal_embed.num_embeddings - 1),
            dtype=torch.long,
            device=token.device,
        )
        return hidden + self.history_temporal_embed(time_ids)

    def _brep_entity_tokens_with_time(self, tokens: torch.Tensor, history_index: int) -> torch.Tensor:
        hidden = self._brep_tokens_with_source(tokens, 0)
        if self.history_temporal_embed is None:
            return hidden
        time_ids = torch.full(
            (tokens.shape[0], tokens.shape[1]),
            min(history_index, self.history_temporal_embed.num_embeddings - 1),
            dtype=torch.long,
            device=tokens.device,
        )
        return hidden + self.history_temporal_embed(time_ids)

    def build_brep_grouped_memory(
        self,
        brep_graphs: dict[str, dict[str, torch.Tensor]] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if not self.brep_encoder_enabled:
            return None
        if brep_graphs is None:
            raise ValueError("BRep encoder is enabled, but batch does not contain 'brep_graphs'.")
        if self.brep_delta_proj is None:
            raise RuntimeError("BRep delta projection is not initialized.")
        if "history" in brep_graphs:
            history_graphs = brep_graphs["history"]
            if not isinstance(history_graphs, list) or not history_graphs:
                raise ValueError("Expected brep_graphs['history'] to be a non-empty list of graph batches.")
            encoded_history = [
                self._encode_brep_state_and_entities(graph)
                for graph in history_graphs
            ]
            brep_history = [
                self._brep_history_token_with_time(state, history_index)
                for history_index, (state, _) in enumerate(encoded_history)
            ]
            brep_entity_history = [
                self._brep_entity_tokens_with_time(entity_tokens, history_index)
                for history_index, (_, entity_tokens) in enumerate(encoded_history)
                if entity_tokens is not None
            ]
            brep_t = brep_history[-1]
            state_memory = torch.stack(brep_history, dim=1)
            if brep_entity_history:
                state_memory = torch.cat([state_memory, *brep_entity_history], dim=1)
            transition_memory = state_memory
            goal_memory = state_memory
            if self.brep_use_goal and "goal" in brep_graphs:
                brep_goal, goal_entities = self._encode_brep_state_and_entities(brep_graphs["goal"])
                brep_goal_delta = self.brep_delta_proj(torch.cat([brep_t, brep_goal, brep_goal - brep_t], dim=-1))
                goal_memory = torch.cat(
                    [
                        state_memory,
                        torch.stack(
                            [
                                self._brep_token_with_source(brep_goal, 2),
                                self._brep_token_with_source(brep_goal_delta, 4),
                            ],
                            dim=1,
                        ),
                    ],
                    dim=1,
                )
                if goal_entities is not None:
                    goal_memory = torch.cat([goal_memory, self._brep_tokens_with_source(goal_entities, 2)], dim=1)
            return (
                self.add_context_type(state_memory, 1),
                self.add_context_type(transition_memory, 1),
                self.add_context_type(goal_memory, 1),
            )
        try:
            brep_t, brep_t_entities = self._encode_brep_state_and_entities(brep_graphs["t"])
            brep_next, brep_next_entities = self._encode_brep_state_and_entities(brep_graphs["next"])
            brep_goal, brep_goal_entities = self._encode_brep_state_and_entities(brep_graphs["goal"])
        except KeyError as exc:
            raise ValueError("Expected brep_graphs to contain 't', 'next', and 'goal'.") from exc

        brep_transition_delta = self.brep_delta_proj(torch.cat([brep_t, brep_next, brep_next - brep_t], dim=-1))
        brep_goal_delta = self.brep_delta_proj(torch.cat([brep_t, brep_goal, brep_goal - brep_t], dim=-1))
        state_memory = self._brep_token_with_source(brep_t, 0).unsqueeze(1)
        transition_memory = torch.stack(
            [
                self._brep_token_with_source(brep_t, 0),
                self._brep_token_with_source(brep_next, 1),
                self._brep_token_with_source(brep_transition_delta, 3),
            ],
            dim=1,
        )
        goal_memory = torch.stack(
            [
                self._brep_token_with_source(brep_t, 0),
                self._brep_token_with_source(brep_goal, 2),
                self._brep_token_with_source(brep_goal_delta, 4),
            ],
            dim=1,
        )
        if brep_t_entities is not None:
            state_memory = torch.cat([state_memory, self._brep_tokens_with_source(brep_t_entities, 0)], dim=1)
            transition_memory = torch.cat([transition_memory, self._brep_tokens_with_source(brep_t_entities, 0)], dim=1)
            goal_memory = torch.cat([goal_memory, self._brep_tokens_with_source(brep_t_entities, 0)], dim=1)
        if brep_next_entities is not None:
            transition_memory = torch.cat([transition_memory, self._brep_tokens_with_source(brep_next_entities, 1)], dim=1)
        if brep_goal_entities is not None:
            goal_memory = torch.cat([goal_memory, self._brep_tokens_with_source(brep_goal_entities, 2)], dim=1)
        return (
            self.add_context_type(state_memory, 1),
            self.add_context_type(transition_memory, 1),
            self.add_context_type(goal_memory, 1),
        )

    def build_brep_global_summary(
        self,
        brep_graphs: dict[str, Any] | None,
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if brep_graphs is None:
            return None
        global_dim = int((self.intent_evidence_cfg or {}).get("brep_global_dim", 12))

        def zeros() -> torch.Tensor:
            return torch.zeros(batch_size, global_dim, dtype=torch.float32, device=device)

        def global_features(graph: Any) -> torch.Tensor:
            if not isinstance(graph, dict) or not isinstance(graph.get("global_features"), torch.Tensor):
                return zeros()
            value = graph["global_features"].to(device=device).float()
            if value.shape[-1] < global_dim:
                pad = value.new_zeros(value.shape[0], global_dim - value.shape[-1])
                value = torch.cat([value, pad], dim=-1)
            return _finite_hidden(value[..., :global_dim]).float()

        if isinstance(brep_graphs.get("history"), list) and brep_graphs["history"]:
            history_graphs = brep_graphs["history"]
            brep_t = global_features(history_graphs[-1])
            brep_next = brep_t
        else:
            brep_t = global_features(brep_graphs.get("t"))
            brep_next = global_features(brep_graphs.get("next"))
        brep_goal = global_features(brep_graphs.get("goal"))
        next_delta = brep_next - brep_t
        goal_delta = brep_goal - brep_t
        return torch.cat(
            [
                brep_t,
                brep_next,
                brep_goal,
                next_delta,
                goal_delta,
                goal_delta.abs(),
            ],
            dim=-1,
        )

    def forward(
        self,
        current: torch.Tensor,
        next_tokens: torch.Tensor,
        goal: torch.Tensor,
        metadata: torch.Tensor | None = None,
        metadata_mask: torch.Tensor | None = None,
        profile_bbox_local: torch.Tensor | None = None,
        profile_bbox_local_mask: torch.Tensor | None = None,
        profile_curve_params_local: torch.Tensor | None = None,
        profile_curve_param_local_mask: torch.Tensor | None = None,
        profile_curve_type_targets: torch.Tensor | None = None,
        profile_curve_outer_targets: torch.Tensor | None = None,
        profile_curve_valid_mask: torch.Tensor | None = None,
        profile_curve_loop_id: torch.Tensor | None = None,
        profile_curve_loop_id_mask: torch.Tensor | None = None,
        count_classes: torch.Tensor | None = None,
        count_mask: torch.Tensor | None = None,
        class_targets: dict[str, torch.Tensor] | None = None,
        theta: torch.Tensor | None = None,
        theta_mask: torch.Tensor | None = None,
        geometry: torch.Tensor | None = None,
        geometry_mask: torch.Tensor | None = None,
        brep_graphs: dict[str, dict[str, torch.Tensor]] | None = None,
        history_tokens: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        transition_delta_override: torch.Tensor | None = None,
        goal_delta_override: torch.Tensor | None = None,
        feature_grammar_type_source: str | None = None,
        feature_grammar_valid_source: str | None = None,
        feature_grammar_gt_type_prob: float | None = None,
        feature_grammar_gt_valid_prob: float | None = None,
        action_expert_route_source: str | None = None,
        action_expert_gt_route_prob: float | None = None,
        typed_condition_source: str | None = None,
        typed_condition_gt_probability: float | None = None,
        typed_fsq_target_indices: torch.Tensor | None = None,
        typed_fsq_target_mask: torch.Tensor | None = None,
        enable_typed_fsq_geometry: bool | None = None,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        if current.ndim != 3:
            raise ValueError(f"Expected [batch, tokens, dim], got {tuple(current.shape)}")
        current = _finite_hidden(current)
        next_tokens = _finite_hidden(next_tokens)
        goal = _finite_hidden(goal)
        history_tokens = _finite_optional(history_tokens)
        metadata = _finite_optional(metadata)
        profile_bbox_local = _finite_optional(profile_bbox_local)
        profile_curve_params_local = _finite_optional(profile_curve_params_local)
        theta = _finite_optional(theta)
        geometry = _finite_optional(geometry)
        transition_delta_override = _finite_optional(transition_delta_override)
        goal_delta_override = _finite_optional(goal_delta_override)
        batch_size = current.shape[0]
        effective_typed_condition_source = str(
            typed_condition_source if typed_condition_source is not None else self.typed_condition_source
        ).lower()
        effective_typed_condition_gt_probability = float(
            self.typed_condition_gt_probability
            if typed_condition_gt_probability is None
            else typed_condition_gt_probability
        )
        state_memory, transition_memory, goal_memory = self.build_grouped_memory(
            current,
            next_tokens,
            goal,
            transition_delta_override=transition_delta_override,
            goal_delta_override=goal_delta_override,
        )
        history_memory = self.build_temporal_history_memory(
            history_tokens,
            history_mask,
            brep_graphs if self.brep_fusion_mode == "early" else None,
        )
        if history_memory is not None:
            state_memory = torch.cat([state_memory, history_memory], dim=1)
            transition_memory = torch.cat([transition_memory, history_memory], dim=1)
            goal_memory = torch.cat([goal_memory, history_memory], dim=1)
        brep_memory = self.build_brep_grouped_memory(brep_graphs) if self.brep_use_grouped_memory else None
        if brep_memory is not None:
            brep_state_memory, brep_transition_memory, brep_goal_memory = brep_memory
            state_memory = torch.cat([state_memory, brep_state_memory], dim=1)
            transition_memory = torch.cat([transition_memory, brep_transition_memory], dim=1)
            goal_memory = torch.cat([goal_memory, brep_goal_memory], dim=1)
        state_memory = _finite_hidden(state_memory)
        transition_memory = _finite_hidden(transition_memory)
        goal_memory = _finite_hidden(goal_memory)
        intent_token: torch.Tensor | None = None
        fusion_usage_metrics: dict[str, torch.Tensor] = {}
        if self.intent_evidence_encoder is not None:
            brep_global_summary = self.build_brep_global_summary(
                brep_graphs,
                batch_size=batch_size,
                device=current.device,
            )
            intent_token, intent_debug = self.intent_evidence_encoder(
                current=current,
                next_tokens=next_tokens,
                goal=goal,
                history_tokens=history_tokens,
                history_mask=history_mask,
                metadata=metadata,
                metadata_mask=metadata_mask,
                brep_global_summary=brep_global_summary,
            )
            fusion_usage_metrics.update(intent_debug)
        fused_memory: torch.Tensor | None = None
        if self.multimodal_fusion is not None:
            fusion_outputs = self.multimodal_fusion(
                state_memory=state_memory,
                transition_memory=transition_memory,
                goal_memory=goal_memory,
                intent_token=intent_token,
            )
            state_memory = fusion_outputs["state_memory"]
            transition_memory = fusion_outputs["transition_memory"]
            goal_memory = fusion_outputs["goal_memory"]
            fused_memory = fusion_outputs["fused_memory"]
            fusion_debug = fusion_outputs.get("debug")
            if isinstance(fusion_debug, dict):
                fusion_usage_metrics.update(fusion_debug)
        else:
            fused_memory = torch.cat(
                [state_memory, transition_memory, goal_memory]
                + ([intent_token] if isinstance(intent_token, torch.Tensor) else []),
                dim=1,
            )
        fused_memory = _finite_hidden(fused_memory)
        transition_pool = transition_memory.mean(dim=1)
        goal_pool = goal_memory.mean(dim=1)

        stage1_queries = self.expand_queries(
            torch.cat([self.anchor_query, self.plane_query, self.profile_range_query], dim=0),
            batch_size,
        )
        stage1_hidden = _finite_hidden(self.stage1_decoder(stage1_queries, fused_memory))
        anchor_hidden = stage1_hidden[:, 0]
        plane_hidden = stage1_hidden[:, 1]
        profile_range_hidden = stage1_hidden[:, 2]

        stage1_context = self.add_context_type(stage1_hidden, 0)
        stage2_memory_parts = [fused_memory, stage1_context]
        metadata_context = self.metadata_token(batch_size, current.device, metadata, metadata_mask)
        if metadata_context is not None:
            stage2_memory_parts.append(metadata_context)
        stage2_memory = _finite_hidden(torch.cat(stage2_memory_parts, dim=1))
        stage2_queries = self.expand_queries(
            torch.cat([self.action_plan_query, self.count_query, self.exec_query], dim=0),
            batch_size,
        )
        stage2_hidden = _finite_hidden(self.stage2_decoder(stage2_queries, stage2_memory))
        action_plan_hidden = stage2_hidden[:, 0]
        count_hidden = stage2_hidden[:, 1]
        exec_hidden = stage2_hidden[:, 2]

        moe_debug: dict[str, dict[str, torch.Tensor]] = {}

        continuous_tokens = torch.stack([plane_hidden, profile_range_hidden, exec_hidden], dim=1)
        continuous_tokens, debug = self.continuous_geometry_moe(
            continuous_tokens,
            _make_context(anchor_hidden, count_hidden, transition_pool, goal_pool),
        )
        continuous_tokens = _finite_hidden(continuous_tokens)
        if debug:
            moe_debug["continuous_geometry"] = debug
        plane_hidden_geo = continuous_tokens[:, 0]
        profile_range_hidden_geo = continuous_tokens[:, 1]
        exec_hidden_geo = continuous_tokens[:, 2]

        count_topology_hidden, debug = self.topology_moe(
            count_hidden,
            _make_context(profile_range_hidden_geo, action_plan_hidden, transition_pool),
        )
        count_topology_hidden = _finite_hidden(count_topology_hidden)
        if debug:
            moe_debug["topology"] = debug

        discrete_tokens = torch.stack([action_plan_hidden, exec_hidden_geo], dim=1)
        discrete_tokens, debug = self.discrete_moe(
            discrete_tokens,
            _make_context(profile_range_hidden_geo, count_topology_hidden, transition_pool, goal_pool),
        )
        discrete_tokens = _finite_hidden(discrete_tokens)
        if debug:
            moe_debug["discrete"] = debug
        action_discrete_hidden = discrete_tokens[:, 0]
        extent_discrete_hidden = discrete_tokens[:, 1]

        bbox_token_outputs: dict[str, torch.Tensor] = {}
        if self.bbox_tokenization_enabled:
            bbox_token_outputs = self.decode_bbox_tokenized(profile_range_hidden_geo)
            bbox_prior = bbox_token_outputs["bbox_prior"]
            bbox_residual = bbox_token_outputs["bbox_residual"]
            bbox_final = bbox_token_outputs["bbox_final"]
            bbox_center_size_prior = bbox_token_outputs["bbox_center_size_prior"]
            bbox_center_size_residual = bbox_token_outputs["bbox_center_size_residual"]
            bbox_center_size_final = bbox_token_outputs["bbox_center_size_final"]
        else:
            (
                bbox_prior,
                bbox_residual,
                bbox_final,
                bbox_center_size_prior,
                bbox_center_size_residual,
                bbox_center_size_final,
            ) = self.decode_bbox(profile_range_hidden_geo)
        bbox_anchor_hidden = self.curve_anchor_hidden(bbox_center_size_final)

        stage2_context = self.add_context_type(stage2_hidden, 1)
        loop_memory = torch.cat([fused_memory, stage1_context, stage2_context], dim=1)
        loop_hidden = _finite_hidden(self.loop_decoder(self.expand_queries(self.loop_queries, batch_size), loop_memory))
        loop_pool = loop_hidden.mean(dim=1)

        curve_positions = torch.arange(self.profile_curve_slots, device=current.device)
        curve_queries = self.expand_queries(
            self.curve_queries + self.curve_index_embed(curve_positions),
            batch_size,
        )
        curve_context = torch.cat(
            [
                fused_memory,
                self.add_context_type(stage1_hidden[:, 1:3], 2),
                self.add_context_type(stage2_hidden[:, 1:2], 2),
                self.add_context_type(loop_hidden, 3),
                self.add_context_type(bbox_anchor_hidden.unsqueeze(1), 2)
                if bbox_anchor_hidden is not None
                else transition_memory[:, :0],
            ],
            dim=1,
        )
        curve_hidden = _finite_hidden(self.curve_decoder(curve_queries, curve_context))

        curve_discrete_hidden, debug = self.discrete_moe(
            curve_hidden,
            _make_context(count_topology_hidden, profile_range_hidden_geo, loop_pool, action_discrete_hidden),
        )
        curve_discrete_hidden = _finite_hidden(curve_discrete_hidden)
        if debug:
            moe_debug["discrete_curve"] = debug

        curve_topology_hidden, debug = self.topology_moe(
            curve_hidden,
            _make_context(count_topology_hidden, profile_range_hidden_geo, loop_pool),
        )
        curve_topology_hidden = _finite_hidden(curve_topology_hidden)
        if debug:
            moe_debug["topology_curve"] = debug

        curve_continuous_hidden, debug = self.curve_continuous_moe(
            curve_hidden,
            _make_context(
                profile_range_hidden_geo,
                plane_hidden_geo,
                count_topology_hidden,
                curve_discrete_hidden.mean(dim=1),
            ),
        )
        curve_continuous_hidden = _finite_hidden(curve_continuous_hidden)
        if debug:
            moe_debug["curve_continuous"] = debug
        curve_continuous_hidden = self.apply_hierarchical_curve_condition(
            curve_continuous_hidden,
            bbox_anchor_hidden,
        )
        curve_continuous_hidden = _finite_hidden(curve_continuous_hidden)

        curve_consistency_hidden, debug = self.constraint_consistency_moe(
            curve_continuous_hidden,
            _make_context(profile_range_hidden_geo, count_topology_hidden, loop_pool, curve_discrete_hidden.mean(dim=1)),
        )
        curve_consistency_hidden = _finite_hidden(curve_consistency_hidden)
        if debug:
            moe_debug["constraint_consistency"] = debug
            curve_continuous_hidden = curve_consistency_hidden

        action_router_logits_value: torch.Tensor | None = None
        action_router_weights_value: torch.Tensor | None = None
        if self.action_expert_router is not None:
            action_expert_outputs = self.action_expert_router(
                action_hidden=action_discrete_hidden,
                extent_hidden=extent_discrete_hidden,
                count_hidden=count_topology_hidden,
                profile_hidden=profile_range_hidden_geo,
                plane_hidden=plane_hidden_geo,
                exec_hidden=exec_hidden_geo,
                curve_discrete_hidden=curve_discrete_hidden,
                curve_topology_hidden=curve_topology_hidden,
                curve_continuous_hidden=curve_continuous_hidden,
                transition_pool=transition_pool,
                goal_pool=goal_pool,
                external_intent_token=intent_token,
                operation_targets=(class_targets or {}).get("operation") if isinstance(class_targets, dict) else None,
                route_source=action_expert_route_source or self.action_expert_route_source,
                gt_route_prob=(
                    self.action_expert_gt_route_prob
                    if action_expert_gt_route_prob is None
                    else float(action_expert_gt_route_prob)
                ),
            )
            action_discrete_hidden = action_expert_outputs["action"]
            extent_discrete_hidden = action_expert_outputs["extent"]
            count_topology_hidden = action_expert_outputs["count"]
            profile_range_hidden_geo = action_expert_outputs["profile"]
            plane_hidden_geo = action_expert_outputs["plane"]
            exec_hidden_geo = action_expert_outputs["exec"]
            curve_discrete_hidden = action_expert_outputs["curve_discrete"]
            curve_topology_hidden = action_expert_outputs["curve_topology"]
            curve_continuous_hidden = action_expert_outputs["curve_continuous"]
            action_router_logits_value = action_expert_outputs["operation_router_logits"]
            action_router_weights_value = action_expert_outputs["operation_router_weights"]
            action_debug = action_expert_outputs.get("debug")
            if isinstance(action_debug, dict):
                moe_debug["action_type"] = action_debug
            # The action expert owns final typed hidden states, so refresh the
            # bbox anchor before typed geometry heads and grammar assembly.
            if self.bbox_tokenization_enabled:
                bbox_token_outputs = self.decode_bbox_tokenized(profile_range_hidden_geo)
                bbox_prior = bbox_token_outputs["bbox_prior"]
                bbox_residual = bbox_token_outputs["bbox_residual"]
                bbox_final = bbox_token_outputs["bbox_final"]
                bbox_center_size_prior = bbox_token_outputs["bbox_center_size_prior"]
                bbox_center_size_residual = bbox_token_outputs["bbox_center_size_residual"]
                bbox_center_size_final = bbox_token_outputs["bbox_center_size_final"]
            else:
                (
                    bbox_prior,
                    bbox_residual,
                    bbox_final,
                    bbox_center_size_prior,
                    bbox_center_size_residual,
                    bbox_center_size_final,
                ) = self.decode_bbox(profile_range_hidden_geo)

        class_logits: dict[str, torch.Tensor] = {}
        for name, head in self.class_heads.items():
            if name == "operation" and isinstance(action_router_logits_value, torch.Tensor):
                class_logits[name] = action_router_logits_value
            elif name in {"extent_type", "start_extent_type", "extent_one_type", "extent_two_type"}:
                class_logits[name] = head(extent_discrete_hidden)
            else:
                class_logits[name] = head(action_discrete_hidden)
        curve_valid_logits_value = self.curve_valid_head(curve_discrete_hidden).squeeze(-1)
        curve_loop_id_logits_value = self.curve_loop_id_head(curve_topology_hidden)
        profile_curve_type_logits_value = (
            self.profile_curve_type_head(curve_discrete_hidden)
            if self.profile_curve_type_head is not None
            else None
        )
        profile_curve_outer_logits_value = (
            self.profile_curve_outer_head(curve_discrete_hidden)
            if self.profile_curve_outer_head is not None
            else None
        )
        # Predicted typed tokens are always produced for mapper supervision.
        typed_discrete_token_pred: torch.Tensor | None = None
        if self.typed_discrete_mapper_head is not None:
            typed_discrete_token_pred = F.normalize(
                self.typed_discrete_mapper_head(
                    torch.cat([action_discrete_hidden, extent_discrete_hidden], dim=-1)
                ).float(),
                dim=-1,
            )

        # Teacher tokenizers are evaluated once and reused by both alignment
        # losses and the GT -> mixed -> predicted conditioning bridge.
        typed_discrete_outputs: dict[str, torch.Tensor] | None = None
        typed_discrete_teacher_token: torch.Tensor | None = None
        if self.typed_discrete_tokenizer is not None and class_targets is not None:
            typed_discrete_outputs = self.typed_discrete_tokenizer(class_targets)
            teacher_token = typed_discrete_outputs.get("token")
            if isinstance(teacher_token, torch.Tensor):
                typed_discrete_teacher_token = teacher_token

        typed_discrete_token_condition, discrete_condition_mask = _select_condition_tensor(
            typed_discrete_token_pred,
            typed_discrete_teacher_token,
            source=effective_typed_condition_source,
            gt_probability=effective_typed_condition_gt_probability,
            training=self.training,
        )

        typed_topology_global_token_pred: torch.Tensor | None = None
        typed_topology_curve_tokens_pred: torch.Tensor | None = None
        if self.typed_topology_global_mapper_head is not None and self.typed_topology_curve_mapper_head is not None:
            global_parts = [count_topology_hidden, loop_pool, curve_topology_hidden.mean(dim=1)]
            curve_parts = [curve_topology_hidden, curve_discrete_hidden]
            if typed_discrete_token_condition is not None:
                global_parts.append(typed_discrete_token_condition.to(count_topology_hidden.dtype))
                curve_parts.append(
                    typed_discrete_token_condition[:, None, :]
                    .expand(-1, curve_topology_hidden.shape[1], -1)
                    .to(curve_topology_hidden.dtype)
                )
            typed_topology_global_token_pred = F.normalize(
                self.typed_topology_global_mapper_head(torch.cat(global_parts, dim=-1)).float(),
                dim=-1,
            )
            typed_topology_curve_tokens_pred = F.normalize(
                self.typed_topology_curve_mapper_head(torch.cat(curve_parts, dim=-1)).float(),
                dim=-1,
            )

        typed_topology_outputs: dict[str, torch.Tensor] | None = None
        typed_topology_teacher_global: torch.Tensor | None = None
        typed_topology_teacher_curves: torch.Tensor | None = None
        if (
            self.typed_topology_tokenizer is not None
            and count_classes is not None
            and count_mask is not None
            and profile_curve_type_targets is not None
            and profile_curve_outer_targets is not None
            and profile_curve_valid_mask is not None
            and profile_curve_loop_id is not None
            and profile_curve_loop_id_mask is not None
        ):
            typed_topology_outputs = self.typed_topology_tokenizer(
                count_classes=count_classes,
                count_mask=count_mask,
                curve_type_targets=profile_curve_type_targets,
                curve_outer_targets=profile_curve_outer_targets,
                curve_valid_mask=profile_curve_valid_mask,
                curve_loop_id=profile_curve_loop_id,
                curve_loop_id_mask=profile_curve_loop_id_mask,
                discrete_token=typed_discrete_teacher_token.detach()
                if isinstance(typed_discrete_teacher_token, torch.Tensor)
                else None,
            )
            teacher_global = typed_topology_outputs.get("global_token")
            teacher_curves = typed_topology_outputs.get("curve_tokens")
            if isinstance(teacher_global, torch.Tensor):
                typed_topology_teacher_global = teacher_global
            if isinstance(teacher_curves, torch.Tensor):
                typed_topology_teacher_curves = teacher_curves

        typed_topology_global_token_condition, topology_condition_mask = _select_condition_tensor(
            typed_topology_global_token_pred,
            typed_topology_teacher_global,
            source=effective_typed_condition_source,
            gt_probability=effective_typed_condition_gt_probability,
            training=self.training,
        )
        typed_topology_curve_tokens_condition, _ = _select_condition_tensor(
            typed_topology_curve_tokens_pred,
            typed_topology_teacher_curves,
            source=effective_typed_condition_source,
            gt_probability=effective_typed_condition_gt_probability,
            training=self.training,
            use_gt_mask=topology_condition_mask,
        )

        loop_aux_outputs: dict[str, torch.Tensor] = {}
        if self.loop_topology_aux_head is not None:
            loop_aux_outputs = self.loop_topology_aux_head(curve_topology_hidden)

        theta_prediction = self.theta_head(exec_hidden_geo)
        geometry_prediction: torch.Tensor | None = None
        if self.geometry_head is not None:
            geometry_prediction = self.geometry_head(
                torch.cat([plane_hidden_geo, profile_range_hidden_geo, count_topology_hidden], dim=-1)
            )
        placement_outputs: dict[str, torch.Tensor | None] = {}
        if self.placement_decoder is not None:
            placement_outputs = self.placement_decoder(
                plane_hidden=plane_hidden_geo,
                profile_range_hidden=profile_range_hidden_geo,
                exec_hidden=exec_hidden_geo,
                bbox_prior=bbox_prior,
                discrete_token=typed_discrete_token_condition,
                topology_token=typed_topology_global_token_condition,
            )
            theta_value = placement_outputs.get("theta")
            if isinstance(theta_value, torch.Tensor):
                theta_prediction = theta_value
            geometry_value = placement_outputs.get("geometry")
            if isinstance(geometry_value, torch.Tensor):
                geometry_prediction = geometry_value
            if self.bbox_gate_enabled:
                bbox_final = self.ordered_bbox(placement_outputs["bbox_final"])
                bbox_residual = bbox_final - bbox_prior
                bbox_center_size_final = self.corners_to_center_size(bbox_final)
                bbox_center_size_residual = bbox_center_size_final - bbox_center_size_prior

        moe_load_balance_loss, moe_usage_metrics = _aggregate_moe_debug(moe_debug, current.device)
        moe_load_balance_loss = _finite_hidden(moe_load_balance_loss)
        outputs: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "class_logits": class_logits,
            "theta": theta_prediction,
            "profile_bbox_prior_local": bbox_prior,
            "profile_bbox_residual_local": bbox_residual,
            "profile_bbox_final_local": bbox_final,
            "profile_bbox_center_size_prior_local": bbox_center_size_prior,
            "profile_bbox_center_size_residual_local": bbox_center_size_residual,
            "profile_bbox_center_size_final_local": bbox_center_size_final,
            "count_logits": self.count_head(count_topology_hidden),
            "curve_valid_logits": curve_valid_logits_value,
            "curve_loop_id_logits": curve_loop_id_logits_value,
            "moe_router_debug": moe_debug,
            "moe_load_balance_loss": moe_load_balance_loss,
            "moe_usage_metrics": moe_usage_metrics,
        }
        if isinstance(action_router_logits_value, torch.Tensor):
            outputs["operation_router_logits"] = action_router_logits_value
        if isinstance(action_router_weights_value, torch.Tensor):
            outputs["operation_router_weights"] = action_router_weights_value
        if isinstance(intent_token, torch.Tensor):
            outputs["intent_evidence_token"] = intent_token
        if fusion_usage_metrics:
            outputs["fusion_usage_metrics"] = fusion_usage_metrics
        if typed_discrete_token_pred is not None:
            outputs["typed_discrete_token"] = typed_discrete_token_pred
        if typed_topology_global_token_pred is not None:
            outputs["typed_topology_global_token"] = typed_topology_global_token_pred
        if typed_topology_curve_tokens_pred is not None:
            outputs["typed_topology_curve_tokens"] = typed_topology_curve_tokens_pred
        if typed_discrete_outputs is not None:
            outputs["typed_discrete_tokenizer_outputs"] = typed_discrete_outputs
        if typed_topology_outputs is not None:
            outputs["typed_topology_tokenizer_outputs"] = typed_topology_outputs
        if typed_discrete_token_condition is not None:
            outputs["typed_discrete_condition_token"] = typed_discrete_token_condition
        if typed_topology_global_token_condition is not None:
            outputs["typed_topology_global_condition_token"] = typed_topology_global_token_condition
        if typed_topology_curve_tokens_condition is not None:
            outputs["typed_topology_curve_condition_tokens"] = typed_topology_curve_tokens_condition
        if discrete_condition_mask is not None:
            outputs["typed_discrete_condition_gt_fraction"] = discrete_condition_mask.float().mean()
        else:
            outputs["typed_discrete_condition_gt_fraction"] = current.new_tensor(
                1.0 if effective_typed_condition_source == "gt" else 0.0
            )
        if topology_condition_mask is not None:
            outputs["typed_topology_condition_gt_fraction"] = topology_condition_mask.float().mean()
        else:
            outputs["typed_topology_condition_gt_fraction"] = current.new_tensor(
                1.0 if effective_typed_condition_source == "gt" else 0.0
            )
        if loop_aux_outputs:
            outputs.update(loop_aux_outputs)
        if placement_outputs:
            bbox_delta = placement_outputs.get("bbox_delta")
            bbox_gate = placement_outputs.get("bbox_gate")
            bbox_gated_delta = placement_outputs.get("bbox_gated_delta")
            if isinstance(bbox_delta, torch.Tensor):
                outputs["profile_bbox_delta_local"] = bbox_delta
            if isinstance(bbox_gate, torch.Tensor):
                outputs["profile_bbox_gate"] = bbox_gate
            if isinstance(bbox_gated_delta, torch.Tensor):
                outputs["profile_bbox_gated_delta_local"] = bbox_gated_delta
        if bbox_token_outputs:
            outputs.update(
                {
                    "profile_bbox_token_logits": bbox_token_outputs["bbox_token_logits"],
                    "profile_bbox_token_prior_transformed": bbox_token_outputs["bbox_token_prior"],
                    "profile_bbox_token_residual_transformed": bbox_token_outputs["bbox_token_residual"],
                    "profile_bbox_token_final_transformed": bbox_token_outputs["bbox_token_final"],
                    "profile_bbox_token_range_low": bbox_token_outputs["bbox_token_range_low"],
                    "profile_bbox_token_range_high": bbox_token_outputs["bbox_token_range_high"],
                    "profile_bbox_token_coordinate_scale": bbox_token_outputs["bbox_token_coordinate_scale"],
                }
            )
        if geometry_prediction is not None:
            outputs["geometry"] = geometry_prediction
        if self.profile_curve_param_head is not None:
            outputs["profile_curve_params"] = self.profile_curve_param_head(curve_continuous_hidden)
        if (
            self.curve_local_param_mode == "bbox_relative"
            and self.curve_relative_tokenization_enabled
            and self.curve_relative_token_logits_head is not None
            and self.curve_relative_token_residual_head is not None
        ):
            tokenized_curve = self.curve_local_from_bbox_relative_tokenized(curve_continuous_hidden, bbox_final)
            outputs["profile_curve_params_local_prior"] = tokenized_curve["prior"]
            outputs["profile_curve_params_local_residual"] = tokenized_curve["residual"]
            outputs["profile_curve_params_local"] = tokenized_curve["final"]
            outputs["profile_curve_params_local_normalized_prior"] = tokenized_curve["prior_norm"]
            outputs["profile_curve_params_local_normalized_residual"] = tokenized_curve["residual_relative"]
            outputs["profile_curve_params_local_normalized"] = tokenized_curve["final_norm"]
            outputs["profile_curve_params_relative"] = tokenized_curve["relative"]
            outputs["profile_curve_params_relative_prior"] = tokenized_curve["relative_prior"]
            outputs["profile_curve_relative_token_logits"] = tokenized_curve["relative_token_logits"]
            outputs["profile_curve_relative_token_range_low"] = tokenized_curve["relative_token_range_low"]
            outputs["profile_curve_relative_token_range_high"] = tokenized_curve["relative_token_range_high"]
        elif self.profile_curve_local_param_raw_head is not None and self.profile_curve_local_param_residual_head is not None:
            raw = self.profile_curve_local_param_raw_head(curve_continuous_hidden)
            residual = self.profile_curve_local_param_residual_head(curve_continuous_hidden)
            if self.curve_local_param_mode == "bbox_relative":
                prior, curve_residual, final, prior_norm, residual_norm, final_norm = (
                    self.curve_local_from_bbox_relative(raw, residual, bbox_final)
                )
                outputs["profile_curve_params_local_normalized_prior"] = prior_norm
                outputs["profile_curve_params_local_normalized_residual"] = residual_norm
                outputs["profile_curve_params_local_normalized"] = final_norm
                outputs["profile_curve_params_relative"] = torch.cat(
                    [
                        final_norm[..., 0:2],
                        final_norm[..., 2:4] - final_norm[..., 0:2],
                        final_norm[..., 4:6] - 0.5 * (final_norm[..., 0:2] + final_norm[..., 2:4]),
                        final_norm[..., 6:7],
                    ],
                    dim=-1,
                )
            elif self.use_bbox_normalized_curve_params:
                prior, curve_residual, final, prior_norm, residual_norm, final_norm = (
                    self.curve_local_from_bbox_normalized(raw, residual, bbox_final)
                )
                outputs["profile_curve_params_local_normalized_prior"] = prior_norm
                outputs["profile_curve_params_local_normalized_residual"] = residual_norm
                outputs["profile_curve_params_local_normalized"] = final_norm
            else:
                prior, curve_residual, final = self.curve_local_from_bbox(raw, residual, bbox_final)
            outputs["profile_curve_params_local_prior"] = prior
            outputs["profile_curve_params_local_residual"] = curve_residual
            outputs["profile_curve_params_local"] = final
        if profile_curve_type_logits_value is not None:
            outputs["profile_curve_type_logits"] = profile_curve_type_logits_value
        if profile_curve_outer_logits_value is not None:
            outputs["profile_curve_outer_logits"] = profile_curve_outer_logits_value
        if self.profile_geometry_code_head is not None and self.profile_geometry_vq is not None:
            geometry_code_summary = torch.cat(
                [
                    profile_range_hidden_geo,
                    count_topology_hidden,
                    loop_pool,
                    curve_discrete_hidden.mean(dim=1),
                    curve_continuous_hidden.mean(dim=1),
                ],
                dim=-1,
            )
            code_logits = self.profile_geometry_code_head(geometry_code_summary).view(
                batch_size,
                self.profile_geometry_vq.num_codebooks,
                self.profile_geometry_vq.codebook_size,
            )
            outputs["profile_geometry_code_logits"] = code_logits
            decoded_inputs_ready = (
                isinstance(profile_curve_type_logits_value, torch.Tensor)
                and isinstance(profile_curve_outer_logits_value, torch.Tensor)
                and isinstance(curve_valid_logits_value, torch.Tensor)
                and isinstance(curve_loop_id_logits_value, torch.Tensor)
                and isinstance(outputs.get("count_logits"), dict)
            )
            if decoded_inputs_ready:
                count_logits_for_decode = outputs["count_logits"]
                count_pred = torch.stack(
                    [count_logits_for_decode[key].float().argmax(dim=-1) for key in self.count_keys],
                    dim=-1,
                )
                count_pred_mask = torch.ones_like(count_pred, dtype=torch.bool)
                valid_pred = curve_valid_logits_value.float() > 0.0
                loop_pred = curve_loop_id_logits_value.float().argmax(dim=-1)
                decoded = self.profile_geometry_vq.decode_from_embeddings(
                    self.profile_geometry_vq.soft_code_embeddings(code_logits),
                    curve_type_targets=profile_curve_type_logits_value.float().argmax(dim=-1),
                    curve_outer_targets=profile_curve_outer_logits_value.float().argmax(dim=-1),
                    curve_valid_mask=valid_pred,
                    curve_loop_id=loop_pred,
                    curve_loop_id_mask=valid_pred,
                    count_classes=count_pred,
                    count_mask=count_pred_mask,
                )
                outputs["profile_geometry_bbox_local"] = decoded["bbox_local"]
                outputs["profile_geometry_curve_params_local"] = decoded["curve_params_local"]
                if self.profile_geometry_vq_use_decoded_geometry:
                    bbox_prior = bbox_final
                    bbox_final = decoded["bbox_local"]
                    bbox_center_size_prior = bbox_center_size_final
                    bbox_center_size_final = self.corners_to_center_size(bbox_final)
                    bbox_residual = bbox_final - bbox_prior
                    bbox_center_size_residual = bbox_center_size_final - bbox_center_size_prior
                    outputs.update(
                        {
                            "profile_bbox_vq_anchor_local": bbox_prior,
                            "profile_bbox_prior_local": bbox_prior,
                            "profile_bbox_residual_local": bbox_residual,
                            "profile_bbox_final_local": bbox_final,
                            "profile_bbox_center_size_prior_local": bbox_center_size_prior,
                            "profile_bbox_center_size_residual_local": bbox_center_size_residual,
                            "profile_bbox_center_size_final_local": bbox_center_size_final,
                            "profile_curve_params_local": decoded["curve_params_local"],
                        }
                    )
                    for stale_key in (
                        "profile_curve_params_local_normalized_prior",
                        "profile_curve_params_local_normalized_residual",
                        "profile_curve_params_local_normalized",
                        "profile_curve_params_relative",
                        "profile_curve_params_relative_prior",
                    ):
                        outputs.pop(stale_key, None)
        fsq_path_enabled = True if enable_typed_fsq_geometry is None else bool(enable_typed_fsq_geometry)
        if (
            fsq_path_enabled
            and self.typed_fsq_code_predictor is not None
            and self.typed_fsq_geometry_tokenizer is not None
        ):
            fsq_code_logits = self.typed_fsq_code_predictor(
                exec_hidden=exec_hidden_geo,
                plane_hidden=plane_hidden_geo,
                bbox_hidden=profile_range_hidden_geo,
                curve_hidden=curve_continuous_hidden,
            )
            outputs["typed_fsq_code_logits"] = fsq_code_logits

            predicted_type_ids = (
                profile_curve_type_logits_value.float().argmax(dim=-1)
                if isinstance(profile_curve_type_logits_value, torch.Tensor)
                else torch.zeros(
                    batch_size,
                    self.profile_curve_slots,
                    dtype=torch.long,
                    device=current.device,
                )
            )
            predicted_valid = curve_valid_logits_value.float() > 0.0

            def select_structure_condition(
                predicted: torch.Tensor,
                teacher: torch.Tensor | None,
                *,
                source: str,
                probability: float,
                use_gt_mask: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                source = str(source).lower()
                if teacher is None or source == "pred" or not self.training:
                    return predicted, predicted.new_zeros((batch_size,), dtype=torch.bool)
                teacher = teacher.detach().to(device=predicted.device, dtype=predicted.dtype)
                if source == "gt":
                    use_gt = predicted.new_ones((batch_size,), dtype=torch.bool)
                elif source == "scheduled":
                    use_gt = (
                        use_gt_mask.bool()
                        if isinstance(use_gt_mask, torch.Tensor)
                        else torch.rand(batch_size, device=predicted.device) < float(probability)
                    )
                else:
                    use_gt = predicted.new_ones((batch_size,), dtype=torch.bool)
                mask = use_gt
                while mask.ndim < predicted.ndim:
                    mask = mask.unsqueeze(-1)
                return torch.where(mask, teacher, predicted), use_gt

            type_source = str(feature_grammar_type_source or "config").lower()
            if type_source == "config":
                type_source = "gt" if self.feature_step_grammar_cfg.get(
                    "use_gt_types_during_training", True
                ) else "pred"
            valid_source = str(feature_grammar_valid_source or "config").lower()
            if valid_source == "config":
                valid_source = "gt" if self.feature_step_grammar_cfg.get(
                    "use_gt_valid_during_training", True
                ) else "pred"
            decode_type_ids, type_gt_mask = select_structure_condition(
                predicted_type_ids,
                profile_curve_type_targets,
                source=type_source,
                probability=(
                    1.0 if feature_grammar_gt_type_prob is None else float(feature_grammar_gt_type_prob)
                ),
            )
            decode_valid, valid_gt_mask = select_structure_condition(
                predicted_valid,
                profile_curve_valid_mask,
                source=valid_source,
                probability=(
                    1.0 if feature_grammar_gt_valid_prob is None else float(feature_grammar_gt_valid_prob)
                ),
                use_gt_mask=(
                    type_gt_mask
                    if type_source == "scheduled" and valid_source == "scheduled"
                    else None
                ),
            )
            outputs["typed_fsq_type_condition_gt_fraction"] = type_gt_mask.float().mean()
            outputs["typed_fsq_valid_condition_gt_fraction"] = valid_gt_mask.float().mean()

            fsq_decoded = self.typed_fsq_geometry_tokenizer.decode_logits(
                fsq_code_logits,
                curve_type_ids=decode_type_ids,
                curve_valid_mask=decode_valid,
                hard=not self.training,
                temperature=self.typed_fsq_decode_temperature,
            )
            outputs.update(
                {
                    "typed_fsq_pred_token_indices": fsq_decoded["token_indices"],
                    "typed_fsq_pred_codes": fsq_decoded["codes"],
                    "typed_fsq_theta_raw": fsq_decoded["theta"],
                    "typed_fsq_sketch_raw": fsq_decoded["sketch"],
                    "typed_fsq_bbox_local": fsq_decoded["bbox_local"],
                    "typed_fsq_curve_params_relative": fsq_decoded["curve_params_relative"],
                    "typed_fsq_curve_params_local": fsq_decoded["curve_params_local"],
                    "typed_fsq_decode_type_ids": decode_type_ids,
                    "typed_fsq_decode_valid_mask": decode_valid,
                }
            )
            if isinstance(typed_fsq_target_indices, torch.Tensor) and isinstance(
                typed_fsq_target_mask, torch.Tensor
            ):
                outputs["typed_fsq_target_token_indices"] = typed_fsq_target_indices.long()
                outputs["typed_fsq_target_token_mask"] = typed_fsq_target_mask.bool()
            elif (
                theta is not None
                and theta_mask is not None
                and geometry is not None
                and geometry_mask is not None
                and profile_bbox_local is not None
                and profile_bbox_local_mask is not None
                and profile_curve_params_local is not None
                and profile_curve_param_local_mask is not None
                and profile_curve_type_targets is not None
                and profile_curve_valid_mask is not None
            ):
                with torch.no_grad():
                    fsq_targets = self.typed_fsq_geometry_tokenizer.encode(
                        theta=theta,
                        theta_mask=theta_mask,
                        sketch=geometry[..., : self.typed_fsq_geometry_tokenizer.sketch_dim],
                        sketch_mask=geometry_mask[..., : self.typed_fsq_geometry_tokenizer.sketch_dim],
                        bbox_local=profile_bbox_local,
                        bbox_local_mask=profile_bbox_local_mask,
                        curve_params_local=profile_curve_params_local,
                        curve_param_local_mask=profile_curve_param_local_mask,
                        curve_type_ids=profile_curve_type_targets,
                        curve_valid_mask=profile_curve_valid_mask,
                        quantize=True,
                    )
                outputs["typed_fsq_target_token_indices"] = fsq_targets["token_indices"]
                outputs["typed_fsq_target_token_mask"] = fsq_targets["token_mask"]

            if isinstance(outputs.get("profile_curve_params_local"), torch.Tensor):
                outputs.setdefault("aux_pre_fsq_curve_params_local", outputs["profile_curve_params_local"])
            if isinstance(outputs.get("profile_bbox_final_local"), torch.Tensor):
                outputs.setdefault("aux_pre_fsq_bbox_final_local", outputs["profile_bbox_final_local"])
            bbox_prior = bbox_final
            bbox_center_size_prior = bbox_center_size_final
            bbox_final = fsq_decoded["bbox_local"]
            bbox_center_size_final = self.corners_to_center_size(bbox_final)
            bbox_residual = bbox_final - bbox_prior
            bbox_center_size_residual = bbox_center_size_final - bbox_center_size_prior
            outputs.update(
                {
                    "profile_bbox_fsq_anchor_local": bbox_prior,
                    "profile_bbox_prior_local": bbox_prior,
                    "profile_bbox_residual_local": bbox_residual,
                    "profile_bbox_final_local": bbox_final,
                    "profile_bbox_center_size_prior_local": bbox_center_size_prior,
                    "profile_bbox_center_size_residual_local": bbox_center_size_residual,
                    "profile_bbox_center_size_final_local": bbox_center_size_final,
                    "profile_curve_params_local": fsq_decoded["curve_params_local"],
                    "profile_curve_params_relative": fsq_decoded["curve_params_relative"],
                    "profile_curve_params_bbox_relative": fsq_decoded["curve_params_relative"],
                }
            )
        if self.typed_continuous_code_head is not None and self.typed_continuous_tokenizer is not None:
            typed_summary_parts = [
                profile_range_hidden_geo,
                count_topology_hidden,
                loop_pool,
                curve_discrete_hidden.mean(dim=1),
                curve_continuous_hidden.mean(dim=1),
            ]
            if typed_discrete_token_condition is not None:
                typed_summary_parts.append(typed_discrete_token_condition.to(profile_range_hidden_geo.dtype))
            if typed_topology_global_token_condition is not None:
                typed_summary_parts.append(typed_topology_global_token_condition.to(profile_range_hidden_geo.dtype))
            typed_code_logits = self.typed_continuous_code_head(torch.cat(typed_summary_parts, dim=-1)).view(
                batch_size,
                self.typed_continuous_tokenizer.num_codebooks,
                self.typed_continuous_tokenizer.codebook_size,
            )
            outputs["typed_continuous_code_logits"] = typed_code_logits
            topology_dim = self.typed_continuous_tokenizer.topology_embedding_dim
            if typed_topology_global_token_condition is None:
                topology_global_for_decode = profile_range_hidden_geo.new_zeros(batch_size, topology_dim)
            else:
                topology_global_for_decode = typed_topology_global_token_condition
            if typed_topology_curve_tokens_condition is None:
                topology_curve_for_decode = profile_range_hidden_geo.new_zeros(
                    batch_size,
                    self.profile_curve_slots,
                    topology_dim,
                )
            else:
                topology_curve_for_decode = typed_topology_curve_tokens_condition
            typed_decoded = self.typed_continuous_tokenizer(
                code_logits=typed_code_logits,
                topology_global_token=topology_global_for_decode,
                topology_curve_tokens=topology_curve_for_decode,
            )
            outputs["typed_continuous_theta"] = typed_decoded["theta"]
            outputs["typed_continuous_sketch"] = typed_decoded["sketch"]
            outputs["typed_continuous_bbox_local"] = typed_decoded["bbox_local"]
            outputs["typed_continuous_curve_params_local"] = typed_decoded["curve_params_local"]
            if self.typed_continuous_use_decoded_geometry:
                bbox_prior = bbox_final
                bbox_final = typed_decoded["bbox_local"]
                bbox_center_size_prior = bbox_center_size_final
                bbox_center_size_final = self.corners_to_center_size(bbox_final)
                bbox_residual = bbox_final - bbox_prior
                bbox_center_size_residual = bbox_center_size_final - bbox_center_size_prior
                outputs.update(
                    {
                        "profile_bbox_typed_anchor_local": bbox_prior,
                        "profile_bbox_prior_local": bbox_prior,
                        "profile_bbox_residual_local": bbox_residual,
                        "profile_bbox_final_local": bbox_final,
                        "profile_bbox_center_size_prior_local": bbox_center_size_prior,
                        "profile_bbox_center_size_residual_local": bbox_center_size_residual,
                        "profile_bbox_center_size_final_local": bbox_center_size_final,
                        "profile_curve_params_local": typed_decoded["curve_params_local"],
                    }
                )
                for stale_key in (
                    "profile_curve_params_local_normalized_prior",
                    "profile_curve_params_local_normalized_residual",
                    "profile_curve_params_local_normalized",
                    "profile_curve_params_relative",
                    "profile_curve_params_relative_prior",
                ):
                    outputs.pop(stale_key, None)
        if self.profile_shape_decoder is not None:
            topology_for_shape = typed_topology_curve_tokens_condition
            if topology_for_shape is None:
                topology_for_shape = curve_topology_hidden
            loop_context = loop_aux_outputs.get("loop_context") if loop_aux_outputs else None
            shape_outputs = self.profile_shape_decoder(
                curve_hidden=curve_continuous_hidden,
                bbox=bbox_final,
                topology_curve_tokens=topology_for_shape,
                loop_context=loop_context,
            )
            curve_relative = shape_outputs["profile_curve_params_relative"]
            curve_local = shape_outputs["profile_curve_params_local"]
            outputs.update(
                {
                    "profile_curve_params_bbox_relative": curve_relative,
                    "profile_curve_params_relative": curve_relative,
                    "profile_curve_params_local_normalized": curve_relative,
                    "profile_curve_params_local": curve_local,
                }
            )
        if self.feature_step_grammar_head is not None and (
            not self.feature_step_use_fsq_geometry
            or isinstance(outputs.get("typed_fsq_curve_params_local"), torch.Tensor)
        ):
            grammar_curve_override: torch.Tensor | None = None
            if self.feature_step_use_fsq_geometry:
                fsq_curve_value = outputs.get("typed_fsq_curve_params_local")
                if isinstance(fsq_curve_value, torch.Tensor):
                    grammar_curve_override = fsq_curve_value
            elif self.feature_step_use_codebook_geometry:
                codebook_curve_value = outputs.get("typed_continuous_curve_params_local")
                if isinstance(codebook_curve_value, torch.Tensor):
                    grammar_curve_override = codebook_curve_value
            feature_outputs = self.feature_step_grammar_head(
                action_hidden=action_discrete_hidden,
                plane_hidden=plane_hidden_geo,
                profile_hidden=profile_range_hidden_geo,
                exec_hidden=exec_hidden_geo,
                curve_hidden=curve_continuous_hidden,
                bbox_anchor=bbox_final,
                curve_type_logits=profile_curve_type_logits_value,
                curve_valid_logits=curve_valid_logits_value,
                curve_type_targets=profile_curve_type_targets,
                curve_valid_targets=profile_curve_valid_mask,
                type_source=feature_grammar_type_source,
                valid_source=feature_grammar_valid_source,
                gt_type_prob=feature_grammar_gt_type_prob,
                gt_valid_prob=feature_grammar_gt_valid_prob,
                curve_params_override=grammar_curve_override,
            )
            outputs.update(feature_outputs)
            feature_curve_params = feature_outputs["feature_curve_params_local"]
            feature_bbox = feature_outputs["feature_bbox_from_curves_local"]
            if self.feature_step_use_grammar_outputs:
                if isinstance(outputs.get("profile_curve_params_local"), torch.Tensor):
                    outputs.setdefault("aux_pre_feature_curve_params_local", outputs["profile_curve_params_local"])
                if isinstance(outputs.get("profile_bbox_final_local"), torch.Tensor):
                    outputs.setdefault("aux_pre_feature_bbox_final_local", outputs["profile_bbox_final_local"])
                outputs["aux_feature_curve_params_local"] = feature_curve_params
                outputs["aux_feature_bbox_from_curves_local"] = feature_bbox
                outputs["profile_curve_params_local"] = feature_curve_params
                if self.feature_step_derive_bbox_from_curves:
                    bbox_prior = bbox_final
                    bbox_final = self.ordered_bbox(feature_bbox)
                    bbox_center_size_prior = bbox_center_size_final
                    bbox_center_size_final = self.corners_to_center_size(bbox_final)
                    bbox_residual = bbox_final - bbox_prior
                    bbox_center_size_residual = bbox_center_size_final - bbox_center_size_prior
                    outputs.update(
                        {
                            "profile_bbox_feature_anchor_local": bbox_prior,
                            "profile_bbox_prior_local": bbox_prior,
                            "profile_bbox_residual_local": bbox_residual,
                            "profile_bbox_final_local": bbox_final,
                            "profile_bbox_center_size_prior_local": bbox_center_size_prior,
                            "profile_bbox_center_size_residual_local": bbox_center_size_residual,
                            "profile_bbox_center_size_final_local": bbox_center_size_final,
                            "profile_curve_params_local": feature_curve_params,
                        }
                    )
                stale_geometry_keys = [
                    "profile_curve_params_local_normalized_prior",
                    "profile_curve_params_local_normalized_residual",
                    "profile_curve_params_local_normalized",
                    "profile_curve_params_relative_prior",
                    "profile_curve_params_bbox_relative",
                ]
                if not self.feature_step_use_fsq_geometry:
                    stale_geometry_keys.append("profile_curve_params_relative")
                else:
                    stale_geometry_keys.remove("profile_curve_params_bbox_relative")
                for stale_key in stale_geometry_keys:
                    outputs.pop(stale_key, None)
        curve_params_for_bbox = outputs.get("profile_curve_params_local")
        if self.bbox_geometry_calculator_enabled and isinstance(curve_params_for_bbox, torch.Tensor):
            bbox_anchor = bbox_final
            bbox_anchor_center_size = bbox_center_size_final
            calculated = self.bbox_from_curve_geometry(
                curve_params_for_bbox,
                bbox_anchor,
                curve_valid_logits=curve_valid_logits_value,
                curve_type_logits=profile_curve_type_logits_value,
                gt_valid_mask=profile_curve_valid_mask,
            )
            refined = self.apply_calculated_bbox_residual(calculated["bbox"], profile_range_hidden_geo)
            bbox_final = refined["bbox"]
            bbox_center_size_final = refined["center_size"]
            bbox_residual = bbox_final - bbox_prior
            bbox_center_size_residual = bbox_center_size_final - bbox_center_size_prior
            outputs.update(
                {
                    "profile_bbox_anchor_local": bbox_anchor,
                    "profile_bbox_anchor_center_size_local": bbox_anchor_center_size,
                    "profile_bbox_calculated_local": calculated["bbox"],
                    "profile_bbox_calculated_center_size_local": calculated["center_size"],
                    "profile_bbox_calculated_residual_local": refined["residual"],
                    "profile_bbox_calculated_center_size_residual_local": refined["center_size_residual"],
                    "profile_bbox_calculated_has_points": calculated["has_points"],
                    "profile_bbox_calculated_curve_valid_mask": calculated["curve_valid_mask"],
                    "profile_bbox_prior_local": bbox_prior,
                    "profile_bbox_residual_local": bbox_residual,
                    "profile_bbox_final_local": bbox_final,
                    "profile_bbox_center_size_prior_local": bbox_center_size_prior,
                    "profile_bbox_center_size_residual_local": bbox_center_size_residual,
                    "profile_bbox_center_size_final_local": bbox_center_size_final,
                }
            )
        if self.profile_embedding_head is not None:
            profile_summary = torch.cat(
                [
                    profile_range_hidden_geo,
                    count_topology_hidden,
                    loop_pool,
                    curve_discrete_hidden.mean(dim=1),
                    curve_continuous_hidden.mean(dim=1),
                ],
                dim=-1,
            )
            outputs["profile_embedding"] = F.normalize(self.profile_embedding_head(profile_summary).float(), dim=-1)
        if self.profile_bbox_token_embedding_head is not None:
            bbox_structured_summary = torch.cat(
                [profile_range_hidden_geo, count_topology_hidden, plane_hidden_geo],
                dim=-1,
            )
            outputs["profile_bbox_token_embedding"] = F.normalize(
                self.profile_bbox_token_embedding_head(bbox_structured_summary).float(),
                dim=-1,
            )
        if self.profile_count_token_embedding_head is not None:
            count_structured_summary = torch.cat(
                [count_topology_hidden, profile_range_hidden_geo, loop_pool],
                dim=-1,
            )
            outputs["profile_count_token_embedding"] = F.normalize(
                self.profile_count_token_embedding_head(count_structured_summary).float(),
                dim=-1,
            )
        if self.profile_curve_token_embedding_head is not None:
            curve_structured_summary = torch.cat(
                [curve_discrete_hidden, curve_topology_hidden, curve_continuous_hidden],
                dim=-1,
            )
            outputs["profile_curve_token_embeddings"] = F.normalize(
                self.profile_curve_token_embedding_head(curve_structured_summary).float(),
                dim=-1,
            )
        if self.bbox_embedding_head is not None:
            bbox_summary = torch.cat([profile_range_hidden_geo, count_topology_hidden, plane_hidden_geo], dim=-1)
            outputs["bbox_embedding"] = F.normalize(self.bbox_embedding_head(bbox_summary).float(), dim=-1)
        if (
            self.bbox_encoder is not None
            and profile_bbox_local is not None
            and profile_bbox_local_mask is not None
            and count_classes is not None
            and count_mask is not None
        ):
            outputs["bbox_encoder_outputs"] = self.bbox_encoder(
                bbox_local=profile_bbox_local,
                bbox_local_mask=profile_bbox_local_mask,
                count_classes=count_classes,
                count_mask=count_mask,
            )
        if (
            self.typed_continuous_tokenizer is not None
            and theta is not None
            and theta_mask is not None
            and geometry is not None
            and geometry_mask is not None
            and profile_bbox_local is not None
            and profile_bbox_local_mask is not None
            and profile_curve_params_local is not None
            and profile_curve_param_local_mask is not None
            and isinstance(typed_topology_outputs, dict)
            and isinstance(typed_topology_outputs.get("global_token"), torch.Tensor)
            and isinstance(typed_topology_outputs.get("curve_tokens"), torch.Tensor)
        ):
            sketch_dim = self.typed_continuous_tokenizer.sketch_dim
            outputs["typed_continuous_tokenizer_outputs"] = self.typed_continuous_tokenizer(
                theta=theta,
                theta_mask=theta_mask,
                sketch=geometry[..., :sketch_dim],
                sketch_mask=geometry_mask[..., :sketch_dim],
                bbox_local=profile_bbox_local,
                bbox_local_mask=profile_bbox_local_mask,
                curve_params_local=profile_curve_params_local,
                curve_param_local_mask=profile_curve_param_local_mask,
                topology_global_token=typed_topology_outputs["global_token"].detach(),
                topology_curve_tokens=typed_topology_outputs["curve_tokens"].detach(),
            )
        if (
            self.profile_geometry_vq is not None
            and profile_bbox_local is not None
            and profile_bbox_local_mask is not None
            and profile_curve_params_local is not None
            and profile_curve_param_local_mask is not None
            and profile_curve_type_targets is not None
            and profile_curve_outer_targets is not None
            and profile_curve_valid_mask is not None
            and profile_curve_loop_id is not None
            and profile_curve_loop_id_mask is not None
            and count_classes is not None
            and count_mask is not None
        ):
            outputs["profile_geometry_vq_outputs"] = self.profile_geometry_vq(
                bbox_local=profile_bbox_local,
                bbox_local_mask=profile_bbox_local_mask,
                curve_params_local=profile_curve_params_local,
                curve_param_local_mask=profile_curve_param_local_mask,
                curve_type_targets=profile_curve_type_targets,
                curve_outer_targets=profile_curve_outer_targets,
                curve_valid_mask=profile_curve_valid_mask,
                curve_loop_id=profile_curve_loop_id,
                curve_loop_id_mask=profile_curve_loop_id_mask,
                count_classes=count_classes,
                count_mask=count_mask,
            )
        if (
            self.profile_encoder is not None
            and profile_bbox_local is not None
            and profile_bbox_local_mask is not None
            and profile_curve_params_local is not None
            and profile_curve_param_local_mask is not None
            and profile_curve_type_targets is not None
            and profile_curve_outer_targets is not None
            and profile_curve_valid_mask is not None
            and profile_curve_loop_id is not None
            and profile_curve_loop_id_mask is not None
            and count_classes is not None
            and count_mask is not None
        ):
            outputs["profile_encoder_outputs"] = self.profile_encoder(
                bbox_local=profile_bbox_local,
                bbox_local_mask=profile_bbox_local_mask,
                curve_params_local=profile_curve_params_local,
                curve_param_local_mask=profile_curve_param_local_mask,
                curve_type_targets=profile_curve_type_targets,
                curve_outer_targets=profile_curve_outer_targets,
                curve_valid_mask=profile_curve_valid_mask,
                curve_loop_id=profile_curve_loop_id,
                curve_loop_id_mask=profile_curve_loop_id_mask,
                count_classes=count_classes,
                count_mask=count_mask,
            )
        return _sanitize_output_tree(outputs)
