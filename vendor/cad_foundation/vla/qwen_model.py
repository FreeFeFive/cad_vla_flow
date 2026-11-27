"""Qwen-backed multimodal typed autoregressive CAD-VLA policy.

The pretrained decoder is used as the shared planning backbone. Point clouds,
B-Rep state, dynamic entities, CAD history, and natural-language instructions
are represented as one causal prefix. The action suffix keeps the repository's
three typed output domains: static CAD tokens, sample-local entity pointers,
and dataset-specific geometry codes.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from cad_foundation.models.brep_encoder import BRepGraphEncoder
from cad_foundation.vla.model import (
    EntityTableEncoder,
    FeedForward,
    PointStateEncoder,
    _scale_backbone_gradient,
)
from cad_foundation.vla.refinement import ConditionalFlowRefiner, EffectValueHead, ScalarResidualExpert
from cad_foundation.vla.schema import TokenKind
from cad_foundation.vla.vocab import CADVLAVocabulary


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        source_dtype = value.dtype
        normalized = value.float() * torch.rsqrt(value.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(source_dtype)


class ResamplerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.source_norm = RMSNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self_norm = RMSNorm(dim)
        self.self_attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.feed_forward = FeedForward(dim, mlp_ratio, dropout)

    def forward(
        self,
        queries: torch.Tensor,
        source: torch.Tensor,
        source_mask: torch.Tensor,
    ) -> torch.Tensor:
        cross, _ = self.cross_attention(
            self.query_norm(queries),
            self.source_norm(source),
            self.source_norm(source),
            key_padding_mask=~source_mask.bool(),
            need_weights=False,
        )
        queries = queries + cross
        self_hidden = self.self_norm(queries)
        attended, _ = self.self_attention(self_hidden, self_hidden, self_hidden, need_weights=False)
        queries = queries + attended
        return queries + self.feed_forward(queries)


class MultimodalResampler(nn.Module):
    """Compress variable multimodal geometry context before projecting to Qwen."""

    def __init__(
        self,
        *,
        dim: int,
        num_tokens: int,
        depth: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_tokens, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [ResamplerBlock(dim, heads, mlp_ratio, dropout) for _ in range(max(1, depth))]
        )
        self.norm = RMSNorm(dim)

    def forward(self, source: torch.Tensor, source_mask: torch.Tensor) -> torch.Tensor:
        queries = self.queries.unsqueeze(0).expand(source.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, source, source_mask)
        return self.norm(queries)


class ModalityProjector(nn.Module):
    """Project a modality into Qwen space with a conservative learned gate."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, gate_init: float) -> None:
        super().__init__()
        self.input_norm = RMSNorm(input_dim)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.output_norm = RMSNorm(output_dim)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.output_norm(self.network(self.input_norm(value))) * self.gate.tanh()


class TypedGeometryHead(nn.Module):
    """One shared code head, conditioned by the semantic geometry group."""

    def __init__(self, dim: int, num_groups: int, max_codes: int) -> None:
        super().__init__()
        self.group_scale = nn.Embedding(num_groups, dim)
        self.group_shift = nn.Embedding(num_groups, dim)
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, max_codes)
        nn.init.zeros_(self.group_scale.weight)
        nn.init.zeros_(self.group_shift.weight)

    def forward(self, hidden: torch.Tensor, group_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = 1.0 + 0.1 * self.group_scale(group_ids).tanh()
        shifted = hidden * scale + self.group_shift(group_ids)
        conditioned = self.norm(shifted)
        return self.output(conditioned), conditioned


def _dtype_from_name(value: str) -> torch.dtype:
    normalized = str(value).lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"Unsupported Qwen torch dtype: {value}")


def _expanded_model_path(value: str | Path) -> str:
    return str(Path(os.path.expanduser(os.path.expandvars(str(value)))).resolve())


def _load_qwen_backbone(cfg: dict[str, Any]) -> nn.Module:
    try:
        from transformers import AutoModel
    except ImportError as exc:  # pragma: no cover - exercised on the training server
        raise RuntimeError(
            "Qwen backbone requires transformers>=4.51.0. Install requirements-qwen-cad-vla.txt."
        ) from exc

    model_path = _expanded_model_path(cfg.get("model_path", ""))
    if not model_path or not Path(model_path).exists():
        raise FileNotFoundError(f"Qwen model directory does not exist: {model_path}")
    kwargs: dict[str, Any] = {
        "local_files_only": bool(cfg.get("local_files_only", True)),
        "trust_remote_code": bool(cfg.get("trust_remote_code", False)),
        "torch_dtype": _dtype_from_name(str(cfg.get("torch_dtype", "bfloat16"))),
        "low_cpu_mem_usage": bool(cfg.get("low_cpu_mem_usage", True)),
    }
    attention = cfg.get("attn_implementation")
    if attention:
        kwargs["attn_implementation"] = str(attention)
    return AutoModel.from_pretrained(model_path, **kwargs)


def _load_qwen_tokenizer(cfg: dict[str, Any]) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised on the training server
        raise RuntimeError(
            "Qwen tokenizer requires transformers>=4.51.0. Install requirements-qwen-cad-vla.txt."
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        _expanded_model_path(cfg.get("model_path", "")),
        local_files_only=bool(cfg.get("local_files_only", True)),
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        use_fast=bool((cfg.get("text_tokenizer") or {}).get("use_fast", True)),
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token_id is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Qwen tokenizer has no pad, EOS, or unknown token")
    return tokenizer


def _apply_lora(backbone: nn.Module, cfg: dict[str, Any]) -> nn.Module:
    lora_cfg = cfg.get("lora") or {}
    if not bool(lora_cfg.get("enabled", True)):
        return backbone
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:  # pragma: no cover - exercised on the training server
        raise RuntimeError("Qwen LoRA requires peft. Install requirements-qwen-cad-vla.txt.") from exc
    config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(lora_cfg.get("target_modules") or [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]),
        bias=str(lora_cfg.get("bias", "none")),
    )
    return get_peft_model(backbone, config)


def _unfreeze_top_decoder_layers(backbone: nn.Module, count: int) -> int:
    if count <= 0:
        return 0
    candidates: list[nn.ModuleList] = []
    for name, module in backbone.named_modules():
        if isinstance(module, nn.ModuleList) and name.endswith("layers") and len(module) > 0:
            candidates.append(module)
    if not candidates:
        raise RuntimeError("Unable to locate Qwen decoder layers for train_top_layers")
    layers = max(candidates, key=len)
    selected = list(layers)[-min(count, len(layers)) :]
    for layer in selected:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    return len(selected)


def _static_token_phrase(token: str) -> str:
    phrase = token.strip("<>")
    phrase = re.sub(r"[:=/_\[\].-]+", " ", phrase)
    phrase = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", phrase)
    return "CAD " + " ".join(phrase.lower().split())


class QwenCADVLAModel(nn.Module):
    """CAD-VLA policy using Qwen as the single causal planning backbone."""

    def __init__(
        self,
        cfg: dict[str, Any],
        vocab: CADVLAVocabulary,
        *,
        backbone: nn.Module | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        backbone_cfg = dict(cfg.get("backbone") or {})
        if str(backbone_cfg.get("type", "qwen")).lower() not in {"qwen", "qwen3"}:
            raise ValueError("QwenCADVLAModel requires model.backbone.type=qwen")

        self.qwen = backbone if backbone is not None else _load_qwen_backbone(backbone_cfg)
        if not hasattr(self.qwen, "config") or not hasattr(self.qwen.config, "hidden_size"):
            raise TypeError("Qwen backbone must expose config.hidden_size")
        self.dim = int(self.qwen.config.hidden_size)
        if hasattr(self.qwen.config, "use_cache"):
            self.qwen.config.use_cache = False

        freeze_base = bool(backbone_cfg.get("freeze_base", True))
        if freeze_base:
            for parameter in self.qwen.parameters():
                parameter.requires_grad_(False)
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

        self.max_action_tokens = int(cfg.get("max_action_tokens", 384))
        self.static_vocab_size = len(vocab.static_to_id)
        self.num_roles = len(vocab.pointer_role_to_id)
        self.num_groups = len(vocab.geometry_group_to_id)
        self.max_geometry_codes = vocab.max_geometry_codebook_size
        dropout = float(cfg.get("dropout", 0.05))
        modality_dim = int(cfg.get("modality_hidden_dim", 768))

        point_cfg = cfg.get("point_encoder") or {}
        self.point_encoder = PointStateEncoder(
            dim=modality_dim,
            num_tokens=int(point_cfg.get("num_tokens", 24)),
            depth=int(point_cfg.get("depth", 2)),
            heads=int(point_cfg.get("num_heads", 12)),
            mlp_ratio=float(point_cfg.get("mlp_ratio", 4.0)),
            dropout=float(point_cfg.get("dropout", dropout)),
        )
        self.point_type_embedding = nn.Embedding(4, modality_dim)

        entity_cfg = cfg.get("entity_encoder") or {}
        self.entity_encoder = EntityTableEncoder(
            feature_dim=int(entity_cfg.get("feature_dim", 32)),
            num_entity_types=len(vocab.entity_type_to_id),
            dim=modality_dim,
            depth=int(entity_cfg.get("depth", 2)),
            heads=int(entity_cfg.get("num_heads", 12)),
            dropout=float(entity_cfg.get("dropout", dropout)),
            max_entities=int(entity_cfg.get("max_entities", 256)),
            use_position_embedding=bool(entity_cfg.get("use_position_embedding", False)),
        )
        self.contextualize_entities = bool(entity_cfg.get("contextualize_candidates", True))
        self.entity_context_norm = RMSNorm(modality_dim)
        self.entity_context_attention = nn.MultiheadAttention(
            modality_dim,
            int(entity_cfg.get("num_heads", 12)),
            dropout=float(entity_cfg.get("dropout", dropout)),
            batch_first=True,
        )

        brep_cfg = cfg.get("brep_encoder") or {}
        self.use_brep = bool(brep_cfg.get("enabled", True))
        self.brep_encoder: BRepGraphEncoder | None = None
        if self.use_brep:
            self.brep_encoder = BRepGraphEncoder(
                hidden_dim=modality_dim,
                num_heads=int(brep_cfg.get("num_heads", 12)),
                num_layers=int(brep_cfg.get("num_layers", 2)),
                message_layers=int(brep_cfg.get("message_layers", 2)),
                dropout=float(brep_cfg.get("dropout", dropout)),
            )

        resampler_cfg = cfg.get("multimodal_resampler") or {}
        self.multimodal_resampler = MultimodalResampler(
            dim=modality_dim,
            num_tokens=int(resampler_cfg.get("num_tokens", 48)),
            depth=int(resampler_cfg.get("depth", 2)),
            heads=int(resampler_cfg.get("num_heads", 12)),
            mlp_ratio=float(resampler_cfg.get("mlp_ratio", 4.0)),
            dropout=float(resampler_cfg.get("dropout", dropout)),
        )
        projector_cfg = cfg.get("projector") or {}
        projector_hidden = int(projector_cfg.get("hidden_dim", max(modality_dim * 2, self.dim // 2)))
        gate_init = float(projector_cfg.get("gate_init", 0.10))
        self.geometry_projector = ModalityProjector(modality_dim, self.dim, projector_hidden, gate_init)
        self.entity_projector = ModalityProjector(modality_dim, self.dim, projector_hidden, gate_init)

        pad_id = vocab.static_to_id.get("<PAD>", 0)
        self.static_embedding = nn.Embedding(self.static_vocab_size, self.dim, padding_idx=pad_id)
        self.history_type_embedding = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.text_type_embedding = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.geometry_prefix_type_embedding = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.entity_prefix_type_embedding = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.context_begin = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)
        self.context_summary = nn.Parameter(torch.randn(1, 1, self.dim) * 0.02)

        self.kind_embedding = nn.Embedding(3, self.dim)
        self.pointer_role_embedding = nn.Embedding(self.num_roles, self.dim)
        self.geometry_group_embedding = nn.Embedding(self.num_groups, self.dim)
        self.geometry_code_embedding = nn.Embedding(self.max_geometry_codes, self.dim)
        self.action_position_embedding = nn.Embedding(self.max_action_tokens, self.dim)
        self.action_input_norm = RMSNorm(self.dim)

        self.static_head = nn.Linear(self.dim, self.static_vocab_size, bias=False)
        if bool(cfg.get("tie_static_embeddings", True)):
            self.static_head.weight = self.static_embedding.weight
        self.pointer_query = nn.Linear(self.dim, self.dim, bias=False)
        self.pointer_key = nn.Linear(self.dim, self.dim, bias=False)
        self.geometry_head = TypedGeometryHead(self.dim, self.num_groups, self.max_geometry_codes)
        self.action_condition_norm = RMSNorm(self.dim)

        refinement_cfg = cfg.get("continuous_refinement") or {}
        self.continuous_backbone_gradient_scale = float(refinement_cfg.get("backbone_gradient_scale", 0.10))
        scalar_cfg = refinement_cfg.get("scalar_residual") or {}
        self.scalar_residual_expert: ScalarResidualExpert | None = None
        if bool(scalar_cfg.get("enabled", False)):
            self.scalar_residual_expert = ScalarResidualExpert(
                dim=self.dim,
                hidden_dim=int(scalar_cfg.get("hidden_dim", 1024)),
                max_bin_residual=float(scalar_cfg.get("max_bin_residual", 2.0)),
                dropout=float(scalar_cfg.get("dropout", dropout)),
            )
        flow_cfg = refinement_cfg.get("structured_flow") or {}
        self.structured_refiner: ConditionalFlowRefiner | None = None
        if bool(flow_cfg.get("enabled", False)):
            self.structured_refiner = ConditionalFlowRefiner(
                condition_dim=self.dim,
                value_dim=int(flow_cfg.get("value_dim", 240)),
                hidden_dim=int(flow_cfg.get("hidden_dim", 1024)),
                depth=int(flow_cfg.get("depth", 4)),
                dropout=float(flow_cfg.get("dropout", dropout)),
            )
        effect_cfg = cfg.get("effect_value_head") or {}
        self.effect_backbone_gradient_scale = float(effect_cfg.get("backbone_gradient_scale", 0.25))
        self.effect_value_head: EffectValueHead | None = None
        if bool(effect_cfg.get("enabled", False)):
            self.effect_value_head = EffectValueHead(
                dim=self.dim,
                hidden_dim=int(effect_cfg.get("hidden_dim", 1024)),
                dropout=float(effect_cfg.get("dropout", dropout)),
            )

        role_type_mask = torch.ones(self.num_roles, len(vocab.entity_type_to_id), dtype=torch.bool)
        for role, role_id in vocab.pointer_role_to_id.items():
            allowed = vocab.pointer_role_allowed_entity_types.get(role)
            if not allowed:
                continue
            role_type_mask[role_id].fill_(False)
            for entity_type in allowed:
                type_id = vocab.entity_type_to_id.get(entity_type)
                if type_id is not None:
                    role_type_mask[role_id, type_id] = True
        self.register_buffer("role_type_mask", role_type_mask, persistent=True)

        group_code_mask = torch.zeros(self.num_groups, self.max_geometry_codes, dtype=torch.bool)
        for group, group_id in vocab.geometry_group_to_id.items():
            group_code_mask[group_id, : vocab.geometry_specs[group].codebook_size] = True
        self.register_buffer("group_code_mask", group_code_mask, persistent=True)

        init_cfg = cfg.get("initialization") or {}
        self._initialize_custom_embeddings(float(init_cfg.get("embedding_std", 0.02)))
        init_from_qwen = bool(init_cfg.get("static_from_qwen", True))
        if init_from_qwen:
            qwen_tokenizer = tokenizer if tokenizer is not None else _load_qwen_tokenizer(backbone_cfg)
            self._initialize_static_embeddings_from_qwen(qwen_tokenizer)
        if self.scalar_residual_expert is not None:
            final = self.scalar_residual_expert.network[-1]
            assert isinstance(final, nn.Linear)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def _initialize_custom_embeddings(self, std: float) -> None:
        if not math.isfinite(std) or std <= 0.0:
            raise ValueError(f"initialization.embedding_std must be finite and positive, got {std}")
        embeddings = (
            self.static_embedding,
            self.kind_embedding,
            self.pointer_role_embedding,
            self.geometry_group_embedding,
            self.geometry_code_embedding,
            self.action_position_embedding,
            self.point_type_embedding,
        )
        with torch.no_grad():
            for embedding in embeddings:
                nn.init.normal_(embedding.weight, mean=0.0, std=std)
                if embedding.padding_idx is not None:
                    embedding.weight[embedding.padding_idx].zero_()

    def _initialize_static_embeddings_from_qwen(self, tokenizer: Any) -> None:
        word_embedding = self.qwen.get_input_embeddings()
        device = word_embedding.weight.device
        phrases = [_static_token_phrase(token) for token in self.vocab.id_to_static]
        rows: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(phrases), 256):
                encoded = tokenizer(
                    phrases[start : start + 256],
                    add_special_tokens=False,
                    padding=True,
                    truncation=True,
                    max_length=24,
                    return_tensors="pt",
                )
                ids = encoded["input_ids"].to(device)
                mask = encoded.get("attention_mask", torch.ones_like(ids)).to(device).bool()
                hidden = word_embedding(ids).float()
                pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
                rows.append(pooled.cpu())
            initialized = torch.cat(rows, dim=0).to(self.static_embedding.weight)
            self.static_embedding.weight.copy_(initialized)
            if self.static_embedding.padding_idx is not None:
                self.static_embedding.weight[self.static_embedding.padding_idx].zero_()

    def backbone_info(self) -> dict[str, Any]:
        config = self.qwen.config
        return {
            "type": "qwen",
            "model_type": str(getattr(config, "model_type", "unknown")),
            "hidden_size": self.dim,
            "num_hidden_layers": int(getattr(config, "num_hidden_layers", 0)),
            "train_top_layers": self.train_top_layers,
            "trainable_backbone_parameters": sum(
                parameter.numel() for parameter in self.qwen.parameters() if parameter.requires_grad
            ),
        }

    def _qwen_dtype(self) -> torch.dtype:
        return self.qwen.get_input_embeddings().weight.dtype

    def encode_context(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        current = self.point_encoder(batch["current_points"], batch["current_point_mask"])
        goal = self.point_encoder(batch["goal_points"], batch["goal_point_mask"])
        diff = goal - current
        current = current + self.point_type_embedding.weight[0].view(1, 1, -1)
        goal = goal + self.point_type_embedding.weight[1].view(1, 1, -1)
        diff = diff + self.point_type_embedding.weight[2].view(1, 1, -1)
        geometry_parts = [current, goal, diff]
        geometry_masks = [
            torch.ones(part.shape[:2], dtype=torch.bool, device=part.device) for part in geometry_parts
        ]
        if self.use_brep and self.brep_encoder is not None and "brep_graph" in batch:
            brep = self.brep_encoder.entity_tokens(batch["brep_graph"])
            brep = brep + self.point_type_embedding.weight[3].view(1, 1, -1)
            geometry_parts.append(brep)
            geometry_masks.append(torch.ones(brep.shape[:2], dtype=torch.bool, device=brep.device))
        raw_geometry = torch.cat(geometry_parts, dim=1)
        raw_geometry_mask = torch.cat(geometry_masks, dim=1)

        entity = self.entity_encoder(
            batch["entity_features"],
            batch["entity_type_ids"],
            batch["entity_source_ids"],
            batch["entity_parent_ids"],
            batch["entity_mask"],
        )
        entity_mask = batch["entity_mask"].bool()
        if self.contextualize_entities and entity.shape[1] > 0:
            refined, _ = self.entity_context_attention(
                query=self.entity_context_norm(entity),
                key=raw_geometry,
                value=raw_geometry,
                key_padding_mask=~raw_geometry_mask,
                need_weights=False,
            )
            entity = (entity + refined) * entity_mask.unsqueeze(-1).to(entity.dtype)

        geometry = self.geometry_projector(
            self.multimodal_resampler(raw_geometry, raw_geometry_mask)
        ) + self.geometry_prefix_type_embedding
        entity_qwen = self.entity_projector(entity) + self.entity_prefix_type_embedding
        entity_qwen = entity_qwen * entity_mask.unsqueeze(-1).to(entity_qwen.dtype)

        text = self.qwen.get_input_embeddings()(batch["text_ids"]) + self.text_type_embedding
        text_mask = batch["text_mask"].bool()
        history = self.static_embedding(batch["history_ids"]) + self.history_type_embedding
        history_mask = batch["history_mask"].bool()
        batch_size = current.shape[0]
        prefix = torch.cat([
            self.context_begin.expand(batch_size, -1, -1),
            text,
            geometry,
            entity_qwen,
            history,
            self.context_summary.expand(batch_size, -1, -1),
        ], dim=1)
        prefix_mask = torch.cat([
            torch.ones((batch_size, 1), dtype=torch.bool, device=current.device),
            text_mask,
            torch.ones(geometry.shape[:2], dtype=torch.bool, device=current.device),
            entity_mask,
            history_mask,
            torch.ones((batch_size, 1), dtype=torch.bool, device=current.device),
        ], dim=1)
        target_dtype = self._qwen_dtype()
        return prefix.to(target_dtype), prefix_mask, entity_qwen.to(target_dtype)

    def embed_action_inputs(self, batch: dict[str, torch.Tensor], entity: torch.Tensor) -> torch.Tensor:
        kind = batch["input_kind"]
        value = batch["input_value"]
        aux = batch["input_aux"]
        static_hidden = self.static_embedding(value.clamp(0, self.static_vocab_size - 1))
        hidden = torch.zeros_like(static_hidden)
        static_mask = kind == int(TokenKind.STATIC)
        if static_mask.any():
            hidden[static_mask] = static_hidden[static_mask]
        pointer_mask = kind == int(TokenKind.POINTER)
        if pointer_mask.any():
            safe = value.clamp(0, max(entity.shape[1] - 1, 0))
            gathered = entity.gather(1, safe.unsqueeze(-1).expand(-1, -1, self.dim)).to(hidden.dtype)
            pointer_hidden = gathered + self.pointer_role_embedding(aux.clamp(0, self.num_roles - 1))
            hidden[pointer_mask] = pointer_hidden[pointer_mask]
        geometry_mask = kind == int(TokenKind.GEOMETRY)
        if geometry_mask.any():
            geometry_hidden = (
                self.geometry_code_embedding(value.clamp(0, self.max_geometry_codes - 1))
                + self.geometry_group_embedding(aux.clamp(0, self.num_groups - 1))
            )
            hidden[geometry_mask] = geometry_hidden[geometry_mask]
        hidden = hidden + self.kind_embedding(kind.clamp(0, 2))
        positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        hidden = hidden + self.action_position_embedding(positions)
        return self.action_input_norm(hidden).to(self._qwen_dtype())

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        prefix, prefix_mask, entity = self.encode_context(batch)
        action = self.embed_action_inputs(batch, entity)
        action_mask = batch["action_mask"].bool()
        embeddings = torch.cat([prefix, action], dim=1)
        attention_mask = torch.cat([prefix_mask, action_mask], dim=1)
        position_ids = attention_mask.long().cumsum(dim=1) - 1
        position_ids = position_ids.masked_fill(~attention_mask, 0)
        qwen_outputs = self.qwen(
            inputs_embeds=embeddings,
            attention_mask=attention_mask.long(),
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        all_hidden = qwen_outputs.last_hidden_state if hasattr(qwen_outputs, "last_hidden_state") else qwen_outputs[0]
        prefix_length = prefix.shape[1]
        memory = all_hidden[:, :prefix_length]
        # Custom heads are initialized in fp32. Explicitly return to their
        # parameter dtype so CPU diagnostics also work without autocast; CUDA
        # autocast still executes the matrix products in BF16.
        hidden = all_hidden[:, prefix_length:].to(self.static_embedding.weight.dtype)
        static_logits = self.static_head(hidden)

        routing_aux = batch["routing_aux"] if "routing_aux" in batch else batch["target_aux"]
        target_roles = routing_aux.clamp(0, self.num_roles - 1)
        pointer_query = self.pointer_query(hidden + self.pointer_role_embedding(target_roles))
        pointer_key = self.pointer_key(entity.to(self.pointer_key.weight.dtype))
        pointer_logits = torch.einsum("bld,bed->ble", pointer_query, pointer_key) / math.sqrt(self.dim)
        role_allowed_types = self.role_type_mask[target_roles]
        entity_types = batch["entity_type_ids"].unsqueeze(1).expand(-1, hidden.shape[1], -1)
        allowed = role_allowed_types.gather(2, entity_types.clamp(0, role_allowed_types.shape[-1] - 1))
        pointer_valid = allowed & batch["entity_mask"].unsqueeze(1).bool()
        pointer_logits = pointer_logits.masked_fill(~pointer_valid, -1.0e4)

        target_groups = routing_aux.clamp(0, self.num_groups - 1)
        geometry_base = hidden + self.geometry_group_embedding(target_groups)
        geometry_logits, geometry_hidden = self.geometry_head(geometry_base, target_groups)
        geometry_valid = self.group_code_mask[target_groups]
        geometry_logits = geometry_logits.masked_fill(~geometry_valid, -1.0e4)

        denominator = action_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled_action = (hidden * action_mask.unsqueeze(-1).to(hidden.dtype)).sum(dim=1) / denominator
        summary = memory[:, -1].to(pooled_action.dtype)
        action_condition = self.action_condition_norm(pooled_action + summary)
        outputs: dict[str, torch.Tensor] = {
            "hidden": hidden,
            "memory": memory,
            "entity_tokens": entity,
            "action_condition": action_condition,
            "static_logits": static_logits,
            "pointer_logits": pointer_logits,
            "pointer_valid": pointer_valid,
            "geometry_logits": geometry_logits,
            "pointer_role_count": self.num_roles,
            "geometry_group_count": self.num_groups,
        }
        if self.scalar_residual_expert is not None:
            outputs["scalar_residual"] = self.scalar_residual_expert(
                _scale_backbone_gradient(geometry_hidden, self.continuous_backbone_gradient_scale)
            )
        if self.effect_value_head is not None:
            effect, value = self.effect_value_head(
                _scale_backbone_gradient(action_condition, self.effect_backbone_gradient_scale)
            )
            outputs["effect_predictions"] = effect
            outputs["candidate_value"] = value
        if self.structured_refiner is not None and "refinement_target" in batch:
            flow_loss, flow_metrics = self.structured_refiner.flow_matching_loss(
                target=batch["refinement_target"],
                mask=batch["refinement_mask"],
                condition=_scale_backbone_gradient(action_condition, self.continuous_backbone_gradient_scale),
            )
            outputs["structured_flow_loss"] = flow_loss
            outputs.update(flow_metrics)
        return outputs


def fake_backbone_output(last_hidden_state: torch.Tensor) -> SimpleNamespace:
    """Small helper used by dependency-free tests of the Qwen integration."""

    return SimpleNamespace(last_hidden_state=last_hidden_state)
