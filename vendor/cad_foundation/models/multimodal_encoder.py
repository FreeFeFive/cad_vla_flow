"""Models for the multimodal CAD condition encoder."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class MultimodalEncoderOutput:
    text: torch.Tensor
    image: torch.Tensor
    point: torch.Tensor
    fused: torch.Tensor
    operation_logits: torch.Tensor | None = None


class PointNetEncoder(nn.Module):
    """Lightweight point-cloud encoder used before Point-BERT integration."""

    def __init__(self, output_dim: int = 768) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        features = self.point_mlp(points)
        max_pool = features.max(dim=1).values
        mean_pool = features.mean(dim=1)
        return self.global_mlp(torch.cat([max_pool, mean_pool], dim=-1))


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class PointBERTEncoder(nn.Module):
    """Adapter for the original Point-BERT PointTransformer backbone."""

    def __init__(
        self,
        source_path: str | Path,
        checkpoint_path: str | Path,
        output_dim: int = 768,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        source_path = Path(source_path)
        checkpoint_path = Path(checkpoint_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Point-BERT source path not found: {source_path}")
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / "Point-BERT.pth"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Point-BERT checkpoint not found: {checkpoint_path}")

        sys.path.insert(0, str(source_path))
        try:
            point_bert_module = importlib.import_module("models.Point_BERT")
        except Exception as exc:
            raise ImportError(
                "Failed to import Point-BERT. Make sure its dependencies are installed "
                "(timm, pointnet2_ops, knn_cuda, and compiled extensions)."
            ) from exc

        config = SimpleNamespace(
            trans_dim=384,
            depth=12,
            drop_path_rate=0.1,
            cls_dim=40,
            num_heads=6,
            group_size=32,
            num_group=64,
            encoder_dims=256,
        )
        self.backbone = point_bert_module.PointTransformer(config)
        self._load_pretrained(checkpoint_path)
        self.projection = ProjectionHead(config.trans_dim * 2, output_dim)
        self.freeze_backbone = freeze_backbone

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True) -> "PointBERTEncoder":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _load_pretrained(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = checkpoint.get("base_model", checkpoint)
        mapped_state: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            clean_key = key.replace("module.", "")
            if clean_key.startswith("transformer_q.") and not clean_key.startswith("transformer_q.cls_head"):
                mapped_state[clean_key[len("transformer_q.") :]] = value
            elif clean_key.startswith("base_model."):
                mapped_state[clean_key[len("base_model.") :]] = value

        incompatible = self.backbone.load_state_dict(mapped_state, strict=False)
        missing = len(incompatible.missing_keys)
        unexpected = len(incompatible.unexpected_keys)
        print(
            f"loaded_pointbert checkpoint={checkpoint_path} "
            f"missing_keys={missing} unexpected_keys={unexpected}"
        )

    def _encode_features(self, points: torch.Tensor) -> torch.Tensor:
        neighborhood, center = self.backbone.group_divider(points)
        group_input_tokens = self.backbone.encoder(neighborhood)
        group_input_tokens = self.backbone.reduce_dim(group_input_tokens)

        cls_tokens = self.backbone.cls_token.expand(group_input_tokens.size(0), -1, -1)
        cls_pos = self.backbone.cls_pos.expand(group_input_tokens.size(0), -1, -1)
        pos = self.backbone.pos_embed(center)

        x = torch.cat((cls_tokens, group_input_tokens), dim=1)
        pos = torch.cat((cls_pos, pos), dim=1)
        x = self.backbone.blocks(x, pos)
        x = self.backbone.norm(x)
        return torch.cat([x[:, 0], x[:, 1:].max(dim=1).values], dim=-1)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                features = self._encode_features(points)
        else:
            features = self._encode_features(points)
        return self.projection(features.float())


class CADMultimodalEncoder(nn.Module):
    """SigLIP text/image encoder plus point-cloud encoder and projection heads."""

    def __init__(
        self,
        siglip_path: str | Path,
        shared_dim: int = 768,
        num_operations: int = 0,
        freeze_siglip: bool = True,
        point_encoder: str = "pointnet",
        pointbert_source_path: str | Path | None = None,
        pointbert_checkpoint_path: str | Path | None = None,
        freeze_pointbert: bool = True,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "transformers is required for SigLIP. Install it with `pip install transformers`."
            ) from exc

        self.processor = AutoProcessor.from_pretrained(str(siglip_path), local_files_only=True)
        self.siglip = AutoModel.from_pretrained(str(siglip_path), local_files_only=True)
        self.shared_dim = shared_dim
        tokenizer_max_length = getattr(getattr(self.processor, "tokenizer", None), "model_max_length", None)
        self.max_text_length = (
            int(tokenizer_max_length)
            if isinstance(tokenizer_max_length, int) and tokenizer_max_length < 10000
            else 64
        )

        siglip_dim = self._siglip_feature_dim(self.siglip.config)
        self.text_projection = ProjectionHead(siglip_dim, shared_dim)
        self.image_projection = ProjectionHead(siglip_dim, shared_dim)
        if point_encoder.lower() in {"point_bert", "pointbert"}:
            if pointbert_source_path is None or pointbert_checkpoint_path is None:
                raise ValueError("Point-BERT requires source and checkpoint paths.")
            self.point_encoder = PointBERTEncoder(
                source_path=pointbert_source_path,
                checkpoint_path=pointbert_checkpoint_path,
                output_dim=shared_dim,
                freeze_backbone=freeze_pointbert,
            )
        else:
            self.point_encoder = PointNetEncoder(shared_dim)

        self.operation_head = (
            nn.Sequential(
                nn.Linear(shared_dim, shared_dim),
                nn.GELU(),
                nn.Linear(shared_dim, num_operations),
            )
            if num_operations > 0
            else None
        )
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

        if freeze_siglip:
            for parameter in self.siglip.parameters():
                parameter.requires_grad = False

    @staticmethod
    def _siglip_feature_dim(config: Any) -> int:
        projection_dim = getattr(config, "projection_dim", None)
        if projection_dim is not None:
            return int(projection_dim)
        text_config = getattr(config, "text_config", None)
        hidden_size = getattr(text_config, "hidden_size", None)
        if hidden_size is not None:
            return int(hidden_size)
        raise ValueError("Could not infer SigLIP feature dimension from config.")

    def prepare_siglip_inputs(
        self,
        text: list[str],
        images: list[Any],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        inputs = self.processor(
            text=text,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_text_length,
            return_tensors="pt",
        )
        return {key: value.to(device) for key, value in inputs.items()}

    def forward(self, siglip_inputs: dict[str, torch.Tensor], points: torch.Tensor) -> MultimodalEncoderOutput:
        text_kwargs = {
            key: value
            for key, value in siglip_inputs.items()
            if key in {"input_ids", "attention_mask", "position_ids"}
        }
        image_kwargs = {key: value for key, value in siglip_inputs.items() if key in {"pixel_values"}}

        text_features = self.siglip.get_text_features(**text_kwargs)
        image_features = self.siglip.get_image_features(**image_kwargs)
        point_features = self.point_encoder(points)

        text_embedding = F.normalize(self.text_projection(text_features.float()), dim=-1)
        image_embedding = F.normalize(self.image_projection(image_features.float()), dim=-1)
        point_embedding = F.normalize(point_features.float(), dim=-1)
        fused_embedding = F.normalize((text_embedding + image_embedding + point_embedding) / 3.0, dim=-1)

        operation_logits = self.operation_head(fused_embedding) if self.operation_head is not None else None
        return MultimodalEncoderOutput(
            text=text_embedding,
            image=image_embedding,
            point=point_embedding,
            fused=fused_embedding,
            operation_logits=operation_logits,
        )


def symmetric_contrastive_loss(
    left: torch.Tensor,
    right: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    labels = torch.arange(left.shape[0], device=left.device)
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * left @ right.t()
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
