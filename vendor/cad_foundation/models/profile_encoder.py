"""Profile IR encoder used as privileged supervision for inverse dynamics."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class ProfileIRAutoEncoder(nn.Module):
    """Encode GT profile IR into a compact latent and reconstruct profile fields.

    The encoder is only used during mapper training. It consumes ground-truth
    profile labels from the manifest, produces a stable profile embedding target,
    and is anchored by lightweight reconstruction heads to avoid representation
    collapse.
    """

    def __init__(
        self,
        *,
        slots: int,
        local_param_dim: int,
        type_dim: int,
        outer_dim: int,
        loop_id_bins: int,
        count_keys: list[str],
        count_bins: int,
        hidden_dim: int = 256,
        embedding_dim: int = 256,
        structured_embedding_dim: int | None = None,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        coordinate_scale: float = 10.0,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"profile encoder hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.slots = int(slots)
        self.local_param_dim = int(local_param_dim)
        self.type_dim = int(type_dim)
        self.outer_dim = int(outer_dim)
        self.loop_id_bins = int(loop_id_bins)
        self.count_keys = list(count_keys)
        self.count_bins = int(count_bins)
        self.coordinate_scale = max(float(coordinate_scale), 1.0e-6)
        self.structured_embedding_dim = int(structured_embedding_dim or embedding_dim)

        self.cls_token = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.token_type_embed = nn.Embedding(4, hidden_dim)
        self.slot_embed = nn.Embedding(self.slots, hidden_dim)
        self.type_embed = nn.Embedding(max(self.type_dim, 1), hidden_dim)
        self.outer_embed = nn.Embedding(max(self.outer_dim, 1), hidden_dim)
        self.valid_embed = nn.Embedding(2, hidden_dim)
        self.loop_embed = nn.Embedding(max(self.loop_id_bins, 1), hidden_dim)

        self.bbox_proj = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.count_proj = nn.Sequential(
            nn.LayerNorm(len(self.count_keys) * 2),
            nn.Linear(len(self.count_keys) * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.curve_param_proj = nn.Sequential(
            nn.LayerNorm(self.local_param_dim * 2),
            nn.Linear(self.local_param_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, int(num_layers)))
        self.embedding_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.structured_token_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.structured_embedding_dim),
        )

        self.bbox_head = nn.Linear(hidden_dim, 4)
        self.count_head = nn.Linear(hidden_dim, len(self.count_keys) * self.count_bins)
        self.curve_local_head = nn.Linear(hidden_dim, self.local_param_dim)
        self.curve_type_head = nn.Linear(hidden_dim, max(self.type_dim, 1))
        self.curve_outer_head = nn.Linear(hidden_dim, max(self.outer_dim, 1))
        self.curve_valid_head = nn.Linear(hidden_dim, 1)
        self.curve_loop_id_head = nn.Linear(hidden_dim, max(self.loop_id_bins, 1))

    def _scaled_continuous(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.float()
        return torch.asinh(values.float() / self.coordinate_scale) * mask_f

    def forward(
        self,
        *,
        bbox_local: torch.Tensor,
        bbox_local_mask: torch.Tensor,
        curve_params_local: torch.Tensor,
        curve_param_local_mask: torch.Tensor,
        curve_type_targets: torch.Tensor,
        curve_outer_targets: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        curve_loop_id: torch.Tensor,
        curve_loop_id_mask: torch.Tensor,
        count_classes: torch.Tensor,
        count_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size, slot_count, _ = curve_params_local.shape
        if slot_count > self.slots:
            raise ValueError(f"ProfileIRAutoEncoder got {slot_count} curve slots, max configured is {self.slots}")

        bbox_mask_f = bbox_local_mask.float()
        bbox_input = torch.cat(
            [self._scaled_continuous(bbox_local, bbox_local_mask), bbox_mask_f],
            dim=-1,
        )
        bbox_token = self.bbox_proj(bbox_input) + self.token_type_embed.weight[1].view(1, -1)

        count_mask_f = count_mask.float()
        count_scale = math.log1p(max(self.count_bins - 1, 1))
        count_values = torch.log1p(count_classes.float().clamp(min=0.0, max=float(self.count_bins - 1))) / count_scale
        count_input = torch.cat([count_values * count_mask_f, count_mask_f], dim=-1)
        count_token = self.count_proj(count_input) + self.token_type_embed.weight[2].view(1, -1)

        curve_mask_f = curve_param_local_mask.float()
        curve_param_input = torch.cat(
            [self._scaled_continuous(curve_params_local, curve_param_local_mask), curve_mask_f],
            dim=-1,
        )
        slot_positions = torch.arange(slot_count, device=curve_params_local.device).clamp(max=self.slots - 1)
        loop_targets = curve_loop_id.masked_fill(~curve_loop_id_mask, 0).clamp(min=0, max=max(self.loop_id_bins - 1, 0))
        curve_tokens = (
            self.curve_param_proj(curve_param_input)
            + self.slot_embed(slot_positions).unsqueeze(0)
            + self.type_embed(curve_type_targets.clamp(min=0, max=max(self.type_dim - 1, 0)))
            + self.outer_embed(curve_outer_targets.clamp(min=0, max=max(self.outer_dim - 1, 0)))
            + self.valid_embed(curve_valid_mask.long().clamp(min=0, max=1))
            + self.loop_embed(loop_targets)
            + self.token_type_embed.weight[3].view(1, 1, -1)
        )

        cls_token = self.cls_token.unsqueeze(0).expand(batch_size, -1, -1)
        cls_token = cls_token + self.token_type_embed.weight[0].view(1, 1, -1)
        tokens = torch.cat([cls_token, bbox_token.unsqueeze(1), count_token.unsqueeze(1), curve_tokens], dim=1)
        encoded = self.encoder(tokens)
        profile_hidden = encoded[:, 0]
        bbox_hidden = encoded[:, 1]
        count_hidden = encoded[:, 2]
        curve_hidden = encoded[:, 3 : 3 + slot_count]

        embedding = F.normalize(self.embedding_head(profile_hidden).float(), dim=-1)
        bbox_token_embedding = F.normalize(self.structured_token_head(bbox_hidden).float(), dim=-1)
        count_token_embedding = F.normalize(self.structured_token_head(count_hidden).float(), dim=-1)
        curve_token_embeddings = F.normalize(self.structured_token_head(curve_hidden).float(), dim=-1)
        return {
            "embedding": embedding,
            "bbox_token_embedding": bbox_token_embedding,
            "count_token_embedding": count_token_embedding,
            "curve_token_embeddings": curve_token_embeddings,
            "bbox_local": self.bbox_head(bbox_hidden),
            "count_logits": self.count_head(count_hidden).view(batch_size, len(self.count_keys), self.count_bins),
            "curve_params_local": self.curve_local_head(curve_hidden),
            "curve_type_logits": self.curve_type_head(curve_hidden),
            "curve_outer_logits": self.curve_outer_head(curve_hidden),
            "curve_valid_logits": self.curve_valid_head(curve_hidden).squeeze(-1),
            "curve_loop_id_logits": self.curve_loop_id_head(curve_hidden),
        }


class BBoxIRAutoEncoder(nn.Module):
    """Encode GT bbox and light profile counts into a bbox-specific latent."""

    def __init__(
        self,
        *,
        count_keys: list[str],
        count_bins: int,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        dropout: float = 0.1,
        coordinate_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.count_keys = list(count_keys)
        self.count_bins = int(count_bins)
        self.coordinate_scale = max(float(coordinate_scale), 1.0e-6)
        self.bbox_proj = nn.Sequential(
            nn.LayerNorm(16),
            nn.Linear(16, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.count_proj = nn.Sequential(
            nn.LayerNorm(len(self.count_keys) * 2),
            nn.Linear(len(self.count_keys) * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.embedding_head = nn.Linear(hidden_dim, embedding_dim)
        self.bbox_head = nn.Linear(hidden_dim, 4)
        self.count_head = nn.Linear(hidden_dim, len(self.count_keys) * self.count_bins)

    def _bbox_features(self, bbox_local: torch.Tensor, bbox_local_mask: torch.Tensor) -> torch.Tensor:
        bbox = bbox_local.float()
        mask = bbox_local_mask.float()
        mins = bbox[..., :2]
        maxs = bbox[..., 2:4]
        center = 0.5 * (mins + maxs)
        size = (maxs - mins).clamp(min=1.0e-4)
        center_size = torch.cat([center, size], dim=-1)
        scaled = torch.asinh(torch.cat([bbox, center_size], dim=-1) / self.coordinate_scale)
        return torch.cat([scaled * torch.cat([mask, mask], dim=-1), torch.cat([mask, mask], dim=-1)], dim=-1)

    def forward(
        self,
        *,
        bbox_local: torch.Tensor,
        bbox_local_mask: torch.Tensor,
        count_classes: torch.Tensor,
        count_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bbox_token = self.bbox_proj(self._bbox_features(bbox_local, bbox_local_mask))
        count_mask_f = count_mask.float()
        count_scale = math.log1p(max(self.count_bins - 1, 1))
        count_values = torch.log1p(count_classes.float().clamp(min=0.0, max=float(self.count_bins - 1))) / count_scale
        count_token = self.count_proj(torch.cat([count_values * count_mask_f, count_mask_f], dim=-1))
        hidden = self.fusion(torch.cat([bbox_token, count_token], dim=-1))
        embedding = F.normalize(self.embedding_head(hidden).float(), dim=-1)
        return {
            "embedding": embedding,
            "bbox_local": self.bbox_head(hidden),
            "count_logits": self.count_head(hidden).view(bbox_local.shape[0], len(self.count_keys), self.count_bins),
        }


class ProfileGeometryVQAutoEncoder(nn.Module):
    """VQ tokenizer for profile continuous geometry.

    The module learns a discrete codebook for profile bbox and curve-local
    geometry. Mapper training can then predict code indices instead of relying
    only on direct continuous regression.
    """

    def __init__(
        self,
        *,
        slots: int,
        local_param_dim: int,
        type_dim: int,
        outer_dim: int,
        loop_id_bins: int,
        count_keys: list[str],
        count_bins: int,
        hidden_dim: int = 256,
        code_dim: int = 256,
        num_codebooks: int = 4,
        codebook_size: int = 1024,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        coordinate_scale: float = 10.0,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"profile geometry VQ hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.slots = int(slots)
        self.local_param_dim = int(local_param_dim)
        self.type_dim = int(type_dim)
        self.outer_dim = int(outer_dim)
        self.loop_id_bins = int(loop_id_bins)
        self.count_keys = list(count_keys)
        self.count_bins = int(count_bins)
        self.hidden_dim = int(hidden_dim)
        self.code_dim = int(code_dim)
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.coordinate_scale = max(float(coordinate_scale), 1.0e-6)
        self.commitment_weight = float(commitment_weight)

        self.cls_token = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.token_type_embed = nn.Embedding(4, hidden_dim)
        self.slot_embed = nn.Embedding(self.slots, hidden_dim)
        self.type_embed = nn.Embedding(max(self.type_dim, 1), hidden_dim)
        self.outer_embed = nn.Embedding(max(self.outer_dim, 1), hidden_dim)
        self.valid_embed = nn.Embedding(2, hidden_dim)
        self.loop_embed = nn.Embedding(max(self.loop_id_bins, 1), hidden_dim)

        self.bbox_proj = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.count_proj = nn.Sequential(
            nn.LayerNorm(len(self.count_keys) * 2),
            nn.Linear(len(self.count_keys) * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.curve_param_proj = nn.Sequential(
            nn.LayerNorm(self.local_param_dim * 2),
            nn.Linear(self.local_param_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, int(num_layers)))
        self.code_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_codebooks * self.code_dim),
        )
        self.codebook = nn.Parameter(torch.randn(self.num_codebooks, self.codebook_size, self.code_dim) * 0.02)

        self.code_fusion = nn.Sequential(
            nn.LayerNorm(self.num_codebooks * self.code_dim),
            nn.Linear(self.num_codebooks * self.code_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.decoder_bbox = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )
        self.decoder_curve = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.local_param_dim),
        )

    def _scaled_continuous(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.asinh(values.float() / self.coordinate_scale) * mask.float()

    def _count_token(self, count_classes: torch.Tensor, count_mask: torch.Tensor) -> torch.Tensor:
        count_mask_f = count_mask.float()
        count_scale = math.log1p(max(self.count_bins - 1, 1))
        count_values = torch.log1p(count_classes.float().clamp(min=0.0, max=float(self.count_bins - 1))) / count_scale
        return self.count_proj(torch.cat([count_values * count_mask_f, count_mask_f], dim=-1))

    def _topology_curve_tokens(
        self,
        *,
        slot_count: int,
        device: torch.device,
        curve_type_targets: torch.Tensor,
        curve_outer_targets: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        curve_loop_id: torch.Tensor,
        curve_loop_id_mask: torch.Tensor,
    ) -> torch.Tensor:
        slot_positions = torch.arange(slot_count, device=device).clamp(max=self.slots - 1)
        loop_targets = curve_loop_id.masked_fill(~curve_loop_id_mask, 0).clamp(min=0, max=max(self.loop_id_bins - 1, 0))
        return (
            self.slot_embed(slot_positions).unsqueeze(0)
            + self.type_embed(curve_type_targets.clamp(min=0, max=max(self.type_dim - 1, 0)))
            + self.outer_embed(curve_outer_targets.clamp(min=0, max=max(self.outer_dim - 1, 0)))
            + self.valid_embed(curve_valid_mask.long().clamp(min=0, max=1))
            + self.loop_embed(loop_targets)
            + self.token_type_embed.weight[3].view(1, 1, -1)
        )

    def encode(
        self,
        *,
        bbox_local: torch.Tensor,
        bbox_local_mask: torch.Tensor,
        curve_params_local: torch.Tensor,
        curve_param_local_mask: torch.Tensor,
        curve_type_targets: torch.Tensor,
        curve_outer_targets: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        curve_loop_id: torch.Tensor,
        curve_loop_id_mask: torch.Tensor,
        count_classes: torch.Tensor,
        count_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, slot_count, _ = curve_params_local.shape
        bbox_token = self.bbox_proj(
            torch.cat([self._scaled_continuous(bbox_local, bbox_local_mask), bbox_local_mask.float()], dim=-1)
        ) + self.token_type_embed.weight[1].view(1, -1)
        count_token = self._count_token(count_classes, count_mask) + self.token_type_embed.weight[2].view(1, -1)
        curve_tokens = (
            self.curve_param_proj(
                torch.cat(
                    [
                        self._scaled_continuous(curve_params_local, curve_param_local_mask),
                        curve_param_local_mask.float(),
                    ],
                    dim=-1,
                )
            )
            + self._topology_curve_tokens(
                slot_count=slot_count,
                device=curve_params_local.device,
                curve_type_targets=curve_type_targets,
                curve_outer_targets=curve_outer_targets,
                curve_valid_mask=curve_valid_mask,
                curve_loop_id=curve_loop_id,
                curve_loop_id_mask=curve_loop_id_mask,
            )
        )
        cls_token = self.cls_token.unsqueeze(0).expand(batch_size, -1, -1)
        cls_token = cls_token + self.token_type_embed.weight[0].view(1, 1, -1)
        tokens = torch.cat([cls_token, bbox_token.unsqueeze(1), count_token.unsqueeze(1), curve_tokens], dim=1)
        hidden = self.encoder(tokens)[:, 0]
        return self.code_head(hidden).view(batch_size, self.num_codebooks, self.code_dim)

    def quantize(self, z_e: torch.Tensor) -> dict[str, torch.Tensor]:
        distances = (
            z_e.float().pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * torch.einsum("bkd,kcd->bkc", z_e.float(), self.codebook.float())
            + self.codebook.float().pow(2).sum(dim=-1).unsqueeze(0)
        )
        code_indices = distances.argmin(dim=-1)
        expanded_codebook = self.codebook.unsqueeze(0).expand(z_e.shape[0], -1, -1, -1)
        gather_index = code_indices[:, :, None, None].expand(-1, -1, 1, self.code_dim)
        quantized = expanded_codebook.gather(dim=2, index=gather_index).squeeze(2).to(z_e.dtype)
        quantized_st = z_e + (quantized - z_e).detach()
        codebook_loss = F.mse_loss(quantized.float(), z_e.detach().float())
        commitment_loss = F.mse_loss(z_e.float(), quantized.detach().float())
        return {
            "z_e": z_e,
            "quantized": quantized,
            "quantized_st": quantized_st,
            "code_indices": code_indices,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss,
            "vq_loss": codebook_loss + self.commitment_weight * commitment_loss,
        }

    def soft_code_embeddings(self, code_logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(code_logits.float(), dim=-1)
        return torch.einsum("bkc,kcd->bkd", probs, self.codebook.float()).to(code_logits.dtype)

    def decode_from_embeddings(
        self,
        code_embeddings: torch.Tensor,
        *,
        curve_type_targets: torch.Tensor,
        curve_outer_targets: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        curve_loop_id: torch.Tensor,
        curve_loop_id_mask: torch.Tensor,
        count_classes: torch.Tensor,
        count_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = code_embeddings.shape[0]
        slot_count = curve_type_targets.shape[1]
        code_context = self.code_fusion(code_embeddings.reshape(batch_size, -1))
        count_context = self._count_token(count_classes, count_mask)
        bbox_raw = self.decoder_bbox(torch.cat([code_context, count_context], dim=-1))
        bbox_center = bbox_raw[..., :2]
        bbox_size = F.softplus(bbox_raw[..., 2:]) + 1.0e-4
        bbox_half = 0.5 * bbox_size
        bbox_local = torch.cat([bbox_center - bbox_half, bbox_center + bbox_half], dim=-1)
        curve_topology = self._topology_curve_tokens(
            slot_count=slot_count,
            device=code_embeddings.device,
            curve_type_targets=curve_type_targets,
            curve_outer_targets=curve_outer_targets,
            curve_valid_mask=curve_valid_mask,
            curve_loop_id=curve_loop_id,
            curve_loop_id_mask=curve_loop_id_mask,
        )
        curve_context = code_context[:, None, :].expand(-1, slot_count, -1)
        curve_params_local = self.decoder_curve(torch.cat([curve_context, curve_topology], dim=-1))
        return {
            "bbox_local": bbox_local,
            "bbox_center_size_local": torch.cat([bbox_center, bbox_size], dim=-1),
            "curve_params_local": curve_params_local,
        }

    def forward(
        self,
        *,
        bbox_local: torch.Tensor,
        bbox_local_mask: torch.Tensor,
        curve_params_local: torch.Tensor,
        curve_param_local_mask: torch.Tensor,
        curve_type_targets: torch.Tensor,
        curve_outer_targets: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        curve_loop_id: torch.Tensor,
        curve_loop_id_mask: torch.Tensor,
        count_classes: torch.Tensor,
        count_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_e = self.encode(
            bbox_local=bbox_local,
            bbox_local_mask=bbox_local_mask,
            curve_params_local=curve_params_local,
            curve_param_local_mask=curve_param_local_mask,
            curve_type_targets=curve_type_targets,
            curve_outer_targets=curve_outer_targets,
            curve_valid_mask=curve_valid_mask,
            curve_loop_id=curve_loop_id,
            curve_loop_id_mask=curve_loop_id_mask,
            count_classes=count_classes,
            count_mask=count_mask,
        )
        quantized = self.quantize(z_e)
        decoded = self.decode_from_embeddings(
            quantized["quantized_st"],
            curve_type_targets=curve_type_targets,
            curve_outer_targets=curve_outer_targets,
            curve_valid_mask=curve_valid_mask,
            curve_loop_id=curve_loop_id,
            curve_loop_id_mask=curve_loop_id_mask,
            count_classes=count_classes,
            count_mask=count_mask,
        )
        return {
            **quantized,
            **decoded,
        }
