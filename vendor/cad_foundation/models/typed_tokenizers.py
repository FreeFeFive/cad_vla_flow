"""Typed target-side tokenizers for inverse-dynamics supervision.

The tokenizers are used on the target/action side. They encode ground-truth
CAD Action IR fields into typed tokens and provide reconstruction heads so the
tokens remain tied to their own data type: discrete semantics, topology, and
continuous geometry.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from cad_foundation.models.numerics import bounded_tensor


def _finite_hidden(value: torch.Tensor, clip: float | None = None) -> torch.Tensor:
    # Preserve non-finite values instead of creating an all-zero code path.
    return bounded_tensor(value, clip=clip)


def _safe_normalize(value: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.normalize(_finite_hidden(value).float(), dim=dim, eps=1.0e-6)


class DiscreteActionTokenizer(nn.Module):
    """Learned tokenizer for action/operation/extent class labels."""

    def __init__(
        self,
        *,
        head_dims: dict[str, int],
        class_keys: list[str],
        embedding_dim: int = 256,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.class_keys = list(class_keys)
        self.head_dims = {key: int(head_dims[key]) for key in self.class_keys}
        self.embedding_dim = int(embedding_dim)
        hidden_dim = int(hidden_dim or embedding_dim)

        self.label_embeddings = nn.ModuleDict(
            {key: nn.Embedding(max(dim, 1), self.embedding_dim) for key, dim in self.head_dims.items()}
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(self.embedding_dim * len(self.class_keys)),
            nn.Linear(self.embedding_dim * len(self.class_keys), hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.embedding_dim),
        )
        self.reconstruction_heads = nn.ModuleDict(
            {key: nn.Linear(self.embedding_dim, dim) for key, dim in self.head_dims.items()}
        )

    def forward(self, class_targets: dict[str, torch.Tensor]) -> dict[str, Any]:
        tokens = []
        for key in self.class_keys:
            target = class_targets[key].long().clamp(min=0, max=self.head_dims[key] - 1)
            tokens.append(self.label_embeddings[key](target))
        token = _safe_normalize(self.fusion(_finite_hidden(torch.cat(tokens, dim=-1))), dim=-1)
        logits = {key: _finite_hidden(head(token), clip=30.0) for key, head in self.reconstruction_heads.items()}
        return {"token": token, "logits": logits}


class TopologyTokenizer(nn.Module):
    """Learned tokenizer for counts, curve validity/type/loop structure."""

    def __init__(
        self,
        *,
        count_keys: list[str],
        count_bins: int,
        curve_slots: int,
        type_dim: int,
        outer_dim: int,
        loop_id_bins: int,
        embedding_dim: int = 256,
        hidden_dim: int | None = None,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        discrete_embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim or embedding_dim)
        if hidden_dim % int(num_heads) != 0:
            raise ValueError(f"TopologyTokenizer hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.count_keys = list(count_keys)
        self.count_bins = int(count_bins)
        self.curve_slots = int(curve_slots)
        self.type_dim = int(type_dim)
        self.outer_dim = int(outer_dim)
        self.loop_id_bins = int(loop_id_bins)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = hidden_dim

        self.cls_token = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.token_type_embed = nn.Embedding(3, hidden_dim)
        self.count_key_embed = nn.Embedding(len(self.count_keys), hidden_dim)
        self.count_embed = nn.Embedding(max(self.count_bins, 1), hidden_dim)
        self.slot_embed = nn.Embedding(self.curve_slots, hidden_dim)
        self.type_embed = nn.Embedding(max(self.type_dim, 1), hidden_dim)
        self.outer_embed = nn.Embedding(max(self.outer_dim, 1), hidden_dim)
        self.valid_embed = nn.Embedding(2, hidden_dim)
        self.loop_embed = nn.Embedding(max(self.loop_id_bins, 1), hidden_dim)
        self.discrete_condition = (
            nn.Linear(int(discrete_embedding_dim), hidden_dim) if discrete_embedding_dim is not None else None
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=int(num_heads),
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, int(num_layers)))
        self.global_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, self.embedding_dim))
        self.curve_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, self.embedding_dim))
        self.count_reconstruction = nn.Linear(self.embedding_dim, len(self.count_keys) * self.count_bins)
        self.curve_type_reconstruction = nn.Linear(self.embedding_dim, max(self.type_dim, 1))
        self.curve_outer_reconstruction = nn.Linear(self.embedding_dim, max(self.outer_dim, 1))
        self.curve_valid_reconstruction = nn.Linear(self.embedding_dim, 1)
        self.curve_loop_reconstruction = nn.Linear(self.embedding_dim, max(self.loop_id_bins, 1))

    def _curve_tokens(
        self,
        *,
        curve_type_targets: torch.Tensor,
        curve_outer_targets: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        curve_loop_id: torch.Tensor,
        curve_loop_id_mask: torch.Tensor,
    ) -> torch.Tensor:
        slot_count = curve_type_targets.shape[1]
        positions = torch.arange(slot_count, device=curve_type_targets.device).clamp(max=self.curve_slots - 1)
        loop_targets = curve_loop_id.masked_fill(~curve_loop_id_mask.bool(), 0)
        return (
            self.slot_embed(positions).unsqueeze(0)
            + self.type_embed(curve_type_targets.long().clamp(min=0, max=max(self.type_dim - 1, 0)))
            + self.outer_embed(curve_outer_targets.long().clamp(min=0, max=max(self.outer_dim - 1, 0)))
            + self.valid_embed(curve_valid_mask.long().clamp(min=0, max=1))
            + self.loop_embed(loop_targets.long().clamp(min=0, max=max(self.loop_id_bins - 1, 0)))
            + self.token_type_embed.weight[2].view(1, 1, -1)
        )

    def forward(
        self,
        *,
        count_classes: torch.Tensor,
        count_mask: torch.Tensor,
        curve_type_targets: torch.Tensor,
        curve_outer_targets: torch.Tensor,
        curve_valid_mask: torch.Tensor,
        curve_loop_id: torch.Tensor,
        curve_loop_id_mask: torch.Tensor,
        discrete_token: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch_size = count_classes.shape[0]
        key_ids = torch.arange(len(self.count_keys), device=count_classes.device)
        count_tokens = (
            self.count_embed(count_classes.long().clamp(min=0, max=max(self.count_bins - 1, 0)))
            + self.count_key_embed(key_ids).unsqueeze(0)
            + self.token_type_embed.weight[1].view(1, 1, -1)
        )
        count_tokens = count_tokens * count_mask.float().unsqueeze(-1)
        curve_tokens = self._curve_tokens(
            curve_type_targets=curve_type_targets,
            curve_outer_targets=curve_outer_targets,
            curve_valid_mask=curve_valid_mask,
            curve_loop_id=curve_loop_id,
            curve_loop_id_mask=curve_loop_id_mask,
        )
        cls = self.cls_token.unsqueeze(0).expand(batch_size, -1, -1)
        cls = cls + self.token_type_embed.weight[0].view(1, 1, -1)
        if discrete_token is not None and self.discrete_condition is not None:
            cls = cls + self.discrete_condition(discrete_token.float()).unsqueeze(1)
        hidden = _finite_hidden(self.encoder(_finite_hidden(torch.cat([cls, count_tokens, curve_tokens], dim=1))))
        global_token = _safe_normalize(self.global_head(hidden[:, 0]), dim=-1)
        curve_hidden = hidden[:, 1 + len(self.count_keys) :]
        curve_token = _safe_normalize(self.curve_head(curve_hidden), dim=-1)
        return {
            "global_token": global_token,
            "curve_tokens": curve_token,
            "count_logits": _finite_hidden(self.count_reconstruction(global_token), clip=30.0).view(
                batch_size,
                len(self.count_keys),
                self.count_bins,
            ),
            "curve_type_logits": _finite_hidden(self.curve_type_reconstruction(curve_token), clip=30.0),
            "curve_outer_logits": _finite_hidden(self.curve_outer_reconstruction(curve_token), clip=30.0),
            "curve_valid_logits": _finite_hidden(self.curve_valid_reconstruction(curve_token).squeeze(-1), clip=30.0),
            "curve_loop_id_logits": _finite_hidden(self.curve_loop_reconstruction(curve_token), clip=30.0),
        }


class ContinuousGeometryTokenizer(nn.Module):
    """VQ tokenizer for continuous CAD geometry conditioned on topology tokens."""

    def __init__(
        self,
        *,
        slots: int,
        local_param_dim: int,
        theta_dim: int,
        sketch_dim: int,
        topology_embedding_dim: int = 256,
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
        if hidden_dim % int(num_heads) != 0:
            raise ValueError(
                f"ContinuousGeometryTokenizer hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )
        self.slots = int(slots)
        self.local_param_dim = int(local_param_dim)
        self.theta_dim = int(theta_dim)
        self.sketch_dim = int(sketch_dim)
        self.topology_embedding_dim = int(topology_embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.code_dim = int(code_dim)
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.coordinate_scale = max(float(coordinate_scale), 1.0e-6)
        self.commitment_weight = float(commitment_weight)

        self.cls_token = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.token_type_embed = nn.Embedding(5, hidden_dim)
        self.slot_embed = nn.Embedding(self.slots, hidden_dim)
        self.topology_global_proj = nn.Linear(self.topology_embedding_dim, hidden_dim)
        self.topology_curve_proj = nn.Linear(self.topology_embedding_dim, hidden_dim)
        self.theta_proj = nn.Sequential(
            nn.LayerNorm(self.theta_dim * 2),
            nn.Linear(self.theta_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.sketch_proj = nn.Sequential(
            nn.LayerNorm(self.sketch_dim * 2),
            nn.Linear(self.sketch_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.bbox_proj = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, hidden_dim),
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
            nhead=int(num_heads),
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
        self.decoder_theta = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.theta_dim),
        )
        self.decoder_sketch = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.sketch_dim),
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

    def _codebook_view(self) -> torch.Tensor:
        # FSDP may expose the parameter as a flattened view inside wrapped
        # forwards. Keep all VQ math shape-stable by restoring [K, C, D].
        return self.codebook.view(self.num_codebooks, self.codebook_size, self.code_dim)

    def _scaled_continuous(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.asinh(_finite_hidden(values, clip=1.0e4).float() / self.coordinate_scale) * mask.float()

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
        topology_global_token: torch.Tensor,
        topology_curve_tokens: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, slot_count, _ = curve_params_local.shape
        theta_token = self.theta_proj(
            torch.cat([self._scaled_continuous(theta, theta_mask), theta_mask.float()], dim=-1)
        ) + self.token_type_embed.weight[1].view(1, -1)
        sketch_token = self.sketch_proj(
            torch.cat([self._scaled_continuous(sketch, sketch_mask), sketch_mask.float()], dim=-1)
        ) + self.token_type_embed.weight[2].view(1, -1)
        bbox_token = self.bbox_proj(
            torch.cat([self._scaled_continuous(bbox_local, bbox_local_mask), bbox_local_mask.float()], dim=-1)
        ) + self.token_type_embed.weight[3].view(1, -1)
        topo_global = _finite_hidden(self.topology_global_proj(_finite_hidden(topology_global_token)), clip=100.0)
        curve_positions = torch.arange(slot_count, device=curve_params_local.device).clamp(max=self.slots - 1)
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
            + _finite_hidden(self.topology_curve_proj(_finite_hidden(topology_curve_tokens)), clip=100.0)
            + self.slot_embed(curve_positions).unsqueeze(0)
            + self.token_type_embed.weight[4].view(1, 1, -1)
        )
        cls = self.cls_token.unsqueeze(0).expand(batch_size, -1, -1)
        cls = cls + self.token_type_embed.weight[0].view(1, 1, -1) + topo_global.unsqueeze(1)
        tokens = _finite_hidden(torch.cat([cls, theta_token.unsqueeze(1), sketch_token.unsqueeze(1), bbox_token.unsqueeze(1), curve_tokens], dim=1))
        hidden = _finite_hidden(self.encoder(tokens)[:, 0])
        return _finite_hidden(self.code_head(hidden), clip=100.0).view(batch_size, self.num_codebooks, self.code_dim)

    def quantize(self, z_e: torch.Tensor) -> dict[str, torch.Tensor]:
        codebook = self._codebook_view().float()
        distances = (
            _finite_hidden(z_e, clip=100.0).float().pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * torch.einsum("bkd,kcd->bkc", _finite_hidden(z_e, clip=100.0).float(), codebook)
            + codebook.pow(2).sum(dim=-1).unsqueeze(0)
        )
        distances = _finite_hidden(distances, clip=1.0e8)
        code_indices = distances.argmin(dim=-1)
        expanded_codebook = self._codebook_view().unsqueeze(0).expand(z_e.shape[0], -1, -1, -1)
        gather_index = code_indices[:, :, None, None].expand(-1, -1, 1, self.code_dim)
        quantized = expanded_codebook.gather(dim=2, index=gather_index).squeeze(2).to(z_e.dtype)
        quantized_st = z_e + (quantized - z_e).detach()
        z_e = _finite_hidden(z_e, clip=100.0)
        quantized = _finite_hidden(quantized, clip=100.0)
        quantized_st = _finite_hidden(quantized_st, clip=100.0)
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
        probs = torch.softmax(_finite_hidden(code_logits, clip=30.0).float(), dim=-1)
        codebook = self._codebook_view().float()
        return _finite_hidden(torch.einsum("bkc,kcd->bkd", probs, codebook).to(code_logits.dtype), clip=100.0)

    def decode_from_embeddings(
        self,
        code_embeddings: torch.Tensor,
        *,
        topology_global_token: torch.Tensor,
        topology_curve_tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = code_embeddings.shape[0]
        slot_count = topology_curve_tokens.shape[1]
        code_context = _finite_hidden(self.code_fusion(_finite_hidden(code_embeddings).reshape(batch_size, -1)), clip=100.0)
        global_context = _finite_hidden(self.topology_global_proj(_finite_hidden(topology_global_token)), clip=100.0)
        global_pair = torch.cat([code_context, global_context], dim=-1)
        global_pair = _finite_hidden(global_pair, clip=100.0)
        theta = _finite_hidden(self.decoder_theta(global_pair), clip=1.0e4)
        sketch = _finite_hidden(self.decoder_sketch(global_pair), clip=1.0e4)
        bbox_raw = _finite_hidden(self.decoder_bbox(global_pair), clip=1.0e4)
        bbox_center = bbox_raw[..., :2]
        bbox_size = F.softplus(bbox_raw[..., 2:]) + 1.0e-4
        bbox_half = 0.5 * bbox_size
        bbox_local = torch.cat([bbox_center - bbox_half, bbox_center + bbox_half], dim=-1)
        curve_context = code_context[:, None, :].expand(-1, slot_count, -1)
        topo_curve = _finite_hidden(self.topology_curve_proj(_finite_hidden(topology_curve_tokens)), clip=100.0)
        curve_params_local = _finite_hidden(self.decoder_curve(_finite_hidden(torch.cat([curve_context, topo_curve], dim=-1))), clip=1.0e4)
        return {
            "theta": theta,
            "sketch": sketch,
            "bbox_local": bbox_local,
            "bbox_center_size_local": torch.cat([bbox_center, bbox_size], dim=-1),
            "curve_params_local": curve_params_local,
        }

    def forward(
        self,
        *,
        theta: torch.Tensor | None = None,
        theta_mask: torch.Tensor | None = None,
        sketch: torch.Tensor | None = None,
        sketch_mask: torch.Tensor | None = None,
        bbox_local: torch.Tensor | None = None,
        bbox_local_mask: torch.Tensor | None = None,
        curve_params_local: torch.Tensor | None = None,
        curve_param_local_mask: torch.Tensor | None = None,
        topology_global_token: torch.Tensor,
        topology_curve_tokens: torch.Tensor,
        code_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if code_logits is not None:
            return self.decode_from_embeddings(
                self.soft_code_embeddings(code_logits),
                topology_global_token=topology_global_token,
                topology_curve_tokens=topology_curve_tokens,
            )

        required = {
            "theta": theta,
            "theta_mask": theta_mask,
            "sketch": sketch,
            "sketch_mask": sketch_mask,
            "bbox_local": bbox_local,
            "bbox_local_mask": bbox_local_mask,
            "curve_params_local": curve_params_local,
            "curve_param_local_mask": curve_param_local_mask,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"ContinuousGeometryTokenizer.forward missing required tensors: {missing}")

        z_e = self.encode(
            theta=theta,
            theta_mask=theta_mask,
            sketch=sketch,
            sketch_mask=sketch_mask,
            bbox_local=bbox_local,
            bbox_local_mask=bbox_local_mask,
            curve_params_local=curve_params_local,
            curve_param_local_mask=curve_param_local_mask,
            topology_global_token=topology_global_token,
            topology_curve_tokens=topology_curve_tokens,
        )
        quantized = self.quantize(z_e)
        decoded = self.decode_from_embeddings(
            quantized["quantized_st"],
            topology_global_token=topology_global_token,
            topology_curve_tokens=topology_curve_tokens,
        )
        return {**quantized, **decoded}
