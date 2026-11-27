"""Intent evidence and multimodal fusion blocks for CAD inverse dynamics."""

from __future__ import annotations

import torch
from torch import nn

from cad_foundation.models.numerics import bounded_tensor


def _finite(value: torch.Tensor, clip: float | None = None) -> torch.Tensor:
    # Do not silently turn learned NaN/Inf activations into zeros.
    return bounded_tensor(value, clip=clip)


class IntentEvidenceEncoder(nn.Module):
    """Encode non-answer evidence for the operation router.

    The encoder uses only observable state-change evidence: latent deltas,
    optional metadata masks/values, and optional BRep global feature deltas.
    It does not consume GT operation labels.
    """

    def __init__(
        self,
        *,
        latent_dim: int,
        hidden_dim: int,
        metadata_dim: int = 0,
        brep_global_dim: int = 12,
        dropout: float = 0.1,
        hidden_clip: float = 100.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.metadata_dim = max(0, int(metadata_dim))
        self.brep_global_dim = max(0, int(brep_global_dim))
        self.hidden_clip = max(float(hidden_clip), 1.0)
        self.latent_proj = nn.Sequential(
            nn.LayerNorm(latent_dim * 8),
            nn.Linear(latent_dim * 8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.metadata_proj = (
            nn.Sequential(
                nn.LayerNorm(self.metadata_dim * 2),
                nn.Linear(self.metadata_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if self.metadata_dim > 0
            else None
        )
        self.brep_proj = (
            nn.Sequential(
                nn.LayerNorm(self.brep_global_dim * 6),
                nn.Linear(self.brep_global_dim * 6, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if self.brep_global_dim > 0
            else None
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    @staticmethod
    def _masked_history_delta(history_tokens: torch.Tensor | None, history_mask: torch.Tensor | None) -> torch.Tensor | None:
        if history_tokens is None or history_tokens.ndim != 4:
            return None
        batch, history, _, dim = history_tokens.shape
        if history == 0:
            return history_tokens.new_zeros(batch, dim)
        if history_mask is None:
            history_mask = torch.ones(batch, history, dtype=torch.bool, device=history_tokens.device)
        else:
            history_mask = history_mask.to(device=history_tokens.device, dtype=torch.bool)
        pooled = history_tokens.float().mean(dim=2)
        first_index = history_mask.float().argmax(dim=1)
        last_index = history - 1 - history_mask.float().flip(dims=[1]).argmax(dim=1)
        batch_index = torch.arange(batch, device=history_tokens.device)
        first = pooled[batch_index, first_index]
        last = pooled[batch_index, last_index]
        return last - first

    def forward(
        self,
        *,
        current: torch.Tensor,
        next_tokens: torch.Tensor,
        goal: torch.Tensor,
        history_tokens: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        metadata: torch.Tensor | None = None,
        metadata_mask: torch.Tensor | None = None,
        brep_global_summary: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        current_mean = current.float().mean(dim=1)
        next_delta = (next_tokens - current).float().mean(dim=1)
        goal_delta = (goal - current).float().mean(dim=1)
        current_abs = current.float().abs().mean(dim=1)
        next_delta_abs = (next_tokens - current).float().abs().mean(dim=1)
        goal_delta_abs = (goal - current).float().abs().mean(dim=1)
        history_delta = self._masked_history_delta(history_tokens, history_mask)
        if history_delta is None:
            history_delta = torch.zeros_like(current_mean)
        latent_summary = torch.cat(
            [
                current_mean,
                next_delta,
                goal_delta,
                current_abs,
                next_delta_abs,
                goal_delta_abs,
                history_delta,
                history_delta.abs(),
            ],
            dim=-1,
        )
        latent_token = _finite(self.latent_proj(_finite(latent_summary, self.hidden_clip)), self.hidden_clip)

        if self.metadata_proj is not None and isinstance(metadata, torch.Tensor):
            mask = (
                torch.ones_like(metadata, dtype=metadata.dtype)
                if metadata_mask is None
                else metadata_mask.to(device=metadata.device, dtype=metadata.dtype)
            )
            metadata_token = _finite(self.metadata_proj(torch.cat([metadata.float(), mask.float()], dim=-1)), self.hidden_clip)
        else:
            metadata_token = latent_token.new_zeros(latent_token.shape)

        if self.brep_proj is not None and isinstance(brep_global_summary, torch.Tensor):
            brep_token = _finite(self.brep_proj(_finite(brep_global_summary, self.hidden_clip)), self.hidden_clip)
        else:
            brep_token = latent_token.new_zeros(latent_token.shape)

        intent = _finite(self.fuse(torch.cat([latent_token, metadata_token, brep_token], dim=-1)), self.hidden_clip)
        debug = {
            "intent_evidence_norm": intent.float().norm(dim=-1).mean(),
            "intent_latent_norm": latent_token.float().norm(dim=-1).mean(),
            "intent_metadata_norm": metadata_token.float().norm(dim=-1).mean(),
            "intent_brep_norm": brep_token.float().norm(dim=-1).mean(),
        }
        return intent.unsqueeze(1), debug


class MultimodalFusionMemory(nn.Module):
    """Fuse state, transition, goal, BRep-enriched, and intent tokens.

    Tokens keep their original role-specific lengths so the existing process
    decoders can continue to use state/transition/goal memories. The fused
    global memory is also returned for task-query decoding.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        hidden_clip: float = 100.0,
    ) -> None:
        super().__init__()
        self.hidden_clip = max(float(hidden_clip), 1.0)
        self.role_embed = nn.Embedding(4, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(1, int(num_layers)))
        self.gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

    def _add_role(self, tokens: torch.Tensor, role: int) -> torch.Tensor:
        role_ids = torch.full(tokens.shape[:2], role, dtype=torch.long, device=tokens.device)
        return tokens + self.role_embed(role_ids)

    def _gated(self, original: torch.Tensor, fused: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = self.gate(torch.cat([original, fused], dim=-1))
        output = original + gate * (fused - original)
        return _finite(self.final_norm(output), self.hidden_clip), gate.float().mean()

    def forward(
        self,
        *,
        state_memory: torch.Tensor,
        transition_memory: torch.Tensor,
        goal_memory: torch.Tensor,
        intent_token: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        pieces = [
            self._add_role(_finite(state_memory, self.hidden_clip), 0),
            self._add_role(_finite(transition_memory, self.hidden_clip), 1),
            self._add_role(_finite(goal_memory, self.hidden_clip), 2),
        ]
        lengths = [state_memory.shape[1], transition_memory.shape[1], goal_memory.shape[1]]
        if intent_token is not None:
            pieces.append(self._add_role(_finite(intent_token, self.hidden_clip), 3))
            lengths.append(intent_token.shape[1])
        memory = torch.cat(pieces, dim=1)
        fused = _finite(self.encoder(memory), self.hidden_clip)
        split = list(torch.split(fused, lengths, dim=1))
        state_fused, state_gate = self._gated(state_memory, split[0])
        transition_fused, transition_gate = self._gated(transition_memory, split[1])
        goal_fused, goal_gate = self._gated(goal_memory, split[2])
        fused_memory = torch.cat([state_fused, transition_fused, goal_fused] + split[3:], dim=1)
        debug = {
            "fusion_state_gate_mean": state_gate,
            "fusion_transition_gate_mean": transition_gate,
            "fusion_goal_gate_mean": goal_gate,
            "fusion_state_norm": state_fused.float().norm(dim=-1).mean(),
            "fusion_transition_norm": transition_fused.float().norm(dim=-1).mean(),
            "fusion_goal_norm": goal_fused.float().norm(dim=-1).mean(),
            "fusion_memory_norm": fused_memory.float().norm(dim=-1).mean(),
            "fusion_memory_zero_fraction": (fused_memory.float().abs() <= 1.0e-12).float().mean(),
            "fusion_token_count": torch.tensor(float(fused_memory.shape[1]), device=fused_memory.device),
        }
        return {
            "state_memory": state_fused,
            "transition_memory": transition_fused,
            "goal_memory": goal_fused,
            "fused_memory": _finite(fused_memory, self.hidden_clip),
            "debug": debug,
        }
