"""Lightweight BRep graph encoder for STEP-derived CAD state graphs."""

from __future__ import annotations

import torch
from torch import nn

from cad_foundation.models.numerics import bounded_tensor


def _finite_features(value: torch.Tensor) -> torch.Tensor:
    # BRep input is validated by the training boundary; preserve bad values here.
    return bounded_tensor(value)


def _bounded_hidden(value: torch.Tensor, clip: float | None = None) -> torch.Tensor:
    return bounded_tensor(value, clip=clip)


class BRepSetEncoder(nn.Module):
    """Encode one variable-size BRep graph with masked set pooling.

    The first version intentionally stays lightweight: face/edge/vertex/global
    features are independently projected, pooled, and fused with a small
    Transformer over type tokens. The extracted adjacency tensors are preserved
    in the data format and can be used by a future message-passing encoder.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        global_dim: int = 12,
        face_dim: int = 22,
        edge_dim: int = 18,
        vertex_dim: int = 3,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        hidden_clip: float = 50.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hidden_clip = max(float(hidden_clip), 1.0)
        self.global_proj = nn.Sequential(
            nn.LayerNorm(global_dim),
            nn.Linear(global_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.face_proj = self._make_node_proj(face_dim, hidden_dim, dropout)
        self.edge_proj = self._make_node_proj(edge_dim, hidden_dim, dropout)
        self.vertex_proj = self._make_node_proj(vertex_dim, hidden_dim, dropout)
        self.type_embed = nn.Embedding(4, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fuser = nn.TransformerEncoder(encoder_layer, num_layers=max(1, num_layers))
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _make_node_proj(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] == 0:
            return torch.zeros(tokens.shape[0], tokens.shape[-1], dtype=tokens.dtype, device=tokens.device)
        weights = mask.to(dtype=tokens.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return (tokens * weights).sum(dim=1) / denom

    @staticmethod
    def masked_max(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] == 0:
            return torch.zeros(tokens.shape[0], tokens.shape[-1], dtype=tokens.dtype, device=tokens.device)
        masked = tokens.masked_fill(~mask.unsqueeze(-1), -1.0e4)
        pooled = masked.max(dim=1).values
        valid = mask.any(dim=1).unsqueeze(-1)
        return torch.where(valid, pooled, torch.zeros_like(pooled))

    def encode_nodes(self, features: torch.Tensor, mask: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        hidden = _bounded_hidden(proj(features), self.hidden_clip)
        return 0.5 * (self.masked_mean(hidden, mask) + self.masked_max(hidden, mask))

    def forward(self, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        global_token = self.global_proj(_finite_features(graph["global_features"]))
        face_token = self.encode_nodes(_finite_features(graph["face_features"]), graph["face_mask"].bool(), self.face_proj)
        edge_token = self.encode_nodes(_finite_features(graph["edge_features"]), graph["edge_mask"].bool(), self.edge_proj)
        vertex_token = self.encode_nodes(
            _finite_features(graph["vertex_features"]),
            graph["vertex_mask"].bool(),
            self.vertex_proj,
        )
        tokens = torch.stack([global_token, face_token, edge_token, vertex_token], dim=1)
        type_ids = torch.arange(4, device=tokens.device)
        tokens = tokens + self.type_embed(type_ids).unsqueeze(0)
        fused = _bounded_hidden(self.fuser(tokens), self.hidden_clip)
        return _bounded_hidden(self.final_norm(self.output_proj(fused.flatten(start_dim=1))), self.hidden_clip)


class BRepGraphEncoder(nn.Module):
    """Encode STEP-derived BRep graphs with lightweight incidence message passing.

    This encoder keeps the same final hidden vector interface as BRepSetEncoder,
    but the type tokens are built after vertex->edge, edge->face, edge->wire,
    and face->wire aggregation. `entity_tokens` exposes the fused type-level
    graph tokens so the mapper can attend to more than one pooled BRep vector.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        global_dim: int = 12,
        face_dim: int = 22,
        edge_dim: int = 18,
        vertex_dim: int = 3,
        num_heads: int = 8,
        num_layers: int = 2,
        message_layers: int = 2,
        dropout: float = 0.1,
        hidden_clip: float = 50.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hidden_clip = max(float(hidden_clip), 1.0)
        self.global_proj = nn.Sequential(
            nn.LayerNorm(global_dim),
            nn.Linear(global_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.face_proj = BRepSetEncoder._make_node_proj(face_dim, hidden_dim, dropout)
        self.edge_proj = BRepSetEncoder._make_node_proj(edge_dim, hidden_dim, dropout)
        self.vertex_proj = BRepSetEncoder._make_node_proj(vertex_dim, hidden_dim, dropout)
        self.edge_fuse = self._make_fuse(hidden_dim * 2, hidden_dim, dropout)
        self.face_fuse = self._make_fuse(hidden_dim * 2, hidden_dim, dropout)
        self.wire_outer_embed = nn.Embedding(2, hidden_dim)
        self.wire_fuse = self._make_fuse(hidden_dim * 3, hidden_dim, dropout)
        self.message_layers = max(1, int(message_layers))
        self.type_embed = nn.Embedding(5, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fuser = nn.TransformerEncoder(encoder_layer, num_layers=max(1, num_layers))
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 5),
            nn.Linear(hidden_dim * 5, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _make_fuse(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    @staticmethod
    def _masked_tokens(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] == 0:
            return tokens
        return tokens * mask.to(dtype=tokens.dtype).unsqueeze(-1)

    @staticmethod
    def _aggregate_pairs(source: torch.Tensor, pairs: torch.Tensor, target_count: int) -> torch.Tensor:
        batch, _, hidden_dim = source.shape
        if target_count == 0 or pairs.shape[-1] == 0 or source.shape[1] == 0:
            return source.new_zeros(batch, target_count, hidden_dim)
        target = pairs[:, 0].long()
        src = pairs[:, 1].long()
        valid = (target >= 0) & (target < target_count) & (src >= 0) & (src < source.shape[1])
        safe_target = target.clamp(min=0, max=max(target_count - 1, 0))
        safe_src = src.clamp(min=0, max=max(source.shape[1] - 1, 0))
        gathered = source.gather(1, safe_src.unsqueeze(-1).expand(-1, -1, hidden_dim))
        gathered = gathered * valid.to(dtype=source.dtype).unsqueeze(-1)
        out = source.new_zeros(batch, target_count, hidden_dim)
        out.scatter_add_(1, safe_target.unsqueeze(-1).expand(-1, -1, hidden_dim), gathered)
        counts = source.new_zeros(batch, target_count, 1)
        counts.scatter_add_(1, safe_target.unsqueeze(-1), valid.to(dtype=source.dtype).unsqueeze(-1))
        return out / counts.clamp(min=1.0)

    @staticmethod
    def _gather_by_index(source: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        batch, _, hidden_dim = source.shape
        if index.shape[1] == 0 or source.shape[1] == 0:
            return source.new_zeros(batch, index.shape[1], hidden_dim)
        valid = (index >= 0) & (index < source.shape[1])
        safe_index = index.long().clamp(min=0, max=max(source.shape[1] - 1, 0))
        gathered = source.gather(1, safe_index.unsqueeze(-1).expand(-1, -1, hidden_dim))
        return gathered * valid.to(dtype=source.dtype).unsqueeze(-1)

    def _graph_tokens(self, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        global_token = _bounded_hidden(self.global_proj(_finite_features(graph["global_features"])), self.hidden_clip)
        vertex = self._masked_tokens(
            _bounded_hidden(self.vertex_proj(_finite_features(graph["vertex_features"])), self.hidden_clip),
            graph["vertex_mask"].bool(),
        )
        edge = self._masked_tokens(
            _bounded_hidden(self.edge_proj(_finite_features(graph["edge_features"])), self.hidden_clip),
            graph["edge_mask"].bool(),
        )
        face = self._masked_tokens(
            _bounded_hidden(self.face_proj(_finite_features(graph["face_features"])), self.hidden_clip),
            graph["face_mask"].bool(),
        )
        wire_mask = graph.get("wire_mask")
        if wire_mask is None:
            wire_mask = torch.zeros(
                edge.shape[0],
                0,
                dtype=torch.bool,
                device=edge.device,
            )
        else:
            wire_mask = wire_mask.bool()
        wire_outer = graph.get("wire_is_outer")
        if wire_outer is None:
            wire_outer = torch.zeros_like(wire_mask)
        wire_outer = wire_outer.to(device=edge.device, dtype=torch.long).clamp(min=0, max=1)

        for _ in range(self.message_layers):
            edge_from_vertex = self._aggregate_pairs(vertex, graph["edge_vertex_index"], edge.shape[1])
            edge = self._masked_tokens(
                _bounded_hidden(edge + self.edge_fuse(torch.cat([edge, edge_from_vertex], dim=-1)), self.hidden_clip),
                graph["edge_mask"].bool(),
            )
            face_from_edge = self._aggregate_pairs(edge, graph["face_edge_index"], face.shape[1])
            face = self._masked_tokens(
                _bounded_hidden(face + self.face_fuse(torch.cat([face, face_from_edge], dim=-1)), self.hidden_clip),
                graph["face_mask"].bool(),
            )

        wire_from_edge = self._aggregate_pairs(edge, graph["wire_edge_index"], wire_mask.shape[1])
        wire_from_face = self._gather_by_index(face, graph["wire_face_index"].to(device=edge.device))
        wire_base = self.wire_outer_embed(wire_outer)
        wire = self._masked_tokens(
            _bounded_hidden(self.wire_fuse(torch.cat([wire_from_edge, wire_from_face, wire_base], dim=-1)), self.hidden_clip),
            wire_mask,
        )

        face_token = 0.5 * (
            BRepSetEncoder.masked_mean(face, graph["face_mask"].bool())
            + BRepSetEncoder.masked_max(face, graph["face_mask"].bool())
        )
        edge_token = 0.5 * (
            BRepSetEncoder.masked_mean(edge, graph["edge_mask"].bool())
            + BRepSetEncoder.masked_max(edge, graph["edge_mask"].bool())
        )
        vertex_token = 0.5 * (
            BRepSetEncoder.masked_mean(vertex, graph["vertex_mask"].bool())
            + BRepSetEncoder.masked_max(vertex, graph["vertex_mask"].bool())
        )
        wire_token = 0.5 * (
            BRepSetEncoder.masked_mean(wire, wire_mask)
            + BRepSetEncoder.masked_max(wire, wire_mask)
        )
        tokens = torch.stack([global_token, face_token, edge_token, vertex_token, wire_token], dim=1)
        type_ids = torch.arange(5, device=tokens.device)
        return _bounded_hidden(self.fuser(tokens + self.type_embed(type_ids).unsqueeze(0)), self.hidden_clip)

    def entity_tokens(self, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._graph_tokens(graph)

    def forward(self, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self._graph_tokens(graph)
        return _bounded_hidden(self.final_norm(self.output_proj(tokens.flatten(start_dim=1))), self.hidden_clip)
