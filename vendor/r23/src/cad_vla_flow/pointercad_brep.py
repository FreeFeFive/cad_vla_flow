"""Pointer-CAD compatible UV-grid and edge-aware BRep candidate encoder.

The upstream implementation uses DGL.  This transplant keeps its feature
dimensions and message-passing equations, but operates on padded PyTorch
tensors so CAD-VLA-FLOW does not acquire a new runtime dependency.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


POINTERCAD_FACE_GRID_SIZE = 32
POINTERCAD_EDGE_GRID_SIZE = 32
POINTERCAD_FACE_CHANNELS = 8
POINTERCAD_EDGE_CHANNELS = 12
POINTERCAD_POINTER_DIM = 128


def _conv1d(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm1d(out_channels),
        nn.LeakyReLU(),
    )


def _conv2d(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(),
    )


def _initialise_kaiming(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.kaiming_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class PointerCADCurveEncoder(nn.Module):
    """The upstream 12 -> 64 -> 128 -> 256 UV-Net edge encoder."""

    def __init__(self, output_dim: int = POINTERCAD_POINTER_DIM) -> None:
        super().__init__()
        self.network = nn.Sequential(
            _conv1d(POINTERCAD_EDGE_CHANNELS, 64),
            _conv1d(64, 128),
            _conv1d(128, 256),
            nn.AdaptiveAvgPool1d(1),
        )
        self.output = nn.Sequential(
            nn.Linear(256, output_dim, bias=False),
            nn.BatchNorm1d(output_dim),
            nn.LeakyReLU(),
        )
        self.apply(_initialise_kaiming)

    def forward(self, grids: torch.Tensor) -> torch.Tensor:
        if grids.ndim != 3 or grids.shape[-2:] != (
            POINTERCAD_EDGE_GRID_SIZE,
            POINTERCAD_EDGE_CHANNELS,
        ):
            raise ValueError("Pointer-CAD edge grids must be [edge,32,12]")
        encoded = self.network(grids.transpose(1, 2)).flatten(1)
        return self.output(encoded)


class PointerCADSurfaceEncoder(nn.Module):
    """The upstream 8 -> 64 -> 128 -> 256 UV-Net face encoder."""

    def __init__(self, output_dim: int = POINTERCAD_POINTER_DIM) -> None:
        super().__init__()
        self.network = nn.Sequential(
            _conv2d(POINTERCAD_FACE_CHANNELS, 64),
            _conv2d(64, 128),
            _conv2d(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.output = nn.Sequential(
            nn.Linear(256, output_dim, bias=False),
            nn.BatchNorm1d(output_dim),
            nn.LeakyReLU(),
        )
        self.apply(_initialise_kaiming)

    def forward(self, grids: torch.Tensor) -> torch.Tensor:
        if grids.ndim != 4 or grids.shape[-3:] != (
            POINTERCAD_FACE_GRID_SIZE,
            POINTERCAD_FACE_GRID_SIZE,
            POINTERCAD_FACE_CHANNELS,
        ):
            raise ValueError("Pointer-CAD face grids must be [face,32,32,8]")
        encoded = self.network(grids.permute(0, 3, 1, 2)).flatten(1)
        return self.output(encoded)


class _PointerCADMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.first = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.second = nn.Linear(hidden_dim, output_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.second(F.relu(self.norm(self.first(value))))


class PointerCADGraphLayer(nn.Module):
    """Pure-PyTorch form of Pointer-CAD equations (1) and (2)."""

    def __init__(self, dim: int = POINTERCAD_POINTER_DIM, heads: int = 8) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("Pointer-CAD graph dimension must divide attention heads")
        self.dim = int(dim)
        self.edge_weights = nn.Linear(dim, dim * dim, bias=False)
        self.node_mlp = _PointerCADMLP(dim, dim, dim)
        self.node_norm = nn.LayerNorm(dim)
        self.node_epsilon = nn.Parameter(torch.zeros(()))

        self.endpoint_projection = nn.Linear(dim, dim)
        self.edge_mlp = _PointerCADMLP(dim, dim, dim)
        self.edge_attention = nn.MultiheadAttention(
            embed_dim=dim,
            kdim=dim,
            vdim=dim,
            num_heads=heads,
            batch_first=True,
        )
        self.edge_attention_norm = nn.LayerNorm(dim)
        self.edge_norm = nn.LayerNorm(dim)
        self.edge_epsilon = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        edge_faces: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, node_count, dim = nodes.shape
        if dim != self.dim or edges.shape[:2] != edge_faces.shape[:2]:
            raise ValueError("Pointer-CAD graph tensors have inconsistent shapes")
        safe_faces = edge_faces.clamp(0, max(node_count - 1, 0))
        source = nodes.gather(
            1, safe_faces[:, :, 0, None].expand(-1, -1, dim)
        )
        target = nodes.gather(
            1, safe_faces[:, :, 1, None].expand(-1, -1, dim)
        )
        matrices = self.edge_weights(edges).reshape(
            batch, edges.shape[1], dim, dim
        )
        messages = torch.einsum("beij,bej->bei", matrices, source)
        messages = messages * edge_mask.unsqueeze(-1).to(messages.dtype)
        # scatter_add_ is not autocast-aware on CUDA.  Accumulate graph
        # messages in FP32 both to keep source/destination dtypes identical
        # and to avoid precision loss at high-degree BRep faces.
        aggregated = torch.zeros(
            batch,
            node_count,
            dim,
            dtype=torch.float32,
            device=nodes.device,
        )
        aggregated.scatter_add_(
            1,
            safe_faces[:, :, 1, None].expand(-1, -1, dim),
            messages.float(),
        )
        updated_nodes = self.node_mlp(
            aggregated + (1.0 + self.node_epsilon.float()) * nodes.float()
        )
        updated_nodes = F.leaky_relu(self.node_norm(updated_nodes))
        updated_nodes = updated_nodes * node_mask.unsqueeze(-1).to(
            updated_nodes.dtype
        )

        source_new = updated_nodes.gather(
            1, safe_faces[:, :, 0, None].expand(-1, -1, dim)
        )
        target_new = updated_nodes.gather(
            1, safe_faces[:, :, 1, None].expand(-1, -1, dim)
        )
        endpoint_sum = (
            self.endpoint_projection(source_new)
            + self.endpoint_projection(target_new)
        )
        local_edges = self.edge_mlp(
            (1.0 + self.edge_epsilon) * edges + endpoint_sum
        )
        attention_edges = torch.zeros_like(edges)
        for batch_index in range(batch):
            valid_edges = edge_mask[batch_index]
            valid_nodes = node_mask[batch_index]
            if not valid_edges.any() or not valid_nodes.any():
                continue
            query = edges[batch_index, valid_edges].unsqueeze(0)
            context = updated_nodes[batch_index, valid_nodes].unsqueeze(0)
            attended, _ = self.edge_attention(query, context, context)
            attention_edges[batch_index, valid_edges] = attended.squeeze(0).to(
                attention_edges.dtype
            )
        updated_edges = F.leaky_relu(
            self.edge_norm(local_edges)
            + self.edge_attention_norm(attention_edges + edges)
        )
        updated_edges = updated_edges * edge_mask.unsqueeze(-1).to(
            updated_edges.dtype
        )
        return updated_nodes, updated_edges


class PointerCADNonLinearDecoder(nn.Module):
    """The paper's 128 -> 512 -> 256 -> output feature decoder."""

    def __init__(self, output_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(POINTERCAD_POINTER_DIM, 512, bias=False),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256, bias=False),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, output_dim),
        )
        self.apply(_initialise_kaiming)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


class PointerCADBRepEncoder(nn.Module):
    """Return graph-aware condition features and raw UV pointer keys."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        graph_layers: int = 2,
        edge_attention_heads: int = 8,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if graph_layers != 2:
            raise ValueError("faithful Pointer-CAD uses exactly two graph updates")
        self.pointer_dim = POINTERCAD_POINTER_DIM
        self.surface_encoder = PointerCADSurfaceEncoder(self.pointer_dim)
        self.curve_encoder = PointerCADCurveEncoder(self.pointer_dim)
        self.edge_fuse = nn.Sequential(
            nn.Linear(self.pointer_dim, self.pointer_dim),
            nn.LayerNorm(self.pointer_dim),
            nn.LeakyReLU(),
        )
        self.graph_layers = nn.ModuleList(
            PointerCADGraphLayer(self.pointer_dim, edge_attention_heads)
            for _ in range(graph_layers)
        )
        self.face_decoder = PointerCADNonLinearDecoder(hidden_dim, dropout)
        self.standard_plane_pointer = nn.Parameter(
            torch.randn(3, self.pointer_dim)
        )
        self.standard_plane_feature = nn.Parameter(torch.randn(3, hidden_dim))

    def forward(
        self,
        face_grids: torch.Tensor,
        face_grid_mask: torch.Tensor,
        edge_grids: torch.Tensor,
        edge_faces: torch.Tensor,
        edge_mask: torch.Tensor,
        edge_reverse_index: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if face_grids.ndim != 5 or edge_grids.ndim != 4:
            raise ValueError("Pointer-CAD BRep grids must be padded batched tensors")
        batch, entity_count = face_grids.shape[:2]
        face_valid = face_grid_mask.bool() & entity_mask.bool()
        edge_valid = edge_mask.bool()

        encoded_faces = None
        if face_valid.any():
            encoded_faces = self.surface_encoder(face_grids[face_valid])
        feature_dtype = (
            encoded_faces.dtype if encoded_faces is not None else face_grids.dtype
        )
        face_pointer_keys = torch.zeros(
            batch,
            entity_count,
            self.pointer_dim,
            dtype=feature_dtype,
            device=face_grids.device,
        )
        if encoded_faces is not None:
            face_pointer_keys[face_valid] = encoded_faces

        edges = torch.zeros(
            batch,
            edge_grids.shape[1],
            self.pointer_dim,
            dtype=feature_dtype,
            device=edge_grids.device,
        )
        if edge_valid.any():
            encoded_edges = self.curve_encoder(edge_grids[edge_valid])
            edges[edge_valid] = encoded_edges.to(edges.dtype)
            safe_reverse = edge_reverse_index.clamp(
                0, max(edge_grids.shape[1] - 1, 0)
            )
            reverse = edges.gather(
                1, safe_reverse.unsqueeze(-1).expand(-1, -1, self.pointer_dim)
            )
            fused_edges = torch.zeros_like(edges)
            fused_edges[edge_valid] = self.edge_fuse(
                (edges + reverse)[edge_valid]
            ).to(fused_edges.dtype)
            edges = fused_edges

        nodes = face_pointer_keys
        for layer in self.graph_layers:
            nodes, edges = layer(
                nodes,
                edges,
                edge_faces,
                face_valid,
                edge_valid,
            )
            safe_reverse = edge_reverse_index.clamp(
                0, max(edge_grids.shape[1] - 1, 0)
            )
            reverse = edges.gather(
                1, safe_reverse.unsqueeze(-1).expand(-1, -1, self.pointer_dim)
            )
            if edge_valid.any():
                fused_edges = torch.zeros_like(edges)
                fused_edges[edge_valid] = self.edge_fuse(
                    (edges + reverse)[edge_valid]
                ).to(fused_edges.dtype)
                edges = fused_edges

        face_features = nodes.new_zeros(
            batch, entity_count, self.face_decoder.network[-1].out_features
        )
        if face_valid.any():
            face_features[face_valid] = self.face_decoder(
                nodes[face_valid]
            ).to(face_features.dtype)

        face_counts = face_valid.sum(dim=1)
        plane_features = torch.zeros_like(face_features)
        plane_pointer_keys = torch.zeros_like(face_pointer_keys)
        for batch_index in range(batch):
            start = int(face_counts[batch_index].item())
            available = max(entity_count - start, 0)
            plane_count = min(3, available)
            if plane_count <= 0:
                continue
            indices = torch.arange(
                start, start + plane_count, device=face_grids.device
            )
            plane_features[batch_index, indices] = (
                self.standard_plane_feature[:plane_count].to(
                    plane_features.dtype
                )
            )
            plane_pointer_keys[batch_index, indices] = (
                self.standard_plane_pointer[:plane_count].to(
                    plane_pointer_keys.dtype
                )
            )
        condition_features = face_features + plane_features
        pointer_keys = face_pointer_keys + plane_pointer_keys
        valid_weights = entity_mask.unsqueeze(-1).to(pointer_keys.dtype)
        return condition_features * valid_weights, pointer_keys * valid_weights
