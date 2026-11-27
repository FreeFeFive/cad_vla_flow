"""Independent, extension-free PointNet++ set abstraction used by TransCAD.

This implements actual farthest-point sampling, radius grouping, local shared
PointNets and neighborhood max pooling. It does not consume Ours features.
The sampling indices are deliberately nondifferentiable, as in PointNet++.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def index_points(points: Tensor, indices: Tensor) -> Tensor:
    batch = torch.arange(points.shape[0], device=points.device)
    batch = batch.view(-1, *([1] * (indices.ndim - 1))).expand_as(indices)
    return points[batch, indices]


@torch.no_grad()
def farthest_point_sample(xyz: Tensor, npoint: int) -> Tensor:
    """Deterministic FPS, with the first input point as the initial centroid."""
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape[1] == 0:
        raise ValueError("FPS requires nonempty [batch, points, 3] coordinates")
    count = min(npoint, xyz.shape[1])
    if count == xyz.shape[1]:
        # Sampling the entire population needs no iterative distance updates.
        # Subsequent local PointNets/max-pooling are permutation invariant.
        return torch.arange(count, device=xyz.device).expand(xyz.shape[0], -1)
    chosen = torch.zeros(xyz.shape[0], count, device=xyz.device, dtype=torch.long)
    distances = torch.full(xyz.shape[:2], torch.inf, device=xyz.device)
    farthest = torch.zeros(xyz.shape[0], device=xyz.device, dtype=torch.long)
    batch = torch.arange(xyz.shape[0], device=xyz.device)
    for i in range(count):
        chosen[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)
        distances = torch.minimum(distances, ((xyz - centroid) ** 2).sum(-1))
        farthest = distances.argmax(-1)
    return chosen


@torch.no_grad()
def radius_group(xyz: Tensor, centroids: Tensor, radius: float, nsample: int) -> Tensor:
    """Group only points within the ball; repeat the nearest in-ball point.

    Centroids in this implementation are sampled from xyz, so every ball has
    at least one member. A genuinely empty ball is rejected explicitly.
    """
    distances = torch.cdist(centroids.float(), xyz.float())
    in_ball = distances <= radius
    if not in_ball.any(-1).all():
        raise ValueError("radius_group received a centroid with an empty ball")
    masked = distances.masked_fill(~in_ball, torch.inf)
    count = min(nsample, xyz.shape[1])
    values, indices = masked.topk(count, largest=False, dim=-1)
    first = indices[..., :1]
    indices = torch.where(torch.isfinite(values), indices, first.expand_as(indices))
    if count < nsample:
        indices = torch.cat((indices, first.expand(*first.shape[:-1], nsample - count)), -1)
    return indices


@torch.no_grad()
def estimate_normals(xyz: Tensor, neighbors: int = 16) -> Tensor:
    """PCA normals when the task supplies xyz without mesh normals.

    This is an explicitly documented input adaptation, not the paper's [35]
    mesh-normal preprocessing. Normal sign is fixed away from the cloud center.
    """
    count = min(neighbors, xyz.shape[1])
    indices = torch.cdist(xyz.float(), xyz.float()).topk(count, largest=False).indices
    local = index_points(xyz.float(), indices)
    centered = local - local.mean(-2, keepdim=True)
    covariance = centered.transpose(-1, -2) @ centered / max(count, 1)
    normals = torch.linalg.eigh(covariance).eigenvectors[..., 0]
    outward = xyz.float() - xyz.float().mean(1, keepdim=True)
    sign = torch.where((normals * outward).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    return (normals * sign).to(xyz.dtype)


class SetAbstraction(nn.Module):
    def __init__(self, npoint: int, radius: float, nsample: int,
                 in_channels: int, channels: tuple[int, ...]):
        super().__init__()
        self.npoint, self.radius, self.nsample = npoint, radius, nsample
        layers = []
        width = in_channels + 3
        for output in channels:
            layers.extend((nn.Conv2d(width, output, 1, bias=False),
                           nn.BatchNorm2d(output), nn.ReLU()))
            width = output
        self.local_pointnet = nn.Sequential(*layers)

    def forward(self, xyz: Tensor, features: Tensor) -> tuple[Tensor, Tensor]:
        centroids = index_points(xyz, farthest_point_sample(xyz, self.npoint))
        indices = radius_group(xyz, centroids, self.radius, self.nsample)
        relative_xyz = index_points(xyz, indices) - centroids.unsqueeze(-2)
        grouped = torch.cat((relative_xyz, index_points(features, indices)), -1)
        local = self.local_pointnet(grouped.permute(0, 3, 1, 2))
        return centroids, local.max(-1).values.transpose(1, 2)


class PointNetPlusPlus(nn.Module):
    """Four set-abstraction stages; forward -> [B, min(npoints[-1], N), D].

    The paper specifies point counts, radii and sample counts but not channel
    widths. Default widths below are implementation choices, recorded in README.
    Each baseline must instantiate its own module/weights when sharing this code.
    """
    def __init__(self, d_model: int = 256,
                 npoints: tuple[int, ...] = (512, 256, 128, 16),
                 radii: tuple[float, ...] = (0.1, 0.2, 0.4, 0.8),
                 nsamples: tuple[int, ...] = (64, 64, 64, 32),
                 channels: tuple[tuple[int, ...], ...] | None = None):
        super().__init__()
        channels = channels or ((32, 32, 64), (64, 64, 128),
                                (128, 128, 256), (256, 256, 256))
        if not (len(npoints) == len(radii) == len(nsamples) == len(channels) == 4):
            raise ValueError("PointNetPlusPlus requires exactly four SA stages")
        if any(x < 1 for x in (*npoints, *nsamples)) or any(r <= 0 for r in radii):
            raise ValueError("SA counts and radii must be positive")
        stages = []
        width = 3  # Normals; xyz is additionally concatenated within each group.
        for npoint, radius, nsample, widths in zip(npoints, radii, nsamples, channels):
            stages.append(SetAbstraction(npoint, radius, nsample, width, tuple(widths)))
            width = widths[-1]
        self.stages = nn.ModuleList(stages)
        self.projection = nn.Linear(width, d_model) if width != d_model else nn.Identity()

    def forward(self, points: Tensor, *, return_xyz: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        if points.ndim != 3 or points.shape[-1] not in (3, 6) or points.shape[1] < 1:
            raise ValueError("points must have shape [B, N>0, 3|6]")
        if not torch.isfinite(points).all():
            raise ValueError("points contain nonfinite coordinates or normals")
        xyz = points[..., :3]
        features = points[..., 3:] if points.shape[-1] == 6 else estimate_normals(xyz)
        for stage in self.stages:
            xyz, features = stage(xyz, features)
        tokens = self.projection(features)
        return (tokens, xyz) if return_xyz else tokens

    def global_embedding(self, points: Tensor) -> Tensor:
        return self(points).mean(1)
