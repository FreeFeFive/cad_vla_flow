"""DeepCAD's official pc2cad PointNet++ layout without CUDA extensions.

The local SA operators are shared implementation utilities; all module weights
are owned by DeepCAD. Unlike the legacy TransCAD-derived encoder, the last SA
groups all remaining points and max-pools a 1024-channel global feature.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from external_baselines.transcad.pointnet import SetAbstraction, estimate_normals


class GlobalSetAbstraction(nn.Module):
    """PointnetSAModule(mlp=[256, 256, 512, 1024], use_xyz=True).

    Upstream GroupAll concatenates raw xyz, rather than subtracting a sampled
    centroid. Every remaining point participates in the final maximum.
    """

    def __init__(self):
        super().__init__()
        layers = []
        width = 256 + 3
        for output in (256, 512, 1024):
            layers.extend((nn.Conv2d(width, output, 1, bias=False),
                           nn.BatchNorm2d(output), nn.ReLU()))
            width = output
        self.local_pointnet = nn.Sequential(*layers)

    def forward(self, xyz: Tensor, features: Tensor) -> Tensor:
        grouped = torch.cat((xyz, features), -1).transpose(1, 2).unsqueeze(2)
        return self.local_pointnet(grouped).max(-1).values.squeeze(-1)


class OfficialPC2CADEncoder(nn.Module):
    """Official 3 local SA + GroupAll + 1024→512→256→256 regression.

    Supplied normals add three input features to the official xyz-only first
    SA. ``output_width`` changes only the final linear for reduced diagnostic
    autoencoders; the formal/default latent width remains the official 256.
    """

    def __init__(self, output_width: int = 256):
        super().__init__()
        if output_width < 1:
            raise ValueError("point latent width must be positive")
        self.stages = nn.ModuleList((
            SetAbstraction(512, 0.1, 64, 3, (32, 32, 64)),
            SetAbstraction(256, 0.2, 64, 64, (64, 64, 128)),
            SetAbstraction(128, 0.4, 64, 128, (128, 128, 256)),
        ))
        self.global_stage = GlobalSetAbstraction()
        # pc2cad.py passes True positionally: negative_slope=True (1), not
        # inplace=True. Preserve the actual upstream PyTorch computation.
        self.fc_layer = nn.Sequential(
            nn.Linear(1024, 512), nn.LeakyReLU(negative_slope=1.0),
            nn.Linear(512, 256), nn.LeakyReLU(negative_slope=1.0),
            nn.Linear(256, output_width), nn.Tanh(),
        )

    def forward(self, points: Tensor) -> Tensor:
        if points.ndim != 3 or points.shape[-1] not in (3, 6) or points.shape[1] < 1:
            raise ValueError("points must have shape [B, N>0, 3|6]")
        if not torch.isfinite(points).all():
            raise ValueError("points contain nonfinite coordinates or normals")
        xyz = points[..., :3]
        features = points[..., 3:] if points.shape[-1] == 6 else estimate_normals(xyz)
        for stage in self.stages:
            xyz, features = stage(xyz, features)
        return self.fc_layer(self.global_stage(xyz, features))

    def global_embedding(self, points: Tensor) -> Tensor:
        return self(points)
