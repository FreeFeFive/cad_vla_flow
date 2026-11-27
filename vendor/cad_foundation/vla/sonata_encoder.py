"""Sonata point encoder adapter for CAD surface point clouds.

Production mode uses Meta's official Sonata/PointTransformerV3 package and
local checkpoint.  A small native backend is provided only for CPU tests and
debugging; production configs explicitly require ``backend: sonata``.
"""

from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _expanded_path(value: str | Path) -> Path:
    return Path(os.path.expanduser(os.path.expandvars(str(value)))).resolve()


class TinyPointEncoder(nn.Module):
    """Dependency-free point encoder used by unit tests and tiny smoke runs."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(6, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(
        self,
        points: torch.Tensor,
        normals: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        output = self.network(torch.cat([points, normals], dim=-1))
        return output * mask.unsqueeze(-1).to(output.dtype)


class SonataPointEncoder(nn.Module):
    """Map surface XYZ/normal samples to full-resolution Sonata features."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.backend = str(cfg.get("backend", "sonata")).lower()
        self.output_dim = int(cfg.get("output_dim", 1088))
        self.grid_size = float(cfg.get("grid_size", 0.02))
        self.concat_unpool_steps = int(cfg.get("concat_unpool_steps", 2))
        self.freeze_backbone = bool(cfg.get("freeze", True))
        self.require_checkpoint = bool(cfg.get("require_checkpoint", self.backend == "sonata"))
        self.force_fp32 = bool(cfg.get("force_fp32", self.backend == "sonata"))

        if self.backend == "tiny":
            self.backbone = backbone or TinyPointEncoder(self.output_dim)
            return
        if self.backend != "sonata":
            raise ValueError(f"Unsupported point backbone: {self.backend}")
        self.backbone = backbone or self._load_official_sonata(cfg)
        if self.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)
        self._unfreeze_last_stages(int(cfg.get("train_last_stages", 0)))

    @property
    def requires_fsdp_fp32_isolation(self) -> bool:
        """Whether FSDP must leave this sparse-convolution module in FP32."""

        return (
            self.backend == "sonata"
            and self.force_fp32
            and not any(parameter.requires_grad for parameter in self.backbone.parameters())
        )

    def prepare_for_execution(self, device: torch.device) -> None:
        """Place frozen Sonata on its execution device without changing to BF16."""

        self.backbone.to(device=device)
        if self.force_fp32:
            self.backbone.float()

    def _assert_fp32_backbone(self) -> None:
        if not self.force_fp32:
            return
        dtypes = {
            parameter.dtype
            for parameter in self.backbone.parameters()
            if parameter.is_floating_point()
        }
        if dtypes and dtypes != {torch.float32}:
            raise RuntimeError(
                "Official Sonata/spconv must execute with FP32 parameters, "
                f"but found {sorted(str(dtype) for dtype in dtypes)}. "
                "Keep frozen Sonata outside FSDP mixed-precision casting."
            )

    def _load_official_sonata(self, cfg: dict[str, Any]) -> nn.Module:
        try:
            import sonata
        except ImportError as exc:  # pragma: no cover - server dependency
            raise RuntimeError(
                "The official Sonata package is not importable. Install the "
                "facebookresearch/sonata package in the training environment "
                "or add its repository root to PYTHONPATH."
            ) from exc

        model_path = _expanded_path(str(cfg.get("model_path", "")))
        if self.require_checkpoint and not model_path.exists():
            raise FileNotFoundError(f"Sonata model path does not exist: {model_path}")
        custom_config = {
            "enable_flash": bool(cfg.get("enable_flash", False)),
            "shuffle_orders": bool(cfg.get("shuffle_orders", False)),
            "traceable": True,
            "enc_mode": True,
        }
        patch_size = int(cfg.get("patch_size", 1024))
        custom_config["enc_patch_size"] = [patch_size for _ in range(5)]

        if model_path.is_file():
            return sonata.model.load(
                model_path.as_posix(),
                custom_config=custom_config,
            )
        checkpoint_name = str(cfg.get("checkpoint_name", "sonata.pth"))
        checkpoint = model_path / checkpoint_name
        if checkpoint.exists():
            return sonata.model.load(
                checkpoint.as_posix(),
                custom_config=custom_config,
            )
        safetensors = model_path / "model.safetensors"
        config = model_path / "config.json"
        if safetensors.exists() and config.exists():
            from sonata.model import PointTransformerV3

            return PointTransformerV3.from_pretrained(
                model_path.as_posix(),
                **custom_config,
            )
        raise FileNotFoundError(
            f"No Sonata checkpoint found in {model_path}; expected "
            f"{checkpoint_name} or model.safetensors + config.json"
        )

    def _unfreeze_last_stages(self, count: int) -> None:
        if count <= 0:
            return
        encoder = getattr(self.backbone, "enc", None)
        children = list(encoder.children()) if encoder is not None else []
        if not children:
            raise RuntimeError("Unable to locate Sonata encoder stages for fine-tuning")
        for stage in children[-min(count, len(children)) :]:
            for parameter in stage.parameters():
                parameter.requires_grad_(True)

    @staticmethod
    def _batch_offsets(batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        counts = torch.bincount(batch, minlength=batch_size)
        return torch.cumsum(counts, dim=0).to(torch.long)

    def _voxelize(
        self,
        points: torch.Tensor,
        normals: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        batch_size, point_count, _ = points.shape
        unique_coords: list[torch.Tensor] = []
        unique_normals: list[torch.Tensor] = []
        unique_grids: list[torch.Tensor] = []
        unique_batches: list[torch.Tensor] = []
        original_to_unique = torch.zeros(
            (batch_size, point_count),
            dtype=torch.long,
            device=points.device,
        )
        unique_offset = 0
        for batch_index in range(batch_size):
            valid = mask[batch_index].bool()
            coord = points[batch_index, valid].float()
            normal = normals[batch_index, valid].float()
            if coord.shape[0] == 0:
                coord = points.new_zeros((1, 3), dtype=torch.float32)
                normal = normals.new_zeros((1, 3), dtype=torch.float32)
            minimum = coord.min(dim=0).values
            grid = torch.floor((coord - minimum) / max(self.grid_size, 1.0e-6)).to(torch.int32)
            unique_grid, inverse = torch.unique(
                grid,
                sorted=True,
                return_inverse=True,
                dim=0,
            )
            count = torch.bincount(inverse, minlength=unique_grid.shape[0]).to(coord.dtype)
            reduced_coord = coord.new_zeros((unique_grid.shape[0], 3))
            reduced_normal = normal.new_zeros((unique_grid.shape[0], 3))
            reduced_coord.index_add_(0, inverse, coord)
            reduced_normal.index_add_(0, inverse, normal)
            reduced_coord = reduced_coord / count.unsqueeze(-1).clamp_min(1.0)
            reduced_normal = reduced_normal / count.unsqueeze(-1).clamp_min(1.0)
            reduced_normal = torch.nn.functional.normalize(reduced_normal, dim=-1, eps=1.0e-6)

            unique_coords.append(reduced_coord)
            unique_normals.append(reduced_normal)
            unique_grids.append(unique_grid)
            unique_batches.append(
                torch.full(
                    (unique_grid.shape[0],),
                    batch_index,
                    dtype=torch.long,
                    device=points.device,
                )
            )
            valid_positions = torch.nonzero(valid, as_tuple=False).flatten()
            original_to_unique[batch_index, valid_positions] = inverse + unique_offset
            unique_offset += unique_grid.shape[0]

        coord = torch.cat(unique_coords, dim=0)
        normal = torch.cat(unique_normals, dim=0)
        grid_coord = torch.cat(unique_grids, dim=0)
        batch = torch.cat(unique_batches, dim=0)
        color = torch.zeros_like(coord)
        data = {
            "coord": coord,
            "grid_coord": grid_coord,
            "batch": batch,
            "offset": self._batch_offsets(batch, batch_size),
            "color": color,
            "normal": normal,
            "feat": torch.cat([coord, color, normal], dim=-1),
        }
        return data, original_to_unique

    def _restore_full_resolution(self, point: Any) -> torch.Tensor:
        unpool_step = 0
        while "pooling_parent" in point.keys():
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            mapped = point.feat[inverse]
            if unpool_step < self.concat_unpool_steps:
                parent.feat = torch.cat([parent.feat, mapped], dim=-1)
            else:
                parent.feat = mapped
            point = parent
            unpool_step += 1
        features = point.feat
        if features.shape[-1] != self.output_dim:
            raise RuntimeError(
                "Sonata output dimension mismatch: "
                f"configured={self.output_dim}, actual={features.shape[-1]}. "
                "Check concat_unpool_steps and the checkpoint config."
            )
        return features

    def forward(
        self,
        points: torch.Tensor,
        normals: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.backend == "tiny":
            return self.backbone(points, normals, mask)

        self._assert_fp32_backbone()
        autocast = (
            torch.autocast(device_type=points.device.type, enabled=False)
            if points.device.type in {"cpu", "cuda"}
            else nullcontext()
        )
        with autocast:
            data, original_to_unique = self._voxelize(
                points.float(),
                normals.float(),
                mask,
            )
            encoded = self.backbone(data)
            unique_features = self._restore_full_resolution(encoded)
            batch_size, point_count = mask.shape
            gathered = unique_features[original_to_unique.reshape(-1)].reshape(
                batch_size,
                point_count,
                self.output_dim,
            )
            return gathered * mask.unsqueeze(-1).to(gathered.dtype)
