"""Point-cloud datasets for CAD geometry state tokenization."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from cad_foundation.data.multimodal_dataset import resolve_relative_path


class Fusion360PointStateDataset(Dataset):
    """Read one point-cloud CAD state per manifest row."""

    def __init__(
        self,
        manifest_path: Path,
        workspace_root: Path,
        point_cloud_dir: Path,
        num_points: int = 2048,
        strict: bool = True,
    ) -> None:
        self.manifest_path = manifest_path
        self.workspace_root = workspace_root
        self.point_cloud_dir = point_cloud_dir
        self.num_points = num_points
        self.strict = strict

        self.rows: list[dict[str, Any]] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))

        if not self.rows:
            raise ValueError(f"Manifest is empty: {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _point_path(self, row: dict[str, Any]) -> Path:
        explicit = resolve_relative_path(row.get("point_path"), self.workspace_root)
        if explicit is not None:
            return explicit
        return self.point_cloud_dir / f"{row['sample_id']}.points.json"

    def _load_points(self, point_path: Path) -> torch.Tensor:
        with point_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        points = torch.tensor(payload["points"], dtype=torch.float32)
        if points.ndim != 2 or points.shape[-1] != 3:
            raise ValueError(f"Invalid point cloud shape {tuple(points.shape)} at {point_path}")

        count = points.shape[0]
        if count == 0:
            raise ValueError(f"Empty point cloud: {point_path}")
        if count == self.num_points:
            return points
        if count > self.num_points:
            indices = torch.randperm(count)[: self.num_points]
            return points[indices]

        extra_indices = torch.randint(0, count, (self.num_points - count,))
        return torch.cat([points, points[extra_indices]], dim=0)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        point_path = self._point_path(row)
        if self.strict and not point_path.exists():
            raise FileNotFoundError(point_path)

        return {
            "sample_id": row["sample_id"],
            "design_id": row["design_id"],
            "timeline": row.get("timeline"),
            "entity_type": row.get("entity_type"),
            "operation": row.get("operation"),
            "points": self._load_points(point_path),
        }


def state_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "design_id": [item["design_id"] for item in batch],
        "timeline": [item["timeline"] for item in batch],
        "entity_type": [item["entity_type"] for item in batch],
        "operation": [item["operation"] for item in batch],
        "points": torch.stack([item["points"] for item in batch], dim=0),
    }


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed + worker_id)
