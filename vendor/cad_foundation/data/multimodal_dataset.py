"""Dataset utilities for text-image-point CAD state alignment."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset


def resolve_relative_path(path_value: str | None, workspace_root: Path) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    return workspace_root / path


class Fusion360MultimodalDataset(Dataset):
    """Read CAD state samples from the Fusion360 JSONL manifest.

    The manifest currently stores `point_path` as null, so the point cloud path
    is inferred from `{sample_id}.points.json` inside `point_cloud_dir`.
    """

    def __init__(
        self,
        manifest_path: Path,
        workspace_root: Path,
        point_cloud_dir: Path,
        num_points: int = 2048,
        operation_to_id: dict[str, int] | None = None,
        strict: bool = True,
    ) -> None:
        self.manifest_path = manifest_path
        self.workspace_root = workspace_root
        self.point_cloud_dir = point_cloud_dir
        self.num_points = num_points
        self.operation_to_id = operation_to_id or {}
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

    def _image_path(self, row: dict[str, Any]) -> Path:
        image_path = resolve_relative_path(row.get("image_path"), self.workspace_root)
        if image_path is None:
            raise ValueError(f"Missing image_path for sample {row.get('sample_id')}")
        if image_path.exists():
            return image_path

        # Fallback for manifests created with a different workspace root.
        candidate = self.workspace_root / "reconstruction" / Path(row["image_path"]).name
        if candidate.exists():
            return candidate
        return image_path

    def _load_points(self, point_path: Path) -> torch.Tensor:
        with point_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        points = torch.tensor(payload["points"], dtype=torch.float32)
        if points.ndim != 2 or points.shape[-1] != 3:
            raise ValueError(f"Invalid point cloud shape {tuple(points.shape)} at {point_path}")

        count = points.shape[0]
        if count == self.num_points:
            return points
        if count > self.num_points:
            indices = torch.randperm(count)[: self.num_points]
            return points[indices]
        if count == 0:
            raise ValueError(f"Empty point cloud: {point_path}")

        extra_indices = torch.randint(0, count, (self.num_points - count,))
        return torch.cat([points, points[extra_indices]], dim=0)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image_path = self._image_path(row)
        point_path = self._point_path(row)

        if self.strict:
            if not image_path.exists():
                raise FileNotFoundError(image_path)
            if not point_path.exists():
                raise FileNotFoundError(point_path)

        image = Image.open(image_path).convert("RGB")
        operation = row.get("operation") or "unknown"

        return {
            "sample_id": row["sample_id"],
            "design_id": row["design_id"],
            "text": row["text"],
            "image": image,
            "points": self._load_points(point_path),
            "operation": operation,
            "operation_label": self.operation_to_id.get(operation, -100),
        }


def build_operation_vocab(manifest_path: Path) -> dict[str, int]:
    operations: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            operations.add(row.get("operation") or "unknown")
    return {name: idx for idx, name in enumerate(sorted(operations))}


def multimodal_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "design_id": [item["design_id"] for item in batch],
        "text": [item["text"] for item in batch],
        "image": [item["image"] for item in batch],
        "points": torch.stack([item["points"] for item in batch], dim=0),
        "operation": [item["operation"] for item in batch],
        "operation_label": torch.tensor([item["operation_label"] for item in batch], dtype=torch.long),
    }


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed + worker_id)
