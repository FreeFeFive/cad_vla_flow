"""Datasets for latent CAD trajectory diffusion."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def local_data_roots(project_root: Path) -> list[Path]:
    roots: list[Path] = []
    env_root = os.environ.get("CAD_FOUNDATION_LOCAL_DATA_ROOT")
    if env_root:
        roots.append(Path(env_root).expanduser())
    roots.extend([project_root / "data", Path.cwd() / "data"])
    return _dedupe_paths([root.resolve() if root.exists() else root for root in roots])


def local_data_path_candidates(path_value: str | Path, project_root: Path) -> list[Path]:
    normalized = str(path_value).replace("\\", "/")
    prefixes = ("/data1/LFM_data/", "data1/LFM_data/")
    rel_parts: list[str] | None = None
    for prefix in prefixes:
        if normalized.startswith(prefix):
            rel_parts = [part for part in normalized[len(prefix) :].split("/") if part]
            break
    if not rel_parts:
        return []

    filename = rel_parts[-1]
    source_dir = rel_parts[0] if rel_parts else ""
    rel_path = Path(*rel_parts)
    candidates: list[Path] = []
    for root in local_data_roots(project_root):
        candidates.append(root / rel_path)
        if source_dir == "cad_foundation_state_latents":
            candidates.extend([root / "latents" / filename, root / filename])
        elif source_dir == "cad_foundation_manifests":
            candidates.extend([root / "manifests" / filename, root / filename])
        elif source_dir == "cad_foundation_point_clouds":
            candidates.extend([root / "point_clouds" / filename, root / filename])
        elif source_dir == "cad_foundation_runs":
            tail = Path(*rel_parts[1:]) if len(rel_parts) > 1 else Path()
            candidates.extend([project_root / "runs_local" / tail, root / "runs" / tail])
        else:
            candidates.append(root / filename)
    return _dedupe_paths(candidates)


def resolve_path(path_value: str | Path, project_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute() and not os.environ.get("CAD_FOUNDATION_LOCAL_DATA_ROOT"):
        return path
    for candidate in local_data_path_candidates(path_value, project_root):
        if candidate.exists():
            return candidate
    if path.is_absolute():
        return path
    return project_root / path


class Fusion360TrajectoryDataset(Dataset):
    """Read R_t, R_next, and goal point-latent conditions from a transition manifest."""

    def __init__(self, manifest_path: Path, project_root: Path) -> None:
        self.manifest_path = manifest_path
        self.project_root = project_root
        self.rows: list[dict[str, Any]] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))
        if not self.rows:
            raise ValueError(f"Manifest is empty: {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _load_tokens(self, path_value: str) -> torch.Tensor:
        path = resolve_path(path_value, self.project_root)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        tokens = payload["tokens"].float()
        if tokens.ndim != 2:
            raise ValueError(f"Expected [num_tokens, dim] latent tokens at {path}, got {tuple(tokens.shape)}")
        return tokens

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "transition_id": row["transition_id"],
            "design_id": row["design_id"],
            "state_t_sample_id": row["state_t_sample_id"],
            "state_next_sample_id": row["state_next_sample_id"],
            "goal_sample_id": row["goal_sample_id"],
            "condition_text": row["condition_text"],
            "operation": row.get("operation"),
            "r_t": self._load_tokens(row["r_t_path"]),
            "r_next": self._load_tokens(row["r_next_path"]),
            "r_goal": self._load_tokens(row["r_goal_path"]),
        }


def trajectory_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "transition_id": [item["transition_id"] for item in batch],
        "design_id": [item["design_id"] for item in batch],
        "state_t_sample_id": [item["state_t_sample_id"] for item in batch],
        "state_next_sample_id": [item["state_next_sample_id"] for item in batch],
        "goal_sample_id": [item["goal_sample_id"] for item in batch],
        "condition_text": [item["condition_text"] for item in batch],
        "operation": [item["operation"] for item in batch],
        "r_t": torch.stack([item["r_t"] for item in batch], dim=0),
        "r_next": torch.stack([item["r_next"] for item in batch], dim=0),
        "r_goal": torch.stack([item["r_goal"] for item in batch], dim=0),
    }
