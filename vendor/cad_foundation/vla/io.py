"""I/O helpers shared by CAD-VLA dataset adapters and training."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable

import numpy as np


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def resolve_path(value: str | Path | None, roots: Iterable[Path] = ()) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    raw = Path(value)
    candidates = [raw] if raw.is_absolute() else []
    for root in roots:
        candidates.append(root / raw)
    if not raw.is_absolute():
        candidates.append(Path.cwd() / raw)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0] if candidates else raw


def _first_point_array(payload: Any) -> np.ndarray:
    if isinstance(payload, np.ndarray):
        array = payload
    elif isinstance(payload, dict):
        for key in ("points", "xyz", "point_cloud", "vertices", "positions"):
            value = payload.get(key)
            if value is not None:
                array = np.asarray(value)
                break
        else:
            arrays = [np.asarray(value) for value in payload.values() if isinstance(value, (list, tuple, np.ndarray))]
            if not arrays:
                raise ValueError("Point payload contains no array-like values")
            array = next((value for value in arrays if value.ndim == 2 and value.shape[-1] >= 3), arrays[0])
    else:
        array = np.asarray(payload)
    if array.ndim != 2 or array.shape[-1] < 3:
        raise ValueError(f"Expected point array [N,>=3], got {array.shape}")
    return np.asarray(array[:, :3], dtype=np.float32)


def read_obj_vertices(path: Path) -> np.ndarray:
    points: list[tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("v "):
                continue
            parts = line.split()
            if len(parts) >= 4:
                try:
                    points.append((float(parts[1]), float(parts[2]), float(parts[3])))
                except ValueError:
                    continue
    if not points:
        raise ValueError(f"OBJ has no vertices: {path}")
    return np.asarray(points, dtype=np.float32)


def load_point_cloud(path: Path | None) -> np.ndarray:
    if path is None:
        return np.empty((0, 3), dtype=np.float32)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            mapping = {key: payload[key] for key in payload.files}
        points = _first_point_array(mapping)
    elif suffix == ".npy":
        points = _first_point_array(np.load(path, allow_pickle=False))
    elif suffix in {".json", ".jsonl"}:
        points = _first_point_array(json.loads(path.read_text(encoding="utf-8")))
    elif suffix == ".obj":
        points = read_obj_vertices(path)
    elif suffix == ".ply":
        points = read_ascii_ply(path)
    else:
        raise ValueError(f"Unsupported point-cloud format: {path}")
    if not np.isfinite(points).all():
        bad = int((~np.isfinite(points)).sum())
        raise ValueError(f"Point cloud contains {bad} non-finite values: {path}")
    return points.astype(np.float32, copy=False)


def read_ascii_ply(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        header = []
        vertex_count = None
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
            header.append(line)
            if line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
            if line.strip() == "end_header":
                break
        if vertex_count is None:
            raise ValueError(f"PLY is missing vertex count: {path}")
        points = []
        for _ in range(vertex_count):
            parts = handle.readline().split()
            if len(parts) >= 3:
                points.append((float(parts[0]), float(parts[1]), float(parts[2])))
    return np.asarray(points, dtype=np.float32)


def point_bbox(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if points.shape[0] == 0:
        return np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)
    return points.min(axis=0), points.max(axis=0)


def joint_goal_normalize(current: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    reference = goal if goal.shape[0] else current
    low, high = point_bbox(reference)
    center = 0.5 * (low + high)
    scale = float(max(float((high - low).max()), 1.0e-6))
    current_norm = (current - center[None, :]) / scale if current.shape[0] else current
    goal_norm = (goal - center[None, :]) / scale if goal.shape[0] else goal
    return current_norm.astype(np.float32), goal_norm.astype(np.float32), {
        "center": center.tolist(),
        "scale": scale,
        "bbox_min": low.tolist(),
        "bbox_max": high.tolist(),
    }


def deterministic_sample(points: np.ndarray, num_points: int, seed_text: str) -> tuple[np.ndarray, np.ndarray]:
    num_points = int(num_points)
    if num_points <= 0:
        raise ValueError("num_points must be positive")
    if points.shape[0] == 0:
        return np.zeros((num_points, 3), dtype=np.float32), np.zeros((num_points,), dtype=np.bool_)
    digest = hashlib.sha1(seed_text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)
    if points.shape[0] >= num_points:
        indices = rng.choice(points.shape[0], size=num_points, replace=False)
        sampled = points[indices]
        mask = np.ones(num_points, dtype=np.bool_)
    else:
        extra = rng.choice(points.shape[0], size=num_points - points.shape[0], replace=True)
        sampled = np.concatenate([points, points[extra]], axis=0)
        mask = np.ones(num_points, dtype=np.bool_)
    return sampled.astype(np.float32), mask


def materialize_points_npz(source: Path, destination: Path, *, num_points: int = 4096) -> Path:
    points = load_point_cloud(source)
    sampled, _ = deterministic_sample(points, num_points, source.as_posix())
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, points=sampled)
    return destination


def stable_text_ids(text: str, *, buckets: int, max_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Whitespace/punctuation tokenizer with stable hashing, no external model."""

    import re
    import torch

    pieces = re.findall(r"[\w.+:/=-]+|[^\s]", str(text).lower(), flags=re.UNICODE)
    ids: list[int] = []
    for piece in pieces[:max_tokens]:
        digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=8).digest()
        ids.append(1 + int.from_bytes(digest, "little") % max(1, buckets - 1))
    if not ids:
        ids = [0]
    mask = [True] * len(ids)
    while len(ids) < max_tokens:
        ids.append(0)
        mask.append(False)
    return torch.tensor(ids[:max_tokens], dtype=torch.long), torch.tensor(mask[:max_tokens], dtype=torch.bool)


def flatten_numeric_values(value: Any, prefix: str = "") -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(flatten_numeric_values(child, child_prefix))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            rows.extend(flatten_numeric_values(child, f"{prefix}[{index}]"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric):
            rows.append((prefix, numeric))
    return rows
