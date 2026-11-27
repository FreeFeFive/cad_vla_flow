"""Sample simple normalized point clouds from OBJ vertex records.

This MVP script uses OBJ vertices directly. Later versions should sample mesh
surfaces proportional to triangle area and include normals.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_obj_vertices(path: Path) -> list[tuple[float, float, float]]:
    vertices: list[tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("v "):
                continue
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return vertices


def normalize(points: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    if not points:
        return points
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    cz = sum(p[2] for p in points) / len(points)
    centered = [(x - cx, y - cy, z - cz) for x, y, z in points]
    scale = max((x * x + y * y + z * z) ** 0.5 for x, y, z in centered) or 1.0
    return [(x / scale, y / scale, z / scale) for x, y, z in centered]


def sample(points: list[tuple[float, float, float]], num_points: int) -> list[tuple[float, float, float]]:
    if not points:
        return []
    if len(points) >= num_points:
        return random.sample(points, num_points)
    return points + [random.choice(points) for _ in range(num_points - len(points))]


def write_points_json(path: Path, points: list[tuple[float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"points": points}, f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("cad_foundation/data/point_clouds"))
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    count = 0
    with args.manifest.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            obj_path = args.workspace_root / row["obj_path"]
            vertices = read_obj_vertices(obj_path)
            points = sample(normalize(vertices), args.num_points)
            out_path = args.out_dir / f"{row['sample_id']}.points.json"
            write_points_json(out_path, points)
            count += 1
            if args.limit and count >= args.limit:
                break
    print(f"wrote_point_clouds={count}")


if __name__ == "__main__":
    main()

