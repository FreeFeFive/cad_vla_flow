"""FreeCAD-side worker for sampling STEP surfaces with provenance.

The normal training environment does not need to import FreeCAD.  The launcher
creates JSON payloads and invokes this module through ``freecadcmd``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import traceback
from typing import Any

import numpy as np


SURFACE_TYPES = [
    "Plane",
    "Cylinder",
    "Cone",
    "Sphere",
    "Torus",
    "BSpline",
    "Bezier",
    "SurfaceOfRevolution",
    "Other",
]


def _import_freecad() -> tuple[Any, Any]:
    import FreeCAD as App  # type: ignore[import-not-found]
    import Part  # type: ignore[import-not-found]

    return App, Part


def _xyz(value: Any) -> np.ndarray:
    return np.asarray([
        float(getattr(value, "x", getattr(value, "X", 0.0))),
        float(getattr(value, "y", getattr(value, "Y", 0.0))),
        float(getattr(value, "z", getattr(value, "Z", 0.0))),
    ], dtype=np.float64)


def _surface_name(face: Any) -> str:
    surface = getattr(face, "Surface", None)
    name = str(getattr(surface, "TypeId", surface.__class__.__name__ if surface is not None else "Other"))
    lowered = name.lower()
    for candidate in SURFACE_TYPES[:-1]:
        if candidate.lower() in lowered:
            return candidate
    return "Other"


def _surface_id(face: Any) -> int:
    return SURFACE_TYPES.index(_surface_name(face))


def _face_reference_normal(face: Any) -> np.ndarray:
    try:
        umin, umax, vmin, vmax = face.ParameterRange
        normal = _xyz(face.normalAt(0.5 * (umin + umax), 0.5 * (vmin + vmax)))
        norm = float(np.linalg.norm(normal))
        if norm > 1.0e-12:
            return normal / norm
    except Exception:
        pass
    return np.zeros(3, dtype=np.float64)

#三角网格处理
def _triangles_for_face(face: Any, deflection: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices_raw, facets_raw = face.tessellate(max(float(deflection), 1.0e-6))
    vertices = np.asarray([_xyz(vertex) for vertex in vertices_raw], dtype=np.float64)
    facets = np.asarray(facets_raw, dtype=np.int64)
    if facets.ndim != 2 or facets.shape[1] != 3 or vertices.shape[0] == 0:
        return (
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    triangles = vertices[facets]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = np.isfinite(double_area) & (double_area > 1.0e-14)
    triangles = triangles[valid]
    double_area = double_area[valid]
    if triangles.shape[0] == 0:
        return (
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    normals = cross[valid] / double_area[:, None]
    reference = _face_reference_normal(face)
    if float(np.linalg.norm(reference)) > 0.0:
        flip = (normals @ reference) < 0
        normals[flip] *= -1.0
    return triangles, 0.5 * double_area, normals


def _allocate_counts(
    face_areas: np.ndarray,
    num_points: int,
    min_points_per_face: int,
) -> np.ndarray:
    count = face_areas.shape[0]
    if count == 0:
        return np.empty(0, dtype=np.int64)
    budget = max(int(num_points), count)
    minimum = min(max(int(min_points_per_face), 1), max(1, budget // count))
    allocation = np.full(count, minimum, dtype=np.int64)
    remaining = budget - int(allocation.sum())
    if remaining > 0:
        weights = face_areas / max(float(face_areas.sum()), 1.0e-12)
        raw = weights * remaining
        extra = np.floor(raw).astype(np.int64)
        allocation += extra
        remainder = remaining - int(extra.sum())
        if remainder > 0:
            order = np.argsort(-(raw - extra))
            allocation[order[:remainder]] += 1
    elif allocation.sum() > budget:
        allocation[:] = 1
        remaining = budget - count
        if remaining > 0:
            order = np.argsort(-face_areas)
            for index in range(remaining):
                allocation[order[index % count]] += 1
    return allocation


def _sample_face(
    triangles: np.ndarray,
    triangle_areas: np.ndarray,
    triangle_normals: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = triangle_areas / max(float(triangle_areas.sum()), 1.0e-12)
    chosen = rng.choice(triangles.shape[0], size=int(count), replace=True, p=probabilities)
    selected = triangles[chosen]
    u = rng.random(int(count))
    v = rng.random(int(count))
    reflected = (u + v) > 1.0
    u[reflected] = 1.0 - u[reflected]
    v[reflected] = 1.0 - v[reflected]
    points = (
        selected[:, 0]
        + u[:, None] * (selected[:, 1] - selected[:, 0])
        + v[:, None] * (selected[:, 2] - selected[:, 0])
    )
    return points, triangle_normals[chosen]


def read_step_shape(path: Path) -> Any:
    _, Part = _import_freecad()
    shape = Part.Shape()
    shape.read(path.as_posix())
    if bool(getattr(shape, "isNull", lambda: False)()):
        raise ValueError(f"STEP shape is null: {path}")
    return shape


def sample_step_surface(
    step_path: Path,
    *,
    num_points: int,
    deflection: float,
    min_points_per_face: int,
    seed: int,
) -> dict[str, np.ndarray]:
    shape = read_step_shape(step_path)
    #将现有的面列表转换为列表，如果没有面则抛出异常
    faces = list(getattr(shape, "Faces", []))
    if not faces:
        raise ValueError(f"STEP shape has no faces: {step_path}")


    #这是将每个面进行三角剖分的过程，得到每个面的三角形、面积和法向量
    #这里的逻辑就是，将step文件处理成python可处理的文件，然后对每个面进行三角刨分后，对每个三角进行点云采样，最后将所有面的点云采样结果进行合并，得到整个step文件的点云采样结果；
    tessellated: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    #对应原来的freecad face对象
    valid_faces: list[Any] = []
    #面的总面积
    areas: list[float] = []
    for face in faces:
        triangles, triangle_areas, triangle_normals = _triangles_for_face(face, deflection)
        if triangles.shape[0] == 0:
            continue
        tessellated.append((triangles, triangle_areas, triangle_normals))
        valid_faces.append(face)
        areas.append(max(float(getattr(face, "Area", triangle_areas.sum())), 1.0e-12))
    if not valid_faces:
        raise ValueError(f"STEP tessellation yielded no valid faces: {step_path}")

    face_areas = np.asarray(areas, dtype=np.float64)
    allocations = _allocate_counts(face_areas, int(num_points), int(min_points_per_face))
    rng = np.random.default_rng(int(seed))
    point_blocks: list[np.ndarray] = []
    normal_blocks: list[np.ndarray] = []
    face_id_blocks: list[np.ndarray] = []
    surface_id_blocks: list[np.ndarray] = []
    face_centers: list[np.ndarray] = []
    face_normals: list[np.ndarray] = []
    face_surface_ids: list[int] = []
    for face_id, (face, allocation, mesh) in enumerate(zip(valid_faces, allocations, tessellated)):
        triangles, triangle_areas, triangle_normals = mesh
        points, normals = _sample_face(
            triangles,
            triangle_areas,
            triangle_normals,
            int(allocation),
            rng,
        )
        surface_id = _surface_id(face)
        point_blocks.append(points)
        normal_blocks.append(normals)
        face_id_blocks.append(np.full(points.shape[0], face_id, dtype=np.int32))
        surface_id_blocks.append(np.full(points.shape[0], surface_id, dtype=np.int16))
        try:
            face_centers.append(_xyz(face.CenterOfMass))
        except Exception:
            face_centers.append(points.mean(axis=0))
        face_normals.append(_face_reference_normal(face))
        face_surface_ids.append(surface_id)

    points = np.concatenate(point_blocks, axis=0)
    normals = np.concatenate(normal_blocks, axis=0)
    face_ids = np.concatenate(face_id_blocks, axis=0)
    surface_type_ids = np.concatenate(surface_id_blocks, axis=0)
    permutation = rng.permutation(points.shape[0])
    return {
        "points": points[permutation].astype(np.float32),
        "normals": normals[permutation].astype(np.float32),
        "face_ids": face_ids[permutation],
        "surface_type_ids": surface_type_ids[permutation],
        "face_areas": face_areas.astype(np.float32),
        "face_centers": np.asarray(face_centers, dtype=np.float32),
        "face_normals": np.asarray(face_normals, dtype=np.float32),
        "face_surface_type_ids": np.asarray(face_surface_ids, dtype=np.int16),
        "bbox_min": points.min(axis=0).astype(np.float32),
        "bbox_max": points.max(axis=0).astype(np.float32),
    }


def _save_asset(path: Path, payload: dict[str, np.ndarray], *, sample_id: str, step_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            **payload,
            schema=np.asarray("cad_vla.surface_points.v1"),
            sample_id=np.asarray(sample_id),
            step_path=np.asarray(step_path.as_posix()),
            surface_type_names=np.asarray(SURFACE_TYPES),
        )
    temporary.replace(path)


def run_payload(payload_path: str | Path) -> int:
    payload_path = Path(payload_path)
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    summary_path = Path(payload["summary_path"])
    results = []
    for job in payload.get("jobs") or []:
        output_path = Path(job["output_path"])
        if output_path.exists() and not bool(payload.get("overwrite")):
            results.append({"sample_id": job["sample_id"], "status": "skipped"})
            continue
        try:
            sampled = sample_step_surface(
                Path(job["step_path"]),
                num_points=int(payload["num_points"]),
                deflection=float(payload["deflection"]),
                min_points_per_face=int(payload["min_points_per_face"]),
                seed=int(job["seed"]),
            )
            _save_asset(
                output_path,
                sampled,
                sample_id=str(job["sample_id"]),
                step_path=Path(job["step_path"]),
            )
            results.append({
                "sample_id": job["sample_id"],
                "status": "ok",
                "points": int(sampled["points"].shape[0]),
                "faces": int(sampled["face_areas"].shape[0]),
            })
        except Exception as exc:
            results.append({
                "sample_id": job.get("sample_id"),
                "status": "failed",
                "error": f"{type(exc).__name__}:{exc}",
                "traceback": traceback.format_exc()[-4000:],
            })
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({
        "payload": payload_path.as_posix(),
        "results": results,
        "ok": sum(item["status"] == "ok" for item in results),
        "skipped": sum(item["status"] == "skipped" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if any(item["status"] == "failed" for item in results) else 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("payload", type=Path)
    arguments = parser.parse_args()
    raise SystemExit(run_payload(arguments.payload))
