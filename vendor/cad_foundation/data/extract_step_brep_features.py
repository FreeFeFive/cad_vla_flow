"""Extract lightweight BRep graph tensors from STEP files.

Run this on the server with a Python environment that can import FreeCAD and
Part. The output is one ``.pt`` file per CAD state sample. These graph files are
intended as target-side geometry inputs for future multimodal inverse-dynamics
mapper variants.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm


DEFAULT_STEP_KEYS = ["step_path", "state_t_step_path", "state_next_step_path", "goal_step_path"]
DEFAULT_ID_KEYS = ["sample_id", "state_t_sample_id", "state_next_sample_id", "goal_sample_id"]
CURVE_TYPE_LABELS = ["Line", "Circle", "Ellipse", "BSpline", "Bezier", "Parabola", "Hyperbola", "Other"]
SURFACE_TYPE_LABELS = [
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


@dataclass(frozen=True)
class ExtractionJob:
    sample_id: str
    step_path: str
    out_path: str
    overwrite: bool


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def reconstruction_tail(path: Path) -> Path | None:
    parts = list(path.parts)
    lowered = [part.lower() for part in parts]
    if "reconstruction" not in lowered:
        return None
    index = lowered.index("reconstruction")
    if index + 1 >= len(parts):
        return None
    return Path(*parts[index + 1 :])


def resolve_step_path(raw_value: str, *, workspace_root: Path, fusion_root: Path | None) -> Path:
    raw_path = Path(raw_value)
    candidates: list[Path] = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append(workspace_root / raw_path)
    if fusion_root is not None:
        tail = reconstruction_tail(raw_path)
        if tail is not None:
            candidates.append(fusion_root / "reconstruction" / tail)
        candidates.append(fusion_root / "reconstruction" / raw_path.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0]


def collect_jobs(
    manifests: list[Path],
    *,
    step_keys: list[str],
    id_keys: list[str],
    workspace_root: Path,
    fusion_root: Path | None,
    out_dir: Path,
    overwrite: bool,
    strict: bool,
) -> list[ExtractionJob]:
    if len(step_keys) != len(id_keys):
        raise ValueError("--step-keys and --id-keys must have the same length.")

    jobs_by_sample: dict[str, ExtractionJob] = {}
    missing: list[str] = []
    for manifest in manifests:
        for row in load_jsonl(manifest):
            for step_key, id_key in zip(step_keys, id_keys):
                raw_step = row.get(step_key)
                raw_sample = row.get(id_key)
                if not raw_step or not raw_sample:
                    continue
                sample_id = str(raw_sample)
                step_path = resolve_step_path(str(raw_step), workspace_root=workspace_root, fusion_root=fusion_root)
                if not step_path.exists():
                    missing.append(f"{sample_id}: {step_path}")
                    continue
                jobs_by_sample.setdefault(
                    sample_id,
                    ExtractionJob(
                        sample_id=sample_id,
                        step_path=step_path.as_posix(),
                        out_path=(out_dir / f"{sample_id}.pt").as_posix(),
                        overwrite=overwrite,
                    ),
                )

    if strict and missing:
        preview = "\n".join(missing[:20])
        raise FileNotFoundError(f"Missing STEP files ({len(missing)} total):\n{preview}")
    if missing:
        print(f"warning_missing_step_files={len(missing)}")
        for item in missing[:10]:
            print(f"missing_step={item}")

    return sorted(jobs_by_sample.values(), key=lambda job: job.sample_id)


def import_freecad_modules() -> tuple[Any, Any]:
    try:
        import FreeCAD as App  # type: ignore[import-not-found]
        import Part  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - depends on server FreeCAD.
        raise ImportError(
            "Could not import FreeCAD/Part. Run this script with FreeCAD's Python "
            "environment, or add the FreeCAD module path to PYTHONPATH."
        ) from exc
    return App, Part


def vector_xyz(value: Any) -> tuple[float, float, float]:
    return (
        float(getattr(value, "x", getattr(value, "X", 0.0))),
        float(getattr(value, "y", getattr(value, "Y", 0.0))),
        float(getattr(value, "z", getattr(value, "Z", 0.0))),
    )


def bound_box_tuple(bound_box: Any) -> tuple[float, float, float, float, float, float]:
    return (
        float(bound_box.XMin),
        float(bound_box.YMin),
        float(bound_box.ZMin),
        float(bound_box.XMax),
        float(bound_box.YMax),
        float(bound_box.ZMax),
    )


def one_hot_type(type_name: str, labels: list[str]) -> list[float]:
    type_name_lower = type_name.lower()
    values = [0.0 for _ in labels]
    for index, label in enumerate(labels[:-1]):
        if label.lower() in type_name_lower:
            values[index] = 1.0
            return values
    values[-1] = 1.0
    return values


def type_name(value: Any) -> str:
    if value is None:
        return "Other"
    type_id = getattr(value, "TypeId", None)
    if isinstance(type_id, str):
        return type_id
    return value.__class__.__name__


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def safe_center_of_mass(shape: Any) -> tuple[float, float, float]:
    try:
        return vector_xyz(shape.CenterOfMass)
    except Exception:
        bound_box = bound_box_tuple(shape.BoundBox)
        return (
            0.5 * (bound_box[0] + bound_box[3]),
            0.5 * (bound_box[1] + bound_box[4]),
            0.5 * (bound_box[2] + bound_box[5]),
        )


def normalize_point(
    point: tuple[float, float, float],
    *,
    center: tuple[float, float, float],
    scale: float,
) -> tuple[float, float, float]:
    return (
        (point[0] - center[0]) / scale,
        (point[1] - center[1]) / scale,
        (point[2] - center[2]) / scale,
    )


def normalize_size(size: tuple[float, float, float], *, scale: float) -> tuple[float, float, float]:
    return (size[0] / scale, size[1] / scale, size[2] / scale)


def bbox_features(bound_box: Any, *, center: tuple[float, float, float], scale: float) -> list[float]:
    xmin, ymin, zmin, xmax, ymax, zmax = bound_box_tuple(bound_box)
    raw_center = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax))
    raw_size = (xmax - xmin, ymax - ymin, zmax - zmin)
    return [*normalize_point(raw_center, center=center, scale=scale), *normalize_size(raw_size, scale=scale)]


def subshape_key(shape: Any) -> str:
    for modulo in (2_147_483_647, None):
        try:
            if modulo is None:
                return str(shape.hashCode())
            return str(shape.hashCode(modulo))
        except Exception:
            pass
    xmin, ymin, zmin, xmax, ymax, zmax = bound_box_tuple(shape.BoundBox)
    return (
        f"{type_name(getattr(shape, 'Curve', getattr(shape, 'Surface', None)))}:"
        f"{xmin:.7g},{ymin:.7g},{zmin:.7g},{xmax:.7g},{ymax:.7g},{zmax:.7g}"
    )


def vertex_key(vertex: Any) -> tuple[float, float, float]:
    point = vector_xyz(vertex.Point)
    return (round(point[0], 7), round(point[1], 7), round(point[2], 7))


def edge_feature(edge: Any, *, center: tuple[float, float, float], scale: float) -> list[float]:
    curve = getattr(edge, "Curve", None)
    centroid = safe_center_of_mass(edge)
    length = finite_float(getattr(edge, "Length", 0.0))
    return [
        *one_hot_type(type_name(curve), CURVE_TYPE_LABELS),
        math.log1p(max(0.0, length)) / 10.0,
        *normalize_point(centroid, center=center, scale=scale),
        *bbox_features(edge.BoundBox, center=center, scale=scale),
    ]


def face_normal(face: Any) -> tuple[float, float, float]:
    try:
        umin, umax, vmin, vmax = face.ParameterRange
        normal = face.normalAt(0.5 * (umin + umax), 0.5 * (vmin + vmax))
        return vector_xyz(normal)
    except Exception:
        return (0.0, 0.0, 0.0)


def face_feature(face: Any, *, center: tuple[float, float, float], scale: float) -> list[float]:
    surface = getattr(face, "Surface", None)
    centroid = safe_center_of_mass(face)
    area = finite_float(getattr(face, "Area", 0.0))
    return [
        *one_hot_type(type_name(surface), SURFACE_TYPE_LABELS),
        math.log1p(max(0.0, area)) / 10.0,
        *normalize_point(centroid, center=center, scale=scale),
        *face_normal(face),
        *bbox_features(face.BoundBox, center=center, scale=scale),
    ]


def tensor_2d(values: list[list[float]], feature_dim: int) -> torch.Tensor:
    if values:
        return torch.tensor(values, dtype=torch.float32)
    return torch.empty((0, feature_dim), dtype=torch.float32)


def read_step_shape(step_path: Path) -> Any:
    _, Part = import_freecad_modules()
    shape = Part.Shape()
    shape.read(step_path.as_posix())
    return shape


def build_brep_graph(sample_id: str, step_path: Path) -> dict[str, Any]:
    shape = read_step_shape(step_path)
    shape_bbox = bound_box_tuple(shape.BoundBox)
    bbox_center = (
        0.5 * (shape_bbox[0] + shape_bbox[3]),
        0.5 * (shape_bbox[1] + shape_bbox[4]),
        0.5 * (shape_bbox[2] + shape_bbox[5]),
    )
    bbox_size = (
        shape_bbox[3] - shape_bbox[0],
        shape_bbox[4] - shape_bbox[1],
        shape_bbox[5] - shape_bbox[2],
    )
    scale = max(max(bbox_size), 1.0e-6)

    solids = list(getattr(shape, "Solids", []))
    vertices = list(getattr(shape, "Vertexes", []))
    edges = list(getattr(shape, "Edges", []))
    faces = list(getattr(shape, "Faces", []))

    vertex_index_by_key = {vertex_key(vertex): index for index, vertex in enumerate(vertices)}
    edge_index_by_key = {subshape_key(edge): index for index, edge in enumerate(edges)}

    vertex_features = [
        list(normalize_point(vector_xyz(vertex.Point), center=bbox_center, scale=scale)) for vertex in vertices
    ]
    edge_features = [edge_feature(edge, center=bbox_center, scale=scale) for edge in edges]
    face_features = [face_feature(face, center=bbox_center, scale=scale) for face in faces]
    solid_features = []
    for solid in solids:
        box = bound_box_tuple(solid.BoundBox)
        center = vector_xyz(solid.CenterOfMass)
        size = (box[3] - box[0], box[4] - box[1], box[5] - box[2])
        solid_features.append([
            math.log1p(max(0.0, finite_float(getattr(solid, "Volume", 0.0)))) / 10.0,
            math.log1p(max(0.0, finite_float(getattr(solid, "Area", 0.0)))) / 10.0,
            math.log1p(float(len(getattr(solid, "Faces", [])))) / 10.0,
            math.log1p(float(len(getattr(solid, "Edges", [])))) / 10.0,
            *normalize_point(center, center=bbox_center, scale=scale),
            *normalize_size(size, scale=scale),
            float(bool(solid.isValid())),
        ])

    edge_vertex_pairs: list[tuple[int, int]] = []
    for edge_index, edge in enumerate(edges):
        for vertex in getattr(edge, "Vertexes", []):
            mapped = vertex_index_by_key.get(vertex_key(vertex))
            if mapped is not None:
                edge_vertex_pairs.append((edge_index, mapped))

    face_edge_pairs: list[tuple[int, int]] = []
    wire_edge_pairs: list[tuple[int, int]] = []
    wire_face_ids: list[int] = []
    wire_is_outer: list[bool] = []
    wire_index = 0
    for face_index, face in enumerate(faces):
        for edge in getattr(face, "Edges", []):
            mapped = edge_index_by_key.get(subshape_key(edge))
            if mapped is not None:
                face_edge_pairs.append((face_index, mapped))

        outer_wire_key = None
        try:
            outer_wire_key = subshape_key(face.OuterWire)
        except Exception:
            pass
        for local_wire_index, wire in enumerate(getattr(face, "Wires", [])):
            if outer_wire_key is not None:
                is_outer = subshape_key(wire) == outer_wire_key
            else:
                is_outer = local_wire_index == 0
            wire_face_ids.append(face_index)
            wire_is_outer.append(is_outer)
            for edge in getattr(wire, "Edges", []):
                mapped = edge_index_by_key.get(subshape_key(edge))
                if mapped is not None:
                    wire_edge_pairs.append((wire_index, mapped))
            wire_index += 1

    global_features = [
        math.log1p(max(0.0, finite_float(getattr(shape, "Volume", 0.0)))) / 10.0,
        math.log1p(max(0.0, finite_float(getattr(shape, "Area", 0.0)))) / 10.0,
        math.log1p(max(0.0, finite_float(getattr(shape, "Length", 0.0)))) / 10.0,
        math.log1p(float(len(vertices))) / 10.0,
        math.log1p(float(len(edges))) / 10.0,
        math.log1p(float(len(faces))) / 10.0,
        *normalize_point(bbox_center, center=(0.0, 0.0, 0.0), scale=max(scale, 1.0e-6)),
        *normalize_size(bbox_size, scale=scale),
    ]

    return {
        "schema": "cad_foundation.brep_graph.v1",
        "sample_id": sample_id,
        "step_path": step_path.as_posix(),
        "global_features": torch.tensor(global_features, dtype=torch.float32),
        "solid_features": tensor_2d(solid_features, 11),
        "vertex_features": tensor_2d(vertex_features, 3),
        "edge_features": tensor_2d(edge_features, len(CURVE_TYPE_LABELS) + 10),
        "face_features": tensor_2d(face_features, len(SURFACE_TYPE_LABELS) + 13),
        "edge_vertex_index": torch.tensor(edge_vertex_pairs, dtype=torch.long).t().contiguous()
        if edge_vertex_pairs
        else torch.empty((2, 0), dtype=torch.long),
        "face_edge_index": torch.tensor(face_edge_pairs, dtype=torch.long).t().contiguous()
        if face_edge_pairs
        else torch.empty((2, 0), dtype=torch.long),
        "wire_edge_index": torch.tensor(wire_edge_pairs, dtype=torch.long).t().contiguous()
        if wire_edge_pairs
        else torch.empty((2, 0), dtype=torch.long),
        "wire_face_index": torch.tensor(wire_face_ids, dtype=torch.long),
        "wire_is_outer": torch.tensor(wire_is_outer, dtype=torch.bool),
        "bbox_center": torch.tensor(bbox_center, dtype=torch.float32),
        "bbox_size": torch.tensor(bbox_size, dtype=torch.float32),
        "normalization_scale": torch.tensor(scale, dtype=torch.float32),
        "counts": {
            "solids": len(solids),
            "vertices": len(vertices),
            "edges": len(edges),
            "faces": len(faces),
            "wires": wire_index,
        },
    }


def extract_one(job: ExtractionJob) -> dict[str, Any]:
    out_path = Path(job.out_path)
    if out_path.exists() and not job.overwrite:
        return {"sample_id": job.sample_id, "status": "skipped", "out_path": job.out_path}

    graph = build_brep_graph(job.sample_id, Path(job.step_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(graph, tmp_path)
    tmp_path.replace(out_path)
    return {
        "sample_id": job.sample_id,
        "status": "ok",
        "out_path": job.out_path,
        "solids": graph["counts"]["solids"],
        "vertices": graph["counts"]["vertices"],
        "edges": graph["counts"]["edges"],
        "faces": graph["counts"]["faces"],
        "wires": graph["counts"]["wires"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--fusion-root", type=Path, default=None)
    parser.add_argument("--step-keys", nargs="+", default=DEFAULT_STEP_KEYS)
    parser.add_argument("--id-keys", nargs="+", default=DEFAULT_ID_KEYS)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    workspace_root = args.workspace_root.resolve()
    fusion_root = args.fusion_root.resolve() if args.fusion_root is not None else None
    out_dir = args.out_dir.resolve()

    jobs = collect_jobs(
        args.manifest,
        step_keys=args.step_keys,
        id_keys=args.id_keys,
        workspace_root=workspace_root,
        fusion_root=fusion_root,
        out_dir=out_dir,
        overwrite=args.overwrite,
        strict=args.strict,
    )
    if args.limit > 0:
        jobs = jobs[: args.limit]

    print(f"brep_jobs={len(jobs)}")
    ok = 0
    skipped = 0
    failed = 0

    if args.num_workers > 0:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            future_to_job = {executor.submit(extract_one, job): job for job in jobs}
            for future in tqdm(as_completed(future_to_job), total=len(future_to_job), desc="extract_brep"):
                job = future_to_job[future]
                try:
                    result = future.result()
                except Exception as exc:
                    failed += 1
                    print(f"failed sample_id={job.sample_id} step={job.step_path} error={exc}")
                    if args.strict:
                        raise
                    continue
                if result["status"] == "skipped":
                    skipped += 1
                else:
                    ok += 1
    else:
        for job in tqdm(jobs, desc="extract_brep"):
            try:
                result = extract_one(job)
            except Exception as exc:
                failed += 1
                print(f"failed sample_id={job.sample_id} step={job.step_path} error={exc}")
                if args.strict:
                    raise
                continue
            if result["status"] == "skipped":
                skipped += 1
            else:
                ok += 1

    print(json.dumps({"ok": ok, "skipped": skipped, "failed": failed, "out_dir": out_dir.as_posix()}))


if __name__ == "__main__":
    main()
