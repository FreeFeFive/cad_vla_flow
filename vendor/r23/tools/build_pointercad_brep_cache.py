"""Build Pointer-CAD UV face grids and shared-edge curve grids from STEP.

Run with FreeCAD's Python interpreter.  The signed canonical dataset remains
read-only; every derived NPZ is stored under a separate Admission-bound cache.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


INDEX_SCHEMA = "cad_vla_flow.pointercad_brep_index.v1"
ASSET_SCHEMA = "cad_vla_flow.pointercad_brep_asset.v1"
ENV_PREFIX = "CAD_VLA_FLOW_POINTERCAD_"
FACE_SAMPLES = 32
EDGE_SAMPLES = 32


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_rows(
    manifests: list[Path], *, max_rows_per_manifest: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for manifest in manifests:
        accepted = 0
        with manifest.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                if max_rows_per_manifest > 0 and accepted >= max_rows_per_manifest:
                    break
                row = json.loads(line)
                sample_id = str(
                    row.get("sample_id") or row.get("transition_id") or ""
                )
                step_path = Path(
                    str((row.get("current") or {}).get("step_path") or "")
                ).resolve()
                if not sample_id or not step_path.is_file():
                    raise ValueError(
                        f"{manifest}:{line_number}: invalid sample/current STEP"
                    )
                previous = seen.get(sample_id)
                if previous is not None:
                    if previous != step_path.as_posix():
                        raise ValueError(
                            f"duplicate sample {sample_id!r} changes current STEP"
                        )
                    continue
                seen[sample_id] = step_path.as_posix()
                rows.append({"sample_id": sample_id, "step_path": step_path})
                accepted += 1
    return rows


def import_part() -> Any:
    try:
        import Part  # type: ignore[import-not-found]
    except Exception as exc:
        raise ImportError("run this cache builder with FreeCAD Python") from exc
    return Part


def vector3(value: Any) -> np.ndarray:
    if isinstance(value, (tuple, list)) and value:
        value = value[0]
    result = np.asarray(
        [float(value.x), float(value.y), float(value.z)], dtype=np.float32
    )
    if not np.isfinite(result).all():
        raise ValueError("OpenCascade returned a non-finite vector")
    return result


def subshape_key(shape: Any) -> str:
    for modulo in (2_147_483_647, None):
        try:
            return str(shape.hashCode(modulo)) if modulo else str(shape.hashCode())
        except Exception:
            continue
    box = shape.BoundBox
    return (
        f"{float(box.XMin):.12g},{float(box.YMin):.12g},"
        f"{float(box.ZMin):.12g},{float(box.XMax):.12g},"
        f"{float(box.YMax):.12g},{float(box.ZMax):.12g}"
    )


def gaussian_curvature(face: Any, u: float, v: float) -> float:
    try:
        value = face.curvatureAt(u, v)
        if isinstance(value, (tuple, list)):
            numbers = [float(item) for item in value if np.isscalar(item)]
            if len(numbers) >= 2:
                result = numbers[0] * numbers[1]
            elif numbers:
                result = numbers[0]
            else:
                result = 0.0
        else:
            result = float(value)
    except Exception:
        result = 0.0
    return result if math.isfinite(result) else 0.0


def domain_mask(face: Any, u: float, v: float, point: Any) -> float:
    try:
        return float(bool(face.isPartOfDomain(u, v)))
    except Exception:
        try:
            return float(bool(face.isInside(point, 1.0e-7, True)))
        except Exception:
            return 1.0


def _bounded_parameter(value: float, lower: float, upper: float) -> float:
    return min(max(float(value), float(lower)), float(upper))


def _parameter_epsilon(lower: float, upper: float) -> float:
    return max(abs(float(upper) - float(lower)) * 1.0e-6, 1.0e-9)


def face_normal(
    face: Any,
    u: float,
    v: float,
    u_bounds: tuple[float, float],
    v_bounds: tuple[float, float],
) -> np.ndarray:
    """Return a finite unit normal, including at OCC singular UV samples."""

    u_min, u_max = u_bounds
    v_min, v_max = v_bounds
    du = _parameter_epsilon(u_min, u_max)
    dv = _parameter_epsilon(v_min, v_max)
    offsets = (
        (0.0, 0.0),
        (du, 0.0),
        (-du, 0.0),
        (0.0, dv),
        (0.0, -dv),
        (du, dv),
        (du, -dv),
        (-du, dv),
        (-du, -dv),
    )
    sampled: set[tuple[float, float]] = set()
    for u_offset, v_offset in offsets:
        sample_u = _bounded_parameter(u + u_offset, u_min, u_max)
        sample_v = _bounded_parameter(v + v_offset, v_min, v_max)
        coordinates = (sample_u, sample_v)
        if coordinates in sampled:
            continue
        sampled.add(coordinates)
        try:
            normal = vector3(face.normalAt(sample_u, sample_v))
        except Exception:
            continue
        norm = float(np.linalg.norm(normal))
        if norm > 1.0e-12:
            return (normal / norm).astype(np.float32)

    # Some OCC surfaces do not expose a normal at a pole.  Recover the local
    # surface orientation from finite-difference tangents before giving up.
    u_low = _bounded_parameter(u - du, u_min, u_max)
    u_high = _bounded_parameter(u + du, u_min, u_max)
    v_low = _bounded_parameter(v - dv, v_min, v_max)
    v_high = _bounded_parameter(v + dv, v_min, v_max)
    try:
        tangent_u = (
            vector3(face.valueAt(u_high, float(v)))
            - vector3(face.valueAt(u_low, float(v)))
        )
        tangent_v = (
            vector3(face.valueAt(float(u), v_high))
            - vector3(face.valueAt(float(u), v_low))
        )
        normal = np.cross(tangent_u, tangent_v)
        norm = float(np.linalg.norm(normal))
        if norm > 1.0e-12 and np.isfinite(normal).all():
            return (normal / norm).astype(np.float32)
    except Exception:
        pass
    return np.zeros(3, dtype=np.float32)


def face_grid(face: Any) -> np.ndarray:
    u_min, u_max, v_min, v_max = (float(value) for value in face.ParameterRange)
    us = np.linspace(u_min, u_max, FACE_SAMPLES, dtype=np.float64)
    vs = np.linspace(v_min, v_max, FACE_SAMPLES, dtype=np.float64)
    output = np.zeros((FACE_SAMPLES, FACE_SAMPLES, 8), dtype=np.float32)
    for u_index, u in enumerate(us):
        for v_index, v in enumerate(vs):
            point = face.valueAt(float(u), float(v))
            output[u_index, v_index, :3] = vector3(point)
            output[u_index, v_index, 3:6] = face_normal(
                face,
                float(u),
                float(v),
                (u_min, u_max),
                (v_min, v_max),
            )
            output[u_index, v_index, 6] = gaussian_curvature(
                face, float(u), float(v)
            )
            output[u_index, v_index, 7] = domain_mask(
                face, float(u), float(v), point
            )
    return output


def edge_grid(edge: Any) -> np.ndarray:
    first, last = (float(value) for value in edge.ParameterRange)
    parameters = np.linspace(first, last, EDGE_SAMPLES, dtype=np.float64)
    output = np.zeros((EDGE_SAMPLES, 12), dtype=np.float32)
    for index, parameter in enumerate(parameters):
        point = edge.valueAt(float(parameter))
        tangent = vector3(edge.tangentAt(float(parameter)))
        norm = float(np.linalg.norm(tangent))
        if norm > 1.0e-12:
            tangent = tangent / norm
        try:
            derivative = vector3(edge.derivative1At(float(parameter)))
        except Exception:
            derivative = tangent.copy()
        output[index, :3] = vector3(point)
        output[index, 3:6] = tangent
        output[index, 6:9] = -tangent
        output[index, 9:12] = derivative
    return output


def extract_asset(sample_id: str, step_path: Path) -> dict[str, np.ndarray]:
    Part = import_part()
    shape = Part.Shape()
    shape.read(step_path.as_posix())
    faces = list(shape.Faces)
    if not faces:
        raise ValueError(f"{sample_id}: current STEP has no faces")
    face_grids = np.stack([face_grid(face) for face in faces], axis=0)

    edge_records: dict[str, dict[str, Any]] = {}
    for face_index, face in enumerate(faces):
        for edge in face.Edges:
            record = edge_records.setdefault(
                subshape_key(edge), {"edge": edge, "faces": set()}
            )
            record["faces"].add(face_index)
    grids: list[np.ndarray] = []
    pairs: list[tuple[int, int]] = []
    for key in sorted(edge_records):
        record = edge_records[key]
        incident = sorted(record["faces"])
        if len(incident) < 2:
            continue
        grid = edge_grid(record["edge"])
        for left, right in itertools.combinations(incident, 2):
            grids.append(grid)
            pairs.append((left, right))
    edge_grids = (
        np.stack(grids, axis=0)
        if grids
        else np.zeros((0, EDGE_SAMPLES, 12), dtype=np.float32)
    )
    edge_faces = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return {
        "schema": np.asarray(ASSET_SCHEMA),
        "sample_id": np.asarray(sample_id),
        "current_step_sha256": np.asarray(sha256_file(step_path)),
        "face_uv_grids": face_grids.astype(np.float32),
        "edge_curve_grids": edge_grids.astype(np.float32),
        "edge_faces": edge_faces,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-rows-per-manifest", type=int, default=0)
    manifests_value = os.environ.get(f"{ENV_PREFIX}MANIFESTS")
    if manifests_value is None:
        return parser.parse_args()

    def required(name: str) -> str:
        value = os.environ.get(f"{ENV_PREFIX}{name}")
        if not value:
            raise ValueError(f"missing environment variable {ENV_PREFIX}{name}")
        return value

    return argparse.Namespace(
        manifest=[
            Path(value) for value in manifests_value.split(os.pathsep) if value
        ],
        admission=Path(required("ADMISSION")),
        output_root=Path(required("OUTPUT_ROOT")),
        overwrite=os.environ.get(f"{ENV_PREFIX}OVERWRITE", "0") == "1",
        limit=int(os.environ.get(f"{ENV_PREFIX}LIMIT", "0")),
        max_rows_per_manifest=int(
            os.environ.get(f"{ENV_PREFIX}MAX_ROWS_PER_MANIFEST", "0")
        ),
    )


def main() -> None:
    args = parse_arguments()
    admission = args.admission.resolve()
    if not admission.is_file():
        raise FileNotFoundError(f"Admission is missing: {admission}")
    rows = read_rows(
        [path.resolve() for path in args.manifest],
        max_rows_per_manifest=int(args.max_rows_per_manifest),
    )
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("no canonical rows were selected")

    output_root = args.output_root.resolve()
    entries: dict[str, dict[str, Any]] = {}
    built = reused = 0
    for index, row in enumerate(rows, start=1):
        sample_id = str(row["sample_id"])
        name = hashlib.sha256(sample_id.encode("utf-8")).hexdigest() + ".npz"
        path = output_root / "assets" / name
        if path.is_file() and not args.overwrite:
            with np.load(path, allow_pickle=False) as asset:
                if str(asset["schema"].item()) != ASSET_SCHEMA:
                    raise ValueError(f"invalid cached Pointer-CAD asset: {path}")
                face_count = int(asset["face_uv_grids"].shape[0])
                edge_count = int(asset["edge_curve_grids"].shape[0])
                step_sha256 = str(asset["current_step_sha256"].item())
            reused += 1
        else:
            payload = extract_asset(sample_id, row["step_path"])
            atomic_npz(path, **payload)
            face_count = int(payload["face_uv_grids"].shape[0])
            edge_count = int(payload["edge_curve_grids"].shape[0])
            step_sha256 = str(payload["current_step_sha256"].item())
            built += 1
        entries[sample_id] = {
            "path": path.relative_to(output_root).as_posix(),
            "face_count": face_count,
            "undirected_edge_count": edge_count,
            "current_step_sha256": step_sha256,
        }
        if index == 1 or index % 25 == 0 or index == len(rows):
            print(
                f"POINTERCAD_BREP={index}/{len(rows)} built={built} reused={reused}",
                flush=True,
            )

    index_path = output_root / "pointercad_brep_index.json"
    atomic_json(index_path, {
        "schema": INDEX_SCHEMA,
        "status": "PASS",
        "dataset_admission_path": admission.as_posix(),
        "dataset_admission_sha256": sha256_file(admission),
        "face_grid": [32, 32, 8],
        "edge_grid": [32, 12],
        "row_count": len(entries),
        "built": built,
        "reused": reused,
        "entries": entries,
    })
    print("POINTERCAD_BREP_CACHE=PASS", flush=True)
    print(f"INDEX={index_path}", flush=True)
    print(f"ROWS={len(entries)}", flush=True)


if __name__ == "__main__" or os.environ.get(f"{ENV_PREFIX}RUN") == "1":
    main()
