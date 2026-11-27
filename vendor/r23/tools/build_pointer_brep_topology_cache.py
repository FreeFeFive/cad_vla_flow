"""Build exact current-STEP face adjacency for the R5 pointer encoder.

Run this file with FreeCAD's Python interpreter. The signed canonical dataset
is read-only; all derived assets are written under a separate cache root.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from typing import Any


INDEX_SCHEMA = "cad_vla_flow.pointer_brep_topology_index.v1"
ASSET_SCHEMA = "cad_vla_flow.pointer_brep_topology.v1"
ENV_PREFIX = "CAD_VLA_FLOW_POINTER_BREP_"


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


def read_rows(
    manifests: list[Path], *, max_rows_per_manifest: int = 0
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for manifest in manifests:
        manifest_rows = 0
        with manifest.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                if max_rows_per_manifest > 0 and manifest_rows >= max_rows_per_manifest:
                    break
                row = json.loads(line)
                sample_id = str(
                    row.get("sample_id") or row.get("transition_id") or ""
                )
                current = row.get("current") or {}
                step_value = str(current.get("step_path") or "")
                if not sample_id or not step_value:
                    raise ValueError(
                        f"{manifest}:{line_number}: missing sample_id/current STEP"
                    )
                step_path = Path(step_value).resolve()
                if not step_path.is_file():
                    raise FileNotFoundError(
                        f"{manifest}:{line_number}: current STEP is missing: {step_path}"
                    )
                previous = seen.get(sample_id)
                if previous is not None:
                    if previous != step_path.as_posix():
                        raise ValueError(
                            f"duplicate sample_id {sample_id!r} has different STEP paths"
                        )
                    continue
                seen[sample_id] = step_path.as_posix()
                rows.append({
                    "sample_id": sample_id,
                    "step_path": step_path,
                })
                manifest_rows += 1
    return rows


def import_part() -> Any:
    try:
        import Part  # type: ignore[import-not-found]
    except Exception as exc:
        raise ImportError(
            "Part is unavailable; run with freecadcmd-python3"
        ) from exc
    return Part


def subshape_key(shape: Any) -> str:
    for modulo in (2_147_483_647, None):
        try:
            return str(shape.hashCode(modulo)) if modulo else str(shape.hashCode())
        except Exception:
            continue
    box = shape.BoundBox
    return (
        f"{float(box.XMin):.9g},{float(box.YMin):.9g},"
        f"{float(box.ZMin):.9g},{float(box.XMax):.9g},"
        f"{float(box.YMax):.9g},{float(box.ZMax):.9g}"
    )


def extract_topology(sample_id: str, step_path: Path) -> dict[str, Any]:
    Part = import_part()
    shape = Part.Shape()
    shape.read(step_path.as_posix())
    faces = list(shape.Faces)
    if not faces:
        raise ValueError(f"{sample_id}: current STEP has no faces")

    edge_faces: dict[str, set[int]] = {}
    for face_index, face in enumerate(faces):
        for edge in face.Edges:
            edge_faces.setdefault(subshape_key(edge), set()).add(face_index)

    shared_edge_count: dict[tuple[int, int], int] = {}
    for incident in edge_faces.values():
        for left, right in itertools.combinations(sorted(incident), 2):
            pair = (left, right)
            shared_edge_count[pair] = shared_edge_count.get(pair, 0) + 1

    adjacency = [list(pair) for pair in sorted(shared_edge_count)]
    return {
        "schema": ASSET_SCHEMA,
        "sample_id": sample_id,
        "current_step_path": step_path.as_posix(),
        "current_step_sha256": sha256_file(step_path),
        "face_count": len(faces),
        "face_stable_ids": [f"face:{index}" for index in range(len(faces))],
        "face_adjacency": adjacency,
        "shared_edge_count": [
            [left, right, shared_edge_count[(left, right)]]
            for left, right in sorted(shared_edge_count)
        ],
        "undirected_adjacency_count": len(adjacency),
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

    def required_environment(name: str) -> str:
        value = os.environ.get(f"{ENV_PREFIX}{name}")
        if not value:
            raise ValueError(f"missing environment variable: {ENV_PREFIX}{name}")
        return value

    manifests = [Path(value) for value in manifests_value.split(os.pathsep) if value]
    if not manifests:
        raise ValueError(f"{ENV_PREFIX}MANIFESTS did not contain any paths")
    return argparse.Namespace(
        manifest=manifests,
        admission=Path(required_environment("ADMISSION")),
        output_root=Path(required_environment("OUTPUT_ROOT")),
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
        raise FileNotFoundError(f"admission is missing: {admission}")
    rows = read_rows(
        [path.resolve() for path in args.manifest],
        max_rows_per_manifest=int(args.max_rows_per_manifest),
    )
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("no canonical rows were found")

    output_root = args.output_root.resolve()
    asset_root = output_root / "assets"
    entries: dict[str, dict[str, Any]] = {}
    reused = built = 0
    for index, row in enumerate(rows, start=1):
        sample_id = str(row["sample_id"])
        asset_name = hashlib.sha256(sample_id.encode("utf-8")).hexdigest() + ".json"
        asset_path = asset_root / asset_name
        if asset_path.is_file() and not args.overwrite:
            payload = json.loads(asset_path.read_text(encoding="utf-8"))
            if payload.get("schema") != ASSET_SCHEMA or payload.get("sample_id") != sample_id:
                raise ValueError(f"invalid cached topology asset: {asset_path}")
            reused += 1
        else:
            payload = extract_topology(sample_id, row["step_path"])
            atomic_json(asset_path, payload)
            built += 1
        entries[sample_id] = {
            "path": asset_path.relative_to(output_root).as_posix(),
            "face_count": int(payload["face_count"]),
            "current_step_sha256": str(payload["current_step_sha256"]),
        }
        if index == 1 or index % 100 == 0 or index == len(rows):
            print(
                f"POINTER_BREP_TOPOLOGY={index}/{len(rows)} "
                f"built={built} reused={reused}",
                flush=True,
            )

    index_payload = {
        "schema": INDEX_SCHEMA,
        "status": "PASS",
        "dataset_admission_path": admission.as_posix(),
        "dataset_admission_sha256": sha256_file(admission),
        "row_count": len(entries),
        "built": built,
        "reused": reused,
        "entries": entries,
    }
    index_path = output_root / "pointer_brep_topology_index.json"
    atomic_json(index_path, index_payload)
    print("POINTER_BREP_TOPOLOGY_CACHE=PASS", flush=True)
    print(f"INDEX={index_path}", flush=True)
    print(f"ROWS={len(entries)}", flush=True)


if __name__ == "__main__" or os.environ.get(f"{ENV_PREFIX}RUN") == "1":
    main()
