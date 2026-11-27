"""Validate an Admission-bound Pointer-CAD BRep cache index."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


INDEX_SCHEMA = "cad_vla_flow.pointercad_brep_index.v1"
ASSET_SCHEMA = "cad_vla_flow.pointercad_brep_asset.v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--minimum-rows", type=int, required=True)
    args = parser.parse_args()

    index_path = args.index.resolve()
    admission = args.admission.resolve()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if payload.get("schema") != INDEX_SCHEMA or payload.get("status") != "PASS":
        raise ValueError("Pointer-CAD BRep index schema/status differs")
    if payload.get("dataset_admission_sha256") != sha256(admission):
        raise ValueError("Pointer-CAD BRep index belongs to another Admission")
    entries = payload.get("entries")
    if not isinstance(entries, dict) or len(entries) < args.minimum_rows:
        raise ValueError(
            f"Pointer-CAD cache has {len(entries or {})} rows; "
            f"minimum is {args.minimum_rows}"
        )
    maximum_directed_edges = 0
    for sample_id, entry in entries.items():
        path = Path(str(entry.get("path") or ""))
        if not path.is_absolute():
            path = index_path.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"{sample_id}: missing asset {path}")
        with np.load(path, allow_pickle=False) as asset:
            if str(asset["schema"].item()) != ASSET_SCHEMA:
                raise ValueError(f"{sample_id}: Pointer-CAD asset schema differs")
            if str(asset["sample_id"].item()) != sample_id:
                raise ValueError(f"{sample_id}: Pointer-CAD asset id differs")
            if asset["face_uv_grids"].shape[1:] != (32, 32, 8):
                raise ValueError(f"{sample_id}: invalid face UV shape")
            if asset["edge_curve_grids"].shape[1:] != (32, 12):
                raise ValueError(f"{sample_id}: invalid edge curve shape")
            maximum_directed_edges = max(
                maximum_directed_edges,
                2 * int(asset["edge_curve_grids"].shape[0]),
            )
    print(json.dumps({
        "status": "PASS",
        "schema": INDEX_SCHEMA,
        "rows": len(entries),
        "maximum_directed_edges": maximum_directed_edges,
        "index": index_path.as_posix(),
        "admission_sha256": sha256(admission),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

