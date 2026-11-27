"""Validate an R5 pointer topology cache without importing FreeCAD."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


INDEX_SCHEMA = "cad_vla_flow.pointer_brep_topology_index.v1"
ASSET_SCHEMA = "cad_vla_flow.pointer_brep_topology.v1"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--minimum-rows", type=int, default=1)
    args = parser.parse_args()

    index_path = args.index.resolve()
    admission = args.admission.resolve()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if payload.get("schema") != INDEX_SCHEMA or payload.get("status") != "PASS":
        raise ValueError("pointer topology index schema/status mismatch")
    if payload.get("dataset_admission_sha256") != digest(admission):
        raise ValueError("pointer topology cache belongs to another admission")
    entries = payload.get("entries")
    if not isinstance(entries, dict) or len(entries) < args.minimum_rows:
        raise ValueError(
            f"pointer topology cache has {len(entries or {})} rows; "
            f"minimum is {args.minimum_rows}"
        )
    for sample_id, entry in entries.items():
        asset_path = (index_path.parent / str(entry["path"])).resolve()
        asset = json.loads(asset_path.read_text(encoding="utf-8"))
        if asset.get("schema") != ASSET_SCHEMA or asset.get("sample_id") != sample_id:
            raise ValueError(f"invalid topology asset for {sample_id}")
        face_count = int(asset.get("face_count", -1))
        if face_count <= 0 or int(entry.get("face_count", -1)) != face_count:
            raise ValueError(f"invalid face count for {sample_id}")
        for pair in asset.get("face_adjacency") or []:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or int(pair[0]) >= int(pair[1])
                or int(pair[0]) < 0
                or int(pair[1]) >= face_count
            ):
                raise ValueError(f"invalid adjacency for {sample_id}: {pair!r}")
    print(json.dumps({
        "status": "PASS",
        "schema": INDEX_SCHEMA,
        "index": index_path.as_posix(),
        "rows": len(entries),
        "admission_sha256": digest(admission),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
