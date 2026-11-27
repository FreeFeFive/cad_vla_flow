#!/usr/bin/env python3
"""Validate exact topology coverage for a capacity-data grid."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    return parser.parse_args()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    args = parse_args()
    index_path = args.index.resolve()
    admission = args.admission.resolve()
    requirements_path = args.requirements.resolve()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    requirements = json.loads(requirements_path.read_text(encoding="utf-8"))
    if payload.get("schema") != "cad_vla_flow.pointer_brep_topology_index.v1":
        raise ValueError("pointer topology index schema differs")
    if payload.get("status") != "PASS":
        raise ValueError("pointer topology index did not pass")
    if payload.get("dataset_admission_sha256") != digest(admission):
        raise ValueError("pointer topology index belongs to another Admission")
    if requirements.get("schema") != "cad_vla_flow.capacity_grid_topology_requirements.v1":
        raise ValueError("topology requirement schema differs")
    entries = payload.get("entries")
    if not isinstance(entries, dict):
        raise ValueError("pointer topology index has no entries")
    required = requirements.get("required_sample_ids")
    if not isinstance(required, list) or not required:
        raise ValueError("topology requirements have no sample ids")
    missing = [sample_id for sample_id in required if sample_id not in entries]
    if missing:
        raise ValueError(
            f"pointer topology index misses {len(missing)} required rows; "
            f"first={missing[:5]}"
        )
    for sample_id in required:
        entry = entries[sample_id]
        asset_path = Path(str(entry.get("path") or ""))
        if not asset_path.is_absolute():
            asset_path = index_path.parent / asset_path
        asset = json.loads(asset_path.resolve().read_text(encoding="utf-8"))
        if asset.get("sample_id") != sample_id:
            raise ValueError(f"topology asset sample mismatch: {sample_id}")
        if int(asset.get("face_count", 0)) <= 0:
            raise ValueError(f"topology asset has no faces: {sample_id}")
    print(json.dumps({
        "status": "PASS",
        "schema": "cad_vla_flow.capacity_grid_topology_validation.v1",
        "index": index_path.as_posix(),
        "index_rows": len(entries),
        "required_rows": len(required),
        "missing_rows": 0,
        "admission_sha256": digest(admission),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
