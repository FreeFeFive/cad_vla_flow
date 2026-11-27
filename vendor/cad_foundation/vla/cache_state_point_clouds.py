"""Cache raw-coordinate point samples for state manifests.

Unlike the legacy sampler this utility does not normalize each state
independently.  Current and goal states are jointly normalized later by the
CAD-VLA dataset, preserving their relative scale and translation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from cad_foundation.vla.io import deterministic_sample, iter_jsonl, load_point_cloud, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache CAD state point clouds without per-state normalization")
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    roots = [args.workspace_root.resolve(), Path.cwd()]
    jobs = []
    for manifest in args.manifest:
        for row in iter_jsonl(manifest.resolve()):
            sample_id = str(row.get("sample_id"))
            source = resolve_path(row.get("point_path") or row.get("obj_path"), roots)
            if source is not None and source.exists():
                jobs.append((sample_id, source))
    seen = set()
    unique = []
    for item in jobs:
        if item[0] not in seen:
            seen.add(item[0])
            unique.append(item)
    if args.limit > 0:
        unique = unique[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = skipped = failed = 0
    for sample_id, source in tqdm(unique, desc="cache_cad_vla_points"):
        target = args.out_dir / f"{sample_id}.npz"
        if target.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            points = load_point_cloud(source)
            sampled, mask = deterministic_sample(points, max(1, args.num_points), sample_id)
            sampled = sampled[mask]
            if sampled.shape[0] == 0:
                raise ValueError("point cloud is empty")
            temporary = target.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, points=sampled.astype(np.float32))
            temporary.replace(target)
            written += 1
        except Exception as exc:
            failed += 1
            print(json.dumps({"sample_id": sample_id, "source": source.as_posix(), "error": str(exc)}))
    print(json.dumps({"jobs": len(unique), "written": written, "skipped": skipped, "failed": failed, "out_dir": args.out_dir.resolve().as_posix()}, indent=2))


if __name__ == "__main__":
    main()
