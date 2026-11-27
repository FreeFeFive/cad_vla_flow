#!/usr/bin/env python3
"""Export real FreeCAD STEP tessellations for headless plotting."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=os.environ.get("CAD_SUMMARY"))
    parser.add_argument("--output-dir", type=Path, default=os.environ.get("CAD_OUTPUT_DIR"))
    parser.add_argument("--tolerance", type=float, default=float(os.environ.get("CAD_TOLERANCE", "0.25")))
    parser.add_argument("--include-failures", action="store_true",
                        default=os.environ.get("CAD_INCLUDE_FAILURES", "0") == "1",
                        help="export every summary case, including non-strict predictions")
    argv = list(__import__("sys").argv[1:])
    if argv and argv[0].endswith(".py"):
        argv = argv[1:]
    args = parser.parse_args(argv)
    if args.summary is None or args.output_dir is None:
        raise ValueError("set CAD_SUMMARY and CAD_OUTPUT_DIR when invoked by freecadcmd")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    successes = ([case for case in summary["cases"] if case["cad"]["strict_success"]]
                 if not args.include_failures else summary["cases"])
    import Part

    outputs = []
    for case in successes:
        case_id = case["case_id"]
        case_dir = args.output_dir / case["kind"] / case_id
        case_dir.mkdir(parents=True, exist_ok=False)
        paths = {
            "current": Path(case["current_step"]),
            "target": Path(case["target_step"]),
            "prediction": Path(case["cad"]["predicted_step"]),
        }
        for label, path in paths.items():
            shape = Part.Shape()
            shape.read(str(path))
            if shape.isNull():
                raise ValueError(f"empty STEP shape: {path}")
            vertices, triangles = shape.tessellate(float(args.tolerance))
            payload = {
                "source_step": str(path),
                "vertices": [[float(v.x), float(v.y), float(v.z)] for v in vertices],
                "triangles": [[int(i) for i in triangle] for triangle in triangles],
            }
            (case_dir / f"{label}.json").write_text(
                json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        outputs.append({"kind": case["kind"], "case_id": case_id,
                        "directory": str(case_dir)})
    (args.output_dir / "mesh_manifest.json").write_text(json.dumps({
        "schema": "cad_sketch.successful_step_meshes.v1", "cases": outputs,
        "tessellation_tolerance": args.tolerance,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "cases": outputs}))


if __name__ == "__main__":
    main()
