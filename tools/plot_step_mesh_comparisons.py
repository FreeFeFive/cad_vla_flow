#!/usr/bin/env python3
"""Plot FreeCAD tessellations as current/target/prediction comparison PNGs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def load_mesh(path):
    data = json.loads(Path(path).read_text())
    vertices = np.asarray(data["vertices"], dtype=float)
    triangles = np.asarray(data["triangles"], dtype=int)
    return vertices, vertices[triangles]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.mesh_dir / "mesh_manifest.json").read_text())
    labels = (("current", "Current"), ("target", "Target"), ("prediction", "Prediction"))
    rendered = []
    for case in manifest["cases"]:
        case_dir = Path(case["directory"])
        out_dir = args.output_dir / case["kind"]
        out_dir.mkdir(parents=True, exist_ok=True)
        fig = plt.figure(figsize=(15, 5), dpi=140)
        all_vertices = []
        meshes = []
        for index, (name, title) in enumerate(labels, start=1):
            vertices, faces = load_mesh(case_dir / f"{name}.json")
            all_vertices.append(vertices)
            meshes.append(faces)
            axis = fig.add_subplot(1, 3, index, projection="3d")
            axis.add_collection3d(Poly3DCollection(
                faces, facecolor=(0.42, 0.62, 0.86, 0.82),
                edgecolor=(0.10, 0.12, 0.16, 0.32), linewidth=0.18))
            axis.set_title(title, fontsize=13)
            axis.set_axis_off()
            axis.view_init(elev=23, azim=-55)
        points = np.concatenate(all_vertices, axis=0)
        center = points.mean(axis=0)
        span = np.maximum(points.max(axis=0) - points.min(axis=0), 1e-6)
        radius = float(span.max() / 2.0)
        for axis in fig.axes:
            axis.set_xlim(center[0] - radius, center[0] + radius)
            axis.set_ylim(center[1] - radius, center[1] + radius)
            axis.set_zlim(center[2] - radius, center[2] + radius)
            axis.set_box_aspect((1, 1, 1))
        fig.suptitle(f"{case['kind']} / {case['case_id']}  |  real STEP tessellation", fontsize=14)
        fig.tight_layout()
        image = out_dir / f"{case['case_id']}_comparison.png"
        fig.savefig(image, bbox_inches="tight")
        plt.close(fig)
        rendered.append({"kind": case["kind"], "case_id": case["case_id"], "image": str(image)})
    (args.output_dir / "render_manifest.json").write_text(json.dumps({
        "schema": "cad_sketch.successful_step_comparison_images.v1", "cases": rendered,
        "source_mesh_dir": str(args.mesh_dir.resolve()),
    }, indent=2) + "\n")
    print(json.dumps({"status": "COMPLETE", "cases": rendered}))


if __name__ == "__main__":
    main()
