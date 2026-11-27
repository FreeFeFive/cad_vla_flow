#!/usr/bin/env python3
"""Render val current/target/prediction STEP triples without a GUI display."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FREECAD = "/usr/lib/freecad/bin/freecadcmd-python3"
EXTRACTOR = ROOT / "tools" / "freecad_extract_mesh.py"


def extract_mesh(step_path: Path) -> dict:
    with tempfile.NamedTemporaryFile(prefix="cad_mesh_", suffix=".json", delete=False) as stream:
        mesh_path = Path(stream.name)
    env = {**os.environ, "STEP_PATH": str(step_path), "MESH_PATH": str(mesh_path),
           "MESH_DEFLECTION": "0.15"}
    try:
        completed = subprocess.run([FREECAD, str(EXTRACTOR)], env=env,
                                   capture_output=True, text=True, timeout=180)
        if completed.returncode != 0:
            raise RuntimeError(f"FreeCAD tessellation failed for {step_path}: {completed.stderr[-2000:]}")
        return json.loads(mesh_path.read_text(encoding="utf-8"))
    finally:
        mesh_path.unlink(missing_ok=True)


def set_equal_bounds(ax, points: np.ndarray) -> None:
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = (lower + upper) / 2.0
    half = max(float((upper - lower).max()) / 2.0, 1e-6) * 1.08
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def render_shape(ax, mesh: dict, color: str) -> None:
    vertices = np.asarray(mesh["vertices"], dtype=float)
    facets = np.asarray(mesh["facets"], dtype=int)
    triangles = vertices[facets]
    collection = Poly3DCollection(triangles, facecolor=color, edgecolor="#222222",
                                  linewidths=0.15, alpha=0.92)
    ax.add_collection3d(collection)
    set_equal_bounds(ax, vertices)
    ax.view_init(elev=24, azim=-55)
    ax.set_axis_off()


def load_records(summary_path: Path):
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    records = [record for record in payload.get("records", []) if record.get("split") == "val"]
    if not records:
        raise RuntimeError("summary has no val records")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    labels = ("current", "target", "prediction")
    colors = {"current": "#9aa1ad", "target": "#3d8edb", "prediction": "#ef8b32"}
    manifest = []
    for record in load_records(args.summary):
        row = int(record["row"])
        case_dir = args.output_dir / f"row_{row:04d}"
        case_dir.mkdir()
        paths = {"current": Path(record["current_step"]),
                 "target": Path(record["target_step"]),
                 "prediction": Path(record["predicted_step"])}
        meshes = {label: extract_mesh(paths[label]) for label in labels}
        all_points = np.concatenate([np.asarray(meshes[label]["vertices"], dtype=float) for label in labels])
        result_path = paths["prediction"].parents[4] / "result.json"
        quality = json.loads(result_path.read_text(encoding="utf-8")).get("quality", {}) if result_path.is_file() else {}
        metrics = quality.get("checks", {})

        for label in labels:
            fig = plt.figure(figsize=(8, 6), dpi=120)
            ax = fig.add_subplot(111, projection="3d")
            render_shape(ax, meshes[label], colors[label])
            ax.set_title(label.capitalize(), fontsize=16, pad=8)
            fig.subplots_adjust(0, 0, 1, 0.94)
            fig.savefig(case_dir / f"{label}.png", facecolor="white")
            plt.close(fig)

        fig = plt.figure(figsize=(18, 6.8), dpi=120)
        for index, label in enumerate(labels, start=1):
            ax = fig.add_subplot(1, 3, index, projection="3d")
            render_shape(ax, meshes[label], colors[label])
            ax.set_title(label.capitalize(), fontsize=16, pad=8)
        rejected = ", ".join(record.get("quality_rejections", [])) or "none"
        fig.suptitle(f"val row {row:04d} | rejected: {rejected}", fontsize=15, y=0.98)
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.91, wspace=0.02)
        fig.savefig(case_dir / "comparison.png", facecolor="white")
        plt.close(fig)

        entry = {"row": row, "sample_id": record.get("sample_id"),
                 "current_step": str(paths["current"]), "target_step": str(paths["target"]),
                 "prediction_step": str(paths["prediction"]),
                 "quality_rejections": record.get("quality_rejections", []),
                 "quality_checks": metrics,
                 "comparison": str((case_dir / "comparison.png").resolve()),
                 "images": {label: str((case_dir / f"{label}.png").resolve()) for label in labels}}
        (case_dir / "case.json").write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        manifest.append(entry)

    (args.output_dir / "render_manifest.json").write_text(
        json.dumps({"schema": "cad_autonomous.val_mesh_comparisons.v1",
                    "summary": str(args.summary.resolve()), "cases": manifest},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "cases": len(manifest),
                      "output_dir": str(args.output_dir.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
