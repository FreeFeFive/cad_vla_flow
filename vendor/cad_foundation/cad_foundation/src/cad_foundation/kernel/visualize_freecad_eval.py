"""Render a visual comparison between generated and target STEP shapes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from cad_foundation.kernel.evaluate_freecad_action import load_jsonl_row, sample_step_path


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def render_freecad_compare_script(
    *,
    result_step: Path,
    target_step: Path,
    output_png: Path,
    output_json: Path,
    tolerance: float,
    max_triangles: int,
    elev: float,
    azim: float,
) -> str:
    payload = {
        "result_step": result_step.as_posix(),
        "target_step": target_step.as_posix(),
        "output_png": output_png.as_posix(),
        "output_json": output_json.as_posix(),
        "tolerance": tolerance,
        "max_triangles": max_triangles,
        "elev": elev,
        "azim": azim,
    }
    payload_text = json.dumps(payload, ensure_ascii=False)
    return FREECAD_VIS_SCRIPT_TEMPLATE.replace("__PAYLOAD_JSON_TEXT__", repr(payload_text))


def run_freecad(freecad_cmd: str, script_path: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [freecad_cmd, script_path.as_posix()],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.result_step is not None and args.target_step is not None:
        result_step = args.result_step
        target_step = args.target_step
        output_png = args.output_png or result_step.parent / "compare.png"
        return result_step, target_step, output_png

    row = load_jsonl_row(args.manifest, row_index=args.row_index, transition_id=args.transition_id)
    eval_id = row["transition_id"]
    result_step = args.eval_root / eval_id / "result.step"
    target_step = sample_step_path(args.fusion_root, row["state_next_sample_id"])
    output_png = args.output_png or args.eval_root / eval_id / "compare.png"
    return result_step, target_step, output_png


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/data1/LFM_data/cad_foundation_manifests/fusion360_train_inverse_dynamics.jsonl"),
    )
    parser.add_argument("--fusion-root", type=Path, default=Path("/data1/LFM_data/fusion_dataset/fusion_dataset/r1.0.1"))
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--transition-id", type=str, default=None)
    parser.add_argument("--eval-root", type=Path, default=Path("/data1/LFM_data/cad_foundation_kernel_eval"))
    parser.add_argument("--result-step", type=Path, default=None)
    parser.add_argument("--target-step", type=Path, default=None)
    parser.add_argument("--output-png", type=Path, default=None)
    parser.add_argument("--freecad-cmd", type=str, default=os.environ.get("FREECAD_CMD", "freecadcmd"))
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--tolerance", type=float, default=0.25)
    parser.add_argument("--max-triangles", type=int, default=30000)
    parser.add_argument("--elev", type=float, default=24.0)
    parser.add_argument("--azim", type=float, default=-58.0)
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args()

    result_step, target_step, output_png = resolve_paths(args)
    output_json = output_png.with_suffix(".json")
    script_path = output_png.with_name("render_compare.py")

    summary = {
        "result_step": result_step.as_posix(),
        "target_step": target_step.as_posix(),
        "output_png": output_png.as_posix(),
        "output_json": output_json.as_posix(),
        "script_path": script_path.as_posix(),
    }

    if not result_step.exists():
        summary.update({"rendered": False, "error": f"missing_result_step:{result_step}"})
        write_json(output_json, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if not target_step.exists():
        summary.update({"rendered": False, "error": f"missing_target_step:{target_step}"})
        write_json(output_json, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    script = render_freecad_compare_script(
        result_step=result_step,
        target_step=target_step,
        output_png=output_png,
        output_json=output_json,
        tolerance=args.tolerance,
        max_triangles=args.max_triangles,
        elev=args.elev,
        azim=args.azim,
    )
    write_text(script_path, script)

    if args.no_run:
        summary.update({"rendered": False, "rendered_only": True})
        write_json(output_json, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    completed = run_freecad(args.freecad_cmd, script_path, args.timeout)
    render_metrics = {}
    if output_json.exists():
        with output_json.open("r", encoding="utf-8") as f:
            render_metrics = json.load(f)
    render_metrics.update(
        {
            "freecad_returncode": completed.returncode,
            "freecad_stdout_tail": completed.stdout[-2000:],
            "freecad_stderr_tail": completed.stderr[-2000:],
        }
    )
    write_json(output_json, render_metrics)
    print(json.dumps(render_metrics, ensure_ascii=False, indent=2))

    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


FREECAD_VIS_SCRIPT_TEMPLATE = r'''
import json
import math
import traceback

import FreeCAD as App
import Part

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


PAYLOAD = json.loads(__PAYLOAD_JSON_TEXT__)


RESULT_COLOR = (0.10, 0.36, 0.88, 0.68)
TARGET_COLOR = (0.95, 0.44, 0.12, 0.38)
EDGE_COLOR = (0.02, 0.02, 0.02, 0.08)


def write_result(result):
    with open(PAYLOAD["output_json"], "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_shape(path):
    shape = Part.Shape()
    shape.read(path)
    return shape


def point_xyz(point):
    if hasattr(point, "x"):
        return [float(point.x), float(point.y), float(point.z)]
    if hasattr(point, "X"):
        return [float(point.X), float(point.Y), float(point.Z)]
    return [float(point[0]), float(point[1]), float(point[2])]


def tessellate_shape(shape, tolerance, max_triangles):
    points, faces = shape.tessellate(float(tolerance))
    vertices = np.asarray([point_xyz(point) for point in points], dtype=float)
    face_array = np.asarray(faces, dtype=int)
    if max_triangles > 0 and len(face_array) > max_triangles:
        stride = int(math.ceil(len(face_array) / float(max_triangles)))
        face_array = face_array[::stride]
    return vertices, face_array


def bbox_tuple(shape):
    box = shape.BoundBox
    return {
        "xmin": box.XMin,
        "ymin": box.YMin,
        "zmin": box.ZMin,
        "xmax": box.XMax,
        "ymax": box.YMax,
        "zmax": box.ZMax,
        "xlen": box.XLength,
        "ylen": box.YLength,
        "zlen": box.ZLength,
    }


def combined_bounds(meshes):
    arrays = [vertices for vertices, faces in meshes if len(vertices) > 0]
    merged = np.vstack(arrays)
    lower = merged.min(axis=0)
    upper = merged.max(axis=0)
    center = (lower + upper) * 0.5
    radius = max(float((upper - lower).max()) * 0.55, 1.0)
    return center, radius


def configure_axis(ax, title, center, radius):
    ax.set_title(title, fontsize=12)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=float(PAYLOAD["elev"]), azim=float(PAYLOAD["azim"]))
    ax.grid(False)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def plot_mesh(ax, vertices, faces, color, alpha=None):
    if len(vertices) == 0 or len(faces) == 0:
        return
    rgba = color
    if alpha is not None:
        rgba = (color[0], color[1], color[2], alpha)
    polys = vertices[faces]
    mesh = Poly3DCollection(polys, facecolors=rgba, edgecolors=EDGE_COLOR, linewidths=0.05)
    ax.add_collection3d(mesh)


try:
    doc = App.newDocument("KernelEvalCompare")
    result_shape = load_shape(PAYLOAD["result_step"])
    target_shape = load_shape(PAYLOAD["target_step"])

    tolerance = float(PAYLOAD["tolerance"])
    max_triangles = int(PAYLOAD["max_triangles"])
    result_mesh = tessellate_shape(result_shape, tolerance, max_triangles)
    target_mesh = tessellate_shape(target_shape, tolerance, max_triangles)
    center, radius = combined_bounds([result_mesh, target_mesh])

    fig = plt.figure(figsize=(17, 6), dpi=170)
    axes = [
        fig.add_subplot(1, 3, 1, projection="3d"),
        fig.add_subplot(1, 3, 2, projection="3d"),
        fig.add_subplot(1, 3, 3, projection="3d"),
    ]

    configure_axis(axes[0], "Generated result", center, radius)
    configure_axis(axes[1], "Fusion target", center, radius)
    configure_axis(axes[2], "Overlay", center, radius)

    plot_mesh(axes[0], result_mesh[0], result_mesh[1], RESULT_COLOR, alpha=0.82)
    plot_mesh(axes[1], target_mesh[0], target_mesh[1], TARGET_COLOR, alpha=0.74)
    plot_mesh(axes[2], target_mesh[0], target_mesh[1], TARGET_COLOR, alpha=0.34)
    plot_mesh(axes[2], result_mesh[0], result_mesh[1], RESULT_COLOR, alpha=0.54)

    axes[2].legend(
        handles=[
            Patch(facecolor=RESULT_COLOR, label="result"),
            Patch(facecolor=TARGET_COLOR, label="target"),
        ],
        loc="upper right",
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(PAYLOAD["output_png"], bbox_inches="tight")
    plt.close(fig)

    write_result(
        {
            "rendered": True,
            "output_png": PAYLOAD["output_png"],
            "result_step": PAYLOAD["result_step"],
            "target_step": PAYLOAD["target_step"],
            "tolerance": tolerance,
            "max_triangles": max_triangles,
            "result_valid": bool(result_shape.isValid()),
            "target_valid": bool(target_shape.isValid()),
            "result_triangles": int(len(result_mesh[1])),
            "target_triangles": int(len(target_mesh[1])),
            "result_bbox": bbox_tuple(result_shape),
            "target_bbox": bbox_tuple(target_shape),
        }
    )
except Exception as exc:
    write_result(
        {
            "rendered": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    )
    raise
finally:
    try:
        App.closeDocument("KernelEvalCompare")
    except Exception:
        pass
'''


if __name__ == "__main__":
    main()
