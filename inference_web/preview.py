"""Create display geometry without substituting it for inference observations."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]

import numpy as np

from minimal_cad.runtime import freecad_environment
from minimal_cad.standalone_inference import load_cloud


def mesh(step, destination, freecad_cmd):
    request = destination.with_suffix(".request.json")
    request.write_text(json.dumps({"step": str(step), "output": str(destination)}))
    worker = ROOT / "tools/inference_web_mesh.py"
    result = subprocess.run(
        [freecad_cmd, str(worker)],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            **freecad_environment(),
            "CAD_WEB_MESH_REQUEST": str(request),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )
    destination.with_suffix(".log").write_text(result.stdout + result.stderr)
    if not destination.is_file():
        raise RuntimeError(f"STEP显示网格生成失败：{result.stderr[-1000:]}")
    data = json.loads(destination.read_text())
    if result.returncode or data.get("error"):
        raise RuntimeError(data.get("error") or "STEP显示网格生成失败")
    return data


def points(path):
    cloud = load_cloud(path)["points"]
    indices = np.random.default_rng(11).choice(
        len(cloud), min(6000, len(cloud)), replace=False
    )
    return cloud[indices].tolist()


def main(request):
    scene_path = Path(request["scene"])
    if request.get("result_step"):
        scene = json.loads(scene_path.read_text()) if scene_path.is_file() else {}
        scene["result_mesh"] = mesh(
            request["result_step"],
            scene_path.parent / "result_mesh.json",
            request["freecad_cmd"],
        )
    else:
        inputs = request["inputs"]
        scene = {
            "current_mesh": mesh(
                inputs["current_step"],
                scene_path.parent / "current_mesh.json",
                request["freecad_cmd"],
            ),
            "current_points": points(inputs["current_points"]),
            "target_points": points(inputs["target_points"]),
            "units": "mm",
            "display_only": True,
        }
    temporary = scene_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(scene, allow_nan=False))
    temporary.replace(scene_path)


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))
