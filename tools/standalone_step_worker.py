#!/usr/bin/env python3
"""Extract current-STEP geometry with FreeCAD, independently of model labels."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor")]

import FreeCAD
import numpy as np
import Part
from cad_foundation.data.fusion_surface_worker import _save_asset, sample_step_surface


def prepare(request):
    step, output = Path(request["current_step"]), Path(request["output_dir"])
    shape = Part.Shape()
    shape.read(str(step))
    if (
        shape.isNull()
        or not shape.isValid()
        or len(shape.Solids) != 1
        or shape.Volume <= 0
    ):
        raise ValueError("当前STEP必须包含一个有效的非空实体")
    if len(shape.Faces) + 3 > 203:
        raise ValueError("当前STEP超过模型200个面、203个候选实体的容量")
    surface = sample_step_surface(
        step,
        num_points=16384,
        deflection=0.03,
        min_points_per_face=32,
        seed=int(request["seed"]),
    )
    if len(surface["face_centers"]) != len(shape.Faces):
        raise ValueError("STEP表面采样丢失面，不能建立一致的支持面引用")
    surface_path = output / "surface.npz"
    _save_asset(surface_path, surface, sample_id="user_input", step_path=step)
    source = (
        ROOT / "vendor/r23/tools/build_pointercad_brep_cache.py"
    )
    spec = importlib.util.spec_from_file_location("standalone_brep_builder", source)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    asset = builder.extract_asset("user_input", step)
    brep_path = output / "brep.npz"
    np.savez_compressed(brep_path, **asset)
    return {
        "status": "COMPLETE",
        "current_step": str(step),
        "step_sha256": str(asset["current_step_sha256"].item()),
        "surface": str(surface_path),
        "brep": str(brep_path),
        "faces": len(shape.Faces),
        "volume_mm3": float(shape.Volume),
        "target_STEP_used": False,
    }


if __name__ == "__main__":
    request = json.loads(
        Path(os.environ["CAD_AUTONOMOUS_INFERENCE_REQUEST"]).read_text()
    )
    try:
        response = prepare(request)
    except Exception as error:
        response = {
            "status": "FAILED",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
    (Path(request["output_dir"]) / "response.json").write_text(
        json.dumps(response, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if response["status"] != "COMPLETE":
        raise SystemExit(1)
