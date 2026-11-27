#!/usr/bin/env python3
"""Extract a display mesh from one STEP file using the FreeCAD kernel."""
from __future__ import annotations

import json
import os
from pathlib import Path

import Part


step_path = Path(os.environ["STEP_PATH"])
mesh_path = Path(os.environ["MESH_PATH"])
deflection = float(os.environ.get("MESH_DEFLECTION", "0.15"))
shape = Part.Shape()
shape.read(str(step_path))
if shape.isNull():
    raise RuntimeError(f"empty STEP shape: {step_path}")
vertices, facets = shape.tessellate(deflection)
payload = {
    "vertices": [[float(point.x), float(point.y), float(point.z)] for point in vertices],
    "facets": [[int(index) for index in facet] for facet in facets],
}
mesh_path.write_text(json.dumps(payload), encoding="utf-8")
