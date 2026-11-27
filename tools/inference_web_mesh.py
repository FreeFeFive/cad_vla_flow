"""FreeCAD-side STEP tessellation for browser display only."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/usr/lib/freecad-python3/lib")
import FreeCAD
import Part

if __name__ == "__main__":
    request = json.loads(Path(os.environ["CAD_WEB_MESH_REQUEST"]).read_text())
    try:
        shape = Part.Shape()
        shape.read(request["step"])
        if shape.isNull():
            raise ValueError("STEP为空")
        vertices, triangles = shape.tessellate(0.12)
        stride = max(1, (len(triangles) + 59999) // 60000)
        response = {
            "vertices": [[float(v.x), float(v.y), float(v.z)] for v in vertices],
            "triangles": [list(t) for t in triangles[::stride]],
            "valid": shape.isValid(),
            "display_only": True,
        }
    except Exception as error:
        response = {"error": f"{type(error).__name__}: {error}"}
    Path(request["output"]).write_text(json.dumps(response, allow_nan=False))
