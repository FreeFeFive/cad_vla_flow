"""Real CPU FreeCAD regression: inner loops subtract regardless of winding."""
import ast
import json
import math
from pathlib import Path
import subprocess

import pytest

from cad_vla_flow.profile_schema import CircleCurveUV, ProfileLoop, ProfileSchema, ProfileSpec, SupportPlane
from cad_vla_flow.profile_compiler import StrictProfileCompiler, ProfileCompilerConfig
from minimal_cad.sketch_executor import render_sketch_eval_script

FREECAD = Path("/usr/lib/freecad/bin/freecadcmd-python3")


@pytest.mark.skipif(not FREECAD.is_file(), reason="FreeCAD executable unavailable")
def test_real_kernel_hole_area_and_extrusion_volume_for_both_directions(tmp_path):
    cases = []
    for normal in ((0, 0, 1), (0, 0, -1), (1, 0, 0)):
        for sign in (-1, 1):
            loops = [ProfileLoop(loop_id="outer", is_outer=True,
                curves=(CircleCurveUV(center_uv=(0, 0), radius=5, normal_sign=sign),)),
                ProfileLoop(loop_id="hole1", is_outer=False,
                curves=(CircleCurveUV(center_uv=(-2, 0), radius=1, normal_sign=sign),)),
                ProfileLoop(loop_id="hole2", is_outer=False,
                curves=(CircleCurveUV(center_uv=(2, 0), radius=.5, normal_sign=sign),))]
            schema = ProfileSchema(profiles=(ProfileSpec(profile_id="p", sketch_id="one_sketch",
                plane=SupportPlane.from_origin_normal((0, 0, 0), normal), loops=tuple(loops)),))
            compiler = StrictProfileCompiler(ProfileCompilerConfig(allowed_curve_types=("Line3D", "Circle3D", "Arc3D")))
            specs = compiler.compile_profile_specs(schema)
            cases.append({"profiles": specs, "normal": normal})
    script = render_sketch_eval_script(current_step=None, target_step=None,
        output_step=tmp_path / "unused.step", output_json=tmp_path / "unused.json",
        cad_action={}, profile_specs=[])
    # Keep the exact adapter's imports/helpers; invoke its real face and
    # extrusion functions directly to measure against an independent formula.
    main = next(node for node in ast.parse(script).body if isinstance(node, ast.Try))
    script = "".join(script.splitlines(keepends=True)[:main.lineno - 1])
    payload = json.dumps(cases)
    script += f"\nCASES = json.loads({payload!r})\n"
    script += """
summaries = []
for case in CASES:
    profile = case['profiles'][0]
    face = face_from_profile(profile)
    expected_area = math.pi * (25 - 1 - .25)
    assert face.isValid() and len(face.Wires) == 3
    assert abs(face.Area - expected_area) < 1e-7, (face.Area, expected_area)
    for distance in (-3.0, 3.0):
        action = {'extent_one': {'distance': {'value': distance}},
                  'extent_type': 'OneSideFeatureExtentType'}
        tool = extrude_tool(case['profiles'], action)
        assert tool.isValid() and len(tool.Solids) == 1
        assert abs(tool.Volume - expected_area * abs(distance)) < 1e-6
        summaries.append({'area': face.Area, 'volume': tool.Volume, 'distance': distance})
print('SKETCH_KERNEL_PASS ' + json.dumps(summaries))
"""
    script_path = tmp_path / "kernel_holes.py"
    script_path.write_text(script)
    result = subprocess.run([str(FREECAD), str(script_path)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SKETCH_KERNEL_PASS" in result.stdout, result.stdout + result.stderr
    rows = json.loads(result.stdout.split("SKETCH_KERNEL_PASS ", 1)[1].splitlines()[0])
    assert len(rows) == 12
    assert all(row["volume"] == pytest.approx(math.pi * 23.75 * 3) for row in rows)
