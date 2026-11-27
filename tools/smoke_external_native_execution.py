#!/usr/bin/env python3
"""Real FreeCAD float/256-bin native round trips, independent of model accuracy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.execution import DEFAULT_FREECAD, NativeCADExecutor
from external_baselines.native_codec import encode_schema, decode_sequence


def schema_for(curves):
    return {"schema": "cad_vla_flow.profile_schema.v1", "profiles": [{
        "profile_id": "smoke", "sketch_id": "smoke", "plane": {
            "origin": [0., 0., 0.], "normal": [0., 0., 1.],
            "axis_u": [1., 0., 0.], "axis_v": [0., 1., 0.]},
        "loops": [{"loop_id": "outer", "is_outer": True, "curves": curves}]}]}


def action_for(schema):
    return {"schema": schema, "operation": "CutFeatureOperation",
            "extent": "OneSideFeatureExtentType", "distance_mm": -3.}


def run(output_dir, *, freecad_cmd=DEFAULT_FREECAD):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = output / "base.step"
    base_worker = output / "make_base.py"
    base_worker.write_text("import FreeCAD as App\nimport Part\n"
        "shape = Part.makeBox(20,20,10,App.Vector(-10,-10,-10))\n"
        "assert shape.isValid() and len(shape.Solids)==1\n"
        f"shape.exportStep({str(base)!r})\n")
    made = subprocess.run([str(freecad_cmd), str(base_worker)], capture_output=True,
                          text=True, timeout=60, check=False)
    if made.returncode or not base.is_file():
        raise RuntimeError(f"base_creation_failed:{made.stdout[-1000:]}:{made.stderr[-1000:]}")
    circle = [{"type": "Circle3D", "center_uv": [0., 0.], "radius": 3., "normal_sign": 1}]
    vertices = [[-3., -2.], [3., -2.], [3., 2.], [-3., 2.]]
    rectangle = [{"type": "Line3D", "start_uv": point, "end_uv": vertices[(i + 1) % 4]}
                 for i, point in enumerate(vertices)]
    line_arc = [{"type": "Line3D", "start_uv": [-3., 0.], "end_uv": [3., 0.]},
                {"type": "Arc3D", "start_uv": [3., 0.], "end_uv": [-3., 0.],
                 "mid_uv": [0., 3.], "center_uv": [0., 0.], "radius": 3., "normal_sign": 1}]
    executor = NativeCADExecutor(output / "execution", freecad_cmd=freecad_cmd, point_sample_count=256)
    records = []
    for name, curves in (("circle", circle), ("rectangle", rectangle), ("line_arc", line_arc)):
        schema = schema_for(curves)
        direct = executor.execute([action_for(schema)], base, f"{name}_direct")
        records.append({"shape": name, "mode": "direct_float_schema", **direct})
        for quantized in (False, True):
            encoded = encode_schema(schema, operation="CutFeatureOperation",
                extent="OneSideFeatureExtentType", distance_mm=-3., center=[0., 0., 0.], scale=20.,
                max_length=16, quantize=quantized)
            decoded = decode_sequence(encoded.commands, encoded.parameters,
                                       center=[0., 0., 0.], scale=20., quantized=quantized)
            mode = "quantized_256" if quantized else "native_float_roundtrip"
            (output / f"{name}_{mode}_tokens.json").write_text(json.dumps({
                "commands": encoded.commands.tolist(), "parameters": encoded.parameters.tolist(),
                "quantized": quantized, "clipping_count": encoded.clipping_count}, indent=2) + "\n")
            execution = executor.execute(decoded, base, f"{name}_{mode}", target_step=direct["output_step"])
            records.append({"shape": name, "mode": mode, **execution})
    # One task edit with two native EXT operations verifies genuine state chaining.
    left = schema_for([{"type": "Circle3D", "center_uv": [-4., 0.], "radius": 1., "normal_sign": 1}])
    right = schema_for([{"type": "Circle3D", "center_uv": [4., 0.], "radius": 1., "normal_sign": 1}])
    sequential = executor.execute([action_for(left), action_for(right)], base, "two_ext_sequential")
    records.append({"shape": "two_disjoint_circles", "mode": "two_ext_sequential", **sequential})
    report = {"schema": "external_native.real_kernel_roundtrip_smoke.v1",
        "meaning": "GT representation/executor integrity only; no trained-model performance claim",
        "base_step": str(base), "freecad_cmd": str(freecad_cmd),
        "all_executed_valid": all(row["executed"] and row["solid_valid"] for row in records),
        "target_none_execution_verified": bool(records[0]["executed"] and records[0]["solid_valid"]),
        "float_vs_256_reported_separately": True, "records": records}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Native external-method executor smoke", "",
        "Synthetic GT round-trip checks only; these are not trained-model or benchmark success rates.", "",
        "| Shape | Mode | All EXT valid | Final volume | Relative volume error vs direct schema |",
        "|---|---|---:|---:|---:|"]
    for row in records:
        metrics = row.get("metrics", {})
        lines.append(f"| {row['shape']} | {row['mode']} | {row['executed'] and row['solid_valid']} | "
                     f"{metrics.get('volume')} | {metrics.get('volume_rel_error')} |")
        if row.get("error"):
            lines.append(f"\nFailure: `{row['error']}`\n")
    lines += ["", "Float and 256-bin cases are separate: native quantization may change geometry while preserving valid execution.",
              "Execution-only runs have target_step=None. Reference geometry is used only for endpoint measurements in the round-trip diagnostics.",
              "Every exported STEP is read back and its solid members checked. No GT recovery, snapping, FSQ token fabrication, or primitive replacement occurs."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freecad-cmd", default=DEFAULT_FREECAD)
    args = parser.parse_args()
    report = run(args.output_dir, freecad_cmd=args.freecad_cmd)
    print(json.dumps({"all_executed_valid": report["all_executed_valid"],
                      "cases": len(report["records"]), "summary": str(args.output_dir / "summary.json")}))
    if not report["all_executed_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
