#!/usr/bin/env python3
"""Four-case GT replay and read-only contact measurements, never model accuracy."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real128_20260919_v1"
FREECAD = "/usr/lib/freecad/bin/freecadcmd-python3"
MARKER = "CAD_CONTACT_AUDIT="


def kernel_measure(script):
    # Load only the definitions/payload from our recorded, trusted CAD worker.
    # Its final execution block (exports/writes) is deliberately excluded.
    source = Path(script).read_text()
    tree = ast.parse(source)
    starts = [node.lineno for node in tree.body if isinstance(node, ast.Try)]
    if len(starts) != 1:
        raise ValueError("Expected one final execution block")
    scope = {}
    exec(compile("\n".join(source.splitlines()[:starts[0] - 1]), script, "exec"), scope)
    payload = scope["PAYLOAD"]
    base = scope["Part"].Shape()
    base.read(payload["current_step"])
    tool = scope["extrude_tool"](payload["profile_specs"], payload["cad_action"])
    solids = scope["shape_solids"](base)
    measurements = []
    for index, solid in enumerate(solids):
        measurements.append({"solid": index, "gap_mm": float(solid.distToShape(tool)[0]),
                             "common_volume_mm3": abs(float(solid.common(tool).Volume))})
    result = {"base_solids": len(solids), "tool_solids": len(scope["shape_solids"](tool)),
              "tool_valid": bool(tool.isValid()), "contacts": measurements,
              "selected_bodies": scope["selected_base_indices"](solids, tool, payload["native_action"]),
              "contact_distance_threshold_mm": 1e-7}
    print(MARKER + json.dumps(result, allow_nan=False), flush=True)


def contact(script):
    completed = subprocess.run([FREECAD, str(Path(__file__).resolve())],
                               env={**os.environ, "CAD_CONTACT_AUDIT_SCRIPT": str(script)},
                               capture_output=True, text=True, timeout=120)
    lines = [line[len(MARKER):] for line in completed.stdout.splitlines() if line.startswith(MARKER)]
    if completed.returncode != 0 or len(lines) != 1:
        raise RuntimeError(f"Contact measurement failed: {completed.stderr[-1500:]}")
    return json.loads(lines[0])


def main():
    sys.path.insert(0, str(ROOT))
    from minimal_cad.data import configure_legacy, load_cache
    from minimal_cad.io import atomic_json, digest
    configure_legacy()
    from minimal_cad.cad_validation import execute_prediction

    cache = load_cache(RUN / "cache128/cache.pt", train_limit=112, val_limit=16)
    config = json.loads((RUN / "train_v1/config.json").read_text())
    config["cad_validation"] = {"oracle_contract": True, "freecad_cmd": FREECAD}
    output = RUN / "execution_audit4_v2"
    output.mkdir(exist_ok=False)
    rows = []
    # One successful control, two failed Join examples, and one failed Cut.
    # Chosen for diagnosis after evaluation; not a random accuracy benchmark.
    for index in (0, 12, 51, 72):
        row = cache["train"][index]
        directory = output / f"train_{index:04d}"
        result = execute_prediction(row, row["targets"], directory, config)
        execution = result.get("execution") or {}
        oracle_script = directory / "executor/step_0000/prediction/execute.py"
        model_script = RUN / f"cad_v1/train/row_{index:04d}/candidate_00/executor/step_0000/prediction/execute.py"
        entry = {"row": index, "sample_id": row["metadata"]["sample_id"],
                 "oracle_executed": bool(execution.get("executed")),
                 "oracle_solid_valid": bool(execution.get("solid_valid")),
                 "oracle_strict_success": result["success"],
                 "oracle_error": result.get("error") or execution.get("error"),
                 "oracle_contact": contact(oracle_script) if oracle_script.exists() else None,
                 "model_contact": contact(model_script),
                 "model_script_sha256": digest(model_script),
                 "support_plane": row["metadata"]["candidate_planes"][int(row["targets"]["pointer"])]}
        rows.append(entry)
        atomic_json(output / "progress.json", {"records": rows})
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    atomic_json(output / "summary.json", {"status": "COMPLETE", "oracle": True,
        "scope": "four_selected_training_cases_GT_replay_not_autonomous_accuracy",
        "source_sha256": digest(__file__), "records": rows})


if __name__ == "__main__":
    if os.environ.get("CAD_CONTACT_AUDIT_SCRIPT"):
        kernel_measure(os.environ["CAD_CONTACT_AUDIT_SCRIPT"])
    else:
        main()
