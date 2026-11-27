#!/usr/bin/env python3
"""Read original target provenance and inspect STEP changes for three failures."""
import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minimal_cad.io import atomic_json, digest
from minimal_cad.probe_targets import inspect_steps
RUN = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real128_20260919_v1"


def main():
    output = RUN / "execution_audit4_v2/source_target_audit.json"
    if output.exists():
        raise FileExistsError(output)
    cad = json.loads((RUN / "cad_v1/summary.json").read_text())
    records = []
    for index in (12, 51, 72):
        case = next(row for row in cad["records"] if row["split"] == "train" and row["row"] == index)
        worker = Path(case["target_step"]).parent / "execute.py"
        source = worker.read_text()
        tree = ast.parse(source)
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "PAYLOAD" for target in node.targets))
        payload = json.loads(ast.literal_eval(assignment.value.args[0]))
        operation = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                         and node.name == "apply_operation")
        inspection = inspect_steps({"current": case["current_step"], "target": case["target_step"]},
                                   comparisons=[("current", "target")])
        record = {"row": index, "sample_id": case["sample_id"], "source_worker": str(worker),
            "source_worker_sha256": digest(worker),
            "source_operation_implementation": ast.get_source_segment(source, operation),
            "source_operation": payload["cad_action"]["operation"],
            "source_profile_plane": payload["profile_specs"][0]["reference_plane"],
            "inspection": {"shapes": {name: {key: value for key, value in shape.items() if key != "faces"}
                           for name, shape in inspection["shapes"].items()},
                           "comparisons": inspection["comparisons"]}}
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    atomic_json(output, {"status": "COMPLETE", "scope": "read_only_original_target_audit_not_model_accuracy",
                         "source_sha256": digest(__file__), "records": records})


if __name__ == "__main__":
    main()
