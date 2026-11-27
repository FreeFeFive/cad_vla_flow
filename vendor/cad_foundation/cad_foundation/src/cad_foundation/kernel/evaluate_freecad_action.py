"""Evaluate one structured CAD action with FreeCAD/OpenCascade."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from cad_foundation.kernel.freecad_renderer import (
    find_profile_specs,
    load_json,
    render_freecad_eval_script,
    unsupported_curve_types,
)


def load_jsonl_row(path: Path, row_index: int = 0, transition_id: str | None = None) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            if transition_id is not None and row.get("transition_id") == transition_id:
                return row
            if transition_id is None and index == row_index:
                return row
    if transition_id is not None:
        raise ValueError(f"Transition id not found: {transition_id}")
    raise ValueError(f"Row index out of range: {row_index}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def sample_step_path(fusion_root: Path, sample_id: str) -> Path:
    return fusion_root / "reconstruction" / f"{sample_id}.step"


def load_action(action_json: Path | None, row: dict[str, Any]) -> dict[str, Any]:
    if action_json is None:
        return row["cad_action"]
    payload = load_json(action_json)
    return payload.get("cad_action", payload)


def run_freecad(freecad_cmd: str, script_path: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [freecad_cmd, script_path.as_posix()],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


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
    parser.add_argument("--action-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/data1/LFM_data/cad_foundation_kernel_eval"))
    parser.add_argument("--freecad-cmd", type=str, default=os.environ.get("FREECAD_CMD", "freecadcmd"))
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--tessellation-tolerance", type=float, default=0.5)
    parser.add_argument("--point-sample-count", type=int, default=1024)
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args()

    row = load_jsonl_row(args.manifest, row_index=args.row_index, transition_id=args.transition_id)
    cad_action = load_action(args.action_json, row)
    design_id = row["design_id"]
    design_json = args.fusion_root / "reconstruction" / f"{design_id}.json"
    design_data = load_json(design_json)

    profile_specs = find_profile_specs(design_data, cad_action)
    unsupported = unsupported_curve_types(profile_specs)
    profile_source = str(profile_specs[0].get("source", "fusion_reference")) if profile_specs else None
    eval_id = row["transition_id"]
    out_dir = args.out_dir / eval_id
    out_dir.mkdir(parents=True, exist_ok=True)

    current_step = sample_step_path(args.fusion_root, row["state_t_sample_id"])
    target_step = sample_step_path(args.fusion_root, row["state_next_sample_id"])
    script_path = out_dir / "eval_freecad.py"
    output_step = out_dir / "result.step"
    output_json = out_dir / "metrics.json"

    summary = {
        "transition_id": eval_id,
        "design_id": design_id,
        "current_step": current_step.as_posix(),
        "target_step": target_step.as_posix(),
        "script_path": script_path.as_posix(),
        "output_step": output_step.as_posix(),
        "output_json": output_json.as_posix(),
        "profile_count": len(profile_specs),
        "profile_source": profile_source,
        "unsupported_curve_types": unsupported,
        "operation": cad_action.get("operation"),
        "extent_type": cad_action.get("extent_type"),
    }

    if not current_step.exists():
        summary.update({"executed": False, "error": f"missing_current_step:{current_step}"})
        write_json(output_json, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if not target_step.exists():
        target_step = None
    if not profile_specs:
        summary.update({"executed": False, "error": "missing_profile_specs"})
        write_json(output_json, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if unsupported:
        summary.update({"executed": False, "error": "unsupported_profile_curves"})
        write_json(output_json, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    script = render_freecad_eval_script(
        current_step=current_step,
        target_step=target_step,
        output_step=output_step,
        output_json=output_json,
        cad_action=cad_action,
        profile_specs=profile_specs,
        tessellation_tolerance=args.tessellation_tolerance,
        point_sample_count=args.point_sample_count,
    )
    script_path.write_text(script, encoding="utf-8")

    if args.no_run:
        summary.update({"executed": False, "rendered_only": True})
        write_json(output_json, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    completed = run_freecad(args.freecad_cmd, script_path, args.timeout)
    metrics = load_json(output_json) if output_json.exists() else {}
    metrics.update(
        {
            "freecad_returncode": completed.returncode,
            "freecad_stdout_tail": completed.stdout[-2000:],
            "freecad_stderr_tail": completed.stderr[-2000:],
        }
    )
    write_json(output_json, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
