"""Roll out sequential CAD actions with FreeCAD/OpenCascade."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from tqdm import tqdm

from cad_foundation.kernel.evaluate_freecad_actions import action_from_prediction
from cad_foundation.kernel.evaluate_freecad_action import sample_step_path
from cad_foundation.kernel.freecad_renderer import find_profile_specs, load_json, unsupported_curve_types


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_prediction_map(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    return {row["transition_id"]: row for row in load_jsonl(path)}


def row_sort_key(row: dict[str, Any]) -> tuple[int, int, str]:
    return (
        int(row.get("timeline_t", row.get("step_index", 0))),
        int(row.get("timeline_next", row.get("sequence_index_next", 0))),
        row["transition_id"],
    )


def group_design_rows(rows: list[dict[str, Any]], design_id: str | None) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if design_id is not None and row["design_id"] != design_id:
            continue
        grouped.setdefault(row["design_id"], []).append(row)
    for key in grouped:
        grouped[key].sort(key=row_sort_key)
    return grouped


def split_contiguous_segments(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not rows:
        return []
    segments: list[list[dict[str, Any]]] = [[rows[0]]]
    for row in rows[1:]:
        previous = segments[-1][-1]
        if previous["state_next_sample_id"] == row["state_t_sample_id"]:
            segments[-1].append(row)
        else:
            segments.append([row])
    return segments


def render_freecad_rollout_script(
    *,
    initial_step: Path,
    final_target_step: Path | None,
    output_step: Path,
    output_json: Path,
    steps: list[dict[str, Any]],
    export_intermediate: bool,
) -> str:
    payload = {
        "initial_step": initial_step.as_posix(),
        "final_target_step": final_target_step.as_posix() if final_target_step is not None else None,
        "output_step": output_step.as_posix(),
        "output_json": output_json.as_posix(),
        "export_intermediate": export_intermediate,
        "steps": steps,
    }
    payload_text = json.dumps(payload, ensure_ascii=False)
    return FREECAD_ROLLOUT_SCRIPT_TEMPLATE.replace("__PAYLOAD_JSON_TEXT__", repr(payload_text))


def run_freecad(freecad_cmd: str, script_path: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [freecad_cmd, script_path.as_posix()],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def prepare_segment(
    *,
    segment: list[dict[str, Any]],
    prediction_map: dict[str, dict[str, Any]],
    fusion_root: Path,
    out_dir: Path,
    segment_index: int,
    export_intermediate: bool,
) -> dict[str, Any]:
    design_id = segment[0]["design_id"]
    segment_name = f"{design_id}_segment_{segment_index:04d}_{segment[0]['state_t_sample_id']}_{segment[-1]['state_next_sample_id']}"
    segment_dir = out_dir / segment_name
    segment_dir.mkdir(parents=True, exist_ok=True)

    initial_step = sample_step_path(fusion_root, segment[0]["state_t_sample_id"])
    final_target_step = sample_step_path(fusion_root, segment[-1]["state_next_sample_id"])
    design_json = fusion_root / "reconstruction" / f"{design_id}.json"
    output_step = segment_dir / "rollout_result.step"
    output_json = segment_dir / "rollout_metrics.json"
    script_path = segment_dir / "rollout_freecad.py"

    summary = {
        "design_id": design_id,
        "segment_index": segment_index,
        "segment_name": segment_name,
        "step_count": len(segment),
        "initial_step": initial_step.as_posix(),
        "final_target_step": final_target_step.as_posix(),
        "output_step": output_step.as_posix(),
        "output_json": output_json.as_posix(),
        "script_path": script_path.as_posix(),
        "transition_ids": [row["transition_id"] for row in segment],
        "used_predictions": bool(prediction_map),
    }

    if not initial_step.exists():
        summary.update({"executed": False, "error": f"missing_initial_step:{initial_step}"})
        write_json(output_json, summary)
        return summary
    if not final_target_step.exists():
        final_target_step = None
    if not design_json.exists():
        summary.update({"executed": False, "error": f"missing_design_json:{design_json}"})
        write_json(output_json, summary)
        return summary

    design_data = load_json(design_json)
    steps_payload: list[dict[str, Any]] = []
    unsupported_by_step: dict[str, list[str]] = {}
    missing_profiles: list[str] = []
    for step_index, row in enumerate(segment):
        prediction = prediction_map.get(row["transition_id"])
        cad_action = action_from_prediction(row, prediction)
        profile_specs = find_profile_specs(design_data, cad_action)
        unsupported = unsupported_curve_types(profile_specs)
        if not profile_specs:
            missing_profiles.append(row["transition_id"])
        if unsupported:
            unsupported_by_step[row["transition_id"]] = unsupported

        intermediate_step = None
        if export_intermediate:
            intermediate_step = segment_dir / f"{step_index:04d}_{row['transition_id']}.step"

        steps_payload.append(
            {
                "step_index": step_index,
                "transition_id": row["transition_id"],
                "state_t_sample_id": row["state_t_sample_id"],
                "state_next_sample_id": row["state_next_sample_id"],
                "operation": cad_action.get("operation"),
                "extent_type": cad_action.get("extent_type"),
                "cad_action": cad_action,
                "profile_specs": profile_specs,
                "intermediate_step": intermediate_step.as_posix() if intermediate_step is not None else None,
                "used_prediction": prediction is not None,
            }
        )

    if missing_profiles:
        summary.update({"executed": False, "error": "missing_profile_specs", "missing_profile_steps": missing_profiles})
        write_json(output_json, summary)
        return summary
    if unsupported_by_step:
        summary.update(
            {
                "executed": False,
                "error": "unsupported_profile_curves",
                "unsupported_by_step": unsupported_by_step,
            }
        )
        write_json(output_json, summary)
        return summary

    script = render_freecad_rollout_script(
        initial_step=initial_step,
        final_target_step=final_target_step,
        output_step=output_step,
        output_json=output_json,
        steps=steps_payload,
        export_intermediate=export_intermediate,
    )
    script_path.write_text(script, encoding="utf-8")
    summary["prepared"] = True
    return summary


def evaluate_segment(
    *,
    segment: list[dict[str, Any]],
    prediction_map: dict[str, dict[str, Any]],
    fusion_root: Path,
    out_dir: Path,
    segment_index: int,
    export_intermediate: bool,
    freecad_cmd: str,
    timeout: int,
    no_run: bool,
) -> dict[str, Any]:
    prepared = prepare_segment(
        segment=segment,
        prediction_map=prediction_map,
        fusion_root=fusion_root,
        out_dir=out_dir,
        segment_index=segment_index,
        export_intermediate=export_intermediate,
    )
    if not prepared.get("prepared"):
        return prepared
    if no_run:
        prepared.update({"executed": False, "rendered_only": True})
        write_json(Path(prepared["output_json"]), prepared)
        return prepared

    completed = run_freecad(freecad_cmd, Path(prepared["script_path"]), timeout)
    output_json = Path(prepared["output_json"])
    metrics = load_json(output_json) if output_json.exists() else {}
    metrics.update(
        {
            "design_id": prepared["design_id"],
            "segment_index": prepared["segment_index"],
            "segment_name": prepared["segment_name"],
            "step_count": prepared["step_count"],
            "transition_ids": prepared["transition_ids"],
            "used_predictions": prepared["used_predictions"],
            "freecad_returncode": completed.returncode,
            "freecad_stdout_tail": completed.stdout[-2000:],
            "freecad_stderr_tail": completed.stderr[-2000:],
        }
    )
    write_json(output_json, metrics)
    return metrics


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    executed = [row for row in results if row.get("executed")]
    valid = [row for row in executed if row.get("solid_valid")]
    volume_errors = [float(row["volume_rel_error"]) for row in executed if row.get("volume_rel_error") is not None]
    area_errors = [float(row["area_rel_error"]) for row in executed if row.get("area_rel_error") is not None]
    bbox_errors = [float(row["bbox_error"]) for row in executed if row.get("bbox_error") is not None]
    errors: dict[str, int] = {}
    for row in results:
        if row.get("error"):
            errors[str(row["error"])] = errors.get(str(row["error"]), 0) + 1

    def mean(values: list[float]) -> float | None:
        if not values:
            return None
        return sum(values) / len(values)

    return {
        "num_segments": len(results),
        "executed": len(executed),
        "solid_valid": len(valid),
        "execution_rate": len(executed) / max(len(results), 1),
        "solid_valid_rate": len(valid) / max(len(executed), 1),
        "mean_volume_rel_error": mean(volume_errors),
        "mean_area_rel_error": mean(area_errors),
        "mean_bbox_error": mean(bbox_errors),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/data1/LFM_data/cad_foundation_manifests/fusion360_test_inverse_dynamics.jsonl"),
    )
    parser.add_argument("--fusion-root", type=Path, default=Path("/data1/LFM_data/fusion_dataset/fusion_dataset/r1.0.1"))
    parser.add_argument("--predictions-jsonl", type=Path, default=None)
    parser.add_argument("--design-id", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/data1/LFM_data/cad_foundation_kernel_rollout"))
    parser.add_argument("--freecad-cmd", type=str, default=os.environ.get("FREECAD_CMD", "freecadcmd"))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--export-intermediate", action="store_true")
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    grouped = group_design_rows(rows, args.design_id)
    prediction_map = load_prediction_map(args.predictions_jsonl)
    segments: list[list[dict[str, Any]]] = []
    for design_rows in grouped.values():
        segments.extend(split_contiguous_segments(design_rows))
    if args.limit:
        segments = segments[: args.limit]

    summary_jsonl = args.out_dir / "rollout_metrics.jsonl"
    if summary_jsonl.exists():
        summary_jsonl.unlink()

    results: list[dict[str, Any]] = []
    for segment_index, segment in enumerate(tqdm(segments, desc="rollout_freecad_actions", dynamic_ncols=True)):
        metrics = evaluate_segment(
            segment=segment,
            prediction_map=prediction_map,
            fusion_root=args.fusion_root,
            out_dir=args.out_dir,
            segment_index=segment_index,
            export_intermediate=args.export_intermediate,
            freecad_cmd=args.freecad_cmd,
            timeout=args.timeout,
            no_run=args.no_run,
        )
        results.append(metrics)
        append_jsonl(summary_jsonl, metrics)

    summary = summarize(results)
    summary.update(
        {
            "manifest": args.manifest.as_posix(),
            "fusion_root": args.fusion_root.as_posix(),
            "predictions_jsonl": args.predictions_jsonl.as_posix() if args.predictions_jsonl is not None else None,
            "design_id": args.design_id,
            "out_dir": args.out_dir.as_posix(),
            "summary_jsonl": summary_jsonl.as_posix(),
        }
    )
    write_json(args.out_dir / "rollout_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


FREECAD_ROLLOUT_SCRIPT_TEMPLATE = r'''
import json
import math
import traceback

import FreeCAD as App
import Part


PAYLOAD = json.loads(__PAYLOAD_JSON_TEXT__)


def vec(data):
    return App.Vector(float(data.get("x", 0.0)), float(data.get("y", 0.0)), float(data.get("z", 0.0)))


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def param_value(param, default=0.0):
    if isinstance(param, dict) and param.get("value") is not None:
        return safe_float(param.get("value"), default)
    return default


def normalize(v):
    if v.Length < 1.0e-12:
        return App.Vector(0, 0, 1)
    return v.normalize()


def arc_midpoint(curve):
    center = vec(curve["center_point"])
    radius = safe_float(curve.get("radius"), 0.0)
    normal = normalize(vec(curve.get("normal") or {"x": 0, "y": 0, "z": 1}))
    reference = normalize(vec(curve.get("reference_vector") or {"x": 1, "y": 0, "z": 0}))
    tangent = normalize(normal.cross(reference))
    start_angle = safe_float(curve.get("start_angle"), 0.0)
    end_angle = safe_float(curve.get("end_angle"), 0.0)
    mid_angle = start_angle + 0.5 * (end_angle - start_angle)
    direction = math.cos(mid_angle) * reference + math.sin(mid_angle) * tangent
    return center + radius * direction


def edge_from_curve(curve):
    curve_type = curve.get("type")
    if curve_type == "Line3D":
        return Part.makeLine(vec(curve["start_point"]), vec(curve["end_point"]))
    if curve_type == "Circle3D":
        center = vec(curve["center_point"])
        normal = normalize(vec(curve.get("normal") or {"x": 0, "y": 0, "z": 1}))
        return Part.makeCircle(safe_float(curve.get("radius"), 0.0), center, normal)
    if curve_type == "Arc3D":
        return Part.Arc(vec(curve["start_point"]), arc_midpoint(curve), vec(curve["end_point"])).toShape()
    raise ValueError("unsupported_curve:" + str(curve_type))


def wire_from_loop(loop):
    edges = [edge_from_curve(curve) for curve in loop.get("profile_curves", [])]
    if not edges:
        raise ValueError("empty_profile_loop")
    return Part.Wire(edges)


def face_from_profile(profile):
    loops = profile.get("loops") or []
    outer = [loop for loop in loops if loop.get("is_outer", False)]
    inner = [loop for loop in loops if not loop.get("is_outer", False)]
    ordered = outer + inner if outer else loops
    wires = [wire_from_loop(loop) for loop in ordered]
    return Part.Face(wires)


def profile_normal(profile_specs):
    for profile in profile_specs:
        for loop in profile.get("loops") or []:
            for curve in loop.get("profile_curves") or []:
                normal = curve.get("normal")
                if isinstance(normal, dict):
                    return normalize(vec(normal))
    return App.Vector(0, 0, 1)


def extrude_tool(profile_specs, cad_action):
    extent_one = cad_action.get("extent_one") or {}
    distance = param_value(extent_one.get("distance"), 1.0)
    normal = profile_normal(profile_specs)
    direction = normal * distance
    solids = []
    for profile in profile_specs:
        face = face_from_profile(profile)
        solids.append(face.extrude(direction))
    if not solids:
        raise ValueError("no_profile_specs")
    if len(solids) == 1:
        return solids[0]
    result = solids[0]
    for solid in solids[1:]:
        result = result.fuse(solid)
    return result


def apply_operation(base, tool, operation):
    if operation == "CutFeatureOperation":
        return base.cut(tool)
    if operation == "JoinFeatureOperation":
        return base.fuse(tool)
    if operation == "IntersectFeatureOperation":
        return base.common(tool)
    if operation == "NewBodyFeatureOperation":
        return Part.Compound([base, tool])
    return Part.Compound([base, tool])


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


def bbox_error(a, b):
    keys = ["xmin", "ymin", "zmin", "xmax", "ymax", "zmax"]
    return math.sqrt(sum((a[key] - b[key]) ** 2 for key in keys))


def write_result(result):
    with open(PAYLOAD["output_json"], "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


try:
    doc = App.newDocument("KernelRollout")
    shape = Part.Shape()
    shape.read(PAYLOAD["initial_step"])
    if shape.isNull():
        raise ValueError("Base shape is null")

    step_metrics = []
    for step in PAYLOAD["steps"]:
        try:
            tool = extrude_tool(step["profile_specs"], step["cad_action"])
            shape = apply_operation(shape, tool, step["operation"])
            if step.get("intermediate_step"):
                shape.exportStep(step["intermediate_step"])
            step_metrics.append(
                {
                    "step_index": step["step_index"],
                    "transition_id": step["transition_id"],
                    "operation": step["operation"],
                    "extent_type": step["extent_type"],
                    "solid_valid": bool(shape.isValid()),
                    "volume": safe_float(shape.Volume),
                    "area": safe_float(shape.Area),
                    "bbox": bbox_tuple(shape),
                }
            )
        except Exception as step_exc:
            write_result(
                {
                    "executed": False,
                    "failed_step_index": step["step_index"],
                    "failed_transition_id": step["transition_id"],
                    "error_type": type(step_exc).__name__,
                    "error": str(step_exc),
                    "traceback": traceback.format_exc(),
                    "step_metrics": step_metrics,
                }
            )
            raise

    shape.exportStep(PAYLOAD["output_step"])
    result_bbox = bbox_tuple(shape)
    metrics = {
        "executed": True,
        "solid_valid": bool(shape.isValid()),
        "volume": safe_float(shape.Volume),
        "area": safe_float(shape.Area),
        "bbox": result_bbox,
        "output_step": PAYLOAD["output_step"],
        "initial_step": PAYLOAD["initial_step"],
        "final_target_step": PAYLOAD.get("final_target_step"),
        "step_metrics": step_metrics,
    }

    target_path = PAYLOAD.get("final_target_step")
    if target_path:
        target = Part.Shape()
        target.read(target_path)
        target_bbox = bbox_tuple(target)
        volume_denom = max(abs(safe_float(target.Volume)), 1.0e-8)
        area_denom = max(abs(safe_float(target.Area)), 1.0e-8)
        metrics.update(
            {
                "target_valid": bool(target.isValid()),
                "target_volume": safe_float(target.Volume),
                "target_area": safe_float(target.Area),
                "volume_rel_error": abs(safe_float(shape.Volume) - safe_float(target.Volume)) / volume_denom,
                "area_rel_error": abs(safe_float(shape.Area) - safe_float(target.Area)) / area_denom,
                "bbox_error": bbox_error(result_bbox, target_bbox),
                "target_bbox": target_bbox,
            }
        )

    write_result(metrics)
except Exception as exc:
    if not PAYLOAD.get("output_json"):
        raise
    try:
        with open(PAYLOAD["output_json"], "r", encoding="utf-8") as f:
            existing = json.load(f)
    except Exception:
        existing = {}
    if not existing:
        write_result(
            {
                "executed": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
    raise
finally:
    try:
        App.closeDocument("KernelRollout")
    except Exception:
        pass
'''


if __name__ == "__main__":
    main()
