"""Evaluate Fusion reference and point-delta extrusion oracles.

``reference`` mode validates the existing Fusion profile/FreeCAD execution
chain. ``point`` mode fits a primitive outer profile from dense change masks.
The distinction is explicit in every result so GT-profile execution cannot be
mistaken for point-only parameter recovery.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
from typing import Any

import numpy as np

from cad_foundation.kernel.freecad_renderer import (
    find_profile_specs,
    load_json,
    render_freecad_eval_script,
    unsupported_curve_types,
)
from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.point_delta import (
    load_change_supervision,
    load_surface_points,
    solve_primitive_extrusion,
)

FUSION_CENTIMETER_TO_STEP_MILLIMETER = 10.0


def _finite(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _gt_distance(row: dict[str, Any]) -> float | None:
    theta = (row.get("target_action") or {}).get("theta") or {}
    return _finite(theta.get("distance_one"))


def _fusion_action_to_step_units(action: dict[str, Any]) -> dict[str, Any]:
    converted = copy.deepcopy(action)
    for extent_name, parameter_name in (
        ("extent_one", "distance"),
        ("extent_two", "distance"),
        ("start_extent", "offset"),
    ):
        extent = converted.get(extent_name)
        parameter = extent.get(parameter_name) if isinstance(extent, dict) else None
        if not isinstance(parameter, dict) or parameter.get("value") is None:
            continue
        parameter["value"] = (
            float(parameter["value"]) * FUSION_CENTIMETER_TO_STEP_MILLIMETER
        )
        parameter["unit"] = "mm"
    return converted


def _fusion_profiles_to_step_units(
    profile_specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    converted = copy.deepcopy(profile_specs)
    point_keys = {"origin", "start_point", "end_point", "center_point", "mid_point"}
    length_keys = {"radius", "major_radius", "minor_radius"}

    def visit(value: Any, parent_key: str | None = None) -> None:
        if isinstance(value, dict):
            if parent_key in point_keys and all(key in value for key in ("x", "y", "z")):
                for coordinate in ("x", "y", "z"):
                    value[coordinate] = (
                        float(value[coordinate]) * FUSION_CENTIMETER_TO_STEP_MILLIMETER
                    )
                return
            for key, child in value.items():
                if key in length_keys and isinstance(child, (int, float)):
                    value[key] = float(child) * FUSION_CENTIMETER_TO_STEP_MILLIMETER
                else:
                    visit(child, key)
        elif isinstance(value, list):
            for child in value:
                visit(child, parent_key)

    visit(converted)
    return converted


def _gt_axis(row: dict[str, Any]) -> np.ndarray | None:
    geometry = (row.get("target_action") or {}).get("geometry") or {}
    values = [
        _finite(geometry.get("sketch_normal_x")),
        _finite(geometry.get("sketch_normal_y")),
        _finite(geometry.get("sketch_normal_z")),
    ]
    if any(value is None for value in values):
        return None
    axis = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm > 1.0e-12 else None


def _render_and_execute(
    *,
    freecad_cmd: str,
    timeout: int,
    row: dict[str, Any],
    profile_specs: list[dict[str, Any]],
    cad_action: dict[str, Any],
    output_dir: Path,
    tessellation_tolerance: float,
    point_sample_count: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    script_path = output_dir / "execute.py"
    output_step = output_dir / "result.step"
    output_json = output_dir / "metrics.json"
    output_points = output_dir / "points.json"
    script_path.write_text(
        render_freecad_eval_script(
            current_step=Path(row["current"]["step_path"]),
            target_step=Path(row["next"]["step_path"]),
            output_step=output_step,
            output_json=output_json,
            output_points_json=output_points,
            cad_action=cad_action,
            profile_specs=profile_specs,
            tessellation_tolerance=tessellation_tolerance,
            point_sample_count=point_sample_count,
        ),
        encoding="utf-8",
    )
    try:
        completed = subprocess.run(
            [freecad_cmd, script_path.as_posix()],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "executed": False,
            "solid_valid": False,
            "error": f"{type(exc).__name__}:{exc}",
        }
    metrics = {}
    if output_json.exists():
        try:
            metrics = json.loads(output_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metrics = {}
    metrics.update({
        "freecad_returncode": completed.returncode,
        "freecad_stdout_tail": completed.stdout[-1000:],
        "freecad_stderr_tail": completed.stderr[-1000:],
    })
    return metrics


def _evaluate_row(
    row: dict[str, Any],
    *,
    fusion_root: Path,
    output_root: Path,
    mode: str,
    execute: bool,
    freecad_cmd: str,
    timeout: int,
    tessellation_tolerance: float,
    point_sample_count: int,
) -> dict[str, Any]:
    sample_id = str(row["sample_id"])
    result: dict[str, Any] = {
        "schema": "cad_vla.fusion_point_delta_oracle_result.v1",
        "sample_id": sample_id,
        "design_id": row.get("design_id"),
        "operation": (row.get("macro_action") or {}).get("operation"),
        "extent_type": (row.get("macro_action") or {}).get("extent_type"),
    }
    target_action = (row.get("target_action") or {}).get("cad_action") or {}

    if mode in {"point", "both"}:
        try:
            current = load_surface_points(Path(row["current"]["surface_point_path"]))
            next_state = load_surface_points(Path(row["next"]["surface_point_path"]))
            change = load_change_supervision(Path(row["change_supervision_path"]))
            primitive = solve_primitive_extrusion(
                current,
                next_state,
                change,
                operation=str(result["operation"]),
            )
            gt_distance = _gt_distance(row)
            gt_distance_step = (
                abs(gt_distance) * FUSION_CENTIMETER_TO_STEP_MILLIMETER
                if gt_distance is not None
                else None
            )
            gt_axis = _gt_axis(row)
            point_result: dict[str, Any] = {
                "solved": True,
                "primitive": primitive.primitive,
                "distance_step_mm": primitive.distance,
                "distance_fusion_cm": (
                    primitive.distance / FUSION_CENTIMETER_TO_STEP_MILLIMETER
                ),
                "axis": primitive.axis.tolist(),
                "diagnostics": primitive.diagnostics,
                "profile_specs": primitive.profile_specs,
                "cad_action": primitive.cad_action(
                    str(result["operation"]),
                    str(result["extent_type"]),
                ),
                "gt_distance_fusion_cm": gt_distance,
                "gt_distance_step_mm": gt_distance_step,
            }
            if gt_distance_step is not None:
                point_result["distance_absolute_error_step_mm"] = abs(
                    primitive.distance - gt_distance_step
                )
                point_result["distance_relative_error"] = abs(
                    primitive.distance - gt_distance_step
                ) / max(gt_distance_step, 1.0e-8)
            if gt_axis is not None:
                point_result["axis_abs_cosine"] = abs(float(np.dot(primitive.axis, gt_axis)))
            if execute:
                point_result["execution"] = _render_and_execute(
                    freecad_cmd=freecad_cmd,
                    timeout=timeout,
                    row=row,
                    profile_specs=primitive.profile_specs,
                    cad_action=point_result["cad_action"],
                    output_dir=output_root / sample_id / "point",
                    tessellation_tolerance=tessellation_tolerance,
                    point_sample_count=point_sample_count,
                )
            result["point_oracle"] = point_result
        except Exception as exc:
            result["point_oracle"] = {
                "solved": False,
                "error": f"{type(exc).__name__}:{exc}",
            }

    if mode in {"reference", "both"}:
        try:
            design_json = fusion_root / "reconstruction" / f"{row['design_id']}.json"
            design_data = load_json(design_json)
            profiles = find_profile_specs(design_data, target_action)
            unsupported = unsupported_curve_types(profiles)
            reference: dict[str, Any] = {
                "solved": bool(profiles) and not unsupported,
                "profile_count": len(profiles),
                "unsupported_curve_types": unsupported,
            }
            if execute and reference["solved"]:
                step_profiles = _fusion_profiles_to_step_units(profiles)
                step_action = _fusion_action_to_step_units(target_action)
                reference["execution"] = _render_and_execute(
                    freecad_cmd=freecad_cmd,
                    timeout=timeout,
                    row=row,
                    profile_specs=step_profiles,
                    cad_action=step_action,
                    output_dir=output_root / sample_id / "reference",
                    tessellation_tolerance=tessellation_tolerance,
                    point_sample_count=point_sample_count,
                )
                reference["length_scale_to_step"] = FUSION_CENTIMETER_TO_STEP_MILLIMETER
            result["reference_oracle"] = reference
        except Exception as exc:
            result["reference_oracle"] = {
                "solved": False,
                "error": f"{type(exc).__name__}:{exc}",
            }
    return result


def _median(results: list[dict[str, Any]], path: tuple[str, ...]) -> float | None:
    values = []
    for result in results:
        current: Any = result
        for key in path:
            current = current.get(key) if isinstance(current, dict) else None
        value = _finite(current)
        if value is not None:
            values.append(value)
    return statistics.median(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--mode", choices=("point", "reference", "both"), default="both")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--freecad-cmd", type=str, default=os.environ.get("FREECAD_CMD", "freecadcmd"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--tessellation-tolerance", type=float, default=0.2)
    parser.add_argument("--point-sample-count", type=int, default=2048)
    args = parser.parse_args()

    rows = []
    for row in iter_jsonl(args.manifest.resolve()):
        rows.append(row)
        if args.limit > 0 and len(rows) >= args.limit:
            break
    kwargs = {
        "fusion_root": args.fusion_root.resolve(),
        "output_root": args.output_root.resolve(),
        "mode": str(args.mode),
        "execute": bool(args.execute),
        "freecad_cmd": str(args.freecad_cmd),
        "timeout": int(args.timeout),
        "tessellation_tolerance": float(args.tessellation_tolerance),
        "point_sample_count": int(args.point_sample_count),
    }
    if int(args.workers) <= 1:
        results = [_evaluate_row(row, **kwargs) for row in rows]
    else:
        with ThreadPoolExecutor(max_workers=int(args.workers)) as executor:
            results = list(executor.map(lambda row: _evaluate_row(row, **kwargs), rows))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(args.out)

    operations = Counter(str(result.get("operation")) for result in results)
    point_solved = sum(bool((result.get("point_oracle") or {}).get("solved")) for result in results)
    reference_solved = sum(bool((result.get("reference_oracle") or {}).get("solved")) for result in results)
    point_executed = sum(
        bool(((result.get("point_oracle") or {}).get("execution") or {}).get("executed"))
        for result in results
    )
    reference_executed = sum(
        bool(((result.get("reference_oracle") or {}).get("execution") or {}).get("executed"))
        for result in results
    )
    summary = {
        "schema": "cad_vla.fusion_point_delta_oracle_summary.v1",
        "manifest": args.manifest.resolve().as_posix(),
        "results": args.out.resolve().as_posix(),
        "rows": len(results),
        "mode": args.mode,
        "execute": bool(args.execute),
        "operations": dict(operations),
        "point_solved": point_solved,
        "point_solve_rate": point_solved / max(len(results), 1),
        "reference_solved": reference_solved,
        "reference_solve_rate": reference_solved / max(len(results), 1),
        "point_executed": point_executed,
        "reference_executed": reference_executed,
        "median_distance_relative_error": _median(
            results,
            ("point_oracle", "distance_relative_error"),
        ),
        "median_axis_abs_cosine": _median(
            results,
            ("point_oracle", "axis_abs_cosine"),
        ),
        "median_point_chamfer_norm": _median(
            results,
            ("point_oracle", "execution", "point_chamfer_norm"),
        ),
        "median_reference_chamfer_norm": _median(
            results,
            ("reference_oracle", "execution", "point_chamfer_norm"),
        ),
    }
    summary_path = args.summary or args.out.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
