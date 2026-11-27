"""Batch-evaluate CAD actions with FreeCAD/OpenCascade."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from tqdm import tqdm

from cad_foundation.kernel.evaluate_freecad_action import load_jsonl_row, sample_step_path
from cad_foundation.kernel.freecad_renderer import (
    find_profile_specs,
    load_json,
    render_freecad_eval_script,
    unsupported_curve_types,
)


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
    predictions: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        predictions[row["transition_id"]] = row
    return predictions


def action_from_prediction(row: dict[str, Any], prediction: dict[str, Any] | None) -> dict[str, Any]:
    if prediction is None:
        return row["cad_action"]
    return prediction.get("predicted_cad_action") or prediction.get("cad_action") or row["cad_action"]


def run_freecad(freecad_cmd: str, script_path: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [freecad_cmd, script_path.as_posix()],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def evaluate_one(
    *,
    row: dict[str, Any],
    cad_action: dict[str, Any],
    fusion_root: Path,
    out_root: Path,
    freecad_cmd: str,
    timeout: int,
    no_run: bool,
    tessellation_tolerance: float,
    point_sample_count: int,
) -> dict[str, Any]:
    design_id = row["design_id"]
    eval_id = row["transition_id"]
    out_dir = out_root / eval_id
    out_dir.mkdir(parents=True, exist_ok=True)

    design_json = fusion_root / "reconstruction" / f"{design_id}.json"
    current_step = sample_step_path(fusion_root, row["state_t_sample_id"])
    target_step = sample_step_path(fusion_root, row["state_next_sample_id"])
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
        "operation": cad_action.get("operation"),
        "extent_type": cad_action.get("extent_type"),
    }

    if not design_json.exists():
        summary.update({"executed": False, "error": f"missing_design_json:{design_json}"})
        write_json(output_json, summary)
        return summary
    if not current_step.exists():
        summary.update({"executed": False, "error": f"missing_current_step:{current_step}"})
        write_json(output_json, summary)
        return summary
    target_for_eval: Path | None = target_step if target_step.exists() else None

    design_data = load_json(design_json)
    profile_specs = find_profile_specs(design_data, cad_action)
    unsupported = unsupported_curve_types(profile_specs)
    profile_source = str(profile_specs[0].get("source", "fusion_reference")) if profile_specs else None
    summary.update(
        {
            "profile_count": len(profile_specs),
            "profile_source": profile_source,
            "unsupported_curve_types": unsupported,
        }
    )
    if not profile_specs:
        summary.update({"executed": False, "error": "missing_profile_specs"})
        write_json(output_json, summary)
        return summary
    if unsupported:
        summary.update({"executed": False, "error": "unsupported_profile_curves"})
        write_json(output_json, summary)
        return summary

    script = render_freecad_eval_script(
        current_step=current_step,
        target_step=target_for_eval,
        output_step=output_step,
        output_json=output_json,
        cad_action=cad_action,
        profile_specs=profile_specs,
        tessellation_tolerance=tessellation_tolerance,
        point_sample_count=point_sample_count,
    )
    script_path.write_text(script, encoding="utf-8")

    if no_run:
        summary.update({"executed": False, "rendered_only": True})
        write_json(output_json, summary)
        return summary

    completed = run_freecad(freecad_cmd, script_path, timeout)
    metrics = load_json(output_json) if output_json.exists() else {}
    metrics.update(
        {
            "transition_id": eval_id,
            "design_id": design_id,
            "operation": cad_action.get("operation"),
            "extent_type": cad_action.get("extent_type"),
            "profile_count": len(profile_specs),
            "profile_source": profile_source,
            "unsupported_curve_types": unsupported,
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
    point_chamfer = [float(row["point_chamfer"]) for row in executed if row.get("point_chamfer") is not None]
    point_chamfer_norm = [
        float(row["point_chamfer_norm"]) for row in executed if row.get("point_chamfer_norm") is not None
    ]
    point_hausdorff = [float(row["point_hausdorff"]) for row in executed if row.get("point_hausdorff") is not None]
    point_hausdorff_norm = [
        float(row["point_hausdorff_norm"]) for row in executed if row.get("point_hausdorff_norm") is not None
    ]
    point_fscore_1pct = [
        float(row["point_fscore_1pct"]) for row in executed if row.get("point_fscore_1pct") is not None
    ]
    point_fscore_2pct = [
        float(row["point_fscore_2pct"]) for row in executed if row.get("point_fscore_2pct") is not None
    ]
    errors: dict[str, int] = {}
    profile_sources: dict[str, int] = {}
    for row in results:
        if row.get("error"):
            errors[str(row["error"])] = errors.get(str(row["error"]), 0) + 1
        if row.get("profile_source"):
            profile_sources[str(row["profile_source"])] = profile_sources.get(str(row["profile_source"]), 0) + 1

    def mean(values: list[float]) -> float | None:
        if not values:
            return None
        return sum(values) / len(values)

    def percentile(values: list[float], q: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
        return ordered[index]

    def metric_summary(values: list[float]) -> dict[str, float | int | None]:
        return {
            "count": len(values),
            "mean": mean(values),
            "p50": percentile(values, 0.5),
            "p90": percentile(values, 0.9),
        }

    return {
        "num_rows": len(results),
        "executed": len(executed),
        "solid_valid": len(valid),
        "execution_rate": len(executed) / max(len(results), 1),
        "solid_valid_rate": len(valid) / max(len(executed), 1),
        "mean_volume_rel_error": mean(volume_errors),
        "mean_area_rel_error": mean(area_errors),
        "mean_bbox_error": mean(bbox_errors),
        "volume_rel_error": metric_summary(volume_errors),
        "area_rel_error": metric_summary(area_errors),
        "bbox_error": metric_summary(bbox_errors),
        "point_chamfer": metric_summary(point_chamfer),
        "point_chamfer_norm": metric_summary(point_chamfer_norm),
        "point_hausdorff": metric_summary(point_hausdorff),
        "point_hausdorff_norm": metric_summary(point_hausdorff_norm),
        "point_fscore_1pct": metric_summary(point_fscore_1pct),
        "point_fscore_2pct": metric_summary(point_fscore_2pct),
        "profile_sources": profile_sources,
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
    parser.add_argument("--out-dir", type=Path, default=Path("/data1/LFM_data/cad_foundation_kernel_eval_batch"))
    parser.add_argument("--freecad-cmd", type=str, default=os.environ.get("FREECAD_CMD", "freecadcmd"))
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--transition-id", type=str, default=None)
    parser.add_argument("--summary-jsonl", type=Path, default=None)
    parser.add_argument("--tessellation-tolerance", type=float, default=0.5)
    parser.add_argument("--point-sample-count", type=int, default=1024)
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args()

    if args.transition_id is not None:
        rows = [load_jsonl_row(args.manifest, transition_id=args.transition_id)]
    else:
        rows = load_jsonl(args.manifest)
        if args.start_index:
            rows = rows[args.start_index :]
        if args.limit:
            rows = rows[: args.limit]

    prediction_map = load_prediction_map(args.predictions_jsonl)
    summary_jsonl = args.summary_jsonl or args.out_dir / "batch_metrics.jsonl"
    if summary_jsonl.exists():
        summary_jsonl.unlink()

    results: list[dict[str, Any]] = []
    for row in tqdm(rows, desc="evaluate_freecad_actions", dynamic_ncols=True):
        prediction = prediction_map.get(row["transition_id"])
        cad_action = action_from_prediction(row, prediction)
        metrics = evaluate_one(
            row=row,
            cad_action=cad_action,
            fusion_root=args.fusion_root,
            out_root=args.out_dir,
            freecad_cmd=args.freecad_cmd,
            timeout=args.timeout,
            no_run=args.no_run,
            tessellation_tolerance=args.tessellation_tolerance,
            point_sample_count=args.point_sample_count,
        )
        metrics["used_prediction"] = prediction is not None
        results.append(metrics)
        append_jsonl(summary_jsonl, metrics)

    summary = summarize(results)
    summary.update(
        {
            "manifest": args.manifest.as_posix(),
            "fusion_root": args.fusion_root.as_posix(),
            "predictions_jsonl": args.predictions_jsonl.as_posix() if args.predictions_jsonl is not None else None,
            "out_dir": args.out_dir.as_posix(),
            "summary_jsonl": summary_jsonl.as_posix(),
        }
    )
    write_json(args.out_dir / "batch_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
