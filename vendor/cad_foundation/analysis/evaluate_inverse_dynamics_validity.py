"""Lightweight validity metrics for inverse-dynamics CAD action predictions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from cad_foundation.data.inverse_dynamics_dataset import COUNT_KEYS, PROFILE_BBOX_LOCAL_KEYS, PROFILE_CURVE_PARAM_KEYS


def load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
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


def finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def prediction_action(row: dict[str, Any]) -> dict[str, Any]:
    action = row.get("predicted_cad_action") or row.get("cad_action") or {}
    return action if isinstance(action, dict) else {}


def is_valid_ir(row: dict[str, Any]) -> bool:
    action = prediction_action(row)
    if not action:
        return False
    if not action.get("action_type") or not action.get("operation") or not action.get("extent_type"):
        return False
    extent_one = action.get("extent_one") or {}
    distance = (extent_one.get("distance") or {}).get("value")
    taper_angle = (extent_one.get("taper_angle") or {}).get("value")
    return finite_number(distance) and finite_number(taper_angle)


def point_from_curve(curve: dict[str, Any], key: str) -> tuple[float, float, float] | None:
    point = curve.get(key)
    if not isinstance(point, dict):
        return None
    try:
        return (float(point["x"]), float(point["y"]), float(point["z"]))
    except (KeyError, TypeError, ValueError):
        return None


def dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((a[idx] - b[idx]) ** 2 for idx in range(3)))


def predicted_action_curves(row: dict[str, Any]) -> list[dict[str, Any]]:
    action = prediction_action(row)
    curves = ((action.get("profile") or {}).get("curves") or [])
    return [curve for curve in curves if isinstance(curve, dict)]


def profile_closed(row: dict[str, Any], tolerance: float) -> bool | None:
    curves = predicted_action_curves(row)
    active = [curve for curve in curves if curve.get("type") not in {None, "<none>"}]
    if not active:
        return None
    if all(curve.get("type") == "Circle3D" and finite_number(curve.get("radius")) for curve in active):
        return True
    endpoints: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for curve in active:
        curve_type = curve.get("type")
        if curve_type not in {"Line3D", "Arc3D"}:
            continue
        start = point_from_curve(curve, "start_point")
        end = point_from_curve(curve, "end_point")
        if start is None or end is None:
            return False
        endpoints.append((start, end))
    if len(endpoints) < 2:
        return False
    for (_, previous_end), (next_start, _) in zip(endpoints, endpoints[1:]):
        if dist(previous_end, next_start) > tolerance:
            return False
    return dist(endpoints[-1][1], endpoints[0][0]) <= tolerance


def label_accuracy(rows: list[dict[str, Any]], key: str) -> tuple[int, int]:
    correct = 0
    total = 0
    for row in rows:
        item = (row.get("labels") or {}).get(key) or {}
        if item.get("correct") is None:
            continue
        correct += int(bool(item.get("correct")))
        total += 1
    return correct, total


def curve_type_accuracy(rows: list[dict[str, Any]]) -> tuple[int, int]:
    correct = 0
    total = 0
    for row in rows:
        for curve in row.get("profile_curves") or []:
            if not curve.get("valid_gt"):
                continue
            type_report = curve.get("type") or {}
            if type_report.get("correct") is None:
                continue
            correct += int(bool(type_report.get("correct")))
            total += 1
    return correct, total


def count_accuracy(rows: list[dict[str, Any]]) -> tuple[int, int]:
    correct = 0
    total = 0
    for row in rows:
        counts = row.get("counts") or {}
        if counts:
            for key in COUNT_KEYS:
                report = counts.get(key) or {}
                if report.get("correct") is None:
                    continue
                correct += int(bool(report.get("correct")))
                total += 1
            continue
        geometry = row.get("geometry") or {}
        for key in COUNT_KEYS:
            report = geometry.get(key) or {}
            if report.get("valid_gt") and report.get("abs_error") is not None:
                correct += int(round(float(report.get("pred", 0.0))) == round(float(report.get("gt", 0.0))))
                total += 1
    return correct, total


def curve_param_mae(rows: list[dict[str, Any]]) -> tuple[float, int]:
    total_error = 0.0
    total = 0
    for row in rows:
        for curve in row.get("profile_curves") or []:
            for group in ("params_local", "params"):
                params = curve.get(group) or {}
                group_total = 0
                for key, report in params.items():
                    if group == "params" and key not in PROFILE_CURVE_PARAM_KEYS:
                        continue
                    if report.get("valid_gt") and report.get("abs_error") is not None:
                        total_error += float(report["abs_error"])
                        total += 1
                        group_total += 1
                if group_total:
                    break
    return total_error, total


def bbox_improve_summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    improved = 0
    compared = 0
    gate_values: list[float] = []
    delta_values: list[float] = []
    feature_bbox_errors: list[float] = []
    for row in rows:
        prior = (row.get("geometry_prior") or {}).get("profile_bbox_prior") or {}
        final = (row.get("geometry_prior") or {}).get("profile_bbox_final") or {}
        feature_bbox = (row.get("geometry_prior") or {}).get("feature_bbox_from_curves") or {}
        prior_errors = [
            float(prior[key]["abs_error"])
            for key in PROFILE_BBOX_LOCAL_KEYS
            if (prior.get(key) or {}).get("valid_gt") and (prior.get(key) or {}).get("abs_error") is not None
        ]
        final_errors = [
            float(final[key]["abs_error"])
            for key in PROFILE_BBOX_LOCAL_KEYS
            if (final.get(key) or {}).get("valid_gt") and (final.get(key) or {}).get("abs_error") is not None
        ]
        if prior_errors and final_errors:
            compared += 1
            improved += int(sum(final_errors) / len(final_errors) <= sum(prior_errors) / len(prior_errors))
        feature_errors = [
            float(feature_bbox[key]["abs_error"])
            for key in PROFILE_BBOX_LOCAL_KEYS
            if (feature_bbox.get(key) or {}).get("valid_gt")
            and (feature_bbox.get(key) or {}).get("abs_error") is not None
        ]
        if feature_errors:
            feature_bbox_errors.append(sum(feature_errors) / len(feature_errors))
        gate = (row.get("geometry_prior") or {}).get("profile_bbox_gate")
        if isinstance(gate, dict):
            gate_values.extend(float(value) for value in gate.values() if value is not None)
        delta = (row.get("geometry_prior") or {}).get("profile_bbox_delta")
        if isinstance(delta, dict):
            delta_values.extend(abs(float(value)) for value in delta.values() if value is not None)
    return {
        "bbox_final_improve_rate": improved / max(compared, 1),
        "bbox_final_improve_count": compared,
        "bbox_gate_mean": mean(gate_values) or 0.0,
        "bbox_delta_abs_mean": mean(delta_values) or 0.0,
        "feature_bbox_from_curves_mae": mean(feature_bbox_errors) or 0.0,
        "feature_bbox_from_curves_count": len(feature_bbox_errors),
    }


def same_loop_pair_summary(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    correct = 0
    total = 0
    tp = fp = fn = 0
    for row in rows:
        curves = row.get("profile_curves") or []
        valid = [
            idx
            for idx, curve in enumerate(curves)
            if ((curve.get("loop_id") or {}).get("valid_gt") and (curve.get("loop_id") or {}).get("gt") is not None)
        ]
        for left_pos, left_idx in enumerate(valid):
            for right_idx in valid[left_pos + 1 :]:
                left = curves[left_idx].get("loop_id") or {}
                right = curves[right_idx].get("loop_id") or {}
                gt_same = int(left.get("gt")) == int(right.get("gt"))
                pred_same = (
                    left.get("pred") is not None
                    and right.get("pred") is not None
                    and int(left.get("pred")) == int(right.get("pred"))
                )
                correct += int(gt_same == pred_same)
                total += 1
                tp += int(gt_same and pred_same)
                fp += int((not gt_same) and pred_same)
                fn += int(gt_same and not pred_same)
    return {
        "same_loop_pair_acc": correct / max(total, 1),
        "same_loop_pair_f1": 2.0 * tp / max(2 * tp + fp + fn, 1),
        "same_loop_pair_count": total,
    }


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def execution_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "api_execution_rate": None,
            "solid_generation_rate": None,
            "mean_geometry_distance": None,
            "mean_bbox_error": None,
            "mean_chamfer": None,
        }
    executed = [row for row in rows if row.get("executed")]
    solid = [row for row in executed if row.get("solid_valid")]
    geometry_values = [
        float(row[key])
        for row in executed
        for key in ("geometry_distance", "volume_rel_error", "area_rel_error")
        if row.get(key) is not None
    ]
    bbox_values = [float(row["bbox_error"]) for row in executed if row.get("bbox_error") is not None]
    chamfer_values = [
        float(row[key])
        for row in executed
        for key in ("chamfer", "point_chamfer", "decoded_chamfer")
        if row.get(key) is not None
    ]
    return {
        "api_execution_rate": len(executed) / max(len(rows), 1),
        "solid_generation_rate": len(solid) / max(len(executed), 1),
        "mean_geometry_distance": mean(geometry_values),
        "mean_bbox_error": mean(bbox_values),
        "mean_chamfer": mean(chamfer_values),
    }


def summarize(predictions: list[dict[str, Any]], kernel_rows: list[dict[str, Any]], closure_tolerance: float) -> dict[str, Any]:
    valid_ir_count = sum(1 for row in predictions if is_valid_ir(row))
    closure_values = [profile_closed(row, closure_tolerance) for row in predictions]
    closure_known = [value for value in closure_values if value is not None]
    op_correct, op_total = label_accuracy(predictions, "operation")
    curve_correct, curve_total = curve_type_accuracy(predictions)
    count_correct, count_total = count_accuracy(predictions)
    curve_error, curve_error_count = curve_param_mae(predictions)
    summary = {
        "num_predictions": len(predictions),
        "valid_ir_rate": valid_ir_count / max(len(predictions), 1),
        "profile_closed_rate": sum(1 for value in closure_known if value) / max(len(closure_known), 1),
        "profile_closed_count": len(closure_known),
        "operation_accuracy": op_correct / max(op_total, 1),
        "operation_count": op_total,
        "curve_type_accuracy": curve_correct / max(curve_total, 1),
        "curve_type_count": curve_total,
        "curve_count_accuracy": count_correct / max(count_total, 1),
        "curve_count_eval_count": count_total,
        "curve_param_mae": curve_error / max(curve_error_count, 1),
        "curve_param_count": curve_error_count,
    }
    summary.update(bbox_improve_summary(predictions))
    summary.update(same_loop_pair_summary(predictions))
    summary.update(execution_summary(kernel_rows))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--kernel-metrics-jsonl", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--closure-tolerance", type=float, default=1.0e-3)
    args = parser.parse_args()

    predictions = load_jsonl(args.predictions_jsonl)
    kernel_rows = load_jsonl(args.kernel_metrics_jsonl)
    report = summarize(predictions, kernel_rows, args.closure_tolerance)
    report.update(
        {
            "predictions_jsonl": args.predictions_jsonl.as_posix(),
            "kernel_metrics_jsonl": args.kernel_metrics_jsonl.as_posix()
            if args.kernel_metrics_jsonl is not None
            else None,
            "closure_tolerance": args.closure_tolerance,
        }
    )
    write_json(args.out_json, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
