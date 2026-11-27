"""Diagnose type/topology error propagation into continuous CAD geometry."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

PROFILE_CURVE_PARAM_LOCAL_KEYS = [
    "start_u",
    "start_v",
    "end_u",
    "end_v",
    "center_u",
    "center_v",
    "radius",
]

FIELD_GROUPS = {
    "start": ["start_u", "start_v"],
    "end": ["end_u", "end_v"],
    "center": ["center_u", "center_v"],
    "radius": ["radius"],
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 0.0


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def local_point(curve: dict[str, Any], prefix: str) -> tuple[float, float] | None:
    params = curve.get("params_local") or {}
    u = safe_float((params.get(f"{prefix}_u") or {}).get("pred"))
    v = safe_float((params.get(f"{prefix}_v") or {}).get("pred"))
    if u is None or v is None:
        return None
    return u, v


def endpoint_distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return float(math.sqrt((left[0] - right[0]) ** 2 + (left[1] - right[1]) ** 2))


def summarize_prediction_file(path: Path, name: str) -> dict[str, Any]:
    rows = load_jsonl(path)
    local_errors: list[float] = []
    errors_by_type: dict[str, list[float]] = {}
    errors_by_field: dict[str, list[float]] = {key: [] for key in PROFILE_CURVE_PARAM_LOCAL_KEYS}
    errors_by_group: dict[str, list[float]] = {key: [] for key in FIELD_GROUPS}

    valid_tp = valid_fp = valid_fn = valid_tn = 0
    type_correct = type_total = 0
    next_correct = next_total = 0
    same_loop_tp = same_loop_fp = same_loop_fn = same_loop_correct = same_loop_total = 0
    endpoint_values: list[float] = []

    for row in rows:
        curves = row.get("profile_curves") or []
        for curve in curves:
            valid_report = curve.get("valid") or {}
            pred_valid = bool(valid_report.get("pred"))
            gt_valid = bool(valid_report.get("gt"))
            valid_tp += int(pred_valid and gt_valid)
            valid_fp += int(pred_valid and not gt_valid)
            valid_fn += int((not pred_valid) and gt_valid)
            valid_tn += int((not pred_valid) and not gt_valid)

            if gt_valid:
                type_report = curve.get("type") or {}
                if type_report.get("gt") is not None:
                    type_total += 1
                    type_correct += int(bool(type_report.get("correct")))
                gt_type = str(type_report.get("gt") or "<none>")
                for key in PROFILE_CURVE_PARAM_LOCAL_KEYS:
                    value = safe_float(((curve.get("params_local") or {}).get(key) or {}).get("abs_error"))
                    if value is None:
                        continue
                    local_errors.append(value)
                    errors_by_type.setdefault(gt_type, []).append(value)
                    errors_by_field[key].append(value)
                    for group, group_keys in FIELD_GROUPS.items():
                        if key in group_keys:
                            errors_by_group[group].append(value)

            next_report = curve.get("next_curve") or {}
            if next_report.get("valid_gt"):
                next_total += 1
                next_correct += int(bool(next_report.get("correct")))

        valid_loop_indices = [
            idx
            for idx, curve in enumerate(curves)
            if (curve.get("loop_id") or {}).get("valid_gt") and (curve.get("loop_id") or {}).get("gt") is not None
        ]
        for pos, left_idx in enumerate(valid_loop_indices):
            for right_idx in valid_loop_indices[pos + 1 :]:
                left_loop = curves[left_idx].get("loop_id") or {}
                right_loop = curves[right_idx].get("loop_id") or {}
                gt_same = int(left_loop.get("gt")) == int(right_loop.get("gt"))
                pred_same = (
                    left_loop.get("pred") is not None
                    and right_loop.get("pred") is not None
                    and int(left_loop.get("pred")) == int(right_loop.get("pred"))
                )
                same_loop_correct += int(gt_same == pred_same)
                same_loop_total += 1
                same_loop_tp += int(gt_same and pred_same)
                same_loop_fp += int((not gt_same) and pred_same)
                same_loop_fn += int(gt_same and not pred_same)

        for curve in curves:
            next_report = curve.get("next_curve") or {}
            if not next_report.get("valid_gt"):
                continue
            pred_end = local_point(curve, "end")
            target_idx = next_report.get("gt")
            if pred_end is None or target_idx is None:
                continue
            try:
                target_curve = curves[int(target_idx)]
            except (IndexError, TypeError, ValueError):
                continue
            target_start = local_point(target_curve, "start")
            if target_start is not None:
                endpoint_values.append(endpoint_distance(pred_end, target_start))

    precision = valid_tp / max(valid_tp + valid_fp, 1)
    recall = valid_tp / max(valid_tp + valid_fn, 1)
    valid_f1 = f1(valid_tp, valid_fp, valid_fn)
    same_loop_f1 = f1(same_loop_tp, same_loop_fp, same_loop_fn)

    return {
        "name": name,
        "predictions_jsonl": path.as_posix(),
        "num_predictions": len(rows),
        "operation_acc": mean([
            1.0 if (row.get("labels", {}).get("operation", {}).get("correct")) else 0.0
            for row in rows
            if row.get("labels", {}).get("operation", {}).get("correct") is not None
        ]),
        "feature_curve_local_mae": mean(local_errors),
        "curve_mae_by_type": {key: mean(values) for key, values in sorted(errors_by_type.items())},
        "curve_mae_by_field": {key: mean(values) for key, values in errors_by_field.items()},
        "curve_mae_by_field_group": {key: mean(values) for key, values in errors_by_group.items()},
        "curve_valid_precision": precision,
        "curve_valid_recall": recall,
        "curve_valid_f1": valid_f1,
        "curve_valid_tp": valid_tp,
        "curve_valid_fp": valid_fp,
        "curve_valid_fn": valid_fn,
        "curve_valid_tn": valid_tn,
        "curve_type_acc_valid_gt": type_correct / max(type_total, 1),
        "curve_type_count_valid_gt": type_total,
        "same_loop_pair_acc": same_loop_correct / max(same_loop_total, 1),
        "same_loop_pair_f1": same_loop_f1,
        "same_loop_pair_count": same_loop_total,
        "next_curve_acc": next_correct / max(next_total, 1),
        "next_curve_count": next_total,
        "endpoint_connection_mae": mean(endpoint_values),
        "endpoint_connection_count": len(endpoint_values),
    }


def flatten(prefix: str, payload: dict[str, Any], out: dict[str, Any]) -> None:
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flatten(name, value, out)
        else:
            out[name] = value


def parse_prediction_arg(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, path = value.split("=", 1)
    elif ":" in value:
        name, path = value.split(":", 1)
    else:
        path_obj = Path(value)
        name = path_obj.parent.name or path_obj.stem
        path = value
    return name.strip(), Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction",
        action="append",
        default=[],
        help="Prediction file as name=/path/predictions.jsonl. Repeat for multiple modes.",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    if not args.prediction:
        raise SystemExit("At least one --prediction name=path is required.")

    rows = []
    for item in args.prediction:
        name, path = parse_prediction_arg(item)
        rows.append(summarize_prediction_file(path, name))

    by_name = {row["name"]: row for row in rows}
    comparisons: dict[str, Any] = {}
    if "prednext_predtype" in by_name and "prednext_gttype" in by_name:
        comparisons["gt_type_vs_pred_type"] = {
            "curve_local_mae_delta_gt_minus_pred": (
                by_name["prednext_gttype"]["feature_curve_local_mae"]
                - by_name["prednext_predtype"]["feature_curve_local_mae"]
            ),
            "endpoint_mae_delta_gt_minus_pred": (
                by_name["prednext_gttype"]["endpoint_connection_mae"]
                - by_name["prednext_predtype"]["endpoint_connection_mae"]
            ),
        }
    if "prednext_predtype" in by_name and "gtnext_predtype" in by_name:
        comparisons["gt_next_vs_pred_next"] = {
            "curve_local_mae_delta_gt_next_minus_pred_next": (
                by_name["gtnext_predtype"]["feature_curve_local_mae"]
                - by_name["prednext_predtype"]["feature_curve_local_mae"]
            ),
            "curve_type_acc_delta_gt_next_minus_pred_next": (
                by_name["gtnext_predtype"]["curve_type_acc_valid_gt"]
                - by_name["prednext_predtype"]["curve_type_acc_valid_gt"]
            ),
            "operation_acc_delta_gt_next_minus_pred_next": (
                by_name["gtnext_predtype"]["operation_acc"]
                - by_name["prednext_predtype"]["operation_acc"]
            ),
        }

    payload = {"modes": rows, "comparisons": comparisons}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        flat_rows: list[dict[str, Any]] = []
        for row in rows:
            flat: dict[str, Any] = {}
            flatten("", row, flat)
            flat_rows.append(flat)
        fieldnames = sorted({key for row in flat_rows for key in row})
        if "name" in fieldnames:
            fieldnames.remove("name")
            fieldnames = ["name"] + fieldnames
        with args.out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"saved_json={args.out_json}")
    if args.out_csv is not None:
        print(f"saved_csv={args.out_csv}")


if __name__ == "__main__":
    main()
