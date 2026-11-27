"""Paper-style metrics for inverse-dynamics CAD action predictions.

These metrics are inspired by CAD generation papers such as BrepGPT, but they
are adapted to this inverse-dynamics setting. COV/MMD/JSD here are computed on
CAD Action IR feature vectors/distributions, not on generated BRep surfaces.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from cad_foundation.data.inverse_dynamics_dataset import (
    COUNT_KEYS,
    PROFILE_BBOX_LOCAL_KEYS,
    PROFILE_CURVE_PARAM_LOCAL_KEYS,
)
from cad_foundation.analysis.evaluate_inverse_dynamics_validity import (
    is_valid_ir,
    profile_closed,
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


def finite_float(value: Any) -> float | None:
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return None
    return scalar if math.isfinite(scalar) else None


def mean(values: list[float]) -> float:
    return float(sum(values) / max(len(values), 1))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), q * 100.0))


def distribution_jsd(left: list[Any], right: list[Any]) -> float:
    labels = sorted(set(left) | set(right), key=str)
    if not labels:
        return 0.0
    left_counts = Counter(left)
    right_counts = Counter(right)
    left_total = max(sum(left_counts.values()), 1)
    right_total = max(sum(right_counts.values()), 1)
    p = np.asarray([left_counts[label] / left_total for label in labels], dtype=np.float64)
    q = np.asarray([right_counts[label] / right_total for label in labels], dtype=np.float64)
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.clip(b[mask], 1.0e-12, None))))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def report_value(report: dict[str, Any], key: str) -> Any:
    item = report.get(key) or {}
    return item.get("pred"), item.get("gt"), item.get("correct")


def classification_report(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    labels = sorted(
        {
            str(value)
            for row in rows
            for value in (
                ((row.get("labels") or {}).get(key) or {}).get("pred"),
                ((row.get("labels") or {}).get(key) or {}).get("gt"),
            )
            if value is not None
        }
    )
    by_label: dict[str, dict[str, float | int]] = {}
    correct = total = 0
    macro_f1_values: list[float] = []
    pred_values: list[str] = []
    gt_values: list[str] = []
    for row in rows:
        item = ((row.get("labels") or {}).get(key) or {})
        pred = item.get("pred")
        gt = item.get("gt")
        if pred is None or gt is None:
            continue
        pred_values.append(str(pred))
        gt_values.append(str(gt))
        correct += int(str(pred) == str(gt))
        total += 1
    for label in labels:
        tp = fp = fn = 0
        for pred, gt in zip(pred_values, gt_values, strict=False):
            tp += int(pred == label and gt == label)
            fp += int(pred == label and gt != label)
            fn += int(pred != label and gt == label)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1.0e-12)
        macro_f1_values.append(f1)
        by_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(1 for gt in gt_values if gt == label),
            "pred_count": sum(1 for pred in pred_values if pred == label),
        }
    return {
        "accuracy": correct / max(total, 1),
        "macro_f1": mean(macro_f1_values),
        "jsd_pred_vs_gt": distribution_jsd(pred_values, gt_values),
        "count": total,
        "by_label": by_label,
    }


def count_distribution_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in COUNT_KEYS:
        pred_values: list[int] = []
        gt_values: list[int] = []
        abs_errors: list[float] = []
        correct = total = 0
        for row in rows:
            item = (row.get("counts") or {}).get(key) or {}
            pred = finite_float(item.get("pred_count"))
            gt = finite_float(item.get("gt_count"))
            if pred is None or gt is None:
                continue
            pred_int = int(round(pred))
            gt_int = int(round(gt))
            pred_values.append(pred_int)
            gt_values.append(gt_int)
            abs_errors.append(abs(pred - gt))
            correct += int(pred_int == gt_int)
            total += 1
        result[key] = {
            "accuracy": correct / max(total, 1),
            "mae": mean(abs_errors),
            "p50_abs_error": percentile(abs_errors, 0.5),
            "p90_abs_error": percentile(abs_errors, 0.9),
            "jsd_pred_vs_gt": distribution_jsd(pred_values, gt_values),
            "count": total,
        }
    return result


def curve_distribution_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pred_types: list[str] = []
    gt_types: list[str] = []
    pred_valid_counts: list[int] = []
    gt_valid_counts: list[int] = []
    valid_tp = valid_fp = valid_fn = 0
    type_correct = type_total = 0
    outer_correct = outer_total = 0
    loop_tp = loop_fp = loop_fn = loop_correct = loop_total = 0
    local_errors: list[float] = []
    global_errors: list[float] = []
    for row in rows:
        curves = row.get("profile_curves") or []
        pred_valid = 0
        gt_valid = 0
        valid_indices: list[int] = []
        for idx, curve in enumerate(curves):
            valid_report = curve.get("valid") or {}
            pred_is_valid = bool(valid_report.get("pred"))
            gt_is_valid = bool(valid_report.get("gt"))
            pred_valid += int(pred_is_valid)
            gt_valid += int(gt_is_valid)
            valid_tp += int(pred_is_valid and gt_is_valid)
            valid_fp += int(pred_is_valid and not gt_is_valid)
            valid_fn += int((not pred_is_valid) and gt_is_valid)
            if gt_is_valid:
                valid_indices.append(idx)
                type_report = curve.get("type") or {}
                outer_report = curve.get("outer") or {}
                pred_type = type_report.get("pred")
                gt_type = type_report.get("gt")
                if pred_type is not None and gt_type is not None:
                    pred_types.append(str(pred_type))
                    gt_types.append(str(gt_type))
                    type_correct += int(str(pred_type) == str(gt_type))
                    type_total += 1
                if outer_report.get("correct") is not None:
                    outer_correct += int(bool(outer_report.get("correct")))
                    outer_total += 1
                for group, bucket in (("params_local", local_errors), ("params", global_errors)):
                    for param in (curve.get(group) or {}).values():
                        if param.get("valid_gt") and param.get("abs_error") is not None:
                            bucket.append(float(param["abs_error"]))
        pred_valid_counts.append(pred_valid)
        gt_valid_counts.append(gt_valid)
        for left_pos, left_idx in enumerate(valid_indices):
            for right_idx in valid_indices[left_pos + 1 :]:
                left = curves[left_idx].get("loop_id") or {}
                right = curves[right_idx].get("loop_id") or {}
                if not left.get("valid_gt") or not right.get("valid_gt"):
                    continue
                gt_same = left.get("gt") is not None and right.get("gt") is not None and int(left["gt"]) == int(right["gt"])
                pred_same = (
                    left.get("pred") is not None
                    and right.get("pred") is not None
                    and int(left["pred"]) == int(right["pred"])
                )
                loop_correct += int(gt_same == pred_same)
                loop_total += 1
                loop_tp += int(gt_same and pred_same)
                loop_fp += int((not gt_same) and pred_same)
                loop_fn += int(gt_same and not pred_same)
    valid_precision = valid_tp / max(valid_tp + valid_fp, 1)
    valid_recall = valid_tp / max(valid_tp + valid_fn, 1)
    loop_precision = loop_tp / max(loop_tp + loop_fp, 1)
    loop_recall = loop_tp / max(loop_tp + loop_fn, 1)
    return {
        "curve_valid_precision": valid_precision,
        "curve_valid_recall": valid_recall,
        "curve_valid_f1": 2.0 * valid_precision * valid_recall / max(valid_precision + valid_recall, 1.0e-12),
        "curve_valid_count_jsd": distribution_jsd(pred_valid_counts, gt_valid_counts),
        "curve_type_accuracy": type_correct / max(type_total, 1),
        "curve_type_jsd_pred_vs_gt": distribution_jsd(pred_types, gt_types),
        "curve_outer_accuracy": outer_correct / max(outer_total, 1),
        "same_loop_pair_accuracy": loop_correct / max(loop_total, 1),
        "same_loop_pair_precision": loop_precision,
        "same_loop_pair_recall": loop_recall,
        "same_loop_pair_f1": 2.0 * loop_precision * loop_recall / max(loop_precision + loop_recall, 1.0e-12),
        "curve_local_mae_mean": mean(local_errors),
        "curve_local_mae_p50": percentile(local_errors, 0.5),
        "curve_local_mae_p90": percentile(local_errors, 0.9),
        "curve_global_param_mae_mean": mean(global_errors),
        "curve_global_param_mae_p50": percentile(global_errors, 0.5),
        "curve_global_param_mae_p90": percentile(global_errors, 0.9),
        "valid_curve_slot_count": type_total,
    }


def bbox_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_value_errors: list[float] = []
    per_sample_errors: list[float] = []
    for row in rows:
        bbox = ((row.get("geometry_prior") or {}).get("profile_bbox_final") or {})
        sample_errors: list[float] = []
        for key in PROFILE_BBOX_LOCAL_KEYS:
            item = bbox.get(key) or {}
            if item.get("valid_gt") and item.get("abs_error") is not None:
                error = float(item["abs_error"])
                per_value_errors.append(error)
                sample_errors.append(error)
        if sample_errors:
            per_sample_errors.append(mean(sample_errors))
    return {
        "bbox_final_mae_mean": mean(per_value_errors),
        "bbox_final_mae_p50": percentile(per_value_errors, 0.5),
        "bbox_final_mae_p90": percentile(per_value_errors, 0.9),
        "bbox_final_sample_mae_mean": mean(per_sample_errors),
        "bbox_final_sample_mae_p50": percentile(per_sample_errors, 0.5),
        "bbox_final_sample_mae_p90": percentile(per_sample_errors, 0.9),
        "bbox_value_count": len(per_value_errors),
    }


def one_hot(value: Any, vocab: list[str]) -> list[float]:
    value_str = str(value)
    return [1.0 if value_str == item else 0.0 for item in vocab]


def curve_type_vocab(rows: list[dict[str, Any]]) -> list[str]:
    labels = {
        str(value)
        for row in rows
        for curve in (row.get("profile_curves") or [])
        for value in ((curve.get("type") or {}).get("pred"), (curve.get("type") or {}).get("gt"))
        if value is not None
    }
    return sorted(labels)


def label_vocab(rows: list[dict[str, Any]], key: str) -> list[str]:
    labels = {
        str(value)
        for row in rows
        for value in (
            ((row.get("labels") or {}).get(key) or {}).get("pred"),
            ((row.get("labels") or {}).get(key) or {}).get("gt"),
        )
        if value is not None
    }
    return sorted(labels)


def ir_feature_vector(row: dict[str, Any], *, source: str, coordinate_scale: float, op_vocab: list[str], extent_vocab: list[str], curve_vocab: list[str]) -> list[float]:
    labels = row.get("labels") or {}
    features: list[float] = []
    features.extend(one_hot((labels.get("operation") or {}).get(source), op_vocab))
    features.extend(one_hot((labels.get("extent_type") or {}).get(source), extent_vocab))
    counts = row.get("counts") or {}
    for key in COUNT_KEYS:
        item = counts.get(key) or {}
        if source == "pred":
            value = finite_float(item.get("pred_count"))
        else:
            value = finite_float(item.get("gt_count"))
        features.append((value or 0.0) / 32.0)
    bbox = ((row.get("geometry_prior") or {}).get("profile_bbox_final") or {})
    for key in PROFILE_BBOX_LOCAL_KEYS:
        item = bbox.get(key) or {}
        value = finite_float(item.get(source))
        features.append((value or 0.0) / coordinate_scale)
    type_hist = defaultdict(float)
    local_sum = {key: 0.0 for key in PROFILE_CURVE_PARAM_LOCAL_KEYS}
    local_count = 0
    valid_count = 0
    for curve in row.get("profile_curves") or []:
        valid_report = curve.get("valid") or {}
        use_curve = bool(valid_report.get("pred" if source == "pred" else "gt"))
        if not use_curve:
            continue
        valid_count += 1
        type_value = (curve.get("type") or {}).get(source)
        if type_value is not None:
            type_hist[str(type_value)] += 1.0
        for key, item in (curve.get("params_local") or {}).items():
            if key not in local_sum:
                continue
            value = finite_float(item.get(source))
            if value is not None:
                local_sum[key] += value / coordinate_scale
        local_count += 1
    for item in curve_vocab:
        features.append(type_hist[item] / max(valid_count, 1))
    for key in PROFILE_CURVE_PARAM_LOCAL_KEYS:
        features.append(local_sum[key] / max(local_count, 1))
    return features


def pairwise_set_metrics(pred: np.ndarray, gt: np.ndarray, chunk_size: int = 512) -> dict[str, float]:
    if pred.size == 0 or gt.size == 0:
        return {
            "ir_feature_mmd_pred_to_gt": 0.0,
            "ir_feature_mmd_gt_to_pred": 0.0,
            "ir_feature_cov_gt": 0.0,
            "ir_feature_cov_pred": 0.0,
        }
    pred_to_gt_min: list[np.ndarray] = []
    pred_to_gt_argmin: list[np.ndarray] = []
    for start in range(0, pred.shape[0], chunk_size):
        chunk = pred[start : start + chunk_size]
        dist = np.sqrt(np.maximum(((chunk[:, None, :] - gt[None, :, :]) ** 2).sum(axis=-1), 0.0))
        pred_to_gt_min.append(dist.min(axis=1))
        pred_to_gt_argmin.append(dist.argmin(axis=1))
    gt_to_pred_min: list[np.ndarray] = []
    gt_to_pred_argmin: list[np.ndarray] = []
    for start in range(0, gt.shape[0], chunk_size):
        chunk = gt[start : start + chunk_size]
        dist = np.sqrt(np.maximum(((chunk[:, None, :] - pred[None, :, :]) ** 2).sum(axis=-1), 0.0))
        gt_to_pred_min.append(dist.min(axis=1))
        gt_to_pred_argmin.append(dist.argmin(axis=1))
    pred_argmin = np.concatenate(pred_to_gt_argmin)
    gt_argmin = np.concatenate(gt_to_pred_argmin)
    return {
        "ir_feature_mmd_pred_to_gt": float(np.concatenate(pred_to_gt_min).mean()),
        "ir_feature_mmd_gt_to_pred": float(np.concatenate(gt_to_pred_min).mean()),
        "ir_feature_cov_gt": float(len(set(int(x) for x in pred_argmin.tolist())) / max(gt.shape[0], 1)),
        "ir_feature_cov_pred": float(len(set(int(x) for x in gt_argmin.tolist())) / max(pred.shape[0], 1)),
    }


def feature_distribution_metrics(rows: list[dict[str, Any]], coordinate_scale: float) -> dict[str, float]:
    op_vocab = label_vocab(rows, "operation")
    extent_vocab = label_vocab(rows, "extent_type")
    c_vocab = curve_type_vocab(rows)
    pred = np.asarray(
        [
            ir_feature_vector(
                row,
                source="pred",
                coordinate_scale=coordinate_scale,
                op_vocab=op_vocab,
                extent_vocab=extent_vocab,
                curve_vocab=c_vocab,
            )
            for row in rows
        ],
        dtype=np.float32,
    )
    gt = np.asarray(
        [
            ir_feature_vector(
                row,
                source="gt",
                coordinate_scale=coordinate_scale,
                op_vocab=op_vocab,
                extent_vocab=extent_vocab,
                curve_vocab=c_vocab,
            )
            for row in rows
        ],
        dtype=np.float32,
    )
    paired_l2 = np.sqrt(np.maximum(((pred - gt) ** 2).sum(axis=-1), 0.0))
    metrics = pairwise_set_metrics(pred, gt)
    metrics.update(
        {
            "ir_feature_paired_l2_mean": float(paired_l2.mean()),
            "ir_feature_paired_l2_p50": float(np.percentile(paired_l2, 50)),
            "ir_feature_paired_l2_p90": float(np.percentile(paired_l2, 90)),
            "ir_feature_dim": int(pred.shape[1]) if pred.ndim == 2 else 0,
        }
    )
    return metrics


def summarize(rows: list[dict[str, Any]], closure_tolerance: float, coordinate_scale: float) -> dict[str, Any]:
    closure_values = [profile_closed(row, closure_tolerance) for row in rows]
    closure_known = [value for value in closure_values if value is not None]
    return {
        "num_predictions": len(rows),
        "metric_notes": {
            "brepgpt_validity_proxy": "valid_ir_rate/profile_closed_rate are IR/profile validity proxies, not full BRep kernel validity.",
            "brepgpt_jsd_proxy": "JSD is computed on operation/count/curve-type distributions.",
            "brepgpt_cov_mmd_proxy": "COV/MMD are computed on CAD Action IR feature vectors, not on generated BRep geometry.",
        },
        "validity": {
            "valid_ir_rate": sum(1 for row in rows if is_valid_ir(row)) / max(len(rows), 1),
            "profile_closed_rate": sum(1 for value in closure_known if value) / max(len(closure_known), 1),
            "profile_closed_count": len(closure_known),
        },
        "operation": classification_report(rows, "operation"),
        "extent_type": classification_report(rows, "extent_type"),
        "counts": count_distribution_metrics(rows),
        "curves": curve_distribution_metrics(rows),
        "bbox": bbox_metrics(rows),
        "feature_distribution": feature_distribution_metrics(rows, coordinate_scale),
    }


def flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    elif isinstance(value, (int, float, str)) or value is None:
        out[prefix] = value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--closure-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--coordinate-scale", type=float, default=10.0)
    args = parser.parse_args()

    rows = load_jsonl(args.predictions_jsonl)
    report = summarize(rows, args.closure_tolerance, max(float(args.coordinate_scale), 1.0e-6))
    report.update(
        {
            "predictions_jsonl": args.predictions_jsonl.as_posix(),
            "closure_tolerance": args.closure_tolerance,
            "coordinate_scale": args.coordinate_scale,
        }
    )
    write_json(args.out_json, report)
    if args.out_csv is not None:
        flat: dict[str, Any] = {}
        flatten("", report, flat)
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sorted(flat))
            writer.writeheader()
            writer.writerow(flat)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
