"""Compare predicted-action and GT-action kernel evaluation batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["transition_id"]] = row
    return rows


def metric(row: dict[str, Any], key: str, default: float = float("inf")) -> float:
    value = row.get(key)
    if value is None:
        return default
    return float(value)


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


def summarize_errors(rows: list[dict[str, Any]]) -> dict[str, Any]:
    executed = [row for row in rows if row.get("executed")]
    valid = [row for row in executed if row.get("solid_valid")]
    volume = [metric(row, "volume_rel_error") for row in executed if row.get("volume_rel_error") is not None]
    area = [metric(row, "area_rel_error") for row in executed if row.get("area_rel_error") is not None]
    bbox = [metric(row, "bbox_error") for row in executed if row.get("bbox_error") is not None]
    chamfer = [metric(row, "point_chamfer") for row in executed if row.get("point_chamfer") is not None]
    chamfer_norm = [
        metric(row, "point_chamfer_norm") for row in executed if row.get("point_chamfer_norm") is not None
    ]
    hausdorff_norm = [
        metric(row, "point_hausdorff_norm") for row in executed if row.get("point_hausdorff_norm") is not None
    ]
    fscore_1pct = [metric(row, "point_fscore_1pct") for row in executed if row.get("point_fscore_1pct") is not None]
    fscore_2pct = [metric(row, "point_fscore_2pct") for row in executed if row.get("point_fscore_2pct") is not None]
    return {
        "count": len(rows),
        "executed": len(executed),
        "solid_valid": len(valid),
        "execution_rate": len(executed) / max(len(rows), 1),
        "solid_valid_rate": len(valid) / max(len(executed), 1),
        "mean_volume_rel_error": mean(volume),
        "median_volume_rel_error": percentile(volume, 0.5),
        "p90_volume_rel_error": percentile(volume, 0.9),
        "mean_area_rel_error": mean(area),
        "median_area_rel_error": percentile(area, 0.5),
        "p90_area_rel_error": percentile(area, 0.9),
        "mean_bbox_error": mean(bbox),
        "median_bbox_error": percentile(bbox, 0.5),
        "p90_bbox_error": percentile(bbox, 0.9),
        "mean_point_chamfer": mean(chamfer),
        "median_point_chamfer": percentile(chamfer, 0.5),
        "p90_point_chamfer": percentile(chamfer, 0.9),
        "mean_point_chamfer_norm": mean(chamfer_norm),
        "median_point_chamfer_norm": percentile(chamfer_norm, 0.5),
        "p90_point_chamfer_norm": percentile(chamfer_norm, 0.9),
        "mean_point_hausdorff_norm": mean(hausdorff_norm),
        "median_point_hausdorff_norm": percentile(hausdorff_norm, 0.5),
        "p90_point_hausdorff_norm": percentile(hausdorff_norm, 0.9),
        "mean_point_fscore_1pct": mean(fscore_1pct),
        "median_point_fscore_1pct": percentile(fscore_1pct, 0.5),
        "mean_point_fscore_2pct": mean(fscore_2pct),
        "median_point_fscore_2pct": percentile(fscore_2pct, 0.5),
    }


def top_deltas(
    pred_rows: dict[str, dict[str, Any]],
    gt_rows: dict[str, dict[str, Any]],
    key: str,
    limit: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for transition_id in sorted(pred_rows.keys() & gt_rows.keys()):
        pred = pred_rows[transition_id]
        gt = gt_rows[transition_id]
        if pred.get(key) is None or gt.get(key) is None:
            continue
        pred_value = metric(pred, key)
        gt_value = metric(gt, key)
        items.append(
            {
                "transition_id": transition_id,
                "pred": pred_value,
                "gt": gt_value,
                "delta": pred_value - gt_value,
                "pred_operation": pred.get("operation"),
                "gt_operation": gt.get("operation"),
            }
        )
    return sorted(items, key=lambda item: item["delta"], reverse=True)[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-jsonl", type=Path, required=True)
    parser.add_argument("--gt-jsonl", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--good-volume-threshold", type=float, default=0.05)
    parser.add_argument("--good-bbox-threshold", type=float, default=1.0)
    parser.add_argument("--bad-volume-threshold", type=float, default=0.20)
    parser.add_argument("--bad-bbox-threshold", type=float, default=10.0)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    pred_rows = load_jsonl(args.pred_jsonl)
    gt_rows = load_jsonl(args.gt_jsonl)
    common_ids = sorted(pred_rows.keys() & gt_rows.keys())
    pred_common = [pred_rows[transition_id] for transition_id in common_ids]
    gt_common = [gt_rows[transition_id] for transition_id in common_ids]

    renderer_good_mlp_bad: list[str] = []
    renderer_bad: list[str] = []
    both_good: list[str] = []
    for transition_id in common_ids:
        pred = pred_rows[transition_id]
        gt = gt_rows[transition_id]
        gt_good = (
            gt.get("executed")
            and metric(gt, "volume_rel_error") <= args.good_volume_threshold
            and metric(gt, "bbox_error") <= args.good_bbox_threshold
        )
        pred_bad = (
            (not pred.get("executed"))
            or metric(pred, "volume_rel_error") >= args.bad_volume_threshold
            or metric(pred, "bbox_error") >= args.bad_bbox_threshold
        )
        gt_bad = (
            (not gt.get("executed"))
            or metric(gt, "volume_rel_error") >= args.bad_volume_threshold
            or metric(gt, "bbox_error") >= args.bad_bbox_threshold
        )
        pred_good = (
            pred.get("executed")
            and metric(pred, "volume_rel_error") <= args.good_volume_threshold
            and metric(pred, "bbox_error") <= args.good_bbox_threshold
        )
        if gt_good and pred_bad:
            renderer_good_mlp_bad.append(transition_id)
        if gt_bad:
            renderer_bad.append(transition_id)
        if gt_good and pred_good:
            both_good.append(transition_id)

    report = {
        "num_pred_rows": len(pred_rows),
        "num_gt_rows": len(gt_rows),
        "num_common": len(common_ids),
        "pred_summary": summarize_errors(pred_common),
        "gt_summary": summarize_errors(gt_common),
        "counts": {
            "renderer_good_mlp_bad": len(renderer_good_mlp_bad),
            "renderer_bad": len(renderer_bad),
            "both_good": len(both_good),
        },
        "thresholds": {
            "good_volume_threshold": args.good_volume_threshold,
            "good_bbox_threshold": args.good_bbox_threshold,
            "bad_volume_threshold": args.bad_volume_threshold,
            "bad_bbox_threshold": args.bad_bbox_threshold,
        },
        "examples": {
            "renderer_good_mlp_bad": renderer_good_mlp_bad[: args.top],
            "renderer_bad": renderer_bad[: args.top],
            "both_good": both_good[: args.top],
        },
        "top_pred_minus_gt_volume": top_deltas(pred_rows, gt_rows, "volume_rel_error", args.top),
        "top_pred_minus_gt_bbox": top_deltas(pred_rows, gt_rows, "bbox_error", args.top),
        "top_pred_minus_gt_chamfer_norm": top_deltas(pred_rows, gt_rows, "point_chamfer_norm", args.top),
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
