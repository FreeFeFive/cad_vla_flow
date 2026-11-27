"""Summarize point-only Fusion CAD-VLA training and validation metrics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _finite(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _metric_snapshot(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    prefixes = (
        "loss_",
        "operation_recall/",
        "operation_predicted_share/",
        "grad_group_norm/",
    )
    names = {
        "record_type",
        "global_step",
        "teacher_forcing_probability",
        "operation_accuracy",
        "extent_accuracy",
        "operation_entropy",
        "operation_max_predicted_share",
        "current_mask_iou",
        "current_mask_f1",
        "goal_mask_iou",
        "goal_mask_f1",
        "axis_abs_cosine",
        "distance_relative_error",
        "current_positive_rate",
        "goal_positive_rate",
        "predicted_current_positive_rate",
        "predicted_goal_positive_rate",
        "grad_norm",
        "grad_clip_coefficient",
        "grad_was_clipped",
        "lr",
        "elapsed_seconds",
    }
    return {
        key: value
        for key, value in row.items()
        if key in names or key.startswith(prefixes)
    }


def _best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if _finite(row.get("loss_total")) is not None
    ]
    if not candidates:
        return rows[-1] if rows else None
    return min(candidates, key=lambda row: float(row["loss_total"]))


def _relative_change(first: Any, last: Any) -> float | None:
    left = _finite(first)
    right = _finite(last)
    if left is None or right is None or abs(left) <= 1.0e-12:
        return None
    return (right - left) / abs(left)


def _exposure_gap(
    autonomous: dict[str, Any] | None,
    oracle: dict[str, Any] | None,
) -> dict[str, float]:
    if autonomous is None or oracle is None:
        return {}
    output: dict[str, float] = {}
    for key in (
        "loss_total",
        "operation_accuracy",
        "extent_accuracy",
        "current_mask_iou",
        "goal_mask_iou",
        "axis_abs_cosine",
        "distance_relative_error",
    ):
        autonomous_value = _finite(autonomous.get(key))
        oracle_value = _finite(oracle.get(key))
        if autonomous_value is not None and oracle_value is not None:
            output[key] = autonomous_value - oracle_value
    return output


def analyze_run(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    rows = _read_jsonl(metrics_path)
    train = [row for row in rows if row.get("record_type") == "train"]
    autonomous = [
        row for row in rows if row.get("record_type") == "val_autonomous"
    ]
    oracle = [row for row in rows if row.get("record_type") == "val_oracle"]

    finite_grad_norms = [
        value
        for row in train
        if (value := _finite(row.get("grad_norm"))) is not None
    ]
    clipped = [
        value
        for row in train
        if (value := _finite(row.get("grad_was_clipped"))) is not None
    ]
    nonfinite_metric_count = sum(
        1
        for row in rows
        for value in row.values()
        if isinstance(value, float) and not math.isfinite(value)
    )

    first_train = train[0] if train else None
    last_train = train[-1] if train else None
    last_autonomous = autonomous[-1] if autonomous else None
    last_oracle = oracle[-1] if oracle else None
    alerts: list[str] = []
    maximum_share = _finite(
        (last_autonomous or last_train or {}).get("operation_max_predicted_share")
    )
    entropy = _finite((last_autonomous or last_train or {}).get("operation_entropy"))
    if maximum_share is not None and maximum_share >= 0.90:
        alerts.append(f"operation_prediction_concentration={maximum_share:.4f}")
    if entropy is not None and entropy <= 0.10:
        alerts.append(f"operation_entropy_low={entropy:.4f}")
    if nonfinite_metric_count:
        alerts.append(f"nonfinite_metrics={nonfinite_metric_count}")

    return {
        "schema": "cad_vla.fusion_point_delta_training_analysis.v1",
        "run_dir": run_dir.as_posix(),
        "metrics": metrics_path.as_posix(),
        "records": {
            "all": len(rows),
            "train": len(train),
            "val_autonomous": len(autonomous),
            "val_oracle": len(oracle),
        },
        "checkpoints": {
            "latest": (run_dir / "latest.pt").is_file(),
            "final": (run_dir / "final.pt").is_file(),
            "periodic": len(list(run_dir.glob("checkpoint_step_*.pt"))),
        },
        "first_train": _metric_snapshot(first_train),
        "last_train": _metric_snapshot(last_train),
        "best_train": _metric_snapshot(_best_row(train)),
        "last_val_autonomous": _metric_snapshot(last_autonomous),
        "best_val_autonomous": _metric_snapshot(_best_row(autonomous)),
        "last_val_oracle": _metric_snapshot(last_oracle),
        "best_val_oracle": _metric_snapshot(_best_row(oracle)),
        "training_change": {
            "loss_total_relative": _relative_change(
                (first_train or {}).get("loss_total"),
                (last_train or {}).get("loss_total"),
            ),
            "operation_accuracy_absolute": (
                float(last_train["operation_accuracy"])
                - float(first_train["operation_accuracy"])
                if first_train is not None
                and last_train is not None
                and _finite(first_train.get("operation_accuracy")) is not None
                and _finite(last_train.get("operation_accuracy")) is not None
                else None
            ),
        },
        "autonomous_minus_oracle": _exposure_gap(
            last_autonomous,
            last_oracle,
        ),
        "numerics": {
            "nonfinite_metric_count": nonfinite_metric_count,
            "grad_norm_max": max(finite_grad_norms, default=None),
            "grad_norm_last": finite_grad_norms[-1] if finite_grad_norms else None,
            "grad_clipped_record_share": (
                sum(clipped) / len(clipped) if clipped else None
            ),
            "failure_bundle_count": len(
                list((run_dir / "failures").glob("**/numerical_failure.json"))
            ),
        },
        "alerts": alerts,
        "healthy": not alerts and nonfinite_metric_count == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Qwen + Sonata Fusion point-delta training."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = analyze_run(args.run_dir)
    output_path = args.out or args.run_dir / "training_analysis.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
