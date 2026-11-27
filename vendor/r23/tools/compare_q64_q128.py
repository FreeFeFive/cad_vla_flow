"""Compare Q128 and Q64 Profile FSQ validation metrics on equal tolerances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q128-run", type=Path, required=True)
    parser.add_argument("--q64-run", type=Path, required=True)
    return parser.parse_args()


def load_run(root: Path, *, bins: int) -> dict[str, Any]:
    summary_path = root.resolve() / "training_summary.json"
    validation_path = root.resolve() / "best_validation.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if summary.get("status") != "PASS":
        raise ValueError(f"training did not pass: {root}")
    metrics = validation.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"best validation metrics are missing: {root}")
    raw_mae = float(metrics["val/profile_geometry_fsq_mean_abs_bin_error"])
    normalized_mae = float(
        metrics.get(
            "val/profile_geometry_fsq_mean_abs_bin_error_fraction",
            raw_mae / float(bins),
        )
    )
    tolerance_key = (
        "val/acc_profile_geometry_fsq_within_4"
        if bins == 128
        else "val/acc_profile_geometry_fsq_within_2"
    )
    return {
        "run": root.resolve().as_posix(),
        "step": int(validation.get("step", -1)),
        "score": float(validation.get("score", float("nan"))),
        "top1": float(metrics["val/acc_profile_geometry_fsq_code"]),
        "top3": float(metrics["val/acc_profile_geometry_fsq_top3"]),
        "equal_physical_tolerance": float(metrics[tolerance_key]),
        "equal_physical_tolerance_label": (
            "within_4_of_128" if bins == 128 else "within_2_of_64"
        ),
        "normalized_bin_mae": normalized_mae,
        "residual_loss": float(
            metrics["val/loss_profile_geometry_residual"]
        ),
        "rollout_endpoint_loss": float(
            metrics["val/loss_profile_geometry_rollout_endpoint"]
        ),
    }


def main() -> None:
    args = parse_args()
    q128 = load_run(args.q128_run, bins=128)
    q64 = load_run(args.q64_run, bins=64)
    lower_is_better = {
        "normalized_bin_mae",
        "residual_loss",
        "rollout_endpoint_loss",
    }
    comparison: dict[str, Any] = {"q128": q128, "q64": q64, "delta_q64_minus_q128": {}}
    for key in (
        "top1",
        "top3",
        "equal_physical_tolerance",
        "normalized_bin_mae",
        "residual_loss",
        "rollout_endpoint_loss",
    ):
        delta = float(q64[key]) - float(q128[key])
        comparison["delta_q64_minus_q128"][key] = {
            "value": delta,
            "q64_improved": delta < 0.0 if key in lower_is_better else delta > 0.0,
        }
    print(json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
