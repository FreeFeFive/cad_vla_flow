"""Summarize whether a one-row CAD-VLA run truly memorized its target."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from cad_foundation.vla.io import iter_jsonl, write_json


def _finite_metric(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _last_with_metric(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    matches = [row for row in rows if _finite_metric(row, key) is not None]
    return matches[-1] if matches else None


def analyze_single_sample_overfit(
    metrics_path: Path,
    *,
    loss_threshold: float = 0.10,
    accuracy_threshold: float = 0.99,
    generation_threshold: float = 0.999,
) -> dict[str, Any]:
    rows = list(iter_jsonl(metrics_path))
    train_rows = [row for row in rows if row.get("event") == "train"]
    val_rows = [row for row in rows if row.get("event") == "validation"]
    initial_val = next(
        (row for row in val_rows if int(row.get("global_step", -1)) == 0),
        val_rows[0] if val_rows else None,
    )
    final_val = _last_with_metric(val_rows, "val/loss_total")
    generation_val = _last_with_metric(val_rows, "val/generation_exact_match")
    first_train = _last_with_metric(train_rows[:1], "train/loss_total")
    final_train = _last_with_metric(train_rows, "train/loss_total")

    def value(row: dict[str, Any] | None, key: str) -> float | None:
        return _finite_metric(row or {}, key)

    initial_loss = value(initial_val, "val/loss_total")
    final_loss = value(final_val, "val/loss_total")
    loss_ratio = (
        final_loss / initial_loss
        if initial_loss is not None and initial_loss > 0.0 and final_loss is not None
        else None
    )
    domain_accuracy = {
        domain: value(final_val, f"val/acc_{domain}")
        for domain in ("static", "pointer", "geometry")
    }
    teacher_forcing_pass = (
        final_loss is not None
        and final_loss <= float(loss_threshold)
        and all(
            metric is not None and metric >= float(accuracy_threshold)
            for metric in domain_accuracy.values()
        )
    )
    generation_exact = value(generation_val, "val/generation_exact_match")
    free_generation_pass = (
        generation_exact is not None
        and generation_exact >= float(generation_threshold)
    )
    report = {
        "schema": "cad_vla.single_sample_overfit_report.v1",
        "metrics": metrics_path.resolve().as_posix(),
        "records": len(rows),
        "train_records": len(train_rows),
        "validation_records": len(val_rows),
        "steps": {
            "first_train": int((first_train or {}).get("global_step", -1)),
            "final_train": int((final_train or {}).get("global_step", -1)),
            "initial_validation": int((initial_val or {}).get("global_step", -1)),
            "final_validation": int((final_val or {}).get("global_step", -1)),
            "generation_validation": int((generation_val or {}).get("global_step", -1)),
        },
        "loss": {
            "initial_validation": initial_loss,
            "first_logged_train": value(first_train, "train/loss_total"),
            "final_train": value(final_train, "train/loss_total"),
            "final_validation": final_loss,
            "final_to_initial_ratio": loss_ratio,
            "reduction_percent": (1.0 - loss_ratio) * 100.0 if loss_ratio is not None else None,
        },
        "teacher_forcing": {
            "domain_accuracy": domain_accuracy,
            "pointer_candidate_mean": value(final_val, "val/pointer_candidate_mean"),
            "passed": teacher_forcing_pass,
            "criteria": {
                "max_loss": float(loss_threshold),
                "min_domain_accuracy": float(accuracy_threshold),
            },
        },
        "free_generation": {
            "exact_match": generation_exact,
            "token_accuracy": value(generation_val, "val/generation_token_accuracy"),
            "static_accuracy": value(generation_val, "val/generation_static_accuracy"),
            "pointer_accuracy": value(generation_val, "val/generation_pointer_accuracy"),
            "geometry_accuracy": value(generation_val, "val/generation_geometry_accuracy"),
            "valid_rate": value(generation_val, "val/generation_valid_rate"),
            "finished_rate": value(generation_val, "val/generation_finished_rate"),
            "passed": free_generation_pass,
            "criteria": {"min_exact_match": float(generation_threshold)},
        },
        "overall_passed": teacher_forcing_pass and free_generation_pass,
    }
    if final_val is None:
        report["diagnosis"] = "No validation metrics were found."
    elif not teacher_forcing_pass:
        report["diagnosis"] = (
            "The model did not memorize the single target under teacher forcing; "
            "check optimization, loss wiring, masks, and input/target alignment."
        )
    elif not free_generation_pass:
        report["diagnosis"] = (
            "Teacher forcing memorized the row, but free autoregressive generation did not; "
            "the remaining issue is exposure/decoding behavior rather than basic loss connectivity."
        )
    else:
        report["diagnosis"] = (
            "The architecture memorized all three token domains and reproduced the full target "
            "without teacher forcing."
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a one-sample CAD-VLA overfit run.")
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--loss-threshold", type=float, default=0.10)
    parser.add_argument("--accuracy-threshold", type=float, default=0.99)
    parser.add_argument("--generation-threshold", type=float, default=0.999)
    args = parser.parse_args()
    report = analyze_single_sample_overfit(
        args.metrics.resolve(),
        loss_threshold=args.loss_threshold,
        accuracy_threshold=args.accuracy_threshold,
        generation_threshold=args.generation_threshold,
    )
    if args.out:
        write_json(args.out.resolve(), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
