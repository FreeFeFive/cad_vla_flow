"""Summarize one or more CAD-VLA training runs from metrics.jsonl."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


IMPORTANT_SUFFIXES = (
    "loss_total",
    "loss_static",
    "loss_pointer",
    "loss_geometry",
    "acc_static",
    "acc_pointer",
    "acc_geometry",
    "operation_accuracy",
    "operation_macro_recall",
    "action_macro_recall",
    "structure_count_accuracy",
    "pointer_top3",
    "pointer_mrr",
    "pointer_candidate_mean",
    "pointer_first_candidate_baseline",
    "pointer_last_candidate_baseline",
    "generation_exact_match",
    "generation_token_accuracy",
    "generation_pointer_accuracy",
    "generation_valid_rate",
    "generation_action_accuracy",
    "generation_operation_accuracy",
    "generation_pointer_set_f1",
    "generation_pointer_duplicate_free_rate",
    "generation_structure_count_accuracy",
    "generation_structure_count_sequence_exact",
    "generation_prediction_length_mean",
    "generation_reference_length_mean",
    "generation_geometry_accuracy",
    "generation_geometry_decoded_mae",
    "grad_norm",
    "grad_was_clipped",
    "lr",
)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(row)
    return rows


def _important(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in row.items()
        if key in {"global_step", "epoch", "event"} or key.endswith(IMPORTANT_SUFFIXES)
    }


def analyze_run(run_dir: Path) -> dict[str, Any]:
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)
    rows = _read_rows(metrics_path)
    startups = [row for row in rows if row.get("event") == "startup"]
    train = [row for row in rows if row.get("event") == "train"]
    validation = [row for row in rows if row.get("event") == "validation"]
    clipping = [float(row["train/grad_was_clipped"]) for row in train if "train/grad_was_clipped" in row]
    finite_grad_norms = [
        float(row["train/grad_norm"])
        for row in train
        if row.get("train/grad_norm") is not None and math.isfinite(float(row["train/grad_norm"]))
    ]
    group_gradients: dict[str, list[float]] = {}
    for row in train:
        for key, value in row.items():
            if not key.startswith("train/grad_group_norm/") or value is None:
                continue
            numeric = float(value)
            if math.isfinite(numeric):
                group_gradients.setdefault(key.removeprefix("train/grad_group_norm/"), []).append(numeric)
    best_validation = None
    if validation:
        best_validation = max(
            validation,
            key=lambda row: (
                float(row.get("val/generation_exact_match", -1.0)),
                -float(row.get("val/loss_total", math.inf)),
            ),
        )
    checkpoints = sorted((run_dir / "checkpoints").glob("*.pt")) if (run_dir / "checkpoints").exists() else []
    return {
        "run_dir": run_dir.resolve().as_posix(),
        "startup": startups[-1] if startups else None,
        "train_events": len(train),
        "validation_events": len(validation),
        "first_train": _important(train[0]) if train else None,
        "last_train": _important(train[-1]) if train else None,
        "last_validation": _important(validation[-1]) if validation else None,
        "best_validation": _important(best_validation) if best_validation else None,
        "grad_clipped_event_share": sum(clipping) / len(clipping) if clipping else None,
        "grad_norm_max": max(finite_grad_norms, default=None),
        "grad_group_norms": {
            name: {
                "events": len(values),
                "last": values[-1],
                "mean": sum(values) / len(values),
                "max": max(values),
            }
            for name, values in sorted(group_gradients.items())
        },
        "checkpoint_count": len(checkpoints),
        "has_final_checkpoint": (run_dir / "final.pt").exists(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize CAD-VLA metrics.jsonl files.")
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {"runs": [analyze_run(path.resolve()) for path in args.run_dir]}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
