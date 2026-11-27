#!/usr/bin/env python3
"""Export TensorBoard scalar histories as standalone PNG files.

The exporter is read-only with respect to training runs.  It renders every
scalar tag separately, plus comparisons for tags shared by multiple runs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


@dataclass(frozen=True)
class RunSpec:
    label: str
    path: Path


def parse_run(value: str) -> RunSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError("run must be LABEL=PATH")
    label, raw_path = value.split("=", 1)
    path = Path(raw_path).expanduser().resolve()
    if not label.strip():
        raise argparse.ArgumentTypeError("run label must not be empty")
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"run directory does not exist: {path}")
    return RunSpec(label=label.strip(), path=path)


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "__", value.strip("/"))
    return cleaned[:220] or "scalar"


def load_scalars(run: RunSpec) -> dict[str, list[tuple[int, float]]]:
    source = run.path / "tensorboard" if (run.path / "tensorboard").is_dir() else run.path
    accumulator = EventAccumulator(str(source), size_guidance={"scalars": 0})
    accumulator.Reload()
    histories: dict[str, list[tuple[int, float]]] = {}
    for tag in sorted(accumulator.Tags().get("scalars", [])):
        points = [
            (int(event.step), float(event.value))
            for event in accumulator.Scalars(tag)
            if math.isfinite(float(event.value))
        ]
        if points:
            histories[tag] = points
    return histories


def smooth(values: np.ndarray) -> np.ndarray:
    if values.size < 9:
        return values
    window = min(201, max(5, (values.size // 80) * 2 + 1))
    if window >= values.size:
        window = values.size - 1 if values.size % 2 == 0 else values.size
    if window < 3:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: values.size]


def metric_ylabel(tag: str) -> str:
    lowered = tag.lower()
    if "accuracy" in lowered or "within" in lowered or lowered.endswith("/rate"):
        return "Fraction"
    if "learning_rate" in lowered:
        return "Learning rate"
    if "gradient_norm" in lowered:
        return "Gradient norm"
    if "mae" in lowered or "error_mm" in lowered:
        return "Error (mm)"
    if "loss" in lowered:
        return "Loss"
    return "Value"


def style_axis(axis: plt.Axes, tag: str) -> None:
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel(metric_ylabel(tag))
    axis.grid(True, color="#d8dde5", linewidth=0.7, alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    lowered = tag.lower()
    if "accuracy" in lowered or "within" in lowered or lowered.endswith("/rate"):
        axis.set_ylim(-0.03, 1.03)


def plot_single(run: RunSpec, tag: str, points: list[tuple[int, float]], output: Path) -> None:
    steps = np.asarray([point[0] for point in points], dtype=np.int64)
    values = np.asarray([point[1] for point in points], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(10, 5.625), constrained_layout=True)
    if values.size >= 9:
        axis.plot(steps, values, color="#9aa6b2", linewidth=0.7, alpha=0.42, label="raw")
        axis.plot(steps, smooth(values), color="#1769aa", linewidth=2.0, label="smoothed")
        axis.legend(frameon=False)
    else:
        axis.plot(steps, values, color="#1769aa", marker="o", linewidth=2.0)
    axis.set_title(f"{run.label}: {tag}", loc="left", fontsize=12, fontweight="semibold")
    style_axis(axis, tag)
    figure.savefig(output, dpi=160, facecolor="white")
    plt.close(figure)


def plot_comparison(
    tag: str,
    series: list[tuple[RunSpec, list[tuple[int, float]]]],
    output: Path,
) -> None:
    colors = ("#1769aa", "#d1495b", "#2a9d8f", "#7a5195")
    figure, axis = plt.subplots(figsize=(10, 5.625), constrained_layout=True)
    for index, (run, points) in enumerate(series):
        steps = np.asarray([point[0] for point in points], dtype=np.int64)
        values = np.asarray([point[1] for point in points], dtype=np.float64)
        shown = smooth(values) if values.size >= 9 else values
        axis.plot(steps, shown, color=colors[index % len(colors)], linewidth=1.8, label=run.label)
    axis.set_title(f"Run comparison: {tag}", loc="left", fontsize=12, fontweight="semibold")
    style_axis(axis, tag)
    axis.legend(frameon=False)
    figure.savefig(output, dpi=160, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=parse_run, help="LABEL=PATH")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    histories: dict[str, dict[str, list[tuple[int, float]]]] = {}
    manifest: dict[str, object] = {"schema": "cad_autonomous.training_curve_export.v1", "runs": {}}

    for run in args.run:
        run_history = load_scalars(run)
        histories[run.label] = run_history
        run_output = output / safe_name(run.label)
        run_output.mkdir()
        run_manifest = {"source": str(run.path), "scalar_count": len(run_history), "scalars": {}}
        for tag, points in run_history.items():
            filename = safe_name(tag) + ".png"
            plot_single(run, tag, points, run_output / filename)
            run_manifest["scalars"][tag] = {
                "points": len(points),
                "first_step": points[0][0],
                "last_step": points[-1][0],
                "first_value": points[0][1],
                "last_value": points[-1][1],
                "png": str((run_output / filename).relative_to(output)),
            }
        manifest["runs"][run.label] = run_manifest

    comparison_output = output / "comparisons"
    comparison_output.mkdir()
    all_tags = sorted({tag for history in histories.values() for tag in history})
    comparison_count = 0
    for tag in all_tags:
        series = [(run, histories[run.label][tag]) for run in args.run if tag in histories[run.label]]
        if len(series) < 2:
            continue
        plot_comparison(tag, series, comparison_output / (safe_name(tag) + ".png"))
        comparison_count += 1
    manifest["comparison_scalar_count"] = comparison_count
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "output": str(output),
        "runs": {label: len(history) for label, history in histories.items()},
        "comparisons": comparison_count,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
