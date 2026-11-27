"""Plot multimodal encoder training curves from metrics.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_metrics(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def as_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("runs/multimodal_encoder/metrics.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/multimodal_encoder/metrics.png"))
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required. Install it with `pip install matplotlib`.") from exc

    rows = read_metrics(args.metrics)
    if not rows:
        raise ValueError(f"No rows found in {args.metrics}")

    metric_names = ["total", "text_image", "text_point", "image_point", "operation"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axes_flat = axes.flatten()

    for axis, metric_name in zip(axes_flat, metric_names):
        for split in ("train", "val"):
            split_rows = [row for row in rows if row["split"] == split]
            xs = [int(row["epoch"]) for row in split_rows]
            ys = [as_float(row.get(metric_name)) for row in split_rows]
            pairs = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if not pairs:
                continue
            axis.plot([x for x, _ in pairs], [y for _, y in pairs], marker="o", label=split)
        axis.set_title(metric_name)
        axis.set_xlabel("epoch")
        axis.set_ylabel("loss")
        axis.grid(True, alpha=0.3)
        axis.legend()

    axes_flat[-1].axis("off")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"saved_plot={args.out}")


if __name__ == "__main__":
    main()
