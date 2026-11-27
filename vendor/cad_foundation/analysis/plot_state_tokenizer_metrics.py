"""Plot geometry state tokenizer training curves."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def as_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("runs/state_tokenizer/metrics.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/state_tokenizer/metrics.png"))
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required. Install it with `pip install matplotlib`.") from exc

    with args.metrics.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in {args.metrics}")

    metric_names = ["total", "chamfer", "latent_l2"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)

    for axis, metric_name in zip(axes, metric_names):
        for split in ("train", "val"):
            split_rows = [row for row in rows if row["split"] == split]
            pairs = [
                (int(row["epoch"]), as_float(row.get(metric_name)))
                for row in split_rows
                if as_float(row.get(metric_name)) is not None
            ]
            if not pairs:
                continue
            axis.plot([x for x, _ in pairs], [y for _, y in pairs], marker="o", label=split)
        axis.set_title(metric_name)
        axis.set_xlabel("epoch")
        axis.set_ylabel("loss")
        axis.grid(True, alpha=0.3)
        axis.legend()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"saved_plot={args.out}")


if __name__ == "__main__":
    main()
