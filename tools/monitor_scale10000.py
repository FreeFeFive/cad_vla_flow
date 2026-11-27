#!/usr/bin/env python3
"""Render compact progress bars for the formal 10k single-step pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_RUN = Path(
    "/data1/LFM_data/cad_vla_flow_runs/"
    "cad_autonomous_real10000_language_fixed_single_step_20260924_v1"
)
TRAIN_ROWS = 10000
VAL_ROWS = 127
TOTAL_ROWS = TRAIN_ROWS + VAL_ROWS
DISCRETE_STEPS = 20000
FLOW_STEPS = 8000


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def progress_log(path: Path, event: str, key: str, *, split: str | None = None,
                 zero_based: bool = False) -> int:
    latest = 0
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if value.get("event") == event and (split is None or value.get("split") == split):
                    position = int(value.get(key, 0)) + (1 if zero_based else 0)
                    latest = max(latest, position)
    except OSError:
        pass
    return latest


def bar(name: str, completed: int, total: int, detail: str = "") -> str:
    completed = min(max(0, completed), total)
    width = 32
    filled = round(width * completed / total) if total else 0
    visual = "#" * filled + "-" * (width - filled)
    suffix = f"  {detail}" if detail else ""
    return f"{name:<10} [{visual}] {completed:>6}/{total:<6} {100 * completed / total:6.2f}%{suffix}"


def prepared_rows(run: Path) -> int:
    root = run / "prepared"
    return sum(sum(1 for _ in (root / split).glob("*.pt")) for split in ("train", "val"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run = args.run_dir

    selected = TOTAL_ROWS if (run / "selection" / "selection.json").is_file() else 0
    selection_detail = "complete" if selected else (
        "validating sealed sources" if (run / "selection" / "train.jsonl").is_file() else "pending"
    )

    dry_status = read_json(run / "dry_v1" / "status.json")
    dry_complete = 1 if dry_status.get("status") == "COMPLETE" else 0
    dry_detail = dry_status.get("status", "pending")

    prepared = TOTAL_ROWS if (run / "prepared" / "prepared.json").is_file() else prepared_rows(run)

    cache_report = read_json(run / "cache" / "cache_report.json")
    if cache_report.get("status") == "COMPLETE":
        cached = TOTAL_ROWS
    else:
        # Cache logs report every tenth zero-based row in each split.
        cached_train = progress_log(run / "logs" / "cache.log", "cached", "row",
                                    split="train", zero_based=True)
        cached_val = progress_log(run / "logs" / "cache.log", "cached", "row",
                                  split="val", zero_based=True)
        cached = min(TOTAL_ROWS, cached_train + cached_val)

    language_report = read_json(run / "language" / "cache_report.json")
    language = TOTAL_ROWS if language_report.get("status") == "COMPLETE" else progress_log(
        run / "logs" / "language.log", "language_cached", "completed"
    )

    train_status = read_json(run / "train_v1" / "status.json")
    train_state = train_status.get("status", "pending")
    if train_state == "COMPLETE":
        trained = DISCRETE_STEPS + FLOW_STEPS
    elif train_state == "TRAINING":
        step = int(train_status.get("step", 0))
        trained = step if train_status.get("stage") == "discrete" else DISCRETE_STEPS + step
    else:
        trained = 0

    print(f"run: {run}")
    print(bar("Selection", selected, TOTAL_ROWS, selection_detail))
    print(bar("Dry-run", dry_complete, 1, dry_detail))
    print(bar("Prepare", prepared, TOTAL_ROWS))
    print(bar("Cache", cached, TOTAL_ROWS))
    print(bar("Language", language, TOTAL_ROWS))
    print(bar("Train", trained, DISCRETE_STEPS + FLOW_STEPS, train_state))


if __name__ == "__main__":
    main()
