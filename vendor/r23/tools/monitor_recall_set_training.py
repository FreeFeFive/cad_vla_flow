#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def process_matches(pid: int, expected_start: str) -> bool:
    path = Path(f"/proc/{pid}/stat")
    if not path.is_file():
        return False
    try:
        return path.read_text().split()[21] == expected_start
    except (OSError, IndexError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--pid-starttime", required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir
    events = []
    metrics = root / "metrics.jsonl"
    if metrics.is_file():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if value.get("event") in {"train", "validation"}:
                events.append(value)
    train = next(
        (value for value in reversed(events) if value.get("event") == "train"),
        {},
    )
    validation = next(
        (
            value
            for value in reversed(events)
            if value.get("event") == "validation"
        ),
        {},
    )
    exit_path = root / ".train_exit_code"
    exit_code = exit_path.read_text().strip() if exit_path.is_file() else None
    running = process_matches(args.pid, args.pid_starttime)
    print("CAD-VLA-FLOW Recall-set R9 Smoke Training")
    print("=" * 76)
    print(f"process                : {'running' if running else 'stopped'}")
    print(f"step                   : {train.get('step', 0)}/400")
    print(f"phase                  : {train.get('phase', 'waiting')}")
    print(f"loss                   : {train.get('train/loss_total', 'N/A')}")
    print(f"recall-set active      : {train.get('train/recall_set_active', 'N/A')}")
    print(f"Profile FSQ tolerance@3: {train.get('train/recall_profile_geometry_fsq_tolerance_at3', 'N/A')}")
    print(f"Profile residual best : {train.get('train/profile_geometry_residual_best_branch_error', 'N/A')}")
    print(f"Distance residual best: {train.get('train/distance_residual_best_branch_error', 'N/A')}")
    print(f"val step               : {validation.get('step', 'N/A')}")
    print(f"val score              : {validation.get('score', validation.get('val/checkpoint_selection_score', 'N/A'))}")
    print(f"exit code              : {exit_code if exit_code is not None else 'RUNNING'}")
    print(f"run_dir                : {root}")
    print(f"log                    : {args.log}")


if __name__ == "__main__":
    main()
