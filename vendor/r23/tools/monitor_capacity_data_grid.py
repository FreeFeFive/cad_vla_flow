#!/usr/bin/env python3
"""Read-only monitor for the capacity-data grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def tail_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 512 * 1024))
        if stream.tell():
            stream.readline()
        lines = stream.read().decode("utf-8", errors="replace").splitlines()
    events = []
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def is_running(run_dir: Path) -> bool:
    pid_path = run_dir / "train.pid"
    if not pid_path.is_file():
        return False
    try:
        pid = int(pid_path.read_text().strip())
    except ValueError:
        return False
    return Path(f"/proc/{pid}/stat").is_file()


def main() -> None:
    args = parse_args()
    root = args.run_dir.resolve()
    plan = json.loads((root / "grid_plan.json").read_text(encoding="utf-8"))
    print("=" * 112)
    print("CAD-VLA-FLOW Capacity x Data Grid E1")
    print("=" * 112)
    print(f"suite       : {root}")
    print(f"cells       : {len(plan['jobs'])}  models={plan['models']}  data={plan['data_sizes']}")
    print(f"protocol    : {plan['epochs']} epochs, batch={plan['batch_size']}, replicas={plan['replicates']}")
    print()
    print("cell                     gpu  state       step/total   phase               val_score  op@1   ptr@1")
    print("-" * 112)
    completed = failed = running = 0
    for job in plan["jobs"]:
        run_dir = Path(job["run_dir"])
        exit_path = run_dir / ".train_exit_code"
        if exit_path.is_file():
            code = int(exit_path.read_text().strip())
            state = "PASS" if code == 0 else f"FAIL({code})"
            completed += int(code == 0)
            failed += int(code != 0)
        elif is_running(run_dir):
            state = "RUNNING"
            running += 1
        else:
            state = "WAITING"
        events = tail_events(run_dir / "metrics.jsonl")
        train = next((value for value in reversed(events) if value.get("event") == "train"), {})
        validation = next((value for value in reversed(events) if value.get("event") == "validation"), {})
        step = int(train.get("step", validation.get("step", 0)))
        phase = str(train.get("phase", validation.get("phase", "-")))
        score = validation.get("score")
        if score is None:
            score = validation.get("val/checkpoint_selection_score")
        metrics = validation.get("metrics") if isinstance(validation.get("metrics"), dict) else validation
        op = metrics.get("val/acc_skeleton_operation")
        pointer = metrics.get("val/acc_skeleton_pointer")
        gpu = str((run_dir / "job_status.json"))
        job_status = run_dir / "job_status.json"
        gpu_value = "-"
        if job_status.is_file():
            gpu_value = str(json.loads(job_status.read_text(encoding="utf-8")).get("gpu", "-"))
        elif state == "RUNNING":
            gpu_value = str(job.get("worker_rank", "-"))
        def fmt(value: Any) -> str:
            try:
                return f"{float(value):.3f}"
            except (TypeError, ValueError):
                return "-"
        print(
            f"{job['cell']:<24} {gpu_value:>3}  {state:<11} "
            f"{step:>5}/{int(job['steps']):<5} {phase:<19} "
            f"{fmt(score):>9} {fmt(op):>6} {fmt(pointer):>6}"
        )
    print("-" * 112)
    print(f"completed={completed}/{len(plan['jobs'])}  running={running}  failed={failed}")
    final_path = root / "FINAL_STATUS.json"
    if final_path.is_file():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        print(f"final       : {final.get('status')}  scientific_ready={final.get('scientific_conclusion_ready')}")
        print(f"summary     : {root / 'capacity_data_grid_summary.md'}")


if __name__ == "__main__":
    main()
