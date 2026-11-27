#!/usr/bin/env python3
"""Display lightweight pipeline and per-worker progress bars."""
import argparse
import json
from pathlib import Path
import time


def bar(done, total, width=28):
    fraction = min(1.0, done / max(1, total))
    filled = int(fraction * width)
    return "[" + "#" * filled + "-" * (width - filled) + f"] {done}/{total}"


def display(run):
    status_path = run / "status.json"
    if not status_path.is_file():
        print("等待流程创建状态文件", flush=True)
        return False
    state = json.loads(status_path.read_text())
    stages = state.get("stages", [])
    done = sum(stage.get("status") == "COMPLETE" for stage in stages)
    print(f"{state['status']} {bar(done, state['planned_stage_count'])} "
          f"已运行 {state.get('elapsed_seconds', 0)/3600:.2f}h", flush=True)
    if stages:
        stage = stages[-1]
        print("阶段: " + stage["name"], flush=True)
        for job in stage["jobs"]:
            command = job["command"]
            option = "--output-dir" if "--output-dir" in command else "--run-dir"
            directory = Path(command[command.index(option) + 1])
            path = directory / "status.json"
            if not path.is_file():
                path = directory / "progress.json"
            progress = json.loads(path.read_text()) if path.is_file() else {}
            count = progress.get("processed", progress.get("attempted_transitions", progress.get("step", 0)))
            total = progress.get("candidates", progress.get("planned_transitions", progress.get("total", 0)))
            if progress.get("stage") in ("discrete", "flow"):
                option = "--stage1-steps" if progress["stage"] == "discrete" else "--stage2-steps"
                total = int(command[command.index(option) + 1])
            text = bar(count, total) if total else str(count)
            print(f"  GPU{job['gpu']} PID={job['pid']} {progress.get('status', job['status'])} {text}", flush=True)
    if state.get("error"):
        print(state["error"], flush=True)
    return state["status"] in {"COMPLETE", "FAILED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        if display(args.run_dir) or args.once:
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
