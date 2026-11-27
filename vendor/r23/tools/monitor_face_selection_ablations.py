"""Read suite and variant progress without importing torch or opening CAD files."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import time

from run_face_selection_ablations import process_starttime


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def snapshot(run_dir: Path) -> bool:
    state = read(run_dir / "state.json")
    suite = read(run_dir / "suite.json")
    final = read(run_dir / "FINAL_STATUS.json")
    pid = state.get("pid")
    alive = bool(pid and process_starttime(int(pid)) == state.get("pid_starttime") and state.get("pid_starttime") != "unavailable")
    status = state.get("status", "not started")
    print(f"[{dt.datetime.now().astimezone().isoformat(timespec='seconds')}] {run_dir}", flush=True)
    print(f"status={status} pid={pid} alive={alive} heartbeat={state.get('updated_at')} phase={state.get('phase')} variant={state.get('variant')}")
    if status == "running" and not alive:
        print("STALE: runner is not alive; this is not successful completion. Inspect logs before --resume.")
    if suite:
        print(f"preset={suite.get('preset')} dense_parent={state.get('dense_parent', 'pending')} (validation-only selection)")
    for variant in "ABCDE":
        progress = read(run_dir / variant / "progress.json")
        result = read(run_dir / variant / "result.json")
        phases = state.get("variants", {}).get(variant, {})
        val = result.get("validation") or {}
        test = result.get("test") or {}
        print(f"  {variant}: train={phases.get('validation', 'pending')} test={phases.get('test', 'pending')} "
              f"phase={progress.get('phase', '-')} step={progress.get('step', result.get('steps', '-'))}/{progress.get('steps', result.get('steps', '-'))} "
              f"val_pointer@1={val.get('pointer_top1', '-')} val_pointer@8={val.get('pointer_top8', '-')} "
              f"test_pointer@1={test.get('pointer_top1', '-')}")
    if state.get("error"):
        print("ERROR=" + state["error"])
    print(f"FINAL_STATUS={final.get('status', 'pending')} technical_completion={final.get('technical_completion', False)}")
    print(f"summary={run_dir / 'summary.md'} log={run_dir / 'suite.log'}", flush=True)
    return status in {"complete", "failed", "interrupted"} or (status == "running" and not alive)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--watch", type=float, default=0, metavar="SECONDS")
    args = parser.parse_args()
    if args.watch < 0:
        parser.error("--watch must be nonnegative")
    if not (args.run_dir / "suite.json").is_file():
        parser.error(f"Suite not found: {args.run_dir}")
    try:
        while True:
            terminal = snapshot(args.run_dir.resolve())
            if not args.watch or terminal:
                return
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
