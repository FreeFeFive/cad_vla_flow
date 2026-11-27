#!/usr/bin/env python3
"""Start a reviewed pipeline in the background without overwriting any run."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--smoke-evidence", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    log = args.run_dir.with_name(args.run_dir.name + "_launcher.log")
    if args.run_dir.exists() or log.exists():
        raise FileExistsError("run or launcher log exists")
    command = [sys.executable, str(root / "tools/run_multiview_dagger.py"),
               "--run-dir", str(args.run_dir), "--mode", args.mode]
    if args.smoke_evidence:
        command += ["--smoke-evidence", str(args.smoke_evidence)]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True,
                                   stdin=subprocess.DEVNULL)
    print(f"PID={process.pid}\nRUN={args.run_dir}\nLOG={log}")


if __name__ == "__main__":
    main()
