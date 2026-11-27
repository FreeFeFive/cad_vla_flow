#!/usr/bin/env python3
"""Run one deterministic shard of the capacity-data grid on one GPU."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--summarizer", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    return parser.parse_args()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    args = parse_args()
    if args.world_size <= 0 or not 0 <= args.rank < args.world_size:
        raise ValueError("invalid worker rank/world size")
    plan = json.loads(args.plan.resolve().read_text(encoding="utf-8"))
    suite_root = Path(plan["suite_root"])
    worker_status = suite_root / f"worker_{args.rank}.json"
    jobs = [
        job for job in plan["jobs"]
        if int(job["worker_rank"]) == args.rank
    ]
    failures = 0
    for local_index, job in enumerate(jobs):
        run_dir = Path(job["run_dir"])
        log_path = Path(job["log"])
        log_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(worker_status, {
            "schema": "cad_vla_flow.capacity_grid_worker.v1",
            "status": "RUNNING",
            "rank": args.rank,
            "gpu": args.gpu,
            "job": job["cell"],
            "completed": local_index,
            "assigned": len(jobs),
            "updated_at": utc_now(),
        })
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        environment.setdefault("PYTHONNOUSERSITE", "1")
        environment.setdefault("PYTHONUNBUFFERED", "1")
        environment.setdefault("TOKENIZERS_PARALLELISM", "false")
        with log_path.open("w", encoding="utf-8") as log_stream:
            process = subprocess.Popen(
                [
                    str(args.python.resolve()), str(args.trainer.resolve()),
                    "--config", str(Path(job["config"])), "--device", "cuda",
                ],
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            (run_dir / "train.pid").write_text(f"{process.pid}\n", encoding="ascii")
            stat_path = Path(f"/proc/{process.pid}/stat")
            if stat_path.is_file():
                starttime = stat_path.read_text(encoding="ascii").split()[21]
                (run_dir / "train.pid_starttime").write_text(
                    f"{starttime}\n", encoding="ascii"
                )
            code = process.wait()
        (run_dir / ".train_exit_code").write_text(f"{code}\n", encoding="ascii")
        atomic_json(run_dir / "job_status.json", {
            "schema": "cad_vla_flow.capacity_grid_job.v1",
            "status": "PASS" if code == 0 else "FAIL",
            "exit_code": code,
            "gpu": args.gpu,
            "cell": job["cell"],
            "completed_at": utc_now(),
        })
        failures += int(code != 0)

    atomic_json(worker_status, {
        "schema": "cad_vla_flow.capacity_grid_worker.v1",
        "status": "PASS" if failures == 0 else "FAIL",
        "rank": args.rank,
        "gpu": args.gpu,
        "completed": len(jobs),
        "assigned": len(jobs),
        "failures": failures,
        "updated_at": utc_now(),
    })
    if args.rank == 0:
        while not all(
            (Path(job["run_dir"]) / ".train_exit_code").is_file()
            for job in plan["jobs"]
        ):
            time.sleep(10.0)
        subprocess.run(
            [
                str(args.python.resolve()), str(args.summarizer.resolve()),
                "--plan", str(args.plan.resolve()),
            ],
            check=False,
        )


if __name__ == "__main__":
    main()
