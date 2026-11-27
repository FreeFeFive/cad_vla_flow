#!/usr/bin/env python3
"""Start a bounded Q-guided online-RL run from an existing R21 checkpoint."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import run_dense1088_full as base
from cad_vla_flow.online_rl_core import SCHEMA, ALGORITHM, OnlineSettings, sha256, atomic_json


def verify_launch(run):
    launch = base.read(run/"launch.json")
    cfg = base.read(run/"config.json")
    if launch["config_sha256"] != sha256(run/"config.json") or launch["sources"] != base.source_hashes():
        raise ValueError("online config/source changed; prepare a separate run")
    if launch["python"] != sys.executable or launch["cuda_visible_devices"] != os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("online Python/GPU environment differs from launch")
    if sha256(launch["source_config"]) != launch["source_config_sha256"] or sha256(launch["source_checkpoint"]) != launch["source_checkpoint_sha256"]:
        raise ValueError("source R21 config/checkpoint changed")
    if base.bindings(cfg) != launch["inputs"]:
        raise ValueError("selected inputs or pretrained assets changed")
    return launch, cfg


def prepare(args):
    source = args.source_run.expanduser().resolve()
    source_config = source/"config.json"
    cfg = base.read(source_config)
    if base.read(source/"FINAL_STATUS.json").get("status") != "COMPLETE":
        raise ValueError("finish the source R21 run before starting online RL")
    from cad_vla_flow.dense1088_contract import validate_dense1088_model_config
    if validate_dense1088_model_config(cfg["model"]) is None:
        raise ValueError("online RL requires the C-based R21 dense1088 full model")
    if not cfg["data"].get("smoke_subset_receipt") or cfg["data"].get("test_manifest"):
        raise ValueError("R23 Q-Critic requires the bounded Hotfix1 train/val source")
    checkpoint = (args.checkpoint or source/"best.pt").resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    settings = OnlineSettings(iterations=args.iterations, candidates=args.candidates,
        eval_every=args.eval_every, eval_rows=args.eval_rows, actor_lr=args.actor_lr,
        value_lr=args.value_lr, seed=args.seed, freecad_timeout=args.freecad_timeout).validate()
    run = (args.run_dir or args.run_parent/("cad_flow_online_rl_r23_qcritic_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if source == run or source in run.parents or run in source.parents:
        raise ValueError("online run must be separate from the source run")
    if run.exists():
        raise FileExistsError(f"run already exists: {run}")
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["run_dir"] = str(run)
    cfg["project"]["training_policy"] = ALGORITHM
    cfg["online_rl"] = settings.to_dict()
    cfg["online_rl_environment"] = dict(schema=SCHEMA, freecad_cmd=str(args.freecad),
        horizon="one_complete_CAD_edit", reward_target="surrogate_next.step", offline_rl_samples_required=0,
        init_checkpoint=str(checkpoint), source_run=str(source), algorithm=ALGORITHM)
    inputs = base.bindings(cfg)
    run.mkdir(parents=True, exist_ok=False)
    atomic_json(run/"config.json", cfg)
    atomic_json(run/"launch.json", dict(schema=SCHEMA, created=base.now(),
        source_config=str(source_config), source_config_sha256=sha256(source_config),
        source_checkpoint=str(checkpoint), source_checkpoint_sha256=sha256(checkpoint),
        config_sha256=sha256(run/"config.json"), inputs=inputs, sources=base.source_hashes(),
        python=sys.executable, device=args.device, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "")))
    atomic_json(run/"FINAL_STATUS.json", dict(status="PREPARED", technical_completion=False,
        quality_completion=None, rl_trained=False, algorithm=ALGORITHM))
    return run


def train_process(run, resume):
    launch, config = verify_launch(run)
    import torch
    from cad_vla_flow.online_rl_engine import OnlineLoop, seed_all
    from cad_vla_flow.online_rl_runtime import OnlineRuntime
    settings = OnlineSettings(**config["online_rl"]).validate()
    seed_all(settings.seed)
    checkpoint = run/"latest.pt" if resume else Path(launch["source_checkpoint"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # Supervised optimizer history is not offline RL data and is not resumed.
    payload.pop("optimizer", None)
    runtime = OnlineRuntime(config, payload, settings, launch["device"], config["online_rl_environment"]["freecad_cmd"])
    loop = OnlineLoop(runtime, settings, run, launch["config_sha256"], resume=payload if resume else None)
    payload.pop("model", None)
    loop.run_training()
    return 0


def worker(run, resume):
    with (run/".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = None
        status = dict(status="RUNNING", phase="preflight", technical_completion=False, quality_completion=None,
            pid=os.getpid(), pid_starttime=base.process_start(os.getpid()), heartbeat=base.now(), rl_trained=False)
        atomic_json(run/"FINAL_STATUS.json", status)
        try:
            launch, cfg = verify_launch(run)
            dependencies = base.runtime_check(launch["device"])
            if (run/"dependencies.json").exists() and base.read(run/"dependencies.json") != dependencies:
                raise ValueError("external dependency code changed since online launch")
            atomic_json(run/"dependencies.json", dependencies)
            command = [sys.executable,"-u",str(Path(__file__).resolve()),"--train-process","--run-dir",str(run)]
            if resume: command.append("--resume")
            with (run/"train.log").open("a") as log:
                child_started = base.now()
                child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                status.update(phase="online_collect_execute_update", train_pid=child.pid)
                while child.poll() is None:
                    status["heartbeat"] = base.now()
                    atomic_json(run/"FINAL_STATUS.json", status)
                    try: child.wait(timeout=10)
                    except subprocess.TimeoutExpired: pass
            if child.returncode:
                failure = base.read(run/"TRAIN_ERROR.json") if (run/"TRAIN_ERROR.json").is_file() else {}
                detail = failure.get("error", "") if failure.get("time", "") >= child_started else ""
                raise RuntimeError(f"online trainer exited {child.returncode}: {detail}; inspect {run/'train.log'}")
            for name in ("best.pt", "latest.pt", "final.pt"):
                if not (run/name).is_file(): raise RuntimeError(f"online trainer returned without {name}")
            progress = base.read(run/"online_progress.json")
            if progress.get("event") != "complete": raise RuntimeError("online completion record missing")
            status.update(status="COMPLETE", phase="complete", technical_completion=True,
                rl_trained=bool(progress["rl_trained"]), actor_updates=progress["actor_updates"],
                value_updates=progress["value_updates"], note="Compare real-CAD validation to baseline; completion is not accuracy evidence.")
            return 0
        except BaseException as error:
            if child is not None and child.poll() is None:
                child.terminate()
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
            status.update(status="FAILED", phase="failed", error=f"{type(error).__name__}: {error}")
            traceback.print_exc()
            return 1
        finally:
            status["heartbeat"] = base.now()
            atomic_json(run/"FINAL_STATUS.json", status)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--run-parent", type=Path, default=Path("/data1/LFM_data/cad_vla_flow_runs"))
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-rows", type=int, default=4)
    p.add_argument("--actor-lr", type=float, default=1e-6)
    p.add_argument("--value-lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20260910)
    p.add_argument("--freecad", default=os.environ.get("FREECAD_CMD", "/usr/lib/freecad/bin/freecadcmd-python3"))
    p.add_argument("--freecad-timeout", type=int, default=120)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--foreground", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--start-prepared", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--train-process", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker or args.train_process:
        if args.run_dir is None: p.error("internal worker requires --run-dir")
        if args.train_process:
            try:
                return train_process(args.run_dir.resolve(), args.resume)
            except Exception as error:
                atomic_json(args.run_dir/"TRAIN_ERROR.json", dict(time=base.now(),
                    error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()))
                raise
        return worker(args.run_dir.resolve(), args.resume)
    if args.resume and args.start_prepared: p.error("choose --resume or --start-prepared")
    if args.resume or args.start_prepared:
        if args.run_dir is None: p.error("--resume/--start-prepared requires --run-dir")
        run = args.run_dir.resolve()
        current = base.read(run/"FINAL_STATUS.json")["status"]
        if current == "COMPLETE": raise ValueError("online run is already complete")
        if args.start_prepared and current != "PREPARED": raise ValueError("run is not PREPARED")
        if args.resume and not (run/"latest.pt").is_file(): raise FileNotFoundError("no latest.pt; create a separate run")
        with (run/".worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        if args.source_run is None: p.error("--source-run is required for a new online run")
        run = prepare(args)
    print("ONLINE_RUN="+str(run), flush=True)
    print("MONITOR="+shlex.join([sys.executable,str(ROOT/"tools/monitor_online_rl.py"),"--run-dir",str(run),"--watch","10"]), flush=True)
    print("No offline RL trajectories required. Fresh candidates are executed and ranked by Q(s,a) at every iteration.", flush=True)
    if args.prepare_only: return 0
    if args.foreground: return worker(run, args.resume)
    command = ["nohup",sys.executable,"-u",str(Path(__file__).resolve()),"--worker","--run-dir",str(run)]
    if args.resume: command.append("--resume")
    with (run/"launcher.log").open("a") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"LAUNCHED PID={child.pid}; check FINAL_STATUS.json and train.log", flush=True)
    return 0


if __name__ == "__main__":
    try: raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        traceback.print_exc()
        print(f"R23 stopped: {error}", file=sys.stderr)
        raise SystemExit(2)
