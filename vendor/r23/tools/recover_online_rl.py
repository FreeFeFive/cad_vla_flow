#!/usr/bin/env python3
"""Recover the R22 iteration-0 JSON failure into a separate Hotfix1 run."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys

import run_online_rl as runner
from cad_vla_flow.online_rl_core import SCHEMA, ALGORITHM, OnlineSettings, atomic_json, atomic_torch, sha256

ROOT = runner.ROOT
base = runner.base


def verify_old_run(old, supported_sources=None):
    status, cfg, launch = (base.read(old/name) for name in ("FINAL_STATUS.json", "config.json", "launch.json"))
    if status.get("status") != "FAILED":
        raise ValueError("recovery requires a FAILED R22 run")
    if supported_sources is None:
        supported_sources = [base.read(ROOT/"R22_HOTFIX1_BASE_SOURCES.json")]
    if launch.get("schema") != SCHEMA or launch.get("sources") not in supported_sources:
        raise ValueError("failed run is not the original supported R22 release")
    if launch["config_sha256"] != sha256(old/"config.json"):
        raise ValueError("failed run config changed")
    if launch["python"] != sys.executable or launch["cuda_visible_devices"] != os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("use the failed run's original Python and CUDA_VISIBLE_DEVICES")
    for key in ("source_config", "source_checkpoint"):
        if sha256(launch[key]) != launch[key+"_sha256"]:
            raise ValueError("original R21 initialization changed: "+key)
    if base.bindings(cfg) != launch["inputs"]:
        raise ValueError("selected inputs or pretrained assets changed")
    OnlineSettings(**cfg["online_rl"]).validate()
    return cfg, launch


def migrated_dependencies(old):
    """Verify old dependency content, then bind local imports to the hotfix."""
    path = old/"dependencies.json"
    if not path.exists():
        return None
    dependencies = base.read(path)
    result = copy.deepcopy(dependencies)
    for module, entry in dependencies.items():
        if sha256(entry["path"]) != entry["sha256"]:
            raise ValueError("dependency changed since failed run: "+module)
        if module.startswith("cad_vla_flow."):
            new_path = ROOT/"src"/Path(*module.split(".")).with_suffix(".py")
            result[module] = dict(path=str(new_path), sha256=sha256(new_path))
    return result


def recover(old, run):
    old, run = old.expanduser().resolve(), run.expanduser().resolve()
    if run == old or old in run.parents or run in old.parents:
        raise ValueError("recovery directory must be separate from the failed run")
    if run.exists():
        raise FileExistsError(f"run already exists: {run}")
    # Read-only open: old checkpoints, logs, config and even lock mtime stay intact.
    with (old/".worker.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, launch = verify_old_run(old)
        dependencies = migrated_dependencies(old)
        checkpoint = old/"latest.pt"
        checkpoint_hash = sha256(checkpoint)
        import torch
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        meta = payload.get("online_rl") or {}
        if meta.get("schema") != SCHEMA or meta.get("algorithm") != ALGORITHM or meta.get("config_sha256") != launch["config_sha256"]:
            raise ValueError("latest.pt does not match the failed R22 config/algorithm")
        if any(meta.get(key) != 0 for key in ("iteration", "actor_updates", "value_updates")):
            raise ValueError("this recovery targets iteration-0 baseline failure only; trained runs need separate migration")
        if any(meta.get(key) is not None for key in ("best_score", "best_iteration", "validated_iteration")) or payload.get("rl_trained"):
            raise ValueError("checkpoint already contains completed validation or RL updates")
        for key in ("model", "online_actor_optimizer", "online_value_optimizer", "online_value", "online_rng"):
            if key not in payload:
                raise ValueError("incomplete online checkpoint: "+key)
        cfg = copy.deepcopy(cfg)
        cfg["paths"]["run_dir"] = str(run)
        run.mkdir(parents=True, exist_ok=False)
        atomic_json(run/"config.json", cfg)
        config_hash = sha256(run/"config.json")
        payload["online_rl"] = {**meta, "config_sha256":config_hash}
        atomic_torch(run/"latest.pt", payload)
        if sha256(checkpoint) != checkpoint_hash:
            raise ValueError("failed checkpoint changed during recovery")
        receipt = dict(schema="cad_vla_flow.r22_hotfix1_recovery.v1", created=base.now(),
            mode="resume_saved_online_initialization_and_repeat_baseline", failed_run=str(old),
            original_checkpoint=str(checkpoint), original_checkpoint_sha256=checkpoint_hash,
            migrated_checkpoint_sha256=sha256(run/"latest.pt"),
            original_config_sha256=launch["config_sha256"], config_sha256=config_hash,
            changed_config_fields=["paths.run_dir"], changed_checkpoint_fields=["online_rl.config_sha256"],
            preserved=["actor", "value", "actor_optimizer", "value_optimizer", "rng", "online_settings", "selected_data"],
            restart_iteration=0, actor_updates=0, value_updates=0)
        atomic_json(run/"RECOVERY.json", receipt)
        new_launch = {**launch, "created":base.now(), "config_sha256":config_hash,
            "sources":base.source_hashes(), "hotfix_recovery":receipt}
        atomic_json(run/"launch.json", new_launch)
        if dependencies is not None:
            atomic_json(run/"dependencies.json", dependencies)
        atomic_json(run/"FINAL_STATUS.json", dict(status="PREPARED", technical_completion=False,
            quality_completion=None, rl_trained=False, algorithm=ALGORITHM, recovery_mode=receipt["mode"]))
        runner.verify_launch(run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    old = args.failed_run.expanduser().resolve()
    run = args.run_dir or old.parent/("cad_flow_online_rl_r22_hotfix1_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run = recover(old, run)
    command = [sys.executable, "-u", str(ROOT/"tools/run_online_rl.py"), "--run-dir", str(run), "--resume"]
    print("OLD_RUN="+str(old), flush=True)
    print("ONLINE_RUN="+str(run), flush=True)
    print("RECOVERY_MODE=resume_saved_online_initialization_and_repeat_baseline", flush=True)
    print("保留原 Actor、V、两套优化器、随机状态与小批量数据；重新执行第 0 轮基线验证。", flush=True)
    print("RESUME="+shlex.join(["env", "CUDA_VISIBLE_DEVICES="+os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "PYTHON_BIN="+sys.executable, "bash", str(ROOT/"run_online_rl.sh"), "--run-dir", str(run), "--resume"]), flush=True)
    if args.start:
        return subprocess.call(command, cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
