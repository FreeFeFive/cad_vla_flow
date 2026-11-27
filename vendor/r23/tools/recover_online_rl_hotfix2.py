#!/usr/bin/env python3
"""Recover original R22/Hotfix1 before its first committed online update."""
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

import recover_online_rl as previous
from cad_vla_flow.online_rl_core import SCHEMA, ALGORITHM, atomic_json, atomic_torch, sha256

ROOT, base, runner = previous.ROOT, previous.base, previous.runner


def checkpoint_meta(payload, config_hash):
    meta = payload.get("online_rl") or {}
    if meta.get("schema") != SCHEMA or meta.get("algorithm") != ALGORITHM or meta.get("config_sha256") != config_hash:
        raise ValueError("checkpoint does not match failed run config/algorithm")
    if any(meta.get(key) != 0 for key in ("iteration", "actor_updates", "value_updates")) or payload.get("rl_trained"):
        raise ValueError("Hotfix2 recovery requires zero committed online updates")
    for key in ("model", "online_actor_optimizer", "online_value_optimizer", "online_value", "online_rng"):
        if key not in payload:
            raise ValueError("incomplete online checkpoint: "+key)
    if meta.get("best_score") is None:
        if meta.get("best_iteration") is not None or meta.get("validated_iteration") is not None:
            raise ValueError("inconsistent unvalidated checkpoint")
    elif meta.get("best_iteration") != 0 or meta.get("validated_iteration") != 0:
        raise ValueError("inconsistent baseline checkpoint")
    return dict(meta)


def recover(old, run):
    old, run = old.expanduser().resolve(), run.expanduser().resolve()
    if run == old or old in run.parents or run in old.parents:
        raise ValueError("recovery directory must be separate from failed run")
    if run.exists():
        raise FileExistsError(f"run already exists: {run}")
    with (old/".worker.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = [base.read(ROOT/name) for name in ("R22_HOTFIX1_BASE_SOURCES.json", "R22_HOTFIX2_BASE_SOURCES.json")]
        cfg, launch = previous.verify_old_run(old, supported_sources=sources)
        dependencies = previous.migrated_dependencies(old)
        import torch
        latest_hash = sha256(old/"latest.pt")
        payload = torch.load(old/"latest.pt", map_location="cpu", weights_only=False)
        meta = checkpoint_meta(payload, launch["config_sha256"])
        baseline_ready = meta["best_score"] is not None
        validation, best_hash = None, None
        if baseline_ready:
            best_hash = sha256(old/"best.pt")
            validation = base.read(old/"best_validation.json")
            if (validation.get("event") != "validation" or validation.get("iteration") != 0
                    or validation.get("policy_version") != 0 or validation.get("mean_reward") != meta["best_score"]):
                raise ValueError("saved baseline validation does not match latest checkpoint")
        cfg = copy.deepcopy(cfg)
        cfg["paths"]["run_dir"] = str(run)
        run.mkdir(parents=True, exist_ok=False)
        atomic_json(run/"config.json", cfg)
        config_hash = sha256(run/"config.json")
        payload["online_rl"] = {**meta, "config_sha256":config_hash}
        atomic_torch(run/"latest.pt", payload)
        del payload  # Avoid holding two full actor checkpoints simultaneously.
        checkpoints = {"latest.pt":dict(original_sha256=latest_hash, migrated_sha256=sha256(run/"latest.pt"))}
        if baseline_ready:
            best = torch.load(old/"best.pt", map_location="cpu", weights_only=False)
            best_meta = checkpoint_meta(best, launch["config_sha256"])
            if best_meta != meta:
                raise ValueError("baseline best/latest checkpoint metadata differs")
            best["online_rl"] = {**best_meta, "config_sha256":config_hash}
            atomic_torch(run/"best.pt", best)
            del best
            atomic_json(run/"best_validation.json", validation)
            # Import only the committed baseline event, never a failed update.
            import json
            (run/"online_metrics.jsonl").write_text(json.dumps(
                {**validation, "recovered_from":str(old)}, allow_nan=False)+"\n")
            checkpoints["best.pt"] = dict(original_sha256=best_hash, migrated_sha256=sha256(run/"best.pt"))
        for name, record in checkpoints.items():
            if sha256(old/name) != record["original_sha256"]:
                raise ValueError("source checkpoint changed during migration: "+name)
        mode = "resume_after_baseline_repeat_iteration_1" if baseline_ready else "resume_initialization_repeat_baseline"
        receipt = dict(schema="cad_vla_flow.r22_hotfix2_recovery.v1", created=base.now(), mode=mode,
            failed_run=str(old), checkpoints=checkpoints, baseline_validation_preserved=baseline_ready,
            original_config_sha256=launch["config_sha256"], config_sha256=config_hash,
            changed_config_fields=["paths.run_dir"], changed_checkpoint_fields=["online_rl.config_sha256"],
            preserved=["actor", "value", "actor_optimizer", "value_optimizer", "rng", "online_settings", "selected_data"],
            resume_checkpoint_iteration=0, next_training_iteration=1, actor_updates=0, value_updates=0,
            failed_in_memory_partial_update_reused=False)
        atomic_json(run/"RECOVERY.json", receipt)
        atomic_json(run/"launch.json", {**launch, "created":base.now(), "config_sha256":config_hash,
            "sources":base.source_hashes(), "hotfix_recovery":receipt})
        if dependencies is not None:
            atomic_json(run/"dependencies.json", dependencies)
        atomic_json(run/"FINAL_STATUS.json", dict(status="PREPARED", technical_completion=False,
            quality_completion=None, rl_trained=False, algorithm=ALGORITHM, recovery_mode=mode))
        runner.verify_launch(run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    old = args.failed_run.expanduser().resolve()
    run = args.run_dir or old.parent/("cad_flow_online_rl_r22_hotfix2_"+dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run = recover(old, run)
    receipt = base.read(run/"RECOVERY.json")
    print("OLD_RUN="+str(old), flush=True)
    print("ONLINE_RUN="+str(run), flush=True)
    print("RECOVERY_MODE="+receipt["mode"], flush=True)
    print("恢复最后完整 checkpoint 的 Actor、V、两套优化器、随机状态；第 1 轮候选重新采样。", flush=True)
    print("BASELINE_VALIDATION_PRESERVED="+str(receipt["baseline_validation_preserved"]), flush=True)
    print("RESUME="+shlex.join(["env", "CUDA_VISIBLE_DEVICES="+os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "PYTHON_BIN="+sys.executable, "bash", str(ROOT/"run_online_rl.sh"), "--run-dir", str(run), "--resume"]), flush=True)
    if args.start:
        return subprocess.call([sys.executable, "-u", str(ROOT/"tools/run_online_rl.py"),
            "--run-dir", str(run), "--resume"], cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
