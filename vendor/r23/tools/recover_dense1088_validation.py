#!/usr/bin/env python3
"""Prepare an isolated recovery run for the original R21 zero-batch bug."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import run_dense1088_full as runner

ROOT = Path(__file__).resolve().parents[1]
ERROR = "validation DataLoader produced zero batches"


def eligible(run: Path, baseline: dict) -> bool:
    try:
        return (
            runner.read(run / "FINAL_STATUS.json").get("status") == "FAILED"
            and runner.read(run / "config.json")["training"]["val_max_batches"] == 0
            and runner.read(run / "launch.json")["sources"] == baseline
            and ERROR in (run / "train.log").read_text(encoding="utf-8", errors="replace")
        )
    except (OSError, ValueError, KeyError):
        return False


def prepare(failed_run: Path, new_run: Path, *, baseline: dict | None = None) -> dict:
    old, new = failed_run.resolve(), new_run.resolve()
    baseline = baseline or runner.read(ROOT / "R21_HOTFIX1_BASE_SOURCES.json")
    if old == new or old in new.parents or new in old.parents:
        raise ValueError("recovery run must be separate from the failed run")
    if new.exists():
        raise FileExistsError(f"new run already exists: {new}")
    # Existing launcher owns this lock while a child is running. Opening an
    # existing lock read-only preserves the failed run's contents.
    with (old / ".worker.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not eligible(old, baseline):
            raise ValueError("run is not an unchanged original-R21 FAILED run with val_max_batches=0 and this exact validation error")
        previous = runner.read(old / "launch.json")
        if runner.digest(old / "config.json") != previous["config_sha256"]:
            raise ValueError("failed run config changed after launch; refusing automatic recovery")
        if previous["python"] != sys.executable:
            raise ValueError(f"use the original Python: {previous['python']}")
        config = runner.read(old / "config.json")
        runner.validate_dense1088_model_config(config["model"])
        if Path(config["paths"]["run_dir"]).resolve() != old:
            raise ValueError("failed config points to another run directory")
        # The smoke recovery intentionally avoids rehashing all parent
        # manifests/test inputs; selected rows are freshly bound below.
        # Full recovery retains exact original input bindings.
        is_smoke=config.get("dense1088_run",{}).get("preset")=="smoke"
        if not is_smoke:
            actual=runner.bindings(config)
            if any(actual.get(k)!=value for k,value in previous["inputs"].items()):
                raise ValueError("dataset, vocab, BRep index or pretrained weights changed")
        # No validation completed under the faulty 0-batch policy. Reject an
        # unexpected best checkpoint rather than silently resetting selection.
        if (old / "best.pt").exists() or (old / "best_validation.json").exists():
            raise ValueError("unexpected existing best validation checkpoint; inspect this run before recovery")
        checkpoint = old / "latest.pt"
        old_checkpoint_exists = checkpoint.is_file()
        # A bounded subset has a new dataset contract. Keep old full-run
        # checkpoints untouched and start this smoke from its original init.
        has_checkpoint = old_checkpoint_exists and not is_smoke
        if has_checkpoint and checkpoint.stat().st_size == 0:
            raise ValueError("latest.pt is empty")
        config = copy.deepcopy(config)
        config["paths"]["run_dir"] = str(new)
        # User-requested smoke policy: a bounded, deterministic validation
        # prefix. Keep model, loss, batch size and train steps intact.
        if is_smoke:
            config["training"]["val_max_batches"] = 4
            config["data"].update(max_train_rows=32,max_val_rows=4)
        sources = runner.source_hashes()
        new.mkdir(parents=True, exist_ok=False)
        if is_smoke:
            from cad_vla_flow.smoke_subset import prepare_config
            config=prepare_config(config,new)
        receipt = dict(
            schema="cad_vla_flow.r21_validation_hotfix1_recovery.v1",
            created=runner.now(), failed_run=str(old), new_run=str(new),
            previous_launch_sha256=runner.digest(old / "launch.json"),
            previous_config_sha256=previous["config_sha256"],
            mode="resume_latest" if has_checkpoint else "restart_original_initialization",
            model_and_loss_unchanged=True, source_datasets_unchanged=True,
            data_selection="bounded_train32_val4_no_test" if is_smoke else "unchanged_full",
            previous_full_checkpoint_preserved=old_checkpoint_exists,
            validation_policy={"previous_max_batches":0,
                               "new_max_batches":config["training"]["val_max_batches"]},
            old_run_preserved=True, launch_requested=False,
        )
        runner.atomic(new / "config.json", config)
        runner.atomic(new / "architecture.json", runner.validate_dense1088_model_config(config["model"]))
        runner.atomic(new / "launch.json", dict(
            schema="cad_vla_flow.dense1088_launch.v1", base_config=str(old / "config.json"),
            base_sha256=previous["config_sha256"], config_sha256=runner.digest(new / "config.json"),
            inputs=runner.bindings(config), sources=sources, python=sys.executable,
            device=previous["device"], cuda_visible_devices=previous["cuda_visible_devices"], created=runner.now(),
        ))
        if has_checkpoint:
            destination = new / "latest.pt"
            # All trainer checkpoints use temp + os.replace. Future saves in
            # either run therefore replace the link and never rewrite its peer.
            try:
                os.link(checkpoint, destination)
                method = "hardlink_atomic_future_saves"
            except OSError:
                shutil.copy2(checkpoint, destination)
                method = "copy"
            receipt["checkpoint"] = dict(path=str(checkpoint), sha256=runner.digest(destination), transfer=method)
        else:
            receipt["note"] = ("Bounded smoke uses a new dataset contract and starts from the original initialization; old full-run checkpoints are retained, not resumed."
                if is_smoke else "No saved full-model state exists; logged losses cannot reconstruct weights. Preserve the original optional R20-C initialization.")
        runner.atomic(new / "recovery.json", receipt)
        runner.atomic(new / "FINAL_STATUS.json", dict(status="PREPARED",technical_completion=False,quality_completion=None))
        return receipt


def command_for(receipt: dict) -> list[str]:
    return [sys.executable, "-u", str(ROOT / "tools/run_dense1088_full.py"),
            "--run-dir", receipt["new_run"],
            "--resume" if receipt["mode"] == "resume_latest" else "--start-prepared"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-run", type=Path)
    parser.add_argument("--run-parent", type=Path, default=Path("/data1/LFM_data/cad_vla_flow_runs"))
    parser.add_argument("--new-run", type=Path)
    parser.add_argument("--start", action="store_true", help="launch after creating the isolated recovery run")
    args = parser.parse_args()
    baseline = runner.read(ROOT / "R21_HOTFIX1_BASE_SOURCES.json")
    if args.failed_run is None:
        candidates = sorted(p for p in args.run_parent.glob("cad_flow_dense1088_r21_*") if eligible(p, baseline))
        if len(candidates) != 1:
            parser.error("需要 --failed-run /实际失败目录；自动匹配到 " + str(len(candidates)) + " 个：\n" + "\n".join(map(str,candidates)))
        args.failed_run = candidates[0]
    new = args.new_run or args.failed_run.parent / ("cad_flow_dense1088_r21_hotfix1_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    receipt = prepare(args.failed_run, new, baseline=baseline)
    print("OLD_RUN=" + receipt["failed_run"], flush=True)
    print("NEW_RUN=" + receipt["new_run"], flush=True)
    print("RECOVERY_MODE=" + receipt["mode"], flush=True)
    print("VALIDATION_MAX_BATCHES=" + str(receipt["validation_policy"]["new_max_batches"]), flush=True)
    if receipt["mode"] != "resume_latest":
        print("独立运行从第 1 步开始；保留原模型/损失/C 初始化选项，旧目录及 checkpoint 不变。", flush=True)
    launch = runner.read(new / "launch.json")
    shell_command = ["env", "CUDA_VISIBLE_DEVICES=" + launch["cuda_visible_devices"],
        "PYTHON_BIN=" + launch["python"], "bash", str(ROOT / "run_dense1088_full.sh"),
        "--run-dir", receipt["new_run"],
        "--resume" if receipt["mode"] == "resume_latest" else "--start-prepared"]
    print("RESUME_OR_START=" + shlex.join(shell_command), flush=True)
    print("CUDA_VISIBLE_DEVICES=" + launch["cuda_visible_devices"], flush=True)
    if not args.start:
        print("PREPARED_ONLY: no training launched. Use the printed command in this environment.", flush=True)
        return 0
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = launch["cuda_visible_devices"]
    completed = subprocess.run(command_for(receipt), cwd=ROOT, env=env)
    receipt["launch_requested"] = True
    receipt["launcher_exit_code"] = completed.returncode
    runner.atomic(new / "recovery.json", receipt)
    return completed.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"HOTFIX1 recovery stopped: {error}", file=sys.stderr)
        raise SystemExit(2)
