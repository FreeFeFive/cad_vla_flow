#!/usr/bin/env python3
"""Run the historical three-stage supervised chain with post-Sonata tokens."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json

HISTORICAL = (
    "cad_autonomous_zero2cad11603_trainfit_single_step_20261011_v2",
    "cad_autonomous_fusion3601877_multistep_supervised_from_zero2cad11603_20261012_v1",
    "cad_autonomous_fusion360_stage3_dagger_i01_train_full2051_20261013_v2",
)
FUSION = "cad_autonomous_fusion360_native_multistep_all_20261006_v1"
SEED = 20261128


def read(path):
    return json.loads(path.read_text())


def cli(arguments):
    flags = []
    for name, value in arguments.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            flags.append(flag)
        elif value is not None and value is not False:
            flags.extend((flag, str(value)))
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--historical-root", type=Path, default=Path("/data1/LFM_data/cad_vla_flow_runs"))
    parser.add_argument("--count", type=int, choices=(512, 1024, 2048), required=True)
    parser.add_argument("--method", choices=("random", "fps"), default="random")
    parser.add_argument("--share-gpu", action="store_true",
                        help="Run alongside the existing training process on this GPU.")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu not in {"0", "1"}:
        parser.error("Expose one physical GPU via CUDA_VISIBLE_DEVICES")
    configs = [read(args.historical_root / name / "config.json")["arguments"] for name in HISTORICAL]
    native = args.historical_root / FUSION
    selection = native / "training_selection_tensorized_v2" / "selection.json"
    prepared = native / "rollout_templates_full_v1"
    native_config = native / "training_tensorization_tensorized_v2" / "source_config.json"
    for path in (Path(configs[0]["cache"]), Path(configs[1]["cache"]), selection, native_config,
                 prepared / "templates_report.json"):
        if not path.is_file():
            raise FileNotFoundError(path)

    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    stage = "preflight"
    launched = time.monotonic()
    common = {"physical_gpu": int(gpu), "tokens_per_cloud": args.count, "smoke": args.smoke,
              "sampling_seed": SEED, "sampling_method": args.method, "share_gpu": args.share_gpu,
              "pid": os.getpid()}
    environment = dict(os.environ, CAD_VLA_SHARE_GPU="1" if args.share_gpu else "0")
    variant = f"post{args.count}" + ("-fps" if args.method == "fps" else "")

    def status(state, **fields):
        atomic_json(root / "status.json", {**common, "status": state, "stage": stage,
                                          "elapsed_seconds": time.monotonic() - launched, **fields})

    def run(name, script, options, completion, *, expected=None):
        nonlocal stage
        stage = name
        command = [sys.executable, "-u", str(ROOT / "tools" / script), *cli(options)]
        with (root / f"{name}.log").open("x", encoding="utf-8") as log:
            status("RUNNING", log=log.name, command=command)
            atomic_json(root / f"{name}.command.json", {"command": command, **common})
            subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        result = read(completion)
        if expected is not None and result.get("update_counts") != expected:
            raise RuntimeError(f"{stage}: update count differs from the requested budget")
        if result.get("status", "COMPLETE") != "COMPLETE":
            raise RuntimeError(f"{stage}: completion receipt reports {result.get('status')}")
        return result

    def cache(name, source, train_rows, val_rows, **extra):
        directory = root / name
        run(name, "build_sonata_sampling_cache.py", {
            "source_cache": source, "output_dir": directory, "train_rows": train_rows,
            "val_rows": val_rows, "counts": args.count, "seed": SEED, "shard_size": 64,
            "skip_baseline": True, "method": args.method, **extra,
        }, directory / "cache_comparison.json")
        return directory / variant / "cache_index.json"

    def train(name, cfg, cache_path, *, checkpoint=None, **extra):
        directory = root / name
        options = dict(cfg, cache=cache_path, run_dir=directory, device="cuda:0",
                       initialize_from=checkpoint, fixed_stage_budget=True, **extra)
        if args.smoke:
            options.update(stage1_steps=2, stage2_steps=2, eval_every=2, diagnostic_rows=8)
        run(name, "run_measured_train.py", options, directory / "status.json",
            expected={"discrete": options["stage1_steps"], "flow": options["stage2_steps"]})
        return directory / "final.pt"

    def rollout(name, checkpoint, *, recovery):
        directory = root / name
        result = run(name, "run_multistep_closed_loop.py", {
            "checkpoint": checkpoint, "cache": fusion_cache, "prepared_dir": prepared,
            "selection": selection, "output_dir": directory, "physical_gpu": gpu,
            "cache_train_limit": fusion_rows, "cache_val_limit": 3,
            "min_steps": 2, "max_steps": 64, "max_trajectories": smoke_trajectories,
            "raw_points": 4096, "teacher_recovery": recovery,
        }, directory / "summary.json")
        expected = smoke_trajectories or 720
        if result["aggregate"]["trajectory_count"] != expected or not result["aggregate"]["inference_completed"]:
            raise RuntimeError(f"{name}: rollout coverage differs or no predictions completed")
        return directory, result

    smoke_trajectories = 12 if args.smoke else 0
    fusion_rows = 64 if args.smoke else 1877
    with (root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "status.json").exists():
            raise FileExistsError(f"Use a fresh run directory: {root}")
        try:
            zero_cache = cache("zero2cad-cache", configs[0]["cache"], 16 if args.smoke else 11603,
                               4 if args.smoke else 82)
            zero_checkpoint = train("zero2cad", configs[0], zero_cache,
                                    train_validation_rows=8 if args.smoke else 256)
            fusion_cache = cache("fusion360-cache", configs[1]["cache"], fusion_rows, 3,
                                 native_config=native_config, preserve_splits=True)
            fusion_checkpoint = train("fusion360", configs[1], fusion_cache, checkpoint=zero_checkpoint,
                                      train_validation_rows=8 if args.smoke else 256)
            collection, _ = rollout("dagger-collection", fusion_checkpoint, recovery=True)
            dagger_dir = root / "dagger-cache"
            dagger = run("dagger-cache", "build_dagger_cache.py", {
                "source_cache": fusion_cache, "prepared_dir": prepared, "rollout_dir": collection,
                "output_dir": dagger_dir, "physical_gpu": gpu, "source_train_limit": fusion_rows,
                "source_val_limit": 3, "oracle_policy": "strict",
            }, dagger_dir / "status.json")
            dagger_checkpoint = train(
                "dagger-i01", configs[2], Path(dagger["cache"]), checkpoint=fusion_checkpoint,
                train_limit=dagger["train_count"], val_limit=dagger["val_count"],
            )
            evaluation, metrics = rollout("autonomous-evaluation", dagger_checkpoint, recovery=False)
            stage = "autonomous-evaluation"
            status("COMPLETE", checkpoint=str(dagger_checkpoint), evaluation=str(evaluation / "summary.json"),
                   dagger_admitted_rows=dagger["admitted_count"], metrics=metrics["aggregate"])
        except (Exception, KeyboardInterrupt) as error:
            status("FAILED", error=repr(error))
            raise


if __name__ == "__main__":
    main()
