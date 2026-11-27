#!/usr/bin/env python3
"""Five-view adaptation followed by three sequential, two-worker DAgger rounds."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.multiview_pipeline import combine_cache_indexes, verify_sampling_and_rollouts

RUNS = Path("/data1/LFM_data/cad_vla_flow_runs")
NATIVE = RUNS / "cad_autonomous_fusion360_native_multistep_all_20261006_v1"
BUILDER = Path("/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/tools/build_pointercad_brep_cache.py")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--smoke-evidence", type=Path)
    parser.add_argument("--cache", type=Path, default=NATIVE / "cache_sharded_aligned_zero2cad31_v1/cache_index.json")
    parser.add_argument("--prepared-dir", type=Path, default=NATIVE / "rollout_templates_full_v1")
    parser.add_argument("--selection", type=Path, default=NATIVE / "training_selection_tensorized_v2/selection.json")
    parser.add_argument("--checkpoint", type=Path, default=RUNS / "cad_autonomous_fusion360_stage3_dagger_i01_train_full2051_20261013_v2/final.pt")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--views", type=int, default=5)
    args = parser.parse_args()
    if args.run_dir.exists():
        parser.error("run-dir exists; all runs are append-only")
    if args.views != 5 or args.rounds != 3:
        parser.error("this reviewed protocol requires five views and three rounds")
    if args.mode == "full":
        if args.smoke_evidence is None:
            parser.error("full execution requires a completed smoke receipt")
        evidence = json.loads(args.smoke_evidence.read_text())
        if evidence.get("status") != "COMPLETE" or evidence.get("mode") != "smoke":
            parser.error("smoke evidence is incomplete")
        if evidence.get("sources") != source_hashes(ROOT):
            parser.error("source changed after smoke; repeat smoke before full execution")
    return args


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.run = args.run_dir.resolve()
        self.run.mkdir(parents=True, exist_ok=False)
        self.started = time.monotonic()
        self.state = {"schema": "cad_autonomous.multiview_dagger_pipeline.v1",
                      "status": "PREPARING", "mode": args.mode, "pid": os.getpid(),
                      "views": 5, "rounds": 3, "physical_gpus": [0, 1],
                      "sources": source_hashes(ROOT), "stages": [],
                      "planned_stage_count": 15,
                      "validation_scope": "seen_training_parts_only",
                      "sampling_seed": 20261015, "evaluation_seed": 20261016,
                      "strict_CAD_thresholds_changed": False, "rl_enabled": False}
        self.save()

    def save(self):
        self.state["elapsed_seconds"] = time.monotonic() - self.started
        atomic_json(self.run / "status.json", self.state)

    def command(self, script, *args):
        return [sys.executable, str(ROOT / "tools" / script), *map(str, args)]

    def jobs(self, name, commands):
        if source_hashes(ROOT) != self.state["sources"]:
            raise RuntimeError("source files changed while the pipeline was running")
        entry = {"name": name, "status": "RUNNING", "started_seconds": time.monotonic() - self.started,
                 "jobs": []}
        self.state.update(status="RUNNING", current_stage=name)
        self.state["stages"].append(entry)
        processes, streams = [], []
        self.save()
        try:
            for gpu, command in commands:
                log = self.run / f"{name}_gpu{gpu}.log"
                stream = log.open("x")
                streams.append(stream)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
                       "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
                       "MKL_NUM_THREADS": "4"}
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                processes.append(process)
                entry["jobs"].append({"gpu": gpu, "pid": process.pid, "command": command,
                                      "log": str(log), "status": "RUNNING"})
            self.save()
            while True:
                running = False
                for process, job in zip(processes, entry["jobs"], strict=True):
                    code = process.poll()
                    if code is None:
                        running = True
                    else:
                        job.update(returncode=code, status="COMPLETE" if code == 0 else "FAILED")
                        if code:
                            raise RuntimeError(f"{name}: GPU{job['gpu']} returned {code}; see {job['log']}")
                self.save()
                if not running:
                    break
                time.sleep(5)
            entry["status"] = "COMPLETE"
        except BaseException:
            entry["status"] = "FAILED"
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
            raise
        finally:
            entry["elapsed_seconds"] = time.monotonic() - self.started - entry["started_seconds"]
            for stream in streams:
                stream.close()
            self.save()

    def rollout_commands(self, prefix, checkpoint, *, round_id, collect, limited=False):
        commands = []
        for gpu in (0, 1):
            directory = self.run / f"{prefix}_gpu{gpu}"
            command = self.command("run_multistep_closed_loop.py",
                "--checkpoint", checkpoint, "--cache", self.args.cache,
                "--prepared-dir", self.args.prepared_dir, "--selection", self.args.selection,
                "--output-dir", directory, "--physical-gpu", gpu,
                "--shard-index", gpu, "--num-shards", 2,
                "--sampling-views", 5 if collect else 1,
                "--sampling-round", round_id if collect else 0,
                "--sampling-stage", "dagger" if collect else "autonomous_eval",
                "--sampling-seed", 20261015 if collect else 20261016,
                "--raw-points", 16384, "--max-steps", 64,
                "--pointercad-builder", BUILDER,
                "--cache-train-limit", 32 if limited else 0,
                "--cache-val-limit", 4,
                "--max-trajectories", 2 if limited else 0)
            if collect:
                command.append("--teacher-recovery")
            commands.append((gpu, command))
        return commands

    def train(self, name, cache, checkpoint, *, iteration=0):
        smoke = self.args.mode == "smoke"
        lr1 = (5e-5, 3e-5, 1e-5)[max(0, iteration - 1)]
        lr2 = (2e-5, 1e-5, 5e-6)[max(0, iteration - 1)]
        directory = self.run / name
        command = self.command("train.py", "--cache", cache, "--run-dir", directory,
            "--initialize-from", checkpoint, "--device", "cuda:0", "--batch-size", 16,
            "--train-limit", 32 if smoke else 0, "--val-limit", 4 if smoke else 0,
            "--validation-source", "train", "--train-validation-rows", 4 if smoke else 128,
            "--stage1-steps", (120 if iteration == 0 else 32) if smoke else (4000 if iteration == 0 else 2000),
            "--stage2-steps", (120 if iteration == 0 else 32) if smoke else (1000 if iteration == 0 else 500),
            "--stage1-lr", lr1, "--stage2-lr", lr2,
            "--stage1-final-lr-ratio", 0.5, "--stage2-final-lr-ratio", 0.5,
            "--warmup-ratio", 0.05, "--weight-decay", 1e-4, "--grad-clip", 1,
            "--stage2-policy", "budget", "--eval-every", 20 if smoke else 500,
            "--diagnostic-rows", 4 if smoke else 32,
            "--profile-tolerance-mm", 0.5, "--distance-tolerance-mm", 0.5,
            "--tensorboard", "--seed", 20261015 + iteration)
        if iteration:
            command += ["--dagger-mixture-iteration", str(iteration)]
        else:
            command.append("--balanced-views")
        self.jobs(name, [(0, command)])
        status = json.loads((directory / "status.json").read_text())
        if status.get("status") != "COMPLETE" or not (directory / "final.pt").is_file():
            raise RuntimeError(f"training did not finish: {name}")
        return directory / "final.pt"

    def run_all(self):
        args, smoke = self.args, self.args.mode == "smoke"
        for path in (args.cache, args.checkpoint, args.prepared_dir, args.selection, BUILDER):
            if not path.exists():
                raise FileNotFoundError(path)
        atomic_json(self.run / "config.json", {
            "arguments": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()},
            "checkpoint_sha256": digest(args.checkpoint), "canonical_cache_sha256": digest(args.cache),
            "external_source_sha256": {
                str(path): digest(path) for path in (
                    BUILDER,
                    Path("/home/amax/LFM/cad_foundation/kernel/freecad_renderer.py"),
                    Path("/home/amax/LFM/cad_foundation/vla/point_delta_dataset.py"),
                    *sorted((BUILDER.parents[1] / "src/cad_vla_flow").glob("*.py")),
                ) if path.is_file()
            },
            "pre_adaptation_updates": {"discrete": 120 if smoke else 4000, "flow": 120 if smoke else 1000},
            "round_updates": {"discrete": 32 if smoke else 2000, "flow": 32 if smoke else 500},
            "smoke_limits": {"canonical_transitions": 5, "canonical_observations": 25,
                             "complete_collection_trajectories": 2,
                             "new_rows_per_worker_per_round": 1,
                             "maximum_aggregate_rows": 31, "validation_rows": 4} if smoke else None,
            "mixture": "round1 canonical60/current40; later canonical40/current40/history20",
            "evaluation": "fixed independent sampling seed; no teacher recovery; same known trajectories",
            "sampling": "five actual views including initial states; independent current/goal RNG",
        })
        base_commands, indexes = [], []
        for gpu in (0, 1):
            directory = self.run / f"fiveview_cache_gpu{gpu}"
            indexes.append(directory / "cache_index.json")
            base_commands.append((gpu, self.command("build_multiview_cache.py",
                "--source-cache", args.cache, "--prepared-dir", args.prepared_dir,
                "--output-dir", directory, "--views", 5, "--physical-gpu", gpu,
                "--shard-index", gpu, "--num-shards", 2,
                "--train-limit", 5 if smoke else 0, "--val-limit", 4,
                "--shard-size", 8 if smoke else 32)))
        self.jobs("fiveview_cache", base_commands)
        base_index = self.run / "fiveview_cache_index.json"
        result = combine_cache_indexes(indexes, base_index)
        if result["splits"]["train"]["count"] != (25 if smoke else 9385):
            raise ValueError("five-view cache observation coverage differs")
        self.jobs("baseline_autonomous", self.rollout_commands("baseline_autonomous", args.checkpoint,
                  round_id=0, collect=False, limited=smoke))
        checkpoint = self.train("pre_adaptation", base_index, args.checkpoint)
        all_indexes = list(indexes)
        for iteration in range(1, 4):
            prefix = f"round{iteration:02d}"
            self.jobs(prefix + "_collect", self.rollout_commands(prefix + "_collect", checkpoint,
                      round_id=iteration, collect=True, limited=smoke))
            verify_sampling_and_rollouts(self.run, through_round=iteration, require_all_inference=smoke)
            commands, current = [], []
            for gpu in (0, 1):
                directory = self.run / f"{prefix}_audit_gpu{gpu}"
                current.append(directory / "cache_index.json")
                commands.append((gpu, self.command("build_dagger_cache.py",
                    "--source-cache", args.cache, "--prepared-dir", args.prepared_dir,
                    "--rollout-dir", self.run / f"{prefix}_collect_gpu{gpu}",
                    "--output-dir", directory, "--iteration", iteration,
                    "--physical-gpu", gpu, "--oracle-policy", "strict",
                    "--new-rows-only", "--shard-size", 8 if smoke else 32,
                    "--max-candidates", 16 if smoke else 0,
                    "--max-new-rows", 1 if smoke else 0,
                    "--candidate-selection", "diverse" if smoke else "prefix",
                    "--source-train-limit", 32 if smoke else 0,
                    "--source-val-limit", 4)))
            self.jobs(prefix + "_audit", commands)
            current = [path for path in current if path.is_file()]
            if not current:
                raise RuntimeError(f"{prefix}: zero strict expert admissions; training cannot proceed")
            all_indexes += current
            aggregate = self.run / f"{prefix}_aggregate_index.json"
            combined = combine_cache_indexes(all_indexes, aggregate, iteration=iteration, validation_paths=current)
            if smoke and combined["splits"]["train"]["count"] > 32:
                raise ValueError("smoke aggregate exceeds 32 rows; refusing to truncate current-round data")
            checkpoint = self.train(prefix + "_train", aggregate, checkpoint, iteration=iteration)
            self.jobs(prefix + "_autonomous", self.rollout_commands(prefix + "_autonomous", checkpoint,
                      round_id=iteration, collect=False, limited=smoke or iteration < 3))
        verification = verify_sampling_and_rollouts(self.run, require_all_inference=smoke)
        self.state.update(status="COMPLETE", final_checkpoint=str(checkpoint),
                          sampling_verification=verification,
                          completion_scope="pipeline_finished_not_all_CAD_cases_successful")
        self.save()
        print("MULTIVIEW_DAGGER_COMPLETE=" + str(self.run), flush=True)


def main():
    pipeline = Pipeline(arguments())
    try:
        pipeline.run_all()
    except BaseException as error:
        pipeline.state.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        pipeline.save()
        raise


if __name__ == "__main__":
    main()
