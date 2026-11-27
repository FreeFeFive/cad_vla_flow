#!/usr/bin/env python3
"""Resume the four full-budget native experiments, serially, without overwrites.

--prepare-only validates inputs and writes the exact plan without starting a
trainer or evaluator. Reinvoke the same command to continue after interruption;
--methods accepts a space/comma-separated subset, always in the canonical order.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.dataset import DEFAULT_SOURCE
from tools.run_external_baseline_closed_loop import canonical_trajectories
from tools.summarize_external_four import (file_hash, report_evidence, training_evidence,
                                         verify_autoencoder_lineage)
from tools.train_external_baseline import gpu_lock

METHODS = ("deepcad", "transcad", "cddm", "react")
RECIPES = {
    "deepcad": dict(batch_size=128, epochs=1000, lr=.001, warmup_steps=2000,
                    point_batch_size=16, point_epochs=100, point_lr=.001),
    "transcad": dict(batch_size=16, epochs=100, lr=.001, warmup_steps=2000),
    "cddm": dict(batch_size=16, epochs=100, lr=.00004, warmup_steps=0),
    "react": dict(batch_size=4, epochs=100, lr=.0001, warmup_steps=0),
}
SAMPLING = dict(sampling_views=1, sampling_round=0, sampling_stage="autonomous_eval",
                sampling_seed=20261016, raw_points=16384, num_shards=1, shard_index=0,
                min_steps=1, max_steps=64)
SCHEMA = "external_baselines.four_pipeline.v1"


class PipelineBusy(RuntimeError):
    """Another trainer owns an existing run; do not create a duplicate."""


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_pt(path):
    return torch.load(Path(path), map_location="cpu", mmap=True, weights_only=False)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--freecad-cmd", default="/usr/lib/freecad/bin/freecadcmd-python3")
    parser.add_argument("--heartbeat-seconds", type=float, default=15.)
    parser.add_argument("--wait-running", action="store_true",
                        help="wait for a live trainer's run lock, then verify/skip or resume it")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    requested = [part for group in args.methods for part in group.split(",")]
    if not requested or any(method not in METHODS for method in requested):
        parser.error("methods must be deepcad, transcad, cddm, react")
    if len(requested) != len(set(requested)):
        parser.error("duplicate methods")
    args.methods = [method for method in METHODS if method in requested]
    if args.cpu_threads < 1 or not math.isfinite(args.heartbeat_seconds) or args.heartbeat_seconds <= 0:
        parser.error("CPU threads and heartbeat interval must be positive")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("device must be cpu or cuda[:index]")
    args.run_root = args.run_root.resolve()
    args.source_dir = args.source_dir.resolve()
    return args


@contextmanager
def pipeline_lock(path):
    with Path(path).open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"pipeline_already_running:{path}") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def default_model_config(method):
    if method == "deepcad":
        from external_baselines.deepcad.model import DeepCADConfig
        return asdict(DeepCADConfig())
    if method == "transcad":
        from external_baselines.transcad.model import TransCADConfig
        return asdict(TransCADConfig())
    if method == "cddm":
        from external_baselines.cddm.model import CDDMConfig
        result = asdict(CDDMConfig())
        result.pop("boolean_priors")  # Train-only priors are estimated by the trainer.
        return result
    from external_baselines.react.model import ReACTConfig
    return asdict(ReACTConfig(parameter_slots=16, use_current_state=True, point_count=512))


def validate_native_config(method, config):
    # Normalize tuples saved as JSON lists, without allocating a model.
    expected = json.loads(json.dumps(default_model_config(method)))
    actual = json.loads(json.dumps(config))
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError(f"nondefault_native_model:{method}")
    if method == "cddm" and not actual.get("boolean_priors"):
        raise ValueError("missing_train_only_boolean_priors")


def inspect_inputs(args):
    paths = {"dataset": args.run_root / "dataset_full1877_v1/dataset.pt",
             "feedback": args.run_root / "react_feedback_full1843_v1/dataset.pt"}
    receipts = {}
    for name, path in paths.items():
        payload = load_pt(path)
        spec, audit = payload.get("spec", {}), payload.get("audit", {})
        if (payload.get("schema") != "external_baselines.compact_native_dataset.v1"
                or payload.get("status") != "COMPLETE"
                or spec.get("validation_scope") != "overlapping_train_domain_only"
                or spec.get("point_count") != 512 or spec.get("point_channels") != 6):
            raise ValueError(f"invalid_full_dataset:{name}")
        language = spec.get("language_contract", {})
        if len(language.get("vocab", [])) != 31 or language.get("max_tokens") != 24:
            raise ValueError("changed_task_language_contract")
        if name == "dataset":
            if (audit.get("full_requested") is not True or audit.get("candidate_rows") != 1877
                    or len(payload["train"]) != 1843 or audit.get("excluded_rows") != 34):
                raise ValueError("base_dataset_is_not_full1877_selection")
        else:
            if (audit.get("status") != "COMPLETE" or audit.get("candidate_rows") != 1843
                    or len(payload["train"]) != 1785 or audit.get("excluded_rows") != 58
                    or Path(audit.get("input", "")).resolve() != paths["dataset"].resolve()
                    or audit.get("input_sha256") != receipts["dataset"]["sha256"]
                    or not math.isfinite(float(audit.get("inference_initial_return", float("nan"))))):
                raise ValueError("feedback_dataset_lineage_or_full_budget_changed")
            if any("react_returns_to_go" not in row or "react_scaffold_masks" not in row
                   for row in payload["train"]):
                raise ValueError("feedback_dataset_missing_real_history")
        receipts[name] = dict(path=str(path), sha256=file_hash(path), train_rows=len(payload["train"]),
                              val_rows=len(payload.get("val", [])), audit_schema=audit.get("schema"))
        del payload
    trajectories, catalog = canonical_trajectories(args.source_dir)
    if len(trajectories) != 720 or sum(len(row["rows"]) for row in trajectories) != 1877:
        raise ValueError("formal_evaluation_requires_all720_1877")
    if max(len(row["rows"]) for row in trajectories) > SAMPLING["max_steps"]:
        raise ValueError("formal_step_cap_would_truncate_catalog")
    if not Path(args.freecad_cmd).is_file() or not os.access(args.freecad_cmd, os.X_OK):
        raise FileNotFoundError(f"FreeCAD executable:{args.freecad_cmd}")
    return dict(datasets=receipts, canonical_catalog=catalog, sampling=SAMPLING,
                recipes=RECIPES, seed=20261018, source_dir=str(args.source_dir),
                freecad_cmd=args.freecad_cmd, formal_checkpoint="last.pt",
                ae_latent_checkpoint_policy="final", methods_order=list(METHODS))


def train_command(args, method, run_dir, *, resume=False):
    command = [sys.executable, str(ROOT / "tools/train_external_baseline.py"),
        "--dataset", str(args.run_root / "dataset_full1877_v1/dataset.pt"),
        "--method", method, "--run-dir", str(run_dir), "--device", args.device,
        "--cpu-threads", str(args.cpu_threads), "--seed", "20261018",
        "--ae-latent-checkpoint-policy", "final"]
    for key, value in RECIPES[method].items():
        command += ["--" + key.replace("_", "-"), str(value)]
    if method == "react":
        command += ["--feedback-dataset", str(args.run_root / "react_feedback_full1843_v1/dataset.pt")]
    if resume:
        command.append("--resume")
    return command


def evaluation_command(args, checkpoint, output, *, smoke=False):
    command = [sys.executable, str(ROOT / "tools/run_external_baseline_closed_loop.py"),
        "--checkpoint", str(checkpoint), "--source-dir", str(args.source_dir),
        "--output-dir", str(output), "--device", args.device,
        "--cpu-threads", str(args.cpu_threads), "--freecad-cmd", args.freecad_cmd]
    for key, value in SAMPLING.items():
        command += ["--" + key.replace("_", "-"), str(value)]
    command += ["--max-trajectories", "1" if smoke else "0"]
    return command


def validate_training_origin(run, method, inputs, *, resume=False):
    config = read_json(run / "config.json")
    arguments = config.get("arguments", {})
    if config.get("smoke") or arguments.get("smoke") or arguments.get("max_steps", 0):
        raise ValueError("smoke_or_capped_run_cannot_be_promoted_to_formal")
    if arguments.get("model_config"):
        raise ValueError("formal_pipeline_requires_default_model_from_scratch")
    imported_ae = arguments.get("ae_checkpoint")
    if imported_ae and (method != "deepcad" or arguments.get("phase") != "point_regression"
            or arguments.get("ae_latent_checkpoint_policy") != "final"):
        raise ValueError("formal_pipeline_requires_verified_final_AE_import")
    for key, expected in (RECIPES[method] | {"seed": 20261018, "ae_latent_checkpoint_policy": "final"}).items():
        if arguments.get(key) != expected:
            raise ValueError(f"original_training_recipe_changed:{key}")
    expected_dataset = inputs["datasets"]["feedback" if method == "react" else "dataset"]
    if (config.get("method") != method or config.get("dataset_sha256") != expected_dataset["sha256"]
            or Path(config.get("dataset_path", "")).resolve() != Path(expected_dataset["path"]).resolve()):
        raise ValueError("original_training_dataset_or_method_changed")
    validate_native_config(method, config.get("model_config", {}))
    checkpoint = load_pt(run / "last.pt")
    if (checkpoint.get("schema") != "external_baselines.checkpoint.v1" or checkpoint.get("method") != method
            or checkpoint.get("dataset_sha256") != expected_dataset["sha256"]
            or Path(checkpoint.get("dataset_path", "")).resolve() != Path(expected_dataset["path"]).resolve()
            or checkpoint.get("training", {}).get("smoke") is not False):
        raise ValueError("checkpoint_provenance_mismatch")
    validate_native_config(method, checkpoint.get("config", {}))
    if imported_ae:
        lineage = verify_autoencoder_lineage(checkpoint, config)
        if Path(lineage["checkpoint_path"]).resolve() != Path(imported_ae).resolve():
            raise ValueError("formal_pipeline_AE_import_path_mismatch")
    elif checkpoint.get("autoencoder_lineage") or config.get("autoencoder_lineage"):
        raise ValueError("formal_pipeline_undeclared_AE_import")
    if checkpoint.get("config") != config.get("model_config"):
        # config.json round-trips tuple fields as lists.
        if json.loads(json.dumps(checkpoint.get("config"))) != config.get("model_config"):
            raise ValueError("checkpoint_model_config_changed")
    if method == "deepcad":
        if checkpoint.get("ae_latent_checkpoint_policy") != "final":
            raise ValueError("checkpoint_AE_latent_policy_changed")
        phase = checkpoint.get("phase")
        if phase not in ("autoencoder", "point_regression"):
            raise ValueError("invalid_deepcad_model_phase")
        if phase == "point_regression":
            required = math.ceil(config["train_rows"] / RECIPES[method]["batch_size"]) * RECIPES[method]["epochs"]
            budget = checkpoint.get("phase_budgets", {}).get("autoencoder", {})
            history = next((row for row in checkpoint.get("phase_history", []) if row.get("phase") == "autoencoder"), {})
            if (budget.get("actual_steps") != required or budget.get("expected_full_steps") != required
                    or budget.get("full_budget_completed") is not True or budget.get("step_limit") != 0
                    or history.get("phase_steps") != required or history.get("full_budget_completed") is not True):
                raise ValueError("cannot_resume_point_model_with_incomplete_AE")
    elif checkpoint.get("phase") != "train":
        raise ValueError("invalid_native_model_phase")
    if resume and (not checkpoint.get("optimizer") or not checkpoint.get("rng_state")):
        raise ValueError("checkpoint_cannot_resume_without_Adam_and_RNG")
    return checkpoint


def verify_training(run, method, inputs):
    validate_training_origin(run, method, inputs)
    checkpoint = run / "last.pt"
    evidence = training_evidence(dict(method=method, checkpoint=str(checkpoint), checkpoint_sha256=file_hash(checkpoint)))
    if not evidence["formal_training_complete"]:
        raise ValueError("training_not_full_budget:" + ";".join(evidence["ineligibility_reasons"]))
    return evidence


def verify_evaluation(output, method, checkpoint, inputs, *, smoke=False):
    path = output / "report.json"
    report = read_json(path)
    if (report.get("status") != "COMPLETE_EVALUATION" or report.get("method") != method
            or Path(report.get("checkpoint", "")).resolve() != checkpoint.resolve()
            or report.get("checkpoint_sha256") != file_hash(checkpoint)
            or report.get("checkpoint_was_smoke") is not False):
        raise ValueError("evaluation_checkpoint_or_completion_mismatch")
    dataset = inputs["datasets"]["feedback" if method == "react" else "dataset"]
    if report.get("dataset_sha256") != dataset["sha256"]:
        raise ValueError("evaluation_dataset_changed")
    config = report.get("config", {})
    if any(config.get(key) != value for key, value in SAMPLING.items()):
        raise ValueError("evaluation_sampling_protocol_changed")
    if config.get("prepare_only") or config.get("max_trajectories") != (1 if smoke else 0):
        raise ValueError("evaluation_was_prepared_or_truncated")
    catalog = inputs["canonical_catalog"]
    if any(report.get("canonical_catalog", {}).get(key) != catalog.get(key)
           for key in ("trajectories_sha256", "selection_sha256")):
        raise ValueError("evaluation_canonical_catalog_changed")
    plan = report.get("plan", [])
    if len(plan) != (1 if smoke else 720) or any(row.get("view_id") != 0
            or row.get("declared_steps") != row.get("planned_steps") for row in plan):
        raise ValueError("evaluation_requires_full_denominator_view0")
    if not smoke:
        evidence, _, _ = report_evidence(path)
        if evidence["trajectory_denominator"] != 720 or evidence["planned_steps"] != 1877:
            raise ValueError("evaluation_requires_all720_1877")
        return evidence
    records = report.get("trajectories", [])
    if len(records) != 1 or not records[0].get("steps"):
        raise ValueError("real_smoke_did_not_reach_model_inference")
    first = records[0]["steps"][0]
    if not first.get("sampling_receipt") or not first.get("task_goal_input_sha256"):
        raise ValueError("real_smoke_missing_actual_point_inputs")
    # Invalid model predictions are measured outcomes. Loader/OOM/infrastructure
    # failures cannot open the gate to the expensive full evaluation.
    prediction = output / records[0]["trajectory_id"] / "view_00/step_000/prediction.json"
    if not (first.get("inference_completed") or prediction.is_file()
            or str(first.get("error", "")).startswith("RepresentationError:")):
        raise ValueError("real_smoke_inference_failed:" + str(first.get("error")))
    if any(marker in str(first.get("error", "")) for marker in
           ("OutOfMemory", "CUDA out of memory", "FileNotFoundError:", "ImportError:")):
        raise ValueError("real_smoke_infrastructure_failure:" + str(first.get("error")))
    return dict(real_smoke_completed=True, execution_success=bool(records[0].get("execution_completed")),
                prediction_error=first.get("error"), performance_gate=False)


def unused_path(base):
    if not base.exists():
        return base
    index = 2
    while base.with_name(f"{base.name}_retry{index:02d}").exists():
        index += 1
    return base.with_name(f"{base.name}_retry{index:02d}")


def check_training_idle(run):
    path = run / ".run.lock"
    if not path.is_file():
        return
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PipelineBusy(f"training_busy:{run}; wait for its current trainer, then rerun this pipeline") from error
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class Pipeline:
    def __init__(self, args, inputs):
        self.args, self.inputs = args, inputs
        self.path = args.run_root / "pipeline_status.json"
        self.state = read_json(self.path) if self.path.is_file() else dict(schema=SCHEMA, methods={}, stages=[])
        if self.state.get("schema") != SCHEMA or self.state.get("inputs", inputs) != inputs:
            raise ValueError("pipeline_input_receipts_changed")
        self.state.update(inputs=inputs, pid=os.getpid(), device=args.device, cpu_threads=args.cpu_threads,
                          requested_methods=args.methods, wait_running=args.wait_running,
                          status="RUNNING", started_at=time.time(), active=None)
        self.state.pop("error", None)
        self.state.pop("finished_at", None)
        self.save()

    def save(self):
        self.state["heartbeat_at"] = time.time()
        atomic_json(self.path, self.state)

    def selected(self, method, stage, base):
        recorded = self.state["methods"].setdefault(method, {}).get(stage)
        path = Path(recorded) if recorded else base
        if path.parent.resolve() != self.args.run_root:
            raise ValueError("pipeline_recorded_path_outside_run_root")
        return path

    def record_path(self, method, stage, path):
        self.state["methods"].setdefault(method, {})[stage] = str(path)
        self.save()

    def wait_training_idle(self, method, run):
        waiting = None
        released = False
        started = time.monotonic()
        try:
            while True:
                try:
                    check_training_idle(run)
                    released = True
                    return
                except PipelineBusy:
                    if not self.args.wait_running:
                        raise
                    if waiting is None:
                        waiting = dict(method=method, stage="wait_existing_trainer", run_dir=str(run),
                                       status="WAITING_EXISTING_TRAINER", started_at=time.time())
                        self.state["stages"].append(waiting)
                    progress = {}
                    try:
                        progress["status"] = read_json(run / "status.json")
                    except (OSError, ValueError):
                        pass
                    try:
                        with (run / "metrics.jsonl").open("rb") as stream:
                            stream.seek(0, os.SEEK_END)
                            stream.seek(max(0, stream.tell() - 65536))
                            for line in reversed(stream.read().decode("utf-8", errors="replace").splitlines()):
                                try:
                                    event = json.loads(line)
                                except ValueError:
                                    continue
                                if isinstance(event, dict):
                                    progress["latest_metric"] = event
                                    break
                    except OSError:
                        pass
                    waiting.update(elapsed_seconds=time.monotonic() - started, progress=progress)
                    self.state.update(active=waiting, status="WAITING_EXISTING_TRAINER")
                    self.save()
                    time.sleep(min(15., self.args.heartbeat_seconds))
        finally:
            if waiting is not None:
                waiting.update(status="TRAINER_LOCK_RELEASED" if released else "WAIT_INTERRUPTED", finished_at=time.time(),
                               elapsed_seconds=time.monotonic() - started)
                self.state.update(active=None, status="RUNNING")
                self.save()

    def run_process(self, method, stage, command, *, evaluation=False):
        logs = self.args.run_root / "pipeline_logs"
        logs.mkdir(exist_ok=True)
        attempt = 1 + sum(item["method"] == method and item["stage"] == stage for item in self.state["stages"])
        log = logs / f"{method}_{stage}_attempt{attempt:03d}.log"
        entry = dict(method=method, stage=stage, command=command, stdout_log=str(log),
                     status="STARTING", started_at=time.time(), returncode=None)
        self.state["stages"].append(entry)
        self.state["active"] = entry
        self.save()
        started = time.monotonic()
        process = None
        try:
            # Trainers acquire this same physical-device lock themselves. The
            # evaluator currently does not, so keep its lock in this parent.
            with (gpu_lock(self.args.device) if evaluation else nullcontext()), log.open("x") as stream:
                env = os.environ.copy()
                env.update(OMP_NUM_THREADS=str(self.args.cpu_threads), MKL_NUM_THREADS=str(self.args.cpu_threads),
                           OPENBLAS_NUM_THREADS=str(self.args.cpu_threads), PYTHONUNBUFFERED="1")
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                           env=env, start_new_session=True)
                entry.update(status="RUNNING", pid=process.pid)
                self.save()
                while True:
                    try:
                        returncode = process.wait(timeout=self.args.heartbeat_seconds)
                        break
                    except subprocess.TimeoutExpired:
                        entry["elapsed_seconds"] = time.monotonic() - started
                        self.save()
                entry.update(returncode=returncode, status="SUCCEEDED" if returncode == 0 else "FAILED")
                if returncode:
                    raise RuntimeError(f"stage_failed:{method}:{stage}:returncode={returncode}:log={log}")
        except BaseException as error:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            entry.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                         error=f"{type(error).__name__}:{error}",
                         returncode=process.returncode if process is not None else None)
            raise
        finally:
            entry.update(finished_at=time.time(), elapsed_seconds=time.monotonic() - started)
            self.state["active"] = None
            self.save()

    def train(self, method):
        base = self.args.run_root / f"{method}_train_full_v1"
        run = self.selected(method, "train", base)
        self.wait_training_idle(method, run)
        resume = False
        if run.exists() and (run / "last.pt").is_file():
            validate_training_origin(run, method, self.inputs)
            try:
                evidence = verify_training(run, method, self.inputs)
            except (ValueError, FileNotFoundError, KeyError):
                validate_training_origin(run, method, self.inputs, resume=True)
                resume = True
            else:
                self.record_path(method, "train", run)
                return run / "last.pt", evidence
        elif run.exists():
            run = unused_path(base)  # A failure before the first checkpoint cannot resume.
        self.record_path(method, "train", run)
        self.run_process(method, "train", train_command(self.args, method, run, resume=resume))
        return run / "last.pt", verify_training(run, method, self.inputs)

    def evaluate(self, method, checkpoint, *, smoke=False):
        stage = "smoke" if smoke else "eval"
        base = self.args.run_root / (f"{method}_closedloop_full_smoke1_v1" if smoke else f"{method}_closedloop_full_v1")
        output = self.selected(method, stage, base)
        if output.exists():
            try:
                evidence = verify_evaluation(output, method, checkpoint, self.inputs, smoke=smoke)
            except (ValueError, FileNotFoundError, KeyError):
                output = unused_path(base)  # The evaluator has no checkpoint/resume protocol.
            else:
                self.record_path(method, stage, output)
                return output / "report.json", evidence
        self.record_path(method, stage, output)
        self.run_process(method, stage, evaluation_command(self.args, checkpoint, output, smoke=smoke), evaluation=True)
        return output / "report.json", verify_evaluation(output, method, checkpoint, self.inputs, smoke=smoke)

    def summarize(self):
        reports = []
        for method in METHODS:
            stages = self.state["methods"].get(method, {})
            if not stages.get("eval") or not stages.get("train"):
                self.state["summary"] = dict(status="WAITING_FOR_METHODS", ready_reports=reports)
                return
            checkpoint = Path(stages["train"]) / "last.pt"
            report = Path(stages["eval"]) / "report.json"
            verify_training(checkpoint.parent, method, self.inputs)
            verify_evaluation(report.parent, method, checkpoint, self.inputs)
            reports.append(str(report))
        base = self.args.run_root / "four_closedloop_summary_full_v1"
        output = Path(self.state.get("summary", {}).get("output_dir", base))
        if (output / "summary.json").is_file():
            summary = read_json(output / "summary.json")
            if (summary.get("formal_comparison_eligible") is True
                    and {row["report"] for row in summary.get("rows", [])} == set(reports)
                    and all(row.get("report_sha256") == file_hash(row["report"]) for row in summary["rows"])):
                self.state["summary"] = dict(status="COMPLETE", output_dir=str(output), reports=reports)
                return
        output = unused_path(base)
        self.state["summary"] = dict(status="RUNNING", output_dir=str(output), reports=reports)
        self.save()
        self.run_process("all", "summary", [sys.executable, str(ROOT / "tools/summarize_external_four.py"),
            "--reports", *reports, "--output-dir", str(output)])
        if read_json(output / "summary.json").get("formal_comparison_eligible") is not True:
            raise ValueError("summary_did_not_validate_formal_comparison")
        self.state["summary"]["status"] = "COMPLETE"

    def run(self):
        try:
            for method in self.args.methods:
                checkpoint, training = self.train(method)
                _, smoke = self.evaluate(method, checkpoint, smoke=True)
                report, evaluation = self.evaluate(method, checkpoint)
                self.state["methods"][method]["verified"] = dict(training=training, smoke=smoke,
                    report=str(report), completed_trajectories=evaluation["completed_trajectories"],
                    trajectory_denominator=evaluation["trajectory_denominator"], planned_steps=evaluation["planned_steps"])
                self.save()
            self.summarize()
            self.state["status"] = "COMPLETE" if self.state.get("summary", {}).get("status") == "COMPLETE" else "COMPLETE_REQUESTED_METHODS"
        except BaseException as error:
            self.state.update(status=("BUSY" if isinstance(error, PipelineBusy) else
                "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"),
                              error=f"{type(error).__name__}:{error}")
            raise
        finally:
            self.state["finished_at"] = time.time()
            self.save()
        return self.state


def interrupt(*_):
    raise KeyboardInterrupt()


def main(argv=None):
    args = parse_args(argv)
    # SIGTERM from a service manager follows the same child-cleanup path as Ctrl-C.
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        if not args.run_root.is_dir():
            raise FileNotFoundError(args.run_root)
        with pipeline_lock(args.run_root / ".external_four_pipeline.lock"):
            torch.set_num_threads(args.cpu_threads)
            inputs = inspect_inputs(args)
            plan = dict(schema=SCHEMA, status="PREPARED", prepared_at=time.time(), inputs=inputs,
                        device=args.device, cpu_threads=args.cpu_threads, wait_running=args.wait_running,
                        note="Existing training smokes are not rerun; each new final checkpoint gets one real trajectory smoke.",
                        methods=[dict(method=method,
                            train_command=train_command(args, method, args.run_root / f"{method}_train_full_v1"),
                            smoke_command=evaluation_command(args, args.run_root / f"{method}_train_full_v1/last.pt",
                                args.run_root / f"{method}_closedloop_full_smoke1_v1", smoke=True),
                            evaluation_command=evaluation_command(args, args.run_root / f"{method}_train_full_v1/last.pt",
                                args.run_root / f"{method}_closedloop_full_v1")) for method in args.methods])
            atomic_json(args.run_root / "pipeline_plan.json", plan)
            if args.prepare_only:
                print(json.dumps(dict(status="PREPARED", plan=str(args.run_root / "pipeline_plan.json"),
                    canonical_trajectories=720, canonical_transitions=1877)), flush=True)
                return plan
            pipeline = Pipeline(args, inputs)
            result = pipeline.run()
            print(json.dumps(dict(status=result["status"], status_file=str(pipeline.path))), flush=True)
            return result
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
