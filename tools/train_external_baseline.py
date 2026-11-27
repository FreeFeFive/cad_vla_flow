#!/usr/bin/env python3
"""Train native external CAD methods; reduced runs remain integrity diagnostics."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.runtime import (METHODS, CHECKPOINT_SCHEMA, build_model,
    prepare_rows, collate_method_rows, batch_loss, model_config, validate_dataset)

DEFAULTS = {
    "deepcad": dict(epochs=1000, batch_size=128, lr=1e-3, warmup_steps=2000),
    "transcad": dict(epochs=100, batch_size=72, lr=1e-3, warmup_steps=2000),
    "react": dict(epochs=100, batch_size=4, lr=1e-4, warmup_steps=0),
    "cddm": dict(epochs=100, batch_size=16, lr=4e-5, warmup_steps=0),
}

# Point architecture/task-conditioning fields may change when an already
# trained CAD latent space is reused. These are the AE architecture and loss
# settings whose meaning must remain identical across that boundary.
DEEPCAD_AUTOENCODER_CONFIG_KEYS = (
    "width", "latent_width", "encoder_layers", "decoder_layers", "heads",
    "feedforward", "dropout", "max_length", "max_groups",
    "command_weight", "parameter_weight",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--point-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--point-epochs", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0, help="Per-phase step cap; 0 means no cap.")
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--point-lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model-config", type=Path, help="Explicit model overrides, recorded in config.json.")
    parser.add_argument("--phase", choices=("auto", "autoencoder", "point_regression", "train"), default="auto")
    parser.add_argument("--ae-checkpoint", type=Path)
    parser.add_argument("--ae-latent-checkpoint-policy", choices=("final", "best"), default="final",
                        help="DeepCAD point-stage latent space; best is overlap-validation diagnostic only.")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--feedback-dataset", type=Path,
                        help="ReACT real-history/reward dataset; replaces --dataset for row loading.")
    args = parser.parse_args(argv)
    for key, value in DEFAULTS[args.method].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if min(args.batch_size, args.point_batch_size, args.epochs, args.point_epochs, args.cpu_threads) < 1:
        parser.error("batch sizes, epochs and CPU thread count must be positive")
    if min(args.lr, args.point_lr) <= 0 or not all(math.isfinite(x) for x in (args.lr, args.point_lr)):
        parser.error("learning rates must be finite and positive")
    if args.max_steps < 0 or args.warmup_steps < 0:
        parser.error("max-steps and warmup-steps must be nonnegative")
    if args.method != "deepcad" and args.phase not in ("auto", "train"):
        parser.error("only DeepCAD has separate autoencoder and point-regression phases")
    if args.method == "deepcad" and args.phase == "train":
        parser.error("DeepCAD phase must be auto, autoencoder or point_regression")
    if args.method == "deepcad" and args.phase == "point_regression" and not (args.ae_checkpoint or args.resume):
        parser.error("independent point regression requires --ae-checkpoint or --resume")
    if args.ae_checkpoint:
        if args.method != "deepcad" or args.phase != "point_regression":
            parser.error("--ae-checkpoint requires DeepCAD --phase point_regression")
        if args.resume:
            parser.error("--ae-checkpoint initializes a new point run and cannot be combined with --resume")
        if args.ae_latent_checkpoint_policy != "final":
            parser.error("--ae-checkpoint requires the full-budget final autoencoder policy")
    return args


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def import_deepcad_autoencoder(path, model, configuration, dataset_sha256, training_rows):
    """Import only a completed AE, preserving its recorded original provenance.

    This is deliberately not a resume: point weights, Adam and RNG state are
    never imported, even if the source checkpoint happens to contain them.
    """
    path = Path(path).resolve()
    checkpoint_sha256 = file_hash(path)
    initial = torch.load(path, map_location="cpu", weights_only=False)
    if file_hash(path) != checkpoint_sha256:
        raise ValueError("ae_import_checkpoint_changed_during_read")
    if (initial.get("schema") != CHECKPOINT_SCHEMA or initial.get("method") != "deepcad"
            or initial.get("phase") != "autoencoder"):
        raise ValueError("ae_import_requires_deepcad_autoencoder_checkpoint_schema")
    source_training = initial.get("training", {})
    if (initial.get("checkpoint_kind") != "phase_final"
            or source_training.get("selection_source") != "fixed_declared_budget_final"
            or source_training.get("smoke") is not False):
        raise ValueError("ae_import_requires_non_smoke_full_budget_final")
    if initial.get("dataset_sha256") != dataset_sha256:
        raise ValueError("ae_import_dataset_sha256_mismatch")
    source_configuration = initial.get("config", {})
    ae_configuration = {key: configuration[key] for key in DEEPCAD_AUTOENCODER_CONFIG_KEYS
                        if key in configuration}
    source_ae_configuration = {key: source_configuration[key] for key in DEEPCAD_AUTOENCODER_CONFIG_KEYS
                               if key in source_configuration}
    if ae_configuration != source_ae_configuration:
        raise ValueError("ae_import_autoencoder_configuration_mismatch")
    budget = initial.get("phase_budgets", {}).get("autoencoder", {})
    history = initial.get("phase_history", [])
    ae_history = [item for item in history if item.get("phase") == "autoencoder"]
    positive_integer_fields = ("epochs", "batch_size", "training_rows", "expected_full_steps", "actual_steps")
    if (any(type(budget.get(key)) is not int or budget[key] < 1 for key in positive_integer_fields)
            or len(ae_history) != 1 or len(history) != 1):
        raise ValueError("ae_import_incomplete_autoencoder_budget_history")
    expected = math.ceil(budget["training_rows"] / budget["batch_size"]) * budget["epochs"]
    phase = ae_history[0]
    if (budget.get("full_budget_completed") is not True or budget.get("step_limit") != 0
            or (training_rows is not None and budget["training_rows"] != training_rows)
            or budget["expected_full_steps"] != expected or budget["actual_steps"] != expected
            or phase.get("full_budget_completed") is not True or phase.get("step_limit") != 0
            or phase.get("phase_steps") != expected or phase.get("expected_full_steps") != expected
            or phase.get("start_step") != 0 or phase.get("end_step") != expected
            or phase.get("epochs_requested") != budget["epochs"]
            or phase.get("batch_size") != budget["batch_size"]
            or initial.get("global_step") != expected or source_training.get("phase_step") != expected
            or source_training.get("epoch") != budget["epochs"]
            or source_training.get("batch_size") != budget["batch_size"]
            or source_training.get("phase_limit") != 0
            or source_training.get("batch_offset") != 0 or source_training.get("epoch_complete") is not True):
        raise ValueError("ae_import_incomplete_autoencoder_budget_history")
    source_config_path = path.parent / "config.json"
    source_config_bytes = source_config_path.read_bytes()
    source_record = json.loads(source_config_bytes)
    source_hashes = source_record.get("source_sha256", {})
    if (source_record.get("schema") != "external_baselines.training_config.v1"
            or source_record.get("method") != "deepcad" or source_record.get("smoke") is not False
            or source_record.get("dataset_sha256") != dataset_sha256
            or source_record.get("model_config") != source_configuration
            or source_record.get("train_rows") != budget["training_rows"]
            or not isinstance(source_hashes, dict) or not source_hashes
            or any(not isinstance(value, str) or len(value) != 64
                   or any(character not in "0123456789abcdef" for character in value)
                   for value in source_hashes.values())):
        raise ValueError("ae_import_original_training_config_provenance_mismatch")
    prefix = "autoencoder."
    state = {key[len(prefix):]: value for key, value in initial["state_dict"].items()
             if key.startswith(prefix)}
    # Strict submodule loading rejects missing/extra/misshaped AE tensors while
    # allowing an intentionally different point architecture in the new run.
    model.autoencoder.load_state_dict(state, strict=True)
    lineage = {"schema": "external_baselines.deepcad_autoencoder_import.v1",
        "initialization_mode": "frozen_autoencoder_only_new_point_optimizer",
        "checkpoint_path": str(path), "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_schema": initial["schema"],
        "original_config_path": str(source_config_path),
        "original_config_sha256": hashlib.sha256(source_config_bytes).hexdigest(),
        "original_config": source_record, "original_source_sha256": source_hashes,
        "original_source_provenance": "hashes_recorded_by_original_training_config_not_revalidated_as_current_sources",
        "autoencoder_config": ae_configuration, "imported_state_prefix": prefix,
        "inherited_global_step": expected, "point_weights_imported": False,
        "optimizer_imported": False, "rng_state_imported": False,
        "autoencoder_retrained_in_this_run": False}
    return initial, lineage


def atomic_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_checkpoint(path, value):
    temporary = Path(str(path) + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def physical_gpu_id(device):
    device = torch.device(device)
    if device.type != "cuda":
        return None
    index = 0 if device.index is None else device.index
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        population = [part.strip() for part in visible.split(",") if part.strip()]
        if index >= len(population):
            raise ValueError("CUDA device index is outside CUDA_VISIBLE_DEVICES")
        identity = population[index]
    else:
        identity = str(index)
    if not identity or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in identity):
        raise ValueError("unrecognized physical GPU identifier")
    return identity


@contextmanager
def exclusive_lock(path):
    with Path(path).open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"training_resource_already_locked:{path}") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def gpu_lock(device):
    identity = physical_gpu_id(device)
    if identity is None:
        yield
    else:
        with exclusive_lock(f"/tmp/cad_vla_minimal_gpu{identity}.lock"):
            yield


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.random.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    if state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def scalar_metrics(result):
    metrics = {}
    for key, value in result.items():
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            value = value.detach().item()
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            if not math.isfinite(value):
                raise FloatingPointError(f"nonfinite_metric:{key}")
            metrics[key] = float(value)
    return metrics


def phases_for(args):
    if args.method != "deepcad":
        return ["train"]
    return ["autoencoder", "point_regression"] if args.phase == "auto" else [args.phase]


def _validate_loss(method, model, rows, device, batch_size, *, seed=1729):
    if not rows:
        return None
    model.eval()
    totals, count = {}, 0
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    # Validation must not consume the dropout/diffusion RNG stream used by the
    # next training batch, especially at a mid-epoch resume checkpoint.
    with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            torch.cuda.default_generators[cuda_devices[0]].manual_seed(seed)
        for offset in range(0, len(rows), batch_size):
            selected = rows[offset:offset + batch_size]
            values = scalar_metrics(batch_loss(method, model, collate_method_rows(method, selected, device)))
            for key, value in values.items():
                totals[key] = totals.get(key, 0.) + value * len(selected)
            count += len(selected)
    return {key: value / count for key, value in totals.items()}


def train(args):
    args.dataset, args.run_dir = args.dataset.resolve(), args.run_dir.resolve()
    dataset_path = (args.feedback_dataset or args.dataset).resolve()
    if args.resume:
        if not (args.run_dir / "last.pt").is_file():
            raise FileNotFoundError("resume requires an existing run-dir/last.pt")
    else:
        args.run_dir.mkdir(parents=True, exist_ok=False)
    with exclusive_lock(args.run_dir / ".run.lock"), gpu_lock(args.device):
        status_path = args.run_dir / "status.json"
        try:
            return _train_locked(args, dataset_path)
        except BaseException as error:
            atomic_json(status_path, {"status": "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                "method": args.method, "error_type": type(error).__name__, "error": str(error),
                "run_dir": str(args.run_dir), "checkpoint": str(args.run_dir / "last.pt")
                    if (args.run_dir / "last.pt").is_file() else None,
                "completed_training_claimed": False})
            raise


def _train_locked(args, dataset_path):
    started = time.monotonic()
    torch.set_num_threads(args.cpu_threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    payload = validate_dataset(torch.load(dataset_path, map_location="cpu", weights_only=False))
    dataset_sha256 = file_hash(dataset_path)
    training_rows, validation_rows = payload["train"], payload.get("val", [])
    if args.smoke:
        training_rows, validation_rows = training_rows[:32], validation_rows[:4]
    if args.model_config:
        overrides = json.loads(args.model_config.read_text())
    else:
        overrides = {}
    resume = torch.load(args.run_dir / "last.pt", map_location="cpu", weights_only=False) if args.resume else None
    if resume:
        if (resume.get("schema") != CHECKPOINT_SCHEMA or resume["method"] != args.method
                or resume.get("dataset_path") != str(dataset_path)
                or resume.get("dataset_sha256") != dataset_sha256):
            raise ValueError("resume checkpoint method/dataset provenance mismatch")
        if resume["training"]["smoke"] != args.smoke:
            raise ValueError("cannot resume a smoke checkpoint as a full-data run")
        saved_policy = resume.get("ae_latent_checkpoint_policy", "best")
        if args.method == "deepcad" and saved_policy != args.ae_latent_checkpoint_policy:
            raise ValueError("resume_ae_latent_checkpoint_policy_changed")
        if overrides:
            normalized_saved = json.loads(json.dumps(resume["config"]))
            normalized_requested = json.loads(json.dumps(overrides))
            if any(key not in normalized_saved or normalized_saved[key] != value
                   for key, value in normalized_requested.items()):
                raise ValueError("resume model overrides disagree with recorded configuration")
        overrides = resume["config"]
    model = build_model(args.method, overrides, train_rows=training_rows)
    configuration = model_config(model)
    training_rows, train_exclusions = prepare_rows(args.method, training_rows, configuration)
    if validation_rows:
        validation_rows, val_exclusions = prepare_rows(args.method, validation_rows, configuration)
    else:
        val_exclusions = []
    imported_ae = None
    autoencoder_lineage = resume.get("autoencoder_lineage") if resume else None
    if resume:
        model.load_state_dict(resume["state_dict"], strict=True)
    elif args.ae_checkpoint:
        imported_ae, autoencoder_lineage = import_deepcad_autoencoder(
            args.ae_checkpoint, model, configuration, dataset_sha256,
            None if args.smoke else len(training_rows))
    model = model.to(device)
    source_files = [Path(__file__), ROOT / "external_baselines/runtime.py", ROOT / "external_baselines/dataset.py"]
    source_files += sorted((ROOT / "external_baselines" / args.method).rglob("*.py"))
    record = {"schema": "external_baselines.training_config.v1", "method": args.method,
        "dataset_path": str(dataset_path), "dataset_sha256": dataset_sha256,
        "model_config": configuration, "arguments": {key: str(value) if isinstance(value, Path) else value
                                                    for key, value in vars(args).items()},
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "smoke": args.smoke, "scope": "seen_training_domain_diagnostic_no_heldout_claim",
        "validation_scope": payload["spec"]["validation_scope"],
        "train_rows": len(training_rows), "val_rows": len(validation_rows),
        "source_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in source_files},
        "task_adaptations": {"point_regression_lr": args.point_lr,
            "react_lr": args.lr if args.method == "react" else None,
            "native_model_shrunk_for_smoke": False, "explicit_model_overrides": bool(args.model_config)},
        "capacity_audit": {"train_exclusions": train_exclusions, "val_exclusions": val_exclusions},
        "physical_gpu": physical_gpu_id(device), "torch_version": torch.__version__}
    if autoencoder_lineage:
        record["autoencoder_lineage"] = autoencoder_lineage
    if device.type == "cuda":
        record["gpu_memory_total_bytes"] = torch.cuda.get_device_properties(device).total_memory
    atomic_json(args.run_dir / ("resume_config.json" if resume else "config.json"), record)
    all_phases = phases_for(args)
    if resume and resume["phase"] not in all_phases:
        raise ValueError("resume phase not requested by this run")
    prior = resume or imported_ae or {}
    global_step = int(prior.get("global_step", 0))
    best_by_phase = dict(prior.get("best_by_phase", {}))
    phase_history = list(prior.get("phase_history", []))
    phase_budgets = dict(prior.get("phase_budgets", {}))
    for phase_index, phase in enumerate(all_phases):
        if resume and phase_index < all_phases.index(resume["phase"]):
            continue
        if args.method == "deepcad":
            # The point branch regresses the declared AE latent checkpoint,
            # never jointly move or train an uninitialized CAD decoder.
            if phase == "point_regression" and (not resume or resume["phase"] != phase) and len(all_phases) > 1:
                selected_ae = f"autoencoder_{args.ae_latent_checkpoint_policy}.pt"
                ae = torch.load(args.run_dir / selected_ae, map_location="cpu", weights_only=False)
                model.load_state_dict(ae["state_dict"], strict=True)
            model.set_phase(phase)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        lr = args.point_lr if phase == "point_regression" else args.lr
        batch_size = args.point_batch_size if phase == "point_regression" else args.batch_size
        epochs = args.point_epochs if phase == "point_regression" else args.epochs
        optimizer = torch.optim.Adam(parameters, lr=lr)
        same_resume = resume is not None and resume["phase"] == phase
        # Phase numbering must survive requesting only the point phase on
        # resume; otherwise that switch silently changes sample ordering.
        order_phase_index = 1 if phase == "point_regression" else 0
        if same_resume:
            previous_training = resume["training"]
            for key, value in (("seed", args.seed), ("batch_size", batch_size),
                               ("learning_rate", lr), ("warmup_steps", args.warmup_steps if phase != "point_regression" else 0)):
                if key in previous_training and previous_training[key] != value:
                    raise ValueError(f"resume_training_configuration_changed:{key}")
            optimizer.load_state_dict(resume["optimizer"])
            restore_rng(resume["rng_state"])
            phase_step = int(resume["training"]["phase_step"])
            first_epoch = int(resume["training"]["epoch"])
            first_offset = int(resume["training"]["batch_offset"])
        else:
            phase_step, first_epoch, first_offset = 0, 0, 0
        phase_limit = args.max_steps
        if args.smoke:
            phase_limit = min(phase_limit or 10, 10)
        previous_phase = next((item for item in phase_history if item["phase"] == phase), {})
        phase_record = {"phase": phase, "start_step": previous_phase.get("start_step", global_step), "epochs_requested": epochs,
                         "step_limit": phase_limit, "batch_size": batch_size, "learning_rate": lr}
        expected_steps = math.ceil(len(training_rows) / batch_size) * epochs
        for epoch in range(first_epoch, epochs):
            if phase_limit and phase_step >= phase_limit:
                break
            order = torch.randperm(len(training_rows), generator=torch.Generator().manual_seed(
                args.seed + epoch + order_phase_index * 1000003)).tolist()
            offset_start = first_offset if epoch == first_epoch else 0
            values_sum, examples, next_offset = {}, 0, offset_start
            model.train()
            for offset in range(offset_start, len(order), batch_size):
                selected = [training_rows[index] for index in order[offset:offset + batch_size]]
                warmup = args.warmup_steps if phase != "point_regression" else 0
                current_lr = lr * min(1., (phase_step + 1) / max(1, warmup))
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                optimizer.zero_grad(set_to_none=True)
                result = batch_loss(args.method, model, collate_method_rows(args.method, selected, device))
                metrics = scalar_metrics(result)
                loss = result["loss"]
                if loss.ndim or not torch.isfinite(loss):
                    raise FloatingPointError("training_loss_must_be_finite_scalar")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                optimizer.step()
                phase_step += 1; global_step += 1; examples += len(selected)
                next_offset = offset + len(selected)
                for key, value in metrics.items():
                    values_sum[key] = values_sum.get(key, 0.) + value * len(selected)
                event = {"event": "train", "method": args.method, "phase": phase,
                    "epoch": epoch, "global_step": global_step, "phase_step": phase_step,
                    "batch_examples": len(selected), "lr": current_lr, "grad_norm_before_clip": float(norm), **metrics}
                with (args.run_dir / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(event, allow_nan=False) + "\n")
                if phase_step == 1 or phase_step % 10 == 0:
                    print(json.dumps(event), flush=True)
                if phase_limit and phase_step >= phase_limit:
                    break
            train_metrics = {key: value / examples for key, value in values_sum.items()} if examples else {}
            validation = _validate_loss(args.method, model, validation_rows, device, batch_size,
                                        seed=args.seed + order_phase_index * 1000003 + 1729)
            selection_loss = validation["loss"] if validation is not None else train_metrics["loss"]
            improved = selection_loss < best_by_phase.get(phase, float("inf"))
            if improved:
                best_by_phase[phase] = selection_loss
            completed_epoch = next_offset >= len(order)
            full_phase_complete = phase_step == expected_steps
            phase_record.update(end_step=global_step, phase_steps=phase_step,
                expected_full_steps=expected_steps, full_budget_completed=full_phase_complete,
                best_selection_loss=best_by_phase.get(phase))
            phase_history = [item for item in phase_history if item["phase"] != phase] + [dict(phase_record)]
            phase_budgets[phase] = {"epochs": epochs, "batch_size": batch_size,
                "training_rows": len(training_rows), "expected_full_steps": expected_steps,
                "actual_steps": phase_step, "step_limit": phase_limit,
                "full_budget_completed": full_phase_complete}
            checkpoint = {"schema": CHECKPOINT_SCHEMA, "method": args.method, "config": configuration,
                "state_dict": model.state_dict(), "phase": phase, "dataset_path": str(dataset_path),
                "dataset_sha256": dataset_sha256, "global_step": global_step,
                "best_by_phase": best_by_phase, "rng_state": rng_state(),
                "ae_latent_checkpoint_policy": args.ae_latent_checkpoint_policy,
                "phase_history": phase_history, "phase_budgets": phase_budgets,
                "training": {"smoke": args.smoke, "scope": record["scope"],
                    "phase_step": phase_step, "epoch": epoch + int(completed_epoch),
                    "seed": args.seed, "batch_size": batch_size, "learning_rate": lr,
                    "warmup_steps": args.warmup_steps if phase != "point_regression" else 0,
                    "batch_offset": 0 if completed_epoch else next_offset,
                    "selection_source": "fixed_declared_budget_final" if full_phase_complete else "latest_training_step_not_validation_selected",
                    "train_metrics": train_metrics, "validation_metrics": validation,
                    "phase_limit": phase_limit, "epoch_complete": completed_epoch}, "optimizer": optimizer.state_dict()}
            if autoencoder_lineage:
                checkpoint["autoencoder_lineage"] = autoencoder_lineage
            atomic_checkpoint(args.run_dir / "last.pt", checkpoint)
            if improved:
                best = {key: value for key, value in checkpoint.items() if key != "optimizer"}
                best["training"] = {**best["training"], "selection_source":
                    "overlapping_train_domain_validation_loss" if validation is not None else "training_loss"}
                atomic_checkpoint(args.run_dir / f"{phase}_best.pt", best)
                atomic_checkpoint(args.run_dir / "best.pt", best)
            validation_event = {"event": "validation", "phase": phase, "epoch": epoch,
                "global_step": global_step, "metrics": validation, "best_selection_loss": best_by_phase[phase]}
            with (args.run_dir / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(validation_event, allow_nan=False) + "\n")
            atomic_json(args.run_dir / "status.json", {"status": "RUNNING", "method": args.method,
                "phase": phase, "global_step": global_step, "phase_step": phase_step,
                "last_checkpoint": str(args.run_dir / "last.pt"), "smoke": args.smoke})
            if phase_limit and phase_step >= phase_limit:
                break
        phase_record.update(end_step=global_step, phase_steps=phase_step,
            expected_full_steps=expected_steps, full_budget_completed=phase_step == expected_steps,
            best_selection_loss=best_by_phase.get(phase))
        phase_history = [item for item in phase_history if item["phase"] != phase] + [dict(phase_record)]
        phase_budgets[phase] = {"epochs": epochs, "batch_size": batch_size,
            "training_rows": len(training_rows), "expected_full_steps": expected_steps,
            "actual_steps": phase_step, "step_limit": phase_limit,
            "full_budget_completed": phase_step == expected_steps}
        final = torch.load(args.run_dir / "last.pt", map_location="cpu", weights_only=False)
        final = {key: value for key, value in final.items() if key != "optimizer"}
        final.update(phase_history=phase_history, phase_budgets=phase_budgets, checkpoint_kind="phase_final")
        final["training"] = {**final["training"], "selection_source":
            "fixed_declared_budget_final" if phase_step == expected_steps else "reduced_phase_final_diagnostic"}
        atomic_checkpoint(args.run_dir / f"{phase}_final.pt", final)
        resume = None
    status = {"status": "COMPLETE", "method": args.method, "global_step": global_step,
        "phases": phase_history, "phase_budgets": phase_budgets,
        "ae_latent_checkpoint_policy": args.ae_latent_checkpoint_policy,
        "formal_evaluation_checkpoint": str(args.run_dir / "last.pt"),
        "best_checkpoint_usage": "diagnostic_only_overlap_training_validation",
        "smoke": args.smoke, "scope": record["scope"],
        "result_kind": "integrity_smoke_only" if args.smoke else (
            "reduced_training_diagnostic" if args.max_steps else "trained_seen_domain_baseline"),
        "full_training_completed": (not args.smoke and not args.max_steps
            and all(item.get("full_budget_completed") for item in phase_history)
            and (args.method != "deepcad" or all(phase in phase_budgets
                 for phase in ("autoencoder", "point_regression")))),
        "deepcad_point_phase_trained": args.method == "deepcad" and "point_regression" in all_phases,
        "autoencoder_only": args.method == "deepcad" and all_phases == ["autoencoder"],
        "heldout_generalization_claimed": False,
        "seconds": time.monotonic() - started, "best_checkpoint": str(args.run_dir / "best.pt"),
        "last_checkpoint": str(args.run_dir / "last.pt")}
    if autoencoder_lineage:
        status["autoencoder_lineage"] = autoencoder_lineage
    atomic_json(args.run_dir / "status.json", status)
    print(json.dumps(status), flush=True)
    return status


def main(argv=None):
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
