#!/usr/bin/env python3
"""Train only bounded cached rows; stage 2 cannot mutate stage 1 parameters."""

import argparse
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

from minimal_cad.data import collate_rows, configure_legacy, load_cache

configure_legacy()

from minimal_cad.io import append_json, atomic_checkpoint, atomic_json, digest, source_hashes
from minimal_cad.metrics import discrete_metrics, physical_metrics
from minimal_cad.model import MinimalCADModel, ModelConfig
from minimal_cad.batched import RowBatches, evaluate_rows
from minimal_cad.mixture import BalancedRowSampler
from minimal_cad.runtime import gpu_lock_path

TRAINING_SCHEMA = "cad_autonomous.two_stage.v3"
CHECKPOINT_SCHEMA = "cad_autonomous.checkpoint.v3"
DECODE_POLICY = "autonomous_v3_no_semantic_override"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage1-steps", type=int, default=600)
    parser.add_argument("--stage2-steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--stage1-lr", type=float, default=0.001)
    parser.add_argument("--stage2-lr", type=float, default=0.001)
    parser.add_argument("--stage1-final-lr-ratio", type=float, default=1.0,
                        help="cosine decay of discrete LR; 1 retains the legacy constant LR")
    parser.add_argument("--stage2-final-lr-ratio", type=float, default=0.01,
                        help="cosine decay of Flow LR; 1 reproduces a constant LR")
    parser.add_argument("--warmup-ratio", type=float, default=0.0,
                        help="linear warmup fraction independently applied to each stage")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--gradient-accumulation", type=int, default=1,
                        help="microbatches per optimizer update")
    parser.add_argument("--diagnostic-rows", type=int, default=0,
                        help="fixed prefix used for TensorBoard loss diagnostics; 0 means all")
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--hierarchy-layers", type=int, default=1)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--val-limit", type=int, default=4)
    parser.add_argument("--validation-source", choices=("cache", "train"), default="cache",
                        help="evaluate the cache validation split or a fixed sample of training rows")
    parser.add_argument("--train-validation-rows", type=int, default=0,
                        help="number of training rows used for validation when --validation-source=train")
    parser.add_argument("--batch-size", type=int, default=0,
                        help="0 retains old bounded full-batch path; scaled experiments require >0")
    parser.add_argument("--balanced-views", action="store_true",
                        help="iteration zero: cover all observations once per stage before balanced "
                             "trajectory/state/view sampling; DAgger rounds retain the source mixture")
    parser.add_argument("--dagger-mixture-iteration", type=int, default=0,
                        help="balance canonical/current/history 40/40/20 for this DAgger round; "
                             "without history use 60/40; implies balanced views")
    parser.add_argument("--profile-tolerance-mm", type=float)
    parser.add_argument("--distance-tolerance-mm", type=float)
    parser.add_argument("--stage2-policy", choices=("strict", "budget"), default="strict",
                        help="budget trains conditional Flow after the discrete budget, without claiming its gate passed")
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--tensorboard", action="store_true",
                        help="live losses, module metrics and fixed-seed held-out diagnostic losses")
    parser.add_argument("--data-parallel", action="store_true",
                        help="replicate the actor across all visible CUDA devices")
    parser.add_argument("--force-stage2", action="store_true",
                        help="explicit conditional diagnostic even when free discrete gate fails")
    parser.add_argument("--fixed-stage-budget", action="store_true",
                        help="run the full update budget even after an early stable gate pass")
    return parser.parse_args()


class ForwardDataParallel:
    """Use DataParallel only for forward passes while keeping trainer APIs on the core model.

    The actor exposes stage switching, losses and flow sampling as methods on
    MinimalCADModel. Wrapping the whole object would hide those methods, so
    this adapter delegates every non-forward attribute to the core model and
    replicates only its forward computation.
    """

    def __init__(self, core, device_ids):
        self.core = core
        self.parallel = torch.nn.DataParallel(core, device_ids=device_ids,
                                              output_device=device_ids[0])

    def __call__(self, *args, **kwargs):
        return self.parallel(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.core, name)

    def train(self, mode=True):
        self.core.train(mode)
        return self

    def eval(self):
        return self.train(False)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weights(target, bins=64):
    weights = {}
    for key, active in (("profile_codes", target["profile_active_mask"].bool()),
                        ("distance_code", torch.ones_like(target["distance_code"], dtype=torch.bool))):
        counts = torch.bincount(target[key][active].long(), minlength=bins).float()
        present = counts > 0
        value = torch.ones_like(counts)
        value[present] = (counts[present].mean() / counts[present]).sqrt().clamp(max=4.0)
        weights[key] = value / value[present].mean()
    return weights


def class_weights_from_rows(rows, bins=64):
    counts = {
        "profile_codes": torch.zeros(bins, dtype=torch.float64),
        "distance_code": torch.zeros(bins, dtype=torch.float64),
    }
    for row in rows:
        target = row["targets"]
        active = target["profile_active_mask"].bool()
        counts["profile_codes"] += torch.bincount(
            target["profile_codes"][active].long(), minlength=bins
        ).double()
        counts["distance_code"] += torch.bincount(
            target["distance_code"].reshape(-1).long(), minlength=bins
        ).double()
    weights = {}
    for key, value_counts in counts.items():
        present = value_counts > 0
        value = torch.ones_like(value_counts, dtype=torch.float32)
        value[present] = (
            value_counts[present].mean() / value_counts[present]
        ).sqrt().clamp(max=4.0).float()
        weights[key] = value / value[present].mean()
    return weights


def scheduled_lr(step, steps, base_lr, warmup_ratio, final_ratio):
    warmup_steps = int(round(steps * warmup_ratio))
    if warmup_steps and step <= warmup_steps:
        return base_lr * step / warmup_steps
    decay_steps = max(1, steps - warmup_steps)
    progress = (step - warmup_steps - 1) / max(1, decay_steps - 1)
    progress = min(max(progress, 0.0), 1.0)
    factor = final_ratio + (1.0 - final_ratio) * (1.0 + math.cos(math.pi * progress)) / 2.0
    return base_lr * factor


def named_digest(named):
    import hashlib
    h = hashlib.sha256()
    for name, value in sorted(named):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def serialize_prediction(pred, index):
    return {key: value[index].detach().cpu().tolist() if isinstance(value, torch.Tensor) else value
            for key, value in pred.items()}


def select_train_validation_rows(rows, count, seed):
    """Select reproducible seen training rows and bind their identities."""
    if count < 1:
        raise ValueError("train validation requires a positive row count")
    if count > len(rows):
        raise ValueError(
            f"train validation requested {count} rows, but training contains {len(rows)}"
        )
    indices = sorted(random.Random(seed).sample(range(len(rows)), count))
    selected = [rows[index] for index in indices]
    identities = [
        {"index": index, "sample_id": str(row.get("metadata", {}).get("sample_id", ""))}
        for index, row in zip(indices, selected)
    ]
    encoded = json.dumps(
        identities, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    receipt = {
        "source": "train",
        "scope": "same_training_rows_memorization_not_generalization",
        "count": len(selected),
        "indices": indices,
        "identity_sha256": hashlib.sha256(encoded).hexdigest(),
    }
    return selected, receipt


@torch.no_grad()
def evaluate(model, batch, *, with_flow, save_predictions=False, executor_spec=None):
    model.eval()
    feat, target = batch["features"], batch["targets"]
    free = model(feat)
    conditional = model(feat, teacher=target)
    result = {
        "free": discrete_metrics(free, target, executor_spec=executor_spec),
        "gt_parent_diagnostic": discrete_metrics(conditional, target, executor_spec=executor_spec),
        "gt_parent_diagnostic_not_autonomous": True,
        "free_prediction_inputs": "observation_features_only_no_gt_parents_or_codes",
    }
    final = model.sample_flow(free) if with_flow else free["pred"]
    result["free_geometry"] = physical_metrics(free["pred"], final, target, feat["scale"])
    result["free_geometry"]["interpretation"] = "GT_slot_aligned_diagnostic; read_with_topology_and_pointer_accuracy"
    if with_flow:
        oracle = model.sample_flow(conditional, codes_from=target)
        coarse_oracle = dict(oracle)
        q = model.quantizers
        active = target["profile_active_mask"].bool()
        coarse_oracle["profile_values"] = q.decode_profile(
            target["profile_codes"], torch.zeros_like(target["profile_residual_latent"]), active)
        coarse_oracle["distance_mm"] = q.decode_distance(
            target["distance_code"], torch.zeros_like(target["distance_residual_latent"]),
            target["direction"], feat["scale"])
        result["gt_code_flow_diagnostic"] = physical_metrics(coarse_oracle, oracle, target, feat["scale"])
    if save_predictions:
        result["predictions"] = [{"sample_id": meta["sample_id"],
                                   "prediction": serialize_prediction(final, i)}
                                  for i, meta in enumerate(batch["metadata"])]
    return result


def discrete_gate(metrics):
    return metrics["free"]["complete_discrete_exact"] >= 0.999


def flow_gate(metrics, profile_tolerance_mm=None, distance_tolerance_mm=None):
    # Complex loops can intersect even when their average coordinate error is
    # small. Require autonomous geometry and worst-coordinate accuracy too;
    # an oracle-only mean must never declare the free actor stable.
    if profile_tolerance_mm is not None or distance_tolerance_mm is not None:
        tolerance = metrics["tolerance"]
        if (tolerance['profile_tolerance_mm'] != profile_tolerance_mm
                or tolerance['distance_tolerance_mm'] != distance_tolerance_mm):
            raise ValueError('Flow gate tolerance differs from evaluated tolerance')
        return tolerance["action_parameters_within_tolerance_count"] == tolerance["tasks"]
    return discrete_gate(metrics) and all(
        value["profile_final_mae_mm"] < min(0.1, value["profile_coarse_mae_mm"] * 0.2)
        and value["distance_final_mae_mm"] < min(0.1, value["distance_coarse_mae_mm"] * 0.2)
        and value["profile_final_max_error_mm"] < 0.1
        and value["distance_final_max_error_mm"] < 0.1
        for value in (metrics["free_geometry"], metrics["gt_code_flow_diagnostic"])
    )


def stage_gates_passed(completed, update_counts, *, forced_stage2=False):
    """Two completed, stable, genuinely updated stages certify a training fit.

    A dry run forced through an unready discrete stage remains a diagnostic.
    This never certifies validation/generalization or actual CAD execution.
    """
    return not forced_stage2 and all(
        completed.get(stage, {}).get("status") == "COMPLETE"
        and completed[stage].get("stable_quality_gate", False)
        and completed[stage].get("quality_gate", False)
        and completed[stage].get("consecutive_gate_passes", 0) >= 2
        and completed[stage].get("steps", 0) > 0
        and update_counts.get(stage, 0) > 0
        for stage in ("discrete", "flow")
    )


def main():
    args = parse_args()
    if args.stage1_steps < 0 or args.stage2_steps < 0 or args.eval_every < 1:
        raise ValueError("nonnegative stage steps and positive evaluation interval required")
    if args.stage1_steps + args.stage2_steps == 0:
        raise ValueError("at least one training stage required")
    if not all(0 < value <= 1 for value in (
            args.stage1_final_lr_ratio, args.stage2_final_lr_ratio)):
        raise ValueError("stage final LR ratios must lie in (0, 1]")
    if not 0 <= args.warmup_ratio < 1:
        raise ValueError("warmup_ratio must lie in [0, 1)")
    if args.weight_decay < 0 or args.grad_clip <= 0:
        raise ValueError("weight decay must be nonnegative and grad clip positive")
    if args.gradient_accumulation < 1 or args.diagnostic_rows < 0:
        raise ValueError("gradient accumulation must be positive and diagnostic rows nonnegative")
    if args.validation_source == "train" and args.train_validation_rows < 1:
        raise ValueError("--validation-source=train requires --train-validation-rows > 0")
    if args.validation_source == "cache" and args.train_validation_rows:
        raise ValueError("--train-validation-rows is only valid with --validation-source=train")
    scaled = args.train_limit == 0 or args.val_limit == 0 or args.train_limit > 32 or args.val_limit > 4
    if args.batch_size < 0 or (scaled and args.batch_size == 0):
        raise ValueError("Scaled experiments require a positive minibatch size")
    if args.dagger_mixture_iteration < 0:
        raise ValueError("DAgger mixture iteration must be nonnegative")
    if (args.balanced_views or args.dagger_mixture_iteration) and not args.batch_size:
        raise ValueError("Balanced view/DAgger sampling requires the minibatch path")
    tolerances = (args.profile_tolerance_mm, args.distance_tolerance_mm)
    if any(v is not None for v in tolerances) and not all(
            v is not None and math.isfinite(v) and v > 0 for v in tolerances):
        raise ValueError("Supply both finite positive mm tolerances")
    if any(v is not None for v in tolerances) and not args.batch_size:
        raise ValueError("Explicit tolerance reporting requires the batched evaluation path")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA unavailable; no implicit CPU fallback")
    gpu_locks_held = []
    visible_devices = []
    if args.device.startswith("cuda"):
        visible_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu_ids = {
            "0": "0",
            "1": "1",
            "3": "3",
            # Historical MIG UUID retained for older GPU3-based runs.
            "GPU-9bcacdb0-d674-c6e1-1a75-c02ce4b674b0": "3",
        }
        visible_devices = [item.strip() for item in (visible_gpu or "").split(",") if item.strip()]
        if not visible_devices or any(item not in gpu_ids for item in visible_devices):
            raise ValueError(
                "This bounded pilot requires physical GPU 0, 1, or 3 via CUDA_VISIBLE_DEVICES"
            )
        if args.data_parallel and len(visible_devices) < 2:
            raise ValueError("--data-parallel requires at least two visible CUDA devices")
        for physical in visible_devices:
            lock = gpu_lock_path(gpu_ids[physical]).open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu_locks_held.append(lock)
    # This new directory contains only this attempt; never resume into old runs.
    args.run_dir.mkdir(parents=True, exist_ok=False)
    run = args.run_dir
    start = time.monotonic()
    writer = None
    atomic_json(run / "status.json", {"status": "PREPARING", "pid": os.getpid()})
    try:
        # A train-sourced validation run does not consume the cache validation
        # split. Load one row only so the cache contract is still checked.
        cache_val_limit = 1 if args.validation_source == "train" else args.val_limit
        cache = load_cache(args.cache, train_limit=args.train_limit, val_limit=cache_val_limit)
        if args.validation_source == "train":
            validation_rows, validation_selection = select_train_validation_rows(
                cache["train"], args.train_validation_rows, args.seed
            )
        else:
            validation_rows = cache["val"]
            validation_selection = {
                "source": "cache",
                "scope": "cache_validation_split",
                "count": len(validation_rows),
            }
        seed_all(args.seed)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high")
        cfg_dict = dict(cache["spec"]["model_config"])
        cfg_dict.update(hidden_dim=args.hidden_dim, num_heads=args.heads, ode_steps=args.ode_steps,
                        num_layers=args.num_layers, hierarchy_layers=args.hierarchy_layers)
        cfg = ModelConfig(**cfg_dict)
        if cfg.architecture_version != 3:
            raise ValueError("autonomous trainer requires an explicitly prepared architecture_version=3 cache")
        model = MinimalCADModel(cfg, cache["spec"]["profile_contract"], cache["spec"]["distance_contract"]).to(args.device)
        forward_model = (ForwardDataParallel(model, list(range(len(visible_devices))))
                         if args.data_parallel else model)
        if args.initialize_from:
            initial = torch.load(args.initialize_from, map_location="cpu", weights_only=False)
            if initial.get("schema") != CHECKPOINT_SCHEMA or initial.get("decode_policy") != DECODE_POLICY:
                raise ValueError("initialization requires a matching autonomous v3 checkpoint and decode policy")
            if initial["model_config"] != asdict(cfg):
                raise ValueError("initialization model configuration mismatch")
            if initial["spec"]["profile_contract"] != cache["spec"]["profile_contract"]:
                raise ValueError("initialization Profile contract mismatch")
            if initial["spec"]["distance_contract"] != cache["spec"]["distance_contract"]:
                raise ValueError("initialization distance contract mismatch")
            model.load_state_dict(initial["model"], strict=True)
        if args.batch_size:
            sampler = (BalancedRowSampler(cache["train"], iteration=args.dagger_mixture_iteration,
                                          seed=args.seed,
                                          full_coverage_first=bool(args.balanced_views and
                                                                   not args.dagger_mixture_iteration))
                       if args.balanced_views or args.dagger_mixture_iteration else None)
            if sampler is not None:
                for steps in (args.stage1_steps, args.stage2_steps):
                    if steps:
                        sampler.validate_stage_budget(steps * args.batch_size * args.gradient_accumulation)
            train = RowBatches(cache["train"], args.device, args.batch_size, sampler=sampler)
            val = RowBatches(validation_rows, args.device, args.batch_size)
            weights = {
                key: value.to(args.device)
                for key, value in class_weights_from_rows(cache['train']).items()
            }
        else:
            train = collate_rows(cache["train"], device=args.device)
            val = collate_rows(validation_rows, device=args.device)
            weights = class_weights(train["targets"])
        def evaluate_split(batch, **kwargs):
            if args.batch_size:
                return evaluate_rows(forward_model, batch, executor_spec=cache['spec'],
                    profile_tolerance_mm=args.profile_tolerance_mm or 0.5,
                    distance_tolerance_mm=args.distance_tolerance_mm or 0.5, **kwargs)
            return evaluate(forward_model, batch, executor_spec=cache['spec'], **kwargs)
        def configured_flow_gate(metrics):
            return flow_gate(metrics, *tolerances)
        configuration = {
            "schema": TRAINING_SCHEMA, "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "decode_policy": DECODE_POLICY, "diagnostic_run": bool(args.force_stage2),
            "semantic_grammar_override_enabled": False,
            "r20c_action_priors_enabled": False, "frozen_r20c_geometry_frontend_retained": True,
            "supervision": {"training_parent_conditioning": "GT_parents_for_supervision",
                            "evaluation_conditioning": "predicted_parents_and_codes",
                            "loop_roles": "learned_classification_with_GT_loop_is_outer_targets"},
            "model_config": asdict(cfg), "spec": cache["spec"],
            "cache_sha256": digest(args.cache), "sources": source_hashes(ROOT),
            "torch": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "data_parallel": bool(args.data_parallel), "visible_device_count": len(visible_devices),
            "train_count": len(cache["train"]), "val_count": len(validation_rows),
            "validation_selection": validation_selection,
            "class_weight_source": "selected_training_rows_only", "rl_enabled": False,
            "training_sampling": train.sampling_receipt() if args.batch_size else {
                "policy": "legacy_full_batch", "rows": len(cache["train"])},
            "trainable_core_parameters": sum(p.numel() for p in model.parameters()),
            "scope": "one_sketch_one_coplanar_feature_multiple_profiles_and_loops",
            "input_panel": cache.get("panel_provenance", cache.get("provenance", {})),
        }
        atomic_json(run / "config.json", configuration)
        if args.batch_size:
            atomic_json(run / "sampling_receipt.json", train.sampling_receipt())
        if args.tensorboard:
            if not args.batch_size:
                raise ValueError('TensorBoard diagnostics require the minibatch path')
            from torch.utils.tensorboard import SummaryWriter
            from minimal_cad.training_monitor import diagnostic_losses, log_scalars
            writer = SummaryWriter(str(run / 'tensorboard'), flush_secs=5)

        def checkpoint(name, stage, step):
            atomic_checkpoint(run / name, {"schema": CHECKPOINT_SCHEMA, "decode_policy": DECODE_POLICY,
                              "model": model.state_dict(),
                              "model_config": asdict(cfg), "spec": cache["spec"], "stage": stage,
                              "step": step, "seed": args.seed, "cache_sha256": configuration["cache_sha256"],
                              "sources": configuration["sources"], "optimizer": optimizer.state_dict() if optimizer else None,
                              "torch_rng": torch.get_rng_state(), "rl_trained": False})

        optimizer = None
        baseline = {"train": evaluate_split(train, with_flow=False),
                    "val": evaluate_split(val, with_flow=False)}
        atomic_json(run / "baseline.json", baseline)
        last = baseline
        counts = {"discrete": 0, "flow": 0}
        completed = {stage: {"status": "NOT_REQUESTED" if not steps else "PENDING", "steps": 0,
                             "quality_gate": False, "stable_quality_gate": False}
                     for stage, steps in (("discrete", args.stage1_steps), ("flow", args.stage2_steps))}
        for stage, steps, lr in (("discrete", args.stage1_steps, args.stage1_lr),
                                 ("flow", args.stage2_steps, args.stage2_lr)):
            if not steps:
                continue
            discrete_ready = (completed.get("discrete", {}).get("consecutive_gate_passes", 0) >= 2
                              if args.stage1_steps else discrete_gate(last["train"]))
            if stage == "flow" and not discrete_ready and not args.force_stage2 and args.stage2_policy == 'strict':
                completed[stage] = {"status": "NOT_STARTED", "reason": "training_discrete_gate_not_stable"}
                break
            if args.batch_size and train.sampler is not None:
                train.sampler.begin_stage(
                    stage, draw_budget=steps * args.batch_size * args.gradient_accumulation)
            model.set_stage(stage)
            model.zero_grad(set_to_none=True)
            selected = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
            frozen_names = {name for name, p in model.named_parameters() if not p.requires_grad}
            frozen_before = named_digest([(n, p) for n, p in model.named_parameters() if n in frozen_names])
            trainable_before = {name: named_digest([(name, parameter)]) for name, parameter in selected}
            optimizer = torch.optim.AdamW(
                [p for _, p in selected], lr=lr, weight_decay=args.weight_decay
            )
            atomic_json(run / (stage + "_parameters.json"), {"trainable_names": [n for n, _ in selected],
                        "trainable_count": sum(p.numel() for _, p in selected), "frozen_before": frozen_before})
            gate_streak = 0
            first_grad = {}
            observed_nonzero_gradients = {name: False for name, _ in selected}
            gradient_observation_steps = []
            for step in range(1, steps + 1):
                final_ratio = (
                    args.stage1_final_lr_ratio if stage == "discrete"
                    else args.stage2_final_lr_ratio
                )
                current_lr = scheduled_lr(
                    step, steps, lr, args.warmup_ratio, final_ratio
                )
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                model.train()
                optimizer.zero_grad(set_to_none=True)
                reported_loss = 0.0
                reported_parts = {}
                for _ in range(args.gradient_accumulation):
                    batch = train.next() if args.batch_size else train
                    output = forward_model(batch["features"], teacher=batch["targets"])
                    if stage == "discrete":
                        loss, parts = model.discrete_loss(
                            output, batch["targets"], class_weights=weights
                        )
                    else:
                        loss, parts = model.flow_loss(output, batch["targets"])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite " + stage + " loss")
                    (loss / args.gradient_accumulation).backward()
                    reported_loss += float(loss.detach()) / args.gradient_accumulation
                    for key, value in parts.items():
                        scalar = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
                        reported_parts[key] = reported_parts.get(key, 0.0) + scalar / args.gradient_accumulation
                norm = torch.nn.utils.clip_grad_norm_([p for _, p in selected], args.grad_clip)
                if not torch.isfinite(norm):
                    raise FloatingPointError("nonfinite gradients")
                if step == 1:
                    first_grad = {n: float(p.grad.norm()) if p.grad is not None else None for n, p in selected}
                gradient_observation_steps.append(step)
                for name, parameter in selected:
                    if parameter.grad is not None and bool(parameter.grad.detach().ne(0).any()):
                        observed_nonzero_gradients[name] = True
                if any(parameter.grad is not None for name, parameter in model.named_parameters() if name in frozen_names):
                    raise RuntimeError("unexpected gradient on frozen parameter in " + stage)
                optimizer.step()
                counts[stage] += 1
                event = {"event": "update", "stage": stage, "step": step, "loss": reported_loss,
                         "learning_rate": optimizer.param_groups[0]["lr"],
                         "gradient_norm_before_clip": float(norm),
                         "components": reported_parts,
                         "microbatches": args.gradient_accumulation,
                         "elapsed_seconds": time.monotonic() - start}
                if args.batch_size and train.sampler is not None:
                    event["sampling_source_draw_counts"] = {
                        key: train.sampler.draw_counts[key] for key in train.sampler.sources
                    }
                append_json(run / "metrics.jsonl", event)
                if writer is not None:
                    log_scalars(writer, stage + '/train_update', {
                        'total': event['loss'], 'lr': event['learning_rate'],
                        'gradient_norm': event['gradient_norm_before_clip'], **event['components']}, step)
                if step == 1 or step % args.eval_every == 0 or step == steps:
                    if args.batch_size:
                        atomic_json(run / "sampling_receipt.json", train.sampling_receipt())
                    last = {"train": evaluate_split(train, with_flow=stage == "flow"),
                            "val": evaluate_split(val, with_flow=stage == "flow")}
                    event = {"event": "evaluation", "stage": stage, "step": step,
                             **last, "elapsed_seconds": time.monotonic() - start}
                    if writer is not None:
                        event['teacher_conditioned_losses'] = {
                            'train': diagnostic_losses(
                                forward_model, train, stage, weights,
                                max_rows=args.diagnostic_rows),
                            'val': diagnostic_losses(
                                forward_model, val, stage, weights,
                                max_rows=args.diagnostic_rows)}
                        log_scalars(writer, stage + '/diagnostic_loss', event['teacher_conditioned_losses'], step)
                        for split in ('train', 'val'):
                            log_scalars(writer, stage + '/' + split + '_autonomous', {
                                'modules': last[split]['free'],
                                'geometry': last[split]['free_geometry'],
                                'tolerance': last[split].get('tolerance', {})}, step)
                        writer.flush()
                    atomic_json(run / f"{stage}_eval_{step:05d}.json", event)
                    append_json(run / "metrics.jsonl", event)
                    gate = discrete_gate(last["train"]) if stage == "discrete" else configured_flow_gate(last["train"])
                    gate_streak = gate_streak + 1 if gate else 0
                    atomic_json(run / "status.json", {"status": "TRAINING", "stage": stage, "step": step,
                                "loss": reported_loss, "gate_pass": gate, "pid": os.getpid()})
                    def brief(value):
                        return {k: brief(v) if isinstance(v, dict) else v
                                for k, v in value.items() if k not in ("per_task", "predictions")}
                    print(json.dumps({"stage": stage, "step": step, "loss": reported_loss,
                                      "learning_rate": optimizer.param_groups[0]["lr"],
                                      "train": brief(last["train"]["free"]), "val": brief(last["val"]["free"]),
                                      "flow": brief(last["train"].get("gt_code_flow_diagnostic", {})),
                                      "gate": gate}, ensure_ascii=False), flush=True)
                    coverage_ready = (not args.batch_size or train.sampler is None or
                                      train.sampler.stage_coverage_complete)
                    if (not args.fixed_stage_budget and gate_streak >= 2
                            and step >= args.eval_every and coverage_ready):
                        break
            frozen_after = named_digest([(n, p) for n, p in model.named_parameters() if n in frozen_names])
            if frozen_after != frozen_before:
                raise RuntimeError("frozen parameter mutation in " + stage)
            atomic_json(run / (stage + "_freeze_receipt.json"), {"frozen_before": frozen_before,
                        "frozen_after": frozen_after, "unchanged": True, "first_step_gradient_norms": first_grad,
                        "frozen_gradients_absent_all_steps": True,
                        "gradient_audit_scope": "every_training_update_all_selected_parameter_tensors",
                        "gradient_observation_steps": gradient_observation_steps,
                        "nonzero_gradient_observed": observed_nonzero_gradients,
                        "trainable_tensor_changed": {name: trainable_before[name] != named_digest([(name, parameter)])
                                                     for name, parameter in selected}})
            checkpoint(stage + ".pt", stage, counts[stage])
            if args.batch_size:
                atomic_json(run / (stage + "_sampling_receipt.json"), train.sampling_receipt())
            completed[stage] = {"status": "COMPLETE", "steps": counts[stage],
                                "quality_gate": discrete_gate(last["train"]) if stage == "discrete" else configured_flow_gate(last["train"]),
                                "entry_discrete_gate_passed": bool(discrete_ready),
                                "consecutive_gate_passes": gate_streak,
                                "stable_quality_gate": gate_streak >= 2}
        has_flow = counts["flow"] > 0
        gates_passed = stage_gates_passed(completed, counts, forced_stage2=args.force_stage2)
        final = {"train": evaluate_split(train, with_flow=has_flow, save_predictions=True),
                 "val": evaluate_split(val, with_flow=has_flow, save_predictions=True)}
        quality_scope = (
            "training_fit_metrics_no_generalization_claim"
            if args.validation_source == "train"
            else "training_gate_and_separate_cache_validation_metrics_not_CAD_success"
        )
        final.update(stages=completed, update_counts=counts, elapsed_seconds=time.monotonic() - start,
                     schema=TRAINING_SCHEMA, decode_policy=DECODE_POLICY,
                     stage_gates_passed=gates_passed, diagnostic_run=bool(args.force_stage2),
                     quality_scope=quality_scope, validation_selection=validation_selection,
                     training_sampling=train.sampling_receipt() if args.batch_size else configuration["training_sampling"],
                     cad_execution="not_run_by_trainer")
        atomic_json(run / "final_metrics.json", final)
        checkpoint("final.pt", "flow" if has_flow else "discrete", sum(counts.values()))
        atomic_json(run / "status.json", {"status": "COMPLETE", "stages": completed,
                    "completion_scope": "trainer_finished_not_CAD_success",
                    "stage_gates_passed": gates_passed, "diagnostic_run": bool(args.force_stage2),
                    "update_counts": counts, "elapsed_seconds": time.monotonic() - start})
        print("RUN_COMPLETE=" + str(run), flush=True)
    except BaseException as error:
        atomic_json(run / "status.json", {"status": "FAILED", "error": repr(error), "pid": os.getpid()})
        raise
    finally:
        if writer is not None:
            writer.close()
        for lock in gpu_locks_held:
            lock.close()


if __name__ == "__main__":
    main()
