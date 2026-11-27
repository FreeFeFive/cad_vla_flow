"""R20 controlled perception/Skeleton training; no Profile training or CAD rollout.

The model sees observations only. Labels are consumed here, after forward.
Test evaluation is a separate invocation after the suite has fixed D/E's parent.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from cad_vla_flow.geals_search import topk_boundary_margin_loss

SCHEMA = "cad_vla_flow.face_selection_ablation_checkpoint.v1"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def append_record(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


@contextmanager
def fixed_rng(seed: int):
    previous = rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        restore_rng(previous)


def selection_key(metrics: dict) -> tuple:
    """Predeclared validation-only selection, higher is better."""
    return (float(metrics["pointer_top1"]), float(metrics["pointer_top8"]),
            float(metrics["pair_top1"]), -float(metrics["loss"]))


def compute_objective(output: dict, batch: dict, policy: dict) -> tuple:
    """Common CE + multi-positive BCE + Top-8 margin objective in all arms.

    Require complete two-slot supervision, not an implicit denominator that
    changes across variants. Invalid output slots are never BCE targets.
    """
    op, pointer = output["operation_logits"].float(), output["pointer_logits"].float()
    slots = batch["skeleton_slots"].long()
    valid = batch["skeleton_slot_valid"].bool()
    candidates = batch["pointer_mask"].bool()
    op_mask = batch["operation_executable_mask"].bool()
    positive = batch["pointer_positive_mask"].bool()
    n, e = pointer.shape
    if slots.shape != (n, 2) or valid.shape != slots.shape or not valid.all():
        raise ValueError("R20 requires valid operation and pointer labels in every row")
    if candidates.shape != pointer.shape or positive.shape != pointer.shape:
        raise ValueError("Pointer masks do not match logits")
    if op_mask.shape != op.shape or not op_mask.any(-1).all():
        raise ValueError("Invalid operation candidate mask")
    if not candidates.any(-1).all() or not positive.any(-1).all():
        raise ValueError("Each sample needs at least one legal positive support")
    if (positive & ~candidates).any():
        raise ValueError("A positive support is masked out")
    rows = torch.arange(n, device=pointer.device)
    if not op_mask[rows, slots[:, 0]].all() or not positive[rows, slots[:, 1]].all():
        raise ValueError("Recorded Skeleton is outside the admissible positive set")
    if not torch.isfinite(op[op_mask]).all() or not torch.isfinite(pointer[candidates]).all():
        raise FloatingPointError("Nonfinite legal logits")
    op = op.masked_fill(~op_mask, -torch.inf)
    pointer = pointer.masked_fill(~candidates, -torch.inf)
    op_loss = F.cross_entropy(op, slots[:, 0])
    safe_pointer = pointer.masked_fill(~candidates, 0.0)
    per_candidate = F.binary_cross_entropy_with_logits(
        safe_pointer, positive.float(), reduction="none")
    pointer_loss = ((per_candidate * candidates).sum(-1) / candidates.sum(-1)).mean()
    op_positive = F.one_hot(slots[:, 0], op.shape[-1]).bool()
    pair_scores = (op[:, :, None] + pointer[:, None, :]).flatten(1)
    pair_positive = (op_positive[:, :, None] & positive[:, None, :]).flatten(1)
    active = torch.ones(n, dtype=torch.bool, device=pointer.device)
    margin = float(policy.get("topk_margin", 0.05))
    ptr_margin = topk_boundary_margin_loss(pointer, positive, k=8, margin=margin,
                                           active_mask=active)
    pair_margin = topk_boundary_margin_loss(pair_scores, pair_positive, k=8,
                                            margin=margin, active_mask=active)
    loss = (float(policy.get("operation_weight", 1.0)) * op_loss
            + float(policy.get("pointer_weight", 1.5)) * pointer_loss
            + float(policy.get("pointer_topk_weight", 0.15)) * ptr_margin
            + float(policy.get("pair_topk_weight", 0.2)) * pair_margin)
    # E alone trains its change estimate against weak OBSERVATION-derived
    # distance/normal evidence. Never feed a GT action or next-state mask.
    change_aux = output.get("change_aux_loss")
    if change_aux is not None:
        loss = loss + float(policy.get("change_aux_weight", 0.05)) * change_aux

    def hits(scores, targets, k):
        index = scores.topk(min(k, scores.shape[-1]), dim=-1).indices
        return targets.gather(1, index).any(-1)

    metrics = {"operation_top1": hits(op, op_positive, 1),
               "pointer_top1": hits(pointer, positive, 1),
               "pointer_top8": hits(pointer, positive, 8),
               "pair_top1": hits(pair_scores, pair_positive, 1),
               "pair_top8": hits(pair_scores, pair_positive, 8),
               "pointer_recorded_index_top1": pointer.argmax(-1).eq(slots[:, 1])}
    parts = {"loss": float(loss.detach()), "loss_operation": float(op_loss.detach()),
             "loss_pointer": float(pointer_loss.detach()),
             "loss_pointer_top8": float(ptr_margin.detach()),
             "loss_pair_top8": float(pair_margin.detach())}
    if change_aux is not None:
        parts["loss_change_aux"] = float(change_aux.detach())
    return loss, metrics, parts


def move_observations(raw: dict, device: torch.device) -> dict:
    # Metadata remains on CPU; a forward implementation must not consume GT.
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in raw.items()}


@torch.no_grad()
def evaluate(model, loader, device, policy, *, output_path: Path | None = None) -> dict:
    model.eval()
    count = 0
    correct: dict[str, int] = {}
    sums: dict[str, float] = {}
    records = []
    dtype = torch.bfloat16 if policy["precision"] == "bf16" else torch.float32
    enabled = device.type == "cuda" and policy["precision"] != "fp32"
    with fixed_rng(int(policy["seed"]) + 100003):
        for raw in loader:
            batch = move_observations(raw, device)
            with torch.autocast(device.type, dtype=dtype, enabled=enabled):
                output = model(batch)
                _, metrics, parts = compute_objective(output, batch, policy)
            n = batch["skeleton_slots"].shape[0]
            count += n
            for key, hit in metrics.items():
                correct[key] = correct.get(key, 0) + int(hit.sum())
            for key, value in parts.items():
                sums[key] = sums.get(key, 0.0) + value * n
            if output_path is not None:
                logits = output["pointer_logits"].float()
                for row in range(n):
                    legal = torch.nonzero(batch["pointer_mask"][row], as_tuple=False).flatten()
                    ordered = legal[logits[row, legal].argsort(descending=True)[:8]].tolist()
                    entities = raw.get("entities")
                    records.append({
                        "sample_id": str(raw.get("sample_id", [""] * n)[row]),
                        "operation_pred": int(output["operation_logits"][row].argmax()),
                        "operation_gt": int(batch["skeleton_slots"][row, 0]),
                        "pointer_gt": int(batch["skeleton_slots"][row, 1]),
                        "pointer_positive_slots": torch.nonzero(
                            batch["pointer_positive_mask"][row], as_tuple=False).flatten().tolist(),
                        "legal_pointer_count": len(legal),
                        "pointer_top8": [
                            {"slot": i, "score": float(logits[row, i]),
                             "entity": entities[row][i] if entities is not None else None}
                            for i in ordered],
                        "hits": {key: bool(value[row]) for key, value in metrics.items()},
                    })
    if count <= 0:
        raise ValueError("Evaluation split produced zero rows")
    if output_path is not None:
        # Commit a complete evaluation atomically, never a misleading partial file.
        temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temporary, output_path)
    return {"rows": count, **{k: v / count for k, v in correct.items()},
            **{k: v / count for k, v in sums.items()}, "correct_counts": correct}


def normalise_policy(config: dict) -> dict:
    p = dict(config.get("face_selection_ablation") or {})
    defaults = {"steps": 400, "batch_size": 4, "eval_every_steps": 50,
                "precision": "bf16", "num_workers": 0, "seed": 20260909,
                "learning_rate": 2e-4, "weight_decay": 0.05,
                "max_train_rows": 128, "max_val_rows": 32, "max_test_rows": 32,
                "warmup_steps": 20, "max_grad_norm": 1.0, "change_aux_weight": 0.05}
    for key, value in defaults.items():
        p.setdefault(key, value)
    for key in ("steps", "batch_size", "eval_every_steps"):
        if int(p[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("num_workers", "max_train_rows", "max_val_rows", "max_test_rows", "warmup_steps"):
        if int(p[key]) < 0:
            raise ValueError(f"{key} must be nonnegative")
    if p["precision"] not in {"bf16", "fp32"}:
        raise ValueError("R20 supports bf16 or fp32; fp16 loss-scale skipped-step fairness is not implemented")
    if float(p["learning_rate"]) <= 0 or float(p["max_grad_norm"]) <= 0:
        raise ValueError("learning_rate and max_grad_norm must be positive")
    for key in ("learning_rate", "weight_decay", "max_grad_norm", "change_aux_weight"):
        if not math.isfinite(float(p[key])) or float(p[key]) < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    return p


def audited_admission(data: dict, paths: dict, policy: dict) -> dict:
    """Audit once per suite; reuse only while bindings AND asset stats agree.

    The expensive legacy audit hashes every admitted pass/report/asset. Later
    arms rehash the manifest/contract bindings and check file size/mtime/inode
    for manifest-referenced assets. The suite assumes an immutable dataset;
    changed inputs fail closed, they are not silently re-admitted mid-suite.
    """
    from cad_vla_flow.canonical_dataset import validate_admission_contract, _PATH_KEYS
    admission_path = Path(data["canonical_dataset_admission"]).resolve()
    admission_json = json.loads(admission_path.read_text(encoding="utf-8"))
    binding_paths = [admission_path, *paths.values()] + [Path(admission_json[key]).resolve()
        for key in ("canonical_dataset_contract_path", "roundtrip_aggregate_path", "canonical_job_index_path")]
    pointer_index_path = Path(data["pointercad_brep_index"]).resolve()
    binding_paths.append(pointer_index_path)
    bindings = {str(p): file_sha256(p) for p in binding_paths}
    assets: set[str] = set()
    pointer_index = json.loads(pointer_index_path.read_text(encoding="utf-8"))
    for entry in pointer_index.get("entries", {}).values():
        if isinstance(entry, dict) and entry.get("path"):
            path = Path(entry["path"])
            assets.add(str((pointer_index_path.parent / path).resolve()))

    def collect(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in (_PATH_KEYS | {"canonical_job_pass_path", "roundtrip_report_path"}) and isinstance(child, str) and child:
                    assets.add(str(Path(child).resolve()))
                else:
                    collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    for path in paths.values():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    collect(json.loads(line))
    signatures = []
    for name in sorted(assets):
        try:
            stat = Path(name).stat()
            signatures.append((name, stat.st_size, stat.st_mtime_ns, stat.st_ino))
        except FileNotFoundError:
            # Some signed provenance may refer to an unused original asset.
            # Let the FULL admission audit decide what is required. A formerly
            # present file disappearing still changes this cache fingerprint.
            signatures.append((name, None, None, None))
    asset_fingerprint = hashlib.sha256(json.dumps(signatures).encode()).hexdigest()
    receipt_name = policy.get("admission_receipt")
    receipt_path = Path(receipt_name) if receipt_name else None
    if receipt_path is not None and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt.get("schema") != "cad_vla_flow.r20_admission_receipt.v1"
                or receipt.get("bindings") != bindings
                or receipt.get("asset_stat_sha256") != asset_fingerprint):
            raise ValueError("Immutable suite dataset changed; use a new run after auditing the change")
        print("[preflight] reusing suite's full admission audit; bindings and asset stats unchanged", flush=True)
        return receipt["admission"]
    print("[preflight] full admission audit (first arm only; may take several minutes)", flush=True)
    audited = validate_admission_contract(admission_path, paths["train"], paths["val"], paths["test"])
    if receipt_path is not None:
        atomic_json(receipt_path, {"schema": "cad_vla_flow.r20_admission_receipt.v1",
            "bindings": bindings, "asset_stat_sha256": asset_fingerprint,
            "asset_paths_checked": len(signatures), "admission": audited,
            "audit_time_unix": time.time(), "dataset_assumption": "immutable_during_suite"})
    return audited


def prepare_data(config: dict, policy: dict, *, evaluation_split: str | None):
    # Import server-only dependencies only when real data execution starts.
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    from cad_vla_flow import train as legacy
    from cad_vla_flow.dataset import flow_matching_collate
    from cad_vla_flow.profile_fsq_training import authoritative_dataset_rows
    from cad_vla_flow.action_contract import ActionSpace
    from cad_vla_flow.parameter_contract import Direction

    data = copy.deepcopy(config["data"])
    if int(data.get("num_points", 0)) != 512:
        raise ValueError("A-E comparison requires num_points=512")
    print("[preflight] verifying canonical admission and split manifests", flush=True)
    paths = {s: Path(data[f"{s}_manifest"]).resolve() for s in ("train", "val", "test")}
    admission = audited_admission(data, paths, policy)
    vocab_path = Path(config["paths"]["vocab"]).resolve()
    pointer_index = Path(data["pointercad_brep_index"]).resolve()
    contract = {"admission_sha256": admission["admission_file_sha256"],
                "manifest_sha256": {s: file_sha256(p) for s, p in paths.items()},
                "vocab_sha256": file_sha256(vocab_path),
                "pointercad_brep_index_sha256": file_sha256(pointer_index)}
    sonata = config["model"].get("sonata") or {}
    if sonata.get("backend") != "sonata":
        raise ValueError("Real A-E runs require the official Sonata backend, not a tiny substitute")
    sonata_path = Path(sonata["model_path"]).resolve()
    if sonata_path.is_dir():
        sonata_path = sonata_path / sonata.get("checkpoint_name", "sonata.pth")
    print("[preflight] fingerprinting frozen Sonata weights", flush=True)
    contract["sonata_checkpoint_sha256"] = file_sha256(sonata_path)
    contract["external_source_sha256"] = {
        name: file_sha256(Path(sys.modules[name].__file__))
        for name in ("cad_foundation.vla.sonata_encoder",
                     "cad_foundation.vla.point_delta_dataset",
                     "cad_foundation.training.train_cad_vla")}
    vocab = FusionPointDeltaVocabulary.load(vocab_path)
    fsq = legacy._ordered_magnitude_fsq(config["model"])
    parameter = legacy._parameter_execution_contract(config["model"], vocab, fsq)
    space = ActionSpace(operation_count=len(vocab.operations),
                        max_entities=int(data["max_entities"]),
                        extent_count=len(vocab.extent_types), direction_count=len(Direction),
                        parameter_codebook_size=fsq.bin_count)
    datasets = {}
    splits = (evaluation_split,) if evaluation_split is not None else ("train", "val")
    for split in splits:
        print(f"[preflight] loading {split} dataset", flush=True)
        scoped = copy.deepcopy(data)
        scoped["seed"] = int(policy["seed"])
        scoped["max_train_rows"] = int(policy["max_train_rows"])
        scoped["max_val_rows"] = int(policy[f"max_{split}_rows"])
        dataset = legacy._dataset(paths[split], vocab, scoped, fsq, parameter,
                                  training=split == "train")
        if not len(dataset):
            raise ValueError(f"Empty {split} dataset")
        datasets[split] = dataset
        selected_rows = authoritative_dataset_rows(dataset)
        contract[f"{split}_selected_ids_sha256"] = hashlib.sha256(
            json.dumps(selected_rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        contract[f"{split}_source_counts"] = dict(Counter(
            str(row.get("source_dataset", row.get("dataset_source", "unknown")))
            for row in selected_rows))
        print(f"[preflight] {split}: {len(dataset)} rows", flush=True)
    return datasets, space, contract, flow_matching_collate


def assert_contract(expected: dict, actual: dict) -> None:
    for key in ("admission_sha256", "manifest_sha256", "vocab_sha256",
                "pointercad_brep_index_sha256", "sonata_checkpoint_sha256", "external_source_sha256"):
        if expected.get(key) != actual.get(key):
            raise ValueError(f"Dataset/checkpoint mismatch: {key}")
    for key in expected.keys() & actual.keys():
        if key.endswith("selected_ids_sha256") and expected[key] != actual[key]:
            raise ValueError(f"Dataset subset changed: {key}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", choices=list("ABCDE"), required=True)
    parser.add_argument("--dense-parent", choices=["B", "C"], default="B")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    return parser.parse_args()


def run(args) -> None:
    from cad_vla_flow.face_selection_ablation import FaceSelectionAblationModel
    from cad_vla_flow.profile_fsq_training import (authoritative_dataset_rows,
                                                  source_balanced_weights)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    config_hash = file_sha256(args.config)
    policy = normalise_policy(config)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.evaluate_only and (args.checkpoint is None or args.resume is not None):
        raise ValueError("Evaluation requires --checkpoint and cannot use --resume")
    if args.resume is not None:
        if args.resume.resolve() != run_dir / "last.pt" or not (run_dir / "best.pt").is_file():
            raise ValueError("Resume requires this run's last.pt and its paired best.pt; cross-run resume is forbidden")
    atomic_json(run_dir / "progress.json", {"phase": "preflight", "variant": args.variant,
                                           "steps": int(policy["steps"])})
    if not args.evaluate_only and args.resume is None:
        if any((run_dir / name).exists() for name in ("metrics.jsonl", "last.pt", "best.pt", "result.json")):
            raise FileExistsError("Existing training artifacts: use exact --resume last.pt or a NEW run directory")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no automatic CPU fallback")
    if device.type == "cuda" and policy["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bf16; explicitly select PRECISION=fp32")
    torch.set_num_threads(int(policy.get("torch_threads", 4)))
    seed = int(policy["seed"])
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    datasets, space, contract, collate = prepare_data(
        config, policy, evaluation_split=args.split if args.evaluate_only else None)
    model_config = copy.deepcopy(config["model"])
    model_config["ablation_init_seed"] = seed
    print(f"[model] constructing variant={args.variant} dense_parent={args.dense_parent}", flush=True)
    model = FaceSelectionAblationModel(model_config, space, args.variant,
                                       dense_parent=args.dense_parent).to(device)
    model.prepare_for_execution(device)
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not named or any("backbone" in name for name, _ in named):
        raise ValueError("Trainability contract violated: Sonata must remain frozen")
    trainable = [p for _, p in named]
    parameter_count = sum(p.numel() for p in trainable)
    print(f"[model] trainable_parameters={parameter_count}", flush=True)

    def loader(split):
        return DataLoader(datasets[split], batch_size=int(policy["batch_size"]), shuffle=False,
                          num_workers=int(policy["num_workers"]), collate_fn=collate,
                          pin_memory=device.type == "cuda", drop_last=False,
                          generator=torch.Generator().manual_seed(seed + 700001))

    def load_payload(path):
        payload = torch.load(path.resolve(), map_location="cpu", weights_only=False)
        if payload.get("schema") != SCHEMA or payload.get("config_sha256") != config_hash:
            raise ValueError("Checkpoint schema/config mismatch")
        if (payload.get("variant"), payload.get("dense_parent")) != (args.variant, args.dense_parent):
            raise ValueError("Checkpoint variant/parent mismatch")
        assert_contract(payload["dataset_contract"], contract)
        target = model.state_dict()
        selected = payload["model"]
        if set(selected) != {k for k in target if "backbone" not in k}:
            raise ValueError("Checkpoint parameter whitelist mismatch")
        for name, value in selected.items():
            if target[name].shape != value.shape:
                raise ValueError(f"Checkpoint tensor shape mismatch: {name}")
        model.load_state_dict(selected, strict=False)
        return payload

    if args.evaluate_only:
        payload = load_payload(args.checkpoint)
        metrics = evaluate(model, loader(args.split), device, policy,
                           output_path=run_dir / f"{args.split}_predictions.jsonl")
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        if result["config_sha256"] != config_hash or not result.get("technical_completion"):
            raise ValueError("Cannot attach evaluation to an incomplete/mismatched run")
        result["test" if args.split == "test" else "validation"] = metrics
        result[f"{args.split}_rows"] = metrics["rows"]
        result["evaluated_checkpoint_sha256"] = file_sha256(args.checkpoint)
        result["evaluation_step"] = int(payload["step"])
        result[f"{args.split}_dataset_contract"] = contract
        atomic_json(run_dir / "result.json", result)
        print(json.dumps({"phase": "evaluation_complete", "split": args.split,
                          "metrics": metrics}, ensure_ascii=False), flush=True)
        return

    groups = []
    for temperature in (False, True):
        params = [p for name, p in named if name.endswith("pointer_logit_scale") == temperature]
        if params:
            groups.append({"params": params, "lr_multiplier": 0.1 if temperature else 1.0,
                           "weight_decay": 0.0 if temperature else float(policy["weight_decay"])})
    optimizer = torch.optim.AdamW(groups, lr=float(policy["learning_rate"]))
    dtype = torch.bfloat16 if policy["precision"] == "bf16" else torch.float32
    autocast_enabled = device.type == "cuda" and policy["precision"] != "fp32"
    train_dataset = datasets["train"]
    if len(train_dataset) < int(policy["batch_size"]):
        raise ValueError("Train rows must be at least batch_size (drop_last policy)")
    weights, source_balance = source_balanced_weights(
        authoritative_dataset_rows(train_dataset), power=0.75, maximum_weight=8.0)
    batches_per_epoch = len(train_dataset) // int(policy["batch_size"])
    max_steps = int(policy["steps"])
    step = 0
    best_step = None
    best_metrics = None
    pending_rng = None
    if args.resume is not None:
        restored = load_payload(args.resume)
        if restored.get("best_checkpoint_sha256") != file_sha256(run_dir / "best.pt"):
            raise ValueError("last.pt/best.pt snapshot pair differs (possibly interrupted while saving); preserve this run and inspect before resuming")
        optimizer.load_state_dict(restored["optimizer"])
        step = int(restored["step"])
        best_step, best_metrics = restored["best_step"], restored["best_validation"]
        pending_rng = restored["rng_state"]
        if not 0 <= step <= max_steps:
            raise ValueError("Resume step outside configured budget")

    def training_loader(epoch):
        train_dataset.set_epoch(epoch)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_dataset), replacement=True,
            generator=torch.Generator().manual_seed(seed + epoch * 1000003))
        return DataLoader(train_dataset, batch_size=int(policy["batch_size"]), sampler=sampler,
            num_workers=int(policy["num_workers"]), collate_fn=collate, drop_last=True,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(seed + epoch * 1000003 + 19))

    epoch, offset = divmod(step, batches_per_epoch)
    iterator = iter(training_loader(epoch))
    for _ in range(offset):
        next(iterator)
    if pending_rng is not None:
        restore_rng(pending_rng)
    validation_loader = loader("val")
    start = time.monotonic()
    start_step = step
    diagnostics = {}

    def checkpoint():
        return {"schema": SCHEMA, "variant": args.variant, "dense_parent": args.dense_parent,
                "config_sha256": config_hash, "config": config, "model_config": model_config,
                "action_space": space.__dict__, "step": step,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()
                          if "backbone" not in k},
                "optimizer": optimizer.state_dict(), "scaler": {},
                "dataset_contract": contract, "best_step": best_step,
                "best_validation": best_metrics, "rng_state": rng_state(),
                "best_checkpoint_sha256": file_sha256(run_dir / "best.pt")
                    if (run_dir / "best.pt").is_file() else None,
                "source_balance": source_balance, "trainable_names": [n for n, _ in named]}

    while step < max_steps:
        try:
            raw = next(iterator)
        except StopIteration:
            epoch += 1
            iterator = iter(training_loader(epoch))
            raw = next(iterator)
        step += 1
        warmup = min(int(policy["warmup_steps"]), max_steps)
        if warmup and step <= warmup:
            scale = step / warmup
        else:
            scale = 0.5 * (1 + math.cos(math.pi * (step - warmup - 1) / max(max_steps - warmup, 1)))
        for group in optimizer.param_groups:
            group["lr"] = float(policy["learning_rate"]) * scale * group["lr_multiplier"]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch = move_observations(raw, device)
        with torch.autocast(device.type, dtype=dtype, enabled=autocast_enabled):
            output = model(batch)
            loss, metrics, parts = compute_objective(output, batch, policy)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, float(policy["max_grad_norm"]),
                                             error_if_nonfinite=True)
        optimizer.step()
        diagnostics = output.get("diagnostics", diagnostics)
        record = {"phase": "train", "variant": args.variant, "step": step, "steps": max_steps,
                  "epoch": epoch, "elapsed_seconds": time.monotonic() - start,
                  "resumed_from_step": start_step, "gradient_norm": float(norm),
                  "lr": optimizer.param_groups[0]["lr"], **parts,
                  **{k: float(v.float().mean()) for k, v in metrics.items()}}
        append_record(run_dir / "metrics.jsonl", record)
        atomic_json(run_dir / "progress.json", record)
        if step == start_step + 1 or step % 10 == 0:
            print(json.dumps(record), flush=True)
        if step == 1 or step % int(policy["eval_every_steps"]) == 0 or step == max_steps:
            validation = evaluate(model, validation_loader, device, policy)
            improved = best_metrics is None or selection_key(validation) > selection_key(best_metrics)
            if improved:
                best_step, best_metrics = step, validation
            append_record(run_dir / "metrics.jsonl", {"phase": "val", "step": step,
                          "is_best": improved, **validation})
            if improved:
                atomic_checkpoint(run_dir / "best.pt", checkpoint())
            atomic_checkpoint(run_dir / "last.pt", checkpoint())
            print(json.dumps({"phase": "val", "step": step, "best_step": best_step,
                              **validation}), flush=True)
    if best_metrics is None or not (run_dir / "best.pt").is_file():
        raise RuntimeError("Training produced no validated checkpoint")
    load_payload(run_dir / "best.pt")
    verified = evaluate(model, validation_loader, device, policy,
                        output_path=run_dir / "val_predictions.jsonl")
    # Always report the actual saved best checkpoint, not the final minibatch.
    result = {"schema": "cad_vla_flow.face_selection_ablation_result.v1",
              "technical_completion": True, "scope": "perception_skeleton_only",
              "quality_completion": None, "variant": args.variant, "dense_parent": args.dense_parent,
              "config_sha256": config_hash, "best_step": best_step, "steps": step,
              "train_rows": len(train_dataset), "val_rows": len(datasets["val"]),
              "test_rows": None, "validation": verified, "test": None,
              "trainable_parameters": parameter_count, "dataset_contract": contract,
              "source_balance": source_balance, "diagnostics": diagnostics,
              "initialization": "common_seed_random_task_modules_frozen_pretrained_sonata",
              "weights_inherited_from_dense_parent": False,
              "selection_rule": "validation pointer_top1, pointer_top8, pair_top1, negative_loss",
              "elapsed_seconds_this_invocation": time.monotonic() - start}
    atomic_json(run_dir / "result.json", result)
    atomic_json(run_dir / "progress.json", {"phase": "training_complete", "step": step,
                                           "steps": max_steps, "best_step": best_step})
    print(json.dumps({"phase": "training_complete", "variant": args.variant,
                      "best_step": best_step, "validation": verified}), flush=True)


def main():
    args = parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    # Lock works on the Linux server and the local macOS test host.
    import fcntl
    with (args.run_dir / ".trainer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as error:
            atomic_json(args.run_dir / "failure.json", {
                "technical_completion": False, "error": f"{type(error).__name__}: {error}",
                "variant": args.variant, "evaluate_only": args.evaluate_only})
            raise


if __name__ == "__main__":
    main()
