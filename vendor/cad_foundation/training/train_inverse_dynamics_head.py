"""Train a supervised MLP inverse-dynamics head for CAD actions."""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import math
import os
from datetime import datetime, timezone
import inspect
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
import yaml
from functools import partial
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
from tqdm import tqdm

try:
    from torch.distributed.fsdp import (
        CPUOffload,
        FullyShardedDataParallel,
        FullStateDictConfig,
        MixedPrecision,
        ShardingStrategy,
        StateDictType,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
except (ImportError, ModuleNotFoundError):
    CPUOffload = None
    FullyShardedDataParallel = None
    FullStateDictConfig = None
    MixedPrecision = None
    ShardingStrategy = None
    StateDictType = None
    transformer_auto_wrap_policy = None

try:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )
except (ImportError, ModuleNotFoundError):
    CheckpointImpl = None
    apply_activation_checkpointing = None
    checkpoint_wrapper = None

try:
    from torch.utils.tensorboard import SummaryWriter
except (ImportError, ModuleNotFoundError):
    SummaryWriter = None

from cad_foundation.data.inverse_dynamics_dataset import (
    COUNT_KEYS,
    COUNT_NUM_BINS,
    GEOMETRY_KEYS,
    METADATA_KEYS,
    PROFILE_BBOX_LOCAL_KEYS,
    PROFILE_CURVE_PARAM_LOCAL_KEYS,
    PROFILE_CURVE_OUTER_LABELS,
    PROFILE_CURVE_PARAM_KEYS,
    PROFILE_CURVE_SLOTS,
    SKETCH_BASIS_KEYS,
    PROFILE_CURVE_TYPE_LABELS,
    THETA_KEYS,
    Fusion360InverseDynamicsDataset,
    inverse_dynamics_collate,
)
from cad_foundation.data.trajectory_dataset import local_data_path_candidates
from cad_foundation.models.inverse_dynamics_head import InverseDynamicsMLP
from cad_foundation.models.brep_encoder import BRepSetEncoder
from cad_foundation.models.prior_mapper import PriorConditionedMapper, SketchBasisConstraintLoss
from cad_foundation.models.process_prior_mapper import ProcessPriorMapper, QueryDecoderBlock
from cad_foundation.models.process_prior_mapper_dtype_moe import ProcessPriorMapperDTypeMoE
from cad_foundation.models.process_prior_mapper_moe import ContextSoftMoE, ProcessPriorMapperMoE
from cad_foundation.models.typed_tokenizers import ContinuousGeometryTokenizer, DiscreteActionTokenizer, TopologyTokenizer
from cad_foundation.models.typed_fsq_geometry import masked_fsq_cross_entropy
from cad_foundation.training.collapse_monitor import CollapseMonitor
from cad_foundation.training.numerics import (
    distributed_any,
    gradient_coverage_by_patterns,
    inspect_local_gradients,
    inspect_tensor,
    inspect_tensor_tree,
    safe_optimizer_step,
    write_failure_report,
)


CLASS_KEYS = [
    "action_type",
    "operation",
    "extent_type",
    "start_extent_type",
    "extent_one_type",
    "extent_two_type",
]
NULL_LABEL = "<none>"
UNKNOWN_LABEL = "<unknown>"
MODEL_MODES = {
    "mlp",
    "prior_mapper",
    "process_prior_mapper",
    "process_prior_mapper_moe",
    "process_prior_mapper_dtype_moe",
    "process_prior_mapper_typed_tokenized",
    "process_prior_mapper_typed_tokenized_v2",
    "process_prior_mapper_action_expert_grammar_v3",
    "process_prior_mapper_feature_step_codebook_v4",
    "process_prior_mapper_feature_step_typed_fsq_v6",
}


def add_active_weighted_loss(
    total: torch.Tensor,
    term: torch.Tensor,
    weight: float,
    *,
    name: str,
) -> torch.Tensor:
    """Add a loss only when it is active in the current training stage.

    Multiplying an inactive loss by zero does not remove its autograd graph.
    Undefined local derivatives such as ``0 * d(atan2(0, 0))`` can therefore
    produce NaN gradients.  This helper makes zero weight mean graph-level
    isolation, which is required by the staged V5 training contract.
    """

    scalar_weight = float(weight)
    if not math.isfinite(scalar_weight):
        raise FloatingPointError(f"Non-finite loss weight for {name}: {scalar_weight}")
    if scalar_weight == 0.0:
        return total
    if not isinstance(term, torch.Tensor) or term.numel() != 1:
        raise ValueError(f"Loss term {name!r} must be a scalar tensor")
    return total + scalar_weight * term


def sum_active_weighted_losses(
    terms: Sequence[tuple[str, float, torch.Tensor]],
    *,
    device: torch.device,
) -> torch.Tensor:
    total = torch.zeros((), dtype=torch.float32, device=device)
    for name, weight, term in terms:
        total = add_active_weighted_loss(total, term, weight, name=name)
    return total


def distributed_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def setup_distributed(device_arg: str) -> dict[str, Any]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if distributed:
        use_cuda = torch.cuda.is_available() and str(device_arg or "cuda").startswith("cuda")
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend=backend)
    else:
        device = torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))

    return {
        "distributed": distributed,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "is_main": rank == 0,
        "device": device,
    }


def cleanup_distributed() -> None:
    if distributed_is_initialized():
        dist.destroy_process_group()


def _fsdp_sharding_strategy(name: str) -> Any:
    if ShardingStrategy is None:
        raise RuntimeError("torch.distributed.fsdp is unavailable in this PyTorch build.")
    normalized = str(name or "full_shard").lower()
    if normalized in {"full_shard", "full"}:
        return ShardingStrategy.FULL_SHARD
    if normalized in {"shard_grad_op", "grad_op"}:
        return ShardingStrategy.SHARD_GRAD_OP
    if normalized in {"no_shard", "none"}:
        return ShardingStrategy.NO_SHARD
    if normalized in {"hybrid_shard", "hybrid"} and hasattr(ShardingStrategy, "HYBRID_SHARD"):
        return ShardingStrategy.HYBRID_SHARD
    raise ValueError(f"Unknown FSDP sharding_strategy={name!r}")


def is_fsdp_model(model: torch.nn.Module) -> bool:
    return FullyShardedDataParallel is not None and isinstance(model, FullyShardedDataParallel)


def wrap_model_for_distributed(
    model: torch.nn.Module,
    *,
    distributed: bool,
    device: torch.device,
    local_rank: int,
    distributed_cfg: dict[str, Any],
) -> torch.nn.Module:
    if not distributed:
        return model
    strategy = str(distributed_cfg.get("strategy", "ddp")).lower()
    if strategy == "fsdp":
        if FullyShardedDataParallel is None or MixedPrecision is None or CPUOffload is None:
            raise RuntimeError("FSDP was requested, but torch.distributed.fsdp is not available.")
        precision = str(distributed_cfg.get("mixed_precision", "bf16")).lower()
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16 if precision == "fp16" else torch.float32
        mixed_precision = MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype)
        wrap_classes = {
            QueryDecoderBlock,
            ContextSoftMoE,
            BRepSetEncoder,
            DiscreteActionTokenizer,
            TopologyTokenizer,
        }
        if bool(distributed_cfg.get("activation_checkpointing", False)):
            if apply_activation_checkpointing is None or checkpoint_wrapper is None or CheckpointImpl is None:
                raise RuntimeError("activation_checkpointing was requested, but checkpoint_wrapper is unavailable.")
            non_reentrant_wrapper = partial(
                checkpoint_wrapper,
                checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            )
            apply_activation_checkpointing(
                model,
                checkpoint_wrapper_fn=non_reentrant_wrapper,
                check_fn=lambda module: isinstance(module, tuple(wrap_classes)),
            )
        auto_wrap_policy = (
            partial(transformer_auto_wrap_policy, transformer_layer_cls=wrap_classes)
            if transformer_auto_wrap_policy is not None
            else None
        )
        return FullyShardedDataParallel(
            model,
            auto_wrap_policy=auto_wrap_policy,
            sharding_strategy=_fsdp_sharding_strategy(str(distributed_cfg.get("sharding_strategy", "full_shard"))),
            mixed_precision=mixed_precision,
            cpu_offload=CPUOffload(offload_params=bool(distributed_cfg.get("cpu_offload", False))),
            device_id=device if device.type == "cuda" else None,
            use_orig_params=True,
        )
    return DistributedDataParallel(
        model,
        device_ids=[local_rank] if device.type == "cuda" else None,
        output_device=local_rank if device.type == "cuda" else None,
        find_unused_parameters=bool(distributed_cfg.get("find_unused_parameters", False)),
    )


def model_for_checkpoint(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, DistributedDataParallel):
        return model.module
    if is_fsdp_model(model):
        return model.module
    return model


def state_dict_for_checkpoint(model: torch.nn.Module) -> dict[str, torch.Tensor] | None:
    if is_fsdp_model(model):
        if FullStateDictConfig is None or StateDictType is None:
            raise RuntimeError("FSDP full state dict APIs are unavailable.")
        rank = dist.get_rank() if distributed_is_initialized() else 0
        config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FullyShardedDataParallel.state_dict_type(model, StateDictType.FULL_STATE_DICT, config):
            state_dict = model.state_dict()
        return state_dict if rank == 0 else None
    return model_for_checkpoint(model).state_dict()


def tensorboard_gpu_memory_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))


def grad_norm_l2(parameters: Any) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        norm = parameter.grad.detach().float().norm(2).item()
        total += norm * norm
    return math.sqrt(total)


def reduce_metric_dict(metrics: dict[str, float], device: torch.device) -> dict[str, float]:
    if not distributed_is_initialized() or not metrics:
        return metrics
    keys = sorted(metrics)
    values = torch.tensor([float(metrics[key]) for key in keys], dtype=torch.float64, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= dist.get_world_size()
    return {key: float(value) for key, value in zip(keys, values.detach().cpu().tolist(), strict=True)}


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    parent = config.pop("extends", None)
    if parent:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        config = _deep_update(load_config(parent_path.resolve()), config)
    return config


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def resolve_path(path_value: str | Path, config_path: Path, must_exist: bool = False) -> Path:
    expanded = os.path.expanduser(os.path.expandvars(str(path_value)))
    path = Path(expanded)
    if path.is_absolute() and not os.environ.get("CAD_FOUNDATION_LOCAL_DATA_ROOT"):
        return path
    local_candidates = local_data_path_candidates(expanded, config_path.parent.parent)
    for candidate in local_candidates:
        if candidate.exists():
            return candidate
    if path.is_absolute():
        if path.exists():
            return path
        if must_exist:
            checked = ", ".join(str(candidate) for candidate in local_candidates)
            raise FileNotFoundError(f"Could not resolve {path_value}. Checked: {checked or path}")
        return path

    candidates = [
        Path.cwd() / path,
        config_path.parent.parent / path,
        config_path.parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if must_exist:
        checked = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(f"Could not resolve {path_value}. Checked: {checked}")
    return candidates[0]


def normalize_label(value: Any) -> str:
    if value is None:
        return NULL_LABEL
    return str(value)


def build_vocab(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for key in CLASS_KEYS:
            labels[key].add(normalize_label(row.get(key)))

    vocab: dict[str, dict[str, int]] = {}
    for key in CLASS_KEYS:
        values = sorted(labels[key])
        if UNKNOWN_LABEL not in values:
            values.append(UNKNOWN_LABEL)
        vocab[key] = {label: idx for idx, label in enumerate(values)}
    return vocab


def apply_singleton_head_policy(
    rows: list[dict[str, Any]],
    loss_cfg: dict[str, Any],
) -> dict[str, list[str]]:
    """Disable classification objectives that have fewer than two train labels."""

    policy = str(loss_cfg.get("singleton_head_policy", "auto_disable")).lower()
    disabled: dict[str, list[str]] = {}
    for key in CLASS_KEYS:
        labels = sorted({normalize_label(row.get(key)) for row in rows})
        if len(labels) >= 2:
            continue
        disabled[key] = labels
        if policy == "error":
            raise ValueError(f"Classification head {key!r} has only one training label: {labels}")
        if policy in {"auto_disable", "disable", "warn"}:
            loss_cfg.setdefault("heads", {})[key] = 0.0
            loss_cfg.setdefault("typed_discrete_heads", {})[key] = 0.0
    loss_cfg["_singleton_heads_disabled"] = sorted(disabled)
    return disabled


def build_curve_vocab(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    type_labels = set(PROFILE_CURVE_TYPE_LABELS)
    outer_labels = set(PROFILE_CURVE_OUTER_LABELS)
    for row in rows:
        type_labels.update(str(value) for value in (row.get("profile_curve_types") or []))
        outer_labels.update(str(value) for value in (row.get("profile_curve_outer") or []))
    return {
        "type": {label: idx for idx, label in enumerate(sorted(type_labels))},
        "outer": {label: idx for idx, label in enumerate(sorted(outer_labels))},
    }


def apply_feature_grammar_curve_indices(model_cfg: dict[str, Any], curve_type_vocab: dict[str, int]) -> None:
    """Resolve grammar curve type ids from the checkpoint/training curve vocab."""

    feature_cfg = model_cfg.get("feature_step_grammar")
    if not isinstance(feature_cfg, dict) or not bool(feature_cfg.get("enabled", False)):
        return
    type_indices = dict(feature_cfg.get("curve_type_indices") or {})
    for key, label in (
        ("arc", "Arc3D"),
        ("circle", "Circle3D"),
        ("ellipse", "Ellipse3D"),
        ("line", "Line3D"),
    ):
        value = curve_type_vocab.get(label)
        if value is not None:
            type_indices[key] = int(value)
    feature_cfg["curve_type_indices"] = type_indices
    fsq_cfg = model_cfg.get("typed_fsq_geometry")
    if isinstance(fsq_cfg, dict) and bool(fsq_cfg.get("enabled", False)):
        fsq_cfg["curve_type_indices"] = dict(type_indices)
        fsq_cfg["type_vocab_size"] = len(curve_type_vocab)


def _finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def compute_theta_stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    values_by_key: dict[str, list[float]] = {key: [] for key in THETA_KEYS}
    for row in rows:
        theta = row.get("theta") or {}
        theta_mask = row.get("theta_mask") or {}
        for key in THETA_KEYS:
            value = _finite_float_or_none(theta.get(key))
            if theta_mask.get(key) and value is not None:
                values_by_key[key].append(value)

    stats: dict[str, dict[str, float]] = {}
    for key, values in values_by_key.items():
        if not values:
            stats[key] = {"mean": 0.0, "std": 1.0, "count": 0}
            continue
        tensor = torch.tensor(values, dtype=torch.float32)
        std = tensor.std(unbiased=False).item()
        stats[key] = {
            "mean": tensor.mean().item(),
            "std": max(std, 1.0e-6),
            "count": len(values),
        }
    return stats


def compute_profile_curve_param_stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    values_by_key: dict[str, list[float]] = {key: [] for key in PROFILE_CURVE_PARAM_KEYS}
    for row in rows:
        params_by_slot = row.get("profile_curve_params") or []
        masks_by_slot = row.get("profile_curve_param_mask") or []
        for slot, params in enumerate(params_by_slot):
            if not isinstance(params, dict):
                continue
            mask = masks_by_slot[slot] if slot < len(masks_by_slot) and isinstance(masks_by_slot[slot], dict) else {}
            for key in PROFILE_CURVE_PARAM_KEYS:
                value = _finite_float_or_none(params.get(key))
                if mask.get(key) and value is not None:
                    values_by_key[key].append(value)

    stats: dict[str, dict[str, float]] = {}
    for key, values in values_by_key.items():
        if not values:
            stats[key] = {"mean": 0.0, "std": 1.0, "count": 0}
            continue
        tensor = torch.tensor(values, dtype=torch.float32)
        std = tensor.std(unbiased=False).item()
        stats[key] = {
            "mean": tensor.mean().item(),
            "std": max(std, 1.0e-6),
            "count": len(values),
        }
    return stats


def count_valid_geometry_fields(rows: list[dict[str, Any]]) -> int:
    return sum(
        sum(1 for present in (row.get("geometry_mask") or {}).values() if present)
        for row in rows
    )


def count_valid_curve_slots(rows: list[dict[str, Any]]) -> int:
    return sum(
        sum(1 for present in (row.get("profile_curve_valid_mask") or []) if present)
        for row in rows
    )


def count_valid_local_bbox_fields(rows: list[dict[str, Any]]) -> int:
    return sum(
        sum(1 for present in (row.get("profile_bbox_local_mask") or {}).values() if present)
        for row in rows
    )


def count_valid_local_curve_fields(rows: list[dict[str, Any]]) -> int:
    total = 0
    for row in rows:
        for mask in row.get("profile_curve_param_local_mask") or []:
            if isinstance(mask, dict):
                total += sum(1 for present in mask.values() if present)
    return total


def compute_regression_stats(
    rows: list[dict[str, Any]],
    value_field: str,
    mask_field: str,
    keys: list[str],
) -> dict[str, dict[str, float]]:
    values_by_key: dict[str, list[float]] = {key: [] for key in keys}
    for row in rows:
        values = row.get(value_field) or {}
        mask = row.get(mask_field) or {}
        for key in keys:
            value = _finite_float_or_none(values.get(key))
            if mask.get(key) and value is not None:
                values_by_key[key].append(value)

    stats: dict[str, dict[str, float]] = {}
    for key, values in values_by_key.items():
        if not values:
            stats[key] = {"mean": 0.0, "std": 1.0, "count": 0}
            continue
        tensor = torch.tensor(values, dtype=torch.float32)
        std = tensor.std(unbiased=False).item()
        stats[key] = {
            "mean": tensor.mean().item(),
            "std": max(std, 1.0e-6),
            "count": len(values),
        }
    return stats


def theta_stat_tensors(theta_stats: dict[str, dict[str, float]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor([theta_stats[key]["mean"] for key in THETA_KEYS], dtype=torch.float32, device=device)
    std = torch.tensor([theta_stats[key]["std"] for key in THETA_KEYS], dtype=torch.float32, device=device)
    return mean, std


def regression_stat_tensors(
    stats: dict[str, dict[str, float]],
    keys: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor([stats[key]["mean"] for key in keys], dtype=torch.float32, device=device)
    std = torch.tensor([stats[key]["std"] for key in keys], dtype=torch.float32, device=device)
    return mean, std


def masked_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    # Select active elements first: multiplying NaN by a zero mask is still NaN.
    active = mask.bool()
    if not bool(active.any().item()):
        return pred.float().sum() * 0.0
    return F.smooth_l1_loss(pred.float()[active], target.float()[active], reduction="mean")


def masked_mae(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    active = mask.bool()
    if not bool(active.any().item()):
        return pred.float().sum() * 0.0
    return (pred.float()[active] - target.float()[active]).abs().mean()


def classification_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 0.0,
    class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    # Do not sanitize: non-finite logits propagate into the scalar loss and are
    # synchronously rejected across all ranks before backward.
    logits_f = logits.float()
    ce = F.cross_entropy(logits_f, target, reduction="none", weight=class_weight)
    if gamma > 0.0:
        probs = torch.softmax(logits_f, dim=-1)
        target_prob = probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
        ce = (1.0 - target_prob).pow(gamma) * ce
    return ce.mean()


def categorical_health_metrics(
    logits: torch.Tensor,
    *,
    prefix: str,
    zero_tolerance: float = 1.0e-12,
) -> dict[str, float]:
    """Metrics that distinguish learning from default-index/all-zero collapse."""

    if logits.ndim < 2 or logits.shape[-1] <= 0:
        return {}
    values = logits.detach().float()
    flat = values.reshape(-1, values.shape[-1])
    prediction = flat.argmax(dim=-1)
    histogram = torch.bincount(prediction, minlength=flat.shape[-1]).float()
    distribution = histogram / histogram.sum().clamp(min=1.0)
    nonzero = distribution > 0
    prediction_entropy = -(distribution[nonzero] * distribution[nonzero].log()).sum()
    max_entropy = math.log(max(int(flat.shape[-1]), 2))
    row_abs_max = flat.abs().amax(dim=-1)
    probability = torch.softmax(flat, dim=-1)
    predictive_entropy = -(probability.clamp(min=1.0e-12) * probability.clamp(min=1.0e-12).log()).sum(dim=-1)
    return {
        f"{prefix}_pred_max_share": float(distribution.max().item()),
        f"{prefix}_pred_index0_share": float(distribution[0].item()),
        f"{prefix}_pred_entropy": float(prediction_entropy.item()),
        f"{prefix}_pred_entropy_normalized": float(prediction_entropy.item() / max(max_entropy, 1.0e-12)),
        f"{prefix}_predictive_entropy": float(predictive_entropy.mean().item()),
        f"{prefix}_logits_std": float(flat.std(unbiased=False).item()),
        f"{prefix}_zero_logits_row_fraction": float((row_abs_max <= zero_tolerance).float().mean().item()),
    }


def multiclass_quality_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    prefix: str,
) -> dict[str, float]:
    """Macro metrics over classes present in the current target slice."""

    if logits.ndim != 2 or target.ndim != 1 or target.numel() == 0:
        return {}
    prediction = logits.detach().argmax(dim=-1)
    classes = torch.unique(target.detach())
    recalls: list[torch.Tensor] = []
    f1_values: list[torch.Tensor] = []
    for class_index in classes:
        target_positive = target == class_index
        prediction_positive = prediction == class_index
        true_positive = (target_positive & prediction_positive).sum().float()
        false_negative = (target_positive & ~prediction_positive).sum().float()
        false_positive = (~target_positive & prediction_positive).sum().float()
        recall = true_positive / (true_positive + false_negative).clamp(min=1.0)
        precision = true_positive / (true_positive + false_positive).clamp(min=1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp(min=1.0e-12)
        recalls.append(recall)
        f1_values.append(f1)
    return {
        f"{prefix}_macro_recall": float(torch.stack(recalls).mean().item()),
        f"{prefix}_macro_f1": float(torch.stack(f1_values).mean().item()),
        f"{prefix}_target_active_classes": float(classes.numel()),
        f"{prefix}_pred_active_classes": float(torch.unique(prediction).numel()),
    }


def classification_applicability_mask(
    batch: dict[str, Any],
    key: str,
    loss_cfg: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    """Mask optional fields whose ``<none>`` target only means not applicable."""

    configured = loss_cfg.get(
        "applicability_mask_heads",
        ["start_extent_type", "extent_one_type", "extent_two_type"],
    )
    configured_heads = {str(item) for item in configured} if isinstance(configured, Sequence) and not isinstance(configured, str) else {str(configured)}
    values = batch.get(key) or []
    if key not in configured_heads:
        return torch.ones(len(values), dtype=torch.bool, device=device)
    return torch.tensor(
        [normalize_label(value) not in {NULL_LABEL, UNKNOWN_LABEL} for value in values],
        dtype=torch.bool,
        device=device,
    )


def categorical_index_usage_metrics(
    indices: torch.Tensor,
    *,
    num_classes: int,
    prefix: str,
) -> dict[str, float]:
    """Code/index occupancy metrics for detecting VQ target collapse."""

    flat = indices.detach().long().reshape(-1)
    if flat.numel() == 0 or num_classes <= 0:
        return {}
    valid = (flat >= 0) & (flat < num_classes)
    flat = flat[valid]
    if flat.numel() == 0:
        return {}
    counts = torch.bincount(flat, minlength=num_classes).float()
    probability = counts / counts.sum().clamp(min=1.0)
    active = counts > 0
    entropy = -(probability[active] * probability[active].log()).sum()
    perplexity = entropy.exp()
    sorted_probability = probability.sort().values
    n = float(num_classes)
    ranks = torch.arange(1, num_classes + 1, device=probability.device, dtype=probability.dtype)
    gini = (2.0 * (ranks * sorted_probability).sum() / max(n, 1.0)) - ((n + 1.0) / max(n, 1.0))
    return {
        f"{prefix}_active_ratio": float(active.float().mean().item()),
        f"{prefix}_active_count": float(active.sum().item()),
        f"{prefix}_dead_count": float((~active).sum().item()),
        f"{prefix}_max_share": float(probability.max().item()),
        f"{prefix}_index0_share": float(probability[0].item()),
        f"{prefix}_entropy": float(entropy.item()),
        f"{prefix}_perplexity": float(perplexity.item()),
        f"{prefix}_gini": float(gini.item()),
    }


def accumulated_fsq_usage_metrics(
    counts: torch.Tensor,
    *,
    prefix: str,
    stream_slices: dict[str, slice],
) -> dict[str, float]:
    """Compute true split-level occupancy from globally accumulated counts."""

    if counts.ndim != 2 or counts.numel() == 0:
        return {}
    metrics: dict[str, float] = {}

    def add_count_metrics(value: torch.Tensor, name: str) -> None:
        total = value.sum()
        if float(total.item()) <= 0.0:
            return
        probability = value.float() / total.float().clamp_min(1.0)
        active = value > 0
        entropy = -(probability[active] * probability[active].clamp_min(1.0e-12).log()).sum()
        metrics[f"{prefix}_{name}_active_ratio"] = float(active.float().mean().item())
        metrics[f"{prefix}_{name}_active_count"] = float(active.sum().item())
        metrics[f"{prefix}_{name}_max_share"] = float(probability.max().item())
        metrics[f"{prefix}_{name}_perplexity"] = float(entropy.exp().item())

    add_count_metrics(counts.sum(dim=0), "global")
    position_ratios = []
    for position in range(counts.shape[0]):
        position_counts = counts[position]
        if int(position_counts.sum().item()) <= 0:
            continue
        active_ratio = (position_counts > 0).float().mean()
        position_ratios.append(active_ratio)
        add_count_metrics(position_counts, f"position_{position:02d}")
    if position_ratios:
        stacked = torch.stack(position_ratios)
        metrics[f"{prefix}_position_active_ratio_mean"] = float(stacked.mean().item())
        metrics[f"{prefix}_position_active_ratio_min"] = float(stacked.min().item())
        metrics[f"{prefix}_position_active_ratio_max"] = float(stacked.max().item())
    for stream, stream_slice in stream_slices.items():
        stream_counts = counts[stream_slice]
        if stream_counts.numel() > 0:
            add_count_metrics(stream_counts.sum(dim=0), stream)
    return metrics


def class_weight_tensor(
    key: str,
    vocab: dict[str, dict[str, int]],
    loss_cfg: dict[str, Any],
    device: torch.device,
) -> torch.Tensor | None:
    class_weights = loss_cfg.get("class_weights") or {}
    weights_for_key = class_weights.get(key)
    if not isinstance(weights_for_key, dict):
        return None
    weights = torch.ones(len(vocab[key]), dtype=torch.float32, device=device)
    for label, weight in weights_for_key.items():
        label_id = vocab[key].get(str(label))
        if label_id is not None:
            weights[label_id] = float(weight)
    return weights


def compute_balanced_class_weights(
    rows: list[dict[str, Any]],
    vocab: dict[str, dict[str, int]],
    key: str,
    cfg: dict[str, Any],
) -> dict[str, float]:
    counts = Counter(normalize_label(row.get(key)) for row in rows)
    observed_labels = [label for label in vocab[key] if label not in {UNKNOWN_LABEL} and counts.get(label, 0) > 0]
    if not observed_labels:
        return {}
    total = float(sum(counts[label] for label in observed_labels))
    base = total / max(len(observed_labels), 1)
    power = float(cfg.get("power", 0.5))
    min_weight = float(cfg.get("min_weight", 0.25))
    max_weight = float(cfg.get("max_weight", 6.0))
    weights: dict[str, float] = {}
    for label in vocab[key]:
        count = float(counts.get(label, 0))
        if count <= 0.0 or label == UNKNOWN_LABEL:
            weights[label] = 1.0
            continue
        weight = (base / count) ** power
        weights[label] = max(min_weight, min(max_weight, weight))
    boost = cfg.get("boost") or {}
    if isinstance(boost, dict):
        for label, multiplier in boost.items():
            label = str(label)
            if label in weights:
                weights[label] = max(min_weight, min(max_weight, weights[label] * float(multiplier)))
    return weights


def apply_class_balance_config(
    rows: list[dict[str, Any]],
    vocab: dict[str, dict[str, int]],
    loss_cfg: dict[str, Any],
) -> dict[str, Any]:
    cfg = copy.deepcopy(loss_cfg)
    balance_cfg = cfg.get("class_balance") or {}
    if not isinstance(balance_cfg, dict):
        return cfg
    class_weights = copy.deepcopy(cfg.get("class_weights") or {})
    for key, key_cfg in balance_cfg.items():
        if key not in vocab or not isinstance(key_cfg, dict) or not bool(key_cfg.get("enabled", False)):
            continue
        computed = compute_balanced_class_weights(rows, vocab, key, key_cfg)
        explicit = class_weights.get(key) if isinstance(class_weights.get(key), dict) else {}
        merged = {**computed, **explicit}
        if merged:
            class_weights[key] = merged
    if class_weights:
        cfg["class_weights"] = class_weights
    return cfg


def count_classification_loss_and_metrics(
    count_logits: dict[str, torch.Tensor],
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    total = torch.zeros((), dtype=torch.float32, device=targets.device)
    valid_heads = 0
    metrics: dict[str, float] = {}
    for index, key in enumerate(COUNT_KEYS):
        logits = count_logits.get(key)
        if logits is None:
            continue
        head_mask = mask[:, index]
        ce = F.cross_entropy(logits.float(), targets[:, index], reduction="none")
        loss = (ce * head_mask.float()).sum() / head_mask.float().sum().clamp(min=1.0)
        pred = logits.float().argmax(dim=-1)
        acc = ((pred == targets[:, index]).float() * head_mask.float()).sum() / head_mask.float().sum().clamp(min=1.0)
        total = total + loss
        valid_heads += 1
        metrics[f"{key}_count_ce"] = loss.detach().float().item()
        metrics[f"{key}_count_acc"] = acc.detach().float().item()
    if valid_heads > 0:
        total = total / valid_heads
    metrics["count_cls"] = total.detach().float().item()
    return total, metrics


def bbox_corners_to_center_size(bbox: torch.Tensor) -> torch.Tensor:
    mins = bbox[..., :2]
    maxs = bbox[..., 2:]
    center = 0.5 * (mins + maxs)
    size = (maxs - mins).clamp(min=1.0e-4)
    return torch.cat([center, size], dim=-1)


def bbox_center_size_mask(corner_mask: torch.Tensor) -> torch.Tensor:
    u_valid = corner_mask[..., 0] & corner_mask[..., 2]
    v_valid = corner_mask[..., 1] & corner_mask[..., 3]
    return torch.stack([u_valid, v_valid, u_valid, v_valid], dim=-1)


def normalize_curve_params_by_bbox(
    curve_params_local: torch.Tensor,
    bbox_local: torch.Tensor,
    param_mask: torch.Tensor,
    bbox_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bbox = bbox_local.float()
    mins = torch.minimum(bbox[:, :2], bbox[:, 2:4])
    maxs = torch.maximum(bbox[:, :2], bbox[:, 2:4])
    span = (maxs - mins).clamp(min=1.0e-4)
    radius_scale = span.mean(dim=-1, keepdim=True).clamp(min=1.0e-4)

    params = curve_params_local.float()
    points = params[..., :6].reshape(params.shape[0], params.shape[1], 3, 2)
    points_norm = (points - mins[:, None, None, :]) / span[:, None, None, :]
    radius_norm = params[..., 6:7] / radius_scale[:, None, :]
    normalized = torch.cat(
        [
            points_norm[:, :, 0, :],
            points_norm[:, :, 1, :],
            points_norm[:, :, 2, :],
            radius_norm,
        ],
        dim=-1,
    )
    bbox_valid = bbox_mask.all(dim=-1).view(-1, 1, 1)
    return normalized, param_mask & bbox_valid


def relative_curve_params_by_bbox(
    curve_params_local: torch.Tensor,
    bbox_local: torch.Tensor,
    param_mask: torch.Tensor,
    bbox_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized, norm_mask = normalize_curve_params_by_bbox(
        curve_params_local,
        bbox_local,
        param_mask,
        bbox_mask,
    )
    start = normalized[..., 0:2]
    end = normalized[..., 2:4]
    center = normalized[..., 4:6]
    radius = normalized[..., 6:7]
    relative = torch.cat(
        [
            start,
            end - start,
            center - 0.5 * (start + end),
            radius,
        ],
        dim=-1,
    )
    start_mask = norm_mask[..., 0:2]
    delta_mask = norm_mask[..., 0:2] & norm_mask[..., 2:4]
    center_offset_mask = norm_mask[..., 0:2] & norm_mask[..., 2:4] & norm_mask[..., 4:6]
    radius_mask = norm_mask[..., 6:7]
    return relative, torch.cat([start_mask, delta_mask, center_offset_mask, radius_mask], dim=-1)


def bbox_center_size_to_token_space(center_size: torch.Tensor, coordinate_scale: torch.Tensor | float) -> torch.Tensor:
    scale = torch.as_tensor(coordinate_scale, dtype=center_size.dtype, device=center_size.device).clamp(min=1.0e-6)
    center = torch.asinh(center_size[..., :2] / scale)
    size = torch.log1p(center_size[..., 2:].clamp(min=1.0e-4) / scale)
    return torch.cat([center, size], dim=-1)


def uniform_token_bins(
    target: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    num_bins: int,
) -> torch.Tensor:
    low = low.to(device=target.device, dtype=target.dtype)
    high = high.to(device=target.device, dtype=target.dtype)
    target = torch.minimum(torch.maximum(target, low), high)
    fraction = (target - low) / (high - low).clamp(min=1.0e-6)
    return torch.round(fraction * float(num_bins - 1)).long().clamp(min=0, max=num_bins - 1)


def masked_token_ce_and_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_bins = logits.shape[-1]
    target_bins = uniform_token_bins(target.float(), low.float(), high.float(), num_bins)
    ce = F.cross_entropy(
        logits.float().reshape(-1, num_bins),
        target_bins.reshape(-1),
        reduction="none",
    ).reshape_as(target_bins)
    mask_f = mask.float()
    loss = (ce * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    pred_bins = logits.float().argmax(dim=-1)
    acc = ((pred_bins == target_bins).float() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    bin_mae = ((pred_bins - target_bins).abs().float() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    return loss, acc, bin_mae


def count_valid_consistency_loss_and_metrics(
    curve_valid_logits: torch.Tensor | None,
    geometry: torch.Tensor,
    geometry_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    if not isinstance(curve_valid_logits, torch.Tensor):
        zero = torch.zeros((), dtype=torch.float32, device=geometry.device)
        return zero, {"count_valid_consistency": 0.0, "valid_count_mae": 0.0}
    count_idx = GEOMETRY_KEYS.index("profile_curve_count")
    target_count = geometry[:, count_idx].float().clamp(min=0.0, max=float(curve_valid_logits.shape[1]))
    target_mask = geometry_mask[:, count_idx].float()
    pred_count = torch.sigmoid(curve_valid_logits.float()).sum(dim=1)
    loss_per_item = F.smooth_l1_loss(pred_count, target_count, reduction="none")
    loss = (loss_per_item * target_mask).sum() / target_mask.sum().clamp(min=1.0)
    mae = ((pred_count - target_count).abs() * target_mask).sum() / target_mask.sum().clamp(min=1.0)
    return loss, {
        "count_valid_consistency": loss.detach().float().item(),
        "valid_count_mae": mae.detach().float().item(),
    }


def endpoint_connection_loss(
    curve_params_local: torch.Tensor | None,
    param_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    loop_id: torch.Tensor,
    loop_id_mask: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(curve_params_local, torch.Tensor) or curve_params_local.shape[1] < 2:
        return torch.zeros((), dtype=torch.float32, device=param_mask.device)
    pred = curve_params_local.float()
    end_points = pred[:, :-1, 2:4]
    next_start_points = pred[:, 1:, 0:2]
    same_loop = loop_id[:, :-1] == loop_id[:, 1:]
    end_valid = param_mask[:, :-1, 2] & param_mask[:, :-1, 3]
    start_valid = param_mask[:, 1:, 0] & param_mask[:, 1:, 1]
    pair_mask = (
        valid_mask[:, :-1]
        & valid_mask[:, 1:]
        & loop_id_mask[:, :-1]
        & loop_id_mask[:, 1:]
        & same_loop
        & end_valid
        & start_valid
    )
    loss = F.smooth_l1_loss(end_points, next_start_points, reduction="none").sum(dim=-1)
    return (loss * pair_mask.float()).sum() / (pair_mask.float().sum().clamp(min=1.0) * 2.0)


def loop_closure_loss(
    curve_params_local: torch.Tensor | None,
    param_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    loop_id: torch.Tensor,
    loop_id_mask: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(curve_params_local, torch.Tensor):
        return torch.zeros((), dtype=torch.float32, device=param_mask.device)
    pred = curve_params_local.float()
    valid = valid_mask & loop_id_mask
    start_valid = param_mask[..., 0] & param_mask[..., 1]
    end_valid = param_mask[..., 2] & param_mask[..., 3]
    pair_losses: list[torch.Tensor] = []
    for batch_idx in range(pred.shape[0]):
        loop_values = loop_id[batch_idx][valid[batch_idx]].detach().unique()
        for raw_loop_value in loop_values.tolist():
            loop_value = int(raw_loop_value)
            slots = torch.nonzero(valid[batch_idx] & (loop_id[batch_idx] == loop_value), as_tuple=False).flatten()
            if slots.numel() < 2:
                continue
            first = slots[0]
            last = slots[-1]
            if not (bool(start_valid[batch_idx, first].item()) and bool(end_valid[batch_idx, last].item())):
                continue
            pair_losses.append(F.smooth_l1_loss(pred[batch_idx, last, 2:4], pred[batch_idx, first, 0:2]))
    if not pair_losses:
        return pred.sum() * 0.0
    return torch.stack(pair_losses).mean()


def same_loop_loss_and_metrics(
    same_loop_logits: torch.Tensor | None,
    same_loop_logits_raw: torch.Tensor | None,
    valid_mask: torch.Tensor,
    loop_id: torch.Tensor,
    loop_id_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    if not isinstance(same_loop_logits, torch.Tensor):
        zero = torch.zeros((), dtype=torch.float32, device=valid_mask.device)
        return zero, zero, {
            "same_loop_pair_acc": 0.0,
            "same_loop_pos_acc": 0.0,
            "same_loop_neg_acc": 0.0,
            "same_loop_pair_f1": 0.0,
            "same_loop_bce": 0.0,
            "same_loop_num_pos": 0.0,
            "same_loop_num_neg": 0.0,
            "same_loop_symmetry": 0.0,
        }
    device = same_loop_logits.device
    slots = same_loop_logits.shape[1]
    valid = valid_mask.bool() & loop_id_mask.bool() & (loop_id >= 0)
    pair_mask = valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(slots, dtype=torch.bool, device=device).unsqueeze(0)
    pair_mask = pair_mask & ~eye
    target = (loop_id[:, :, None] == loop_id[:, None, :]) & pair_mask
    target_f = target.float()
    bce = F.binary_cross_entropy_with_logits(same_loop_logits.float(), target_f, reduction="none")
    pos_mask = pair_mask & target
    neg_mask = pair_mask & ~target
    pos_count = pos_mask.float().sum()
    neg_count = neg_mask.float().sum()
    if pos_count > 0 and neg_count > 0:
        loss = 0.5 * (bce * pos_mask.float()).sum() / pos_count + 0.5 * (bce * neg_mask.float()).sum() / neg_count
    else:
        loss = (bce * pair_mask.float()).sum() / pair_mask.float().sum().clamp(min=1.0)
    if isinstance(same_loop_logits_raw, torch.Tensor):
        sym = (same_loop_logits_raw.float() - same_loop_logits_raw.float().transpose(-1, -2)).abs()
        symmetry = (sym * pair_mask.float()).sum() / pair_mask.float().sum().clamp(min=1.0)
    else:
        symmetry = same_loop_logits.float().sum() * 0.0
    pred = same_loop_logits.float() > 0.0
    pair_count = pair_mask.float().sum().clamp(min=1.0)
    pair_acc = ((pred == target).float() * pair_mask.float()).sum() / pair_count
    pos_acc = ((pred == target).float() * pos_mask.float()).sum() / pos_count.clamp(min=1.0)
    neg_acc = ((pred == target).float() * neg_mask.float()).sum() / neg_count.clamp(min=1.0)
    tp = (pred & target & pair_mask).float().sum()
    fp = (pred & ~target & pair_mask).float().sum()
    fn = (~pred & target & pair_mask).float().sum()
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn).clamp(min=1.0)
    return loss, symmetry, {
        "same_loop_pair_acc": pair_acc.detach().float().item(),
        "same_loop_pos_acc": pos_acc.detach().float().item() if pos_count > 0 else 0.0,
        "same_loop_neg_acc": neg_acc.detach().float().item() if neg_count > 0 else 0.0,
        "same_loop_pair_f1": f1.detach().float().item(),
        "same_loop_bce": loss.detach().float().item(),
        "same_loop_num_pos": pos_count.detach().float().item(),
        "same_loop_num_neg": neg_count.detach().float().item(),
        "same_loop_symmetry": symmetry.detach().float().item(),
    }


def build_loop_adjacency_from_targets(
    valid_mask: torch.Tensor,
    loop_id: torch.Tensor,
    loop_id_mask: torch.Tensor,
    curve_params_local: torch.Tensor | None = None,
    curve_param_local_mask: torch.Tensor | None = None,
    *,
    topology_target_mode: str = "slot_order",
    return_metrics: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, float],
]:
    """Build next-curve targets.

    `endpoint_nearest` derives a loop traversal from GT curve endpoints. The
    original slot order stays as a fallback for missing or degenerate local
    curve labels.
    """

    device = valid_mask.device
    batch, slots = valid_mask.shape
    next_target = torch.zeros(batch, slots, dtype=torch.long, device=device)
    next_mask = torch.zeros(batch, slots, dtype=torch.bool, device=device)
    closure_target = torch.zeros(batch, slots, dtype=torch.long, device=device)
    closure_mask = torch.zeros(batch, slots, dtype=torch.bool, device=device)
    valid = valid_mask.bool() & loop_id_mask.bool() & (loop_id >= 0)
    mode = str(topology_target_mode or "slot_order").lower()
    can_use_endpoint_order = (
        mode in {"endpoint", "endpoint_nearest", "nearest_endpoint"}
        and isinstance(curve_params_local, torch.Tensor)
        and isinstance(curve_param_local_mask, torch.Tensor)
        and curve_params_local.shape[:2] == valid_mask.shape
        and curve_param_local_mask.shape[:2] == valid_mask.shape
        and curve_params_local.shape[-1] >= 4
        and curve_param_local_mask.shape[-1] >= 4
    )
    total_loops = 0
    endpoint_loops = 0
    fallback_loops = 0
    endpoint_distances: list[torch.Tensor] = []

    def assign_slot_order(batch_idx: int, curve_slots: torch.Tensor) -> None:
        nonlocal fallback_loops
        fallback_loops += 1
        for index in range(curve_slots.numel() - 1):
            source = int(curve_slots[index].item())
            target = int(curve_slots[index + 1].item())
            next_target[batch_idx, source] = target
            next_mask[batch_idx, source] = True
        last = int(curve_slots[-1].item())
        first = int(curve_slots[0].item())
        closure_target[batch_idx, last] = first
        closure_mask[batch_idx, last] = True

    def assign_endpoint_order(batch_idx: int, curve_slots: torch.Tensor) -> bool:
        nonlocal endpoint_loops
        if not can_use_endpoint_order:
            return False
        assert curve_params_local is not None
        assert curve_param_local_mask is not None
        start_valid = curve_param_local_mask[batch_idx, curve_slots, 0] & curve_param_local_mask[batch_idx, curve_slots, 1]
        end_valid = curve_param_local_mask[batch_idx, curve_slots, 2] & curve_param_local_mask[batch_idx, curve_slots, 3]
        if not bool((start_valid & end_valid).all().item()):
            return False
        starts = curve_params_local[batch_idx, curve_slots, 0:2].float()
        ends = curve_params_local[batch_idx, curve_slots, 2:4].float()
        remaining = list(range(1, int(curve_slots.numel())))
        order_local = [0]
        while remaining:
            source_local = order_local[-1]
            candidate_index = torch.tensor(remaining, dtype=torch.long, device=device)
            distances = ((starts.index_select(0, candidate_index) - ends[source_local].unsqueeze(0)) ** 2).sum(dim=-1)
            chosen_pos = int(distances.argmin().item())
            order_local.append(remaining.pop(chosen_pos))
        ordered_slots = curve_slots[torch.tensor(order_local, dtype=torch.long, device=device)]
        for index in range(ordered_slots.numel() - 1):
            source = int(ordered_slots[index].item())
            target = int(ordered_slots[index + 1].item())
            next_target[batch_idx, source] = target
            next_mask[batch_idx, source] = True
            endpoint_distances.append(
                (curve_params_local[batch_idx, source, 2:4].float() - curve_params_local[batch_idx, target, 0:2].float())
                .abs()
                .mean()
            )
        last = int(ordered_slots[-1].item())
        first = int(ordered_slots[0].item())
        closure_target[batch_idx, last] = first
        closure_mask[batch_idx, last] = True
        endpoint_distances.append(
            (curve_params_local[batch_idx, last, 2:4].float() - curve_params_local[batch_idx, first, 0:2].float())
            .abs()
            .mean()
        )
        endpoint_loops += 1
        return True

    for batch_idx in range(batch):
        loop_values = loop_id[batch_idx][valid[batch_idx]].detach().unique()
        for raw_loop_value in loop_values.tolist():
            loop_value = int(raw_loop_value)
            curve_slots = torch.nonzero(
                valid[batch_idx] & (loop_id[batch_idx] == loop_value),
                as_tuple=False,
            ).flatten()
            if curve_slots.numel() < 2:
                continue
            total_loops += 1
            if not assign_endpoint_order(batch_idx, curve_slots):
                assign_slot_order(batch_idx, curve_slots)
    if not return_metrics:
        return next_target, next_mask, closure_target, closure_mask
    endpoint_distance = (
        torch.stack(endpoint_distances).mean().detach().float().item()
        if endpoint_distances
        else 0.0
    )
    denom = max(float(total_loops), 1.0)
    return next_target, next_mask, closure_target, closure_mask, {
        "topology_target_endpoint_used_rate": float(endpoint_loops) / denom,
        "topology_target_slot_fallback_rate": float(fallback_loops) / denom,
        "topology_target_endpoint_loop_count": float(endpoint_loops),
        "topology_target_slot_fallback_loop_count": float(fallback_loops),
        "topology_target_endpoint_mean_l1": endpoint_distance,
    }


def next_curve_loss_and_metrics(
    next_curve_logits: torch.Tensor | None,
    next_target: torch.Tensor,
    next_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    loop_id_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    if not isinstance(next_curve_logits, torch.Tensor):
        zero = torch.zeros((), dtype=torch.float32, device=next_target.device)
        return zero, {"next_curve_acc": 0.0, "next_curve_ce": 0.0}
    candidate_mask = (valid_mask.bool() & loop_id_mask.bool())[:, None, :].expand_as(next_curve_logits)
    source_slots = torch.arange(next_curve_logits.shape[1], device=next_curve_logits.device)
    candidate_mask = candidate_mask & (source_slots[None, :, None] != source_slots[None, None, :])
    masked_logits = next_curve_logits.float().masked_fill(~candidate_mask, -1.0e4)
    if not bool(next_mask.any().item()):
        zero = masked_logits.sum() * 0.0
        return zero, {"next_curve_acc": 0.0, "next_curve_ce": 0.0}
    rows = masked_logits[next_mask]
    targets = next_target[next_mask]
    loss = F.cross_entropy(rows, targets)
    acc = (rows.argmax(dim=-1) == targets).float().mean()
    return loss, {
        "next_curve_acc": acc.detach().float().item(),
        "next_curve_ce": loss.detach().float().item(),
    }


def loop_endpoint_losses(
    curve_params_local: torch.Tensor | None,
    param_mask: torch.Tensor,
    next_target: torch.Tensor,
    next_mask: torch.Tensor,
    closure_target: torch.Tensor,
    closure_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(curve_params_local, torch.Tensor):
        zero = torch.zeros((), dtype=torch.float32, device=param_mask.device)
        return zero, zero, zero, zero
    pred = curve_params_local.float()
    start = pred[..., 0:2]
    end = pred[..., 2:4]
    start_valid = param_mask[..., 0] & param_mask[..., 1]
    end_valid = param_mask[..., 2] & param_mask[..., 3]

    def pair_loss(target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gathered_start = start.gather(1, target[..., None].expand(-1, -1, 2))
        gathered_start_valid = start_valid.gather(1, target)
        pair_mask = mask & end_valid & gathered_start_valid
        if not bool(pair_mask.any().item()):
            zero = pred.sum() * 0.0
            return zero, zero
        smooth = F.smooth_l1_loss(end, gathered_start, reduction="none").sum(dim=-1)
        mae = (end - gathered_start).abs().sum(dim=-1)
        denom = pair_mask.float().sum().clamp(min=1.0) * 2.0
        return (smooth * pair_mask.float()).sum() / denom, (mae * pair_mask.float()).sum() / denom

    endpoint_loss_value, endpoint_mae = pair_loss(next_target, next_mask)
    closure_loss_value, closure_mae = pair_loss(closure_target, closure_mask)
    return endpoint_loss_value, endpoint_mae, closure_loss_value, closure_mae


def bbox_gate_losses_and_metrics(
    bbox_prior: torch.Tensor | None,
    bbox_final: torch.Tensor | None,
    bbox_delta: torch.Tensor | None,
    bbox_gate: torch.Tensor | None,
    bbox_target: torch.Tensor,
    bbox_mask: torch.Tensor,
    *,
    non_worse_margin: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    device = bbox_target.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    if not isinstance(bbox_prior, torch.Tensor) or not isinstance(bbox_final, torch.Tensor):
        return zero, zero, zero, {
            "bbox_gate_mean": 0.0,
            "bbox_delta_abs_mean": 0.0,
            "bbox_final_minus_prior_abs_mean": 0.0,
            "bbox_final_improve_rate": 0.0,
            "bbox_non_worse": 0.0,
            "bbox_residual_reg": 0.0,
            "bbox_order": 0.0,
        }
    mask_f = bbox_mask.float()
    valid_item = bbox_mask.any(dim=-1)
    prior_abs = (bbox_prior.float() - bbox_target.float()).abs() * mask_f
    final_abs = (bbox_final.float() - bbox_target.float()).abs() * mask_f
    denom = mask_f.sum(dim=-1).clamp(min=1.0)
    prior_err = prior_abs.sum(dim=-1) / denom
    final_err = final_abs.sum(dim=-1) / denom
    if bool(valid_item.any().item()):
        non_worse = F.relu(final_err - prior_err.detach() + float(non_worse_margin))[valid_item].mean()
        improve_rate = (final_err[valid_item] <= prior_err[valid_item]).float().mean()
    else:
        non_worse = bbox_final.float().sum() * 0.0
        improve_rate = torch.zeros((), dtype=torch.float32, device=device)
    if isinstance(bbox_delta, torch.Tensor):
        residual_reg = (bbox_delta.float().abs() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        delta_abs_mean = residual_reg.detach()
    else:
        residual_reg = bbox_final.float().sum() * 0.0
        delta_abs_mean = torch.zeros((), dtype=torch.float32, device=device)
    order_violation = F.relu(bbox_final.float()[..., 0:2] - bbox_final.float()[..., 2:4])
    order_mask = (bbox_mask[..., 0:2] & bbox_mask[..., 2:4]).float()
    bbox_order = (order_violation * order_mask).sum() / order_mask.sum().clamp(min=1.0)
    gate_mean = bbox_gate.float().mean() if isinstance(bbox_gate, torch.Tensor) else torch.zeros((), device=device)
    final_minus_prior = ((bbox_final.float() - bbox_prior.float()).abs() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    return residual_reg, non_worse, bbox_order, {
        "bbox_gate_mean": gate_mean.detach().float().item(),
        "bbox_delta_abs_mean": delta_abs_mean.detach().float().item(),
        "bbox_final_minus_prior_abs_mean": final_minus_prior.detach().float().item(),
        "bbox_final_improve_rate": improve_rate.detach().float().item(),
        "bbox_non_worse": non_worse.detach().float().item(),
        "bbox_residual_reg": residual_reg.detach().float().item(),
        "bbox_order": bbox_order.detach().float().item(),
    }


def bbox_curve_consistency_loss(
    curve_params_local: torch.Tensor | None,
    bbox_local: torch.Tensor | None,
    param_mask: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(curve_params_local, torch.Tensor) or not isinstance(bbox_local, torch.Tensor):
        return torch.zeros((), dtype=torch.float32, device=param_mask.device)
    pred = curve_params_local.float()
    bbox = bbox_local.float()
    mins = torch.minimum(bbox[:, :2], bbox[:, 2:4])
    maxs = torch.maximum(bbox[:, :2], bbox[:, 2:4])
    start = pred[..., 0:2]
    end = pred[..., 2:4]
    center = pred[..., 4:6]
    radius = pred[..., 6:7].clamp(min=0.0)
    zeros = torch.zeros_like(radius)
    radius_u = torch.cat([radius, zeros], dim=-1)
    radius_v = torch.cat([zeros, radius], dim=-1)
    points = torch.stack(
        [
            start,
            end,
            center,
            center + radius_u,
            center - radius_u,
            center + radius_v,
            center - radius_v,
        ],
        dim=2,
    )
    start_mask = param_mask[..., 0] & param_mask[..., 1]
    end_mask = param_mask[..., 2] & param_mask[..., 3]
    center_mask = param_mask[..., 4] & param_mask[..., 5]
    radius_mask = center_mask & param_mask[..., 6]
    point_mask = torch.stack(
        [start_mask, end_mask, center_mask, radius_mask, radius_mask, radius_mask, radius_mask],
        dim=2,
    )
    point_mask = point_mask & valid_mask.unsqueeze(-1)
    low_violation = torch.relu(mins[:, None, None, :] - points)
    high_violation = torch.relu(points - maxs[:, None, None, :])
    violation = low_violation + high_violation
    loss = F.smooth_l1_loss(violation, torch.zeros_like(violation), reduction="none").sum(dim=-1)
    return (loss * point_mask.float()).sum() / (point_mask.float().sum().clamp(min=1.0) * 2.0)


def curve_implied_bbox_loss_and_mae(
    curve_params_local: torch.Tensor | None,
    bbox_local: torch.Tensor | None,
    param_mask: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(curve_params_local, torch.Tensor) or not isinstance(bbox_local, torch.Tensor):
        zero = torch.zeros((), dtype=torch.float32, device=param_mask.device)
        return zero, zero
    pred = curve_params_local.float()
    start = pred[..., 0:2]
    end = pred[..., 2:4]
    center = pred[..., 4:6]
    radius = pred[..., 6:7].clamp(min=0.0)
    zeros = torch.zeros_like(radius)
    radius_u = torch.cat([radius, zeros], dim=-1)
    radius_v = torch.cat([zeros, radius], dim=-1)
    points = torch.stack(
        [
            start,
            end,
            center,
            center + radius_u,
            center - radius_u,
            center + radius_v,
            center - radius_v,
        ],
        dim=2,
    )
    start_mask = param_mask[..., 0] & param_mask[..., 1]
    end_mask = param_mask[..., 2] & param_mask[..., 3]
    center_mask = param_mask[..., 4] & param_mask[..., 5]
    radius_mask = center_mask & param_mask[..., 6]
    point_mask = torch.stack(
        [start_mask, end_mask, center_mask, radius_mask, radius_mask, radius_mask, radius_mask],
        dim=2,
    )
    point_mask = point_mask & valid_mask.unsqueeze(-1)
    flat_points = points.reshape(points.shape[0], -1, 2)
    flat_mask = point_mask.reshape(point_mask.shape[0], -1)
    has_points = flat_mask.any(dim=1)

    inf = torch.full_like(flat_points, float("inf"))
    neg_inf = torch.full_like(flat_points, float("-inf"))
    mins = torch.where(flat_mask[..., None], flat_points, inf).amin(dim=1)
    maxs = torch.where(flat_mask[..., None], flat_points, neg_inf).amax(dim=1)
    implied_bbox = torch.cat(
        [
            torch.where(has_points[:, None], mins, torch.zeros_like(mins)),
            torch.where(has_points[:, None], maxs, torch.zeros_like(maxs)),
        ],
        dim=-1,
    )
    bbox = bbox_local.float()
    bbox_target = torch.cat(
        [
            torch.minimum(bbox[:, :2], bbox[:, 2:4]),
            torch.maximum(bbox[:, :2], bbox[:, 2:4]),
        ],
        dim=-1,
    )
    bbox_mask = has_points[:, None].expand(-1, 4)
    return (
        masked_smooth_l1(implied_bbox, bbox_target, bbox_mask),
        masked_mae(implied_bbox, bbox_target, bbox_mask),
    )


def feature_step_geometry_constraint_loss_and_metrics(
    curve_params_local: torch.Tensor | None,
    bbox_local: torch.Tensor | None,
    param_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    curve_type_targets: torch.Tensor,
    curve_type_mapping: dict[str, int],
    *,
    min_radius: float = 1.0e-3,
    min_curve_length: float = 1.0e-3,
    radius_weight: float = 1.0,
    degenerate_weight: float = 1.0,
    arc_consistency_weight: float = 1.0,
    bbox_containment_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    if not isinstance(curve_params_local, torch.Tensor):
        zero = torch.zeros((), dtype=torch.float32, device=param_mask.device)
        return zero, {
            "feature_step_geometry_constraint": 0.0,
            "feature_step_radius_positive": 0.0,
            "feature_step_degenerate_curve": 0.0,
            "feature_step_arc_consistency": 0.0,
            "feature_step_bbox_containment": 0.0,
        }

    pred = curve_params_local.float()
    valid = valid_mask.bool()
    type_targets = curve_type_targets.to(device=pred.device)
    line_id = curve_type_mapping.get("Line3D", -1)
    circle_id = curve_type_mapping.get("Circle3D", -1)
    arc_id = curve_type_mapping.get("Arc3D", -1)
    ellipse_id = curve_type_mapping.get("Ellipse3D", -1)
    is_line = valid & (type_targets == line_id)
    is_circle = valid & (type_targets == circle_id)
    is_arc = valid & (type_targets == arc_id)
    is_ellipse = valid & (type_targets == ellipse_id)

    start = pred[..., 0:2]
    end = pred[..., 2:4]
    center = pred[..., 4:6]
    radius = pred[..., 6]
    start_valid = param_mask[..., 0] & param_mask[..., 1]
    end_valid = param_mask[..., 2] & param_mask[..., 3]
    center_valid = param_mask[..., 4] & param_mask[..., 5]
    radius_valid = param_mask[..., 6]

    def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not bool(mask.any().item()):
            return pred.sum() * 0.0
        return (value * mask.float()).sum() / mask.float().sum().clamp(min=1.0)

    radius_mask = (is_circle | is_arc | is_ellipse) & radius_valid
    radius_positive = masked_mean(F.relu(float(min_radius) - radius), radius_mask)

    endpoint_mask = (is_line | is_arc) & start_valid & end_valid
    length = torch.sqrt(((end - start) ** 2).sum(dim=-1).clamp(min=1.0e-12))
    degenerate_curve = masked_mean(F.relu(float(min_curve_length) - length), endpoint_mask)

    arc_mask = is_arc & start_valid & end_valid & center_valid & radius_valid
    radius_nonnegative = radius.clamp(min=float(min_radius))
    start_radius = torch.sqrt(((start - center) ** 2).sum(dim=-1).clamp(min=1.0e-12))
    end_radius = torch.sqrt(((end - center) ** 2).sum(dim=-1).clamp(min=1.0e-12))
    arc_error = 0.5 * (
        F.smooth_l1_loss(start_radius, radius_nonnegative, reduction="none")
        + F.smooth_l1_loss(end_radius, radius_nonnegative, reduction="none")
    )
    arc_consistency = masked_mean(arc_error, arc_mask)

    if bbox_containment_weight > 0.0 and isinstance(bbox_local, torch.Tensor):
        bbox_containment = bbox_curve_consistency_loss(
            curve_params_local,
            bbox_local,
            param_mask,
            valid_mask,
        )
    else:
        bbox_containment = pred.sum() * 0.0

    total = (
        float(radius_weight) * radius_positive
        + float(degenerate_weight) * degenerate_curve
        + float(arc_consistency_weight) * arc_consistency
        + float(bbox_containment_weight) * bbox_containment
    )
    return total, {
        "feature_step_geometry_constraint": total.detach().float().item(),
        "feature_step_radius_positive": radius_positive.detach().float().item(),
        "feature_step_degenerate_curve": degenerate_curve.detach().float().item(),
        "feature_step_arc_consistency": arc_consistency.detach().float().item(),
        "feature_step_bbox_containment": bbox_containment.detach().float().item(),
    }


def _curve_type_id(curve_vocab: dict[str, int], label: str) -> int | None:
    value = curve_vocab.get(label)
    return int(value) if value is not None else None


def _masked_feature_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask_f = mask.float()
    if not bool(mask.any().item()):
        zero = pred.float().sum() * 0.0
        return zero, zero
    smooth = F.smooth_l1_loss(pred.float(), target.float(), reduction="none")
    loss = (smooth * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    mae = ((pred.float() - target.float()).abs() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    return loss, mae


def feature_step_type_specific_losses_and_metrics(
    feature_curve_params_by_type: Any,
    *,
    profile_curve_params_local: torch.Tensor,
    profile_curve_param_local_mask: torch.Tensor,
    profile_curve_valid_mask: torch.Tensor,
    curve_type_targets: torch.Tensor,
    curve_vocab: dict[str, int],
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    device = profile_curve_params_local.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    losses = {
        "feature_line_param_smooth_l1": zero,
        "feature_circle_param_smooth_l1": zero,
        "feature_arc_param_smooth_l1": zero,
        "feature_ellipse_param_smooth_l1": zero,
    }
    metrics = {
        "feature_line_param_mae": 0.0,
        "feature_circle_param_mae": 0.0,
        "feature_arc_param_mae": 0.0,
        "feature_ellipse_param_mae": 0.0,
    }
    if not isinstance(feature_curve_params_by_type, dict):
        return losses, metrics

    line_id = _curve_type_id(curve_vocab, "Line3D")
    circle_id = _curve_type_id(curve_vocab, "Circle3D")
    arc_id = _curve_type_id(curve_vocab, "Arc3D")
    ellipse_id = _curve_type_id(curve_vocab, "Ellipse3D")
    target = profile_curve_params_local.float()
    valid = profile_curve_valid_mask.bool()
    specs = [
        ("line", line_id, [0, 1, 2, 3], "feature_line_param_smooth_l1", "feature_line_param_mae"),
        ("circle", circle_id, [4, 5, 6], "feature_circle_param_smooth_l1", "feature_circle_param_mae"),
        ("arc", arc_id, [0, 1, 2, 3, 4, 5, 6], "feature_arc_param_smooth_l1", "feature_arc_param_mae"),
        ("ellipse", ellipse_id, [4, 5, 6], "feature_ellipse_param_smooth_l1", "feature_ellipse_param_mae"),
    ]
    for name, type_id, dims, loss_key, metric_key in specs:
        pred = feature_curve_params_by_type.get(name)
        if type_id is None or not isinstance(pred, torch.Tensor):
            continue
        dim_index = torch.tensor(dims, dtype=torch.long, device=device)
        type_mask = valid & (curve_type_targets == type_id)
        param_mask = profile_curve_param_local_mask.index_select(-1, dim_index) & type_mask.unsqueeze(-1)
        loss, mae = _masked_feature_loss(
            pred.float().index_select(-1, dim_index),
            target.index_select(-1, dim_index),
            param_mask,
        )
        losses[loss_key] = loss
        metrics[metric_key] = mae.detach().float().item()
        metrics[f"{name}_feature_slot_count"] = float(type_mask.float().sum().detach().item())
    return losses, metrics


def _sample_line_points(params: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    start = params[..., 0:2]
    end = params[..., 2:4]
    return start.unsqueeze(-2) + steps.view(*([1] * (params.ndim - 1)), -1, 1) * (end - start).unsqueeze(-2)


def _sample_circle_points(params: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    center = params[..., 4:6]
    radius = params[..., 6:7].clamp(min=0.0)
    unit = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
    return center.unsqueeze(-2) + radius.unsqueeze(-2) * unit.view(*([1] * (params.ndim - 1)), -1, 2)


def _stable_vector_angle(vector: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """Return a finite-gradient angle, including for a degenerate 2D vector.

    ``atan2(0, 0)`` has a finite forward value but an undefined backward.  A
    degenerate curve receives the canonical zero angle and zero gradient until
    the parameter loss separates its endpoint from the center.
    """

    x = vector[..., 0]
    y = vector[..., 1]
    degenerate = vector.float().square().sum(dim=-1) <= float(eps) ** 2
    safe_x = torch.where(degenerate, torch.ones_like(x), x)
    safe_y = torch.where(degenerate, torch.zeros_like(y), y)
    return torch.atan2(safe_y, safe_x)


def _sample_arc_points(params: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    start = params[..., 0:2]
    end = params[..., 2:4]
    center = params[..., 4:6]
    radius = params[..., 6:7].clamp(min=1.0e-6)
    start_angle = _stable_vector_angle(start - center)
    end_angle = _stable_vector_angle(end - center)
    delta = torch.atan2(torch.sin(end_angle - start_angle), torch.cos(end_angle - start_angle))
    angle = start_angle.unsqueeze(-1) + steps.view(*([1] * (params.ndim - 1)), -1) * delta.unsqueeze(-1)
    unit = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
    return center.unsqueeze(-2) + radius.unsqueeze(-2) * unit


def sampled_curve_loss_and_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    param_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    curve_type_targets: torch.Tensor,
    curve_vocab: dict[str, int],
    *,
    num_samples: int = 16,
) -> tuple[torch.Tensor, dict[str, float]]:
    if pred.shape[-1] < 7 or target.shape[-1] < 7:
        zero = pred.float().sum() * 0.0
        return zero, {"sampled_curve_mae": 0.0}
    device = pred.device
    sample_count = max(2, int(num_samples))
    steps = torch.linspace(0.0, 1.0, sample_count, dtype=pred.dtype, device=device)
    angles = torch.linspace(0.0, math.tau, sample_count, dtype=pred.dtype, device=device)
    type_specs = [
        ("line", _curve_type_id(curve_vocab, "Line3D"), [0, 1, 2, 3], _sample_line_points),
        ("circle", _curve_type_id(curve_vocab, "Circle3D"), [4, 5, 6], _sample_circle_points),
        ("arc", _curve_type_id(curve_vocab, "Arc3D"), [0, 1, 2, 3, 4, 5, 6], _sample_arc_points),
        ("ellipse", _curve_type_id(curve_vocab, "Ellipse3D"), [4, 5, 6], _sample_circle_points),
    ]
    total_smooth = pred.float().sum() * 0.0
    total_abs = pred.float().sum() * 0.0
    total_count = pred.new_zeros(())
    metrics: dict[str, float] = {}
    for name, type_id, dims, sampler in type_specs:
        if type_id is None:
            metrics[f"sampled_curve_{name}_mae"] = 0.0
            metrics[f"sampled_curve_{name}_slot_count"] = 0.0
            continue
        dim_index = torch.tensor(dims, dtype=torch.long, device=device)
        type_mask = valid_mask.bool() & (curve_type_targets == type_id)
        type_param_mask = param_mask.index_select(-1, dim_index).all(dim=-1) & type_mask
        if not bool(type_param_mask.any().item()):
            metrics[f"sampled_curve_{name}_mae"] = 0.0
            metrics[f"sampled_curve_{name}_slot_count"] = 0.0
            continue
        if name in {"circle", "ellipse"}:
            pred_points = sampler(pred.float(), angles)
            target_points = sampler(target.float(), angles)
        else:
            pred_points = sampler(pred.float(), steps)
            target_points = sampler(target.float(), steps)
        point_mask = type_param_mask.unsqueeze(-1).unsqueeze(-1)
        smooth = F.smooth_l1_loss(pred_points, target_points, reduction="none")
        abs_err = (pred_points - target_points).abs()
        denom = point_mask.float().sum().clamp(min=1.0) * float(sample_count) * 2.0
        smooth_sum = (smooth * point_mask.float()).sum()
        type_loss = smooth_sum / denom
        type_mae = (abs_err * point_mask.float()).sum() / denom
        total_smooth = total_smooth + smooth_sum
        total_abs = total_abs + (abs_err * point_mask.float()).sum()
        total_count = total_count + point_mask.float().sum() * float(sample_count) * 2.0
        metrics[f"sampled_curve_{name}_mae"] = type_mae.detach().float().item()
        metrics[f"sampled_curve_{name}_slot_count"] = float(type_param_mask.float().sum().detach().item())
    metrics["sampled_curve_mae"] = (total_abs / total_count.clamp(min=1.0)).detach().float().item()
    return total_smooth / total_count.clamp(min=1.0), metrics


def feature_grammar_violation_loss_and_metrics(
    curve_type_logits: torch.Tensor | None,
    curve_type_targets: torch.Tensor,
    profile_curve_valid_mask: torch.Tensor,
    curve_vocab: dict[str, int],
    feature_illegal_slot_mask: Any = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    device = curve_type_targets.device
    if not isinstance(curve_type_logits, torch.Tensor):
        return torch.zeros((), dtype=torch.float32, device=device), {
            "feature_grammar_violation": 0.0,
            "feature_illegal_slot_rate": 0.0,
        }
    allowed_ids = [
        idx
        for idx in (
            _curve_type_id(curve_vocab, "Line3D"),
            _curve_type_id(curve_vocab, "Circle3D"),
            _curve_type_id(curve_vocab, "Arc3D"),
            _curve_type_id(curve_vocab, "Ellipse3D"),
        )
        if idx is not None and idx < curve_type_logits.shape[-1]
    ]
    if not allowed_ids:
        zero = curve_type_logits.float().sum() * 0.0
        return zero, {"feature_grammar_violation": 0.0, "feature_illegal_slot_rate": 0.0}
    probs = torch.softmax(curve_type_logits.float(), dim=-1)
    allowed_mass = probs[..., allowed_ids].sum(dim=-1).clamp(min=1.0e-8)
    mask_f = profile_curve_valid_mask.float()
    loss = ((-allowed_mass.log()) * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    if isinstance(feature_illegal_slot_mask, torch.Tensor):
        illegal_rate = (
            (feature_illegal_slot_mask.bool().float() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        )
    else:
        pred = curve_type_logits.float().argmax(dim=-1)
        allowed = torch.zeros_like(pred, dtype=torch.bool)
        for idx in allowed_ids:
            allowed = allowed | (pred == idx)
        illegal_rate = ((~allowed).float() * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    return loss, {
        "feature_grammar_violation": loss.detach().float().item(),
        "feature_illegal_slot_rate": illegal_rate.detach().float().item(),
        "feature_allowed_type_mass": ((allowed_mass * mask_f).sum() / mask_f.sum().clamp(min=1.0)).detach().float().item(),
    }


def curriculum_epoch_index(epoch: int) -> int:
    return max(0, epoch - 1)


def active_curriculum_stage(
    curriculum_cfg: dict[str, Any],
    epoch: int,
    global_step: int = 0,
) -> dict[str, Any] | None:
    """Resolve a curriculum stage by epoch (legacy) or optimizer step (V5)."""

    if not bool(curriculum_cfg.get("enabled", False)):
        return None
    unit = str(curriculum_cfg.get("unit", "epoch")).lower()
    if unit in {"optimizer_step", "optimizer_steps", "step", "steps"}:
        position = max(0, int(global_step))
        bounds_key = "steps"
    elif unit in {"epoch", "epochs"}:
        position = curriculum_epoch_index(epoch)
        bounds_key = "epochs"
    else:
        raise ValueError(
            f"Unsupported curriculum.unit={unit!r}; expected 'epoch' or 'optimizer_step'."
        )
    for index, raw_stage in enumerate(curriculum_cfg.get("stages") or []):
        bounds = raw_stage.get(bounds_key) or []
        if len(bounds) != 2:
            continue
        start = int(bounds[0] or 0)
        end = bounds[1]
        if position >= start and (end is None or position < int(end)):
            stage = dict(raw_stage)
            stage["_index"] = index + 1
            stage["_unit"] = unit
            stage["_position"] = position
            return stage
    return None


def _zero_trainable_loss_weights(cfg: dict[str, Any]) -> None:
    for key in (
        "classification",
        "theta",
        "geometry",
        "profile_bbox_prior",
        "profile_bbox_final",
        "profile_bbox_token_ce",
        "count_cls",
        "count_valid_consistency",
        "profile_curve_type",
        "profile_curve_outer",
        "profile_curve_params",
        "profile_curve_params_local",
        "profile_curve_params_normalized",
        "profile_curve_params_relative",
        "curve_valid",
        "curve_loop_id",
        "sketch_basis_constraint",
        "moe_load_balance",
        "loop_closure",
        "endpoint_connection",
        "bbox_curve_consistency",
        "curve_implied_bbox_consistency",
        "profile_embedding",
        "profile_structured_embedding",
        "profile_encoder_reconstruction",
        "bbox_embedding",
        "bbox_encoder_reconstruction",
        "profile_curve_relative_token_ce",
        "profile_geometry_code_ce",
        "profile_geometry_vq",
        "profile_geometry_reconstruction",
        "profile_geometry_decoded",
        "typed_discrete_reconstruction",
        "typed_discrete_token_alignment",
        "typed_topology_reconstruction",
        "typed_topology_token_alignment",
        "typed_continuous_code_ce",
        "typed_continuous_vq",
        "typed_continuous_reconstruction",
        "typed_continuous_decoded",
        "loss_same_loop",
        "loss_same_loop_symmetry",
        "loss_next_curve",
        "loss_endpoint_connection",
        "loss_loop_closure",
        "loss_bbox_non_worse",
        "loss_bbox_residual_reg",
        "loss_bbox_order",
        "loss_curve_relative",
        "loss_sampled_curve",
        "feature_step_geometry_constraint",
        "feature_line_params",
        "feature_circle_params",
        "feature_arc_params",
        "feature_ellipse_params",
        "feature_bbox_from_curves",
        "feature_profile_closed",
        "feature_grammar_violation",
        "pure_action",
        "pure_topology",
        "pure_structure",
        "pure_codebook",
        "pure_geometry_code",
        "pure_grammar",
    ):
        cfg[key] = 0.0


def apply_training_phase_loss_config(cfg: dict[str, Any]) -> dict[str, Any]:
    phase = str(cfg.get("_training_phase", "train_mapper"))
    if phase == "pretrain_discrete_tokenizer":
        _zero_trainable_loss_weights(cfg)
        cfg["typed_discrete_reconstruction"] = 1.0
    elif phase == "pretrain_topology_tokenizer":
        _zero_trainable_loss_weights(cfg)
        cfg["typed_topology_reconstruction"] = 1.0
    elif phase == "pretrain_continuous_tokenizer":
        _zero_trainable_loss_weights(cfg)
        cfg["typed_continuous_vq"] = float(cfg.get("typed_continuous_pretrain_vq", 0.1))
        cfg["typed_continuous_reconstruction"] = 1.0
    return cfg


def effective_loss_config(
    loss_cfg: dict[str, Any],
    curriculum_cfg: dict[str, Any],
    epoch: int,
    global_step: int = 0,
) -> dict[str, Any]:
    cfg = copy.deepcopy(loss_cfg)
    stage = active_curriculum_stage(curriculum_cfg, epoch, global_step)
    if stage is None:
        return apply_training_phase_loss_config(cfg)
    aliases = {
        "bbox_prior": "profile_bbox_prior",
        "bbox_final": "profile_bbox_final",
        "bbox_residual": "profile_bbox_final",
        "count": "count_cls",
        "sketch_plane": "sketch_basis_constraint",
        "sketch_basis": "sketch_basis_constraint",
        "curve_param": "profile_curve_params_local",
    }
    for key, value in (stage.get("weights") or {}).items():
        if key == "all":
            continue
        if key == "operation_head":
            cfg.setdefault("heads", {})
            cfg["heads"]["operation"] = float(value)
            continue
        cfg[aliases.get(key, key)] = float(value)
    for key, value in (stage.get("controls") or {}).items():
        cfg[key] = value
    cfg["_curriculum_stage"] = str(stage.get("name", "unknown"))
    cfg["_curriculum_stage_index"] = float(stage.get("_index", 0))
    cfg["_curriculum_unit"] = str(stage.get("_unit", curriculum_cfg.get("unit", "epoch")))
    cfg["_curriculum_position"] = float(stage.get("_position", global_step))
    return apply_training_phase_loss_config(cfg)


def sketch_basis_constraint(
    predicted_geometry: torch.Tensor,
    geometry_mask: torch.Tensor,
    geometry_keys: list[str],
) -> torch.Tensor:
    indices = [geometry_keys.index(key) for key in SKETCH_BASIS_KEYS[3:]]
    mask_indices = [geometry_keys.index(key) for key in SKETCH_BASIS_KEYS]
    basis = predicted_geometry[:, indices]
    valid = geometry_mask[:, mask_indices].all(dim=-1)
    return SketchBasisConstraintLoss()(basis, valid)


def labels_to_device(batch: dict[str, Any], vocab: dict[str, dict[str, int]], device: torch.device) -> dict[str, torch.Tensor]:
    labels: dict[str, torch.Tensor] = {}
    for key in CLASS_KEYS:
        mapping = vocab[key]
        unknown = mapping[UNKNOWN_LABEL]
        ids = [mapping.get(normalize_label(value), unknown) for value in batch[key]]
        labels[key] = torch.tensor(ids, dtype=torch.long, device=device)
    return labels


def curve_labels_to_device(
    batch: dict[str, Any],
    curve_vocab: dict[str, dict[str, int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    type_mapping = curve_vocab["type"]
    outer_mapping = curve_vocab["outer"]
    none_type = type_mapping.get("<none>", 0)
    none_outer = outer_mapping.get("<none>", 0)
    type_ids = [
        [type_mapping.get(str(value), none_type) for value in row]
        for row in batch["profile_curve_types"]
    ]
    outer_ids = [
        [outer_mapping.get(str(value), none_outer) for value in row]
        for row in batch["profile_curve_outer"]
    ]
    return (
        torch.tensor(type_ids, dtype=torch.long, device=device),
        torch.tensor(outer_ids, dtype=torch.long, device=device),
    )


def _reconstruction_weight(weights: dict[str, Any], key: str, default: float) -> float:
    return float(weights.get(key, default))


def profile_encoder_reconstruction_loss_and_metrics(
    profile_outputs: dict[str, torch.Tensor],
    *,
    profile_bbox_local: torch.Tensor,
    profile_bbox_local_mask: torch.Tensor,
    profile_curve_params_local: torch.Tensor,
    profile_curve_param_local_mask: torch.Tensor,
    curve_type_targets: torch.Tensor,
    curve_outer_targets: torch.Tensor,
    profile_curve_valid_mask: torch.Tensor,
    profile_curve_loop_id: torch.Tensor,
    profile_curve_loop_id_mask: torch.Tensor,
    count_classes: torch.Tensor,
    count_mask: torch.Tensor,
    weights: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or {}
    device = profile_bbox_local.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    total = zero
    metrics: dict[str, float] = {}

    bbox_loss = zero
    bbox_pred = profile_outputs.get("bbox_local")
    if isinstance(bbox_pred, torch.Tensor):
        bbox_loss = masked_smooth_l1(bbox_pred.float(), profile_bbox_local.float(), profile_bbox_local_mask)
        total = add_active_weighted_loss(total, bbox_loss, _reconstruction_weight(weights, "bbox", 1.0), name="profile_encoder.bbox")
    metrics["profile_encoder_bbox_smooth_l1"] = bbox_loss.detach().float().item()

    curve_local_loss = zero
    curve_local_pred = profile_outputs.get("curve_params_local")
    if isinstance(curve_local_pred, torch.Tensor):
        curve_local_loss = masked_smooth_l1(
            curve_local_pred.float(),
            profile_curve_params_local.float(),
            profile_curve_param_local_mask,
        )
        total = add_active_weighted_loss(total, curve_local_loss, _reconstruction_weight(weights, "curve_params_local", 1.0), name="profile_encoder.curve_params_local")
    metrics["profile_encoder_curve_local_smooth_l1"] = curve_local_loss.detach().float().item()

    type_loss = zero
    type_acc = zero
    type_logits = profile_outputs.get("curve_type_logits")
    if isinstance(type_logits, torch.Tensor):
        type_loss = F.cross_entropy(
            type_logits.float().reshape(-1, type_logits.shape[-1]),
            curve_type_targets.reshape(-1),
        )
        type_acc = (type_logits.float().argmax(dim=-1) == curve_type_targets).float().mean()
        total = add_active_weighted_loss(total, type_loss, _reconstruction_weight(weights, "curve_type", 0.5), name="profile_encoder.curve_type")
    metrics["profile_encoder_type_ce"] = type_loss.detach().float().item()
    metrics["profile_encoder_type_acc"] = type_acc.detach().float().item()

    outer_loss = zero
    outer_acc = zero
    outer_logits = profile_outputs.get("curve_outer_logits")
    if isinstance(outer_logits, torch.Tensor):
        outer_loss = F.cross_entropy(
            outer_logits.float().reshape(-1, outer_logits.shape[-1]),
            curve_outer_targets.reshape(-1),
        )
        outer_acc = (outer_logits.float().argmax(dim=-1) == curve_outer_targets).float().mean()
        total = add_active_weighted_loss(total, outer_loss, _reconstruction_weight(weights, "curve_outer", 0.25), name="profile_encoder.curve_outer")
    metrics["profile_encoder_outer_ce"] = outer_loss.detach().float().item()
    metrics["profile_encoder_outer_acc"] = outer_acc.detach().float().item()

    valid_loss = zero
    valid_acc = zero
    valid_logits = profile_outputs.get("curve_valid_logits")
    if isinstance(valid_logits, torch.Tensor):
        valid_loss = F.binary_cross_entropy_with_logits(valid_logits.float(), profile_curve_valid_mask.float())
        valid_acc = ((valid_logits.float() > 0.0) == profile_curve_valid_mask).float().mean()
        total = add_active_weighted_loss(total, valid_loss, _reconstruction_weight(weights, "curve_valid", 0.5), name="profile_encoder.curve_valid")
    metrics["profile_encoder_valid_bce"] = valid_loss.detach().float().item()
    metrics["profile_encoder_valid_acc"] = valid_acc.detach().float().item()

    loop_loss = zero
    loop_acc = zero
    loop_logits = profile_outputs.get("curve_loop_id_logits")
    if isinstance(loop_logits, torch.Tensor):
        loop_targets = profile_curve_loop_id.clamp(max=loop_logits.shape[-1] - 1)
        loop_mask_f = profile_curve_loop_id_mask.float()
        loop_ce = F.cross_entropy(
            loop_logits.float().reshape(-1, loop_logits.shape[-1]),
            loop_targets.reshape(-1),
            reduction="none",
        ).reshape_as(loop_targets)
        loop_loss = (loop_ce * loop_mask_f).sum() / loop_mask_f.sum().clamp(min=1.0)
        loop_acc = (
            ((loop_logits.float().argmax(dim=-1) == loop_targets).float() * loop_mask_f).sum()
            / loop_mask_f.sum().clamp(min=1.0)
        )
        total = add_active_weighted_loss(total, loop_loss, _reconstruction_weight(weights, "curve_loop_id", 0.25), name="profile_encoder.curve_loop_id")
    metrics["profile_encoder_loop_ce"] = loop_loss.detach().float().item()
    metrics["profile_encoder_loop_acc"] = loop_acc.detach().float().item()

    count_loss = zero
    count_acc = zero
    count_logits = profile_outputs.get("count_logits")
    if isinstance(count_logits, torch.Tensor):
        count_mask_f = count_mask.float()
        count_ce = F.cross_entropy(
            count_logits.float().reshape(-1, count_logits.shape[-1]),
            count_classes.reshape(-1),
            reduction="none",
        ).reshape_as(count_classes)
        count_loss = (count_ce * count_mask_f).sum() / count_mask_f.sum().clamp(min=1.0)
        count_acc = (
            ((count_logits.float().argmax(dim=-1) == count_classes).float() * count_mask_f).sum()
            / count_mask_f.sum().clamp(min=1.0)
        )
        total = add_active_weighted_loss(total, count_loss, _reconstruction_weight(weights, "count", 0.5), name="profile_encoder.count")
    metrics["profile_encoder_count_ce"] = count_loss.detach().float().item()
    metrics["profile_encoder_count_acc"] = count_acc.detach().float().item()
    metrics["profile_encoder_recon"] = total.detach().float().item()
    return total, metrics


def bbox_encoder_reconstruction_loss_and_metrics(
    bbox_outputs: dict[str, torch.Tensor],
    *,
    profile_bbox_local: torch.Tensor,
    profile_bbox_local_mask: torch.Tensor,
    count_classes: torch.Tensor,
    count_mask: torch.Tensor,
    weights: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or {}
    device = profile_bbox_local.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    total = zero
    metrics: dict[str, float] = {}

    bbox_loss = zero
    bbox_pred = bbox_outputs.get("bbox_local")
    if isinstance(bbox_pred, torch.Tensor):
        bbox_loss = masked_smooth_l1(bbox_pred.float(), profile_bbox_local.float(), profile_bbox_local_mask)
        total = add_active_weighted_loss(total, bbox_loss, _reconstruction_weight(weights, "bbox", 1.0), name="bbox_encoder.bbox")
    metrics["bbox_encoder_bbox_smooth_l1"] = bbox_loss.detach().float().item()

    count_loss = zero
    count_acc = zero
    count_logits = bbox_outputs.get("count_logits")
    if isinstance(count_logits, torch.Tensor):
        count_mask_f = count_mask.float()
        count_ce = F.cross_entropy(
            count_logits.float().reshape(-1, count_logits.shape[-1]),
            count_classes.reshape(-1),
            reduction="none",
        ).reshape_as(count_classes)
        count_loss = (count_ce * count_mask_f).sum() / count_mask_f.sum().clamp(min=1.0)
        count_acc = (
            ((count_logits.float().argmax(dim=-1) == count_classes).float() * count_mask_f).sum()
            / count_mask_f.sum().clamp(min=1.0)
        )
        total = add_active_weighted_loss(total, count_loss, _reconstruction_weight(weights, "count", 0.25), name="bbox_encoder.count")
    metrics["bbox_encoder_count_ce"] = count_loss.detach().float().item()
    metrics["bbox_encoder_count_acc"] = count_acc.detach().float().item()
    metrics["bbox_encoder_recon"] = total.detach().float().item()
    return total, metrics


def profile_geometry_code_loss_and_metrics(
    code_logits: torch.Tensor,
    code_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Non-finite logits are intentionally not rewritten; CE will become non-finite
    # and the synchronized loss guard will stop every rank.
    num_bins = code_logits.shape[-1]
    loss = F.cross_entropy(
        code_logits.float().reshape(-1, num_bins),
        code_indices.long().reshape(-1),
    )
    acc = (code_logits.float().argmax(dim=-1) == code_indices.long()).float().mean()
    return loss, acc


def profile_geometry_geometry_loss_and_metrics(
    *,
    prefix: str,
    bbox_pred: torch.Tensor | None,
    curve_pred: torch.Tensor | None,
    profile_bbox_local: torch.Tensor,
    profile_bbox_local_mask: torch.Tensor,
    profile_curve_params_local: torch.Tensor,
    profile_curve_param_local_mask: torch.Tensor,
    weights: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or {}
    device = profile_bbox_local.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    total = zero
    metrics: dict[str, float] = {}

    bbox_loss = zero
    bbox_mae = zero
    if isinstance(bbox_pred, torch.Tensor):
        bbox_loss = masked_smooth_l1(bbox_pred.float(), profile_bbox_local.float(), profile_bbox_local_mask)
        bbox_mae = masked_mae(bbox_pred.float(), profile_bbox_local.float(), profile_bbox_local_mask)
        total = add_active_weighted_loss(total, bbox_loss, _reconstruction_weight(weights, "bbox", 1.0), name=f"{prefix}.bbox")
    metrics[f"{prefix}_bbox_smooth_l1"] = bbox_loss.detach().float().item()
    metrics[f"{prefix}_bbox_mae"] = bbox_mae.detach().float().item()

    curve_loss = zero
    curve_mae = zero
    if isinstance(curve_pred, torch.Tensor):
        curve_loss = masked_smooth_l1(
            curve_pred.float(),
            profile_curve_params_local.float(),
            profile_curve_param_local_mask,
        )
        curve_mae = masked_mae(
            curve_pred.float(),
            profile_curve_params_local.float(),
            profile_curve_param_local_mask,
        )
        total = add_active_weighted_loss(total, curve_loss, _reconstruction_weight(weights, "curve_params_local", 1.0), name=f"{prefix}.curve_params_local")
    metrics[f"{prefix}_curve_smooth_l1"] = curve_loss.detach().float().item()
    metrics[f"{prefix}_curve_mae"] = curve_mae.detach().float().item()
    metrics[prefix] = total.detach().float().item()
    return total, metrics


def typed_discrete_reconstruction_loss_and_metrics(
    *,
    typed_outputs: dict[str, Any],
    class_targets: dict[str, torch.Tensor],
    vocab: dict[str, dict[str, int]],
    loss_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = typed_outputs.get("logits")
    if not isinstance(logits, dict):
        device = next(iter(class_targets.values())).device
        return torch.zeros((), dtype=torch.float32, device=device), {}
    device = next(iter(class_targets.values())).device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    total = zero
    metrics: dict[str, float] = {}
    head_weights = loss_cfg.get("typed_discrete_heads", loss_cfg.get("heads", {}))
    focal_gamma = float(loss_cfg.get("classification_focal_gamma", loss_cfg.get("focal_gamma", 0.0)))
    for key in CLASS_KEYS:
        pred = logits.get(key)
        if not isinstance(pred, torch.Tensor):
            continue
        ce = classification_ce(pred.float(), class_targets[key], focal_gamma, class_weight_tensor(key, vocab, loss_cfg, device))
        acc = (pred.float().argmax(dim=-1) == class_targets[key]).float().mean()
        total = add_active_weighted_loss(total, ce, float(head_weights.get(key, 1.0)), name=f"typed_discrete.{key}")
        metrics[f"typed_discrete_{key}_ce"] = ce.detach().float().item()
        metrics[f"typed_discrete_{key}_acc"] = acc.detach().float().item()
    metrics["typed_discrete_reconstruction"] = total.detach().float().item()
    return total, metrics


def typed_topology_reconstruction_loss_and_metrics(
    *,
    typed_outputs: dict[str, torch.Tensor],
    count_classes: torch.Tensor,
    count_mask: torch.Tensor,
    curve_type_targets: torch.Tensor,
    curve_outer_targets: torch.Tensor,
    curve_valid_mask: torch.Tensor,
    curve_loop_id: torch.Tensor,
    curve_loop_id_mask: torch.Tensor,
    weights: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or {}
    device = count_classes.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    total = zero
    metrics: dict[str, float] = {}

    count_loss = count_acc = zero
    count_logits = typed_outputs.get("count_logits")
    if isinstance(count_logits, torch.Tensor):
        count_mask_f = count_mask.float()
        count_ce = F.cross_entropy(
            count_logits.float().reshape(-1, count_logits.shape[-1]),
            count_classes.reshape(-1),
            reduction="none",
        ).reshape_as(count_classes)
        count_loss = (count_ce * count_mask_f).sum() / count_mask_f.sum().clamp(min=1.0)
        count_acc = (
            ((count_logits.float().argmax(dim=-1) == count_classes).float() * count_mask_f).sum()
            / count_mask_f.sum().clamp(min=1.0)
        )
        total = add_active_weighted_loss(total, count_loss, _reconstruction_weight(weights, "count", 1.0), name="typed_topology.count")
    metrics["typed_topology_count_ce"] = count_loss.detach().float().item()
    metrics["typed_topology_count_acc"] = count_acc.detach().float().item()

    valid_mask_f = curve_valid_mask.float()
    type_loss = type_acc = zero
    type_logits = typed_outputs.get("curve_type_logits")
    if isinstance(type_logits, torch.Tensor):
        type_ce = F.cross_entropy(
            type_logits.float().reshape(-1, type_logits.shape[-1]),
            curve_type_targets.reshape(-1),
            reduction="none",
        ).reshape_as(curve_type_targets)
        type_loss = (type_ce * valid_mask_f).sum() / valid_mask_f.sum().clamp(min=1.0)
        type_acc = (
            ((type_logits.float().argmax(dim=-1) == curve_type_targets).float() * valid_mask_f).sum()
            / valid_mask_f.sum().clamp(min=1.0)
        )
        total = add_active_weighted_loss(total, type_loss, _reconstruction_weight(weights, "curve_type", 1.0), name="typed_topology.curve_type")
    metrics["typed_topology_curve_type_ce"] = type_loss.detach().float().item()
    metrics["typed_topology_curve_type_acc"] = type_acc.detach().float().item()

    outer_loss = outer_acc = zero
    outer_logits = typed_outputs.get("curve_outer_logits")
    if isinstance(outer_logits, torch.Tensor):
        outer_ce = F.cross_entropy(
            outer_logits.float().reshape(-1, outer_logits.shape[-1]),
            curve_outer_targets.reshape(-1),
            reduction="none",
        ).reshape_as(curve_outer_targets)
        outer_loss = (outer_ce * valid_mask_f).sum() / valid_mask_f.sum().clamp(min=1.0)
        outer_acc = (
            ((outer_logits.float().argmax(dim=-1) == curve_outer_targets).float() * valid_mask_f).sum()
            / valid_mask_f.sum().clamp(min=1.0)
        )
        total = add_active_weighted_loss(total, outer_loss, _reconstruction_weight(weights, "curve_outer", 0.5), name="typed_topology.curve_outer")
    metrics["typed_topology_curve_outer_ce"] = outer_loss.detach().float().item()
    metrics["typed_topology_curve_outer_acc"] = outer_acc.detach().float().item()

    valid_loss = valid_acc = zero
    valid_logits = typed_outputs.get("curve_valid_logits")
    if isinstance(valid_logits, torch.Tensor):
        valid_target = curve_valid_mask.float()
        valid_loss = F.binary_cross_entropy_with_logits(valid_logits.float(), valid_target)
        valid_acc = ((valid_logits.float() > 0.0) == curve_valid_mask.bool()).float().mean()
        total = add_active_weighted_loss(total, valid_loss, _reconstruction_weight(weights, "curve_valid", 1.0), name="typed_topology.curve_valid")
    metrics["typed_topology_curve_valid_bce"] = valid_loss.detach().float().item()
    metrics["typed_topology_curve_valid_acc"] = valid_acc.detach().float().item()

    loop_loss = loop_acc = zero
    loop_logits = typed_outputs.get("curve_loop_id_logits")
    if isinstance(loop_logits, torch.Tensor):
        loop_mask_f = curve_loop_id_mask.float()
        loop_ce = F.cross_entropy(
            loop_logits.float().reshape(-1, loop_logits.shape[-1]),
            curve_loop_id.reshape(-1).clamp(min=0, max=loop_logits.shape[-1] - 1),
            reduction="none",
        ).reshape_as(curve_loop_id)
        loop_loss = (loop_ce * loop_mask_f).sum() / loop_mask_f.sum().clamp(min=1.0)
        loop_acc = (
            ((loop_logits.float().argmax(dim=-1) == curve_loop_id).float() * loop_mask_f).sum()
            / loop_mask_f.sum().clamp(min=1.0)
        )
        total = add_active_weighted_loss(total, loop_loss, _reconstruction_weight(weights, "curve_loop_id", 0.5), name="typed_topology.curve_loop_id")
    metrics["typed_topology_curve_loop_ce"] = loop_loss.detach().float().item()
    metrics["typed_topology_curve_loop_acc"] = loop_acc.detach().float().item()
    metrics["typed_topology_reconstruction"] = total.detach().float().item()
    return total, metrics


def typed_continuous_reconstruction_loss_and_metrics(
    *,
    prefix: str,
    typed_outputs: dict[str, torch.Tensor],
    theta: torch.Tensor,
    theta_mask: torch.Tensor,
    sketch: torch.Tensor,
    sketch_mask: torch.Tensor,
    profile_bbox_local: torch.Tensor,
    profile_bbox_local_mask: torch.Tensor,
    profile_curve_params_local: torch.Tensor,
    profile_curve_param_local_mask: torch.Tensor,
    weights: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or {}
    device = theta.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    total = zero
    metrics: dict[str, float] = {}

    theta_loss = theta_mae = zero
    theta_pred = typed_outputs.get("theta")
    if isinstance(theta_pred, torch.Tensor):
        theta_loss = masked_smooth_l1(theta_pred.float(), theta.float(), theta_mask)
        theta_mae = masked_mae(theta_pred.float(), theta.float(), theta_mask)
        total = add_active_weighted_loss(total, theta_loss, _reconstruction_weight(weights, "theta", 0.5), name=f"{prefix}.theta")
    metrics[f"{prefix}_theta_smooth_l1"] = theta_loss.detach().float().item()
    metrics[f"{prefix}_theta_mae"] = theta_mae.detach().float().item()

    sketch_loss = sketch_mae = zero
    sketch_pred = typed_outputs.get("sketch")
    if isinstance(sketch_pred, torch.Tensor):
        sketch_loss = masked_smooth_l1(sketch_pred.float(), sketch.float(), sketch_mask)
        sketch_mae = masked_mae(sketch_pred.float(), sketch.float(), sketch_mask)
        total = add_active_weighted_loss(total, sketch_loss, _reconstruction_weight(weights, "sketch", 0.5), name=f"{prefix}.sketch")
    metrics[f"{prefix}_sketch_smooth_l1"] = sketch_loss.detach().float().item()
    metrics[f"{prefix}_sketch_mae"] = sketch_mae.detach().float().item()

    bbox_loss = bbox_mae = zero
    bbox_pred = typed_outputs.get("bbox_local")
    if isinstance(bbox_pred, torch.Tensor):
        bbox_loss = masked_smooth_l1(bbox_pred.float(), profile_bbox_local.float(), profile_bbox_local_mask)
        bbox_mae = masked_mae(bbox_pred.float(), profile_bbox_local.float(), profile_bbox_local_mask)
        total = add_active_weighted_loss(total, bbox_loss, _reconstruction_weight(weights, "bbox", 1.0), name=f"{prefix}.bbox")
    metrics[f"{prefix}_bbox_smooth_l1"] = bbox_loss.detach().float().item()
    metrics[f"{prefix}_bbox_mae"] = bbox_mae.detach().float().item()

    curve_loss = curve_mae = zero
    curve_pred = typed_outputs.get("curve_params_local")
    if isinstance(curve_pred, torch.Tensor):
        curve_loss = masked_smooth_l1(curve_pred.float(), profile_curve_params_local.float(), profile_curve_param_local_mask)
        curve_mae = masked_mae(curve_pred.float(), profile_curve_params_local.float(), profile_curve_param_local_mask)
        total = add_active_weighted_loss(total, curve_loss, _reconstruction_weight(weights, "curve_params_local", 1.0), name=f"{prefix}.curve_params_local")
    metrics[f"{prefix}_curve_smooth_l1"] = curve_loss.detach().float().item()
    metrics[f"{prefix}_curve_mae"] = curve_mae.detach().float().item()
    metrics[prefix] = total.detach().float().item()
    return total, metrics


def embedding_alignment_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    cosine_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_f = pred.float()
    target_f = target.float()
    if mask is None:
        smooth = F.smooth_l1_loss(pred_f, target_f)
        cosine = 1.0 - F.cosine_similarity(pred_f, target_f, dim=-1).mean()
        combined = add_active_weighted_loss(smooth, cosine, cosine_weight, name="embedding.cosine")
        return combined, smooth, cosine

    mask_f = mask.float()
    smooth_per_token = F.smooth_l1_loss(pred_f, target_f, reduction="none").mean(dim=-1)
    cosine_per_token = 1.0 - F.cosine_similarity(pred_f, target_f, dim=-1)
    denom = mask_f.sum().clamp(min=1.0)
    smooth = (smooth_per_token * mask_f).sum() / denom
    cosine = (cosine_per_token * mask_f).sum() / denom
    combined = add_active_weighted_loss(smooth, cosine, cosine_weight, name="embedding.cosine")
    return combined, smooth, cosine


def profile_structured_embedding_loss_and_metrics(
    *,
    profile_outputs: dict[str, torch.Tensor],
    bbox_pred: torch.Tensor | None,
    count_pred: torch.Tensor | None,
    curve_pred: torch.Tensor | None,
    curve_valid_mask: torch.Tensor,
    loss_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    device = curve_valid_mask.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    total = zero
    metrics: dict[str, float] = {}
    cosine_weight = float(loss_cfg.get("profile_structured_embedding_cosine_weight", 0.25))
    bbox_weight = float(loss_cfg.get("profile_structured_bbox_weight", 1.0))
    count_weight = float(loss_cfg.get("profile_structured_count_weight", 0.5))
    curve_weight = float(loss_cfg.get("profile_structured_curve_weight", 1.0))

    bbox_loss = bbox_smooth = bbox_cosine = zero
    bbox_target = profile_outputs.get("bbox_token_embedding")
    if isinstance(bbox_pred, torch.Tensor) and isinstance(bbox_target, torch.Tensor):
        bbox_loss, bbox_smooth, bbox_cosine = embedding_alignment_loss(
            bbox_pred,
            bbox_target,
            cosine_weight=cosine_weight,
        )
        total = add_active_weighted_loss(total, bbox_loss, bbox_weight, name="profile_structured.bbox")
    metrics["profile_structured_bbox_loss"] = bbox_loss.detach().float().item()
    metrics["profile_structured_bbox_smooth_l1"] = bbox_smooth.detach().float().item()
    metrics["profile_structured_bbox_cosine"] = bbox_cosine.detach().float().item()

    count_loss = count_smooth = count_cosine = zero
    count_target = profile_outputs.get("count_token_embedding")
    if isinstance(count_pred, torch.Tensor) and isinstance(count_target, torch.Tensor):
        count_loss, count_smooth, count_cosine = embedding_alignment_loss(
            count_pred,
            count_target,
            cosine_weight=cosine_weight,
        )
        total = add_active_weighted_loss(total, count_loss, count_weight, name="profile_structured.count")
    metrics["profile_structured_count_loss"] = count_loss.detach().float().item()
    metrics["profile_structured_count_smooth_l1"] = count_smooth.detach().float().item()
    metrics["profile_structured_count_cosine"] = count_cosine.detach().float().item()

    curve_loss = curve_smooth = curve_cosine = zero
    curve_target = profile_outputs.get("curve_token_embeddings")
    if isinstance(curve_pred, torch.Tensor) and isinstance(curve_target, torch.Tensor):
        curve_loss, curve_smooth, curve_cosine = embedding_alignment_loss(
            curve_pred,
            curve_target,
            mask=curve_valid_mask,
            cosine_weight=cosine_weight,
        )
        total = add_active_weighted_loss(total, curve_loss, curve_weight, name="profile_structured.curve")
    metrics["profile_structured_curve_loss"] = curve_loss.detach().float().item()
    metrics["profile_structured_curve_smooth_l1"] = curve_smooth.detach().float().item()
    metrics["profile_structured_curve_cosine"] = curve_cosine.detach().float().item()
    metrics["profile_structured_embedding_loss"] = total.detach().float().item()
    return total, metrics


class MetricsLogger:
    def __init__(
        self,
        log_dir: Path,
        *,
        run_id: str,
        tensorboard_enabled: bool = False,
        tensorboard_dir: Path | None = None,
    ) -> None:
        self.schema_version = "inverse-dynamics-metrics-v6"
        self.run_id = str(run_id)
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "metrics.jsonl"
        self.csv_path = self.log_dir / "metrics.csv"
        self.key_jsonl_path = self.log_dir / "key_metrics.jsonl"
        self.key_csv_path = self.log_dir / "key_metrics.csv"
        self.tensorboard_dir = tensorboard_dir or (self.log_dir / "tensorboard")
        self.writer = None
        if tensorboard_enabled:
            if SummaryWriter is None:
                print("warning: tensorboard is enabled but torch.utils.tensorboard is unavailable")
            else:
                self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
                self.writer = SummaryWriter(log_dir=str(self.tensorboard_dir))
        self.key_fieldnames = [
            "schema_version",
            "run_id",
            "record_type",
            "epoch",
            "step",
            "split",
            "stage/curriculum_stage",
            "loss/pure_total",
            "loss/pure_action",
            "loss/pure_topology",
            "loss/pure_structure",
            "loss/pure_codebook",
            "loss/pure_geometry_code",
            "loss/typed_fsq_code_ce",
            "metric/typed_fsq_code_acc",
            "metric/typed_fsq_target_global_active_ratio",
            "metric/typed_fsq_pred_global_active_ratio",
            "loss/pure_grammar",
            "runtime/lr",
            "runtime/grad_norm",
            "runtime/grad_clip_coefficient",
            "runtime/grad_was_clipped",
            "runtime/gpu_memory_gb",
            "runtime/trainable_params_m",
        ]
        self.fieldnames = (
            [
                "schema_version",
                "run_id",
                "record_type",
                "epoch",
                "step",
                "split",
                "total",
                "weighted_total",
                "pure_total",
                "pure_action",
                "pure_topology",
                "pure_structure",
                "pure_codebook",
                "pure_geometry_code",
                "pure_grammar",
                "pure_groups_enabled",
                "curriculum_position",
                "classification",
                "theta_smooth_l1",
                "theta_mae",
                "geometry_smooth_l1",
                "geometry_mae",
                "profile_bbox_prior_smooth_l1",
                "profile_bbox_prior_mae",
                "profile_bbox_final_smooth_l1",
                "profile_bbox_final_mae",
                "profile_bbox_anchor_mae",
                "profile_bbox_calculated_mae",
                "profile_bbox_center_size_prior_smooth_l1",
                "profile_bbox_center_size_prior_mae",
                "profile_bbox_center_size_final_smooth_l1",
                "profile_bbox_center_size_final_mae",
                "profile_bbox_token_ce",
                "profile_bbox_token_acc",
                "profile_bbox_token_bin_mae",
                "count_cls",
                "count_valid_consistency",
                "valid_count_mae",
                "profile_curve_type_ce",
                "profile_curve_type_acc",
                "profile_curve_outer_ce",
                "profile_curve_outer_acc",
                "curve_valid_bce",
                "curve_valid_acc",
                "curve_valid_pred_positive_rate",
                "curve_valid_target_positive_rate",
                "curve_valid_positive_precision",
                "curve_valid_positive_recall",
                "curve_valid_negative_recall",
                "curve_valid_positive_f1",
                "curve_valid_logits_std",
                "curve_valid_zero_logits_fraction",
                "curve_loop_id_ce",
                "curve_loop_id_acc",
                "moe_load_balance",
                "plane_usage_entropy",
                "plane_max_usage",
                "profile_range_usage_entropy",
                "profile_range_max_usage",
                "operation_usage_entropy",
                "operation_max_usage",
                "action_type_usage_entropy",
                "action_type_max_usage",
                "action_type_gt_route_rate",
                "action_type_pred_max_share",
                "action_type_pred_index0_share",
                "action_type_pred_entropy",
                "action_type_pred_entropy_normalized",
                "action_type_predictive_entropy",
                "action_type_logits_std",
                "action_type_zero_logits_row_fraction",
                "operation_pred_max_share",
                "operation_pred_index0_share",
                "operation_pred_entropy",
                "operation_pred_entropy_normalized",
                "operation_predictive_entropy",
                "operation_logits_std",
                "operation_zero_logits_row_fraction",
                "operation_macro_recall",
                "operation_macro_f1",
                "operation_target_active_classes",
                "operation_pred_active_classes",
                "action_type_intent_token_norm",
                "intent_evidence_norm",
                "intent_latent_norm",
                "intent_metadata_norm",
                "intent_brep_norm",
                "fusion_state_gate_mean",
                "fusion_transition_gate_mean",
                "fusion_goal_gate_mean",
                "fusion_state_norm",
                "fusion_transition_norm",
                "fusion_goal_norm",
                "fusion_memory_norm",
                "fusion_memory_zero_fraction",
                "fusion_token_count",
                "extent_theta_usage_entropy",
                "extent_theta_max_usage",
                "count_topology_usage_entropy",
                "count_topology_max_usage",
                "curve_type_usage_entropy",
                "curve_type_max_usage",
                "curve_geometry_usage_entropy",
                "curve_geometry_max_usage",
                "discrete_usage_entropy",
                "discrete_max_usage",
                "topology_usage_entropy",
                "topology_max_usage",
                "continuous_geometry_usage_entropy",
                "continuous_geometry_max_usage",
                "curve_continuous_usage_entropy",
                "curve_continuous_max_usage",
                "discrete_curve_usage_entropy",
                "discrete_curve_max_usage",
                "topology_curve_usage_entropy",
                "topology_curve_max_usage",
                "constraint_consistency_usage_entropy",
                "constraint_consistency_max_usage",
                "profile_curve_param_smooth_l1",
                "profile_curve_param_mae",
                "profile_curve_param_local_smooth_l1",
                "profile_curve_param_local_mae",
                "profile_curve_param_normalized_smooth_l1",
                "profile_curve_param_normalized_mae",
                "profile_curve_param_relative_smooth_l1",
                "profile_curve_param_relative_mae",
                "profile_curve_relative_token_ce",
                "profile_curve_relative_token_acc",
                "profile_curve_relative_token_bin_mae",
                "sketch_basis_constraint",
                "loop_closure",
                "loop_closure_mae",
                "endpoint_connection",
                "endpoint_connection_mae",
                "same_loop",
                "same_loop_symmetry",
                "same_loop_pair_acc",
                "same_loop_pos_acc",
                "same_loop_neg_acc",
                "same_loop_pair_f1",
                "same_loop_bce",
                "same_loop_num_pos",
                "same_loop_num_neg",
                "next_curve",
                "next_curve_ce",
                "next_curve_acc",
                "topology_target_endpoint_used_rate",
                "topology_target_slot_fallback_rate",
                "topology_target_endpoint_loop_count",
                "topology_target_slot_fallback_loop_count",
                "topology_target_endpoint_mean_l1",
                "bbox_non_worse",
                "bbox_residual_reg",
                "bbox_order",
                "bbox_gate_mean",
                "bbox_delta_abs_mean",
                "bbox_final_minus_prior_abs_mean",
                "bbox_final_improve_rate",
                "curve_relative",
                "curve_relative_mae",
                "sampled_curve",
                "sampled_curve_mae",
                "sampled_curve_line_mae",
                "sampled_curve_circle_mae",
                "sampled_curve_arc_mae",
                "sampled_curve_ellipse_mae",
                "bbox_curve_consistency",
                "curve_implied_bbox_consistency",
                "curve_implied_bbox_mae",
                "feature_step_geometry_constraint",
                "feature_step_radius_positive",
                "feature_step_degenerate_curve",
                "feature_step_arc_consistency",
                "feature_step_bbox_containment",
                "feature_line_param_smooth_l1",
                "feature_line_param_mae",
                "feature_circle_param_smooth_l1",
                "feature_circle_param_mae",
                "feature_arc_param_smooth_l1",
                "feature_arc_param_mae",
                "feature_ellipse_param_smooth_l1",
                "feature_ellipse_param_mae",
                "feature_bbox_from_curves_smooth_l1",
                "feature_bbox_from_curves_mae",
                "feature_bbox_vs_prior_improve_rate",
                "feature_profile_closed_loss",
                "feature_profile_endpoint",
                "feature_profile_endpoint_mae",
                "feature_profile_loop_closure",
                "feature_profile_loop_closure_mae",
                "feature_grammar_violation_loss",
                "feature_grammar_violation",
                "feature_illegal_slot_rate",
                "feature_allowed_type_mass",
                "feature_grammar_valid_rate",
                "feature_profile_closed_rate",
                "profile_embedding_loss",
                "profile_embedding_smooth_l1",
                "profile_embedding_cosine",
                "profile_structured_embedding_loss",
                "profile_structured_bbox_loss",
                "profile_structured_bbox_smooth_l1",
                "profile_structured_bbox_cosine",
                "profile_structured_count_loss",
                "profile_structured_count_smooth_l1",
                "profile_structured_count_cosine",
                "profile_structured_curve_loss",
                "profile_structured_curve_smooth_l1",
                "profile_structured_curve_cosine",
                "bbox_embedding_loss",
                "bbox_embedding_smooth_l1",
                "bbox_embedding_cosine",
                "profile_encoder_recon",
                "profile_encoder_bbox_smooth_l1",
                "profile_encoder_curve_local_smooth_l1",
                "profile_encoder_type_ce",
                "profile_encoder_type_acc",
                "profile_encoder_outer_ce",
                "profile_encoder_outer_acc",
                "profile_encoder_valid_bce",
                "profile_encoder_valid_acc",
                "profile_encoder_loop_ce",
                "profile_encoder_loop_acc",
                "profile_encoder_count_ce",
                "profile_encoder_count_acc",
                "bbox_encoder_recon",
                "bbox_encoder_bbox_smooth_l1",
                "bbox_encoder_count_ce",
                "bbox_encoder_count_acc",
                "profile_geometry_code_ce",
                "profile_geometry_code_acc",
                "profile_geometry_vq",
                "profile_geometry_vq_codebook",
                "profile_geometry_vq_commitment",
                "profile_geometry_recon",
                "profile_geometry_recon_bbox_smooth_l1",
                "profile_geometry_recon_bbox_mae",
                "profile_geometry_recon_curve_smooth_l1",
                "profile_geometry_recon_curve_mae",
                "profile_geometry_decoded",
                "profile_geometry_decoded_bbox_smooth_l1",
                "profile_geometry_decoded_bbox_mae",
                "profile_geometry_decoded_curve_smooth_l1",
                "profile_geometry_decoded_curve_mae",
                "typed_discrete_reconstruction",
                "typed_discrete_token_alignment",
                "typed_discrete_token_smooth_l1",
                "typed_discrete_token_cosine",
                "typed_topology_reconstruction",
                "typed_topology_token_alignment",
                "typed_topology_global_smooth_l1",
                "typed_topology_global_cosine",
                "typed_topology_curve_smooth_l1",
                "typed_topology_curve_cosine",
                "typed_discrete_condition_gt_fraction",
                "typed_topology_condition_gt_fraction",
                "typed_fsq_type_condition_gt_fraction",
                "typed_fsq_valid_condition_gt_fraction",
                "typed_fsq_code_ce",
                "typed_fsq_code_acc",
                "typed_fsq_decoded",
                "typed_fsq_decoded_theta_smooth_l1",
                "typed_fsq_decoded_theta_mae",
                "typed_fsq_decoded_sketch_smooth_l1",
                "typed_fsq_decoded_sketch_mae",
                "typed_fsq_decoded_bbox_smooth_l1",
                "typed_fsq_decoded_bbox_mae",
                "typed_fsq_decoded_curve_smooth_l1",
                "typed_fsq_decoded_curve_mae",
                "typed_fsq_target_global_active_ratio",
                "typed_fsq_target_global_active_count",
                "typed_fsq_target_global_max_share",
                "typed_fsq_target_global_perplexity",
                "typed_fsq_pred_global_active_ratio",
                "typed_fsq_pred_global_active_count",
                "typed_fsq_pred_global_max_share",
                "typed_fsq_pred_global_perplexity",
                "typed_fsq_target_execution_active_ratio",
                "typed_fsq_target_plane_active_ratio",
                "typed_fsq_target_bbox_active_ratio",
                "typed_fsq_target_curve_active_ratio",
                "typed_fsq_pred_execution_active_ratio",
                "typed_fsq_pred_plane_active_ratio",
                "typed_fsq_pred_bbox_active_ratio",
                "typed_fsq_pred_curve_active_ratio",
                "typed_continuous_code_ce",
                "typed_continuous_code_acc",
                "typed_continuous_code_pred_max_share",
                "typed_continuous_code_pred_index0_share",
                "typed_continuous_code_pred_entropy",
                "typed_continuous_code_pred_entropy_normalized",
                "typed_continuous_code_predictive_entropy",
                "typed_continuous_code_logits_std",
                "typed_continuous_code_zero_logits_row_fraction",
                "typed_continuous_target_code_active_ratio",
                "typed_continuous_target_code_active_count",
                "typed_continuous_target_code_dead_count",
                "typed_continuous_target_code_max_share",
                "typed_continuous_target_code_index0_share",
                "typed_continuous_target_code_entropy",
                "typed_continuous_target_code_perplexity",
                "typed_continuous_target_code_gini",
                "typed_continuous_code_uniform_ce_ratio",
                "typed_continuous_code_metric_inconsistency",
                "typed_continuous_z_e_std",
                "typed_continuous_z_e_variance",
                "typed_continuous_z_e_norm",
                "typed_continuous_quantized_std",
                "typed_continuous_quantized_norm",
                "typed_continuous_vq",
                "typed_continuous_reconstruction",
                "typed_continuous_decoded",
                "typed_continuous_recon_theta_smooth_l1",
                "typed_continuous_recon_theta_mae",
                "typed_continuous_recon_sketch_smooth_l1",
                "typed_continuous_recon_sketch_mae",
                "typed_continuous_recon_bbox_smooth_l1",
                "typed_continuous_recon_bbox_mae",
                "typed_continuous_recon_curve_smooth_l1",
                "typed_continuous_recon_curve_mae",
                "typed_continuous_decoded_bbox_smooth_l1",
                "typed_continuous_decoded_bbox_mae",
                "typed_continuous_decoded_curve_smooth_l1",
                "typed_continuous_decoded_curve_mae",
                "planner_pred_next_vs_gt_next_mse",
                "lr",
                "grad_norm",
                "grad_clip_coefficient",
                "grad_was_clipped",
                "gpu_memory_gb",
                "trainable_params_m",
            ]
            + [f"{key}_ce" for key in CLASS_KEYS]
            + [f"{key}_acc" for key in CLASS_KEYS]
            + [f"{key}_applicable_rate" for key in CLASS_KEYS]
            + [f"{key}_count_ce" for key in COUNT_KEYS]
            + [f"{key}_count_acc" for key in COUNT_KEYS]
            + [f"typed_discrete_{key}_ce" for key in CLASS_KEYS]
            + [f"typed_discrete_{key}_acc" for key in CLASS_KEYS]
            + [
                f"{group}_{metric}"
                for group in (
                    "plane",
                    "profile_range",
                    "operation",
                    "action_type",
                    "extent_theta",
                    "count_topology",
                    "curve_type",
                    "curve_geometry",
                    "discrete",
                    "topology",
                    "continuous_geometry",
                    "curve_continuous",
                    "discrete_curve",
                    "topology_curve",
                    "constraint_consistency",
                )
                for metric in (
                    "router_logits_std",
                    "router_zero_logits_fraction",
                    "router_exact_uniform_fraction",
                    "router_weight_entropy",
                )
            ]
        )
        self._ensure_csv_schema(self.csv_path, self.fieldnames)
        self._ensure_csv_schema(self.key_csv_path, self.key_fieldnames)
        (self.log_dir / "run_metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": self.schema_version,
                    "run_id": self.run_id,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _ensure_csv_schema(path: Path, fieldnames: Sequence[str]) -> None:
        if not path.exists() or path.stat().st_size == 0:
            with path.open("w", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
            return
        with path.open("r", encoding="utf-8", newline="") as f:
            existing = next(csv.reader(f), [])
        if list(existing) != list(fieldnames):
            raise RuntimeError(
                f"Refusing to append metrics with a different schema: {path}. "
                "Use a new run_id/log directory instead of mixing runs."
            )

    @staticmethod
    def _finite_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return None
        return scalar if math.isfinite(scalar) else None

    @staticmethod
    def _first_available(metrics: dict[str, float], keys: list[str]) -> float | None:
        for key in keys:
            if key in metrics:
                value = MetricsLogger._finite_float(metrics[key])
                if value is not None:
                    return value
        return None

    def key_metrics(self, metrics: dict[str, float]) -> dict[str, float | None]:
        return {
            "stage/curriculum_stage": self._first_available(metrics, ["curriculum_stage"]),
            "loss/pure_total": self._first_available(metrics, ["pure_total"]),
            "loss/pure_action": self._first_available(metrics, ["pure_action"]),
            "loss/pure_topology": self._first_available(metrics, ["pure_topology"]),
            "loss/pure_structure": self._first_available(metrics, ["pure_structure"]),
            "loss/pure_codebook": self._first_available(metrics, ["pure_codebook"]),
            "loss/pure_geometry_code": self._first_available(metrics, ["pure_geometry_code"]),
            "loss/typed_fsq_code_ce": self._first_available(metrics, ["typed_fsq_code_ce"]),
            "metric/typed_fsq_code_acc": self._first_available(metrics, ["typed_fsq_code_acc"]),
            "metric/typed_fsq_target_global_active_ratio": self._first_available(
                metrics, ["typed_fsq_target_global_active_ratio"]
            ),
            "metric/typed_fsq_pred_global_active_ratio": self._first_available(
                metrics, ["typed_fsq_pred_global_active_ratio"]
            ),
            "loss/pure_grammar": self._first_available(metrics, ["pure_grammar"]),
            "runtime/lr": self._first_available(metrics, ["lr"]),
            "runtime/grad_norm": self._first_available(metrics, ["grad_norm"]),
            "runtime/grad_clip_coefficient": self._first_available(metrics, ["grad_clip_coefficient"]),
            "runtime/grad_was_clipped": self._first_available(metrics, ["grad_was_clipped"]),
            "runtime/gpu_memory_gb": self._first_available(metrics, ["gpu_memory_gb"]),
            "runtime/trainable_params_m": self._first_available(metrics, ["trainable_params_m"]),
        }

    @staticmethod
    def _serializable_metric(value: Any) -> float | None:
        if value is None:
            return None
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return None
        return scalar if math.isfinite(scalar) else None

    def write_key(
        self,
        epoch: int,
        step: int,
        split: str,
        metrics: dict[str, float],
        *,
        record_type: str,
    ) -> None:
        key_metrics = self.key_metrics(metrics)
        row = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "record_type": record_type,
            "epoch": epoch,
            "step": step,
            "split": split,
            **key_metrics,
        }
        with self.key_jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        with self.key_csv_path.open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=self.key_fieldnames).writerow(row)
        if self.writer is not None:
            for key, value in key_metrics.items():
                scalar = self._finite_float(value)
                if scalar is not None:
                    self.writer.add_scalar(f"{split}/{key}", scalar, step)
            self.writer.flush()

    def _write_full(
        self,
        epoch: int,
        step: int,
        split: str,
        metrics: dict[str, float],
        *,
        record_type: str,
    ) -> None:
        excluded = {"schema_version", "run_id", "record_type", "epoch", "step", "split"}
        row = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "record_type": record_type,
            "epoch": epoch,
            "step": step,
            "split": split,
            **{
                key: self._serializable_metric(metrics.get(key))
                for key in self.fieldnames
                if key not in excluded
            },
        }
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)
        self.write_key(epoch, step, split, metrics, record_type=record_type)
        if self.writer is not None:
            self.writer.add_scalar(f"{split}/epoch", float(epoch), step)
            for key, value in metrics.items():
                scalar = self._serializable_metric(value)
                if scalar is not None:
                    self.writer.add_scalar(f"{split}/{key}", scalar, step)
            self.writer.flush()

    def write_step(self, epoch: int, step: int, split: str, metrics: dict[str, float]) -> None:
        self._write_full(epoch, step, split, metrics, record_type="optimizer_step")

    def write(self, epoch: int, step: int, split: str, metrics: dict[str, float]) -> None:
        self._write_full(epoch, step, split, metrics, record_type="epoch")

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()


def make_loader(
    manifest_path: Path,
    project_root: Path,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    distributed: bool = False,
    filter_missing_latents: bool = False,
    load_brep_graphs: bool = False,
    filter_missing_brep: bool = False,
    load_brep_goal: bool = True,
    load_history_window: bool = False,
    use_predicted_next: bool = False,
    filter_missing_predicted_next: bool = False,
    metadata_profile: str = "inference_safe",
) -> DataLoader:
    dataset = Fusion360InverseDynamicsDataset(
        manifest_path=manifest_path,
        project_root=project_root,
        filter_missing_latents=filter_missing_latents,
        load_brep_graphs=load_brep_graphs,
        filter_missing_brep=filter_missing_brep,
        load_brep_goal=load_brep_goal,
        load_history_window=load_history_window,
        use_predicted_next=use_predicted_next,
        filter_missing_predicted_next=filter_missing_predicted_next,
        metadata_profile=metadata_profile,
    )
    sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=shuffle) if distributed else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=inverse_dynamics_collate,
        drop_last=shuffle,
    )


def model_mode(model_cfg: dict[str, Any]) -> str:
    mode = str(model_cfg.get("mode", "mlp"))
    if mode not in MODEL_MODES:
        raise ValueError(f"Unknown inverse dynamics model mode {mode!r}; expected one of {sorted(MODEL_MODES)}")
    return mode


def build_model(model_cfg: dict[str, Any], vocab: dict[str, dict[str, int]]) -> torch.nn.Module:
    head_dims = {key: len(mapping) for key, mapping in vocab.items()}
    curve_cfg = model_cfg.get("profile_curve", {})
    process_kwargs = {
        "head_dims": head_dims,
        "count_keys": COUNT_KEYS,
        "count_bins": int(model_cfg.get("count_bins", COUNT_NUM_BINS)),
        "latent_dim": int(model_cfg.get("latent_dim", 768)),
        "hidden_dim": int(model_cfg.get("hidden_dim", 768)),
        "num_heads": int(model_cfg.get("num_heads", 8)),
        "ffn_dim": int(model_cfg.get("ffn_dim", int(model_cfg.get("hidden_dim", 768)) * 4)),
        "dropout": float(model_cfg.get("dropout", 0.1)),
        "memory_adapter_layers": int(model_cfg.get("memory_adapter_layers", 1)),
        "process_decoder_layers": int(model_cfg.get("process_decoder_layers", 4)),
        "curve_decoder_layers": int(model_cfg.get("curve_decoder_layers", 2)),
        "theta_dim": len(THETA_KEYS),
        "geometry_dim": int(model_cfg.get("geometry_dim", 0)),
        "profile_curve_slots": int(curve_cfg.get("slots", PROFILE_CURVE_SLOTS)),
        "profile_curve_param_dim": int(curve_cfg.get("param_dim", len(PROFILE_CURVE_PARAM_KEYS))),
        "profile_curve_local_param_dim": int(curve_cfg.get("local_param_dim", len(PROFILE_CURVE_PARAM_LOCAL_KEYS))),
        "profile_curve_type_dim": int(curve_cfg.get("type_dim", 0)),
        "profile_curve_outer_dim": int(curve_cfg.get("outer_dim", 0)),
        "loop_id_bins": int(model_cfg.get("loop_id_bins", 8)),
        "residual_scale": float(model_cfg.get("residual_scale", 1.0)),
        "max_state_tokens": int(model_cfg.get("max_state_tokens", 64)),
        "max_loops": int(model_cfg.get("max_loops", int(model_cfg.get("loop_id_bins", 8)))),
        "metadata_dim": int(model_cfg.get("metadata_dim", len(METADATA_KEYS) if model_cfg.get("use_metadata", False) else 0)),
        "bbox_parameterization": str(model_cfg.get("bbox_parameterization", "corners")),
    }
    if model_mode(model_cfg) in {
        "process_prior_mapper_dtype_moe",
        "process_prior_mapper_typed_tokenized",
        "process_prior_mapper_typed_tokenized_v2",
        "process_prior_mapper_action_expert_grammar_v3",
        "process_prior_mapper_feature_step_codebook_v4",
        "process_prior_mapper_feature_step_typed_fsq_v6",
    }:
        return ProcessPriorMapperDTypeMoE(
            **process_kwargs,
            dtype_moe_cfg=dict(model_cfg.get("dtype_moe", {})),
            profile_encoder_cfg=dict(model_cfg.get("profile_encoder", {})),
            bbox_encoder_cfg=dict(model_cfg.get("bbox_encoder", {})),
            use_bbox_normalized_curve_params=bool(model_cfg.get("use_bbox_normalized_curve_params", False)),
            use_hierarchical_curve_conditioning=bool(model_cfg.get("use_hierarchical_curve_conditioning", False)),
            curve_local_param_mode=str(model_cfg.get("curve_local_param_mode", "bbox_normalized")),
            curve_normalized_residual_scale=float(model_cfg.get("curve_normalized_residual_scale", 0.25)),
            curve_relative_delta_scale=float(model_cfg.get("curve_relative_delta_scale", 1.5)),
            curve_anchor_coordinate_scale=float(model_cfg.get("curve_anchor_coordinate_scale", 10.0)),
            bbox_tokenization_cfg=dict(model_cfg.get("bbox_tokenization", {})),
            curve_relative_tokenization_cfg=dict(model_cfg.get("curve_relative_tokenization", {})),
            bbox_geometry_calculator_cfg=dict(model_cfg.get("bbox_geometry_calculator", {})),
            profile_geometry_vq_cfg=dict(model_cfg.get("profile_geometry_vq", {})),
            typed_tokenizers_cfg=dict(model_cfg.get("typed_tokenizers", {})),
            typed_tokenized_v2_cfg=dict(model_cfg.get("typed_tokenized_v2", {})),
            typed_fsq_geometry_cfg=dict(model_cfg.get("typed_fsq_geometry", {})),
            typed_conditioning_cfg=dict(model_cfg.get("typed_conditioning", {})),
            action_expert_router_cfg=dict(model_cfg.get("action_expert_router", {})),
            intent_evidence_cfg=dict(model_cfg.get("intent_evidence", {})),
            multimodal_fusion_cfg=dict(model_cfg.get("multimodal_fusion", {})),
            feature_step_grammar_cfg=dict(model_cfg.get("feature_step_grammar", {})),
            brep_encoder_cfg=dict(model_cfg.get("brep_encoder", {})),
            temporal_history_cfg=dict(model_cfg.get("temporal_history", {})),
            class_keys=CLASS_KEYS,
        )
    if model_mode(model_cfg) == "process_prior_mapper_moe":
        return ProcessPriorMapperMoE(
            **process_kwargs,
            moe_cfg=dict(model_cfg.get("moe", {})),
        )
    if model_mode(model_cfg) == "process_prior_mapper":
        return ProcessPriorMapper(
            **process_kwargs,
        )
    if model_mode(model_cfg) == "prior_mapper":
        return PriorConditionedMapper(
            head_dims=head_dims,
            count_keys=COUNT_KEYS,
            count_bins=int(model_cfg.get("count_bins", COUNT_NUM_BINS)),
            latent_dim=int(model_cfg.get("latent_dim", 768)),
            hidden_dim=int(model_cfg.get("hidden_dim", 768)),
            num_layers=int(model_cfg.get("num_layers", model_cfg.get("depth", 2))),
            num_heads=int(model_cfg.get("num_heads", 8)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            theta_dim=len(THETA_KEYS),
            geometry_dim=int(model_cfg.get("geometry_dim", 0)),
            profile_curve_slots=int(curve_cfg.get("slots", PROFILE_CURVE_SLOTS)),
            profile_curve_param_dim=int(curve_cfg.get("param_dim", len(PROFILE_CURVE_PARAM_KEYS))),
            profile_curve_local_param_dim=int(
                curve_cfg.get("local_param_dim", len(PROFILE_CURVE_PARAM_LOCAL_KEYS))
            ),
            profile_curve_type_dim=int(curve_cfg.get("type_dim", 0)),
            profile_curve_outer_dim=int(curve_cfg.get("outer_dim", 0)),
            contour_points=int(model_cfg.get("contour_points", 0)),
            residual_scale=float(model_cfg.get("residual_scale", 1.0)),
        )
    return InverseDynamicsMLP(
        head_dims=head_dims,
        latent_dim=int(model_cfg.get("latent_dim", 768)),
        hidden_dim=int(model_cfg.get("hidden_dim", 1024)),
        depth=int(model_cfg.get("depth", 3)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        theta_dim=len(THETA_KEYS),
        geometry_dim=int(model_cfg.get("geometry_dim", 0)),
        profile_curve_slots=int(curve_cfg.get("slots", 0)),
        profile_curve_param_dim=int(curve_cfg.get("param_dim", 0)),
        profile_curve_type_dim=int(curve_cfg.get("type_dim", 0)),
        profile_curve_outer_dim=int(curve_cfg.get("outer_dim", 0)),
    )


def _set_trainable_by_name(model: torch.nn.Module, trainable_substrings: tuple[str, ...]) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad = any(token in name for token in trainable_substrings)


STRICT_STAGE_DEFAULT_TRAINABLE: dict[str, tuple[str, ...]] = {
    # Learn the causal multimodal representation plus discrete/topology heads.
    # Continuous VQ/codebook modules are intentionally frozen here.
    "structure": (
        "input_proj",
        "source_embed",
        "token_index_embed",
        "context_type_embed",
        "memory_adapter",
        "metadata_proj",
        "history_temporal_embed",
        "brep_encoder",
        "brep_source_embed",
        "brep_delta_proj",
        "brep_history_fusion_proj",
        "intent_evidence_encoder",
        "multimodal_fusion",
        "anchor_query",
        "plane_query",
        "profile_range_query",
        "action_plan_query",
        "count_query",
        "exec_query",
        "loop_queries",
        "curve_queries",
        "curve_index_embed",
        "stage1_decoder",
        "stage2_decoder",
        "loop_decoder",
        "curve_decoder",
        "discrete_moe",
        "topology_moe",
        "continuous_geometry_moe",
        "class_heads",
        "count_head",
        "profile_curve_type_head",
        "profile_curve_outer_head",
        "curve_valid_head",
        "curve_loop_id_head",
        "loop_topology_aux_head",
        "typed_discrete_tokenizer",
        "typed_topology_tokenizer",
        "typed_discrete_mapper_head",
        "typed_topology_global_mapper_head",
        "typed_topology_curve_mapper_head",
    ),
    # Train only the target-side continuous geometry tokenizer/codebook.
    "codebook": (
        "typed_continuous_tokenizer",
    ),
    # Keep the learned structure path and VQ decoder fixed; learn to map states
    # into the frozen geometry codes.
    "mapper_to_code": (
        # Keep the conditional bridge trainable at a lower stage LR. Freezing
        # these heads would force the continuous mapper to consume stale or
        # unaligned topology tokens.
        "typed_discrete_mapper_head",
        "typed_topology_global_mapper_head",
        "typed_topology_curve_mapper_head",
        "curve_continuous_moe",
        "typed_continuous_code_head",
    ),
    # Final low-weight constrained tuning. This intentionally reopens the full
    # model, but only after the staged pieces have their own stable solutions.
    "grammar_joint": (
        "*",
    ),
}


DEFAULT_GRADIENT_COVERAGE_PATTERNS: dict[str, tuple[str, ...]] = {
    "structure": (
        "class_heads",
        "count_head",
        "curve_valid_head",
        "typed_discrete_mapper_head",
        "typed_topology_global_mapper_head",
        "typed_topology_curve_mapper_head",
    ),
    "codebook": (
        "typed_continuous_tokenizer",
    ),
    "mapper_to_code": (
        "typed_discrete_mapper_head",
        "typed_topology_global_mapper_head",
        "typed_topology_curve_mapper_head",
        "typed_continuous_code_head",
    ),
    "grammar_joint": (
        "class_heads",
        "typed_topology_global_mapper_head",
        "typed_continuous_code_head",
        "feature_step_grammar_head",
    ),
    "joint": (
        "class_heads",
        "typed_topology_global_mapper_head",
        "typed_continuous_code_head",
    ),
}


def required_gradient_patterns_for_stage(stage_name: str, coverage_cfg: dict[str, Any]) -> tuple[str, ...]:
    stages_cfg = coverage_cfg.get("stages") or {}
    configured = stages_cfg.get(stage_name)
    if isinstance(configured, dict):
        configured = configured.get("required")
    patterns = _normalise_trainable_patterns(configured)
    if patterns:
        return patterns
    return DEFAULT_GRADIENT_COVERAGE_PATTERNS.get(stage_name, ())


def validate_gradient_coverage(
    model: torch.nn.Module,
    *,
    stage_name: str,
    coverage_cfg: dict[str, Any],
    device: torch.device,
    checkpoint_dir: Path,
    global_step: int,
    is_main: bool,
) -> dict[str, dict[str, float]]:
    patterns = required_gradient_patterns_for_stage(stage_name, coverage_cfg)
    if not patterns:
        return {}
    report = gradient_coverage_by_patterns(model, patterns, device=device)
    minimum_norm = float(coverage_cfg.get("minimum_grad_norm", 0.0))
    strict = bool(coverage_cfg.get("strict", True))
    failures: list[str] = []
    for pattern, values in report.items():
        if values["matched_parameters"] <= 0.0:
            failures.append(f"{pattern}: no matching parameters")
        elif values["trainable_parameters"] <= 0.0:
            failures.append(f"{pattern}: matched parameters are frozen")
        elif values["parameters_with_grad"] <= 0.0:
            failures.append(f"{pattern}: grad is None for every matched parameter")
        elif values["nonfinite_grad_elements"] > 0.0:
            failures.append(f"{pattern}: non-finite gradients")
        elif values["grad_norm"] <= minimum_norm:
            failures.append(
                f"{pattern}: grad_norm={values['grad_norm']:.6e} <= {minimum_norm:.6e}"
            )
    if is_main:
        diagnostics_dir = checkpoint_dir / "diagnostics"
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        (diagnostics_dir / f"gradient_coverage_{stage_name}_step_{global_step:08d}.json").write_text(
            json.dumps(
                {
                    "stage": stage_name,
                    "global_step": global_step,
                    "minimum_grad_norm": minimum_norm,
                    "failures": failures,
                    "report": report,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    if failures and strict:
        raise RuntimeError(
            "Required modules are disconnected from the active loss: " + "; ".join(failures)
        )
    return report


def _normalise_trainable_patterns(patterns: Any) -> tuple[str, ...]:
    if patterns is None:
        return ()
    if isinstance(patterns, str):
        return (patterns,)
    if isinstance(patterns, Sequence):
        return tuple(str(item) for item in patterns)
    raise TypeError(f"trainable patterns must be a string or sequence, got {type(patterns).__name__}")


def trainable_patterns_for_stage(stage_name: str, strict_cfg: dict[str, Any]) -> tuple[str, ...]:
    stages_cfg = strict_cfg.get("stages") or {}
    stage_cfg = stages_cfg.get(stage_name) or {}
    patterns = _normalise_trainable_patterns(stage_cfg.get("trainable"))
    if patterns:
        return patterns
    return STRICT_STAGE_DEFAULT_TRAINABLE.get(stage_name, STRICT_STAGE_DEFAULT_TRAINABLE.get("structure", ()))


def apply_strict_curriculum_stage_freezing(
    model: torch.nn.Module,
    stage_name: str,
    strict_cfg: dict[str, Any],
) -> dict[str, int | str]:
    patterns = trainable_patterns_for_stage(stage_name, strict_cfg)
    train_all = "*" in patterns
    always_frozen = _normalise_trainable_patterns(strict_cfg.get("always_frozen"))
    frozen = 0
    trainable = 0
    for name, parameter in model.named_parameters():
        is_trainable = (train_all or any(pattern in name for pattern in patterns)) and not any(
            pattern in name for pattern in always_frozen
        )
        parameter.requires_grad = is_trainable
        if is_trainable:
            trainable += parameter.numel()
        else:
            frozen += parameter.numel()
    return {
        "stage": stage_name,
        "trainable_params": trainable,
        "frozen_params": frozen,
    }


def build_train_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    optimizer_cfg: dict[str, Any] | None = None,
) -> torch.optim.Optimizer:
    """Build one stable AdamW topology for the entire curriculum.

    Every parameter is registered exactly once so later freeze/unfreeze changes
    preserve Adam moments.  Optional pattern groups provide lower learning rates
    for the shared backbone and special handling for routers/codebooks/norms.
    """

    optimizer_cfg = optimizer_cfg or {}
    configured_groups = optimizer_cfg.get("parameter_groups") or []
    if isinstance(configured_groups, dict):
        configured_groups = [
            {"name": name, **(value if isinstance(value, dict) else {})}
            for name, value in configured_groups.items()
        ]
    named_parameters = list(model.named_parameters())
    if not named_parameters:
        raise RuntimeError("Model contains no parameters.")

    assigned: set[int] = set()
    parameter_groups: list[dict[str, Any]] = []
    for index, raw_group in enumerate(configured_groups):
        if not isinstance(raw_group, dict):
            continue
        name = str(raw_group.get("name", f"group_{index}"))
        patterns = _normalise_trainable_patterns(raw_group.get("patterns"))
        if not patterns:
            continue
        excluded = _normalise_trainable_patterns(raw_group.get("exclude_patterns"))
        params = []
        for parameter_name, parameter in named_parameters:
            if id(parameter) in assigned:
                continue
            if not any(pattern in parameter_name for pattern in patterns):
                continue
            if any(pattern in parameter_name for pattern in excluded):
                continue
            params.append(parameter)
            assigned.add(id(parameter))
        if not params:
            continue
        lr_scale = float(raw_group.get("lr_scale", 1.0))
        group_lr = float(lr) * lr_scale
        parameter_groups.append(
            {
                "params": params,
                "lr": group_lr,
                "base_lr": group_lr,
                "weight_decay": float(raw_group.get("weight_decay", weight_decay)),
                "group_name": name,
                "lr_scale": lr_scale,
            }
        )

    default_parameters = [parameter for _, parameter in named_parameters if id(parameter) not in assigned]
    if default_parameters:
        default_lr_scale = float(optimizer_cfg.get("default_lr_scale", 1.0))
        default_lr = float(lr) * default_lr_scale
        parameter_groups.append(
            {
                "params": default_parameters,
                "lr": default_lr,
                "base_lr": default_lr,
                "weight_decay": float(optimizer_cfg.get("default_weight_decay", weight_decay)),
                "group_name": "default",
                "lr_scale": default_lr_scale,
            }
        )
    if not parameter_groups:
        raise RuntimeError("No parameters were assigned to the optimizer.")
    betas_cfg = optimizer_cfg.get("betas", [0.9, 0.95])
    betas = (float(betas_cfg[0]), float(betas_cfg[1]))
    return torch.optim.AdamW(
        parameter_groups,
        betas=betas,
        eps=float(optimizer_cfg.get("eps", 1.0e-8)),
    )


def learning_rate_factor(
    global_step: int,
    *,
    max_train_steps: int,
    scheduler_cfg: dict[str, Any],
) -> float:
    schedule = str(scheduler_cfg.get("name", "constant")).lower()
    warmup_steps = max(0, int(scheduler_cfg.get("warmup_steps", 0)))
    min_ratio = min(max(float(scheduler_cfg.get("min_lr_ratio", 0.1)), 0.0), 1.0)
    step = max(0, int(global_step))
    if warmup_steps > 0 and step < warmup_steps:
        return max(float(step + 1) / float(warmup_steps), 1.0e-8)
    if schedule in {"constant", "none"} or max_train_steps <= 0:
        return 1.0
    decay_steps = max(1, max_train_steps - warmup_steps)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    if schedule in {"cosine", "cosine_decay"}:
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine
    if schedule in {"linear", "linear_decay"}:
        return min_ratio + (1.0 - min_ratio) * (1.0 - progress)
    raise ValueError(f"Unsupported training.scheduler.name={schedule!r}")


def update_optimizer_learning_rates(
    optimizer: torch.optim.Optimizer,
    *,
    global_step: int,
    max_train_steps: int,
    scheduler_cfg: dict[str, Any],
    stage_multiplier: float = 1.0,
) -> float:
    factor = learning_rate_factor(
        global_step,
        max_train_steps=max_train_steps,
        scheduler_cfg=scheduler_cfg,
    )
    multiplier = max(float(stage_multiplier), 0.0)
    for group in optimizer.param_groups:
        base_lr = float(group.get("base_lr", group["lr"]))
        group["lr"] = base_lr * factor * multiplier
    return factor * multiplier


def apply_training_phase_freezing(model: torch.nn.Module, training_cfg: dict[str, Any]) -> None:
    phase = str(training_cfg.get("phase", "train_mapper"))
    if phase == "pretrain_discrete_tokenizer":
        _set_trainable_by_name(model, ("typed_discrete_tokenizer",))
    elif phase == "pretrain_topology_tokenizer":
        _set_trainable_by_name(model, ("typed_topology_tokenizer",))
    elif phase == "pretrain_continuous_tokenizer":
        _set_trainable_by_name(model, ("typed_continuous_tokenizer",))
    elif phase == "pretrain_fsq_geometry_tokenizer":
        _set_trainable_by_name(model, ("typed_fsq_geometry_tokenizer",))
    elif (
        phase == "train_mapper"
        and bool(training_cfg.get("freeze_tokenizers_initially", True))
        and bool(training_cfg.get("tokenizer_checkpoint"))
    ):
        for name, parameter in model.named_parameters():
            if any(
                token in name
                for token in (
                    "typed_discrete_tokenizer",
                    "typed_topology_tokenizer",
                    "typed_continuous_tokenizer",
                    "typed_fsq_geometry_tokenizer",
                )
            ):
                parameter.requires_grad = False
    elif phase == "joint_finetune":
        for parameter in model.parameters():
            parameter.requires_grad = True
        if bool(getattr(model, "typed_continuous_use_decoded_geometry", False)) or bool(
            getattr(model, "profile_geometry_vq_use_decoded_geometry", False)
        ):
            for name, parameter in model.named_parameters():
                if "profile_curve_local_param_raw_head" in name or "profile_curve_local_param_residual_head" in name:
                    parameter.requires_grad = False


def load_typed_tokenizer_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    curve_vocab: dict[str, dict[str, int]] | None = None,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_curve_vocab = checkpoint.get("curve_vocab")
    if (
        curve_vocab is not None
        and isinstance(checkpoint_curve_vocab, dict)
        and checkpoint_curve_vocab.get("type") != curve_vocab.get("type")
    ):
        raise ValueError(
            "Typed tokenizer curve vocabulary does not match the mapper training vocabulary. "
            "Re-cache FSQ targets with the current training manifest."
        )
    missing: list[str] = []
    for attr, key in (
        ("typed_discrete_tokenizer", "discrete_tokenizer_state_dict"),
        ("typed_topology_tokenizer", "topology_tokenizer_state_dict"),
        ("typed_continuous_tokenizer", "continuous_tokenizer_state_dict"),
        ("typed_fsq_geometry_tokenizer", "typed_fsq_geometry_tokenizer_state_dict"),
    ):
        module = getattr(model, attr, None)
        if module is None:
            continue
        state_dict = checkpoint.get(key)
        if state_dict is None and isinstance(checkpoint.get("model"), dict):
            prefix = f"{attr}."
            state_dict = {
                name[len(prefix) :]: value
                for name, value in checkpoint["model"].items()
                if str(name).startswith(prefix)
            }
        if state_dict:
            module.load_state_dict(state_dict, strict=(attr == "typed_fsq_geometry_tokenizer"))
        else:
            missing.append(key)
    if missing:
        print(f"warning: tokenizer checkpoint missing keys: {missing}")


def finite_training_tensor(value: torch.Tensor, name: str = "training_tensor") -> torch.Tensor:
    # Preserve raw NaN/Inf.  A rank-synchronized loss check below aborts before
    # backward/optimizer.step, avoiding rank-local exceptions and DDP deadlocks.
    return value


def batch_to_device(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        finite_training_tensor(batch["r_t"].to(device, non_blocking=True)),
        finite_training_tensor(batch["r_next"].to(device, non_blocking=True)),
        finite_training_tensor(batch["r_goal"].to(device, non_blocking=True)),
    )


def nested_tensors_to_device(value: Any, device: torch.device, name: str = "nested") -> Any:
    if isinstance(value, torch.Tensor):
        return finite_training_tensor(value.to(device, non_blocking=True), name=name)
    if isinstance(value, dict):
        return {key: nested_tensors_to_device(item, device, f"{name}.{key}") for key, item in value.items()}
    if isinstance(value, list):
        return [nested_tensors_to_device(item, device, f"{name}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, tuple):
        return tuple(nested_tensors_to_device(item, device, f"{name}[{index}]") for index, item in enumerate(value))
    return value


def model_forward(
    model: torch.nn.Module,
    current: torch.Tensor,
    next_tokens: torch.Tensor,
    goal: torch.Tensor,
    batch: dict[str, Any],
    profile_targets: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    metadata = batch.get("metadata")
    metadata_mask = batch.get("metadata_mask")
    if metadata is not None:
        metadata = finite_training_tensor(metadata.to(current.device, non_blocking=True))
    if metadata_mask is not None:
        metadata_mask = metadata_mask.to(current.device, non_blocking=True)
    kwargs: dict[str, Any] = {"metadata": metadata, "metadata_mask": metadata_mask}
    brep_graphs = batch.get("brep_graphs")
    if brep_graphs is not None:
        kwargs["brep_graphs"] = nested_tensors_to_device(brep_graphs, current.device)
    history_tokens = batch.get("history_tokens")
    if history_tokens is not None:
        kwargs["history_tokens"] = finite_training_tensor(history_tokens.to(current.device, non_blocking=True))
    history_mask = batch.get("history_mask")
    if history_mask is not None:
        kwargs["history_mask"] = history_mask.to(current.device, non_blocking=True)
    if profile_targets:
        kwargs.update(profile_targets)

    # Never use a broad TypeError fallback here: a genuine TypeError raised
    # inside the model would otherwise be mistaken for an unsupported keyword
    # and silently rerun through a different path.  Filter kwargs from the
    # underlying module signature before invoking DDP/FSDP instead.
    forward_target = model_for_checkpoint(model)
    signature = inspect.signature(forward_target.forward)
    accepts_arbitrary_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if not accepts_arbitrary_kwargs:
        supported = set(signature.parameters)
        kwargs = {key: value for key, value in kwargs.items() if key in supported}
    return model(current, next_tokens, goal, **kwargs)


def tensor_shape_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, dict):
        return {key: tensor_shape_tree(item) for key, item in value.items()}
    return None


def numerical_batch_context(batch: dict[str, Any], limit: int = 16) -> dict[str, Any]:
    """Return compact, JSON-safe sample identity for a failure bundle."""

    def convert(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            flattened = value.detach().cpu().reshape(-1)
            return flattened[:limit].tolist()
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value[:limit]]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    keys = (
        "transition_id",
        "design_id",
        "state_t_sample_id",
        "state_next_sample_id",
        "goal_sample_id",
        "predicted_r_next_path",
        "history_sample_ids",
        "r_next_is_predicted",
        "action_type",
        "operation",
        "extent_type",
    )
    return {key: convert(batch[key]) for key in keys if key in batch}


def compute_losses(
    model: torch.nn.Module,
    batch: dict[str, Any],
    vocab: dict[str, dict[str, int]],
    curve_vocab: dict[str, dict[str, int]],
    theta_stats: dict[str, dict[str, float]],
    geometry_stats: dict[str, dict[str, float]],
    profile_curve_param_stats: dict[str, dict[str, float]],
    device: torch.device,
    loss_cfg: dict[str, Any],
    numerics_context: dict[str, Any] | None = None,
    failure_run_dir: Path | None = None,
    fsq_occupancy: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    current, next_tokens, goal = batch_to_device(batch, device)
    class_targets = labels_to_device(batch, vocab, device)
    curve_type_targets, curve_outer_targets = curve_labels_to_device(batch, curve_vocab, device)
    theta = finite_training_tensor(batch["theta"].to(device, non_blocking=True))
    theta_mask = batch["theta_mask"].to(device, non_blocking=True)
    theta_mean, theta_std = theta_stat_tensors(theta_stats, device)
    theta_target = (theta - theta_mean) / theta_std
    geometry = finite_training_tensor(batch["geometry"].to(device, non_blocking=True))
    geometry_mask = batch["geometry_mask"].to(device, non_blocking=True)
    profile_bbox_local = finite_training_tensor(batch["profile_bbox_local"].to(device, non_blocking=True))
    profile_bbox_local_mask = batch["profile_bbox_local_mask"].to(device, non_blocking=True)
    count_classes = batch["count_classes"].to(device, non_blocking=True)
    count_mask = batch["count_mask"].to(device, non_blocking=True)
    geometry_mean, geometry_std = regression_stat_tensors(geometry_stats, GEOMETRY_KEYS, device)
    geometry_target = (geometry - geometry_mean) / geometry_std
    profile_curve_params = finite_training_tensor(batch["profile_curve_params"].to(device, non_blocking=True))
    profile_curve_param_mask = batch["profile_curve_param_mask"].to(device, non_blocking=True)
    profile_curve_params_local = finite_training_tensor(batch["profile_curve_params_local"].to(device, non_blocking=True))
    profile_curve_param_local_mask = batch["profile_curve_param_local_mask"].to(device, non_blocking=True)
    profile_curve_valid_mask = batch["profile_curve_valid_mask"].to(device, non_blocking=True)
    profile_curve_loop_id = batch["profile_curve_loop_id"].to(device, non_blocking=True)
    profile_curve_loop_id_mask = batch["profile_curve_loop_id_mask"].to(device, non_blocking=True)
    curve_param_mean, curve_param_std = regression_stat_tensors(
        profile_curve_param_stats,
        PROFILE_CURVE_PARAM_KEYS,
        device,
    )
    profile_curve_param_target = (profile_curve_params - curve_param_mean.view(1, 1, -1)) / curve_param_std.view(1, 1, -1)

    profile_targets = {
        "profile_bbox_local": profile_bbox_local,
        "profile_bbox_local_mask": profile_bbox_local_mask,
        "profile_curve_params_local": profile_curve_params_local,
        "profile_curve_param_local_mask": profile_curve_param_local_mask,
        "profile_curve_type_targets": curve_type_targets,
        "profile_curve_outer_targets": curve_outer_targets,
        "profile_curve_valid_mask": profile_curve_valid_mask,
        "profile_curve_loop_id": profile_curve_loop_id,
        "profile_curve_loop_id_mask": profile_curve_loop_id_mask,
        "count_classes": count_classes,
        "count_mask": count_mask,
        "class_targets": class_targets,
        "theta": theta,
        "theta_mask": theta_mask,
        "geometry": geometry,
        "geometry_mask": geometry_mask,
        "action_expert_route_source": str(loss_cfg.get("action_expert_route_source", "pred")),
        "action_expert_gt_route_prob": float(loss_cfg.get("action_expert_gt_route_prob", 0.5)),
        "typed_condition_source": str(loss_cfg.get("typed_condition_source", "pred")),
        "typed_condition_gt_probability": float(loss_cfg.get("typed_condition_gt_probability", 1.0)),
        "feature_grammar_type_source": str(loss_cfg.get("feature_grammar_type_source", "config")),
        "feature_grammar_valid_source": str(loss_cfg.get("feature_grammar_valid_source", "config")),
        "feature_grammar_gt_type_prob": float(loss_cfg.get("feature_grammar_gt_type_prob", 1.0)),
        "feature_grammar_gt_valid_prob": float(loss_cfg.get("feature_grammar_gt_valid_prob", 1.0)),
        "enable_typed_fsq_geometry": bool(
            float(loss_cfg.get("pure_geometry_code", 0.0)) > 0.0
            or float(loss_cfg.get("pure_grammar", 0.0)) > 0.0
            or float(loss_cfg.get("typed_fsq_code_ce", 0.0)) > 0.0
            or float(loss_cfg.get("typed_fsq_decoded", 0.0)) > 0.0
        ),
    }
    if "typed_fsq_token_indices" in batch and "typed_fsq_token_mask" in batch:
        profile_targets["typed_fsq_target_indices"] = batch["typed_fsq_token_indices"].to(
            device,
            non_blocking=True,
        )
        profile_targets["typed_fsq_target_mask"] = batch["typed_fsq_token_mask"].to(
            device,
            non_blocking=True,
        )
    outputs = model_forward(model, current, next_tokens, goal, batch, profile_targets=profile_targets)
    if numerics_context is not None:
        output_summary, output_details = inspect_tensor_tree(outputs, "model_outputs")
        if distributed_any(output_summary.found, device):
            write_failure_report(
                failure_run_dir,
                context={**numerics_context, "phase": "post_forward_output_check"},
                summary=output_summary,
                details=output_details,
            )
            raise FloatingPointError(
                "Non-finite model output detected on at least one rank before loss computation; "
                f"local_summary={output_summary.to_dict()}"
            )
    planner_pred_next_mse: torch.Tensor | None = None
    if "gt_r_next" in batch:
        gt_next_tokens = batch["gt_r_next"].to(device, non_blocking=True)
        planner_pred_next_mse = F.mse_loss(next_tokens.float(), gt_next_tokens.float())
    class_logits = outputs["class_logits"]
    predicted_theta = outputs["theta"].float()
    predicted_geometry = outputs.get("geometry")
    predicted_curve_params = outputs.get("profile_curve_params")
    predicted_bbox_prior = outputs.get("profile_bbox_prior_local")
    predicted_bbox_final = outputs.get("profile_bbox_final_local")
    predicted_bbox_delta = outputs.get("profile_bbox_delta_local")
    predicted_bbox_gate = outputs.get("profile_bbox_gate")
    predicted_bbox_anchor = outputs.get("profile_bbox_anchor_local")
    predicted_bbox_calculated = outputs.get("profile_bbox_calculated_local")
    predicted_bbox_center_size_prior = outputs.get("profile_bbox_center_size_prior_local")
    predicted_bbox_center_size_final = outputs.get("profile_bbox_center_size_final_local")
    predicted_bbox_token_logits = outputs.get("profile_bbox_token_logits")
    bbox_token_range_low = outputs.get("profile_bbox_token_range_low")
    bbox_token_range_high = outputs.get("profile_bbox_token_range_high")
    bbox_token_coordinate_scale = outputs.get("profile_bbox_token_coordinate_scale")
    count_logits = outputs.get("count_logits")
    predicted_curve_params_local = outputs.get("profile_curve_params_local")
    predicted_curve_params_local_normalized = outputs.get("profile_curve_params_local_normalized")
    predicted_curve_params_relative = outputs.get("profile_curve_params_relative")
    predicted_curve_params_bbox_relative = outputs.get("profile_curve_params_bbox_relative")
    predicted_curve_relative_token_logits = outputs.get("profile_curve_relative_token_logits")
    curve_relative_token_range_low = outputs.get("profile_curve_relative_token_range_low")
    curve_relative_token_range_high = outputs.get("profile_curve_relative_token_range_high")
    curve_type_logits = outputs.get("profile_curve_type_logits")
    curve_outer_logits = outputs.get("profile_curve_outer_logits")
    curve_valid_logits = outputs.get("curve_valid_logits")
    curve_loop_id_logits = outputs.get("curve_loop_id_logits")
    same_loop_logits = outputs.get("same_loop_logits")
    same_loop_logits_raw = outputs.get("same_loop_logits_raw")
    next_curve_logits = outputs.get("next_curve_logits")
    moe_load_balance_loss = outputs.get("moe_load_balance_loss")
    moe_usage_metrics = outputs.get("moe_usage_metrics")
    fusion_usage_metrics = outputs.get("fusion_usage_metrics")
    profile_embedding_pred = outputs.get("profile_embedding")
    profile_bbox_token_embedding_pred = outputs.get("profile_bbox_token_embedding")
    profile_count_token_embedding_pred = outputs.get("profile_count_token_embedding")
    profile_curve_token_embeddings_pred = outputs.get("profile_curve_token_embeddings")
    profile_encoder_outputs = outputs.get("profile_encoder_outputs")
    bbox_embedding_pred = outputs.get("bbox_embedding")
    bbox_encoder_outputs = outputs.get("bbox_encoder_outputs")
    profile_geometry_code_logits = outputs.get("profile_geometry_code_logits")
    profile_geometry_bbox_pred = outputs.get("profile_geometry_bbox_local")
    profile_geometry_curve_pred = outputs.get("profile_geometry_curve_params_local")
    profile_geometry_vq_outputs = outputs.get("profile_geometry_vq_outputs")
    typed_discrete_token_pred = outputs.get("typed_discrete_token")
    typed_discrete_outputs = outputs.get("typed_discrete_tokenizer_outputs")
    typed_topology_global_token_pred = outputs.get("typed_topology_global_token")
    typed_topology_curve_tokens_pred = outputs.get("typed_topology_curve_tokens")
    typed_topology_outputs = outputs.get("typed_topology_tokenizer_outputs")
    typed_continuous_code_logits = outputs.get("typed_continuous_code_logits")
    typed_continuous_outputs = outputs.get("typed_continuous_tokenizer_outputs")
    typed_continuous_theta_pred = outputs.get("typed_continuous_theta")
    typed_continuous_sketch_pred = outputs.get("typed_continuous_sketch")
    typed_continuous_bbox_pred = outputs.get("typed_continuous_bbox_local")
    typed_continuous_curve_pred = outputs.get("typed_continuous_curve_params_local")
    typed_fsq_code_logits = outputs.get("typed_fsq_code_logits")
    typed_fsq_target_indices = outputs.get("typed_fsq_target_token_indices")
    typed_fsq_target_mask = outputs.get("typed_fsq_target_token_mask")
    if "typed_fsq_token_indices" in batch and "typed_fsq_token_mask" in batch:
        typed_fsq_target_indices = batch["typed_fsq_token_indices"].to(device, non_blocking=True)
        typed_fsq_target_mask = batch["typed_fsq_token_mask"].to(device, non_blocking=True)
    typed_fsq_theta_pred = outputs.get("typed_fsq_theta_raw")
    typed_fsq_sketch_pred = outputs.get("typed_fsq_sketch_raw")
    typed_fsq_bbox_pred = outputs.get("typed_fsq_bbox_local")
    typed_fsq_curve_pred = outputs.get("typed_fsq_curve_params_local")
    feature_curve_params_by_type = outputs.get("feature_curve_params_by_type")
    feature_curve_params_local = outputs.get("feature_curve_params_local")
    feature_bbox_from_curves = outputs.get("feature_bbox_from_curves_local")
    feature_grammar_valid_mask = outputs.get("feature_grammar_valid_mask")
    feature_illegal_slot_mask = outputs.get("feature_illegal_slot_mask")

    class_loss = torch.zeros((), dtype=torch.float32, device=device)
    metrics: dict[str, float] = {
        "curriculum_stage": float(loss_cfg.get("_curriculum_stage_index", 0.0)),
        "curriculum_position": float(loss_cfg.get("_curriculum_position", 0.0)),
    }
    for output_key, metric_key in (
        ("typed_discrete_condition_gt_fraction", "typed_discrete_condition_gt_fraction"),
        ("typed_topology_condition_gt_fraction", "typed_topology_condition_gt_fraction"),
        ("typed_fsq_type_condition_gt_fraction", "typed_fsq_type_condition_gt_fraction"),
        ("typed_fsq_valid_condition_gt_fraction", "typed_fsq_valid_condition_gt_fraction"),
    ):
        value = outputs.get(output_key)
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            metrics[metric_key] = value.detach().float().item()
    if planner_pred_next_mse is not None:
        metrics["planner_pred_next_vs_gt_next_mse"] = planner_pred_next_mse.detach().float().item()
    head_weights = loss_cfg.get("heads", {})
    focal_gamma = float(loss_cfg.get("classification_focal_gamma", loss_cfg.get("focal_gamma", 0.0)))
    for key in CLASS_KEYS:
        logits = class_logits[key].float()
        target = class_targets[key]
        weight = float(head_weights.get(key, 1.0))
        applicable = classification_applicability_mask(batch, key, loss_cfg, device)
        metrics[f"{key}_applicable_rate"] = float(applicable.float().mean().item())
        if bool(applicable.any().item()):
            active_logits = logits[applicable]
            active_target = target[applicable]
            accuracy = (active_logits.argmax(dim=-1) == active_target).float().mean()
            if weight > 0.0:
                ce = classification_ce(
                    active_logits,
                    active_target,
                    focal_gamma,
                    class_weight_tensor(key, vocab, loss_cfg, device),
                )
                class_loss = class_loss + weight * ce
            else:
                ce = active_logits.sum() * 0.0
        else:
            active_logits = logits[:0]
            active_target = target[:0]
            accuracy = logits.sum() * 0.0
            ce = logits.sum() * 0.0
        metrics[f"{key}_ce"] = ce.detach().float().item()
        metrics[f"{key}_acc"] = accuracy.detach().float().item()
        if key in {"operation", "action_type"}:
            metrics.update(categorical_health_metrics(logits, prefix=key))
        if key == "operation" and active_target.numel() > 0:
            metrics.update(multiclass_quality_metrics(active_logits, active_target, prefix=key))

    theta_loss = masked_smooth_l1(predicted_theta, theta_target.float(), theta_mask)
    theta_pred_value = predicted_theta * theta_std + theta_mean
    theta_mae = masked_mae(theta_pred_value, theta, theta_mask)
    geometry_loss = torch.zeros((), dtype=torch.float32, device=device)
    geometry_mae = torch.zeros((), dtype=torch.float32, device=device)
    if isinstance(predicted_geometry, torch.Tensor):
        predicted_geometry = predicted_geometry.float()
        geometry_loss = masked_smooth_l1(predicted_geometry, geometry_target.float(), geometry_mask)
        geometry_pred_value = predicted_geometry * geometry_std + geometry_mean
        geometry_mae = masked_mae(geometry_pred_value, geometry, geometry_mask)
    else:
        geometry_pred_value = None

    profile_bbox_prior_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_prior_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_final_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_final_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_anchor_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_calculated_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_center_size_prior_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_center_size_final_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_center_size_prior_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_center_size_final_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_token_ce = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_token_acc = torch.zeros((), dtype=torch.float32, device=device)
    profile_bbox_token_bin_mae = torch.zeros((), dtype=torch.float32, device=device)
    bbox_loss_parameterization = str(loss_cfg.get("bbox_parameterization", "corners"))
    bbox_center_size_target = bbox_corners_to_center_size(profile_bbox_local.float())
    bbox_center_size_target_mask = bbox_center_size_mask(profile_bbox_local_mask)
    if (
        isinstance(predicted_bbox_token_logits, torch.Tensor)
        and isinstance(bbox_token_range_low, torch.Tensor)
        and isinstance(bbox_token_range_high, torch.Tensor)
    ):
        bbox_token_target = bbox_center_size_to_token_space(
            bbox_center_size_target,
            bbox_token_coordinate_scale if isinstance(bbox_token_coordinate_scale, torch.Tensor) else 10.0,
        )
        profile_bbox_token_ce, profile_bbox_token_acc, profile_bbox_token_bin_mae = masked_token_ce_and_metrics(
            predicted_bbox_token_logits,
            bbox_token_target,
            bbox_center_size_target_mask,
            bbox_token_range_low,
            bbox_token_range_high,
        )
    if isinstance(predicted_bbox_prior, torch.Tensor):
        if bbox_loss_parameterization == "center_size" and isinstance(predicted_bbox_center_size_prior, torch.Tensor):
            profile_bbox_prior_loss = masked_smooth_l1(
                predicted_bbox_center_size_prior.float(),
                bbox_center_size_target,
                bbox_center_size_target_mask,
            )
            profile_bbox_center_size_prior_loss = profile_bbox_prior_loss
        else:
            profile_bbox_prior_loss = masked_smooth_l1(
                predicted_bbox_prior.float(),
                profile_bbox_local.float(),
                profile_bbox_local_mask,
            )
        profile_bbox_prior_mae = masked_mae(
            predicted_bbox_prior.float(),
            profile_bbox_local.float(),
            profile_bbox_local_mask,
        )
        if isinstance(predicted_bbox_center_size_prior, torch.Tensor):
            profile_bbox_center_size_prior_mae = masked_mae(
                predicted_bbox_center_size_prior.float(),
                bbox_center_size_target,
                bbox_center_size_target_mask,
            )
            if bbox_loss_parameterization != "center_size":
                profile_bbox_center_size_prior_loss = masked_smooth_l1(
                    predicted_bbox_center_size_prior.float(),
                    bbox_center_size_target,
                    bbox_center_size_target_mask,
                )
    if isinstance(predicted_bbox_final, torch.Tensor):
        if bbox_loss_parameterization == "center_size" and isinstance(predicted_bbox_center_size_final, torch.Tensor):
            profile_bbox_final_loss = masked_smooth_l1(
                predicted_bbox_center_size_final.float(),
                bbox_center_size_target,
                bbox_center_size_target_mask,
            )
            profile_bbox_center_size_final_loss = profile_bbox_final_loss
        else:
            profile_bbox_final_loss = masked_smooth_l1(
                predicted_bbox_final.float(),
                profile_bbox_local.float(),
                profile_bbox_local_mask,
            )
        profile_bbox_final_mae = masked_mae(
            predicted_bbox_final.float(),
            profile_bbox_local.float(),
            profile_bbox_local_mask,
        )
        if isinstance(predicted_bbox_center_size_final, torch.Tensor):
            profile_bbox_center_size_final_mae = masked_mae(
                predicted_bbox_center_size_final.float(),
                bbox_center_size_target,
                bbox_center_size_target_mask,
            )
            if bbox_loss_parameterization != "center_size":
                profile_bbox_center_size_final_loss = masked_smooth_l1(
                    predicted_bbox_center_size_final.float(),
                    bbox_center_size_target,
                    bbox_center_size_target_mask,
                )
    if isinstance(predicted_bbox_anchor, torch.Tensor):
        profile_bbox_anchor_mae = masked_mae(
            predicted_bbox_anchor.float(),
            profile_bbox_local.float(),
            profile_bbox_local_mask,
        )
    if isinstance(predicted_bbox_calculated, torch.Tensor):
        profile_bbox_calculated_mae = masked_mae(
            predicted_bbox_calculated.float(),
            profile_bbox_local.float(),
            profile_bbox_local_mask,
        )
    bbox_residual_reg, bbox_non_worse, bbox_order, bbox_gate_metrics = bbox_gate_losses_and_metrics(
        predicted_bbox_prior if isinstance(predicted_bbox_prior, torch.Tensor) else None,
        predicted_bbox_final if isinstance(predicted_bbox_final, torch.Tensor) else None,
        predicted_bbox_delta if isinstance(predicted_bbox_delta, torch.Tensor) else None,
        predicted_bbox_gate if isinstance(predicted_bbox_gate, torch.Tensor) else None,
        profile_bbox_local.float(),
        profile_bbox_local_mask,
        non_worse_margin=float(loss_cfg.get("bbox_non_worse_margin", 0.0)),
    )

    count_loss = torch.zeros((), dtype=torch.float32, device=device)
    count_metrics: dict[str, float] = {}
    if isinstance(count_logits, dict):
        count_loss, count_metrics = count_classification_loss_and_metrics(count_logits, count_classes, count_mask)

    sketch_basis_loss = torch.zeros((), dtype=torch.float32, device=device)
    if isinstance(geometry_pred_value, torch.Tensor):
        sketch_basis_loss = sketch_basis_constraint(geometry_pred_value.float(), geometry_mask, GEOMETRY_KEYS)

    profile_curve_type_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_outer_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_param_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_param_local_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_param_normalized_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_param_relative_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_relative_token_ce = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_relative_token_acc = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_relative_token_bin_mae = torch.zeros((), dtype=torch.float32, device=device)
    curve_valid_loss = torch.zeros((), dtype=torch.float32, device=device)
    curve_loop_id_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_type_acc = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_outer_acc = torch.zeros((), dtype=torch.float32, device=device)
    curve_valid_acc = torch.zeros((), dtype=torch.float32, device=device)
    curve_loop_id_acc = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_param_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_param_local_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_param_normalized_mae = torch.zeros((), dtype=torch.float32, device=device)
    profile_curve_param_relative_mae = torch.zeros((), dtype=torch.float32, device=device)
    endpoint_connection = torch.zeros((), dtype=torch.float32, device=device)
    endpoint_connection_mae = torch.zeros((), dtype=torch.float32, device=device)
    loop_closure = torch.zeros((), dtype=torch.float32, device=device)
    loop_closure_mae = torch.zeros((), dtype=torch.float32, device=device)
    same_loop_loss = torch.zeros((), dtype=torch.float32, device=device)
    same_loop_symmetry_loss = torch.zeros((), dtype=torch.float32, device=device)
    same_loop_metrics: dict[str, float] = {}
    next_curve_loss = torch.zeros((), dtype=torch.float32, device=device)
    next_curve_metrics: dict[str, float] = {}
    curve_relative_loss = torch.zeros((), dtype=torch.float32, device=device)
    curve_relative_mae = torch.zeros((), dtype=torch.float32, device=device)
    sampled_curve_loss = torch.zeros((), dtype=torch.float32, device=device)
    bbox_curve_consistency = torch.zeros((), dtype=torch.float32, device=device)
    curve_implied_bbox_consistency = torch.zeros((), dtype=torch.float32, device=device)
    curve_implied_bbox_mae = torch.zeros((), dtype=torch.float32, device=device)
    feature_step_geometry_constraint = torch.zeros((), dtype=torch.float32, device=device)
    feature_step_geometry_metrics: dict[str, float] = {}
    feature_line_param_loss = torch.zeros((), dtype=torch.float32, device=device)
    feature_circle_param_loss = torch.zeros((), dtype=torch.float32, device=device)
    feature_arc_param_loss = torch.zeros((), dtype=torch.float32, device=device)
    feature_ellipse_param_loss = torch.zeros((), dtype=torch.float32, device=device)
    feature_bbox_from_curves_loss = torch.zeros((), dtype=torch.float32, device=device)
    feature_bbox_from_curves_mae = torch.zeros((), dtype=torch.float32, device=device)
    feature_profile_closed_loss = torch.zeros((), dtype=torch.float32, device=device)
    feature_grammar_violation_loss = torch.zeros((), dtype=torch.float32, device=device)
    feature_step_metrics: dict[str, float] = {}
    sampled_curve_metrics: dict[str, float] = {}
    profile_embedding_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_embedding_smooth_l1 = torch.zeros((), dtype=torch.float32, device=device)
    profile_embedding_cosine = torch.zeros((), dtype=torch.float32, device=device)
    profile_structured_embedding_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_structured_metrics: dict[str, float] = {}
    profile_encoder_recon_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_encoder_metrics: dict[str, float] = {}
    bbox_embedding_loss = torch.zeros((), dtype=torch.float32, device=device)
    bbox_embedding_smooth_l1 = torch.zeros((), dtype=torch.float32, device=device)
    bbox_embedding_cosine = torch.zeros((), dtype=torch.float32, device=device)
    bbox_encoder_recon_loss = torch.zeros((), dtype=torch.float32, device=device)
    bbox_encoder_metrics: dict[str, float] = {}
    profile_geometry_code_ce = torch.zeros((), dtype=torch.float32, device=device)
    profile_geometry_code_acc = torch.zeros((), dtype=torch.float32, device=device)
    profile_geometry_vq_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_geometry_vq_codebook_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_geometry_vq_commitment_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_geometry_recon_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_geometry_recon_metrics: dict[str, float] = {}
    profile_geometry_decoded_loss = torch.zeros((), dtype=torch.float32, device=device)
    profile_geometry_decoded_metrics: dict[str, float] = {}
    typed_discrete_recon_loss = torch.zeros((), dtype=torch.float32, device=device)
    typed_discrete_metrics: dict[str, float] = {}
    typed_discrete_token_alignment = torch.zeros((), dtype=torch.float32, device=device)
    typed_discrete_token_smooth = torch.zeros((), dtype=torch.float32, device=device)
    typed_discrete_token_cosine = torch.zeros((), dtype=torch.float32, device=device)
    typed_topology_recon_loss = torch.zeros((), dtype=torch.float32, device=device)
    typed_topology_metrics: dict[str, float] = {}
    typed_topology_token_alignment = torch.zeros((), dtype=torch.float32, device=device)
    typed_topology_global_smooth = torch.zeros((), dtype=torch.float32, device=device)
    typed_topology_global_cosine = torch.zeros((), dtype=torch.float32, device=device)
    typed_topology_curve_smooth = torch.zeros((), dtype=torch.float32, device=device)
    typed_topology_curve_cosine = torch.zeros((), dtype=torch.float32, device=device)
    typed_continuous_code_ce = torch.zeros((), dtype=torch.float32, device=device)
    typed_continuous_code_acc = torch.zeros((), dtype=torch.float32, device=device)
    typed_continuous_vq_loss = torch.zeros((), dtype=torch.float32, device=device)
    typed_continuous_recon_loss = torch.zeros((), dtype=torch.float32, device=device)
    typed_continuous_recon_metrics: dict[str, float] = {}
    typed_continuous_decoded_loss = torch.zeros((), dtype=torch.float32, device=device)
    typed_continuous_decoded_metrics: dict[str, float] = {}
    typed_fsq_code_ce = torch.zeros((), dtype=torch.float32, device=device)
    typed_fsq_code_acc = torch.zeros((), dtype=torch.float32, device=device)
    typed_fsq_decoded_loss = torch.zeros((), dtype=torch.float32, device=device)
    typed_fsq_decoded_metrics: dict[str, float] = {}
    curve_params_relative_target: torch.Tensor | None = None
    curve_params_relative_mask: torch.Tensor | None = None
    curve_loss_slot_mask = profile_curve_valid_mask if bool(loss_cfg.get("curve_loss_valid_only", False)) else None
    if isinstance(curve_type_logits, torch.Tensor):
        type_ce = F.cross_entropy(
            curve_type_logits.float().reshape(-1, curve_type_logits.shape[-1]),
            curve_type_targets.reshape(-1),
            reduction="none",
        ).reshape_as(curve_type_targets)
        if curve_loss_slot_mask is not None:
            slot_mask_f = curve_loss_slot_mask.float()
            profile_curve_type_loss = (type_ce * slot_mask_f).sum() / slot_mask_f.sum().clamp(min=1.0)
            profile_curve_type_acc = (
                ((curve_type_logits.float().argmax(dim=-1) == curve_type_targets).float() * slot_mask_f).sum()
                / slot_mask_f.sum().clamp(min=1.0)
            )
        else:
            profile_curve_type_loss = type_ce.mean()
            profile_curve_type_acc = (curve_type_logits.float().argmax(dim=-1) == curve_type_targets).float().mean()
    if isinstance(curve_outer_logits, torch.Tensor):
        outer_ce = F.cross_entropy(
            curve_outer_logits.float().reshape(-1, curve_outer_logits.shape[-1]),
            curve_outer_targets.reshape(-1),
            reduction="none",
        ).reshape_as(curve_outer_targets)
        if curve_loss_slot_mask is not None:
            slot_mask_f = curve_loss_slot_mask.float()
            profile_curve_outer_loss = (outer_ce * slot_mask_f).sum() / slot_mask_f.sum().clamp(min=1.0)
            profile_curve_outer_acc = (
                ((curve_outer_logits.float().argmax(dim=-1) == curve_outer_targets).float() * slot_mask_f).sum()
                / slot_mask_f.sum().clamp(min=1.0)
            )
        else:
            profile_curve_outer_loss = outer_ce.mean()
            profile_curve_outer_acc = (curve_outer_logits.float().argmax(dim=-1) == curve_outer_targets).float().mean()
    if isinstance(curve_valid_logits, torch.Tensor):
        valid_target = profile_curve_valid_mask.float()
        curve_valid_values = curve_valid_logits.float()
        curve_valid_loss = F.binary_cross_entropy_with_logits(curve_valid_values, valid_target)
        curve_valid_prediction = curve_valid_values > 0.0
        curve_valid_acc = (curve_valid_prediction == profile_curve_valid_mask).float().mean()
        true_positive = (curve_valid_prediction & profile_curve_valid_mask).float().sum()
        false_positive = (curve_valid_prediction & ~profile_curve_valid_mask).float().sum()
        false_negative = ((~curve_valid_prediction) & profile_curve_valid_mask).float().sum()
        true_negative = ((~curve_valid_prediction) & ~profile_curve_valid_mask).float().sum()
        precision = true_positive / (true_positive + false_positive).clamp(min=1.0)
        recall = true_positive / (true_positive + false_negative).clamp(min=1.0)
        negative_recall = true_negative / (true_negative + false_positive).clamp(min=1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp(min=1.0e-8)
        metrics.update(
            {
                "curve_valid_pred_positive_rate": curve_valid_prediction.float().mean().detach().item(),
                "curve_valid_target_positive_rate": valid_target.mean().detach().item(),
                "curve_valid_positive_precision": precision.detach().item(),
                "curve_valid_positive_recall": recall.detach().item(),
                "curve_valid_negative_recall": negative_recall.detach().item(),
                "curve_valid_positive_f1": f1.detach().item(),
                "curve_valid_logits_std": curve_valid_values.detach().std(unbiased=False).item(),
                "curve_valid_zero_logits_fraction": (curve_valid_values.detach().abs() <= 1.0e-12).float().mean().item(),
            }
        )
    count_valid_consistency_loss, count_valid_metrics = count_valid_consistency_loss_and_metrics(
        curve_valid_logits if isinstance(curve_valid_logits, torch.Tensor) else None,
        geometry,
        geometry_mask,
    )
    moe_load_balance = torch.zeros((), dtype=torch.float32, device=device)
    if isinstance(moe_load_balance_loss, torch.Tensor):
        moe_load_balance = moe_load_balance_loss.float()
    if isinstance(curve_loop_id_logits, torch.Tensor):
        loop_targets = profile_curve_loop_id.clamp(max=curve_loop_id_logits.shape[-1] - 1)
        loop_mask_f = profile_curve_loop_id_mask.float()
        loop_ce = F.cross_entropy(
            curve_loop_id_logits.float().reshape(-1, curve_loop_id_logits.shape[-1]),
            loop_targets.reshape(-1),
            reduction="none",
        ).reshape_as(loop_targets)
        curve_loop_id_loss = (loop_ce * loop_mask_f).sum() / loop_mask_f.sum().clamp(min=1.0)
        curve_loop_id_acc = (
            ((curve_loop_id_logits.float().argmax(dim=-1) == loop_targets).float() * loop_mask_f).sum()
            / loop_mask_f.sum().clamp(min=1.0)
        )
    next_curve_target, next_curve_mask, closure_target, closure_mask, topology_target_metrics = build_loop_adjacency_from_targets(
        profile_curve_valid_mask,
        profile_curve_loop_id,
        profile_curve_loop_id_mask,
        profile_curve_params_local,
        profile_curve_param_local_mask,
        topology_target_mode=str(loss_cfg.get("topology_target_mode", "slot_order")),
        return_metrics=True,
    )
    same_loop_loss, same_loop_symmetry_loss, same_loop_metrics = same_loop_loss_and_metrics(
        same_loop_logits if isinstance(same_loop_logits, torch.Tensor) else None,
        same_loop_logits_raw if isinstance(same_loop_logits_raw, torch.Tensor) else None,
        profile_curve_valid_mask,
        profile_curve_loop_id,
        profile_curve_loop_id_mask,
    )
    next_curve_loss, next_curve_metrics = next_curve_loss_and_metrics(
        next_curve_logits if isinstance(next_curve_logits, torch.Tensor) else None,
        next_curve_target,
        next_curve_mask,
        profile_curve_valid_mask,
        profile_curve_loop_id_mask,
    )
    next_curve_metrics.update(topology_target_metrics)
    if isinstance(predicted_curve_params, torch.Tensor):
        predicted_curve_params = predicted_curve_params.float()
        curve_param_mask_f = profile_curve_param_mask.float()
        curve_loss_per_value = F.smooth_l1_loss(
            predicted_curve_params,
            profile_curve_param_target.float(),
            reduction="none",
        )
        profile_curve_param_loss = (
            (curve_loss_per_value * curve_param_mask_f).sum()
            / curve_param_mask_f.sum().clamp(min=1.0)
        )
        curve_pred_value = predicted_curve_params * curve_param_std.view(1, 1, -1) + curve_param_mean.view(1, 1, -1)
        profile_curve_param_mae = (
            ((curve_pred_value - profile_curve_params).abs() * curve_param_mask_f).sum()
            / curve_param_mask_f.sum().clamp(min=1.0)
        )
    if isinstance(predicted_curve_params_local, torch.Tensor):
        predicted_curve_params_local = predicted_curve_params_local.float()
        profile_curve_param_local_loss = masked_smooth_l1(
            predicted_curve_params_local,
            profile_curve_params_local.float(),
            profile_curve_param_local_mask,
        )
        profile_curve_param_local_mae = masked_mae(
            predicted_curve_params_local,
            profile_curve_params_local.float(),
            profile_curve_param_local_mask,
        )
        # v1 used adjacent slots directly. v2 reuses the loop-order fallback
        # built above so endpoint and closure supervision are aligned.
        endpoint_connection, endpoint_connection_mae, loop_closure, loop_closure_mae = loop_endpoint_losses(
            predicted_curve_params_local,
            profile_curve_param_local_mask,
            next_curve_target,
            next_curve_mask,
            closure_target,
            closure_mask,
        )
        bbox_for_curve_consistency = (
            predicted_bbox_final.float() if isinstance(predicted_bbox_final, torch.Tensor) else profile_bbox_local.float()
        )
        bbox_curve_consistency = bbox_curve_consistency_loss(
            predicted_curve_params_local,
            bbox_for_curve_consistency,
            profile_curve_param_local_mask,
            profile_curve_valid_mask,
        )
        if isinstance(predicted_bbox_final, torch.Tensor) and float(loss_cfg.get("curve_implied_bbox_consistency", 0.0)) > 0.0:
            curve_implied_bbox_consistency, curve_implied_bbox_mae = curve_implied_bbox_loss_and_mae(
                predicted_curve_params_local,
                predicted_bbox_final.float(),
                profile_curve_param_local_mask,
                profile_curve_valid_mask,
            )
        feature_step_constraint_cfg = loss_cfg.get("feature_step_geometry_constraint_cfg", {})
        feature_step_geometry_constraint, feature_step_geometry_metrics = feature_step_geometry_constraint_loss_and_metrics(
            predicted_curve_params_local,
            predicted_bbox_final.float() if isinstance(predicted_bbox_final, torch.Tensor) else profile_bbox_local.float(),
            profile_curve_param_local_mask,
            profile_curve_valid_mask,
            curve_type_targets,
            curve_vocab["type"],
            min_radius=float(feature_step_constraint_cfg.get("min_radius", 1.0e-3)),
            min_curve_length=float(feature_step_constraint_cfg.get("min_curve_length", 1.0e-3)),
            radius_weight=float(feature_step_constraint_cfg.get("radius_weight", 1.0)),
            degenerate_weight=float(feature_step_constraint_cfg.get("degenerate_weight", 1.0)),
            arc_consistency_weight=float(feature_step_constraint_cfg.get("arc_consistency_weight", 1.0)),
            bbox_containment_weight=float(feature_step_constraint_cfg.get("bbox_containment_weight", 0.0)),
        )
        sampled_curve_loss, sampled_curve_metrics = sampled_curve_loss_and_metrics(
            predicted_curve_params_local,
            profile_curve_params_local.float(),
            profile_curve_param_local_mask,
            profile_curve_valid_mask,
            curve_type_targets,
            curve_vocab["type"],
            num_samples=int(loss_cfg.get("sampled_curve_num_points", 16)),
        )
    feature_losses, feature_step_metrics = feature_step_type_specific_losses_and_metrics(
        feature_curve_params_by_type,
        profile_curve_params_local=profile_curve_params_local,
        profile_curve_param_local_mask=profile_curve_param_local_mask,
        profile_curve_valid_mask=profile_curve_valid_mask,
        curve_type_targets=curve_type_targets,
        curve_vocab=curve_vocab["type"],
    )
    feature_line_param_loss = feature_losses["feature_line_param_smooth_l1"]
    feature_circle_param_loss = feature_losses["feature_circle_param_smooth_l1"]
    feature_arc_param_loss = feature_losses["feature_arc_param_smooth_l1"]
    feature_ellipse_param_loss = feature_losses["feature_ellipse_param_smooth_l1"]
    if isinstance(feature_bbox_from_curves, torch.Tensor):
        feature_bbox_from_curves_loss = masked_smooth_l1(
            feature_bbox_from_curves.float(),
            profile_bbox_local.float(),
            profile_bbox_local_mask,
        )
        feature_bbox_from_curves_mae = masked_mae(
            feature_bbox_from_curves.float(),
            profile_bbox_local.float(),
            profile_bbox_local_mask,
        )
        mask_f = profile_bbox_local_mask.float()
        valid_item = profile_bbox_local_mask.any(dim=-1)
        feature_err = ((feature_bbox_from_curves.float() - profile_bbox_local.float()).abs() * mask_f).sum(dim=-1)
        feature_err = feature_err / mask_f.sum(dim=-1).clamp(min=1.0)
        if isinstance(predicted_bbox_prior, torch.Tensor) and bool(valid_item.any().item()):
            prior_err = ((predicted_bbox_prior.float() - profile_bbox_local.float()).abs() * mask_f).sum(dim=-1)
            prior_err = prior_err / mask_f.sum(dim=-1).clamp(min=1.0)
            feature_step_metrics["feature_bbox_vs_prior_improve_rate"] = (
                (feature_err[valid_item] <= prior_err[valid_item]).float().mean().detach().float().item()
            )
        else:
            feature_step_metrics["feature_bbox_vs_prior_improve_rate"] = 0.0
    if isinstance(feature_curve_params_local, torch.Tensor):
        feature_endpoint, feature_endpoint_mae, feature_loop, feature_loop_mae = loop_endpoint_losses(
            feature_curve_params_local,
            profile_curve_param_local_mask,
            next_curve_target,
            next_curve_mask,
            closure_target,
            closure_mask,
        )
        feature_profile_closed_loss = feature_endpoint + feature_loop
        feature_step_metrics["feature_profile_endpoint"] = feature_endpoint.detach().float().item()
        feature_step_metrics["feature_profile_endpoint_mae"] = feature_endpoint_mae.detach().float().item()
        feature_step_metrics["feature_profile_loop_closure"] = feature_loop.detach().float().item()
        feature_step_metrics["feature_profile_loop_closure_mae"] = feature_loop_mae.detach().float().item()
    feature_grammar_violation_loss, grammar_metrics = feature_grammar_violation_loss_and_metrics(
        curve_type_logits if isinstance(curve_type_logits, torch.Tensor) else None,
        curve_type_targets,
        profile_curve_valid_mask,
        curve_vocab["type"],
        feature_illegal_slot_mask=feature_illegal_slot_mask,
    )
    feature_step_metrics.update(grammar_metrics)
    if isinstance(feature_grammar_valid_mask, torch.Tensor):
        valid_slot_mask = profile_curve_valid_mask.float()
        feature_step_metrics["feature_profile_closed_rate"] = 1.0 - min(
            1.0,
            float(feature_profile_closed_loss.detach().float().item()),
        )
        feature_step_metrics["feature_grammar_valid_rate"] = (
            (feature_grammar_valid_mask.bool().float() * valid_slot_mask).sum()
            / valid_slot_mask.sum().clamp(min=1.0)
        ).detach().float().item()
    if isinstance(predicted_curve_params_local_normalized, torch.Tensor):
        curve_params_normalized_target, curve_params_normalized_mask = normalize_curve_params_by_bbox(
            profile_curve_params_local,
            profile_bbox_local,
            profile_curve_param_local_mask,
            profile_bbox_local_mask,
        )
        profile_curve_param_normalized_loss = masked_smooth_l1(
            predicted_curve_params_local_normalized.float(),
            curve_params_normalized_target,
            curve_params_normalized_mask,
        )
        profile_curve_param_normalized_mae = masked_mae(
            predicted_curve_params_local_normalized.float(),
            curve_params_normalized_target,
            curve_params_normalized_mask,
        )
    if isinstance(predicted_curve_params_bbox_relative, torch.Tensor):
        curve_params_bbox_relative_target, curve_params_bbox_relative_mask = normalize_curve_params_by_bbox(
            profile_curve_params_local,
            profile_bbox_local,
            profile_curve_param_local_mask,
            profile_bbox_local_mask,
        )
        curve_relative_loss = masked_smooth_l1(
            predicted_curve_params_bbox_relative.float(),
            curve_params_bbox_relative_target,
            curve_params_bbox_relative_mask,
        )
        curve_relative_mae = masked_mae(
            predicted_curve_params_bbox_relative.float(),
            curve_params_bbox_relative_target,
            curve_params_bbox_relative_mask,
        )
        if float(loss_cfg.get("profile_curve_params_relative", 0.0)) > 0.0:
            profile_curve_param_relative_loss = curve_relative_loss
            profile_curve_param_relative_mae = curve_relative_mae
    if (
        not isinstance(predicted_curve_params_bbox_relative, torch.Tensor)
        and (isinstance(predicted_curve_params_relative, torch.Tensor) or isinstance(predicted_curve_relative_token_logits, torch.Tensor))
    ):
        curve_params_relative_target, curve_params_relative_mask = relative_curve_params_by_bbox(
            profile_curve_params_local,
            profile_bbox_local,
            profile_curve_param_local_mask,
            profile_bbox_local_mask,
        )
    if (
        isinstance(predicted_curve_relative_token_logits, torch.Tensor)
        and isinstance(curve_relative_token_range_low, torch.Tensor)
        and isinstance(curve_relative_token_range_high, torch.Tensor)
        and isinstance(curve_params_relative_target, torch.Tensor)
        and isinstance(curve_params_relative_mask, torch.Tensor)
    ):
        profile_curve_relative_token_ce, profile_curve_relative_token_acc, profile_curve_relative_token_bin_mae = (
            masked_token_ce_and_metrics(
                predicted_curve_relative_token_logits,
                curve_params_relative_target,
                curve_params_relative_mask,
                curve_relative_token_range_low,
                curve_relative_token_range_high,
            )
        )
    if (
        not isinstance(predicted_curve_params_bbox_relative, torch.Tensor)
        and
        isinstance(predicted_curve_params_relative, torch.Tensor)
        and isinstance(curve_params_relative_target, torch.Tensor)
        and isinstance(curve_params_relative_mask, torch.Tensor)
    ):
        profile_curve_param_relative_loss = masked_smooth_l1(
            predicted_curve_params_relative.float(),
            curve_params_relative_target,
            curve_params_relative_mask,
        )
        profile_curve_param_relative_mae = masked_mae(
            predicted_curve_params_relative.float(),
            curve_params_relative_target,
            curve_params_relative_mask,
        )
    if (
        not isinstance(predicted_curve_params_bbox_relative, torch.Tensor)
        and not isinstance(predicted_curve_params_relative, torch.Tensor)
        and isinstance(predicted_curve_params_local, torch.Tensor)
        and float(loss_cfg.get("loss_curve_relative", 0.0)) > 0.0
    ):
        pred_curve_relative, pred_curve_relative_mask = relative_curve_params_by_bbox(
            predicted_curve_params_local.float(),
            profile_bbox_local.float(),
            profile_curve_param_local_mask,
            profile_bbox_local_mask,
        )
        curve_params_relative_target, curve_params_relative_mask = relative_curve_params_by_bbox(
            profile_curve_params_local.float(),
            profile_bbox_local.float(),
            profile_curve_param_local_mask,
            profile_bbox_local_mask,
        )
        relative_mask = pred_curve_relative_mask & curve_params_relative_mask
        curve_relative_loss = masked_smooth_l1(
            pred_curve_relative,
            curve_params_relative_target,
            relative_mask,
        )
        curve_relative_mae = masked_mae(
            pred_curve_relative,
            curve_params_relative_target,
            relative_mask,
        )
        profile_curve_param_relative_loss = curve_relative_loss
        profile_curve_param_relative_mae = curve_relative_mae
    if isinstance(profile_encoder_outputs, dict):
        profile_encoder_recon_loss, profile_encoder_metrics = profile_encoder_reconstruction_loss_and_metrics(
            profile_encoder_outputs,
            profile_bbox_local=profile_bbox_local,
            profile_bbox_local_mask=profile_bbox_local_mask,
            profile_curve_params_local=profile_curve_params_local,
            profile_curve_param_local_mask=profile_curve_param_local_mask,
            curve_type_targets=curve_type_targets,
            curve_outer_targets=curve_outer_targets,
            profile_curve_valid_mask=profile_curve_valid_mask,
            profile_curve_loop_id=profile_curve_loop_id,
            profile_curve_loop_id_mask=profile_curve_loop_id_mask,
            count_classes=count_classes,
            count_mask=count_mask,
            weights=loss_cfg.get("profile_encoder_reconstruction_weights", {}),
        )
        profile_embedding_target = profile_encoder_outputs.get("embedding")
        if isinstance(profile_embedding_pred, torch.Tensor) and isinstance(profile_embedding_target, torch.Tensor):
            profile_embedding_smooth_l1 = F.smooth_l1_loss(
                profile_embedding_pred.float(),
                profile_embedding_target.float(),
            )
            profile_embedding_cosine = (
                1.0
                - F.cosine_similarity(
                    profile_embedding_pred.float(),
                    profile_embedding_target.float(),
                    dim=-1,
                ).mean()
            )
            profile_embedding_loss = (
                profile_embedding_smooth_l1
                + float(loss_cfg.get("profile_embedding_cosine_weight", 0.25)) * profile_embedding_cosine
            )
        profile_structured_embedding_loss, profile_structured_metrics = profile_structured_embedding_loss_and_metrics(
            profile_outputs=profile_encoder_outputs,
            bbox_pred=profile_bbox_token_embedding_pred if isinstance(profile_bbox_token_embedding_pred, torch.Tensor) else None,
            count_pred=profile_count_token_embedding_pred if isinstance(profile_count_token_embedding_pred, torch.Tensor) else None,
            curve_pred=profile_curve_token_embeddings_pred
            if isinstance(profile_curve_token_embeddings_pred, torch.Tensor)
            else None,
            curve_valid_mask=profile_curve_valid_mask,
            loss_cfg=loss_cfg,
        )
    if isinstance(bbox_encoder_outputs, dict):
        bbox_encoder_recon_loss, bbox_encoder_metrics = bbox_encoder_reconstruction_loss_and_metrics(
            bbox_encoder_outputs,
            profile_bbox_local=profile_bbox_local,
            profile_bbox_local_mask=profile_bbox_local_mask,
            count_classes=count_classes,
            count_mask=count_mask,
            weights=loss_cfg.get("bbox_encoder_reconstruction_weights", {}),
        )
        bbox_embedding_target = bbox_encoder_outputs.get("embedding")
        if isinstance(bbox_embedding_pred, torch.Tensor) and isinstance(bbox_embedding_target, torch.Tensor):
            bbox_embedding_smooth_l1 = F.smooth_l1_loss(
                bbox_embedding_pred.float(),
                bbox_embedding_target.float(),
            )
            bbox_embedding_cosine = (
                1.0
                - F.cosine_similarity(
                    bbox_embedding_pred.float(),
                    bbox_embedding_target.float(),
                    dim=-1,
                ).mean()
            )
            bbox_embedding_loss = (
                bbox_embedding_smooth_l1
                + float(loss_cfg.get("bbox_embedding_cosine_weight", 0.25)) * bbox_embedding_cosine
            )

    if isinstance(profile_geometry_vq_outputs, dict):
        code_indices = profile_geometry_vq_outputs.get("code_indices")
        if isinstance(profile_geometry_code_logits, torch.Tensor) and isinstance(code_indices, torch.Tensor):
            profile_geometry_code_ce, profile_geometry_code_acc = profile_geometry_code_loss_and_metrics(
                profile_geometry_code_logits,
                code_indices,
            )
        vq_loss_value = profile_geometry_vq_outputs.get("vq_loss")
        if isinstance(vq_loss_value, torch.Tensor):
            profile_geometry_vq_loss = vq_loss_value.float()
        codebook_loss_value = profile_geometry_vq_outputs.get("codebook_loss")
        if isinstance(codebook_loss_value, torch.Tensor):
            profile_geometry_vq_codebook_loss = codebook_loss_value.float()
        commitment_loss_value = profile_geometry_vq_outputs.get("commitment_loss")
        if isinstance(commitment_loss_value, torch.Tensor):
            profile_geometry_vq_commitment_loss = commitment_loss_value.float()
        profile_geometry_recon_loss, profile_geometry_recon_metrics = profile_geometry_geometry_loss_and_metrics(
            prefix="profile_geometry_recon",
            bbox_pred=profile_geometry_vq_outputs.get("bbox_local")
            if isinstance(profile_geometry_vq_outputs.get("bbox_local"), torch.Tensor)
            else None,
            curve_pred=profile_geometry_vq_outputs.get("curve_params_local")
            if isinstance(profile_geometry_vq_outputs.get("curve_params_local"), torch.Tensor)
            else None,
            profile_bbox_local=profile_bbox_local,
            profile_bbox_local_mask=profile_bbox_local_mask,
            profile_curve_params_local=profile_curve_params_local,
            profile_curve_param_local_mask=profile_curve_param_local_mask,
            weights=loss_cfg.get("profile_geometry_reconstruction_weights", {}),
        )

    if isinstance(profile_geometry_bbox_pred, torch.Tensor) or isinstance(profile_geometry_curve_pred, torch.Tensor):
        profile_geometry_decoded_loss, profile_geometry_decoded_metrics = profile_geometry_geometry_loss_and_metrics(
            prefix="profile_geometry_decoded",
            bbox_pred=profile_geometry_bbox_pred if isinstance(profile_geometry_bbox_pred, torch.Tensor) else None,
            curve_pred=profile_geometry_curve_pred if isinstance(profile_geometry_curve_pred, torch.Tensor) else None,
            profile_bbox_local=profile_bbox_local,
            profile_bbox_local_mask=profile_bbox_local_mask,
            profile_curve_params_local=profile_curve_params_local,
            profile_curve_param_local_mask=profile_curve_param_local_mask,
            weights=loss_cfg.get("profile_geometry_decoded_weights", {}),
        )

    if isinstance(typed_discrete_outputs, dict):
        typed_discrete_recon_loss, typed_discrete_metrics = typed_discrete_reconstruction_loss_and_metrics(
            typed_outputs=typed_discrete_outputs,
            class_targets=class_targets,
            vocab=vocab,
            loss_cfg=loss_cfg,
        )
        typed_discrete_token_target = typed_discrete_outputs.get("token")
        if isinstance(typed_discrete_token_pred, torch.Tensor) and isinstance(typed_discrete_token_target, torch.Tensor):
            (
                typed_discrete_token_alignment,
                typed_discrete_token_smooth,
                typed_discrete_token_cosine,
            ) = embedding_alignment_loss(
                typed_discrete_token_pred,
                typed_discrete_token_target.detach(),
                cosine_weight=float(loss_cfg.get("typed_token_cosine_weight", 0.25)),
            )

    if isinstance(typed_topology_outputs, dict):
        typed_topology_recon_loss, typed_topology_metrics = typed_topology_reconstruction_loss_and_metrics(
            typed_outputs=typed_topology_outputs,
            count_classes=count_classes,
            count_mask=count_mask,
            curve_type_targets=curve_type_targets,
            curve_outer_targets=curve_outer_targets,
            curve_valid_mask=profile_curve_valid_mask,
            curve_loop_id=profile_curve_loop_id,
            curve_loop_id_mask=profile_curve_loop_id_mask,
            weights=loss_cfg.get("typed_topology_reconstruction_weights", {}),
        )
        topology_global_target = typed_topology_outputs.get("global_token")
        topology_curve_target = typed_topology_outputs.get("curve_tokens")
        if isinstance(typed_topology_global_token_pred, torch.Tensor) and isinstance(topology_global_target, torch.Tensor):
            (
                topology_global_alignment,
                typed_topology_global_smooth,
                typed_topology_global_cosine,
            ) = embedding_alignment_loss(
                typed_topology_global_token_pred,
                topology_global_target.detach(),
                cosine_weight=float(loss_cfg.get("typed_token_cosine_weight", 0.25)),
            )
            typed_topology_token_alignment = typed_topology_token_alignment + topology_global_alignment
        if isinstance(typed_topology_curve_tokens_pred, torch.Tensor) and isinstance(topology_curve_target, torch.Tensor):
            (
                topology_curve_alignment,
                typed_topology_curve_smooth,
                typed_topology_curve_cosine,
            ) = embedding_alignment_loss(
                typed_topology_curve_tokens_pred,
                topology_curve_target.detach(),
                mask=profile_curve_valid_mask,
                cosine_weight=float(loss_cfg.get("typed_token_cosine_weight", 0.25)),
            )
            typed_topology_token_alignment = typed_topology_token_alignment + topology_curve_alignment

    sketch_dim = 0
    if isinstance(typed_continuous_outputs, dict):
        sketch_value = typed_continuous_outputs.get("sketch")
        if isinstance(sketch_value, torch.Tensor):
            sketch_dim = int(sketch_value.shape[-1])
        code_indices = typed_continuous_outputs.get("code_indices")
        if isinstance(typed_continuous_code_logits, torch.Tensor) and isinstance(code_indices, torch.Tensor):
            typed_continuous_code_ce, typed_continuous_code_acc = profile_geometry_code_loss_and_metrics(
                typed_continuous_code_logits,
                code_indices,
            )
            codebook_size = int(typed_continuous_code_logits.shape[-1])
            metrics.update(
                categorical_index_usage_metrics(
                    code_indices,
                    num_classes=codebook_size,
                    prefix="typed_continuous_target_code",
                )
            )
            metrics.update(
                categorical_health_metrics(
                    typed_continuous_code_logits,
                    prefix="typed_continuous_code",
                )
            )
            near_uniform_ce = math.log(max(codebook_size, 2))
            metrics["typed_continuous_code_uniform_ce_ratio"] = float(
                typed_continuous_code_ce.detach().item() / max(near_uniform_ce, 1.0e-12)
            )
            metrics["typed_continuous_code_metric_inconsistency"] = float(
                typed_continuous_code_acc.detach().item() > 0.95
                and typed_continuous_code_ce.detach().item() > 0.9 * near_uniform_ce
            )
        z_e_value = typed_continuous_outputs.get("z_e")
        if isinstance(z_e_value, torch.Tensor):
            z_e_float = z_e_value.detach().float()
            metrics["typed_continuous_z_e_std"] = z_e_float.std(unbiased=False).item()
            metrics["typed_continuous_z_e_variance"] = z_e_float.var(unbiased=False).item()
            metrics["typed_continuous_z_e_norm"] = z_e_float.norm(dim=-1).mean().item()
        quantized_value = typed_continuous_outputs.get("quantized")
        if isinstance(quantized_value, torch.Tensor):
            quantized_float = quantized_value.detach().float()
            metrics["typed_continuous_quantized_std"] = quantized_float.std(unbiased=False).item()
            metrics["typed_continuous_quantized_norm"] = quantized_float.norm(dim=-1).mean().item()
        vq_loss_value = typed_continuous_outputs.get("vq_loss")
        if isinstance(vq_loss_value, torch.Tensor):
            typed_continuous_vq_loss = vq_loss_value.float()
        if sketch_dim > 0:
            typed_continuous_recon_loss, typed_continuous_recon_metrics = typed_continuous_reconstruction_loss_and_metrics(
                prefix="typed_continuous_recon",
                typed_outputs=typed_continuous_outputs,
                theta=theta,
                theta_mask=theta_mask,
                sketch=geometry[..., :sketch_dim],
                sketch_mask=geometry_mask[..., :sketch_dim],
                profile_bbox_local=profile_bbox_local,
                profile_bbox_local_mask=profile_bbox_local_mask,
                profile_curve_params_local=profile_curve_params_local,
                profile_curve_param_local_mask=profile_curve_param_local_mask,
                weights=loss_cfg.get("typed_continuous_reconstruction_weights", {}),
            )

    if (
        isinstance(typed_continuous_theta_pred, torch.Tensor)
        or isinstance(typed_continuous_sketch_pred, torch.Tensor)
        or isinstance(typed_continuous_bbox_pred, torch.Tensor)
        or isinstance(typed_continuous_curve_pred, torch.Tensor)
    ):
        if sketch_dim <= 0 and isinstance(typed_continuous_sketch_pred, torch.Tensor):
            sketch_dim = int(typed_continuous_sketch_pred.shape[-1])
        if sketch_dim > 0:
            typed_continuous_decoded_loss, typed_continuous_decoded_metrics = typed_continuous_reconstruction_loss_and_metrics(
                prefix="typed_continuous_decoded",
                typed_outputs={
                    "theta": typed_continuous_theta_pred,
                    "sketch": typed_continuous_sketch_pred,
                    "bbox_local": typed_continuous_bbox_pred,
                    "curve_params_local": typed_continuous_curve_pred,
                },
                theta=theta,
                theta_mask=theta_mask,
                sketch=geometry[..., :sketch_dim],
                sketch_mask=geometry_mask[..., :sketch_dim],
                profile_bbox_local=profile_bbox_local,
                profile_bbox_local_mask=profile_bbox_local_mask,
                profile_curve_params_local=profile_curve_params_local,
                profile_curve_param_local_mask=profile_curve_param_local_mask,
                weights=loss_cfg.get("typed_continuous_decoded_weights", {}),
            )

    if (
        isinstance(typed_fsq_code_logits, torch.Tensor)
        and isinstance(typed_fsq_target_indices, torch.Tensor)
        and isinstance(typed_fsq_target_mask, torch.Tensor)
    ):
        typed_fsq_code_ce, typed_fsq_code_acc = masked_fsq_cross_entropy(
            typed_fsq_code_logits,
            typed_fsq_target_indices,
            typed_fsq_target_mask,
        )
        metrics.update(
            categorical_index_usage_metrics(
                typed_fsq_target_indices[typed_fsq_target_mask.bool()],
                num_classes=int(typed_fsq_code_logits.shape[-1]),
                prefix="typed_fsq_target_code_batch",
            )
        )
        metrics.update(categorical_health_metrics(typed_fsq_code_logits, prefix="typed_fsq_code"))
        if fsq_occupancy is not None:
            token_count = int(typed_fsq_target_indices.shape[-1])
            codebook_size = int(typed_fsq_code_logits.shape[-1])
            offsets = (
                torch.arange(token_count, device=device, dtype=torch.long).view(1, -1)
                * codebook_size
            )
            mask = typed_fsq_target_mask.bool()
            target_flat = (typed_fsq_target_indices.long() + offsets)[mask]
            pred_flat = (typed_fsq_code_logits.float().argmax(dim=-1) + offsets)[mask]
            target_counts = torch.bincount(
                target_flat,
                minlength=token_count * codebook_size,
            ).reshape(token_count, codebook_size)
            pred_counts = torch.bincount(
                pred_flat,
                minlength=token_count * codebook_size,
            ).reshape(token_count, codebook_size)
            if "target" not in fsq_occupancy:
                fsq_occupancy["target"] = torch.zeros_like(target_counts, dtype=torch.long)
                fsq_occupancy["pred"] = torch.zeros_like(pred_counts, dtype=torch.long)
            fsq_occupancy["target"].add_(target_counts)
            fsq_occupancy["pred"].add_(pred_counts)
    if (
        isinstance(typed_fsq_theta_pred, torch.Tensor)
        and isinstance(typed_fsq_sketch_pred, torch.Tensor)
        and isinstance(typed_fsq_bbox_pred, torch.Tensor)
        and isinstance(typed_fsq_curve_pred, torch.Tensor)
    ):
        typed_fsq_decoded_loss, typed_fsq_decoded_metrics = typed_continuous_reconstruction_loss_and_metrics(
            prefix="typed_fsq_decoded",
            typed_outputs={
                "theta": typed_fsq_theta_pred,
                "sketch": typed_fsq_sketch_pred,
                "bbox_local": typed_fsq_bbox_pred,
                "curve_params_local": typed_fsq_curve_pred,
            },
            theta=theta,
            theta_mask=theta_mask,
            sketch=geometry[..., : typed_fsq_sketch_pred.shape[-1]],
            sketch_mask=geometry_mask[..., : typed_fsq_sketch_pred.shape[-1]],
            profile_bbox_local=profile_bbox_local,
            profile_bbox_local_mask=profile_bbox_local_mask,
            profile_curve_params_local=profile_curve_params_local,
            profile_curve_param_local_mask=profile_curve_param_local_mask,
            weights=loss_cfg.get("typed_fsq_decoded_weights", {}),
        )

    legacy_loss_terms = [
        ("classification", float(loss_cfg.get("classification", 1.0)), class_loss),
        ("theta", float(loss_cfg.get("theta", 1.0)), theta_loss),
        ("geometry", float(loss_cfg.get("geometry", 0.0)), geometry_loss),
        ("profile_bbox_prior", float(loss_cfg.get("profile_bbox_prior", 0.0)), profile_bbox_prior_loss),
        ("profile_bbox_final", float(loss_cfg.get("profile_bbox_final", 0.0)), profile_bbox_final_loss),
        ("profile_bbox_token_ce", float(loss_cfg.get("profile_bbox_token_ce", 0.0)), profile_bbox_token_ce),
        ("count_cls", float(loss_cfg.get("count_cls", 0.0)), count_loss),
        ("profile_curve_type", float(loss_cfg.get("profile_curve_type", 0.0)), profile_curve_type_loss),
        ("profile_curve_outer", float(loss_cfg.get("profile_curve_outer", 0.0)), profile_curve_outer_loss),
        ("profile_curve_params", float(loss_cfg.get("profile_curve_params", 0.0)), profile_curve_param_loss),
        ("profile_curve_params_local", float(loss_cfg.get("profile_curve_params_local", 0.0)), profile_curve_param_local_loss),
        ("curve_valid", float(loss_cfg.get("curve_valid", 0.0)), curve_valid_loss),
        ("count_valid_consistency", float(loss_cfg.get("count_valid_consistency", 0.0)), count_valid_consistency_loss),
        ("curve_loop_id", float(loss_cfg.get("curve_loop_id", 0.0)), curve_loop_id_loss),
        ("sketch_basis_constraint", float(loss_cfg.get("sketch_basis_constraint", 0.0)), sketch_basis_loss),
        ("moe_load_balance", float(loss_cfg.get("moe_load_balance", 0.0)), moe_load_balance),
        ("loop_closure", float(loss_cfg.get("loop_closure", 0.0)), loop_closure),
        ("endpoint_connection", float(loss_cfg.get("endpoint_connection", 0.0)), endpoint_connection),
        ("loss_same_loop", float(loss_cfg.get("loss_same_loop", 0.0)), same_loop_loss),
        ("loss_same_loop_symmetry", float(loss_cfg.get("loss_same_loop_symmetry", 0.0)), same_loop_symmetry_loss),
        ("loss_next_curve", float(loss_cfg.get("loss_next_curve", 0.0)), next_curve_loss),
        ("loss_endpoint_connection", float(loss_cfg.get("loss_endpoint_connection", 0.0)), endpoint_connection),
        ("loss_loop_closure", float(loss_cfg.get("loss_loop_closure", 0.0)), loop_closure),
        ("loss_bbox_non_worse", float(loss_cfg.get("loss_bbox_non_worse", 0.0)), bbox_non_worse),
        ("loss_bbox_residual_reg", float(loss_cfg.get("loss_bbox_residual_reg", 0.0)), bbox_residual_reg),
        ("loss_bbox_order", float(loss_cfg.get("loss_bbox_order", 0.0)), bbox_order),
        ("loss_curve_relative", float(loss_cfg.get("loss_curve_relative", 0.0)), curve_relative_loss),
        ("loss_sampled_curve", float(loss_cfg.get("loss_sampled_curve", 0.0)), sampled_curve_loss),
        ("bbox_curve_consistency", float(loss_cfg.get("bbox_curve_consistency", 0.0)), bbox_curve_consistency),
        ("curve_implied_bbox_consistency", float(loss_cfg.get("curve_implied_bbox_consistency", 0.0)), curve_implied_bbox_consistency),
        ("feature_step_geometry_constraint", float(loss_cfg.get("feature_step_geometry_constraint", 0.0)), feature_step_geometry_constraint),
        ("feature_line_params", float(loss_cfg.get("feature_line_params", 0.0)), feature_line_param_loss),
        ("feature_circle_params", float(loss_cfg.get("feature_circle_params", 0.0)), feature_circle_param_loss),
        ("feature_arc_params", float(loss_cfg.get("feature_arc_params", 0.0)), feature_arc_param_loss),
        ("feature_ellipse_params", float(loss_cfg.get("feature_ellipse_params", 0.0)), feature_ellipse_param_loss),
        ("feature_bbox_from_curves", float(loss_cfg.get("feature_bbox_from_curves", 0.0)), feature_bbox_from_curves_loss),
        ("feature_profile_closed", float(loss_cfg.get("feature_profile_closed", 0.0)), feature_profile_closed_loss),
        ("feature_grammar_violation", float(loss_cfg.get("feature_grammar_violation", 0.0)), feature_grammar_violation_loss),
        ("profile_embedding", float(loss_cfg.get("profile_embedding", 0.0)), profile_embedding_loss),
        ("profile_structured_embedding", float(loss_cfg.get("profile_structured_embedding", 0.0)), profile_structured_embedding_loss),
        ("profile_encoder_reconstruction", float(loss_cfg.get("profile_encoder_reconstruction", 0.0)), profile_encoder_recon_loss),
        ("bbox_embedding", float(loss_cfg.get("bbox_embedding", 0.0)), bbox_embedding_loss),
        ("bbox_encoder_reconstruction", float(loss_cfg.get("bbox_encoder_reconstruction", 0.0)), bbox_encoder_recon_loss),
        ("profile_curve_params_normalized", float(loss_cfg.get("profile_curve_params_normalized", 0.0)), profile_curve_param_normalized_loss),
        ("profile_curve_params_relative", float(loss_cfg.get("profile_curve_params_relative", 0.0)), profile_curve_param_relative_loss),
        ("profile_curve_relative_token_ce", float(loss_cfg.get("profile_curve_relative_token_ce", 0.0)), profile_curve_relative_token_ce),
        ("profile_geometry_code_ce", float(loss_cfg.get("profile_geometry_code_ce", 0.0)), profile_geometry_code_ce),
        ("profile_geometry_vq", float(loss_cfg.get("profile_geometry_vq", 0.0)), profile_geometry_vq_loss),
        ("profile_geometry_reconstruction", float(loss_cfg.get("profile_geometry_reconstruction", 0.0)), profile_geometry_recon_loss),
        ("profile_geometry_decoded", float(loss_cfg.get("profile_geometry_decoded", 0.0)), profile_geometry_decoded_loss),
        ("typed_discrete_reconstruction", float(loss_cfg.get("typed_discrete_reconstruction", 0.0)), typed_discrete_recon_loss),
        ("typed_discrete_token_alignment", float(loss_cfg.get("typed_discrete_token_alignment", 0.0)), typed_discrete_token_alignment),
        ("typed_topology_reconstruction", float(loss_cfg.get("typed_topology_reconstruction", 0.0)), typed_topology_recon_loss),
        ("typed_topology_token_alignment", float(loss_cfg.get("typed_topology_token_alignment", 0.0)), typed_topology_token_alignment),
        ("typed_continuous_code_ce", float(loss_cfg.get("typed_continuous_code_ce", 0.0)), typed_continuous_code_ce),
        ("typed_continuous_vq", float(loss_cfg.get("typed_continuous_vq", 0.0)), typed_continuous_vq_loss),
        ("typed_continuous_reconstruction", float(loss_cfg.get("typed_continuous_reconstruction", 0.0)), typed_continuous_recon_loss),
        ("typed_continuous_decoded", float(loss_cfg.get("typed_continuous_decoded", 0.0)), typed_continuous_decoded_loss),
        ("typed_fsq_code_ce", float(loss_cfg.get("typed_fsq_code_ce", 0.0)), typed_fsq_code_ce),
        ("typed_fsq_decoded", float(loss_cfg.get("typed_fsq_decoded", 0.0)), typed_fsq_decoded_loss),
    ]
    weighted_total = sum_active_weighted_losses(legacy_loss_terms, device=device)
    pure_groups_cfg = loss_cfg.get("pure_groups") or {}
    pure_groups_enabled = bool(pure_groups_cfg.get("enabled", False))
    tokenizer_recon_weight = float(pure_groups_cfg.get("tokenizer_reconstruction_weight", 0.0))
    pure_action_loss = class_loss
    pure_topology_loss = (
        count_loss
        + curve_valid_loss
        + profile_curve_type_loss
        + profile_curve_outer_loss
        + same_loop_loss
        + next_curve_loss
    )
    if bool(pure_groups_cfg.get("include_curve_loop_id", False)):
        pure_topology_loss = pure_topology_loss + curve_loop_id_loss
    if bool(pure_groups_cfg.get("include_count_valid_consistency", False)):
        pure_topology_loss = pure_topology_loss + count_valid_consistency_loss
    discrete_alignment_weight = float(pure_groups_cfg.get("discrete_alignment_weight", 0.25))
    topology_alignment_weight = float(pure_groups_cfg.get("topology_alignment_weight", 0.50))
    decoded_geometry_weight = float(pure_groups_cfg.get("decoded_geometry_weight", 1.0))
    pure_structure_loss = sum_active_weighted_losses(
        [
            ("pure_action", 1.0, pure_action_loss),
            ("pure_topology", 1.0, pure_topology_loss),
            ("typed_discrete_token_alignment", discrete_alignment_weight, typed_discrete_token_alignment),
            ("typed_topology_token_alignment", topology_alignment_weight, typed_topology_token_alignment),
            ("typed_discrete_reconstruction", tokenizer_recon_weight, typed_discrete_recon_loss),
            ("typed_topology_reconstruction", tokenizer_recon_weight, typed_topology_recon_loss),
        ],
        device=device,
    )
    pure_codebook_loss = typed_continuous_vq_loss + typed_continuous_recon_loss
    use_typed_fsq = isinstance(typed_fsq_code_logits, torch.Tensor)
    pure_geometry_code_loss = sum_active_weighted_losses(
        [
            (
                "typed_fsq_code_ce",
                1.0 if use_typed_fsq else 0.0,
                typed_fsq_code_ce,
            ),
            (
                "typed_fsq_decoded",
                decoded_geometry_weight if use_typed_fsq else 0.0,
                typed_fsq_decoded_loss,
            ),
            (
                "typed_continuous_code_ce",
                0.0 if use_typed_fsq else 1.0,
                typed_continuous_code_ce,
            ),
            (
                "typed_continuous_decoded",
                0.0 if use_typed_fsq else decoded_geometry_weight,
                typed_continuous_decoded_loss,
            ),
            (
                "sampled_curve",
                float(pure_groups_cfg.get("geometry_sampled_curve_weight", 0.0)) if use_typed_fsq else 0.0,
                sampled_curve_loss,
            ),
            (
                "bbox_relative",
                float(pure_groups_cfg.get("geometry_bbox_relative_weight", 0.0)) if use_typed_fsq else 0.0,
                curve_relative_loss,
            ),
        ],
        device=device,
    )
    pure_grammar_loss = sum_active_weighted_losses(
        [
            ("feature_profile_closed", 1.0, feature_profile_closed_loss),
            ("feature_grammar_violation", 1.0, feature_grammar_violation_loss),
            ("sampled_curve", float(pure_groups_cfg.get("sampled_curve_weight", 0.0)), sampled_curve_loss),
            ("bbox_relative", float(pure_groups_cfg.get("bbox_relative_weight", 0.0)), curve_relative_loss),
        ],
        device=device,
    )
    pure_total = sum_active_weighted_losses(
        [
            ("pure_action", float(loss_cfg.get("pure_action", 0.0)), pure_action_loss),
            ("pure_topology", float(loss_cfg.get("pure_topology", 0.0)), pure_topology_loss),
            ("pure_structure", float(loss_cfg.get("pure_structure", 0.0)), pure_structure_loss),
            ("pure_codebook", float(loss_cfg.get("pure_codebook", 0.0)), pure_codebook_loss),
            ("pure_geometry_code", float(loss_cfg.get("pure_geometry_code", 0.0)), pure_geometry_code_loss),
            ("pure_grammar", float(loss_cfg.get("pure_grammar", 0.0)), pure_grammar_loss),
            ("moe_load_balance", float(loss_cfg.get("moe_load_balance", 0.0)), moe_load_balance),
        ],
        device=device,
    )
    total = pure_total if pure_groups_enabled else weighted_total
    metrics.update(
        {
            "weighted_total": weighted_total.detach().float().item(),
            "pure_total": pure_total.detach().float().item(),
            "pure_action": pure_action_loss.detach().float().item(),
            "pure_topology": pure_topology_loss.detach().float().item(),
            "pure_structure": pure_structure_loss.detach().float().item(),
            "pure_codebook": pure_codebook_loss.detach().float().item(),
            "pure_geometry_code": pure_geometry_code_loss.detach().float().item(),
            "pure_grammar": pure_grammar_loss.detach().float().item(),
            "pure_discrete_alignment_weight": discrete_alignment_weight,
            "pure_topology_alignment_weight": topology_alignment_weight,
            "pure_decoded_geometry_weight": decoded_geometry_weight,
            "pure_moe_weighted": (
                float(loss_cfg.get("moe_load_balance", 0.0)) * moe_load_balance
            ).detach().float().item(),
            "pure_groups_enabled": 1.0 if pure_groups_enabled else 0.0,
            "classification": class_loss.detach().float().item(),
            "theta_smooth_l1": theta_loss.detach().float().item(),
            "theta_mae": theta_mae.detach().float().item(),
            "geometry_smooth_l1": geometry_loss.detach().float().item(),
            "geometry_mae": geometry_mae.detach().float().item(),
            "profile_bbox_prior_smooth_l1": profile_bbox_prior_loss.detach().float().item(),
            "profile_bbox_prior_mae": profile_bbox_prior_mae.detach().float().item(),
            "profile_bbox_final_smooth_l1": profile_bbox_final_loss.detach().float().item(),
            "profile_bbox_final_mae": profile_bbox_final_mae.detach().float().item(),
            "profile_bbox_anchor_mae": profile_bbox_anchor_mae.detach().float().item(),
            "profile_bbox_calculated_mae": profile_bbox_calculated_mae.detach().float().item(),
            "profile_bbox_center_size_prior_smooth_l1": profile_bbox_center_size_prior_loss.detach().float().item(),
            "profile_bbox_center_size_prior_mae": profile_bbox_center_size_prior_mae.detach().float().item(),
            "profile_bbox_center_size_final_smooth_l1": profile_bbox_center_size_final_loss.detach().float().item(),
            "profile_bbox_center_size_final_mae": profile_bbox_center_size_final_mae.detach().float().item(),
            "profile_bbox_token_ce": profile_bbox_token_ce.detach().float().item(),
            "profile_bbox_token_acc": profile_bbox_token_acc.detach().float().item(),
            "profile_bbox_token_bin_mae": profile_bbox_token_bin_mae.detach().float().item(),
            "profile_curve_type_ce": profile_curve_type_loss.detach().float().item(),
            "profile_curve_type_acc": profile_curve_type_acc.detach().float().item(),
            "profile_curve_outer_ce": profile_curve_outer_loss.detach().float().item(),
            "profile_curve_outer_acc": profile_curve_outer_acc.detach().float().item(),
            "curve_valid_bce": curve_valid_loss.detach().float().item(),
            "curve_valid_acc": curve_valid_acc.detach().float().item(),
            "curve_loop_id_ce": curve_loop_id_loss.detach().float().item(),
            "curve_loop_id_acc": curve_loop_id_acc.detach().float().item(),
            "moe_load_balance": moe_load_balance.detach().float().item(),
            "profile_curve_param_smooth_l1": profile_curve_param_loss.detach().float().item(),
            "profile_curve_param_mae": profile_curve_param_mae.detach().float().item(),
            "profile_curve_param_local_smooth_l1": profile_curve_param_local_loss.detach().float().item(),
            "profile_curve_param_local_mae": profile_curve_param_local_mae.detach().float().item(),
            "profile_curve_param_normalized_smooth_l1": profile_curve_param_normalized_loss.detach().float().item(),
            "profile_curve_param_normalized_mae": profile_curve_param_normalized_mae.detach().float().item(),
            "profile_curve_param_relative_smooth_l1": profile_curve_param_relative_loss.detach().float().item(),
            "profile_curve_param_relative_mae": profile_curve_param_relative_mae.detach().float().item(),
            "profile_curve_relative_token_ce": profile_curve_relative_token_ce.detach().float().item(),
            "profile_curve_relative_token_acc": profile_curve_relative_token_acc.detach().float().item(),
            "profile_curve_relative_token_bin_mae": profile_curve_relative_token_bin_mae.detach().float().item(),
            "sketch_basis_constraint": sketch_basis_loss.detach().float().item(),
            "loop_closure": loop_closure.detach().float().item(),
            "loop_closure_mae": loop_closure_mae.detach().float().item(),
            "endpoint_connection": endpoint_connection.detach().float().item(),
            "endpoint_connection_mae": endpoint_connection_mae.detach().float().item(),
            "same_loop": same_loop_loss.detach().float().item(),
            "same_loop_symmetry": same_loop_symmetry_loss.detach().float().item(),
            "next_curve": next_curve_loss.detach().float().item(),
            "bbox_non_worse": bbox_non_worse.detach().float().item(),
            "bbox_residual_reg": bbox_residual_reg.detach().float().item(),
            "bbox_order": bbox_order.detach().float().item(),
            "curve_relative": curve_relative_loss.detach().float().item(),
            "curve_relative_mae": curve_relative_mae.detach().float().item(),
            "sampled_curve": sampled_curve_loss.detach().float().item(),
            "bbox_curve_consistency": bbox_curve_consistency.detach().float().item(),
            "curve_implied_bbox_consistency": curve_implied_bbox_consistency.detach().float().item(),
            "curve_implied_bbox_mae": curve_implied_bbox_mae.detach().float().item(),
            "feature_step_geometry_constraint": feature_step_geometry_constraint.detach().float().item(),
            "feature_line_param_smooth_l1": feature_line_param_loss.detach().float().item(),
            "feature_circle_param_smooth_l1": feature_circle_param_loss.detach().float().item(),
            "feature_arc_param_smooth_l1": feature_arc_param_loss.detach().float().item(),
            "feature_ellipse_param_smooth_l1": feature_ellipse_param_loss.detach().float().item(),
            "feature_bbox_from_curves_smooth_l1": feature_bbox_from_curves_loss.detach().float().item(),
            "feature_bbox_from_curves_mae": feature_bbox_from_curves_mae.detach().float().item(),
            "feature_profile_closed_loss": feature_profile_closed_loss.detach().float().item(),
            "feature_grammar_violation_loss": feature_grammar_violation_loss.detach().float().item(),
            "profile_embedding_loss": profile_embedding_loss.detach().float().item(),
            "profile_embedding_smooth_l1": profile_embedding_smooth_l1.detach().float().item(),
            "profile_embedding_cosine": profile_embedding_cosine.detach().float().item(),
            "profile_structured_embedding_loss": profile_structured_embedding_loss.detach().float().item(),
            "bbox_embedding_loss": bbox_embedding_loss.detach().float().item(),
            "bbox_embedding_smooth_l1": bbox_embedding_smooth_l1.detach().float().item(),
            "bbox_embedding_cosine": bbox_embedding_cosine.detach().float().item(),
            "profile_geometry_code_ce": profile_geometry_code_ce.detach().float().item(),
            "profile_geometry_code_acc": profile_geometry_code_acc.detach().float().item(),
            "profile_geometry_vq": profile_geometry_vq_loss.detach().float().item(),
            "profile_geometry_vq_codebook": profile_geometry_vq_codebook_loss.detach().float().item(),
            "profile_geometry_vq_commitment": profile_geometry_vq_commitment_loss.detach().float().item(),
            "typed_discrete_reconstruction": typed_discrete_recon_loss.detach().float().item(),
            "typed_discrete_token_alignment": typed_discrete_token_alignment.detach().float().item(),
            "typed_discrete_token_smooth_l1": typed_discrete_token_smooth.detach().float().item(),
            "typed_discrete_token_cosine": typed_discrete_token_cosine.detach().float().item(),
            "typed_topology_reconstruction": typed_topology_recon_loss.detach().float().item(),
            "typed_topology_token_alignment": typed_topology_token_alignment.detach().float().item(),
            "typed_topology_global_smooth_l1": typed_topology_global_smooth.detach().float().item(),
            "typed_topology_global_cosine": typed_topology_global_cosine.detach().float().item(),
            "typed_topology_curve_smooth_l1": typed_topology_curve_smooth.detach().float().item(),
            "typed_topology_curve_cosine": typed_topology_curve_cosine.detach().float().item(),
            "typed_continuous_code_ce": typed_continuous_code_ce.detach().float().item(),
            "typed_continuous_code_acc": typed_continuous_code_acc.detach().float().item(),
            "typed_continuous_vq": typed_continuous_vq_loss.detach().float().item(),
            "typed_continuous_reconstruction": typed_continuous_recon_loss.detach().float().item(),
            "typed_continuous_decoded": typed_continuous_decoded_loss.detach().float().item(),
            "typed_fsq_code_ce": typed_fsq_code_ce.detach().float().item(),
            "typed_fsq_code_acc": typed_fsq_code_acc.detach().float().item(),
            "typed_fsq_decoded": typed_fsq_decoded_loss.detach().float().item(),
            "total": total.detach().float().item(),
        }
    )
    metrics.update(profile_encoder_metrics)
    metrics.update(feature_step_geometry_metrics)
    metrics.update(feature_step_metrics)
    metrics.update(sampled_curve_metrics)
    metrics.update(profile_structured_metrics)
    metrics.update(bbox_encoder_metrics)
    metrics.update(profile_geometry_recon_metrics)
    metrics.update(profile_geometry_decoded_metrics)
    metrics.update(typed_discrete_metrics)
    metrics.update(typed_topology_metrics)
    metrics.update(typed_continuous_recon_metrics)
    metrics.update(typed_continuous_decoded_metrics)
    metrics.update(typed_fsq_decoded_metrics)
    metrics.update(count_metrics)
    metrics.update(count_valid_metrics)
    metrics.update(same_loop_metrics)
    metrics.update(next_curve_metrics)
    metrics.update(bbox_gate_metrics)
    if isinstance(moe_usage_metrics, dict):
        for key, value in moe_usage_metrics.items():
            if isinstance(value, torch.Tensor):
                metrics[key] = float(value.detach().float().item())
    if isinstance(fusion_usage_metrics, dict):
        for key, value in fusion_usage_metrics.items():
            if isinstance(value, torch.Tensor):
                metrics[key] = float(value.detach().float().item())
    return total, metrics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    vocab: dict[str, dict[str, int]],
    curve_vocab: dict[str, dict[str, int]],
    theta_stats: dict[str, dict[str, float]],
    geometry_stats: dict[str, dict[str, float]],
    profile_curve_param_stats: dict[str, dict[str, float]],
    device: torch.device,
    loss_cfg: dict[str, Any],
    precision: str,
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    fsq_occupancy: dict[str, torch.Tensor] = {}
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
            _, metrics = compute_losses(
                model,
                batch,
                vocab,
                curve_vocab,
                theta_stats,
                geometry_stats,
                profile_curve_param_stats,
                device,
                loss_cfg,
                fsq_occupancy=fsq_occupancy,
            )
        nonfinite_metrics = {
            key: float(value)
            for key, value in metrics.items()
            if not math.isfinite(float(value))
        }
        if distributed_any(bool(nonfinite_metrics), device):
            raise FloatingPointError(
                "Non-finite validation metrics detected on at least one rank: "
                f"local_metrics={nonfinite_metrics}"
            )
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        count += 1

    if distributed_is_initialized():
        local_keys = sorted(totals)
        gathered_keys: list[list[str] | None] = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_keys, local_keys)
        keys = sorted({key for rank_keys in gathered_keys if rank_keys for key in rank_keys})
        values = torch.tensor(
            [totals.get(key, 0.0) for key in keys] + [float(count)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        global_count = max(float(values[-1].item()), 1.0)
        result = {key: float(values[index].item() / global_count) for index, key in enumerate(keys)}
    else:
        result = {key: value / max(count, 1) for key, value in totals.items()}

    if fsq_occupancy:
        if distributed_is_initialized():
            for value in fsq_occupancy.values():
                dist.all_reduce(value, op=dist.ReduceOp.SUM)
        base_model = model_for_checkpoint(model)
        tokenizer = getattr(base_model, "typed_fsq_geometry_tokenizer", None)
        if tokenizer is None and hasattr(base_model, "module"):
            tokenizer = getattr(base_model.module, "typed_fsq_geometry_tokenizer", None)
        if tokenizer is not None:
            layout = tokenizer.layout
            stream_slices = {
                "execution": layout.execution_slice,
                "plane": layout.plane_slice,
                "bbox": layout.bbox_slice,
                "curve": layout.curve_slice,
            }
            result.update(
                accumulated_fsq_usage_metrics(
                    fsq_occupancy["target"],
                    prefix="typed_fsq_target",
                    stream_slices=stream_slices,
                )
            )
            result.update(
                accumulated_fsq_usage_metrics(
                    fsq_occupancy["pred"],
                    prefix="typed_fsq_pred",
                    stream_slices=stream_slices,
                )
            )
    return result


def _optimizer_state_for_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    save_optimizer: bool,
    fsdp_optimizer_state: str,
) -> dict[str, Any] | None:
    if not save_optimizer:
        return None
    if not is_fsdp_model(model):
        return optimizer.state_dict()

    mode = str(fsdp_optimizer_state or "none").lower()
    if mode in {"none", "off", "false"}:
        return None
    if mode not in {"full", "rank0_full"}:
        raise ValueError(
            f"Unsupported training.fsdp_optimizer_state={mode!r}; expected none or full"
        )
    if FullyShardedDataParallel is None:
        raise RuntimeError("FSDP optimizer-state save requested but FSDP is unavailable")
    # All ranks must participate.  Only rank 0 receives the materialized full
    # state.  This is intentionally opt-in because a 3B Adam state can require
    # a very large CPU-memory spike during checkpointing.
    return FullyShardedDataParallel.full_optim_state_dict(
        model,
        optimizer,
        rank0_only=True,
    )


def restore_optimizer_state_from_checkpoint(
    checkpoint: dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    fsdp_optimizer_state: str,
) -> bool:
    full_state = checkpoint.get("optimizer")
    if not isinstance(full_state, dict):
        return False
    if not is_fsdp_model(model):
        optimizer.load_state_dict(full_state)
        return True

    mode = str(fsdp_optimizer_state or "none").lower()
    if mode not in {"full", "rank0_full"}:
        return False
    if FullyShardedDataParallel is None:
        raise RuntimeError("FSDP optimizer-state restore requested but FSDP is unavailable")
    rank = dist.get_rank() if distributed_is_initialized() else 0
    rank0_state = full_state if rank == 0 else None
    scatter = getattr(FullyShardedDataParallel, "scatter_full_optim_state_dict", None)
    if scatter is not None:
        local_state = scatter(rank0_state, model, optim=optimizer)
    else:
        shard = getattr(FullyShardedDataParallel, "shard_full_optim_state_dict", None)
        if shard is None:
            raise RuntimeError("This PyTorch version lacks FSDP optimizer-state restore APIs")
        # Older APIs require the full state on every rank.  This fallback is
        # memory-heavy, so it is used only when the scatter API is unavailable.
        local_state = shard(full_state, model, optim=optimizer)
    optimizer.load_state_dict(local_state)
    return True


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    config: dict[str, Any],
    vocab: dict[str, dict[str, int]],
    curve_vocab: dict[str, dict[str, int]],
    theta_stats: dict[str, dict[str, float]],
    geometry_stats: dict[str, dict[str, float]],
    profile_curve_param_stats: dict[str, dict[str, float]],
    save_optimizer: bool = True,
    fsdp_optimizer_state: str = "none",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Both full model and full optimizer state are collective operations under
    # FSDP, so every rank executes both before non-rank-0 workers return.
    model_state = state_dict_for_checkpoint(model)
    optimizer_state = _optimizer_state_for_checkpoint(
        model,
        optimizer,
        save_optimizer=save_optimizer,
        fsdp_optimizer_state=fsdp_optimizer_state,
    )
    if model_state is None:
        return
    model_to_save = model_for_checkpoint(model)
    checkpoint = {
        "checkpoint_format_version": 5,
        "epoch": epoch,
        "step": step,
        "model": model_state,
        "config": config,
        "vocab": vocab,
        "curve_vocab": curve_vocab,
        "theta_stats": theta_stats,
        "geometry_stats": geometry_stats,
        "profile_curve_param_stats": profile_curve_param_stats,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if not is_fsdp_model(model) and getattr(model_to_save, "typed_discrete_tokenizer", None) is not None:
        checkpoint["discrete_tokenizer_state_dict"] = model_to_save.typed_discrete_tokenizer.state_dict()
    if not is_fsdp_model(model) and getattr(model_to_save, "typed_topology_tokenizer", None) is not None:
        checkpoint["topology_tokenizer_state_dict"] = model_to_save.typed_topology_tokenizer.state_dict()
    if not is_fsdp_model(model) and getattr(model_to_save, "typed_continuous_tokenizer", None) is not None:
        checkpoint["continuous_tokenizer_state_dict"] = model_to_save.typed_continuous_tokenizer.state_dict()
    if not is_fsdp_model(model) and getattr(model_to_save, "typed_fsq_geometry_tokenizer", None) is not None:
        checkpoint["typed_fsq_geometry_tokenizer_state_dict"] = (
            model_to_save.typed_fsq_geometry_tokenizer.state_dict()
        )
    if getattr(model_to_save, "typed_tokenizers_cfg", None) is not None:
        checkpoint["typed_tokenizer_config"] = model_to_save.typed_tokenizers_cfg
    if getattr(model_to_save, "typed_fsq_geometry_cfg", None) is not None:
        checkpoint["typed_fsq_geometry_config"] = model_to_save.typed_fsq_geometry_cfg
    if optimizer_state is not None:
        checkpoint["optimizer"] = optimizer_state
        checkpoint["optimizer_state_format"] = (
            "fsdp_full" if is_fsdp_model(model) else "standard"
        )

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[int, int]:
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint["model"]
    if any(str(key).startswith("module.") for key in state_dict):
        state_dict = {str(key).removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    if optimizer is not None and "optimizer" in checkpoint and not is_fsdp_model(model):
        optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint.get("epoch", 0)), int(checkpoint.get("step", 0))


def cleanup_old_epoch_checkpoints(checkpoint_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return

    checkpoints: list[tuple[int, Path]] = []
    for path in checkpoint_dir.glob("checkpoint_epoch_*.pt"):
        try:
            epoch = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        checkpoints.append((epoch, path))

    checkpoints.sort()
    for _, path in checkpoints[:-keep_last]:
        path.unlink(missing_ok=True)


def cleanup_old_step_checkpoints(checkpoint_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return

    checkpoints: list[tuple[int, Path]] = []
    for path in checkpoint_dir.glob("checkpoint_step_*.pt"):
        try:
            step = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        checkpoints.append((step, path))

    checkpoints.sort()
    for _, path in checkpoints[:-keep_last]:
        path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/inverse_dynamics.yaml"))
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--phase", type=str, default="")
    parser.add_argument("--tokenizer-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-name", type=str, default="")
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--tensorboard-log-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    model_cfg = config.get("model", {})
    loss_cfg = config.get("losses", {})
    curriculum_cfg = config.get("curriculum", {})
    training_cfg = config.get("training", {})
    numerics_cfg = config.get("numerics") or training_cfg.get("numerics") or {}
    data_cfg = config.get("data", {})
    distributed_cfg = config.get("distributed", {})
    if args.phase:
        training_cfg["phase"] = args.phase
    if args.tokenizer_checkpoint is not None:
        training_cfg["tokenizer_checkpoint"] = str(args.tokenizer_checkpoint)
    if args.checkpoint_name:
        training_cfg["checkpoint_name"] = args.checkpoint_name
    if args.no_tensorboard:
        if not isinstance(training_cfg.get("tensorboard"), dict):
            training_cfg["tensorboard"] = {}
        training_cfg["tensorboard"]["enabled"] = False
    if args.tensorboard_log_dir is not None:
        if not isinstance(training_cfg.get("tensorboard"), dict):
            training_cfg["tensorboard"] = {}
        training_cfg["tensorboard"]["enabled"] = True
        training_cfg["tensorboard"]["log_dir"] = str(args.tensorboard_log_dir)
    typed_v2_cfg = model_cfg.get("typed_tokenized_v2") or {}
    if bool(typed_v2_cfg.get("enabled", False)):
        loop_aux_cfg = typed_v2_cfg.get("loop_aux") or {}
        bbox_gate_cfg = typed_v2_cfg.get("bbox_gate") or {}
        profile_shape_cfg = typed_v2_cfg.get("profile_shape") or {}
        loss_cfg.setdefault("loss_same_loop", float(loop_aux_cfg.get("same_loop_loss_weight", 0.5)))
        loss_cfg.setdefault("loss_next_curve", float(loop_aux_cfg.get("next_curve_loss_weight", 0.2)))
        loss_cfg.setdefault("loss_endpoint_connection", float(loop_aux_cfg.get("endpoint_connection_loss_weight", 0.5)))
        loss_cfg.setdefault("loss_loop_closure", float(loop_aux_cfg.get("loop_closure_loss_weight", 0.5)))
        loss_cfg.setdefault("loss_same_loop_symmetry", float(loop_aux_cfg.get("symmetry_loss_weight", 0.05)))
        loss_cfg.setdefault("loss_bbox_residual_reg", float(bbox_gate_cfg.get("residual_loss_weight", 0.05)))
        loss_cfg.setdefault("loss_bbox_non_worse", float(bbox_gate_cfg.get("non_worse_loss_weight", 0.25)))
        loss_cfg.setdefault("bbox_non_worse_margin", float(bbox_gate_cfg.get("non_worse_margin", 0.0)))
        loss_cfg.setdefault("loss_bbox_order", float(bbox_gate_cfg.get("bbox_order_loss_weight", 0.1)))
        loss_cfg.setdefault("loss_curve_relative", float((typed_v2_cfg.get("continuous_split") or {}).get("shape_loss_weight", 1.0)))
        loss_cfg.setdefault("loss_sampled_curve", float(profile_shape_cfg.get("sampled_curve_loss_weight", 0.0)))

    manifest_train = resolve_path(paths_cfg["inverse_train"], config_path, must_exist=True)
    manifest_test = resolve_path(paths_cfg["inverse_test"], config_path, must_exist=True)
    runs_dir = resolve_path(paths_cfg.get("runs_dir", "runs"), config_path)
    project_root = Path.cwd()

    train_rows = load_jsonl(manifest_train)
    test_rows = load_jsonl(manifest_test)
    # Vocabularies are learned from the training split only.  Validation/test
    # labels that were never observed map to <unknown> instead of leaking into
    # the model output space.
    vocab = build_vocab(train_rows)
    curve_vocab = build_curve_vocab(train_rows)
    singleton_heads = apply_singleton_head_policy(train_rows, loss_cfg)
    loss_cfg = apply_class_balance_config(train_rows, vocab, loss_cfg)
    training_phase = str(training_cfg.get("phase", "train_mapper"))
    loss_cfg["_training_phase"] = training_phase
    config["losses"] = loss_cfg
    model_cfg.setdefault("profile_curve", {})
    model_cfg["profile_curve"].setdefault("slots", PROFILE_CURVE_SLOTS)
    model_cfg["profile_curve"].setdefault("param_dim", len(PROFILE_CURVE_PARAM_KEYS))
    model_cfg["profile_curve"].setdefault("local_param_dim", len(PROFILE_CURVE_PARAM_LOCAL_KEYS))
    model_cfg["profile_curve"]["type_dim"] = len(curve_vocab["type"])
    model_cfg["profile_curve"]["outer_dim"] = len(curve_vocab["outer"])
    apply_feature_grammar_curve_indices(model_cfg, curve_vocab["type"])
    model_cfg.setdefault("count_bins", COUNT_NUM_BINS)
    if (
        model_mode(model_cfg)
        in {
            "process_prior_mapper",
            "process_prior_mapper_moe",
            "process_prior_mapper_dtype_moe",
            "process_prior_mapper_typed_tokenized",
            "process_prior_mapper_typed_tokenized_v2",
            "process_prior_mapper_action_expert_grammar_v3",
            "process_prior_mapper_feature_step_codebook_v4",
            "process_prior_mapper_feature_step_typed_fsq_v6",
        }
        and bool(model_cfg.get("use_metadata", False))
    ):
        model_cfg.setdefault("metadata_dim", len(METADATA_KEYS))
    theta_stats = compute_theta_stats(train_rows)
    geometry_stats = compute_regression_stats(train_rows, "geometry", "geometry_mask", GEOMETRY_KEYS)
    profile_curve_param_stats = compute_profile_curve_param_stats(train_rows)
    valid_geometry_fields = count_valid_geometry_fields(train_rows)
    valid_curve_slots = count_valid_curve_slots(train_rows)
    valid_local_bbox_fields = count_valid_local_bbox_fields(train_rows)
    valid_local_curve_fields = count_valid_local_curve_fields(train_rows)
    if float(loss_cfg.get("geometry", 0.0)) > 0.0 and valid_geometry_fields == 0:
        raise ValueError(
            "No valid geometry labels were found in the training manifest. "
            "Rebuild fusion360_train_inverse_dynamics.jsonl with the updated build_inverse_dynamics_manifest.py."
        )
    if (
        float(loss_cfg.get("profile_curve_type", 0.0)) > 0.0
        or float(loss_cfg.get("profile_curve_outer", 0.0)) > 0.0
        or float(loss_cfg.get("profile_curve_params", 0.0)) > 0.0
    ) and valid_curve_slots == 0:
        raise ValueError(
            "No valid profile curve labels were found in the training manifest. "
            "Rebuild fusion360_train_inverse_dynamics.jsonl with the updated build_inverse_dynamics_manifest.py."
        )
    if (
        model_mode(model_cfg)
        in {
            "prior_mapper",
            "process_prior_mapper",
            "process_prior_mapper_moe",
            "process_prior_mapper_dtype_moe",
            "process_prior_mapper_typed_tokenized",
            "process_prior_mapper_typed_tokenized_v2",
            "process_prior_mapper_action_expert_grammar_v3",
            "process_prior_mapper_feature_step_codebook_v4",
            "process_prior_mapper_feature_step_typed_fsq_v6",
        }
        and (
            float(loss_cfg.get("profile_bbox_prior", 0.0)) > 0.0
            or float(loss_cfg.get("profile_bbox_final", 0.0)) > 0.0
        )
        and valid_local_bbox_fields == 0
    ):
        raise ValueError(
            "No valid local 2D profile bbox labels were found. "
            "Rebuild the inverse-dynamics manifests with the updated build_inverse_dynamics_manifest.py."
        )
    if (
        model_mode(model_cfg)
        in {
            "prior_mapper",
            "process_prior_mapper",
            "process_prior_mapper_moe",
            "process_prior_mapper_dtype_moe",
            "process_prior_mapper_typed_tokenized",
            "process_prior_mapper_typed_tokenized_v2",
            "process_prior_mapper_action_expert_grammar_v3",
            "process_prior_mapper_feature_step_codebook_v4",
            "process_prior_mapper_feature_step_typed_fsq_v6",
        }
        and float(loss_cfg.get("profile_curve_params_local", 0.0)) > 0.0
        and valid_local_curve_fields == 0
    ):
        raise ValueError(
            "No valid local 2D profile curve labels were found. "
            "Rebuild the inverse-dynamics manifests with the updated build_inverse_dynamics_manifest.py."
        )

    batch_size = args.batch_size or int(training_cfg.get("batch_size", 64))
    num_workers = args.num_workers if args.num_workers >= 0 else int(training_cfg.get("num_workers", 4))
    epochs = int(training_cfg.get("epochs", 50))
    lr = float(training_cfg.get("lr", 3.0e-4))
    weight_decay = float(training_cfg.get("weight_decay", 0.01))
    optimizer_cfg = training_cfg.get("optimizer") or {}
    scheduler_cfg = training_cfg.get("scheduler") or {"name": "constant"}
    precision = str(training_cfg.get("precision", "bf16")).lower()
    grad_accum_steps = max(1, int(training_cfg.get("grad_accum_steps", 1)))
    max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))
    check_optimizer_state_every_steps = max(
        0,
        int(numerics_cfg.get("check_optimizer_state_every_steps", 100)),
    )
    check_forward_outputs = bool(numerics_cfg.get("check_forward_outputs", True))
    check_gradients_after_each_microbatch = bool(
        numerics_cfg.get("check_gradients_after_each_microbatch", False)
    )
    gradient_coverage_cfg = training_cfg.get("gradient_coverage") or {}
    gradient_coverage_enabled = bool(gradient_coverage_cfg.get("enabled", False))
    checked_gradient_stages: set[str] = set()
    collapse_monitor = CollapseMonitor(training_cfg.get("collapse_monitor") or {})
    log_every = int(training_cfg.get("log_every", 20))
    eval_every = int(training_cfg.get("eval_every", 1))
    eval_max_batches = int(training_cfg.get("eval_max_batches", 100))
    validation_cfg = training_cfg.get("validation") or {}
    evaluate_oracle_condition = bool(validation_cfg.get("evaluate_oracle_condition", True))
    max_train_steps = args.max_train_steps or int(training_cfg.get("max_train_steps", 0))
    save_every = int(training_cfg.get("save_every", 5))
    save_every_steps = int(training_cfg.get("save_every_steps", 0))
    keep_last = int(training_cfg.get("keep_last", 2))
    keep_last_step_checkpoints = int(training_cfg.get("keep_last_step_checkpoints", keep_last))
    save_optimizer = bool(training_cfg.get("save_optimizer", True))
    fsdp_optimizer_state = str(training_cfg.get("fsdp_optimizer_state", "none"))
    checkpoint_name = str(training_cfg.get("checkpoint_name", "inverse_dynamics_mlp"))
    filter_missing_latents = bool(data_cfg.get("filter_missing_latents", False))
    metadata_profile = str(data_cfg.get("metadata_profile", "inference_safe"))
    temporal_history_cfg = model_cfg.get("temporal_history") or {}
    load_history_window = bool(temporal_history_cfg.get("enabled", False))
    use_predicted_next = bool(temporal_history_cfg.get("use_predicted_next", False))
    filter_missing_predicted_next = bool(temporal_history_cfg.get("filter_missing_predicted_next", use_predicted_next))

    dist_state = setup_distributed(args.device)
    device = dist_state["device"]
    distributed = bool(dist_state["distributed"])
    is_main = bool(dist_state["is_main"])
    local_rank = int(dist_state["local_rank"])
    brep_encoder_cfg = model_cfg.get("brep_encoder") or {}
    load_brep_graphs = bool(brep_encoder_cfg.get("enabled", False))
    filter_missing_brep = load_brep_graphs and bool(brep_encoder_cfg.get("filter_missing", True))
    load_brep_goal = load_brep_graphs and bool(brep_encoder_cfg.get("use_goal", True))
    train_loader = make_loader(
        manifest_train,
        project_root,
        batch_size,
        num_workers,
        shuffle=True,
        distributed=distributed,
        filter_missing_latents=filter_missing_latents,
        load_brep_graphs=load_brep_graphs,
        filter_missing_brep=filter_missing_brep,
        load_brep_goal=load_brep_goal,
        load_history_window=load_history_window,
        use_predicted_next=use_predicted_next,
        filter_missing_predicted_next=filter_missing_predicted_next,
        metadata_profile=metadata_profile,
    )
    val_loader = make_loader(
        manifest_test,
        project_root,
        batch_size,
        num_workers,
        shuffle=False,
        distributed=distributed,
        filter_missing_latents=filter_missing_latents,
        load_brep_graphs=load_brep_graphs,
        filter_missing_brep=filter_missing_brep,
        load_brep_goal=load_brep_goal,
        load_history_window=load_history_window,
        use_predicted_next=use_predicted_next,
        filter_missing_predicted_next=filter_missing_predicted_next,
        metadata_profile=metadata_profile,
    )
    base_model = build_model(model_cfg, vocab).to(device)
    tokenizer_checkpoint = training_cfg.get("tokenizer_checkpoint")
    if tokenizer_checkpoint:
        load_typed_tokenizer_checkpoint(
            base_model,
            resolve_path(str(tokenizer_checkpoint), config_path, must_exist=True),
            curve_vocab=curve_vocab,
        )
    checkpoint_dir = runs_dir / checkpoint_name
    tensorboard_cfg = training_cfg.get("tensorboard", {})
    if isinstance(tensorboard_cfg, dict):
        tensorboard_enabled = bool(tensorboard_cfg.get("enabled", False))
        tensorboard_dir_cfg = tensorboard_cfg.get("log_dir")
    else:
        tensorboard_enabled = bool(tensorboard_cfg)
        tensorboard_dir_cfg = None
    tensorboard_dir = (
        resolve_path(str(tensorboard_dir_cfg), config_path, must_exist=False)
        if tensorboard_dir_cfg
        else checkpoint_dir / "tensorboard"
    )
    configured_run_id = str(training_cfg.get("run_id", "")).strip()
    run_id = configured_run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_pid{os.getpid()}"
    )
    metrics_log_dir = checkpoint_dir / "logs" / run_id
    metrics_tensorboard_dir = tensorboard_dir / run_id if tensorboard_enabled else tensorboard_dir
    metrics_logger = (
        MetricsLogger(
            metrics_log_dir,
            run_id=run_id,
            tensorboard_enabled=tensorboard_enabled,
            tensorboard_dir=metrics_tensorboard_dir,
        )
        if is_main
        else None
    )
    start_epoch = 1
    global_step = 0

    if args.resume is not None:
        resume_path = resolve_path(args.resume, config_path, must_exist=True)
        resumed_epoch, global_step = load_checkpoint(resume_path, base_model, None)
        start_epoch = resumed_epoch + 1
        if is_main:
            print(f"resumed_from={resume_path} epoch={resumed_epoch} step={global_step}")

    strict_stage_cfg = training_cfg.get("strict_stage_freezing") or {}
    strict_stage_enabled = bool(strict_stage_cfg.get("enabled", False))
    active_trainable_stage = ""
    strict_freeze_status: dict[str, int | str] | None = None
    if strict_stage_enabled:
        initial_stage_cfg = effective_loss_config(loss_cfg, curriculum_cfg, start_epoch, global_step)
        active_trainable_stage = str(initial_stage_cfg.get("_curriculum_stage", training_phase))
        strict_freeze_status = apply_strict_curriculum_stage_freezing(
            base_model,
            active_trainable_stage,
            strict_stage_cfg,
        )
    else:
        apply_training_phase_freezing(base_model, training_cfg)

    total_params = sum(parameter.numel() for parameter in base_model.parameters())
    trainable_params = sum(parameter.numel() for parameter in base_model.parameters() if parameter.requires_grad)
    if str(model_cfg.get("scale_profile", "")).lower() == "3b" and is_main:
        if not (2.7e9 <= total_params <= 3.3e9):
            print(
                "warning: model.scale_profile=3b but parameter count is outside 2.7B-3.3B: "
                f"{total_params / 1.0e9:.3f}B"
            )

    model: torch.nn.Module = wrap_model_for_distributed(
        base_model,
        distributed=distributed,
        device=device,
        local_rank=local_rank,
        distributed_cfg=distributed_cfg,
    )
    optimizer = build_train_optimizer(
        model,
        lr=lr,
        weight_decay=weight_decay,
        optimizer_cfg=optimizer_cfg,
    )
    if args.resume is not None:
        checkpoint = torch.load(resolve_path(args.resume, config_path, must_exist=True), map_location="cpu")
        restored_optimizer = restore_optimizer_state_from_checkpoint(
            checkpoint,
            model,
            optimizer,
            fsdp_optimizer_state=fsdp_optimizer_state,
        )
        if is_main and save_optimizer and not restored_optimizer:
            print(
                "warning: checkpoint did not restore optimizer moments; "
                "for FSDP set training.fsdp_optimizer_state=full at save and resume "
                "(this can require substantial host memory)."
            )

    if is_main:
        print(json.dumps(
            {
                "device": str(device),
                "distributed": distributed,
                "distributed_strategy": str(distributed_cfg.get("strategy", "ddp")).lower(),
                "world_size": int(dist_state["world_size"]),
                "rank": int(dist_state["rank"]),
                "local_rank": local_rank,
                "train_samples": len(train_loader.dataset),
                "val_samples": len(val_loader.dataset),
                "batch_size_per_rank": batch_size,
                "global_batch_size": batch_size * int(dist_state["world_size"]),
                "grad_accum_steps": grad_accum_steps,
                "effective_global_batch_size": batch_size * int(dist_state["world_size"]) * grad_accum_steps,
                "max_grad_norm": max_grad_norm,
                "save_optimizer": save_optimizer,
                "fsdp_optimizer_state": fsdp_optimizer_state,
                "optimizer_groups": [
                    {
                        "name": str(group.get("group_name", index)),
                        "base_lr": float(group.get("base_lr", group["lr"])),
                        "weight_decay": float(group.get("weight_decay", 0.0)),
                        "parameter_tensors": len(group["params"]),
                    }
                    for index, group in enumerate(optimizer.param_groups)
                ],
                "scheduler": scheduler_cfg,
                "num_workers": num_workers,
                "filter_missing_latents": filter_missing_latents,
                "metadata_profile": metadata_profile,
                "train_missing_latents_filtered": int(getattr(train_loader.dataset, "filtered_missing_latents", 0)),
                "val_missing_latents_filtered": int(getattr(val_loader.dataset, "filtered_missing_latents", 0)),
                "load_history_window": load_history_window,
                "history_size": int(temporal_history_cfg.get("history_size", 0)),
                "use_predicted_next": use_predicted_next,
                "filter_missing_predicted_next": filter_missing_predicted_next,
                "train_missing_predicted_next_filtered": int(
                    getattr(train_loader.dataset, "filtered_missing_predicted_next", 0)
                ),
                "val_missing_predicted_next_filtered": int(
                    getattr(val_loader.dataset, "filtered_missing_predicted_next", 0)
                ),
                "load_brep_graphs": load_brep_graphs,
                "filter_missing_brep": filter_missing_brep,
                "load_brep_goal": load_brep_goal,
                "train_missing_brep_filtered": int(getattr(train_loader.dataset, "filtered_missing_brep", 0)),
                "val_missing_brep_filtered": int(getattr(val_loader.dataset, "filtered_missing_brep", 0)),
                "checkpoint_dir": str(checkpoint_dir),
                "save_every_steps": save_every_steps,
                "keep_last_step_checkpoints": keep_last_step_checkpoints,
                "tensorboard_enabled": tensorboard_enabled,
                "tensorboard_dir": str(tensorboard_dir),
                "class_sizes": {key: len(mapping) for key, mapping in vocab.items()},
                "curve_class_sizes": {key: len(mapping) for key, mapping in curve_vocab.items()},
                "operation_distribution_train": dict(Counter(normalize_label(row.get("operation")) for row in train_rows)),
                "class_weights": loss_cfg.get("class_weights", {}),
                "singleton_heads_disabled": singleton_heads,
                "model_mode": model_mode(model_cfg),
                "training_phase": training_phase,
                "strict_stage_freezing_enabled": strict_stage_enabled,
                "strict_trainable_stage": active_trainable_stage,
                "strict_freeze_status": strict_freeze_status,
                "model_total_params": total_params,
                "model_total_params_m": round(total_params / 1.0e6, 3),
                "model_trainable_params": trainable_params,
                "model_trainable_params_m": round(trainable_params / 1.0e6, 3),
                "metadata_dim": int(model_cfg.get("metadata_dim", 0)),
                "bbox_parameterization": str(model_cfg.get("bbox_parameterization", "corners")),
                "curriculum_enabled": bool(curriculum_cfg.get("enabled", False)),
                "theta_stats": theta_stats,
                "geometry_stats": geometry_stats,
                "profile_curve_param_stats": profile_curve_param_stats,
                "valid_geometry_fields": valid_geometry_fields,
                "valid_curve_slots": valid_curve_slots,
                "valid_local_bbox_fields": valid_local_bbox_fields,
                "valid_local_curve_fields": valid_local_curve_fields,
                "start_epoch": start_epoch,
            },
            ensure_ascii=False,
            indent=2,
        ))

    if args.dry_run:
        batch = next(iter(train_loader))
        dry_loss_cfg = effective_loss_config(loss_cfg, curriculum_cfg, start_epoch, global_step)
        with torch.no_grad():
            _, metrics = compute_losses(
                model,
                batch,
                vocab,
                curve_vocab,
                theta_stats,
                geometry_stats,
                profile_curve_param_stats,
                device,
                dry_loss_cfg,
            )
            current, next_tokens, goal = batch_to_device(batch, device)
            output = model_forward(model, current, next_tokens, goal, batch)
        if is_main:
            print(json.dumps(
                {
                    "dry_run_metrics": metrics,
                    "r_t_shape": list(batch["r_t"].shape),
                    "r_next_shape": list(batch["r_next"].shape),
                    "r_next_is_predicted": bool(batch.get("r_next_is_predicted", [False])[0])
                    if isinstance(batch.get("r_next_is_predicted"), list)
                    else use_predicted_next,
                    "gt_r_next_shape": list(batch["gt_r_next"].shape) if "gt_r_next" in batch else None,
                    "r_goal_shape": list(batch["r_goal"].shape),
                    "history_tokens_shape": list(batch["history_tokens"].shape)
                    if "history_tokens" in batch
                    else None,
                    "history_mask_shape": list(batch["history_mask"].shape) if "history_mask" in batch else None,
                    "theta_shape": list(batch["theta"].shape),
                    "theta_pred_shape": list(output["theta"].shape),
                    "geometry_shape": list(batch["geometry"].shape),
                    "geometry_pred_shape": list(output["geometry"].shape) if "geometry" in output else None,
                    "profile_curve_params_shape": list(batch["profile_curve_params"].shape),
                    "profile_curve_params_pred_shape": (
                        list(output["profile_curve_params"].shape) if "profile_curve_params" in output else None
                    ),
                    "profile_curve_type_logits_shape": (
                        list(output["profile_curve_type_logits"].shape)
                        if "profile_curve_type_logits" in output
                        else None
                    ),
                    "profile_bbox_prior_shape": (
                        list(output["profile_bbox_prior_local"].shape)
                        if "profile_bbox_prior_local" in output
                        else None
                    ),
                    "profile_bbox_final_shape": (
                        list(output["profile_bbox_final_local"].shape)
                        if "profile_bbox_final_local" in output
                        else None
                    ),
                    "count_logits_shapes": (
                        {key: list(value.shape) for key, value in output["count_logits"].items()}
                        if isinstance(output.get("count_logits"), dict)
                        else None
                    ),
                    "profile_curve_params_local_shape": (
                        list(output["profile_curve_params_local"].shape)
                        if "profile_curve_params_local" in output
                        else None
                    ),
                    "curve_valid_logits_shape": (
                        list(output["curve_valid_logits"].shape)
                        if "curve_valid_logits" in output
                        else None
                    ),
                    "curve_loop_id_logits_shape": (
                        list(output["curve_loop_id_logits"].shape)
                        if "curve_loop_id_logits" in output
                        else None
                    ),
                    "moe_router_debug_shapes": tensor_shape_tree(output.get("moe_router_debug")),
                    "example_action": batch["cad_action"][0],
                },
                ensure_ascii=False,
                indent=2,
            ))
            if metrics_logger is not None:
                metrics_logger.close()
        if distributed_is_initialized():
            dist.barrier()
            cleanup_distributed()
        return

    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    remaining_epochs = max(0, epochs - start_epoch + 1)
    total_steps = max_train_steps or math.ceil(remaining_epochs * len(train_loader) / grad_accum_steps)
    progress = (
        tqdm(total=total_steps, desc=f"inverse_dynamics_{model_mode(model_cfg)}", dynamic_ncols=True)
        if is_main
        else None
    )

    for epoch in range(start_epoch, epochs + 1):
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        epoch_loss_cfg = effective_loss_config(loss_cfg, curriculum_cfg, epoch, global_step)
        if strict_stage_enabled:
            epoch_stage = str(epoch_loss_cfg.get("_curriculum_stage", active_trainable_stage or training_phase))
            if epoch_stage != active_trainable_stage:
                strict_freeze_status = apply_strict_curriculum_stage_freezing(
                    model_for_checkpoint(model),
                    epoch_stage,
                    strict_stage_cfg,
                )
                # Do not rebuild the optimizer here.  Frozen parameters simply
                # receive no gradients; retaining the optimizer preserves Adam
                # moments for parameters that remain active across stages.
                active_trainable_stage = epoch_stage
                if is_main:
                    print(json.dumps(
                        {
                            "event": "strict_stage_switch",
                            "epoch": epoch,
                            "global_step": global_step,
                            "stage": active_trainable_stage,
                            "trainable_params": strict_freeze_status["trainable_params"],
                            "trainable_params_m": round(float(strict_freeze_status["trainable_params"]) / 1.0e6, 3),
                            "frozen_params": strict_freeze_status["frozen_params"],
                        },
                        ensure_ascii=False,
                    ))
        running: dict[str, float] = {}
        running_count = 0
        epoch_running: dict[str, float] = {}
        epoch_running_count = 0
        accum_counter = 0
        last_runtime_metrics: dict[str, float] = {}
        optimizer.zero_grad(set_to_none=True)

        for batch in train_loader:
            # Step-based curricula are re-evaluated at the start of each new
            # gradient-accumulation cycle.  ``global_step`` changes only after a
            # completed optimizer step, so a stage never changes mid-update.
            current_loss_cfg = effective_loss_config(
                loss_cfg,
                curriculum_cfg,
                epoch,
                global_step,
            )
            current_stage = str(
                current_loss_cfg.get("_curriculum_stage", active_trainable_stage or training_phase)
            )
            previous_stage = str(epoch_loss_cfg.get("_curriculum_stage", ""))
            if current_stage != previous_stage:
                epoch_loss_cfg = current_loss_cfg
                if strict_stage_enabled and current_stage != active_trainable_stage:
                    strict_freeze_status = apply_strict_curriculum_stage_freezing(
                        model_for_checkpoint(model),
                        current_stage,
                        strict_stage_cfg,
                    )
                    active_trainable_stage = current_stage
                    if is_main:
                        print(json.dumps(
                            {
                                "event": "strict_stage_switch",
                                "epoch": epoch,
                                "global_step": global_step,
                                "stage": active_trainable_stage,
                                "trainable_params": strict_freeze_status["trainable_params"],
                                "trainable_params_m": round(
                                    float(strict_freeze_status["trainable_params"]) / 1.0e6,
                                    3,
                                ),
                                "frozen_params": strict_freeze_status["frozen_params"],
                                "optimizer_rebuilt": False,
                            },
                            ensure_ascii=False,
                        ))
            else:
                epoch_loss_cfg = current_loss_cfg

            if accum_counter % grad_accum_steps == 0:
                update_optimizer_learning_rates(
                    optimizer,
                    global_step=global_step,
                    max_train_steps=max_train_steps,
                    scheduler_cfg=scheduler_cfg,
                    stage_multiplier=float(epoch_loss_cfg.get("lr_multiplier", 1.0)),
                )

            should_sync = (accum_counter + 1) % grad_accum_steps == 0
            sync_context = (
                model.no_sync()
                if distributed and not should_sync and hasattr(model, "no_sync")
                else contextlib.nullcontext()
            )
            batch_numerics_context = {
                "rank": int(dist_state["rank"]),
                "world_size": int(dist_state["world_size"]),
                "epoch": int(epoch),
                "global_step": int(global_step),
                "micro_step": int(accum_counter),
                "micro_step_in_accumulation": int(accum_counter % grad_accum_steps),
                "gradient_accumulation_steps": int(grad_accum_steps),
                "curriculum_stage": str(epoch_loss_cfg.get("_curriculum_stage", "none")),
                "precision": precision,
                "active_loss_weights": {
                    key: float(epoch_loss_cfg.get(key, 0.0))
                    for key in (
                        "pure_action",
                        "pure_topology",
                        "pure_structure",
                        "pure_codebook",
                        "pure_geometry_code",
                        "pure_grammar",
                        "moe_load_balance",
                    )
                    if float(epoch_loss_cfg.get(key, 0.0)) != 0.0
                },
                "batch": numerical_batch_context(batch),
            }
            with sync_context:
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                    loss, metrics = compute_losses(
                        model,
                        batch,
                        vocab,
                        curve_vocab,
                        theta_stats,
                        geometry_stats,
                        profile_curve_param_stats,
                        device,
                        epoch_loss_cfg,
                        numerics_context=(batch_numerics_context if check_forward_outputs else None),
                        failure_run_dir=checkpoint_dir,
                    )

                loss_summary = inspect_tensor(loss.detach(), "total_loss")
                if distributed_any(loss_summary.found, device):
                    failure_context = {**batch_numerics_context, "phase": "pre_backward_loss_check"}
                    write_failure_report(
                        checkpoint_dir,
                        context=failure_context,
                        summary=loss_summary,
                        details=[loss_summary.to_dict()] if loss_summary.found else [],
                    )
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError(
                        "Non-finite total loss detected on at least one rank before backward; "
                        f"local_summary={loss_summary.to_dict()}"
                    )

                # A branch can be numerically broken even when its current
                # curriculum weight is zero.  Stop on non-finite diagnostic
                # scalars as well; otherwise the failure can remain hidden until
                # that branch becomes active in a later stage.
                nonfinite_metrics = {
                    key: float(value)
                    for key, value in metrics.items()
                    if not math.isfinite(float(value))
                }
                if distributed_any(bool(nonfinite_metrics), device):
                    metric_values = torch.tensor(
                        list(nonfinite_metrics.values()) or [float("nan")],
                        dtype=torch.float32,
                        device=device,
                    )
                    metric_summary = inspect_tensor(metric_values, "diagnostic_metrics")
                    write_failure_report(
                        checkpoint_dir,
                        context={
                            **batch_numerics_context,
                            "phase": "pre_backward_metric_check",
                            "nonfinite_metrics": nonfinite_metrics,
                        },
                        summary=metric_summary,
                        details=[
                            {"metric": key, "value": value}
                            for key, value in nonfinite_metrics.items()
                        ],
                    )
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError(
                        "Non-finite diagnostic metric detected on at least one rank before backward; "
                        f"local_metrics={nonfinite_metrics}"
                    )

                (loss / grad_accum_steps).backward()

            if check_gradients_after_each_microbatch:
                micro_grad_summary, micro_grad_details = inspect_local_gradients(model)
                if distributed_any(micro_grad_summary.found, device):
                    write_failure_report(
                        checkpoint_dir,
                        context={**batch_numerics_context, "phase": "post_backward_microbatch_check"},
                        summary=micro_grad_summary,
                        details=micro_grad_details,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError(
                        "Non-finite gradient detected immediately after a gradient-accumulation microbatch; "
                        f"local_summary={micro_grad_summary.to_dict()}"
                    )

            accum_counter += 1
            running_count += 1
            epoch_running_count += 1
            for key, value in metrics.items():
                running[key] = running.get(key, 0.0) + value
                epoch_running[key] = epoch_running.get(key, 0.0) + value

            if not should_sync:
                continue

            current_stage_for_coverage = str(epoch_loss_cfg.get("_curriculum_stage", training_phase))
            if gradient_coverage_enabled and current_stage_for_coverage not in checked_gradient_stages:
                validate_gradient_coverage(
                    model,
                    stage_name=current_stage_for_coverage,
                    coverage_cfg=gradient_coverage_cfg,
                    device=device,
                    checkpoint_dir=checkpoint_dir,
                    global_step=global_step,
                    is_main=is_main,
                )
                checked_gradient_stages.add(current_stage_for_coverage)

            step_context = {
                **batch_numerics_context,
                "micro_step": int(accum_counter),
                "max_grad_norm": float(max_grad_norm),
                "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
                "phase": "optimizer_step",
            }
            step_safety_metrics = safe_optimizer_step(
                model=model,
                optimizer=optimizer,
                max_grad_norm=max_grad_norm,
                device=device,
                is_fsdp=is_fsdp_model(model),
                context=step_context,
                run_dir=checkpoint_dir,
                check_optimizer_state=(
                    check_optimizer_state_every_steps > 0
                    and (global_step + 1) % check_optimizer_state_every_steps == 0
                ),
            )
            global_step += 1

            runtime_metrics = {
                "lr": float(optimizer.param_groups[0]["lr"]),
                **step_safety_metrics,
                "gpu_memory_gb": tensorboard_gpu_memory_gb(device),
                "trainable_params_m": (
                    sum(
                        parameter.numel()
                        for parameter in model_for_checkpoint(model).parameters()
                        if parameter.requires_grad
                    )
                    / 1.0e6
                ),
            }
            # Runtime values are sampled per optimizer step, whereas objective
            # metrics are accumulated per microbatch.  Do not mix their
            # denominators; keep the latest runtime snapshot instead.
            last_runtime_metrics = dict(runtime_metrics)

            if global_step % log_every == 0:
                averaged = {key: value / running_count for key, value in running.items()}
                averaged.update(runtime_metrics)
                averaged = reduce_metric_dict(averaged, device)
                collapse_alerts = collapse_monitor.update(averaged, global_step=global_step)
                if collapse_alerts:
                    alert_payload = {
                        "global_step": global_step,
                        "epoch": epoch,
                        "stage": str(epoch_loss_cfg.get("_curriculum_stage", "none")),
                        "alerts": [
                            {
                                "name": alert.name,
                                "consecutive_windows": alert.consecutive_windows,
                                "evidence": alert.evidence,
                            }
                            for alert in collapse_alerts
                        ],
                    }
                    if is_main:
                        failure_dir = checkpoint_dir / "failures" / f"collapse_step_{global_step:08d}"
                        failure_dir.mkdir(parents=True, exist_ok=True)
                        (failure_dir / "collapse_alert.json").write_text(
                            json.dumps(alert_payload, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                    if collapse_monitor.abort_on_alert:
                        optimizer.zero_grad(set_to_none=True)
                        raise RuntimeError(
                            "Finite-value model collapse detected: "
                            + ", ".join(alert.name for alert in collapse_alerts)
                        )
                if progress is not None:
                    progress_metrics = {
                        "stage": f"{averaged.get('curriculum_stage', 0.0):.0f}",
                        "total": f"{averaged.get('pure_total', averaged.get('total', 0.0)):.4f}",
                        "act": f"{averaged.get('pure_action', 0.0):.4f}",
                        "topo": f"{averaged.get('pure_topology', 0.0):.4f}",
                        "geom": f"{averaged.get('pure_geometry_code', 0.0):.4f}",
                        "grammar": f"{averaged.get('pure_grammar', 0.0):.4f}",
                        "trainM": f"{averaged.get('trainable_params_m', 0.0):.1f}",
                    }
                    if averaged.get("typed_fsq_code_ce", 0.0) > 0.0:
                        progress_metrics["fsqCE"] = f"{averaged.get('typed_fsq_code_ce', 0.0):.4f}"
                        progress_metrics["fsqAcc"] = f"{averaged.get('typed_fsq_code_acc', 0.0):.3f}"
                    elif averaged.get("pure_codebook", 0.0) > 0.0:
                        progress_metrics["book"] = f"{averaged.get('pure_codebook', 0.0):.4f}"
                    progress.set_postfix(progress_metrics)
                if is_main and metrics_logger is not None:
                    metrics_logger.write_step(epoch, global_step, "train", averaged)
                running.clear()
                running_count = 0

            if progress is not None:
                progress.update(1)
            if save_every_steps > 0 and global_step % save_every_steps == 0:
                should_call_step_save = is_main or is_fsdp_model(model)
                if should_call_step_save:
                    save_checkpoint(
                        checkpoint_dir / f"checkpoint_step_{global_step:06d}.pt",
                        model,
                        optimizer,
                        epoch,
                        global_step,
                        config,
                        vocab,
                        curve_vocab,
                        theta_stats,
                        geometry_stats,
                        profile_curve_param_stats,
                        save_optimizer=save_optimizer,
                        fsdp_optimizer_state=fsdp_optimizer_state,
                    )
                if is_main:
                    cleanup_old_step_checkpoints(checkpoint_dir, keep_last_step_checkpoints)
            if max_train_steps and global_step >= max_train_steps:
                break

        train_epoch_metrics = {
            key: value / max(epoch_running_count, 1) for key, value in epoch_running.items()
        }
        train_epoch_metrics.update(last_runtime_metrics)
        train_epoch_metrics = reduce_metric_dict(train_epoch_metrics, device)
        if is_main and metrics_logger is not None:
            metrics_logger.write(epoch, global_step, "train", train_epoch_metrics)

        if eval_every > 0 and epoch % eval_every == 0:
            autonomous_loss_cfg = copy.deepcopy(epoch_loss_cfg)
            autonomous_loss_cfg["typed_condition_source"] = "pred"
            autonomous_loss_cfg["feature_grammar_type_source"] = "pred"
            autonomous_loss_cfg["feature_grammar_valid_source"] = "pred"
            autonomous_metrics = evaluate(
                model,
                val_loader,
                vocab,
                curve_vocab,
                theta_stats,
                geometry_stats,
                profile_curve_param_stats,
                device,
                autonomous_loss_cfg,
                precision,
                eval_max_batches,
            )
            if is_main and metrics_logger is not None:
                metrics_logger.write(epoch, global_step, "val_autonomous", autonomous_metrics)
            if is_main:
                print(
                    f"\nepoch={epoch} val_autonomous="
                    + json.dumps(autonomous_metrics, ensure_ascii=False)
                )

            if evaluate_oracle_condition:
                oracle_loss_cfg = copy.deepcopy(epoch_loss_cfg)
                oracle_loss_cfg["typed_condition_source"] = "gt"
                oracle_loss_cfg["typed_condition_gt_probability"] = 1.0
                oracle_loss_cfg["feature_grammar_type_source"] = "gt"
                oracle_loss_cfg["feature_grammar_valid_source"] = "gt"
                oracle_metrics = evaluate(
                    model,
                    val_loader,
                    vocab,
                    curve_vocab,
                    theta_stats,
                    geometry_stats,
                    profile_curve_param_stats,
                    device,
                    oracle_loss_cfg,
                    precision,
                    eval_max_batches,
                )
                if is_main and metrics_logger is not None:
                    metrics_logger.write(epoch, global_step, "val_oracle", oracle_metrics)
                if is_main:
                    exposure_gap = {
                        key: autonomous_metrics[key] - oracle_metrics[key]
                        for key in autonomous_metrics.keys() & oracle_metrics.keys()
                        if key.endswith("_mae") or key.endswith("_acc") or key in {"total", "pure_total"}
                    }
                    (checkpoint_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
                    (checkpoint_dir / "diagnostics" / f"exposure_gap_epoch_{epoch:04d}.json").write_text(
                        json.dumps(
                            {
                                "epoch": epoch,
                                "global_step": global_step,
                                "autonomous": autonomous_metrics,
                                "oracle": oracle_metrics,
                                "autonomous_minus_oracle": exposure_gap,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(
                        f"epoch={epoch} val_oracle="
                        + json.dumps(oracle_metrics, ensure_ascii=False)
                    )
            model.train()

        should_call_save = is_main or is_fsdp_model(model)
        if should_call_save:
            save_checkpoint(
                checkpoint_dir / "latest.pt",
                model,
                optimizer,
                epoch,
                global_step,
                config,
                vocab,
                curve_vocab,
                theta_stats,
                geometry_stats,
                profile_curve_param_stats,
                save_optimizer=save_optimizer,
                fsdp_optimizer_state=fsdp_optimizer_state,
            )
            if save_every > 0 and epoch % save_every == 0:
                save_checkpoint(
                    checkpoint_dir / f"checkpoint_epoch_{epoch}.pt",
                    model,
                    optimizer,
                    epoch,
                    global_step,
                    config,
                    vocab,
                    curve_vocab,
                    theta_stats,
                    geometry_stats,
                    profile_curve_param_stats,
                    save_optimizer=save_optimizer,
                    fsdp_optimizer_state=fsdp_optimizer_state,
                )
        if is_main and save_every > 0 and epoch % save_every == 0:
            cleanup_old_epoch_checkpoints(checkpoint_dir, keep_last)
        if distributed_is_initialized():
            dist.barrier()

        if max_train_steps and global_step >= max_train_steps:
            break

    if progress is not None:
        progress.close()
    if is_main:
        print(f"saved_latest={checkpoint_dir / 'latest.pt'}")
        if metrics_logger is not None:
            metrics_logger.close()
    cleanup_distributed()


if __name__ == "__main__":
    main()
