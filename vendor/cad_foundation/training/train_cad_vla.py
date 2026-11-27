"""Train the unified typed autoregressive CAD-VLA policy.

The trainer intentionally keeps one policy objective family: next-token cross
entropy over fixed CAD tokens, sample-local entity pointers, and typed geometry
codes.  It supports single GPU, DDP, and FSDP, keeps V5 fail-fast numerical
checks, and can mix Fusion 360 and FllumaOne rows with explicit source ratios.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Iterable, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler, Subset
from tqdm import tqdm
import yaml

try:
    from torch.distributed.fsdp import (
        CPUOffload,
        FullyShardedDataParallel as FSDP,
        FullStateDictConfig,
        MixedPrecision,
        ShardingStrategy,
        StateDictType,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
except Exception:  # pragma: no cover - depends on PyTorch build
    CPUOffload = FSDP = FullStateDictConfig = MixedPrecision = ShardingStrategy = StateDictType = None
    transformer_auto_wrap_policy = None

try:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )
except Exception:  # pragma: no cover
    CheckpointImpl = apply_activation_checkpointing = checkpoint_wrapper = None

from cad_foundation.vla.dataset import CADVLADataset, balanced_source_indices, cad_vla_collate
from cad_foundation.vla.generation import (
    finalize_generation_metrics,
    generate_action_sequences,
    generation_metric_sums,
    reference_sequences_from_batch,
)
from cad_foundation.vla.model import PointLatentBlock, build_cad_vla_model, compute_cad_vla_loss
from cad_foundation.vla.objectives import executor_preference_loss, multi_positive_marginal_loss
from cad_foundation.vla.schema import TokenKind
from cad_foundation.vla.vocab import CADVLAVocabulary
from cad_foundation.training.numerics import (
    distributed_any,
    inspect_tensor_tree,
    safe_optimizer_step,
    write_failure_report,
)


@dataclass(frozen=True)
class DistributedContext:
    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    is_main: bool
    device: torch.device


@dataclass(frozen=True)
class ValidationView:
    loader: DataLoader
    sampler: Any
    metric_prefix: str
    max_batches: int
    rows: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train unified typed CAD-VLA policy")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = payload.pop("extends", None)
    if parent:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        payload = deep_update(load_config(parent_path.resolve()), payload)
    return payload


def config_hash(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def setup_distributed(device_arg: str) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        use_cuda = torch.cuda.is_available() and str(device_arg).startswith("cuda")
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend)
    else:
        device = torch.device(device_arg if torch.cuda.is_available() or not str(device_arg).startswith("cuda") else "cpu")
    return DistributedContext(distributed, rank, local_rank, world_size, rank == 0, device)


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int, rank: int) -> None:
    # Model initialization must be identical on every rank.  Distributed
    # samplers already provide rank-specific data ordering.
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(value: str | Path, config_path: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(value))))
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path, config_path.parent.parent / path, config_path.parent / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: move_to_device(child, device) for key, child in value.items()}
    if isinstance(value, list):
        return [move_to_device(child, device) for child in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(child, device) for child in value)
    return value


def _json_preview(value: Any, *, depth: int = 0, limit: int = 16) -> Any:
    """Convert batch identity metadata to a compact, standards-safe value."""

    if depth >= 4:
        return "<max-depth>"
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        if isinstance(value, str) and len(value) > 512:
            return value[:512] + "..."
        return value
    if isinstance(value, dict):
        return {
            str(key): _json_preview(child, depth=depth + 1, limit=limit)
            for key, child in list(value.items())[:limit]
        }
    if isinstance(value, (list, tuple)):
        return [_json_preview(child, depth=depth + 1, limit=limit) for child in value[:limit]]
    return str(value)


def cad_vla_batch_failure_context(batch: dict[str, Any]) -> dict[str, Any]:
    """Return sample identities and paths needed to replay a failing batch."""

    keys = (
        "sample_id",
        "dataset",
        "episode_id",
        "instruction",
        "current",
        "next",
        "goal",
        "normalization",
        "target_ir",
        "geometry_tokenizer",
    )
    return {key: _json_preview(batch[key]) for key in keys if key in batch}


def _tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
    """Summarize one tensor without repairing or hiding non-finite values."""

    detached = tensor.detach()
    stats: dict[str, Any] = {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "elements": int(detached.numel()),
    }
    if detached.numel() == 0:
        return stats
    if detached.is_floating_point():
        fp32 = detached.float()
        finite = torch.isfinite(fp32)
        finite_count = int(finite.sum().item())
        stats.update({
            "finite": finite_count,
            "nan": int(torch.isnan(fp32).sum().item()),
            "posinf": int(torch.isposinf(fp32).sum().item()),
            "neginf": int(torch.isneginf(fp32).sum().item()),
        })
        if finite_count:
            finite_values = fp32[finite]
            stats.update({
                "min": float(finite_values.min().item()),
                "max": float(finite_values.max().item()),
                "mean": float(finite_values.mean().item()),
                "abs_max": float(finite_values.abs().max().item()),
            })
        return stats
    stats["min"] = int(detached.min().item())
    stats["max"] = int(detached.max().item())
    return stats


def _tensor_tree_stats(value: Any, name: str, *, max_tensors: int = 64) -> dict[str, dict[str, Any]]:
    """Flatten a nested tensor tree into bounded per-tensor diagnostics."""

    out: dict[str, dict[str, Any]] = {}

    def visit(item: Any, item_name: str) -> None:
        if len(out) >= max_tensors:
            return
        if isinstance(item, torch.Tensor):
            out[item_name] = _tensor_stats(item)
            return
        if isinstance(item, dict):
            for key, child in item.items():
                visit(child, f"{item_name}.{key}")
            return
        if isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                visit(child, f"{item_name}[{index}]")

    visit(value, name)
    return out


def _loss_components(metrics: dict[str, torch.Tensor], total: torch.Tensor) -> dict[str, torch.Tensor]:
    components = {
        key: value
        for key, value in metrics.items()
        if key.startswith("loss_") and isinstance(value, torch.Tensor)
    }
    return {"train_total": total.detach(), **components}


def _scalar_snapshot(value: torch.Tensor) -> Any:
    if value.numel() != 1:
        return _tensor_stats(value)
    scalar = float(value.detach().float().item())
    return scalar if math.isfinite(scalar) else str(scalar)


def guard_cad_vla_forward_numerics(
    *,
    outputs: dict[str, torch.Tensor],
    metrics: dict[str, torch.Tensor],
    total: torch.Tensor,
    batch: dict[str, Any],
    device: torch.device,
    run_dir: Path | None,
    rank: int,
    world_size: int,
    global_step: int,
    epoch: int,
    micro_step_in_accumulation: int,
    grad_accum_steps: int,
    phase: str,
    check_outputs: bool = False,
) -> None:
    """Synchronously stop every rank and persist a replayable forward failure.

    Loss scalars are checked on every micro-batch. Large model outputs are only
    scanned periodically or after a loss failure, keeping the healthy path
    inexpensive while making a rare NaN actionable.
    """

    loss_tree = _loss_components(metrics, total)
    loss_summary, loss_details = inspect_tensor_tree(loss_tree, "cad_vla_losses")
    loss_bad_any_rank = distributed_any(loss_summary.found, device)

    output_summary = None
    output_details: list[dict[str, Any]] = []
    output_bad_any_rank = False
    if loss_bad_any_rank or check_outputs:
        output_summary, output_details = inspect_tensor_tree(outputs, "cad_vla_outputs")
        output_bad_any_rank = distributed_any(output_summary.found, device)

    if not loss_bad_any_rank and not output_bad_any_rank:
        return

    batch_summary, batch_details = inspect_tensor_tree(batch, "cad_vla_batch")
    local_summary = loss_summary
    if not local_summary.found and output_summary is not None and output_summary.found:
        local_summary = output_summary
    if not local_summary.found and batch_summary.found:
        local_summary = batch_summary

    selected_batch_tensors = {
        key: batch[key]
        for key in (
            "current_points",
            "current_point_mask",
            "goal_points",
            "goal_point_mask",
            "entity_features",
            "entity_mask",
            "entity_type_ids",
            "entity_source_ids",
            "entity_parent_ids",
            "target_kind",
            "target_value",
            "target_aux",
            "target_raw_value",
            "target_raw_scale",
            "refinement_target",
            "refinement_mask",
            "refinement_scale",
            "effect_target",
            "effect_mask",
            "candidate_score_target",
            "candidate_score_valid",
            "brep_graph",
        )
        if key in batch
    }
    origins = []
    if loss_summary.found:
        origins.append("loss")
    if output_summary is not None and output_summary.found:
        origins.append("model_output")
    if batch_summary.found:
        origins.append("batch_input")
    if not origins:
        origins.append("peer_rank")

    context = {
        "phase": f"{phase}_forward_or_loss",
        "rank": int(rank),
        "world_size": int(world_size),
        "global_step": int(global_step),
        "pending_optimizer_step": int(global_step + (1 if phase == "train" else 0)),
        "epoch": int(epoch),
        "micro_step_in_accumulation": int(micro_step_in_accumulation),
        "grad_accum_steps": int(grad_accum_steps),
        "local_failure_origins": origins,
        "sample_context": cad_vla_batch_failure_context(batch),
        "loss_components": {key: _scalar_snapshot(value) for key, value in loss_tree.items()},
        "output_tensor_stats": _tensor_tree_stats(outputs, "cad_vla_outputs"),
        "batch_tensor_stats": _tensor_tree_stats(selected_batch_tensors, "cad_vla_batch"),
    }
    details = [*loss_details, *output_details, *batch_details]
    report_path: Path | None = None
    report_error: str | None = None
    try:
        report_path = write_failure_report(
            run_dir,
            context=context,
            summary=local_summary,
            details=details,
        )
    except Exception as exc:  # keep every rank on the same failure path
        report_error = repr(exc)

    if dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        except Exception:
            pass
    location = str(report_path) if report_path is not None else "not-written"
    if report_error:
        location = f"{location}; report_error={report_error}"
    raise FloatingPointError(
        "Non-finite CAD-VLA forward output or loss detected on at least one rank; "
        f"phase={phase} step={global_step} micro={micro_step_in_accumulation}/{grad_accum_steps} "
        f"local_origins={origins} report={location}"
    )


class DistributedSourceMixSampler(Sampler[int]):
    """Weighted replacement sampler with deterministic rank partitioning.

    ``source_mix`` specifies desired sampling fractions, not raw multipliers.
    For example ``{"fusion360": 0.5, "fllumaone": 0.5}`` gives both datasets
    equal expected probability even when their manifest sizes differ.
    """

    def __init__(
        self,
        dataset: CADVLADataset,
        *,
        source_mix: dict[str, float],
        samples_per_rank: int,
        rank: int,
        world_size: int,
        seed: int,
        pointer_row_boost: float = 1.0,
        action_weights: dict[str, float] | None = None,
        static_token_weights: dict[str, float] | None = None,
    ) -> None:
        self.samples_per_rank = int(samples_per_rank)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.epoch = 0
        counts: dict[str, int] = {}
        action_weights = {str(key).lower(): max(float(value), 0.0) for key, value in (action_weights or {}).items()}
        static_token_weights = {str(key).upper(): max(float(value), 0.0) for key, value in (static_token_weights or {}).items()}
        pointer_row_boost = max(float(pointer_row_boost), 0.0)
        sources: list[str] = []
        row_boosts = []
        boost_sums: dict[str, float] = {}
        for row in dataset.rows:
            source = str(row.get("dataset", "unknown"))
            counts[source] = counts.get(source, 0) + 1
            sources.append(source)
            has_pointer = any(str(token.get("kind", "")).lower() == "pointer" for token in row.get("target_sequence") or [])
            pointer_boost = pointer_row_boost if has_pointer else 1.0
            action = str((row.get("target_ir") or {}).get("action", "unknown")).lower()
            action_boost = action_weights.get(action, 1.0)
            row_static_tokens = {
                str(token.get("value", "")).upper()
                for token in row.get("target_sequence") or []
                if str(token.get("kind", "")).lower() == "static"
            }
            static_boost = max(
                [static_token_weights[token] for token in row_static_tokens if token in static_token_weights],
                default=1.0,
            )
            boost = max(pointer_boost * action_boost * static_boost, 0.0)
            row_boosts.append(boost)
            boost_sums[source] = boost_sums.get(source, 0.0) + boost
        normalized = {str(key): max(float(value), 0.0) for key, value in source_mix.items()}
        missing_sources = sorted(source for source, weight in normalized.items() if weight > 0.0 and source not in counts)
        if missing_sources:
            raise ValueError(
                f"source_mix requests datasets absent from the manifest: {missing_sources}; "
                f"available={sorted(counts)}"
            )
        total_requested = sum(normalized.values())
        if total_requested <= 0.0:
            normalized = {source: 1.0 for source in counts}
            total_requested = float(len(normalized))
        desired = {source: value / total_requested for source, value in normalized.items()}
        fallback_sources = [source for source in counts if source not in desired]
        remaining = max(0.0, 1.0 - sum(desired.values()))
        if fallback_sources and remaining > 0.0:
            share = remaining / len(fallback_sources)
            desired.update({source: share for source in fallback_sources})
        weights = []
        for source, boost in zip(sources, row_boosts, strict=True):
            fraction = desired.get(source, 0.0)
            denominator = boost_sums.get(source, 0.0)
            weights.append(fraction * boost / denominator if denominator > 0.0 else 0.0)
        tensor = torch.tensor(weights, dtype=torch.double)
        if not bool((tensor > 0).any().item()):
            tensor.fill_(1.0)
        self.weights = tensor / tensor.sum()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        total = self.samples_per_rank * self.world_size
        sampled = torch.multinomial(self.weights, total, replacement=True, generator=generator)
        rank_indices = sampled[self.rank:total:self.world_size]
        return iter(rank_indices.tolist())

    def __len__(self) -> int:
        return self.samples_per_rank


def _fsdp_strategy(name: str) -> Any:
    if ShardingStrategy is None:
        raise RuntimeError("FSDP is not available in this PyTorch build")
    value = str(name).lower()
    mapping = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    if value in mapping:
        return mapping[value]
    if value == "hybrid_shard" and hasattr(ShardingStrategy, "HYBRID_SHARD"):
        return ShardingStrategy.HYBRID_SHARD
    raise ValueError(f"Unknown FSDP sharding strategy: {name}")


def _parameter_dtype_from_name(value: str) -> torch.dtype:
    normalized = str(value).lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"Unsupported FSDP parameter dtype: {value}")


def floating_parameter_dtype_counts(model: nn.Module) -> dict[str, int]:
    counts: dict[str, int] = {}
    for parameter in model.parameters():
        if not parameter.is_floating_point():
            continue
        key = str(parameter.dtype)
        counts[key] = counts.get(key, 0) + parameter.numel()
    return counts


def prepare_fsdp_parameter_dtype(model: nn.Module, cfg: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    """Give every FSDP flat-parameter group a uniform master dtype.

    Hugging Face may load Qwen in BF16 while PEFT and the CAD adapters are
    initialized in FP32. PyTorch FSDP cannot flatten that mixture. Keeping
    FP32 master parameters and using FSDP mixed precision for BF16 compute is
    also preferable to storing Adam moments in BF16.
    """

    before = floating_parameter_dtype_counts(model)
    requested = cfg.get("parameter_dtype")
    if requested is not None:
        target = _parameter_dtype_from_name(str(requested))
        if set(before) != {str(target)}:
            model.to(dtype=target)
    after = floating_parameter_dtype_counts(model)
    if len(after) > 1:
        raise ValueError(
            "FSDP requires uniform floating parameter dtypes before flattening; "
            f"found {after}. Set distributed.parameter_dtype=float32."
        )
    return before, after


def transformer_layer_classes(model: nn.Module) -> set[type[nn.Module]]:
    """Discover native and Hugging Face transformer blocks for FSDP wrapping."""

    classes: set[type[nn.Module]] = {
        nn.TransformerEncoderLayer,
        nn.TransformerDecoderLayer,
        PointLatentBlock,
    }
    for module in model.modules():
        class_name = module.__class__.__name__
        module_name = module.__class__.__module__
        if class_name == "ResamplerBlock":
            classes.add(type(module))
        if module_name.startswith("transformers.") and class_name.endswith("DecoderLayer"):
            classes.add(type(module))
    return classes


def wrap_distributed(
    model: nn.Module,
    ctx: DistributedContext,
    cfg: dict[str, Any],
    *,
    ignored_modules: Iterable[nn.Module] | None = None,
) -> nn.Module:
    if not ctx.distributed:
        return model.to(ctx.device)
    strategy = str(cfg.get("strategy", "fsdp")).lower()
    if strategy == "ddp":
        model = model.to(ctx.device)
        return DistributedDataParallel(
            model,
            device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None,
            output_device=ctx.local_rank if ctx.device.type == "cuda" else None,
            find_unused_parameters=bool(cfg.get("find_unused_parameters", False)),
        )
    if strategy != "fsdp" or FSDP is None or MixedPrecision is None or CPUOffload is None:
        raise RuntimeError("distributed.strategy=fsdp requested but FSDP is unavailable")
    dtype_before, dtype_after = prepare_fsdp_parameter_dtype(model, cfg)
    if ctx.is_main:
        print(json.dumps({
            "event": "fsdp_parameter_dtype",
            "before": dtype_before,
            "after": dtype_after,
        }, ensure_ascii=False))
    precision = str(cfg.get("mixed_precision", "bf16")).lower()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16 if precision == "fp16" else torch.float32
    layer_classes = transformer_layer_classes(model)
    if bool(cfg.get("activation_checkpointing", True)):
        if apply_activation_checkpointing is None or checkpoint_wrapper is None or CheckpointImpl is None:
            raise RuntimeError("Activation checkpointing requested but checkpoint wrapper APIs are unavailable")
        from functools import partial

        wrapper = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=wrapper,
            check_fn=lambda module: isinstance(module, tuple(layer_classes)),
        )
    auto_wrap_policy = None
    if transformer_auto_wrap_policy is not None:
        from functools import partial

        auto_wrap_policy = partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_classes)
    return FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=_fsdp_strategy(str(cfg.get("sharding_strategy", "full_shard"))),
        mixed_precision=MixedPrecision(param_dtype=dtype, reduce_dtype=dtype, buffer_dtype=dtype),
        ignored_modules=list(ignored_modules or []),
        cpu_offload=CPUOffload(offload_params=bool(cfg.get("cpu_offload", False))),
        device_id=ctx.device if ctx.device.type == "cuda" else None,
        sync_module_states=bool(cfg.get("sync_module_states", False)),
        use_orig_params=True,
        limit_all_gathers=bool(cfg.get("limit_all_gathers", True)),
    )


def is_fsdp(model: nn.Module) -> bool:
    return FSDP is not None and isinstance(model, FSDP)


def underlying_model(model: nn.Module) -> nn.Module:
    if isinstance(model, DistributedDataParallel):
        return model.module
    if is_fsdp(model):
        return model.module
    return model


def build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    base_lr = float(cfg.get("lr", 1.0e-4))
    weight_decay = float(cfg.get("weight_decay", 0.1))
    betas = tuple(float(value) for value in cfg.get("betas", [0.9, 0.95]))
    eps = float(cfg.get("eps", 1.0e-8))
    factors = cfg.get("lr_factors") or {}
    groups: dict[tuple[str, bool], dict[str, Any]] = {}

    def family(name: str) -> str:
        lowered = name.lower()
        if "qwen" in lowered and ("lora_" in lowered or "adapter" in lowered):
            return "qwen_lora"
        if "qwen" in lowered:
            return "qwen_backbone"
        if any(key in lowered for key in ("multimodal_resampler", "geometry_projector", "entity_projector")):
            return "multimodal_adapters"
        if any(key in name for key in ("point_encoder", "entity_encoder", "entity_context", "brep_encoder")):
            return "state_encoders"
        if any(key in name for key in ("scalar_residual_expert", "structured_refiner")):
            return "continuous_experts"
        if "effect_value_head" in name:
            return "effect_value_head"
        if any(key in name for key in ("static_head", "pointer_query", "pointer_key", "geometry_head")):
            return "output_heads"
        if "action_decoder" in name:
            return "action_decoder"
        if "context_encoder" in name:
            return "context_encoder"
        return "embeddings_and_misc"

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        no_decay = parameter.ndim < 2 or name.endswith(".bias") or "norm" in name.lower() or "embedding" in name.lower()
        group_name = family(name)
        key = (group_name, no_decay)
        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": base_lr * float(factors.get(group_name, 1.0)),
                "weight_decay": 0.0 if no_decay else weight_decay,
                "name": f"{group_name}:{'no_decay' if no_decay else 'decay'}",
            }
        groups[key]["params"].append(parameter)
    if not groups:
        raise ValueError("No trainable parameters")
    return torch.optim.AdamW(list(groups.values()), lr=base_lr, betas=betas, eps=eps)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict[str, Any], max_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = int(cfg.get("warmup_steps", 1000))
    min_ratio = float(cfg.get("min_lr_ratio", 0.1))

    def multiplier(step: int) -> float:
        if warmup > 0 and step < warmup:
            return max((step + 1) / warmup, 1.0e-6)
        progress = (step - warmup) / max(max_steps - warmup, 1)
        progress = max(0.0, min(1.0, progress))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def build_dataset(config: dict[str, Any], config_path: Path, vocab: CADVLAVocabulary, split: str) -> CADVLADataset:
    data_cfg = config["data"]
    quality_cfg = data_cfg.get("quality") or {}
    model_cfg = config.get("model") or {}
    backbone_cfg = model_cfg.get("backbone") or {}
    qwen_text = str(backbone_cfg.get("type", "custom")).lower() in {"qwen", "qwen3"}
    text_cfg = backbone_cfg.get("text_tokenizer") or {}
    tokenizer_path = (
        resolve_path(str(backbone_cfg.get("model_path")), config_path)
        if qwen_text and backbone_cfg.get("model_path")
        else None
    )
    manifest_key = f"{split}_manifest"
    manifest = resolve_path(data_cfg[manifest_key], config_path)
    roots = [resolve_path(path, config_path) for path in data_cfg.get("roots", [])]
    return CADVLADataset(
        manifest,
        vocab,
        roots=roots,
        num_points=int(data_cfg.get("num_points", 2048)),
        max_text_tokens=int(data_cfg.get("max_text_tokens", 128)),
        text_hash_buckets=int((model_cfg.get("text_encoder") or {}).get("hash_buckets", 32768)),
        max_history_tokens=int(data_cfg.get("max_history_tokens", 128)),
        max_action_tokens=int(data_cfg.get("max_action_tokens", 384)),
        max_entities=int(data_cfg.get("max_entities", 256)),
        load_brep=bool(data_cfg.get("load_brep", True)),
        require_goal_points=bool(data_cfg.get("require_goal_points", True)),
        shuffle_entities=bool(data_cfg.get("shuffle_train_entities", True)) if split == "train" else False,
        entity_shuffle_seed=int(data_cfg.get("entity_shuffle_seed", config.get("training", {}).get("seed", 0))),
        max_refinement_values=int(data_cfg.get("max_refinement_values", 240)),
        max_positive_sequences=int(data_cfg.get("max_positive_sequences", 4)),
        max_preference_candidates=int(data_cfg.get("max_preference_candidates", 8)),
        lazy_manifest=bool(data_cfg.get("lazy_manifest", False)),
        max_manifest_rows=(
            int(data_cfg[f"max_{split}_rows"])
            if data_cfg.get(f"max_{split}_rows") is not None
            else None
        ),
        hf_tokenizer_path=tokenizer_path,
        hf_tokenizer_local_files_only=bool(backbone_cfg.get("local_files_only", True)),
        hf_tokenizer_trust_remote_code=bool(backbone_cfg.get("trust_remote_code", False)),
        hf_tokenizer_use_fast=bool(text_cfg.get("use_fast", True)),
        text_apply_chat_template=bool(text_cfg.get("apply_chat_template", False)),
        text_system_prompt=str(text_cfg.get("system_prompt", "")),
        text_prompt_template=str(text_cfg.get("prompt_template", "{instruction}")),
        validate_data_quality=bool(quality_cfg.get("enabled", True)),
        max_entity_feature_abs=float(quality_cfg.get("max_entity_feature_abs", 1.0e12)),
        max_abs_coordinate=float(quality_cfg.get("max_abs_coordinate", 1.0e12)),
        max_spatial_to_goal_ratio=float(quality_cfg.get("max_spatial_to_goal_ratio", 1.0e6)),
        max_volume_to_goal_cube_ratio=float(
            quality_cfg.get("max_volume_to_goal_cube_ratio", 1.0e9)
        ),
        max_quality_examples=int(quality_cfg.get("max_examples", 20)),
        quarantine_invalid_episode_suffix=bool(
            quality_cfg.get("quarantine_invalid_episode_suffix", True)
        ),
    )


def build_loaders(
    config: dict[str, Any],
    config_path: Path,
    vocab: CADVLAVocabulary,
    ctx: DistributedContext,
    *,
    batch_size_override: int | None,
    workers_override: int | None,
) -> tuple[
    CADVLADataset,
    CADVLADataset,
    DataLoader,
    DataLoader,
    Any,
    Any,
    dict[str, ValidationView],
]:
    training_cfg = config["training"]
    data_cfg = config["data"]
    batch_size = int(batch_size_override or training_cfg.get("batch_size_per_rank", 2))
    workers = int(workers_override if workers_override is not None else data_cfg.get("num_workers", 4))
    train_dataset = build_dataset(config, config_path, vocab, "train")
    val_dataset = build_dataset(config, config_path, vocab, "val")
    source_mix = data_cfg.get("source_mix") or {}
    sampling_cfg = data_cfg.get("sampling") or {}
    samples_per_rank = int(data_cfg.get("samples_per_epoch_per_rank", max(len(train_dataset) // max(ctx.world_size, 1), batch_size)))
    use_weighted_sampler = (
        bool(source_mix)
        or float(sampling_cfg.get("pointer_row_boost", 1.0)) != 1.0
        or bool(sampling_cfg.get("action_weights"))
        or bool(sampling_cfg.get("static_token_weights"))
    )
    if use_weighted_sampler:
        train_sampler: Any = DistributedSourceMixSampler(
            train_dataset,
            source_mix={str(key): float(value) for key, value in source_mix.items()},
            samples_per_rank=samples_per_rank,
            rank=ctx.rank,
            world_size=ctx.world_size,
            seed=int(training_cfg.get("seed", 42)),
            pointer_row_boost=float(sampling_cfg.get("pointer_row_boost", 1.0)),
            action_weights={str(key): float(value) for key, value in (sampling_cfg.get("action_weights") or {}).items()},
            static_token_weights={
                str(key): float(value) for key, value in (sampling_cfg.get("static_token_weights") or {}).items()
            },
        )
    elif ctx.distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True, seed=int(training_cfg.get("seed", 42)))
    else:
        train_sampler = None
    evaluation_cfg = config.get("evaluation") or {}
    source_stratified = bool(evaluation_cfg.get("source_stratified", False))
    validation_sources = [
        str(source).lower()
        for source in evaluation_cfg.get("sources", sorted(val_dataset.source_indices))
        if str(source).lower() in val_dataset.source_indices
    ]
    legacy_val_batches = int(training_cfg.get("val_max_batches", 100))
    balanced_batches = int(evaluation_cfg.get("balanced_max_batches", legacy_val_batches))
    val_view_dataset: Any = val_dataset
    if source_stratified and validation_sources:
        requested_samples = (
            balanced_batches * batch_size * max(ctx.world_size, 1)
            if balanced_batches > 0
            else 0
        )
        val_view_dataset = Subset(
            val_dataset,
            balanced_source_indices(
                val_dataset,
                sources=validation_sources,
                total_samples=requested_samples,
                seed=int(evaluation_cfg.get("seed", training_cfg.get("seed", 42))),
                shuffle=bool(evaluation_cfg.get("shuffle_within_source", True)),
            ),
        )
    val_sampler = (
        DistributedSampler(val_view_dataset, shuffle=False, drop_last=False)
        if ctx.distributed
        else None
    )
    train_common = {
        "num_workers": workers,
        "pin_memory": ctx.device.type == "cuda",
        "persistent_workers": workers > 0,
        "collate_fn": cad_vla_collate,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=True,
        **train_common,
    )
    eval_workers = max(0, int(evaluation_cfg.get("num_workers", min(workers, 2))))
    eval_common = {
        "num_workers": eval_workers,
        "pin_memory": ctx.device.type == "cuda",
        "persistent_workers": False,
        "collate_fn": cad_vla_collate,
    }
    val_loader = DataLoader(
        val_view_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        shuffle=False,
        drop_last=False,
        **eval_common,
    )
    validation_views = {
        "overall": ValidationView(
            loader=val_loader,
            sampler=val_sampler,
            metric_prefix="val",
            max_batches=balanced_batches,
            rows=len(val_view_dataset),
        )
    }
    if source_stratified:
        per_source_batches = int(
            evaluation_cfg.get("max_batches_per_source", legacy_val_batches)
        )
        for source in validation_sources:
            source_dataset = Subset(val_dataset, val_dataset.source_indices[source])
            source_sampler = (
                DistributedSampler(source_dataset, shuffle=False, drop_last=False)
                if ctx.distributed
                else None
            )
            source_loader = DataLoader(
                source_dataset,
                batch_size=batch_size,
                sampler=source_sampler,
                shuffle=False,
                drop_last=False,
                **eval_common,
            )
            validation_views[source] = ValidationView(
                loader=source_loader,
                sampler=source_sampler,
                metric_prefix=f"val/{source}",
                max_batches=per_source_batches,
                rows=len(source_dataset),
            )
    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        train_sampler,
        val_sampler,
        validation_views,
    )


def reduce_sums(payload: dict[str, float], device: torch.device) -> dict[str, float]:
    if not dist.is_available() or not dist.is_initialized() or not payload:
        return payload
    keys = sorted(payload)
    tensor = torch.tensor([float(payload[key]) for key in keys], dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return {key: float(value) for key, value in zip(keys, tensor.cpu().tolist(), strict=True)}


def metric_sums(metrics: dict[str, torch.Tensor]) -> dict[str, float]:
    static_tokens = float(metrics["tokens_static"].item())
    pointer_tokens = float(metrics["tokens_pointer"].item())
    geometry_tokens = float(metrics["tokens_geometry"].item())
    scalar_tokens = float(metrics.get("scalar_residual_tokens", torch.tensor(0.0)).item())
    flow_values = float(metrics.get("flow_values", torch.tensor(0.0)).item())
    effect_values = float(metrics.get("effect_values", torch.tensor(0.0)).item())
    value_tokens = float(metrics.get("candidate_value_tokens", torch.tensor(0.0)).item())
    multi_positive_samples = float(metrics.get("multi_positive_samples", torch.tensor(0.0)).item())
    preference_samples = float(metrics.get("preference_samples", torch.tensor(0.0)).item())
    out = {
        "batches": 1.0,
        "loss_total_sum": float(metrics["loss_total"].item()),
        "loss_static_weighted": float(metrics["loss_static"].item()) * static_tokens,
        "loss_pointer_weighted": float(metrics["loss_pointer"].item()) * pointer_tokens,
        "loss_pointer_hard_negative_weighted": float(metrics["loss_pointer_hard_negative"].item()) * pointer_tokens,
        "loss_geometry_weighted": float(metrics["loss_geometry"].item()) * geometry_tokens,
        "loss_scalar_residual_weighted": float(metrics.get("loss_scalar_residual", torch.tensor(0.0)).item()) * scalar_tokens,
        "loss_structured_flow_weighted": float(metrics.get("loss_structured_flow", torch.tensor(0.0)).item()) * flow_values,
        "loss_effect_weighted": float(metrics.get("loss_effect", torch.tensor(0.0)).item()) * effect_values,
        "loss_candidate_value_weighted": float(metrics.get("loss_candidate_value", torch.tensor(0.0)).item()) * value_tokens,
        "correct_static": float(metrics["correct_static"].item()),
        "correct_pointer": float(metrics["correct_pointer"].item()),
        "correct_geometry": float(metrics["correct_geometry"].item()),
        "tokens_static": static_tokens,
        "tokens_pointer": pointer_tokens,
        "tokens_geometry": geometry_tokens,
        "scalar_residual_tokens": scalar_tokens,
        "flow_values": flow_values,
        "effect_values": effect_values,
        "candidate_value_tokens": value_tokens,
        "multi_positive_samples": multi_positive_samples,
        "multi_positive_paths": float(metrics.get("multi_positive_paths", torch.tensor(0.0)).item()),
        "preference_samples": preference_samples,
        "preference_candidates": float(metrics.get("preference_candidates", torch.tensor(0.0)).item()),
        "preference_pairs": float(metrics.get("preference_pairs", torch.tensor(0.0)).item()),
        "preference_top1_correct": float(metrics.get("preference_top1_correct", torch.tensor(0.0)).item()),
        "loss_multi_positive_weighted": float(metrics.get("loss_multi_positive", torch.tensor(0.0)).item()) * multi_positive_samples,
        "loss_preference_weighted": float(metrics.get("loss_preference", torch.tensor(0.0)).item()) * preference_samples,
        "scalar_coarse_abs_sum": float(metrics.get("scalar_coarse_abs_sum", torch.tensor(0.0)).item()),
        "scalar_refined_abs_sum": float(metrics.get("scalar_refined_abs_sum", torch.tensor(0.0)).item()),
        "memory_norm_sum": float(metrics["memory_norm"].item()),
    }
    for key, value in metrics.items():
        if key.startswith((
            "pointer_",
            "geometry_group_",
            "static_action_",
            "static_operation_",
            "static_structure_count_",
            "operation_class_",
            "flow_",
        )):
            out[key] = float(value.item())
    return out


def add_source_sample_sums(sums: dict[str, float], batch: dict[str, Any]) -> None:
    for source in batch.get("dataset") or []:
        key = f"source_samples/{str(source).lower()}"
        sums[key] = sums.get(key, 0.0) + 1.0
        sums["source_samples/total"] = sums.get("source_samples/total", 0.0) + 1.0


def add_action_class_sums(
    sums: dict[str, float],
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    vocab: CADVLAVocabulary,
) -> None:
    """Collect per-action validation counts with only three device syncs."""

    action_ids = [
        token_id for token, token_id in vocab.static_to_id.items()
        if token.startswith("<ACTION:")
    ]
    if not action_ids:
        return
    targets = batch["target_value"].long()
    static_positions = batch["action_mask"].bool() & batch["target_kind"].eq(int(TokenKind.STATIC))
    action_lookup = torch.zeros(
        len(vocab.static_to_id),
        dtype=torch.bool,
        device=targets.device,
    )
    action_lookup[torch.tensor(action_ids, dtype=torch.long, device=targets.device)] = True
    action_positions = static_positions & action_lookup[targets.clamp(0, len(vocab.static_to_id) - 1)]
    if not action_positions.any():
        return
    selected_targets = targets[action_positions]
    selected_predictions = outputs["static_logits"].argmax(dim=-1)[action_positions]
    size = len(vocab.static_to_id)
    token_counts = torch.bincount(selected_targets, minlength=size).cpu().tolist()
    correct_counts = torch.bincount(
        selected_targets[selected_targets.eq(selected_predictions)],
        minlength=size,
    ).cpu().tolist()
    predicted_counts = torch.bincount(selected_predictions, minlength=size).cpu().tolist()
    for token_id in action_ids:
        sums[f"action_class_{token_id}_tokens"] = sums.get(
            f"action_class_{token_id}_tokens", 0.0
        ) + float(token_counts[token_id])
        sums[f"action_class_{token_id}_correct"] = sums.get(
            f"action_class_{token_id}_correct", 0.0
        ) + float(correct_counts[token_id])
        sums[f"action_class_{token_id}_predicted"] = sums.get(
            f"action_class_{token_id}_predicted", 0.0
        ) + float(predicted_counts[token_id])


def finalize_metrics(
    sums: dict[str, float],
    prefix: str,
    vocab: CADVLAVocabulary | None = None,
) -> dict[str, float]:
    batches = max(sums.get("batches", 0.0), 1.0)
    static = max(sums.get("tokens_static", 0.0), 1.0)
    pointer = max(sums.get("tokens_pointer", 0.0), 1.0)
    geometry = max(sums.get("tokens_geometry", 0.0), 1.0)
    scalar = max(sums.get("scalar_residual_tokens", 0.0), 1.0)
    flow = max(sums.get("flow_values", 0.0), 1.0)
    effect = max(sums.get("effect_values", 0.0), 1.0)
    candidate_value = max(sums.get("candidate_value_tokens", 0.0), 1.0)
    multi_positive = max(sums.get("multi_positive_samples", 0.0), 1.0)
    preference = max(sums.get("preference_samples", 0.0), 1.0)
    metrics = {
        f"{prefix}/loss_total": sums.get("loss_total_sum", 0.0) / batches,
        f"{prefix}/loss_static": sums.get("loss_static_weighted", 0.0) / static,
        f"{prefix}/loss_pointer": sums.get("loss_pointer_weighted", 0.0) / pointer,
        f"{prefix}/loss_pointer_hard_negative": sums.get("loss_pointer_hard_negative_weighted", 0.0) / pointer,
        f"{prefix}/loss_geometry": sums.get("loss_geometry_weighted", 0.0) / geometry,
        f"{prefix}/loss_scalar_residual": sums.get("loss_scalar_residual_weighted", 0.0) / scalar,
        f"{prefix}/loss_structured_flow": sums.get("loss_structured_flow_weighted", 0.0) / flow,
        f"{prefix}/loss_effect": sums.get("loss_effect_weighted", 0.0) / effect,
        f"{prefix}/loss_candidate_value": sums.get("loss_candidate_value_weighted", 0.0) / candidate_value,
        f"{prefix}/scalar_coarse_mae": sums.get("scalar_coarse_abs_sum", 0.0) / scalar,
        f"{prefix}/scalar_refined_mae": sums.get("scalar_refined_abs_sum", 0.0) / scalar,
        f"{prefix}/scalar_residual_tokens": sums.get("scalar_residual_tokens", 0.0),
        f"{prefix}/flow_values": sums.get("flow_values", 0.0),
        f"{prefix}/effect_values": sums.get("effect_values", 0.0),
        f"{prefix}/candidate_value_tokens": sums.get("candidate_value_tokens", 0.0),
        f"{prefix}/loss_multi_positive": sums.get("loss_multi_positive_weighted", 0.0) / multi_positive,
        f"{prefix}/multi_positive_samples": sums.get("multi_positive_samples", 0.0),
        f"{prefix}/multi_positive_paths_per_sample": sums.get("multi_positive_paths", 0.0) / multi_positive,
        f"{prefix}/loss_preference": sums.get("loss_preference_weighted", 0.0) / preference,
        f"{prefix}/preference_samples": sums.get("preference_samples", 0.0),
        f"{prefix}/preference_candidates_per_sample": sums.get("preference_candidates", 0.0) / preference,
        f"{prefix}/preference_top1": sums.get("preference_top1_correct", 0.0) / preference,
        f"{prefix}/acc_static": sums.get("correct_static", 0.0) / static,
        f"{prefix}/acc_pointer": sums.get("correct_pointer", 0.0) / pointer,
        f"{prefix}/acc_geometry": sums.get("correct_geometry", 0.0) / geometry,
        f"{prefix}/tokens_static": sums.get("tokens_static", 0.0),
        f"{prefix}/tokens_pointer": sums.get("tokens_pointer", 0.0),
        f"{prefix}/tokens_geometry": sums.get("tokens_geometry", 0.0),
        f"{prefix}/memory_norm": sums.get("memory_norm_sum", 0.0) / batches,
        f"{prefix}/pointer_top3": sums.get("pointer_top3_correct", 0.0) / pointer,
        f"{prefix}/pointer_mrr": sums.get("pointer_mrr_sum", 0.0) / pointer,
        f"{prefix}/pointer_candidate_mean": sums.get("pointer_candidate_sum", 0.0) / pointer,
        f"{prefix}/pointer_first_candidate_baseline": sums.get("pointer_first_correct", 0.0) / pointer,
        f"{prefix}/pointer_last_candidate_baseline": sums.get("pointer_last_correct", 0.0) / pointer,
        f"{prefix}/pointer_candidate_share_1": sums.get("pointer_candidates_1", 0.0) / pointer,
        f"{prefix}/pointer_candidate_share_2": sums.get("pointer_candidates_2", 0.0) / pointer,
        f"{prefix}/pointer_candidate_share_3_4": sums.get("pointer_candidates_3_4", 0.0) / pointer,
        f"{prefix}/pointer_candidate_share_5_8": sums.get("pointer_candidates_5_8", 0.0) / pointer,
        f"{prefix}/pointer_candidate_share_9_plus": sums.get("pointer_candidates_9_plus", 0.0) / pointer,
    }
    if vocab is not None:
        action_tokens = sums.get("static_action_tokens", 0.0)
        operation_tokens = sums.get("static_operation_tokens", 0.0)
        metrics[f"{prefix}/action_token_accuracy"] = sums.get("static_action_correct", 0.0) / max(action_tokens, 1.0)
        metrics[f"{prefix}/action_tokens"] = action_tokens
        metrics[f"{prefix}/operation_accuracy"] = sums.get("static_operation_correct", 0.0) / max(operation_tokens, 1.0)
        metrics[f"{prefix}/operation_tokens"] = operation_tokens
        structure_count_tokens = sums.get("static_structure_count_tokens", 0.0)
        metrics[f"{prefix}/structure_count_accuracy"] = (
            sums.get("static_structure_count_correct", 0.0) / max(structure_count_tokens, 1.0)
        )
        metrics[f"{prefix}/structure_count_tokens"] = structure_count_tokens
        if any(key.startswith("action_class_") for key in sums):
            action_recalls = []
            for token, token_id in sorted(vocab.static_to_id.items(), key=lambda item: item[1]):
                if not token.startswith("<ACTION:"):
                    continue
                count = sums.get(f"action_class_{token_id}_tokens", 0.0)
                recall = sums.get(f"action_class_{token_id}_correct", 0.0) / max(count, 1.0)
                predicted_share = sums.get(f"action_class_{token_id}_predicted", 0.0) / max(
                    action_tokens, 1.0
                )
                metrics[f"{prefix}/action/{token}/tokens"] = count
                metrics[f"{prefix}/action/{token}/recall"] = recall
                metrics[f"{prefix}/action/{token}/predicted_share"] = predicted_share
                if count > 0.0:
                    action_recalls.append(recall)
            metrics[f"{prefix}/action_macro_recall"] = sum(action_recalls) / max(
                len(action_recalls), 1
            )
        operation_recalls = []
        for token, token_id in sorted(vocab.static_to_id.items(), key=lambda item: item[1]):
            if not token.startswith("<ENUM:OPERATION="):
                continue
            count = sums.get(f"operation_class_{token_id}_tokens", 0.0)
            recall = sums.get(f"operation_class_{token_id}_correct", 0.0) / max(count, 1.0)
            predicted_share = sums.get(f"operation_class_{token_id}_predicted", 0.0) / max(operation_tokens, 1.0)
            metrics[f"{prefix}/operation/{token}/tokens"] = count
            metrics[f"{prefix}/operation/{token}/recall"] = recall
            metrics[f"{prefix}/operation/{token}/predicted_share"] = predicted_share
            if count > 0.0:
                operation_recalls.append(recall)
        metrics[f"{prefix}/operation_macro_recall"] = sum(operation_recalls) / max(len(operation_recalls), 1)
        for role_id, role in enumerate(vocab.id_to_pointer_role):
            count = sums.get(f"pointer_role_{role_id}_tokens", 0.0)
            denominator = max(count, 1.0)
            metrics[f"{prefix}/pointer_role/{role}/tokens"] = count
            metrics[f"{prefix}/pointer_role/{role}/accuracy"] = sums.get(f"pointer_role_{role_id}_correct", 0.0) / denominator
            metrics[f"{prefix}/pointer_role/{role}/mrr"] = sums.get(f"pointer_role_{role_id}_mrr_sum", 0.0) / denominator
            metrics[f"{prefix}/pointer_role/{role}/candidate_mean"] = sums.get(f"pointer_role_{role_id}_candidate_sum", 0.0) / denominator
        for group_id, group in enumerate(vocab.id_to_geometry_group):
            count = sums.get(f"geometry_group_{group_id}_tokens", 0.0)
            denominator = max(count, 1.0)
            decoded_count = sums.get(f"geometry_group_{group_id}_decoded_count", 0.0)
            metrics[f"{prefix}/geometry_group/{group}/tokens"] = count
            metrics[f"{prefix}/geometry_group/{group}/accuracy"] = sums.get(f"geometry_group_{group_id}_correct", 0.0) / denominator
            metrics[f"{prefix}/geometry_group/{group}/code_mae"] = sums.get(f"geometry_group_{group_id}_code_abs_sum", 0.0) / denominator
            metrics[f"{prefix}/geometry_group/{group}/decoded_mae"] = (
                sums.get(f"geometry_group_{group_id}_decoded_abs_sum", 0.0) / max(decoded_count, 1.0)
            )
            metrics[f"{prefix}/geometry_group/{group}/decoded_tokens"] = decoded_count
    if sums.get("generation_samples", 0.0) > 0.0:
        metrics.update(finalize_generation_metrics(sums, prefix, vocab))
    source_total = max(sums.get("source_samples/total", 0.0), 1.0)
    for key, value in sums.items():
        if not key.startswith("source_samples/") or key == "source_samples/total":
            continue
        source = key.split("/", 1)[1]
        metrics[f"{prefix}/source/{source}/samples"] = value
        metrics[f"{prefix}/source/{source}/share"] = value / source_total
    return metrics


def add_set_valued_objectives(
    model: nn.Module,
    batch: dict[str, Any],
    outputs: dict[str, torch.Tensor],
    total: torch.Tensor,
    metrics: dict[str, torch.Tensor],
    loss_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    multi_weight = float(loss_cfg.get("multi_positive", 0.0))
    preference_weight = float(loss_cfg.get("executor_preference", 0.0))
    zero = total * 0.0
    multi_loss = zero
    preference_loss = zero
    if multi_weight > 0.0:
        multi_loss, multi_metrics = multi_positive_marginal_loss(
            model,
            batch,
            outputs,
            static_weight=float(loss_cfg.get("static", 1.0)),
            pointer_weight=float(loss_cfg.get("pointer", 1.0)),
            geometry_weight=float(loss_cfg.get("geometry", 1.0)),
            normalize_by_positive_count=bool(loss_cfg.get("normalize_multi_positive_by_count", True)),
        )
        metrics.update(multi_metrics)
    if preference_weight > 0.0:
        preference_loss, preference_metrics = executor_preference_loss(
            model,
            batch,
            temperature=float(loss_cfg.get("preference_temperature", 0.5)),
            pairwise_margin=float(loss_cfg.get("preference_margin", 0.2)),
        )
        metrics.update(preference_metrics)
    metrics.setdefault("multi_positive_samples", zero.detach())
    metrics.setdefault("multi_positive_paths", zero.detach())
    metrics.setdefault("preference_samples", zero.detach())
    metrics.setdefault("preference_candidates", zero.detach())
    metrics.setdefault("preference_pairs", zero.detach())
    metrics.setdefault("preference_top1_correct", zero.detach())
    metrics["loss_multi_positive"] = multi_loss.detach()
    metrics["loss_preference"] = preference_loss.detach()
    total = total + multi_weight * multi_loss + preference_weight * preference_loss
    metrics["loss_total"] = total.detach()
    return total, metrics


def generation_eval_due(generation_cfg: dict[str, Any] | None, global_step: int) -> bool:
    """Return whether free-running generation should run at this validation step."""

    cfg = generation_cfg or {}
    if not bool(cfg.get("enabled", False)):
        return False
    if global_step < 0:
        return True
    start_step = max(0, int(cfg.get("start_step", 0)))
    if global_step < start_step:
        return False
    every_steps = max(0, int(cfg.get("every_steps", 0)))
    return every_steps <= 0 or global_step % every_steps == 0


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    loss_cfg: dict[str, Any],
    max_batches: int,
    vocab: CADVLAVocabulary,
    generation_cfg: dict[str, Any] | None = None,
    precision: str = "fp32",
    run_dir: Path | None = None,
    rank: int = 0,
    world_size: int = 1,
    global_step: int = -1,
    epoch: int = -1,
    check_outputs_every: int = 0,
    metric_prefix: str = "val",
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    generation_cfg = generation_cfg or {}
    generation_enabled = generation_eval_due(generation_cfg, global_step)
    generation_batches = int(generation_cfg.get("max_batches", 1))
    precision = str(precision).lower()
    autocast_enabled = (
        (device.type == "cuda" and precision in {"bf16", "fp16"})
        or (device.type == "cpu" and precision == "bf16")
    )
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    for index, raw_batch in enumerate(loader):
        if max_batches > 0 and index >= max_batches:
            break
        batch = move_to_device(raw_batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_enabled,
        ):
            outputs = model(batch)
            total, metrics = compute_cad_vla_loss(
                outputs,
                batch,
                static_weight=float(loss_cfg.get("static", 1.0)),
                pointer_weight=float(loss_cfg.get("pointer", 1.0)),
                geometry_weight=float(loss_cfg.get("geometry", 1.0)),
                pointer_hard_negative_weight=float(loss_cfg.get("pointer_hard_negative", 0.0)),
                pointer_hard_negative_margin=float(loss_cfg.get("pointer_hard_negative_margin", 0.2)),
                scalar_residual_weight=float(loss_cfg.get("scalar_residual", 0.0)),
                structured_flow_weight=float(loss_cfg.get("structured_flow", 0.0)),
                effect_weight=float(loss_cfg.get("effect", 0.0)),
                candidate_value_weight=float(loss_cfg.get("candidate_value", 0.0)),
                vocab=vocab,
            )
            total, metrics = add_set_valued_objectives(model, batch, outputs, total, metrics, loss_cfg)
        guard_cad_vla_forward_numerics(
            outputs=outputs,
            metrics=metrics,
            total=total,
            batch=batch,
            device=device,
            run_dir=run_dir,
            rank=rank,
            world_size=world_size,
            global_step=global_step,
            epoch=epoch,
            micro_step_in_accumulation=index + 1,
            grad_accum_steps=1,
            phase="validation",
            check_outputs=(check_outputs_every > 0 and (index + 1) % check_outputs_every == 0),
        )
        for key, value in metric_sums(metrics).items():
            sums[key] = sums.get(key, 0.0) + value
        add_action_class_sums(sums, outputs, batch, vocab)
        add_source_sample_sums(sums, batch)
        if generation_enabled and index < generation_batches:
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_enabled,
            ):
                generated = generate_action_sequences(
                    model,
                    batch,
                    vocab,
                    max_tokens=int(generation_cfg.get("max_tokens", batch["input_kind"].shape[1] + 1)),
                    strategy=str(generation_cfg.get("strategy", "greedy")),
                    temperature=float(generation_cfg.get("temperature", 1.0)),
                    top_k=int(generation_cfg.get("top_k", 0)),
                    use_static_successors=bool(generation_cfg.get("use_static_successors", True)),
                    prevent_pointer_repeats=bool(
                        generation_cfg.get("prevent_pointer_repeats", True)
                    ),
                    enforce_structure_counts=bool(
                        generation_cfg.get("enforce_structure_counts", True)
                    ),
                )
            references = reference_sequences_from_batch(batch, vocab)
            for key, value in generation_metric_sums(generated, references, vocab).items():
                sums[key] = sums.get(key, 0.0) + value
    sums = reduce_sums(sums, device)
    model.train()
    return finalize_metrics(sums, metric_prefix, vocab)


def evaluate_validation_suite(
    model: nn.Module,
    views: dict[str, ValidationView],
    device: torch.device,
    *,
    loss_cfg: dict[str, Any],
    vocab: CADVLAVocabulary,
    generation_cfg: dict[str, Any] | None,
    precision: str,
    run_dir: Path | None,
    rank: int,
    world_size: int,
    global_step: int,
    epoch: int,
    check_outputs_every: int,
) -> dict[str, float]:
    """Evaluate a balanced overall view plus explicit per-source views."""

    combined: dict[str, float] = {}
    base_generation_cfg = dict(generation_cfg or {})
    generation_per_source = bool(base_generation_cfg.get("per_source", False))
    for name, view in views.items():
        if hasattr(view.sampler, "set_epoch"):
            view.sampler.set_epoch(max(global_step, 0))
        view_generation_cfg = base_generation_cfg
        if name != "overall" and not generation_per_source:
            view_generation_cfg = {**base_generation_cfg, "enabled": False}
        combined.update(
            evaluate(
                model,
                view.loader,
                device,
                loss_cfg=loss_cfg,
                max_batches=view.max_batches,
                vocab=vocab,
                generation_cfg=view_generation_cfg,
                precision=precision,
                run_dir=run_dir,
                rank=rank,
                world_size=world_size,
                global_step=global_step,
                epoch=epoch,
                check_outputs_every=check_outputs_every,
                metric_prefix=view.metric_prefix,
            )
        )
    return combined


def state_dict_for_save(model: nn.Module, ctx: DistributedContext) -> dict[str, torch.Tensor] | None:
    if is_fsdp(model):
        assert FSDP is not None and FullStateDictConfig is not None and StateDictType is not None
        config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, config):
            state = model.state_dict()
        return state if ctx.is_main else None
    return underlying_model(model).state_dict()


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    ctx: DistributedContext,
    config: dict[str, Any],
    vocab_path: Path,
    step: int,
    save_optimizer: bool,
) -> None:
    model_state = state_dict_for_save(model, ctx)
    optimizer_state: Any = None
    if save_optimizer:
        if is_fsdp(model):
            assert FSDP is not None
            try:
                optimizer_state = FSDP.full_optim_state_dict(model, optimizer, rank0_only=True)
            except Exception:
                optimizer_state = None
        elif ctx.is_main:
            optimizer_state = optimizer.state_dict()
    if ctx.is_main:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "cad_vla.checkpoint.v1",
            "global_step": int(step),
            "model": model_state,
            "optimizer": optimizer_state,
            # Scheduler state is small and must survive even when the very large
            # 4B Adam state is intentionally omitted.
            "scheduler": scheduler.state_dict(),
            "config": config,
            "vocab_path": vocab_path.as_posix(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)
    if ctx.distributed:
        dist.barrier()


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    ctx: DistributedContext,
    restore_optimizer: bool,
) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if is_fsdp(model):
        assert FSDP is not None and FullStateDictConfig is not None and StateDictType is not None
        config = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, config):
            model.load_state_dict(payload["model"], strict=True)
    else:
        underlying_model(model).load_state_dict(payload["model"], strict=True)
    if restore_optimizer and payload.get("optimizer") is not None:
        if is_fsdp(model):
            assert FSDP is not None
            sharded = FSDP.scatter_full_optim_state_dict(payload["optimizer"], model, optim=optimizer)
            optimizer.load_state_dict(sharded)
        else:
            optimizer.load_state_dict(payload["optimizer"])
    if payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    rng = payload.get("rng") or {}
    if rng.get("python") is not None:
        random.setstate(rng["python"])
    if rng.get("numpy") is not None:
        np.random.set_state(rng["numpy"])
    if rng.get("torch") is not None:
        torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])
    return int(payload.get("global_step", 0))


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def publish_latest(checkpoint: Path, latest: Path) -> None:
    """Atomically publish a completed checkpoint as the resume target."""

    latest.parent.mkdir(parents=True, exist_ok=True)
    temporary = latest.with_suffix(latest.suffix + ".tmp")
    try:
        if temporary.exists():
            temporary.unlink()
        os.link(checkpoint, temporary)
        os.replace(temporary, latest)
    except OSError:
        import shutil

        shutil.copy2(checkpoint, temporary)
        os.replace(temporary, latest)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    ctx = setup_distributed(args.device)
    try:
        training_cfg = config["training"]
        set_seed(int(training_cfg.get("seed", 42)), ctx.rank)
        max_steps = int(args.max_train_steps or training_cfg.get("max_train_steps", 100000))
        run_dir = (args.run_dir or resolve_path(config["paths"]["run_dir"], config_path)).resolve()
        vocab_path = resolve_path(config["paths"]["vocab"], config_path)
        vocab = CADVLAVocabulary.load(vocab_path)
        (
            train_dataset,
            val_dataset,
            train_loader,
            val_loader,
            train_sampler,
            val_sampler,
            validation_views,
        ) = build_loaders(
            config,
            config_path,
            vocab,
            ctx,
            batch_size_override=args.batch_size,
            workers_override=args.num_workers,
        )
        model = build_cad_vla_model(config["model"], vocab)
        static_embedding_std = float(model.static_embedding.weight.detach().float().std().item())
        raw_params = sum(parameter.numel() for parameter in model.parameters())
        trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        backbone_info_fn = getattr(model, "backbone_info", None)
        backbone_info = backbone_info_fn() if callable(backbone_info_fn) else {"type": "custom"}
        distributed_cfg = config.get("distributed") or {}
        model = wrap_distributed(model, ctx, distributed_cfg)
        optimizer = build_optimizer(model, config.get("optimizer") or {})
        scheduler = build_scheduler(optimizer, config.get("scheduler") or {}, max_steps)
        start_step = 0
        if args.resume:
            start_step = load_checkpoint(
                args.resume.resolve(),
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                ctx=ctx,
                restore_optimizer=bool(training_cfg.get("resume_optimizer", True)),
            )
            if bool(training_cfg.get("reset_step_on_resume", False)):
                start_step = 0

        if ctx.is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            summary = {
                "event": "startup",
                "config": config_path.as_posix(),
                "config_hash": config_hash(config),
                "run_dir": run_dir.as_posix(),
                "world_size": ctx.world_size,
                "device": str(ctx.device),
                "parameters": raw_params,
                "parameters_b": raw_params / 1.0e9,
                "trainable_parameters": trainable_params,
                "trainable_parameters_m": trainable_params / 1.0e6,
                "backbone": backbone_info,
                "train_rows": len(train_dataset),
                "train_skipped": train_dataset.skipped_rows,
                "train_skipped_reasons": train_dataset.skipped_reasons,
                "train_pointer_rows": train_dataset.pointer_rows,
                "train_pointer_tokens": train_dataset.pointer_tokens,
                "train_geometry_tokenizers": train_dataset.geometry_tokenizer_modes,
                "train_source_counts": train_dataset.source_counts,
                "train_quality_examples": train_dataset.quality_examples,
                "train_quarantined_episodes": train_dataset.quarantined_episodes,
                "val_rows": len(val_dataset),
                "val_skipped": val_dataset.skipped_rows,
                "val_skipped_reasons": val_dataset.skipped_reasons,
                "val_quality_examples": val_dataset.quality_examples,
                "val_quarantined_episodes": val_dataset.quarantined_episodes,
                "val_source_counts": val_dataset.source_counts,
                "validation_views": {
                    name: {"rows": view.rows, "max_batches": view.max_batches}
                    for name, view in validation_views.items()
                },
                "static_vocab": len(vocab.static_to_id),
                "pointer_roles": len(vocab.pointer_role_to_id),
                "geometry_groups": len(vocab.geometry_group_to_id),
                "entity_types": len(vocab.entity_type_to_id),
                "static_embedding_std": static_embedding_std,
                "entity_shuffle_enabled": train_dataset.shuffle_entities,
                "optimizer_groups": {
                    str(group.get("name", index)): {
                        "lr": float(group["lr"]),
                        "weight_decay": float(group["weight_decay"]),
                        "parameters": sum(parameter.numel() for parameter in group["params"]),
                    }
                    for index, group in enumerate(optimizer.param_groups)
                },
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            append_jsonl(run_dir / "metrics.jsonl", summary)
        if args.dry_run:
            if ctx.distributed:
                dist.barrier()
            return

        precision = str(training_cfg.get("precision", "bf16")).lower()
        autocast_enabled = ctx.device.type == "cuda" and precision in {"bf16", "fp16"}
        autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        grad_accum = max(1, int(training_cfg.get("grad_accum_steps", 1)))
        max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))
        log_every = max(1, int(training_cfg.get("log_every_steps", 10)))
        eval_every = max(0, int(training_cfg.get("eval_every_steps", 1000)))
        save_every = max(0, int(training_cfg.get("save_every_steps", 1000)))
        check_state_every = max(0, int(training_cfg.get("check_optimizer_state_every_steps", 0)))
        output_check_every = max(0, int(training_cfg.get("check_outputs_every_steps", 0)))
        group_grad_every = max(
            0,
            int(training_cfg.get("group_grad_norm_every_steps", 0)),
        )
        save_optimizer = bool(training_cfg.get("save_optimizer", False))
        loss_cfg = config.get("loss") or {}
        optimizer.zero_grad(set_to_none=True)
        model.train()
        if bool(training_cfg.get("eval_at_start", False)) and start_step == 0:
            initial_metrics = evaluate_validation_suite(
                model,
                validation_views,
                ctx.device,
                loss_cfg=loss_cfg,
                vocab=vocab,
                generation_cfg=config.get("generation_eval") or {},
                precision=precision,
                run_dir=run_dir,
                rank=ctx.rank,
                world_size=ctx.world_size,
                global_step=0,
                epoch=0,
                check_outputs_every=output_check_every,
            )
            initial_metrics.update(
                {"global_step": 0, "event": "validation", "phase": "initial", "time": time.time()}
            )
            if ctx.is_main:
                append_jsonl(run_dir / "metrics.jsonl", initial_metrics)
                print(json.dumps(initial_metrics, ensure_ascii=False))
        progress = tqdm(
            total=max_steps,
            initial=start_step,
            disable=not ctx.is_main,
            dynamic_ncols=True,
            desc="cad_vla_unified",
        )
        step = start_step
        epoch = 0
        window: dict[str, float] = {}
        micro_in_window = 0
        train_iter = iter(train_loader)
        while step < max_steps:
            try:
                raw_batch = next(train_iter)
            except StopIteration:
                epoch += 1
                if hasattr(train_sampler, "set_epoch"):
                    train_sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                raw_batch = next(train_iter)
            batch = move_to_device(raw_batch, ctx.device)
            sync_context = nullcontext()
            if ctx.distributed and hasattr(model, "no_sync") and ((micro_in_window + 1) % grad_accum != 0):
                sync_context = model.no_sync()
            with sync_context:
                micro_step = (micro_in_window % grad_accum) + 1
                with torch.autocast(
                    device_type=ctx.device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_enabled,
                ):
                    outputs = model(batch)
                    total, metrics = compute_cad_vla_loss(
                        outputs,
                        batch,
                        static_weight=float(loss_cfg.get("static", 1.0)),
                        pointer_weight=float(loss_cfg.get("pointer", 1.0)),
                        geometry_weight=float(loss_cfg.get("geometry", 1.0)),
                        pointer_hard_negative_weight=float(loss_cfg.get("pointer_hard_negative", 0.0)),
                        pointer_hard_negative_margin=float(loss_cfg.get("pointer_hard_negative_margin", 0.2)),
                        scalar_residual_weight=float(loss_cfg.get("scalar_residual", 0.0)),
                        structured_flow_weight=float(loss_cfg.get("structured_flow", 0.0)),
                        effect_weight=float(loss_cfg.get("effect", 0.0)),
                        candidate_value_weight=float(loss_cfg.get("candidate_value", 0.0)),
                        vocab=vocab,
                    )
                    total, metrics = add_set_valued_objectives(model, batch, outputs, total, metrics, loss_cfg)
                periodic_output_check = (
                    output_check_every > 0
                    and step % output_check_every == 0
                    and micro_step == 1
                )
                guard_cad_vla_forward_numerics(
                    outputs=outputs,
                    metrics=metrics,
                    total=total,
                    batch=batch,
                    device=ctx.device,
                    run_dir=run_dir,
                    rank=ctx.rank,
                    world_size=ctx.world_size,
                    global_step=step,
                    epoch=epoch,
                    micro_step_in_accumulation=micro_step,
                    grad_accum_steps=grad_accum,
                    phase="train",
                    check_outputs=periodic_output_check,
                )
                scaled = total / grad_accum
                scaled.backward()

            for key, value in metric_sums(metrics).items():
                window[key] = window.get(key, 0.0) + value
            add_source_sample_sums(window, batch)
            micro_in_window += 1
            if micro_in_window % grad_accum != 0:
                continue

            step += 1
            numerical = safe_optimizer_step(
                model=model,
                optimizer=optimizer,
                max_grad_norm=max_grad_norm,
                device=ctx.device,
                is_fsdp=is_fsdp(model),
                context={
                    "global_step": step,
                    "rank": ctx.rank,
                    "epoch": epoch,
                    "run_dir": run_dir.as_posix(),
                },
                run_dir=run_dir,
                check_optimizer_state=(check_state_every > 0 and step % check_state_every == 0),
                report_group_grad_norms=(group_grad_every > 0 and step % group_grad_every == 0),
            )
            scheduler.step()
            progress.update(1)

            if step % log_every == 0:
                reduced = reduce_sums(window, ctx.device)
                train_metrics = finalize_metrics(reduced, "train", vocab)
                train_metrics.update({
                    "train/grad_norm": numerical["grad_norm"],
                    "train/grad_clip_coefficient": numerical["grad_clip_coefficient"],
                    "train/grad_was_clipped": numerical["grad_was_clipped"],
                    "train/lr": float(optimizer.param_groups[0]["lr"]),
                    "global_step": step,
                    "epoch": epoch,
                    "event": "train",
                    "time": time.time(),
                })
                for key, value in numerical.items():
                    if key.startswith("grad_group_norm/"):
                        group = key.split("/", 1)[1].replace(":", "/")
                        train_metrics[f"train/grad_group_norm/{group}"] = value
                for index, group in enumerate(optimizer.param_groups):
                    name = str(group.get("name", index)).replace(":", "/")
                    train_metrics[f"train/lr/{name}"] = float(group["lr"])
                if ctx.is_main:
                    append_jsonl(run_dir / "metrics.jsonl", train_metrics)
                    progress.set_postfix({
                        "loss": f"{train_metrics['train/loss_total']:.4f}",
                        "static": f"{train_metrics['train/loss_static']:.4f}",
                        "ptr": f"{train_metrics['train/loss_pointer']:.4f}",
                        "geom": f"{train_metrics['train/loss_geometry']:.4f}",
                        "g": f"{train_metrics['train/grad_norm']:.2f}",
                    })
                window = {}

            if eval_every > 0 and step % eval_every == 0:
                val_metrics = evaluate_validation_suite(
                    model,
                    validation_views,
                    ctx.device,
                    loss_cfg=loss_cfg,
                    vocab=vocab,
                    generation_cfg=config.get("generation_eval") or {},
                    precision=precision,
                    run_dir=run_dir,
                    rank=ctx.rank,
                    world_size=ctx.world_size,
                    global_step=step,
                    epoch=epoch,
                    check_outputs_every=output_check_every,
                )
                val_metrics.update({"global_step": step, "event": "validation", "time": time.time()})
                if ctx.is_main:
                    append_jsonl(run_dir / "metrics.jsonl", val_metrics)
                    print(json.dumps(val_metrics, ensure_ascii=False))

            if save_every > 0 and step % save_every == 0:
                checkpoint = run_dir / "checkpoints" / f"step_{step:08d}.pt"
                save_checkpoint(
                    checkpoint,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    ctx=ctx,
                    config=config,
                    vocab_path=vocab_path,
                    step=step,
                    save_optimizer=save_optimizer,
                )
                if ctx.is_main:
                    publish_latest(checkpoint, run_dir / "latest.pt")

        final_checkpoint = run_dir / "final.pt"
        save_checkpoint(
            final_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            ctx=ctx,
            config=config,
            vocab_path=vocab_path,
            step=step,
            save_optimizer=save_optimizer,
        )
        if ctx.is_main:
            publish_latest(final_checkpoint, run_dir / "latest.pt")
        progress.close()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
