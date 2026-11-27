"""Fail-fast numerical safety utilities for inverse-dynamics training.

The central invariant is simple: a non-finite gradient must never reach
``optimizer.step()``.  The utilities are written to work with ordinary modules,
DDP, and FSDP local shards.  A rank-local failure is reduced across the process
group so every worker exits consistently.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class NonFiniteSummary:
    found: bool
    first_tensor_name: str | None
    nan_count: int
    posinf_count: int
    neginf_count: int
    checked_elements: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _empty_summary() -> NonFiniteSummary:
    return NonFiniteSummary(False, None, 0, 0, 0, 0)


def inspect_tensor(x: torch.Tensor, name: str) -> NonFiniteSummary:
    """Inspect one tensor.  Intended for boundary checks, not every layer."""

    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        return _empty_summary()
    detached = x.detach()
    checked = int(detached.numel())
    if checked == 0:
        return NonFiniteSummary(False, None, 0, 0, 0, 0)
    finite = torch.isfinite(detached)
    if bool(finite.all().item()):
        return NonFiniteSummary(False, None, 0, 0, 0, checked)
    fp32 = detached.float()
    return NonFiniteSummary(
        True,
        str(name),
        int(torch.isnan(fp32).sum().item()),
        int(torch.isposinf(fp32).sum().item()),
        int(torch.isneginf(fp32).sum().item()),
        checked,
    )


def inspect_tensor_tree(
    value: Any,
    name: str = "output",
    *,
    max_tensors_to_report: int = 16,
) -> tuple[NonFiniteSummary, list[dict[str, Any]]]:
    """Inspect every floating tensor in a nested model-output tree.

    The fast path performs one host synchronization for the whole tree.  A
    detailed per-tensor scan is only run after a non-finite value is found.
    """

    named_tensors: list[tuple[str, torch.Tensor]] = []

    def collect(item: Any, item_name: str) -> None:
        if isinstance(item, torch.Tensor):
            if item.is_floating_point():
                named_tensors.append((item_name, item))
            return
        if isinstance(item, dict):
            for key, child in item.items():
                collect(child, f"{item_name}.{key}")
            return
        if isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                collect(child, f"{item_name}[{index}]")

    collect(value, name)
    if not named_tensors:
        return _empty_summary(), []

    checked = sum(int(tensor.numel()) for _, tensor in named_tensors)
    first_tensor = named_tensors[0][1]
    if not _accumulate_nonfinite_flag((tensor for _, tensor in named_tensors), first_tensor.device):
        return NonFiniteSummary(False, None, 0, 0, 0, checked), []

    details: list[dict[str, Any]] = []
    first_name: str | None = None
    nan_count = posinf_count = neginf_count = 0
    for tensor_name, tensor in named_tensors:
        summary = inspect_tensor(tensor, tensor_name)
        if not summary.found:
            continue
        first_name = first_name or tensor_name
        nan_count += summary.nan_count
        posinf_count += summary.posinf_count
        neginf_count += summary.neginf_count
        if len(details) < max_tensors_to_report:
            details.append(summary.to_dict())
    return (
        NonFiniteSummary(True, first_name, nan_count, posinf_count, neginf_count, checked),
        details,
    )


def assert_finite_tensor(x: torch.Tensor, name: str, *, context: str = "") -> torch.Tensor:
    summary = inspect_tensor(x, name)
    if summary.found:
        suffix = f" ({context})" if context else ""
        raise FloatingPointError(f"Non-finite tensor{suffix}: {summary.to_dict()}")
    return x


def assert_masked_finite(
    x: torch.Tensor,
    mask: torch.Tensor,
    name: str,
    *,
    context: str = "",
) -> torch.Tensor:
    """Check only values that participate in a masked objective.

    This avoids the dangerous ``NaN * 0`` pattern while still allowing callers
    to keep arbitrary placeholder values outside a target mask.
    """

    if not x.is_floating_point():
        return x
    expanded_mask = mask.bool()
    while expanded_mask.ndim < x.ndim:
        expanded_mask = expanded_mask.unsqueeze(-1)
    expanded_mask = expanded_mask.expand_as(x)
    active = x[expanded_mask]
    if active.numel() == 0:
        return x
    assert_finite_tensor(active, name, context=context)
    return x


def _distributed_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def distributed_any(flag: bool, device: torch.device) -> bool:
    value = torch.tensor(1 if flag else 0, dtype=torch.int32, device=device)
    if _distributed_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return bool(value.item())


def _accumulate_nonfinite_flag(tensors: Iterable[torch.Tensor], device: torch.device) -> bool:
    """Use one host synchronization for a collection of tensors."""

    flag = torch.zeros((), dtype=torch.int32, device=device)
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or tensor.numel() == 0:
            continue
        local_bad = (~torch.isfinite(tensor.detach())).any().to(device=device, dtype=torch.int32)
        flag = torch.maximum(flag, local_bad)
    return bool(flag.item())


def inspect_local_gradients(
    model: torch.nn.Module,
    *,
    max_tensors_to_report: int = 16,
) -> tuple[NonFiniteSummary, list[dict[str, Any]]]:
    named_grads = [(name, parameter.grad) for name, parameter in model.named_parameters() if parameter.grad is not None]
    checked_elements = sum(int(grad.numel()) for _, grad in named_grads if grad is not None)
    if not named_grads:
        return NonFiniteSummary(False, None, 0, 0, 0, 0), []
    first_grad = next(grad for _, grad in named_grads if grad is not None)
    if not _accumulate_nonfinite_flag((grad for _, grad in named_grads if grad is not None), first_grad.device):
        return NonFiniteSummary(False, None, 0, 0, 0, checked_elements), []

    details: list[dict[str, Any]] = []
    nan_count = posinf_count = neginf_count = 0
    first_name: str | None = None
    for name, grad in named_grads:
        assert grad is not None
        summary = inspect_tensor(grad, name)
        if not summary.found:
            continue
        first_name = first_name or name
        nan_count += summary.nan_count
        posinf_count += summary.posinf_count
        neginf_count += summary.neginf_count
        if len(details) < max_tensors_to_report:
            details.append(summary.to_dict())
    return (
        NonFiniteSummary(
            True,
            first_name,
            nan_count,
            posinf_count,
            neginf_count,
            checked_elements,
        ),
        details,
    )


def inspect_model_parameters(
    model: torch.nn.Module,
    *,
    max_tensors_to_report: int = 16,
) -> tuple[NonFiniteSummary, list[dict[str, Any]]]:
    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.is_floating_point()
    ]
    if not named_parameters:
        return _empty_summary(), []
    first = named_parameters[0][1]
    checked = sum(int(parameter.numel()) for _, parameter in named_parameters)
    if not _accumulate_nonfinite_flag((parameter for _, parameter in named_parameters), first.device):
        return NonFiniteSummary(False, None, 0, 0, 0, checked), []
    details: list[dict[str, Any]] = []
    nan_count = posinf_count = neginf_count = 0
    first_name: str | None = None
    for name, parameter in named_parameters:
        summary = inspect_tensor(parameter, name)
        if not summary.found:
            continue
        first_name = first_name or name
        nan_count += summary.nan_count
        posinf_count += summary.posinf_count
        neginf_count += summary.neginf_count
        if len(details) < max_tensors_to_report:
            details.append(summary.to_dict())
    return NonFiniteSummary(True, first_name, nan_count, posinf_count, neginf_count, checked), details


def gradient_coverage_by_patterns(
    model: torch.nn.Module,
    patterns: Iterable[str],
    *,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Report matched/trainable/gradient coverage for stage-critical modules.

    Values are reduced across ranks.  With FSDP local shards, element counts may
    differ by rank, but summed non-zero norms still answer the important
    question: does this required module receive a finite, non-zero gradient?
    """

    results: dict[str, dict[str, float]] = {}
    named = list(model.named_parameters())
    for pattern_value in patterns:
        pattern = str(pattern_value)
        matched_parameters = 0.0
        trainable_parameters = 0.0
        grad_parameters = 0.0
        grad_elements = 0.0
        zero_grad_elements = 0.0
        nonfinite_grad_elements = 0.0
        norm_sq = torch.zeros((), dtype=torch.float64, device=device)
        for name, parameter in named:
            if pattern not in name:
                continue
            matched_parameters += 1.0
            if parameter.requires_grad:
                trainable_parameters += 1.0
            grad = parameter.grad
            if grad is None:
                continue
            grad_parameters += 1.0
            detached = grad.detach()
            grad_elements += float(detached.numel())
            finite = torch.isfinite(detached)
            nonfinite_grad_elements += float((~finite).sum().item())
            if bool(finite.any().item()):
                finite_values = detached[finite].double()
                zero_grad_elements += float((finite_values == 0).sum().item())
                norm_sq = norm_sq + finite_values.pow(2).sum()
        vector = torch.tensor(
            [
                matched_parameters,
                trainable_parameters,
                grad_parameters,
                grad_elements,
                zero_grad_elements,
                nonfinite_grad_elements,
            ],
            dtype=torch.float64,
            device=device,
        )
        if _distributed_initialized():
            dist.all_reduce(vector, op=dist.ReduceOp.SUM)
            dist.all_reduce(norm_sq, op=dist.ReduceOp.SUM)
        total_grad_elements = float(vector[3].item())
        results[pattern] = {
            "matched_parameters": float(vector[0].item()),
            "trainable_parameters": float(vector[1].item()),
            "parameters_with_grad": float(vector[2].item()),
            "grad_elements": total_grad_elements,
            "zero_grad_elements": float(vector[4].item()),
            "zero_grad_fraction": float(vector[4].item() / max(total_grad_elements, 1.0)),
            "nonfinite_grad_elements": float(vector[5].item()),
            "grad_norm": float(norm_sq.sqrt().item()),
        }
    return results


def inspect_optimizer_state(
    optimizer: torch.optim.Optimizer,
    *,
    max_tensors_to_report: int = 16,
) -> tuple[NonFiniteSummary, list[dict[str, Any]]]:
    state_tensors: list[tuple[str, torch.Tensor]] = []
    for group_index, group in enumerate(optimizer.param_groups):
        for parameter_index, parameter in enumerate(group["params"]):
            state = optimizer.state.get(parameter, {})
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    state_tensors.append((f"group{group_index}.param{parameter_index}.{key}", value))
    if not state_tensors:
        return _empty_summary(), []
    first = state_tensors[0][1]
    checked = sum(int(value.numel()) for _, value in state_tensors)
    if not _accumulate_nonfinite_flag((value for _, value in state_tensors), first.device):
        return NonFiniteSummary(False, None, 0, 0, 0, checked), []
    details: list[dict[str, Any]] = []
    nan_count = posinf_count = neginf_count = 0
    first_name: str | None = None
    for name, value in state_tensors:
        summary = inspect_tensor(value, name)
        if not summary.found:
            continue
        first_name = first_name or name
        nan_count += summary.nan_count
        posinf_count += summary.posinf_count
        neginf_count += summary.neginf_count
        if len(details) < max_tensors_to_report:
            details.append(summary.to_dict())
    return NonFiniteSummary(True, first_name, nan_count, posinf_count, neginf_count, checked), details


def write_failure_report(
    run_dir: Path | None,
    *,
    context: dict[str, Any],
    summary: NonFiniteSummary,
    details: list[dict[str, Any]],
) -> Path | None:
    if run_dir is None:
        return None
    rank = int(context.get("rank", 0))
    step = int(context.get("global_step", -1))
    failure_dir = Path(run_dir) / "failures" / f"step_{step:08d}_rank_{rank:04d}"
    failure_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "context": context,
        "summary": summary.to_dict(),
        "details": details,
    }
    path = failure_dir / "numerical_failure.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def optimizer_group_gradient_norms(
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    reduce_sharded: bool,
) -> dict[str, float]:
    """Compute pre-clip gradient norms for named optimizer parameter groups."""

    squared = torch.zeros(len(optimizer.param_groups), dtype=torch.float64, device=device)
    for group_index, group in enumerate(optimizer.param_groups):
        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is None:
                continue
            norm = torch.linalg.vector_norm(gradient.detach()).double()
            squared[group_index] += norm * norm
    if reduce_sharded and dist.is_available() and dist.is_initialized():
        dist.all_reduce(squared, op=dist.ReduceOp.SUM)
    output: dict[str, float] = {}
    for group_index, group in enumerate(optimizer.param_groups):
        name = str(group.get("name", f"group_{group_index}"))
        output[name] = float(squared[group_index].sqrt().cpu().item())
    return output


def safe_optimizer_step(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float,
    device: torch.device,
    is_fsdp: bool,
    context: dict[str, Any],
    run_dir: Path | None = None,
    check_optimizer_state: bool = False,
    report_group_grad_norms: bool = False,
) -> dict[str, float]:
    """Validate, clip, and step without allowing bad gradients to poison Adam."""

    parameter_summary, parameter_details = inspect_model_parameters(model)
    if distributed_any(parameter_summary.found, device):
        write_failure_report(
            run_dir,
            context={**context, "phase": "pre_optimizer_parameter_check"},
            summary=parameter_summary,
            details=parameter_details,
        )
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError(
            "Model parameters were already non-finite before optimizer.step(); "
            f"local_summary={parameter_summary.to_dict()}"
        )

    if check_optimizer_state:
        pre_state_summary, pre_state_details = inspect_optimizer_state(optimizer)
        if distributed_any(pre_state_summary.found, device):
            write_failure_report(
                run_dir,
                context={**context, "phase": "pre_optimizer_state_check"},
                summary=pre_state_summary,
                details=pre_state_details,
            )
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                "Optimizer state was non-finite before optimizer.step(); "
                f"local_summary={pre_state_summary.to_dict()}"
            )

    local_summary, local_details = inspect_local_gradients(model)
    bad_any_rank = distributed_any(local_summary.found, device)
    if bad_any_rank:
        write_failure_report(
            run_dir,
            context=context,
            summary=local_summary,
            details=local_details,
        )
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError(
            "Non-finite gradient detected on at least one rank before optimizer.step(); "
            f"local_summary={local_summary.to_dict()}"
        )

    group_norms = (
        optimizer_group_gradient_norms(
            optimizer,
            device=device,
            reduce_sharded=is_fsdp,
        )
        if report_group_grad_norms
        else {}
    )

    if is_fsdp:
        clip_method = getattr(model, "clip_grad_norm_", None)
        if clip_method is None:
            raise RuntimeError("FSDP model does not expose clip_grad_norm_().")
        total_norm = clip_method(float(max_grad_norm))
    else:
        total_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=float(max_grad_norm),
            error_if_nonfinite=True,
        )
    total_norm_tensor = total_norm if isinstance(total_norm, torch.Tensor) else torch.tensor(total_norm, device=device)
    nonfinite_norm = not bool(torch.isfinite(total_norm_tensor.detach()).all().item())
    if distributed_any(nonfinite_norm, device):
        summary = inspect_tensor(total_norm_tensor, "preclip_grad_norm")
        write_failure_report(run_dir, context=context, summary=summary, details=[summary.to_dict()])
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError(f"Non-finite global gradient norm before optimizer.step(): {summary.to_dict()}")

    preclip_norm = float(total_norm_tensor.detach().float().cpu().item())
    max_norm = float(max_grad_norm)
    clip_coefficient = min(1.0, max_norm / max(preclip_norm, 1.0e-12)) if max_norm > 0.0 else 1.0

    optimizer.step()

    post_parameter_summary, post_parameter_details = inspect_model_parameters(model)
    if distributed_any(post_parameter_summary.found, device):
        write_failure_report(
            run_dir,
            context={**context, "phase": "post_optimizer_parameter_check"},
            summary=post_parameter_summary,
            details=post_parameter_details,
        )
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError(
            "Model parameters became non-finite during optimizer.step(); "
            "training stopped before checkpoint serialization; "
            f"local_summary={post_parameter_summary.to_dict()}"
        )

    if check_optimizer_state:
        state_summary, state_details = inspect_optimizer_state(optimizer)
        state_bad_any_rank = distributed_any(state_summary.found, device)
        if state_bad_any_rank:
            write_failure_report(
                run_dir,
                context={**context, "phase": "post_optimizer_step"},
                summary=state_summary,
                details=state_details,
            )
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                "Optimizer state became non-finite after optimizer.step(); "
                f"local_summary={state_summary.to_dict()}"
            )

    optimizer.zero_grad(set_to_none=True)
    result = {
        "grad_norm": preclip_norm,
        "grad_clip_coefficient": clip_coefficient,
        "grad_was_clipped": 1.0 if preclip_norm > max_norm > 0.0 else 0.0,
    }
    for name, norm in group_norms.items():
        result[f"grad_group_norm/{name}"] = norm
    return result


def assert_scalar_finite(value: torch.Tensor, name: str, *, context: str = "") -> None:
    if value.numel() != 1:
        raise ValueError(f"{name} must be scalar, got shape={tuple(value.shape)}")
    assert_finite_tensor(value, name, context=context)
    scalar = float(value.detach().float().item())
    if not math.isfinite(scalar):
        raise FloatingPointError(f"Non-finite scalar {name}: {scalar} ({context})")
