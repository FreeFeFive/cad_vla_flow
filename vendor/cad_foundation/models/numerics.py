"""Numerical helpers for model forward paths.

The original V4 code used ``torch.nan_to_num`` throughout learned activation
paths.  That kept the process alive after a numerical failure, but it also
turned NaN/Inf activations into plausible-looking zeros.  The helpers in this
module deliberately *preserve* non-finite values so the training loop can fail
before the optimizer is stepped.

Clipping, where explicitly requested, is applied only to finite values.  NaN
and Inf are never converted to finite numbers here.
"""

from __future__ import annotations

from typing import Any

import torch


def bounded_tensor(value: torch.Tensor, clip: float | None = None) -> torch.Tensor:
    """Cast to fp32 for optional clipping, while preserving NaN/Inf.

    Clipping is applied only to already-finite elements. NaN and +/-Inf are
    preserved exactly so the synchronized training checks can identify the
    first invalid step instead of converting it into a saturated finite value.
    """

    if not isinstance(value, torch.Tensor):
        raise TypeError(f"bounded_tensor expected Tensor, got {type(value).__name__}")
    if not value.is_floating_point():
        return value
    result = value.float()
    if clip is not None and float(clip) > 0.0:
        clipped = result.clamp(min=-float(clip), max=float(clip))
        result = torch.where(torch.isfinite(result), clipped, result)
    return result.to(dtype=value.dtype)


def assert_finite_tensor(value: torch.Tensor, name: str) -> torch.Tensor:
    """Raise a useful error when a tensor contains NaN or Inf."""

    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        return value
    finite = torch.isfinite(value)
    if bool(finite.all().item()):
        return value
    detached = value.detach().float()
    nan_count = int(torch.isnan(detached).sum().item())
    posinf_count = int(torch.isposinf(detached).sum().item())
    neginf_count = int(torch.isneginf(detached).sum().item())
    finite_values = detached[torch.isfinite(detached)]
    finite_min = float(finite_values.min().item()) if finite_values.numel() else None
    finite_max = float(finite_values.max().item()) if finite_values.numel() else None
    raise FloatingPointError(
        f"Non-finite tensor {name!r}: shape={tuple(value.shape)}, dtype={value.dtype}, "
        f"nan={nan_count}, posinf={posinf_count}, neginf={neginf_count}, "
        f"finite_min={finite_min}, finite_max={finite_max}"
    )


def assert_finite_tree(value: Any, name: str = "output") -> Any:
    """Recursively validate a tensor tree and return it unchanged."""

    if isinstance(value, torch.Tensor):
        return assert_finite_tensor(value, name)
    if isinstance(value, dict):
        for key, item in value.items():
            assert_finite_tree(item, f"{name}.{key}")
        return value
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_finite_tree(item, f"{name}[{index}]")
        return value
    return value
