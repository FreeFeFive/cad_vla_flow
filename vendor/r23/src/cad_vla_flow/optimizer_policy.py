"""Fail-closed optimizer policy for Skeleton-pretrained full training."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from cad_vla_flow.canonical_dataset import canonical_sha256
from cad_vla_flow.skeleton_pretrain_contract import is_skeleton_pretrain_name


PRETRAINED_PARAMETER_GROUPS_SCHEMA = (
    "cad_vla_flow.pretrained_parameter_groups.v1"
)
PRETRAINED_NAME_POLICY = "direct_skeleton_pretrain_whitelist"


def normalise_pretrained_parameter_groups(
    optimizer_config: Mapping[str, Any],
) -> dict[str, Any]:
    raw = optimizer_config.get("pretrained_parameter_groups")
    if raw is None:
        return {
            "schema": PRETRAINED_PARAMETER_GROUPS_SCHEMA,
            "enabled": False,
            "pretrained_name_policy": PRETRAINED_NAME_POLICY,
            "fresh_lr_scale": 1.0,
            "pretrained_lr_scale": 1.0,
            "pretrained_freeze_steps": 0,
        }
    if not isinstance(raw, Mapping):
        raise ValueError("optimizer.pretrained_parameter_groups must be a mapping")
    if raw.get("schema") != PRETRAINED_PARAMETER_GROUPS_SCHEMA:
        raise ValueError("pretrained parameter-group schema differs")
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError("pretrained parameter-group enabled flag must be boolean")
    name_policy = str(raw.get("pretrained_name_policy", ""))
    if name_policy != PRETRAINED_NAME_POLICY:
        raise ValueError("pretrained parameter name policy differs")
    fresh_scale = float(raw.get("fresh_lr_scale", 1.0))
    pretrained_scale = float(raw.get("pretrained_lr_scale", 1.0))
    freeze_steps = int(raw.get("pretrained_freeze_steps", 0))
    for label, value in (
        ("fresh_lr_scale", fresh_scale),
        ("pretrained_lr_scale", pretrained_scale),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} must be finite and positive")
    if freeze_steps < 0:
        raise ValueError("pretrained_freeze_steps cannot be negative")
    if enabled and pretrained_scale > fresh_scale:
        raise ValueError("pretrained LR scale cannot exceed fresh LR scale")
    return {
        "schema": PRETRAINED_PARAMETER_GROUPS_SCHEMA,
        "enabled": enabled,
        "pretrained_name_policy": name_policy,
        "fresh_lr_scale": fresh_scale,
        "pretrained_lr_scale": pretrained_scale,
        "pretrained_freeze_steps": freeze_steps,
    }


def pretrained_parameter_groups_sha256(contract: Mapping[str, Any]) -> str:
    return canonical_sha256(dict(contract))


def build_adamw_parameter_groups(
    named_parameters: Sequence[tuple[str, torch.nn.Parameter]],
    baseline_trainability: Mapping[str, bool],
    contract: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected = [
        (name, parameter)
        for name, parameter in named_parameters
        if bool(baseline_trainability.get(name, False))
    ]
    if not selected:
        raise RuntimeError("optimizer selected no baseline-trainable parameters")
    temperature = [
        (name, parameter)
        for name, parameter in selected
        if name == "skeleton_flow.pointer_logit_scale"
    ]
    regular_selected = [
        (name, parameter)
        for name, parameter in selected
        if name != "skeleton_flow.pointer_logit_scale"
    ]
    if not bool(contract["enabled"]):
        groups = [{
            "params": [parameter for _, parameter in regular_selected],
            "group_name": "all_trainable",
            "lr_multiplier": 1.0,
        }]
        if temperature:
            groups.append({
                "params": [parameter for _, parameter in temperature],
                "group_name": "pointercad_temperature",
                "lr_multiplier": 0.1,
                "weight_decay": 0.0,
            })
        return (
            groups,
            {
                "group_names": [
                    str(group["group_name"]) for group in groups
                ],
                "all_trainable_parameters": sum(
                    parameter.numel() for _, parameter in selected
                ),
            },
        )

    pretrained = [
        (name, parameter)
        for name, parameter in regular_selected
        if is_skeleton_pretrain_name(name)
    ]
    fresh = [
        (name, parameter)
        for name, parameter in regular_selected
        if not is_skeleton_pretrain_name(name)
    ]
    if not pretrained or not fresh:
        raise RuntimeError(
            "full training requires non-empty fresh and pretrained parameter groups"
        )
    groups = [
        {
            "params": [parameter for _, parameter in fresh],
            "group_name": "fresh_modules",
            "lr_multiplier": float(contract["fresh_lr_scale"]),
        },
        {
            "params": [parameter for _, parameter in pretrained],
            "group_name": "pretrained_geometry_skeleton",
            "lr_multiplier": float(contract["pretrained_lr_scale"]),
        },
    ]
    if temperature:
        groups.append({
            "params": [parameter for _, parameter in temperature],
            "group_name": "pretrained_pointercad_temperature",
            "lr_multiplier": 0.1 * float(contract["pretrained_lr_scale"]),
            "weight_decay": 0.0,
        })
    audit = {
        "group_names": [str(group["group_name"]) for group in groups],
        "fresh_parameter_tensors": len(fresh),
        "fresh_parameters": sum(parameter.numel() for _, parameter in fresh),
        "pretrained_parameter_tensors": len(pretrained) + len(temperature),
        "pretrained_parameters": sum(
            parameter.numel()
            for _, parameter in (*pretrained, *temperature)
        ),
        "pretrained_parameter_names_sha256": canonical_sha256(
            sorted(name for name, _ in (*pretrained, *temperature))
        ),
    }
    return groups, audit


def apply_group_learning_rates(
    optimizer: torch.optim.Optimizer,
    *,
    base_lr: float,
    phase_lr_scale: float,
    step: int,
    warmup_steps: int,
    contract: Mapping[str, Any],
) -> dict[str, float]:
    if step <= 0:
        raise ValueError("optimizer update step must be positive")
    warmup_fraction = (
        max(min(float(step) / float(warmup_steps), 1.0), 1.0e-3)
        if warmup_steps > 0
        else 1.0
    )
    freeze_steps = int(contract["pretrained_freeze_steps"])
    result: dict[str, float] = {}
    for index, group in enumerate(optimizer.param_groups):
        name = str(group.get("group_name", f"group_{index}"))
        multiplier = float(group.get("lr_multiplier", 1.0))
        lr = float(base_lr) * float(phase_lr_scale) * multiplier * warmup_fraction
        if name.startswith("pretrained_") and step <= freeze_steps:
            lr = 0.0
        group["lr"] = lr
        result[name] = lr
    return result


def suppress_frozen_pretrained_gradients(
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    contract: Mapping[str, Any],
) -> int:
    """Prevent Adam moments and weights from changing during the freeze window."""

    if step > int(contract["pretrained_freeze_steps"]):
        return 0
    suppressed = 0
    for group in optimizer.param_groups:
        if not str(group.get("group_name", "")).startswith("pretrained_"):
            continue
        for parameter in group["params"]:
            if parameter.grad is not None:
                parameter.grad = None
                suppressed += 1
    return suppressed
