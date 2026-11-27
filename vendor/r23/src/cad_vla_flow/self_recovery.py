"""Contracts and pure helpers for clean-anchored self-recovery training.

The existing exposure curriculum decides when model-generated parents are
sampled.  This module decides whether a sampled parent is semantically safe to
continue and how strongly the additional self/recovery objectives are applied.
"""

from __future__ import annotations

import math
import hashlib
import json
from collections.abc import Mapping
from typing import Any

import torch


SELF_RECOVERY_SCHEMA = "cad_vla_flow.self_recovery.v1"


def self_recovery_sha256(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _nonnegative(value: Any, *, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


def _probability(value: Any, *, label: str) -> float:
    result = _nonnegative(value, label=label)
    if result > 1.0:
        raise ValueError(f"{label} must be in [0,1]")
    return result


def normalise_self_recovery(value: object) -> dict[str, Any]:
    if value is None:
        return {"schema": SELF_RECOVERY_SCHEMA, "enabled": False}
    if not isinstance(value, Mapping):
        raise ValueError("loss.self_recovery must be a mapping")
    if value.get("schema") != SELF_RECOVERY_SCHEMA:
        raise ValueError("loss.self_recovery has the wrong schema")
    enabled = value.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("loss.self_recovery.enabled must be boolean")
    if not enabled:
        return {"schema": SELF_RECOVERY_SCHEMA, "enabled": False}
    update_interval = int(value.get("update_interval", 2))
    if isinstance(value.get("update_interval", 2), bool) or update_interval <= 0:
        raise ValueError("self_recovery.update_interval must be positive")
    anti_drift_step = _probability(
        value.get("anti_drift_step_fraction", 0.2),
        label="self_recovery.anti_drift_step_fraction",
    )
    if anti_drift_step <= 0.0:
        raise ValueError("self_recovery.anti_drift_step_fraction must be positive")
    return {
        "schema": SELF_RECOVERY_SCHEMA,
        "enabled": True,
        "update_interval": update_interval,
        "max_self_path_weight": _nonnegative(
            value.get("max_self_path_weight", 0.35),
            label="self_recovery.max_self_path_weight",
        ),
        "profile_anti_drift_weight": _nonnegative(
            value.get("profile_anti_drift_weight", 0.15),
            label="self_recovery.profile_anti_drift_weight",
        ),
        "distance_anti_drift_weight": _nonnegative(
            value.get("distance_anti_drift_weight", 0.15),
            label="self_recovery.distance_anti_drift_weight",
        ),
        "anti_drift_step_fraction": anti_drift_step,
        "recovery_head_weight": _nonnegative(
            value.get("recovery_head_weight", 0.25),
            label="self_recovery.recovery_head_weight",
        ),
        "require_equivalent_skeleton": bool(
            value.get("require_equivalent_skeleton", True)
        ),
        "clean_anchor_policy": "always_compute_clean_path",
        "incompatible_parent_policy": "backtrack_never_fake_child_target",
    }


def self_recovery_for_step(
    config: Mapping[str, Any],
    *,
    global_step: int,
    schedule_fraction: float,
) -> dict[str, Any]:
    if not bool(config.get("enabled", False)):
        return {
            "schema": SELF_RECOVERY_SCHEMA,
            "enabled": False,
            "global_step": int(global_step),
        }
    fraction = _probability(
        schedule_fraction, label="self_recovery schedule_fraction"
    )
    update = int(global_step) % int(config["update_interval"]) == 0
    active_fraction = fraction if update else 0.0
    return {
        **dict(config),
        "enabled": fraction > 0.0,
        "global_step": int(global_step),
        "schedule_fraction": fraction,
        "self_update": update,
        "self_path_weight": (
            active_fraction * float(config["max_self_path_weight"])
        ),
        "active_profile_anti_drift_weight": (
            active_fraction * float(config["profile_anti_drift_weight"])
        ),
        "active_distance_anti_drift_weight": (
            active_fraction * float(config["distance_anti_drift_weight"])
        ),
        "active_recovery_head_weight": (
            active_fraction * float(config["recovery_head_weight"])
        ),
    }


def equivalent_skeleton_mask(
    clean: torch.Tensor,
    sampled: torch.Tensor,
    pointer_positive_mask: torch.Tensor,
) -> torch.Tensor:
    """Return rows whose sampled operation/pointer can share the GT child.

    Operation must be exact.  Pointer may be any member of the authoritative
    geometry-equivalent positive set, rather than only the canonical face id.
    """

    if clean.shape != sampled.shape or clean.ndim != 2 or clean.shape[1] != 2:
        raise ValueError("clean/sampled Skeleton tensors must be [batch,2]")
    if pointer_positive_mask.ndim != 2 or pointer_positive_mask.shape[0] != clean.shape[0]:
        raise ValueError("pointer_positive_mask must be [batch,pointer]")
    pointer = sampled[:, 1]
    in_range = pointer.ge(0) & pointer.lt(pointer_positive_mask.shape[1])
    safe_pointer = pointer.clamp(0, pointer_positive_mask.shape[1] - 1)
    pointer_equivalent = pointer_positive_mask.bool().gather(
        1, safe_pointer[:, None]
    ).squeeze(1)
    return clean[:, 0].eq(sampled[:, 0]) & in_range & pointer_equivalent


__all__ = [
    "SELF_RECOVERY_SCHEMA",
    "equivalent_skeleton_mask",
    "normalise_self_recovery",
    "self_recovery_sha256",
    "self_recovery_for_step",
]
