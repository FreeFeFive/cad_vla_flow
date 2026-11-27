"""Audited Profile Geometry FSQ bin-count migration helpers."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from typing import Any

import torch


PROFILE_FSQ_MIGRATION_SCHEMA = "cad_vla_flow.profile_fsq_bin_migration.v1"
PROFILE_FSQ_MIGRATION_POLICY = "adjacent_equal_width_pair_mean"

_CODE_EMBEDDING = "profile_flow.geometry_code_flow.code_embedding.weight"
_CODE_HEAD_WEIGHT = "profile_flow.geometry_code_flow.head.4.weight"
_CODE_HEAD_BIAS = "profile_flow.geometry_code_flow.head.4.bias"
_RESIDUAL_CODE_EMBEDDING = "profile_flow.geometry_flow.code_embedding.weight"
_MIGRATED_TENSORS = {
    _CODE_EMBEDDING,
    _CODE_HEAD_WEIGHT,
    _CODE_HEAD_BIAS,
    _RESIDUAL_CODE_EMBEDDING,
}


def normalise_profile_fsq_migration(
    training: Mapping[str, Any],
) -> dict[str, Any]:
    raw = training.get("profile_fsq_quantizer_migration")
    if not isinstance(raw, Mapping):
        raise ValueError(
            "training.profile_fsq_quantizer_migration must be a mapping"
        )
    if raw.get("schema") != PROFILE_FSQ_MIGRATION_SCHEMA:
        raise ValueError(
            "training.profile_fsq_quantizer_migration.schema must be "
            f"{PROFILE_FSQ_MIGRATION_SCHEMA!r}"
        )
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("Profile FSQ migration enabled flag must be boolean")
    source = int(raw.get("source_bin_count", 0))
    target = int(raw.get("target_bin_count", 0))
    if not enabled:
        if source <= 0 or source != target:
            raise ValueError(
                "disabled Profile FSQ migration requires equal positive "
                "source and target bin counts"
            )
        return {
            "schema": PROFILE_FSQ_MIGRATION_SCHEMA,
            "enabled": False,
            "source_bin_count": source,
            "target_bin_count": target,
            "merge_factor": 1,
            "policy": "none",
            "mask_token_policy": "native_target_initialization",
            "optimizer_state_policy": "fresh",
            "training_step_policy": "restart_at_zero",
        }
    if source != 128 or target != 64 or source != target * 2:
        raise ValueError("Q64 migration must be the exact 128-to-64 mapping")
    policy = str(raw.get("policy", ""))
    if policy != PROFILE_FSQ_MIGRATION_POLICY:
        raise ValueError(
            f"Q64 migration policy must be {PROFILE_FSQ_MIGRATION_POLICY!r}"
        )
    return {
        "schema": PROFILE_FSQ_MIGRATION_SCHEMA,
        "enabled": True,
        "source_bin_count": source,
        "target_bin_count": target,
        "merge_factor": 2,
        "policy": PROFILE_FSQ_MIGRATION_POLICY,
        "mask_token_policy": "copy_source_mask_embedding",
        "optimizer_state_policy": "fresh",
        "training_step_policy": "restart_at_zero",
    }


def profile_fsq_migration_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assert_q128_q64_model_config(
    source: Mapping[str, Any],
    target: Mapping[str, Any],
    migration: Mapping[str, Any],
) -> None:
    source_copy = copy.deepcopy(dict(source))
    target_copy = copy.deepcopy(dict(target))
    try:
        source_geometry = source_copy["profile_flow"]["geometry_fsq"]
        target_geometry = target_copy["profile_flow"]["geometry_fsq"]
    except (KeyError, TypeError) as error:
        raise ValueError("model config has no Profile Geometry FSQ contract") from error
    source_bins = int(source_geometry.get("bin_count", 0))
    target_bins = int(target_geometry.get("bin_count", 0))
    if source_bins != int(migration["source_bin_count"]):
        raise ValueError("source checkpoint is not the required Q128 model")
    if target_bins != int(migration["target_bin_count"]):
        raise ValueError("target model is not the required Q64 model")
    source_geometry["bin_count"] = target_bins
    if source_copy != target_copy:
        raise ValueError(
            "Q128/Q64 model configs differ outside Profile Geometry FSQ bin_count"
        )


def _merge_physical_rows(
    source: torch.Tensor,
    *,
    source_bins: int,
    target_bins: int,
) -> torch.Tensor:
    expected = source_bins // target_bins
    return source[:source_bins].reshape(
        target_bins, expected, *source.shape[1:]
    ).mean(dim=1)


def migrate_q128_state_to_q64(
    source_state: Mapping[str, torch.Tensor],
    target_state: Mapping[str, torch.Tensor],
    migration: Mapping[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    source_bins = int(migration["source_bin_count"])
    target_bins = int(migration["target_bin_count"])
    if set(source_state) != set(target_state):
        missing = sorted(set(target_state) - set(source_state))
        unexpected = sorted(set(source_state) - set(target_state))
        raise ValueError(
            "Q128/Q64 state keys differ: "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}"
        )

    shape_mismatches = {
        name
        for name in target_state
        if tuple(source_state[name].shape) != tuple(target_state[name].shape)
    }
    if shape_mismatches != _MIGRATED_TENSORS:
        raise ValueError(
            "Q128/Q64 state shape differences are not the four authorized "
            f"FSQ tensors: {sorted(shape_mismatches)}"
        )

    migrated = {
        name: tensor.detach()
        for name, tensor in source_state.items()
        if name not in _MIGRATED_TENSORS
    }
    code_embedding = source_state[_CODE_EMBEDDING]
    if code_embedding.shape[0] != source_bins + 1:
        raise ValueError("Q128 code embedding has no authoritative mask row")
    migrated[_CODE_EMBEDDING] = torch.cat(
        (
            _merge_physical_rows(
                code_embedding,
                source_bins=source_bins,
                target_bins=target_bins,
            ),
            code_embedding[source_bins : source_bins + 1].clone(),
        ),
        dim=0,
    )
    for name in (
        _CODE_HEAD_WEIGHT,
        _CODE_HEAD_BIAS,
        _RESIDUAL_CODE_EMBEDDING,
    ):
        tensor = source_state[name]
        if tensor.shape[0] != source_bins:
            raise ValueError(f"Q128 tensor has an invalid class axis: {name}")
        migrated[name] = _merge_physical_rows(
            tensor,
            source_bins=source_bins,
            target_bins=target_bins,
        )

    bad_shapes = {
        name: {
            "migrated": tuple(migrated[name].shape),
            "target": tuple(target_state[name].shape),
        }
        for name in target_state
        if tuple(migrated[name].shape) != tuple(target_state[name].shape)
    }
    if bad_shapes:
        raise ValueError(f"migrated Q64 tensor shapes differ: {bad_shapes}")
    return migrated, {
        "schema": PROFILE_FSQ_MIGRATION_SCHEMA,
        "source_bin_count": source_bins,
        "target_bin_count": target_bins,
        "policy": PROFILE_FSQ_MIGRATION_POLICY,
        "copied_tensor_count": len(migrated) - len(_MIGRATED_TENSORS),
        "migrated_tensor_count": len(_MIGRATED_TENSORS),
        "migrated_tensors": {
            _CODE_EMBEDDING: "adjacent_pair_mean_plus_source_mask_copy",
            _CODE_HEAD_WEIGHT: "adjacent_pair_mean",
            _CODE_HEAD_BIAS: "adjacent_pair_mean",
            _RESIDUAL_CODE_EMBEDDING: "adjacent_pair_mean",
        },
    }


__all__ = [
    "PROFILE_FSQ_MIGRATION_POLICY",
    "PROFILE_FSQ_MIGRATION_SCHEMA",
    "assert_q128_q64_model_config",
    "migrate_q128_state_to_q64",
    "normalise_profile_fsq_migration",
    "profile_fsq_migration_sha256",
]
