"""Fail-closed contract for Geometry-to-Skeleton pretraining."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from typing import Any

import torch

from cad_vla_flow.canonical_dataset import canonical_sha256


SKELETON_PRETRAIN_CHECKPOINT_SCHEMA = (
    "cad_vla_flow.direct_skeleton_pretrain_checkpoint.v1"
)
SKELETON_PRETRAIN_POLICY_SCHEMA = (
    "cad_vla_flow.direct_skeleton_pretrain_policy.v1"
)
SKELETON_WARM_START_SCHEMA = "cad_vla_flow.direct_skeleton_warm_start.v1"

SKELETON_PRETRAIN_PARAMETER_PREFIXES = (
    "surface_encoder.project.",
    "surface_encoder.resampler.",
    "surface_encoder.norm.",
    "pointer_brep_encoder.",
    "condition_encoder.",
    "skeleton_flow.",
)
SKELETON_PRETRAIN_PARAMETER_NAMES = ("surface_encoder.queries",)

SKELETON_WARM_START_IGNORED_QUANTIZER_PATHS = (
    ("ordered_magnitude_fsq", "bin_count"),
    ("profile_flow", "geometry_fsq", "bin_count"),
)
SKELETON_WARM_START_ALLOWED_BIN_TRANSITIONS = {
    (64, 64),
    (256, 64),
    (256, 256),
}


def _pop_nested_int(value: dict[str, Any], path: tuple[str, ...]) -> int:
    current: dict[str, Any] = value
    for key in path[:-1]:
        nested = current.get(key)
        if not isinstance(nested, dict):
            raise ValueError(
                "Skeleton warm-start model config is missing " + ".".join(path)
            )
        current = nested
    leaf = current.pop(path[-1], None)
    if isinstance(leaf, bool) or not isinstance(leaf, int):
        raise ValueError(
            "Skeleton warm-start model config has invalid " + ".".join(path)
        )
    return int(leaf)


def assert_skeleton_warm_start_model_config(
    source: Mapping[str, Any],
    target: Mapping[str, Any],
) -> dict[str, dict[str, int]]:
    """Require identical Skeleton architecture while allowing Q256 to Q64 heads."""
    source_copy = deepcopy(dict(source))
    target_copy = deepcopy(dict(target))
    transitions: dict[str, dict[str, int]] = {}
    for path in SKELETON_WARM_START_IGNORED_QUANTIZER_PATHS:
        source_bins = _pop_nested_int(source_copy, path)
        target_bins = _pop_nested_int(target_copy, path)
        if (source_bins, target_bins) not in (
            SKELETON_WARM_START_ALLOWED_BIN_TRANSITIONS
        ):
            raise ValueError(
                "Unsupported Skeleton warm-start quantizer transition at "
                f"{'.'.join(path)}: Q{source_bins} -> Q{target_bins}"
            )
        transitions[".".join(path)] = {
            "source_bin_count": source_bins,
            "target_bin_count": target_bins,
        }
    if source_copy != target_copy:
        raise ValueError(
            "Skeleton warm-start model architectures differ outside FSQ bin counts"
        )
    return transitions


def assert_skeleton_warm_start_action_space(
    source: Mapping[str, Any],
    target: Mapping[str, Any],
) -> dict[str, dict[str, int]]:
    """Allow only the Distance-FSQ codebook transition in ActionSpace.

    Skeleton pretraining restores a strict tensor whitelist that excludes the
    parameter and Distance-FSQ heads.  The ActionSpace metadata must therefore
    remain identical except for ``parameter_codebook_size``, whose transition
    is governed by the same controlled Q256-to-Q64 contract as the model
    configuration.
    """

    source_copy = dict(source)
    target_copy = dict(target)
    key = "parameter_codebook_size"
    source_bins = source_copy.pop(key, None)
    target_bins = target_copy.pop(key, None)
    for label, value in (("source", source_bins), ("target", target_bins)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"Skeleton warm-start {label} ActionSpace has invalid {key}"
            )
    if (source_bins, target_bins) not in SKELETON_WARM_START_ALLOWED_BIN_TRANSITIONS:
        raise ValueError(
            "Unsupported Skeleton warm-start ActionSpace transition: "
            f"Q{source_bins} -> Q{target_bins}"
        )
    if source_copy != target_copy:
        raise ValueError(
            "Skeleton warm-start ActionSpace differs outside "
            "parameter_codebook_size"
        )
    return {
        key: {
            "source_bin_count": int(source_bins),
            "target_bin_count": int(target_bins),
        }
    }


def is_skeleton_pretrain_name(name: str) -> bool:
    return name in SKELETON_PRETRAIN_PARAMETER_NAMES or name.startswith(
        SKELETON_PRETRAIN_PARAMETER_PREFIXES
    )


def selected_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    selected = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if is_skeleton_pretrain_name(name)
    }
    if not selected:
        raise RuntimeError("Skeleton pretraining selected no model state")
    return selected


def configure_trainability(model: torch.nn.Module) -> tuple[str, ...]:
    trainable: list[str] = []
    for name, parameter in model.named_parameters():
        enabled = is_skeleton_pretrain_name(name)
        parameter.requires_grad_(enabled)
        if enabled:
            trainable.append(name)
        else:
            parameter.grad = None
    if not trainable:
        raise RuntimeError("Skeleton pretraining selected no parameters")
    if any(name.startswith("surface_encoder.backbone.") for name in trainable):
        raise AssertionError("Sonata backbone must remain frozen")
    return tuple(sorted(trainable))


def selected_state_contract(model: torch.nn.Module) -> dict[str, Any]:
    state = selected_state_dict(model)
    tensors = {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        for name, value in sorted(state.items())
    }
    return {
        "schema": "cad_vla_flow.direct_skeleton_pretrain_state.v1",
        "parameter_prefixes": list(SKELETON_PRETRAIN_PARAMETER_PREFIXES),
        "parameter_names": list(SKELETON_PRETRAIN_PARAMETER_NAMES),
        "tensors": tensors,
        "sha256": canonical_sha256(tensors),
    }


def validate_and_load_selected_state(
    model: torch.nn.Module,
    payload: Mapping[str, Any],
) -> tuple[int, str]:
    if payload.get("schema") != SKELETON_PRETRAIN_CHECKPOINT_SCHEMA:
        raise ValueError("Skeleton warm-start checkpoint schema differs")
    expected_contract = selected_state_contract(model)
    if payload.get("selected_state_contract") != expected_contract:
        raise ValueError("Skeleton warm-start tensor contract differs")
    source = payload.get("model")
    if not isinstance(source, Mapping):
        raise ValueError("Skeleton warm-start checkpoint has no model state")
    expected_names = set(expected_contract["tensors"])
    if set(source) != expected_names:
        raise ValueError("Skeleton warm-start state violates the tensor whitelist")
    current = model.state_dict()
    for name in sorted(expected_names):
        value = source[name]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Skeleton state {name!r} is not a tensor")
        if value.shape != current[name].shape or value.dtype != current[name].dtype:
            raise ValueError(f"Skeleton state {name!r} shape or dtype differs")
        current[name] = value
    model.load_state_dict(current, strict=True)
    return len(expected_names), str(expected_contract["sha256"])
