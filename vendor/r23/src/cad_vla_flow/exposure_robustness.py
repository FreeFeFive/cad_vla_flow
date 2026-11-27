"""Contracts and pure helpers for exposure-robust causal training.

The production model remains teacher-forced unless this contract is explicitly
enabled.  A linear curriculum then introduces model-generated parents and
small, executable-schema-preserving perturbations after the clean bootstrap.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch


EXPOSURE_ROBUSTNESS_SCHEMA = "cad_vla_flow.exposure_robustness.v1"
DAGGER_REPLAY_SCHEMA = "cad_vla_flow.dagger_replay.v1"


def _probability(value: Any, *, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} must be finite and in [0,1]")
    return result


def _nonnegative(value: Any, *, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


def _positive_int(value: Any, *, label: str) -> int:
    result = int(value)
    if isinstance(value, bool) or result <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return result


def normalise_exposure_config(training: Mapping[str, Any]) -> dict[str, Any]:
    raw = training.get("exposure_robustness")
    if raw is None:
        return {
            "schema": EXPOSURE_ROBUSTNESS_SCHEMA,
            "enabled": False,
        }
    if not isinstance(raw, Mapping):
        raise ValueError("training.exposure_robustness must be a mapping")
    if raw.get("schema") != EXPOSURE_ROBUSTNESS_SCHEMA:
        raise ValueError(
            "training.exposure_robustness.schema must be "
            f"{EXPOSURE_ROBUSTNESS_SCHEMA!r}"
        )
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.exposure_robustness.enabled must be boolean")
    if not enabled:
        return {
            "schema": EXPOSURE_ROBUSTNESS_SCHEMA,
            "enabled": False,
        }

    sampling_raw = raw.get("student_sampling") or {}
    if not isinstance(sampling_raw, Mapping):
        raise ValueError("exposure student_sampling must be a mapping")
    result = {
        "schema": EXPOSURE_ROBUSTNESS_SCHEMA,
        "enabled": True,
        "start_step": max(int(raw.get("start_step", 0)), 0),
        "ramp_steps": _positive_int(
            raw.get("ramp_steps", 1), label="exposure ramp_steps"
        ),
        "student_update_interval": _positive_int(
            raw.get("student_update_interval", 2),
            label="exposure student_update_interval",
        ),
        "max_skeleton_student_probability": _probability(
            raw.get("max_skeleton_student_probability", 0.35),
            label="max_skeleton_student_probability",
        ),
        "max_profile_student_probability": _probability(
            raw.get("max_profile_student_probability", 0.25),
            label="max_profile_student_probability",
        ),
        "max_parameter_parent_probability": _probability(
            raw.get("max_parameter_parent_probability", 0.25),
            label="max_parameter_parent_probability",
        ),
        "max_categorical_corruption_probability": _probability(
            raw.get("max_categorical_corruption_probability", 0.08),
            label="max_categorical_corruption_probability",
        ),
        "max_context_noise_std": _nonnegative(
            raw.get("max_context_noise_std", 0.03),
            label="max_context_noise_std",
        ),
        "verifier_ranking_weight": _nonnegative(
            raw.get("verifier_ranking_weight", 0.25),
            label="verifier_ranking_weight",
        ),
        "verifier_ranking_margin": _nonnegative(
            raw.get("verifier_ranking_margin", 0.02),
            label="verifier_ranking_margin",
        ),
        "student_sampling": {
            "skeleton_steps": _positive_int(
                sampling_raw.get("skeleton_steps", 4),
                label="student_sampling.skeleton_steps",
            ),
            "profile_topology_steps": _positive_int(
                sampling_raw.get("profile_topology_steps", 4),
                label="student_sampling.profile_topology_steps",
            ),
            "profile_geometry_fsq_steps": _positive_int(
                sampling_raw.get("profile_geometry_fsq_steps", 4),
                label="student_sampling.profile_geometry_fsq_steps",
            ),
            "profile_geometry_residual_steps": _positive_int(
                sampling_raw.get("profile_geometry_residual_steps", 4),
                label="student_sampling.profile_geometry_residual_steps",
            ),
            "parameter_steps": _positive_int(
                sampling_raw.get("parameter_steps", 4),
                label="student_sampling.parameter_steps",
            ),
            "distance_steps": _positive_int(
                sampling_raw.get("distance_steps", 4),
                label="student_sampling.distance_steps",
            ),
            "temperature": max(
                _nonnegative(
                    sampling_raw.get("temperature", 0.8),
                    label="student_sampling.temperature",
                ),
                1.0e-4,
            ),
        },
        "distance_residual_parent_policy": (
            "keep_gt_fsq_bin_allow_noisy_upstream_context"
        ),
        "full_verifier_student_policy": (
            "contrastive_ranking_only_no_fake_next_state_supervision"
        ),
    }
    return result


def exposure_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def exposure_for_step(
    config: Mapping[str, Any],
    *,
    step: int,
) -> dict[str, Any]:
    if not bool(config.get("enabled", False)):
        return {
            "schema": EXPOSURE_ROBUSTNESS_SCHEMA,
            "enabled": False,
            "global_step": int(step),
        }
    start = int(config["start_step"])
    ramp = int(config["ramp_steps"])
    fraction = min(max((int(step) - start) / float(ramp), 0.0), 1.0)
    student_update = int(step) % int(config["student_update_interval"]) == 0
    student_fraction = fraction if student_update else 0.0
    return {
        "schema": EXPOSURE_ROBUSTNESS_SCHEMA,
        "enabled": fraction > 0.0,
        "global_step": int(step),
        "schedule_fraction": fraction,
        "student_update": student_update,
        "skeleton_student_probability": (
            student_fraction
            * float(config["max_skeleton_student_probability"])
        ),
        "profile_student_probability": (
            student_fraction
            * float(config["max_profile_student_probability"])
        ),
        "parameter_parent_probability": (
            student_fraction
            * float(config["max_parameter_parent_probability"])
        ),
        "categorical_corruption_probability": (
            fraction
            * float(config["max_categorical_corruption_probability"])
        ),
        "context_noise_std": (
            fraction * float(config["max_context_noise_std"])
        ),
        "verifier_ranking_weight": (
            student_fraction * float(config["verifier_ranking_weight"])
        ),
        "verifier_ranking_margin": float(config["verifier_ranking_margin"]),
        "student_sampling": dict(config["student_sampling"]),
        "distance_residual_parent_policy": config[
            "distance_residual_parent_policy"
        ],
        "full_verifier_student_policy": config[
            "full_verifier_student_policy"
        ],
    }


def mix_rows(
    clean: torch.Tensor,
    student: torch.Tensor,
    probability: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if clean.shape != student.shape or clean.ndim < 1:
        raise ValueError("clean/student tensors must have the same batched shape")
    chosen = torch.rand(clean.shape[0], device=clean.device) < float(probability)
    view = chosen.reshape((chosen.shape[0],) + (1,) * (clean.ndim - 1))
    return torch.where(view, student, clean), chosen


def sample_alternative_from_mask(
    clean: torch.Tensor,
    allowed_mask: torch.Tensor,
) -> torch.Tensor:
    """Sample a legal class other than clean whenever an alternative exists."""

    if clean.ndim != 1 or allowed_mask.ndim != 2:
        raise ValueError("clean must be [batch] and allowed_mask [batch,class]")
    if allowed_mask.shape[0] != clean.shape[0]:
        raise ValueError("allowed mask batch differs from clean")
    rows = torch.arange(clean.shape[0], device=clean.device)
    if not allowed_mask[rows, clean].all():
        raise ValueError("clean class is forbidden by allowed_mask")
    alternatives = allowed_mask.bool().clone()
    alternatives[rows, clean] = False
    has_alternative = alternatives.any(dim=1)
    distribution = alternatives.float()
    distribution[~has_alternative] = allowed_mask[~has_alternative].float()
    sampled = torch.multinomial(distribution, 1).squeeze(1)
    return torch.where(has_alternative, sampled, clean)


def add_context_noise(value: torch.Tensor, std: float) -> torch.Tensor:
    scale = float(std)
    if scale <= 0.0:
        return value
    return value + torch.randn_like(value) * scale


def load_dagger_replay(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != DAGGER_REPLAY_SCHEMA:
        raise ValueError(f"invalid DAgger replay manifest: {path}")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("DAgger replay entries must be a list")
    return payload


def _dataset_sample_ids(dataset: Any) -> list[str]:
    base = getattr(dataset, "base", None)
    rows = getattr(base, "rows", None)
    if not isinstance(rows, Sequence) or len(rows) != len(dataset):
        raise ValueError("dataset does not expose a stable base.rows table")
    result: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"dataset row {index} is not a mapping")
        sample_id = str(row.get("sample_id") or row.get("transition_id") or "")
        if not sample_id:
            raise ValueError(f"dataset row {index} has no sample_id")
        result.append(sample_id)
    if len(set(result)) != len(result):
        raise ValueError("dataset sample_id values are not unique")
    return result


def dagger_sample_weights(
    dataset: Any,
    replay: Mapping[str, Any],
    *,
    requested_weight: float,
    maximum_fraction: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    weight = max(float(requested_weight), 1.0)
    fraction = _probability(maximum_fraction, label="dagger maximum_fraction")
    if fraction <= 0.0:
        raise ValueError("dagger maximum_fraction must be positive")
    sample_ids = _dataset_sample_ids(dataset)
    index_by_id = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    hard_ids = {
        str(entry.get("sample_id"))
        for entry in replay.get("entries", [])
        if isinstance(entry, Mapping) and str(entry.get("sample_id") or "")
    }
    unknown = sorted(hard_ids - set(index_by_id))
    if unknown:
        raise ValueError(
            "DAgger replay contains sample ids outside the bound train split: "
            + ", ".join(unknown[:8])
        )
    hard_count = len(hard_ids)
    if hard_count == 0:
        return torch.ones(len(dataset), dtype=torch.double), {
            "enabled": False,
            "reason": "empty_replay",
            "hard_rows": 0,
        }
    other_count = len(dataset) - hard_count
    if other_count > 0 and fraction < 1.0:
        cap = fraction * other_count / ((1.0 - fraction) * hard_count)
        weight = min(weight, max(cap, 1.0))
    values = torch.ones(len(dataset), dtype=torch.double)
    for sample_id in hard_ids:
        values[index_by_id[sample_id]] = weight
    expected_fraction = float(values[values.gt(1.0)].sum() / values.sum())
    return values, {
        "enabled": True,
        "hard_rows": hard_count,
        "train_rows": len(dataset),
        "effective_hard_weight": weight,
        "expected_replay_fraction": expected_fraction,
    }


__all__ = [
    "DAGGER_REPLAY_SCHEMA",
    "EXPOSURE_ROBUSTNESS_SCHEMA",
    "add_context_noise",
    "dagger_sample_weights",
    "exposure_config_sha256",
    "exposure_for_step",
    "load_dagger_replay",
    "mix_rows",
    "normalise_exposure_config",
    "sample_alternative_from_mask",
]
