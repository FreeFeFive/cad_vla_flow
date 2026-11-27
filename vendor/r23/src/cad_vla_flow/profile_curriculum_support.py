"""Pure helpers for the four-stage Profile FSQ curriculum.

This module intentionally has no project or CUDA imports.  It is used by the
trainer, the progress monitor and the small contract test suite.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


CURRICULUM_SCHEMA = "cad_vla_flow.profile_fsq_curriculum.v2"
CURRICULUM_CHECKPOINT_SCHEMA = (
    "cad_vla_flow.profile_fsq_curriculum_checkpoint.v2"
)
TRAINING_STATE_CHECKPOINT_SCHEMA = (
    "cad_vla_flow.profile_curriculum_training_state_checkpoint.v1"
)
PHASE_BOOTSTRAP = "joint_bootstrap"
PHASE_FSQ = "profile_fsq_focus"
PHASE_PROFILE = "profile_focus"
PHASE_JOINT = "joint_finetune"
PHASE_NAMES = (PHASE_BOOTSTRAP, PHASE_FSQ, PHASE_PROFILE, PHASE_JOINT)

_PROFILE_ONLY_ZERO_WEIGHTS = (
    "skeleton_action",
    "action",
    "skeleton_state",
    "skeleton_delta",
    "parameter",
    "distance",
    "full_state",
    "full_delta",
)


@dataclass(frozen=True)
class Phase:
    index: int
    name: str
    start_step: int
    end_step: int
    lr_scale: float

    @property
    def steps(self) -> int:
        return self.end_step - self.start_step


def _positive_int(value: Any, *, label: str) -> int:
    result = int(value)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def normalise_schedule(training: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact, closed four-phase schedule accepted by the trainer."""

    raw = training.get("profile_curriculum")
    if not isinstance(raw, Mapping):
        raise ValueError("training.profile_curriculum must be a mapping")
    if raw.get("schema") != CURRICULUM_SCHEMA:
        raise ValueError(
            "training.profile_curriculum.schema must be "
            f"{CURRICULUM_SCHEMA!r}"
        )
    bootstrap = _positive_int(raw.get("joint_bootstrap_steps"), label="joint_bootstrap_steps")
    fsq_focus = _positive_int(
        raw.get("profile_fsq_focus_steps"),
        label="profile_fsq_focus_steps",
    )
    warmup = _positive_int(raw.get("profile_focus_steps"), label="profile_focus_steps")
    joint = _positive_int(raw.get("joint_finetune_steps"), label="joint_finetune_steps")
    bootstrap_lr_scale = float(raw.get("joint_bootstrap_lr_scale", 1.0))
    fsq_lr_scale = float(raw.get("profile_fsq_focus_lr_scale", 0.5))
    profile_lr_scale = float(raw.get("profile_focus_lr_scale", 0.5))
    joint_lr_scale = float(raw.get("joint_finetune_lr_scale", 1.0))
    for label, value in (
        ("joint_bootstrap_lr_scale", bootstrap_lr_scale),
        ("profile_fsq_focus_lr_scale", fsq_lr_scale),
        ("profile_focus_lr_scale", profile_lr_scale),
        ("joint_finetune_lr_scale", joint_lr_scale),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} must be finite and positive")
    restore_best = raw.get("restore_best_profile_before_joint", True)
    restore_best_fsq = raw.get("restore_best_fsq_before_profile", True)
    if not isinstance(restore_best, bool) or not isinstance(
        restore_best_fsq, bool
    ):
        raise ValueError("curriculum restore flags must be boolean")
    return {
        "schema": CURRICULUM_SCHEMA,
        "joint_bootstrap_steps": bootstrap,
        "profile_fsq_focus_steps": fsq_focus,
        "profile_focus_steps": warmup,
        "joint_finetune_steps": joint,
        "joint_bootstrap_lr_scale": bootstrap_lr_scale,
        "profile_fsq_focus_lr_scale": fsq_lr_scale,
        "profile_focus_lr_scale": profile_lr_scale,
        "joint_finetune_lr_scale": joint_lr_scale,
        "restore_best_profile_before_joint": restore_best,
        "restore_best_fsq_before_profile": restore_best_fsq,
        "fsq_trainable_namespace": "profile_flow.geometry_code_flow.*",
        "profile_trainable_namespace": "profile_flow.*",
        "joint_trainable_policy": "restore_model_baseline_requires_grad",
        "optimizer_policy": (
            "audited_adamw_parameter_groups_preserve_moments_except_scoped_best_restore"
        ),
        "profile_conditioning_policy": (
            "clean_bootstrap_then_hashed_scheduled_student_and_corrupted_parents"
        ),
        "profile_best_restore_policy": (
            "profile_flow_state_only_clear_profile_optimizer_preserve_rng_and_data_cursor"
        ),
        "fsq_best_restore_policy": (
            "geometry_code_flow_state_only_clear_fsq_optimizer_preserve_rng_and_data_cursor"
        ),
    }


def schedule_sha256(schedule: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(schedule),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def phases(schedule: Mapping[str, Any]) -> tuple[Phase, Phase, Phase, Phase]:
    bootstrap = int(schedule["joint_bootstrap_steps"])
    fsq_focus = int(schedule["profile_fsq_focus_steps"])
    warmup = int(schedule["profile_focus_steps"])
    joint = int(schedule["joint_finetune_steps"])
    first = Phase(0, PHASE_BOOTSTRAP, 0, bootstrap, float(schedule["joint_bootstrap_lr_scale"]))
    second = Phase(
        1,
        PHASE_FSQ,
        bootstrap,
        bootstrap + fsq_focus,
        float(schedule["profile_fsq_focus_lr_scale"]),
    )
    third = Phase(
        2,
        PHASE_PROFILE,
        bootstrap + fsq_focus,
        bootstrap + fsq_focus + warmup,
        float(schedule["profile_focus_lr_scale"]),
    )
    fourth = Phase(
        3,
        PHASE_JOINT,
        bootstrap + fsq_focus + warmup,
        bootstrap + fsq_focus + warmup + joint,
        float(schedule["joint_finetune_lr_scale"]),
    )
    return first, second, third, fourth


def phase_for_completed_step(schedule: Mapping[str, Any], completed_step: int) -> Phase:
    """Resolve the phase that owns the *next* update after completed_step."""

    if completed_step < 0:
        raise ValueError("completed_step cannot be negative")
    all_phases = phases(schedule)
    for phase in all_phases:
        if completed_step < phase.end_step:
            return phase
    return all_phases[-1]


def phase_for_update(schedule: Mapping[str, Any], update_step: int) -> Phase:
    if update_step <= 0:
        raise ValueError("update_step must be positive")
    return phase_for_completed_step(schedule, update_step - 1)


def total_steps(schedule: Mapping[str, Any]) -> int:
    return phases(schedule)[-1].end_step


def phase_progress(phase: Phase, completed_step: int) -> tuple[int, float]:
    completed = min(max(completed_step - phase.start_step, 0), phase.steps)
    return completed, completed / phase.steps


def phase_loss_config(
    base_loss: Mapping[str, Any],
    phase_name: str,
    profile_fsq_training: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result = dict(base_loss)
    fsq = dict(profile_fsq_training or {})
    enabled = bool(fsq.get("enabled", False))
    if enabled:
        result["profile_fsq_training"] = fsq
    if phase_name == PHASE_FSQ:
        if not enabled:
            raise ValueError("Profile FSQ focus requires its training contract")
        for key in _PROFILE_ONLY_ZERO_WEIGHTS:
            result[key] = 0.0
        result.update(
            {
                "profile": 1.0,
                "profile_topology_weight": 0.0,
                "profile_geometry_weight": 1.0,
                "geometry_fsq_weight": float(
                    fsq["focus_geometry_fsq_weight"]
                ),
                "geometry_residual_weight": 0.0,
                "cell_consistency_weight": 0.0,
            }
        )
    elif phase_name == PHASE_PROFILE:
        for key in _PROFILE_ONLY_ZERO_WEIGHTS:
            result[key] = 0.0
        result["profile"] = 1.0
        if enabled:
            result["geometry_fsq_weight"] = float(
                fsq["profile_geometry_fsq_weight"]
            )
    elif phase_name in {PHASE_BOOTSTRAP, PHASE_JOINT}:
        if enabled:
            result["geometry_fsq_weight"] = float(
                fsq["joint_geometry_fsq_weight"]
            )
    else:
        raise ValueError(f"unsupported curriculum phase {phase_name!r}")
    return result


def profile_fsq_validation_weights() -> dict[str, float]:
    """Lower-is-better score for selecting the FSQ-focus model."""

    return {
        "val/loss_profile_geometry_fsq_code": 1.0,
        "val/profile_geometry_fsq_mean_abs_bin_error_fraction": 32.0,
        "val/profile_geometry_fsq_reference_far_error_rate": 1.0,
    }


def profile_validation_weights() -> dict[str, float]:
    """Lower-is-better score for selecting the Profile-focus model."""

    return {
        "val/loss_profile_topology": 1.0,
        "val/loss_profile_geometry_fsq_code": 1.0,
        "val/loss_profile_geometry_clean_endpoint": 2.0,
        "val/loss_profile_geometry_rollout_endpoint": 2.0,
        "val/loss_profile_geometry_clean_shape": 3.0,
        "val/loss_profile_geometry_rollout_shape": 3.0,
    }


def weighted_validation_score(
    validation: Mapping[str, float], weights: Mapping[str, float]
) -> float:
    if not weights:
        raise ValueError("validation weights cannot be empty")
    missing = sorted(key for key in weights if key not in validation)
    if missing:
        raise KeyError(f"validation metrics are missing: {missing}")
    denominator = 0.0
    numerator = 0.0
    for key, raw_weight in weights.items():
        weight = float(raw_weight)
        value = float(validation[key])
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"invalid validation weight for {key}: {weight}")
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite validation metric {key}: {value}")
        denominator += weight
        numerator += weight * value
    if denominator <= 0.0:
        raise ValueError("validation weights must contain a positive value")
    return numerator / denominator


def validate_baseline_trainability(
    named_flags: Sequence[tuple[str, bool]],
) -> None:
    flags = dict(named_flags)
    profile = [name for name, enabled in flags.items() if enabled and name.startswith("profile_flow.")]
    joint = [name for name, enabled in flags.items() if enabled]
    if not profile:
        raise ValueError("baseline model exposes no trainable profile_flow parameters")
    if not joint:
        raise ValueError("baseline model exposes no trainable parameters")


def trainability_for_phase(
    named_flags: Sequence[tuple[str, bool]], phase_name: str
) -> dict[str, bool]:
    baseline = dict(named_flags)
    validate_baseline_trainability(tuple(baseline.items()))
    if phase_name == PHASE_FSQ:
        return {
            name: bool(
                enabled
                and name.startswith("profile_flow.geometry_code_flow.")
            )
            for name, enabled in baseline.items()
        }
    if phase_name == PHASE_PROFILE:
        return {
            name: bool(enabled and name.startswith("profile_flow."))
            for name, enabled in baseline.items()
        }
    if phase_name in {PHASE_BOOTSTRAP, PHASE_JOINT}:
        return baseline
    raise ValueError(f"unsupported curriculum phase {phase_name!r}")


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0.0:
        return "calculating"
    remaining = int(round(seconds))
    days, remaining = divmod(remaining, 86400)
    hours, remaining = divmod(remaining, 3600)
    minutes, seconds_i = divmod(remaining, 60)
    prefix = f"{days}d " if days else ""
    return f"{prefix}{hours:02d}:{minutes:02d}:{seconds_i:02d}"
