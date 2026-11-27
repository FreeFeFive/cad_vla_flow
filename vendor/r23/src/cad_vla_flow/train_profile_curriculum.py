"""Train CAD-VLA-FLOW with dedicated FSQ and exposure-robust stages.

This is an additive production trainer for the R4 causal Profile model.  It
keeps the signed canonical dataset admission and every production checkpoint
contract intact.  The only training-policy change is explicit and hashed:

1. jointly bootstrap the geometry, action and state context;
2. freeze non-Profile modules and update ``profile_flow``;
3. restore the selected Profile weights, restore the model's original
   trainability and continue with the unmodified production loss objective.

The Profile-focus best checkpoint is not deployable. ``best.pt`` is produced only by
joint validation and retains the normal R4 Profile checkpoint schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from cad_foundation.training.train_cad_vla import load_config, resolve_path
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

from cad_vla_flow import train as production_train
from cad_vla_flow.action_contract import ActionSpace
from cad_vla_flow.canonical_dataset import canonical_sha256, validate_admission_contract
from cad_vla_flow.check_profile_capacity import validate_configured_capacity
from cad_vla_flow.curve_contract import (
    configured_curve_replacement,
    configured_profile_curve_types,
)
from cad_vla_flow.dataset import flow_matching_collate
from cad_vla_flow.dataset_contract import (
    assert_dataset_contract_set,
    build_dataset_contract_set,
)
from cad_vla_flow.exposure_robustness import (
    dagger_sample_weights,
    exposure_config_sha256,
    exposure_for_step,
    load_dagger_replay,
    normalise_exposure_config,
)
from cad_vla_flow.parameter_contract import Direction
from cad_vla_flow.optimizer_policy import (
    apply_group_learning_rates,
    build_adamw_parameter_groups,
    normalise_pretrained_parameter_groups,
    pretrained_parameter_groups_sha256,
    suppress_frozen_pretrained_gradients,
)
from cad_vla_flow.profile_geometry_contract import validate_profile_training_objective
from cad_vla_flow.profile_fsq_training import (
    authoritative_dataset_rows,
    combine_sample_weights,
    normalise_profile_fsq_training,
    profile_fsq_training_sha256,
    source_balanced_weights,
)
from cad_vla_flow.recall_set_training import normalise_recall_set_training
from cad_vla_flow.self_recovery import (
    normalise_self_recovery,
    self_recovery_sha256,
)
from cad_vla_flow.profile_fsq_quantizer_migration import (
    assert_q128_q64_model_config,
    migrate_q128_state_to_q64,
    normalise_profile_fsq_migration,
    profile_fsq_migration_sha256,
)
from cad_vla_flow.skeleton_pretrain_contract import (
    SKELETON_WARM_START_SCHEMA,
    assert_skeleton_warm_start_action_space,
    assert_skeleton_warm_start_model_config,
    validate_and_load_selected_state,
)

from profile_curriculum_support import (
    CURRICULUM_CHECKPOINT_SCHEMA,
    PHASE_FSQ,
    PHASE_JOINT,
    PHASE_NAMES,
    PHASE_PROFILE,
    Phase,
    format_duration,
    normalise_schedule,
    phase_for_completed_step,
    phase_for_update,
    phase_loss_config,
    phase_progress,
    profile_validation_weights,
    profile_fsq_validation_weights,
    schedule_sha256,
    total_steps,
    trainability_for_phase,
    validate_baseline_trainability,
    weighted_validation_score,
)


EXPECTED_R4_TRAIN_SHA256 = (
    "e8838e7427dcc628935daf2ef72e1aa2400822d246050a81be5ed16459f0ac0a"
)
BEST_PROFILE_SCHEMA = "cad_vla_flow.profile_curriculum_best_profile.v1"
BEST_JOINT_SCHEMA = "cad_vla_flow.profile_curriculum_best_joint.v1"
SUMMARY_SCHEMA = "cad_vla_flow.profile_curriculum_training_summary.v1"
TRAINING_STATE_CHECKPOINT_SCHEMA = (
    "cad_vla_flow.profile_curriculum_training_state_checkpoint.v1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_r4_train_module() -> None:
    path = Path(production_train.__file__).resolve()
    digest = _file_sha256(path)
    if digest != EXPECTED_R4_TRAIN_SHA256:
        raise RuntimeError(
            "profile curriculum requires the exact audited R4 train module: "
            f"path={path}, sha256={digest}, expected={EXPECTED_R4_TRAIN_SHA256}"
        )


def _dataset_admission_identity(value: Mapping[str, Any]) -> str:
    """Bind the admission bytes, not only its validated JSON payload."""

    digest = value.get("admission_file_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("validated admission is missing admission_file_sha256")
    return digest


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _nonfinite_json_numbers(value: Any, path: str = "$") -> list[str]:
    if isinstance(value, float):
        return [] if math.isfinite(value) else [f"{path}={value!r}"]
    if isinstance(value, Mapping):
        failures: list[str] = []
        for key, item in value.items():
            failures.extend(_nonfinite_json_numbers(item, f"{path}.{key}"))
        return failures
    if isinstance(value, (list, tuple)):
        failures = []
        for index, item in enumerate(value):
            failures.extend(_nonfinite_json_numbers(item, f"{path}[{index}]"))
        return failures
    return []


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    nonfinite = _nonfinite_json_numbers(value)
    if nonfinite:
        details = ", ".join(nonfinite[:16])
        if len(nonfinite) > 16:
            details += f", ... ({len(nonfinite)} total)"
        raise FloatingPointError(f"non-finite JSON metrics: {details}")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        stream.flush()


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(value: Mapping[str, Any]) -> None:
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.random.set_rng_state(value["torch_cpu"])
    cuda = value.get("torch_cuda")
    if cuda is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda)


def _checkpoint_rng_state(value: Mapping[str, Any]) -> dict[str, Any]:
    """Move RNG tensors to CPU so checkpointing does not pin CUDA storage."""

    result = dict(value)
    cpu_state = result.get("torch_cpu")
    if isinstance(cpu_state, torch.Tensor):
        result["torch_cpu"] = cpu_state.detach().cpu()
    cuda_states = result.get("torch_cuda")
    if isinstance(cuda_states, (list, tuple)):
        result["torch_cuda"] = [
            state.detach().cpu() if isinstance(state, torch.Tensor) else state
            for state in cuda_states
        ]
    return result


def _restore_profile_weights_only(
    model: torch.nn.Module, checkpoint_model: Mapping[str, Any]
) -> int:
    """Restore the selected Profile state without rewinding training time.

    The Profile-focus best may precede the phase boundary.  Restoring its full
    checkpoint would rewind Adam and RNG while leaving the global step and
    DataLoader cursor at the boundary, which is not a coherent trajectory.
    Only Profile parameters/buffers are therefore restored.  RNG state,
    non-Profile weights, global step and data position stay at the completed
    Profile boundary. The caller clears stale Adam moments for restored
    Profile parameters before the next joint update.
    """

    profile_flow = getattr(model, "profile_flow", None)
    if profile_flow is None:
        raise RuntimeError("Profile best restore requires model.profile_flow")
    prefix = "profile_flow."
    selected = {
        name[len(prefix) :]: value
        for name, value in checkpoint_model.items()
        if isinstance(name, str) and name.startswith(prefix)
    }
    expected = set(profile_flow.state_dict())
    actual = set(selected)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            "best Profile checkpoint state differs from current Profile module: "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )
    profile_flow.load_state_dict(selected, strict=True)
    return len(selected)


def _restore_fsq_weights_only(
    model: torch.nn.Module, checkpoint_model: Mapping[str, Any]
) -> int:
    profile_flow = getattr(model, "profile_flow", None)
    if profile_flow is None:
        raise RuntimeError("FSQ best restore requires model.profile_flow")
    module = profile_flow.geometry_code_flow
    prefix = "profile_flow.geometry_code_flow."
    selected = {
        name[len(prefix) :]: value
        for name, value in checkpoint_model.items()
        if isinstance(name, str) and name.startswith(prefix)
    }
    expected = set(module.state_dict())
    if set(selected) != expected:
        raise ValueError("best FSQ checkpoint state differs from current module")
    module.load_state_dict(selected, strict=True)
    return len(selected)


def _clear_profile_optimizer_state(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> int:
    """Discard Adam moments that belong to the pre-restore Profile weights."""

    profile_flow = getattr(model, "profile_flow", None)
    if profile_flow is None:
        raise RuntimeError("Profile optimizer reset requires model.profile_flow")
    cleared = 0
    for parameter in profile_flow.parameters():
        if parameter in optimizer.state:
            del optimizer.state[parameter]
            cleared += 1
    return cleared


def _clear_fsq_optimizer_state(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> int:
    profile_flow = getattr(model, "profile_flow", None)
    if profile_flow is None:
        raise RuntimeError("FSQ optimizer reset requires model.profile_flow")
    cleared = 0
    for parameter in profile_flow.geometry_code_flow.parameters():
        if parameter in optimizer.state:
            del optimizer.state[parameter]
            cleared += 1
    return cleared


def _baseline_digest(named_flags: tuple[tuple[str, bool], ...]) -> str:
    return canonical_sha256([[name, enabled] for name, enabled in named_flags])


def _apply_phase(
    model: torch.nn.Module,
    baseline: tuple[tuple[str, bool], ...],
    phase: Phase,
    optimizer: torch.optim.Optimizer,
    base_lr: float,
) -> dict[str, Any]:
    desired = trainability_for_phase(baseline, phase.name)
    by_name = dict(model.named_parameters())
    if set(by_name) != set(desired):
        raise RuntimeError("model parameter topology changed after curriculum initialisation")
    for name, parameter in by_name.items():
        parameter.requires_grad_(desired[name])
        if not desired[name]:
            parameter.grad = None
    if phase.name == PHASE_FSQ:
        model.eval()
        profile_flow = getattr(model, "profile_flow", None)
        if profile_flow is None:
            raise RuntimeError("Profile FSQ focus requires model.profile_flow")
        profile_flow.geometry_code_flow.train()
    elif phase.name == PHASE_PROFILE:
        model.eval()
        profile_flow = getattr(model, "profile_flow", None)
        if profile_flow is None:
            raise RuntimeError("Profile focus requires model.profile_flow")
        profile_flow.train()
    else:
        model.train()
    lr = float(base_lr) * phase.lr_scale
    for group in optimizer.param_groups:
        group["lr"] = lr * float(group.get("lr_multiplier", 1.0))
    trainable_names = sorted(name for name, enabled in desired.items() if enabled)
    profile_names = [name for name in trainable_names if name.startswith("profile_flow.")]
    fsq_names = [
        name
        for name in trainable_names
        if name.startswith("profile_flow.geometry_code_flow.")
    ]
    if phase.name == PHASE_FSQ and len(fsq_names) != len(trainable_names):
        raise AssertionError("non-FSQ parameter became trainable during FSQ focus")
    if phase.name == PHASE_PROFILE and len(profile_names) != len(trainable_names):
        raise AssertionError("non-Profile parameter became trainable during Profile focus")
    return {
        "phase": phase.name,
        "lr": lr,
        "optimizer_group_lrs": {
            str(group.get("group_name", f"group_{index}")): float(group["lr"])
            for index, group in enumerate(optimizer.param_groups)
        },
        "trainable_parameter_tensors": len(trainable_names),
        "trainable_parameters": sum(by_name[name].numel() for name in trainable_names),
        "profile_trainable_parameter_tensors": len(profile_names),
        "profile_trainable_parameters": sum(by_name[name].numel() for name in profile_names),
        "fsq_trainable_parameter_tensors": len(fsq_names),
        "fsq_trainable_parameters": sum(
            by_name[name].numel() for name in fsq_names
        ),
        "non_profile_modules_training": sorted(
            name
            for name, module in model.named_modules()
            if name and not name.startswith("profile_flow") and module.training
        ),
    }


def _tensorboard_writer(run_dir: Path, training: Mapping[str, Any]):
    cfg = training.get("tensorboard") or {}
    enabled = bool(cfg.get("enabled", True))
    required = bool(cfg.get("required", False))
    if not enabled:
        return None, "disabled"
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:  # pragma: no cover - depends on server extras
        if required:
            raise RuntimeError("TensorBoard was required but is unavailable") from exc
        return None, f"unavailable:{type(exc).__name__}:{exc}"
    return SummaryWriter(log_dir=str(run_dir / "tensorboard")), "enabled"


def _write_tensorboard(writer: Any, record: Mapping[str, Any], step: int) -> None:
    if writer is None:
        return
    phase_name = str(record.get("phase", "unknown"))
    for key, raw in record.items():
        if key in {"event", "phase", "schema"} or isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
            writer.add_scalar(key, float(raw), step)
    writer.add_text("curriculum/phase", phase_name, step)
    writer.flush()


def _make_train_loader(
    dataset: Any,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    seed: int,
    epoch: int,
    sample_weights: torch.Tensor | None = None,
    effective_sample_count: int | None = None,
) -> DataLoader:
    dataset.set_epoch(epoch)
    generator = torch.Generator()
    generator.manual_seed(int(seed) + 1_000_003 * int(epoch))
    sampler = None
    if sample_weights is not None:
        if sample_weights.shape != (len(dataset),):
            raise ValueError("DAgger sample weights differ from dataset length")
        sample_count = (
            len(dataset)
            if effective_sample_count is None
            else int(effective_sample_count)
        )
        if sample_count <= 0:
            raise ValueError("effective sample count must be positive")
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=sample_count,
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        generator=generator if sampler is None else None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=flow_matching_collate,
        drop_last=True,
        persistent_workers=False,
    )


def _capacity_data_subset(
    training: Mapping[str, Any], dataset_length: int
) -> tuple[list[int] | None, dict[str, Any]]:
    raw = training.get("capacity_data_subset")
    if raw is None:
        return None, {
            "schema": "cad_vla_flow.capacity_data_subset.v1",
            "enabled": False,
            "effective_rows": int(dataset_length),
        }
    if not isinstance(raw, Mapping):
        raise ValueError("training.capacity_data_subset must be a mapping")
    if raw.get("schema") != "cad_vla_flow.capacity_data_subset.v1":
        raise ValueError("capacity-data subset schema is invalid")
    if raw.get("enabled") is not True:
        raise ValueError("configured capacity-data subset must be enabled")
    values = raw.get("indices")
    if not isinstance(values, list) or not values:
        raise ValueError("capacity-data subset indices must be a non-empty list")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError("capacity-data subset indices must be integers")
    indices = [int(value) for value in values]
    if len(set(indices)) != len(indices):
        raise ValueError("capacity-data subset indices must be unique")
    if min(indices) < 0 or max(indices) >= int(dataset_length):
        raise ValueError("capacity-data subset index is outside the train manifest")
    requested_rows = int(raw.get("effective_rows", -1))
    if requested_rows != len(indices):
        raise ValueError("capacity-data subset effective_rows differs from indices")
    encoded = json.dumps(indices, separators=(",", ":")).encode("ascii")
    digest = hashlib.sha256(encoded).hexdigest()
    if raw.get("indices_sha256") != digest:
        raise ValueError("capacity-data subset indices digest differs")
    return indices, {
        "schema": "cad_vla_flow.capacity_data_subset.v1",
        "enabled": True,
        "effective_rows": len(indices),
        "indices_sha256": digest,
        "selection_policy": str(raw.get("selection_policy", "unspecified")),
        "seed": int(raw.get("seed", 0)),
        "strata": dict(raw.get("strata") or {}),
    }


def _validate_profile_fsq_migration_contract(
    metadata: Mapping[str, Any],
    current: Mapping[str, Any],
    current_digest: str,
) -> None:
    if metadata.get("profile_fsq_quantizer_migration") != dict(current):
        raise ValueError(
            "resume checkpoint/current Profile FSQ migration contracts differ"
        )
    if metadata.get("profile_fsq_quantizer_migration_sha256") != current_digest:
        raise ValueError("resume checkpoint Profile FSQ migration digest differs")


def _validate_resume(
    payload: Mapping[str, Any],
    *,
    schedule: Mapping[str, Any],
    baseline: tuple[tuple[str, bool], ...],
    dataset_contracts: Mapping[str, Any],
    dataset_admission: Mapping[str, Any],
    action_space: ActionSpace,
    distance_fsq: Any,
    parameter_execution_contract: Any,
    profile_enabled: bool,
    base_loss: Mapping[str, Any],
    config: Mapping[str, Any],
    model: torch.nn.Module,
    exposure_contract: Mapping[str, Any],
    self_recovery_contract: Mapping[str, Any],
    self_recovery_digest: str,
    profile_fsq_contract: Mapping[str, Any],
    profile_fsq_migration: Mapping[str, Any],
    profile_fsq_migration_digest: str,
    dagger_contract: Mapping[str, Any],
    source_balance_contract: Mapping[str, Any],
    initialization_contract: Mapping[str, Any],
    optimizer_group_contract: Mapping[str, Any],
    optimizer_group_digest: str,
) -> dict[str, Any]:
    metadata = payload.get("profile_curriculum")
    if not isinstance(metadata, Mapping):
        raise ValueError("resume checkpoint has no Profile curriculum contract")
    deployment_ready = metadata.get("deployment_ready")
    if not isinstance(deployment_ready, bool):
        raise ValueError("resume checkpoint has no explicit deployment_ready flag")
    if deployment_ready:
        raise ValueError(
            "deployment best.pt/final.pt cannot resume curriculum training; "
            "use the curriculum-only latest.pt training-state checkpoint"
        )
    if payload.get("schema") != TRAINING_STATE_CHECKPOINT_SCHEMA:
        raise ValueError("resume checkpoint has wrong curriculum training-state schema")
    assert_dataset_contract_set(payload.get("dataset_contracts"), dataset_contracts)
    if payload.get("dataset_admission") != dataset_admission:
        raise ValueError("resume checkpoint/current canonical admission differ")
    if metadata.get("dataset_admission_file_sha256") != _dataset_admission_identity(
        dataset_admission
    ):
        raise ValueError("resume checkpoint/current admission file bytes differ")
    production_train._validate_resume_causal_contracts(
        dict(payload),
        action_space=action_space,
        distance_fsq=distance_fsq,
        parameter_execution_contract=parameter_execution_contract,
        profile_enabled=profile_enabled,
        profile_geometry_fsq_config=(
            model.profile_flow.geometry_fsq.to_dict()  # type: ignore[attr-defined]
            if profile_enabled
            else None
        ),
    )
    production_train._validate_resume_profile_normalization(
        dict(payload), profile_enabled=profile_enabled
    )
    production_train._validate_resume_cad_length_quantization(
        dict(payload), profile_enabled=profile_enabled
    )
    production_train._validate_resume_profile_training_objective(
        dict(payload), loss_config=base_loss, profile_enabled=profile_enabled
    )
    current_capacity = model.profile_flow.capacity.__dict__  # type: ignore[attr-defined]
    if payload.get("profile_flow_capacity") != current_capacity:
        raise ValueError("resume checkpoint/current Profile capacities differ")
    if configured_profile_curve_types({"model": payload.get("model_config") or {}}) != (
        configured_profile_curve_types(config)
    ):
        raise ValueError("resume checkpoint/config curve contracts differ")
    if payload.get("profile_curve_replacement") != configured_curve_replacement(config).to_dict():
        raise ValueError("resume checkpoint/config curve replacement contracts differ")
    if metadata.get("schema") != CURRICULUM_CHECKPOINT_SCHEMA:
        raise ValueError("resume checkpoint has wrong Profile curriculum schema")
    expected_schedule_sha = schedule_sha256(schedule)
    if metadata.get("schedule") != schedule or metadata.get("schedule_sha256") != expected_schedule_sha:
        raise ValueError("resume checkpoint/current Profile curriculum schedules differ")
    if metadata.get("baseline_trainability_sha256") != _baseline_digest(baseline):
        raise ValueError("resume checkpoint/current model baseline trainability differs")
    if metadata.get("exposure_robustness") != dict(exposure_contract):
        raise ValueError("resume checkpoint/current exposure contracts differ")
    if metadata.get("exposure_robustness_sha256") != exposure_config_sha256(
        exposure_contract
    ):
        raise ValueError("resume checkpoint exposure digest differs")
    if metadata.get("self_recovery") != dict(self_recovery_contract):
        raise ValueError("resume checkpoint/current self-recovery contracts differ")
    if metadata.get("self_recovery_sha256") != self_recovery_digest:
        raise ValueError("resume checkpoint self-recovery digest differs")
    if metadata.get("profile_fsq_training") != dict(profile_fsq_contract):
        raise ValueError("resume checkpoint/current Profile FSQ contracts differ")
    if metadata.get("profile_fsq_training_sha256") != (
        profile_fsq_training_sha256(profile_fsq_contract)
    ):
        raise ValueError("resume checkpoint Profile FSQ digest differs")
    _validate_profile_fsq_migration_contract(
        metadata,
        profile_fsq_migration,
        profile_fsq_migration_digest,
    )
    if metadata.get("dagger_replay") != dict(dagger_contract):
        raise ValueError("resume checkpoint/current DAgger replay contracts differ")
    if metadata.get("source_balance") != dict(source_balance_contract):
        raise ValueError("resume checkpoint/current source balance differs")
    if metadata.get("initialization") != dict(initialization_contract):
        raise ValueError("resume checkpoint/current initialization contracts differ")
    if metadata.get("optimizer_parameter_groups") != dict(
        optimizer_group_contract
    ):
        raise ValueError("resume checkpoint/current optimizer group contracts differ")
    if metadata.get("optimizer_parameter_groups_sha256") != optimizer_group_digest:
        raise ValueError("resume checkpoint optimizer group digest differs")
    step = int(payload.get("step", -1))
    if int(metadata.get("completed_step", -2)) != step:
        raise ValueError("resume checkpoint step/curriculum completed_step differ")
    expected_next = phase_for_completed_step(schedule, step)
    if (
        metadata.get("next_phase") != expected_next.name
        or int(metadata.get("next_phase_index", -1)) != expected_next.index
    ):
        raise ValueError("resume checkpoint next-phase metadata differs from schedule")
    return dict(metadata)


def main() -> None:
    from cad_vla_flow.causal_model import CADFlowMatchingSmokeModel

    args = parse_args()
    _assert_r4_train_module()
    config_path = args.config.resolve()
    config = load_config(config_path)
    project_cfg = config.get("project") or {}
    if not bool(project_cfg.get("strict_production", False)):
        raise ValueError("curriculum trainer requires project.strict_production=true")
    if not bool(project_cfg.get("require_canonical_dataset_admission", False)):
        raise ValueError("curriculum trainer requires signed canonical admission")
    training = config["training"]
    schedule = normalise_schedule(training)
    schedule_digest = schedule_sha256(schedule)
    exposure_contract = normalise_exposure_config(training)
    exposure_digest = exposure_config_sha256(exposure_contract)
    profile_fsq_contract = normalise_profile_fsq_training(training)
    profile_fsq_digest = profile_fsq_training_sha256(profile_fsq_contract)
    recall_set_contract = normalise_recall_set_training(
        (config.get("loss") or {}).get("recall_set_training")
    )
    self_recovery_contract = normalise_self_recovery(
        (config.get("loss") or {}).get("self_recovery")
    )
    self_recovery_digest = self_recovery_sha256(self_recovery_contract)
    profile_fsq_migration = normalise_profile_fsq_migration(training)
    profile_fsq_migration_digest = profile_fsq_migration_sha256(
        profile_fsq_migration
    )
    maximum_steps = total_steps(schedule)
    if int(training.get("max_train_steps", maximum_steps)) != maximum_steps:
        raise ValueError("training.max_train_steps must equal the curriculum total")
    seed = int(training.get("seed", 20260805))
    production_train._seed_everything(seed)
    device = production_train._device(args.device)

    paths = config["paths"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    base_loss = config.get("loss") or {}
    validate_configured_capacity(config)
    validate_profile_training_objective(base_loss)
    if not bool((model_cfg.get("profile_flow") or {}).get("enabled", False)):
        raise ValueError("Profile curriculum requires model.profile_flow.enabled=true")
    if not bool(data_cfg.get("require_profile_target", False)):
        raise ValueError("Profile curriculum requires complete Profile targets")
    if str((model_cfg.get("sonata") or {}).get("backend", "")).lower() != "sonata":
        raise ValueError("strict production curriculum requires Sonata")

    run_dir = resolve_path(paths["run_dir"], config_path)
    if args.resume is None and run_dir.exists():
        # The launcher must materialise the generated config before this
        # process starts and may publish train.pid concurrently.  No training
        # artifact from an older run is allowed.
        allowed_launch_files = {
            config_path.name,
            "train.pid",
            "train.pid_starttime",
        }
        unexpected = sorted(
            child.name
            for child in run_dir.iterdir()
            if child.name not in allowed_launch_files
        )
        if unexpected:
            raise FileExistsError(
                f"new curriculum run directory contains stale artifacts: {unexpected}"
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    resolved_path = run_dir / "config_resolved.json"
    if args.resume is None:
        _atomic_json(resolved_path, config)
    elif not resolved_path.is_file() or json.loads(resolved_path.read_text(encoding="utf-8")) != config:
        raise ValueError("resume config differs from run_dir/config_resolved.json")

    vocab_path = resolve_path(paths["vocab"], config_path)
    train_manifest = resolve_path(data_cfg["train_manifest"], config_path)
    val_manifest = resolve_path(data_cfg["val_manifest"], config_path)
    test_manifest = resolve_path(data_cfg["test_manifest"], config_path)
    admission_path = resolve_path(data_cfg["canonical_dataset_admission"], config_path)
    dataset_admission = validate_admission_contract(
        admission_path, train_manifest, val_manifest, test_manifest
    )
    dataset_contracts = build_dataset_contract_set(
        train_manifest,
        val_manifest,
        require_profile_assets=True,
        test_manifest=test_manifest,
    )
    vocab = FusionPointDeltaVocabulary.load(vocab_path)
    distance_fsq = production_train._ordered_magnitude_fsq(model_cfg)
    parameter_contract = production_train._parameter_execution_contract(
        model_cfg, vocab, distance_fsq
    )
    train_dataset = production_train._dataset(
        train_manifest,
        vocab,
        data_cfg,
        distance_fsq,
        parameter_contract,
        training=True,
    )
    val_dataset = production_train._dataset(
        val_manifest,
        vocab,
        data_cfg,
        distance_fsq,
        parameter_contract,
        training=False,
    )
    subset_indices, subset_contract = _capacity_data_subset(
        training, len(train_dataset)
    )
    effective_train_rows = (
        len(train_dataset) if subset_indices is None else len(subset_indices)
    )
    dagger_raw = training.get("dagger_replay") or {"enabled": False}
    if not isinstance(dagger_raw, Mapping):
        raise ValueError("training.dagger_replay must be a mapping")
    dagger_enabled = dagger_raw.get("enabled", False)
    if not isinstance(dagger_enabled, bool):
        raise ValueError("training.dagger_replay.enabled must be boolean")
    dagger_weights: torch.Tensor | None = None
    if dagger_enabled:
        replay_value = dagger_raw.get("manifest")
        if not isinstance(replay_value, str) or not replay_value:
            raise ValueError("enabled DAgger replay requires a manifest path")
        replay_path = resolve_path(replay_value, config_path)
        replay_payload = load_dagger_replay(replay_path)
        admission_file_sha256 = _file_sha256(admission_path)
        replay_admission = replay_payload.get("dataset_admission_sha256")
        if replay_admission not in {None, admission_file_sha256}:
            raise ValueError("DAgger replay belongs to another Admission")
        dagger_weights, dagger_audit = dagger_sample_weights(
            train_dataset,
            replay_payload,
            requested_weight=float(dagger_raw.get("hard_row_weight", 3.0)),
            maximum_fraction=float(
                dagger_raw.get("maximum_replay_fraction", 0.5)
            ),
        )
        dagger_contract = {
            "schema": "cad_vla_flow.dagger_replay_binding.v1",
            "enabled": True,
            "manifest": replay_path.as_posix(),
            "manifest_sha256": _file_sha256(replay_path),
            "dataset_admission_sha256": admission_file_sha256,
            "audit": dagger_audit,
        }
    else:
        dagger_contract = {
            "schema": "cad_vla_flow.dagger_replay_binding.v1",
            "enabled": False,
        }
    source_weights: torch.Tensor | None = None
    if bool(profile_fsq_contract["source_balance_enabled"]):
        source_rows = authoritative_dataset_rows(train_dataset)
        balance_rows = (
            source_rows
            if subset_indices is None
            else [source_rows[index] for index in subset_indices]
        )
        local_source_weights, source_balance_contract = source_balanced_weights(
            balance_rows,
            power=float(profile_fsq_contract["source_balance_power"]),
            maximum_weight=float(
                profile_fsq_contract["source_balance_max_weight"]
            ),
        )
        if subset_indices is None:
            source_weights = local_source_weights
        else:
            source_weights = torch.ones(len(train_dataset), dtype=torch.double)
            source_weights[torch.tensor(subset_indices, dtype=torch.long)] = (
                local_source_weights
            )
    else:
        source_balance_contract = {
            "schema": "cad_vla_flow.source_balanced_sampler.v1",
            "enabled": False,
        }
    source_balance_contract = dict(source_balance_contract)
    source_balance_contract["capacity_data_subset"] = subset_contract
    train_sample_weights = combine_sample_weights(
        (dagger_weights, source_weights)
    )
    if subset_indices is not None:
        if train_sample_weights is None:
            train_sample_weights = torch.ones(
                len(train_dataset), dtype=torch.double
            )
        subset_mask = torch.zeros(len(train_dataset), dtype=torch.double)
        subset_mask[torch.tensor(subset_indices, dtype=torch.long)] = 1.0
        train_sample_weights = train_sample_weights * subset_mask
        positive = train_sample_weights[subset_mask.bool()]
        if positive.numel() != effective_train_rows or positive.le(0).any():
            raise ValueError("capacity-data subset has invalid sampling weights")
        train_sample_weights = train_sample_weights / positive.mean().clamp_min(
            1.0e-12
        )
    batch_size = int(training.get("batch_size", 16))
    if effective_train_rows < batch_size:
        raise ValueError("training dataset is smaller than batch size")
    if len(val_dataset) == 0:
        raise ValueError("validation dataset is empty")
    num_workers = int(data_cfg.get("num_workers", 1))
    first_loader = _make_train_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        seed=seed,
        epoch=0,
        sample_weights=train_sample_weights,
        effective_sample_count=effective_train_rows,
    )
    batches_per_epoch = len(first_loader)
    if batches_per_epoch <= 0:
        raise RuntimeError("training DataLoader has no complete batch")
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(0, min(num_workers, 2)),
        pin_memory=device.type == "cuda",
        collate_fn=flow_matching_collate,
        persistent_workers=False,
    )

    action_space = ActionSpace(
        operation_count=len(vocab.operations),
        max_entities=int(data_cfg.get("max_entities", 64)),
        extent_count=len(vocab.extent_types),
        direction_count=len(Direction),
        parameter_codebook_size=distance_fsq.bin_count,
    )
    model = CADFlowMatchingSmokeModel(model_cfg, action_space).to(device)
    model.prepare_for_execution(device)
    initial_value = training.get("initial_checkpoint")
    skeleton_initial_value = training.get("skeleton_pretrained_checkpoint")
    model_warm_start_value = training.get("model_warm_start_checkpoint")
    configured_initializers = sum(
        value is not None
        for value in (
            initial_value,
            skeleton_initial_value,
            model_warm_start_value,
        )
    )
    if configured_initializers > 1:
        raise ValueError(
            "initial_checkpoint, skeleton_pretrained_checkpoint, and "
            "model_warm_start_checkpoint are mutually exclusive"
        )
    initial_payload: Mapping[str, Any] | None = None
    if model_warm_start_value is not None:
        if not isinstance(model_warm_start_value, str) or not model_warm_start_value:
            raise ValueError(
                "training.model_warm_start_checkpoint must be a path or null"
            )
        model_warm_start_path = resolve_path(
            model_warm_start_value, config_path
        )
        model_warm_start_payload = torch.load(
            model_warm_start_path, map_location="cpu", weights_only=False
        )
        production_train._validate_resume_checkpoint_schema(
            dict(model_warm_start_payload), profile_enabled=True
        )
        if model_warm_start_payload.get("model_config") != model_cfg:
            raise ValueError("model warm-start model config differs")
        if model_warm_start_payload.get("action_space") != action_space.__dict__:
            raise ValueError("model warm-start ActionSpace differs")
        source_admission_sha256 = (
            (model_warm_start_payload.get("profile_curriculum") or {}).get(
                "dataset_admission_file_sha256"
            )
        )
        current_admission_sha256 = _dataset_admission_identity(
            dataset_admission
        )
        if source_admission_sha256 != current_admission_sha256:
            raise ValueError("model warm-start belongs to another Admission")
        assert_dataset_contract_set(
            model_warm_start_payload.get("dataset_contracts"),
            dataset_contracts,
        )
        checkpoint_state = model_warm_start_payload.get("model")
        if not isinstance(checkpoint_state, Mapping):
            raise ValueError("model warm-start checkpoint has no model state")
        incompatible = model.load_state_dict(checkpoint_state, strict=False)
        allowed_missing = {
            name
            for name in model.state_dict()
            if name.startswith("branch_recovery_head.")
        }
        actual_missing = set(incompatible.missing_keys)
        actual_unexpected = set(incompatible.unexpected_keys)
        if actual_missing != allowed_missing or actual_unexpected:
            raise ValueError(
                "model warm-start differs outside the new R11 recovery head: "
                f"missing={sorted(actual_missing)} "
                f"unexpected={sorted(actual_unexpected)}"
            )
        initialization_contract = {
            "schema": "cad_vla_flow.controlled_r11_model_warm_start.v1",
            "enabled": True,
            "checkpoint": model_warm_start_path.as_posix(),
            "checkpoint_sha256": _file_sha256(model_warm_start_path),
            "checkpoint_step": int(
                model_warm_start_payload.get("step", -1)
            ),
            "optimizer_restored": False,
            "training_step_restored": False,
            "source_dataset_admission_sha256": source_admission_sha256,
            "model_state_tensors": len(checkpoint_state),
            "new_randomly_initialised_tensors": sorted(allowed_missing),
            "objective_change_allowed": True,
        }
    elif skeleton_initial_value is not None:
        if not isinstance(skeleton_initial_value, str) or not skeleton_initial_value:
            raise ValueError(
                "training.skeleton_pretrained_checkpoint must be a path or null"
            )
        skeleton_initial_path = resolve_path(skeleton_initial_value, config_path)
        skeleton_initial_payload = torch.load(
            skeleton_initial_path, map_location="cpu", weights_only=False
        )
        skeleton_quantizer_transitions = assert_skeleton_warm_start_model_config(
            skeleton_initial_payload.get("model_config") or {}, model_cfg
        )
        skeleton_action_space_transitions = (
            assert_skeleton_warm_start_action_space(
                skeleton_initial_payload.get("action_space") or {},
                action_space.__dict__,
            )
        )
        if skeleton_action_space_transitions["parameter_codebook_size"] != (
            skeleton_quantizer_transitions["ordered_magnitude_fsq.bin_count"]
        ):
            raise ValueError(
                "Skeleton warm-start ActionSpace transition differs from "
                "the ordered-magnitude FSQ model transition"
            )
        source_admission_sha256 = skeleton_initial_payload.get(
            "dataset_admission_file_sha256"
        )
        current_admission_sha256 = _dataset_admission_identity(dataset_admission)
        if source_admission_sha256 != current_admission_sha256:
            raise ValueError("Skeleton warm-start belongs to another Admission")
        assert_dataset_contract_set(
            skeleton_initial_payload.get("dataset_contracts"), dataset_contracts
        )
        restored_tensors, selected_state_sha256 = validate_and_load_selected_state(
            model, skeleton_initial_payload
        )
        initialization_contract = {
            "schema": SKELETON_WARM_START_SCHEMA,
            "enabled": True,
            "checkpoint": skeleton_initial_path.as_posix(),
            "checkpoint_sha256": _file_sha256(skeleton_initial_path),
            "checkpoint_step": int(skeleton_initial_payload.get("step", -1)),
            "optimizer_restored": False,
            "training_step_restored": False,
            "source_dataset_admission_sha256": source_admission_sha256,
            "selected_state_sha256": selected_state_sha256,
            "restored_state_tensors": restored_tensors,
            "source_policy": skeleton_initial_payload.get("policy"),
            "quantizer_transitions": skeleton_quantizer_transitions,
            "action_space_transitions": skeleton_action_space_transitions,
        }
    elif initial_value is not None:
        if not isinstance(initial_value, str) or not initial_value:
            raise ValueError("training.initial_checkpoint must be a path or null")
        initial_path = resolve_path(initial_value, config_path)
        initial_payload = torch.load(
            initial_path, map_location="cpu", weights_only=False
        )
        production_train._validate_resume_checkpoint_schema(
            dict(initial_payload), profile_enabled=True
        )
        production_train._validate_resume_causal_contracts(
            dict(initial_payload),
            action_space=action_space,
            distance_fsq=distance_fsq,
            parameter_execution_contract=parameter_contract,
            profile_enabled=True,
        )
        production_train._validate_resume_profile_normalization(
            dict(initial_payload), profile_enabled=True
        )
        production_train._validate_resume_cad_length_quantization(
            dict(initial_payload), profile_enabled=True
        )
        production_train._validate_resume_profile_training_objective(
            dict(initial_payload), loss_config=base_loss, profile_enabled=True
        )
        source_model_config = initial_payload.get("model_config")
        if not isinstance(source_model_config, Mapping):
            raise ValueError("initial checkpoint model config is missing")
        assert_q128_q64_model_config(
            source_model_config,
            model_cfg,
            profile_fsq_migration,
        )
        if initial_payload.get("action_space") != action_space.__dict__:
            raise ValueError("initial checkpoint ActionSpace differs")
        source_admission_sha256 = (
            (initial_payload.get("profile_curriculum") or {}).get(
                "dataset_admission_file_sha256"
            )
        )
        current_admission_sha256 = _dataset_admission_identity(
            dataset_admission
        )
        if source_admission_sha256 != current_admission_sha256:
            raise ValueError(
                "Q128 warm-start checkpoint belongs to another Admission"
            )
        migrated_state, migration_audit = migrate_q128_state_to_q64(
            initial_payload["model"],
            model.state_dict(),
            profile_fsq_migration,
        )
        initialization_contract = {
            "schema": "cad_vla_flow.controlled_q128_to_q64_warm_start.v1",
            "enabled": True,
            "checkpoint": initial_path.as_posix(),
            "checkpoint_sha256": _file_sha256(initial_path),
            "checkpoint_step": int(initial_payload.get("step", -1)),
            "optimizer_restored": False,
            "training_step_restored": False,
            "source_dataset_admission_sha256": source_admission_sha256,
            "profile_fsq_quantizer_migration": profile_fsq_migration,
            "profile_fsq_quantizer_migration_sha256": (
                profile_fsq_migration_digest
            ),
            "migration_audit": migration_audit,
            "source_profile_geometry_fsq_contract": initial_payload.get(
                "profile_geometry_fsq_contract"
            ),
            "source_profile_geometry_fsq_contract_sha256": initial_payload.get(
                "profile_geometry_fsq_contract_sha256"
            ),
            "target_profile_geometry_fsq_contract": (
                model.profile_flow.geometry_fsq.to_dict()
            ),
            "target_profile_geometry_fsq_contract_sha256": (
                model.profile_flow.geometry_fsq.contract_sha256
            ),
        }
        if args.resume is None:
            model.load_state_dict(migrated_state, strict=True)
    else:
        initialization_contract = {
            "schema": "cad_vla_flow.controlled_warm_start.v1",
            "enabled": False,
        }
    baseline = tuple((name, bool(parameter.requires_grad)) for name, parameter in model.named_parameters())
    validate_baseline_trainability(baseline)
    baseline_digest = _baseline_digest(baseline)
    optimizer_config = config.get("optimizer") or {}
    base_lr = float(optimizer_config.get("lr", 2.0e-4))
    weight_decay = float(optimizer_config.get("weight_decay", 0.01))
    warmup_steps = int(optimizer_config.get("warmup_steps", 0))
    optimizer_group_contract = normalise_pretrained_parameter_groups(
        optimizer_config
    )
    optimizer_group_digest = pretrained_parameter_groups_sha256(
        optimizer_group_contract
    )
    if not math.isfinite(base_lr) or base_lr <= 0.0:
        raise ValueError("optimizer.lr must be finite and positive")
    if warmup_steps < 0:
        raise ValueError("optimizer.warmup_steps cannot be negative")
    if bool(optimizer_group_contract["enabled"]) and skeleton_initial_value is None:
        raise ValueError(
            "pretrained optimizer groups require a Skeleton warm-start checkpoint"
        )
    optimizer_groups, optimizer_group_audit = build_adamw_parameter_groups(
        list(model.named_parameters()),
        dict(baseline),
        optimizer_group_contract,
    )
    optimizer = torch.optim.AdamW(
        optimizer_groups, lr=base_lr, weight_decay=weight_decay
    )

    completed_step = 0
    best_scores = {name: math.inf for name in PHASE_NAMES}
    best_steps: dict[str, int | None] = {
        name: None for name in PHASE_NAMES
    }
    fsq_best_restored = False
    fsq_restore_source_step: int | None = None
    profile_best_restored = False
    profile_restore_source_step: int | None = None
    resume_metadata: dict[str, Any] | None = None
    if args.resume is not None:
        payload = torch.load(args.resume.resolve(), map_location="cpu", weights_only=False)
        resume_metadata = _validate_resume(
            payload,
            schedule=schedule,
            baseline=baseline,
            dataset_contracts=dataset_contracts,
            dataset_admission=dataset_admission,
            action_space=action_space,
            distance_fsq=distance_fsq,
            parameter_execution_contract=parameter_contract,
            profile_enabled=True,
            base_loss=base_loss,
            config=config,
            model=model,
            exposure_contract=exposure_contract,
            self_recovery_contract=self_recovery_contract,
            self_recovery_digest=self_recovery_digest,
            profile_fsq_contract=profile_fsq_contract,
            profile_fsq_migration=profile_fsq_migration,
            profile_fsq_migration_digest=profile_fsq_migration_digest,
            dagger_contract=dagger_contract,
            source_balance_contract=source_balance_contract,
            initialization_contract=initialization_contract,
            optimizer_group_contract=optimizer_group_contract,
            optimizer_group_digest=optimizer_group_digest,
        )
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        completed_step = int(payload.get("step", 0))
        if completed_step < 0 or completed_step >= maximum_steps:
            raise ValueError("resume step is outside the unfinished curriculum")
        best_payload = resume_metadata.get("best") or {}
        for name in PHASE_NAMES:
            item = best_payload.get(name) or {}
            score = item.get("score")
            step = item.get("step")
            if score is not None:
                best_scores[name] = float(score)
            if step is not None:
                best_steps[name] = int(step)
        fsq_best_restored = bool(
            resume_metadata.get("fsq_best_restored", False)
        )
        raw_fsq_source_step = resume_metadata.get("fsq_restore_source_step")
        fsq_restore_source_step = (
            int(raw_fsq_source_step)
            if raw_fsq_source_step is not None
            else None
        )
        profile_best_restored = bool(resume_metadata.get("profile_best_restored", False))
        raw_source_step = resume_metadata.get("profile_restore_source_step")
        profile_restore_source_step = int(raw_source_step) if raw_source_step is not None else None
        rng = payload.get("curriculum_rng_state")
        if not isinstance(rng, Mapping):
            raise ValueError("resume checkpoint has no exact curriculum RNG state")
        _restore_rng_state(rng)

    precision = str(training.get("precision", "bf16")).lower()
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    max_grad_norm = float(training.get("max_grad_norm", 1.0))
    log_every = max(1, int(training.get("log_every_steps", 1)))
    eval_every = max(1, int(training.get("eval_every_steps", 100)))
    save_every = max(1, int(training.get("save_every_steps", 100)))
    validation_seed = int(training.get("validation_seed", seed + 1))
    configured_val_batches = int(training.get("val_max_batches", 0))
    validation_batches = len(val_loader) if configured_val_batches <= 0 else min(configured_val_batches, len(val_loader))
    joint_weights = production_train._validation_selection_weights(training)
    fsq_weights = profile_fsq_validation_weights()
    profile_weights = profile_validation_weights()
    if bool(recall_set_contract.get("enabled", False)):
        fsq_weights["val/loss_profile_geometry_fsq_tolerance_set_nll"] = 0.5
        profile_weights["val/loss_profile_geometry_residual_best_of_k"] = 2.0
    writer, tensorboard_status = _tensorboard_writer(run_dir, training)
    if writer is not None:
        writer.add_text(
            "curriculum/schedule",
            json.dumps(schedule, ensure_ascii=False, sort_keys=True),
            completed_step,
        )
        writer.add_text(
            "dataset/admission_sha256",
            _dataset_admission_identity(dataset_admission),
            completed_step,
        )
        writer.add_text(
            "training/exposure_robustness",
            json.dumps(exposure_contract, ensure_ascii=False, sort_keys=True),
            completed_step,
        )
        writer.add_text(
            "training/self_recovery",
            json.dumps(
                self_recovery_contract,
                ensure_ascii=False,
                sort_keys=True,
            ),
            completed_step,
        )
        writer.add_text(
            "training/profile_fsq",
            json.dumps(
                profile_fsq_contract, ensure_ascii=False, sort_keys=True
            ),
            completed_step,
        )
        writer.add_text(
            "training/source_balance",
            json.dumps(
                source_balance_contract, ensure_ascii=False, sort_keys=True
            ),
            completed_step,
        )
        writer.add_text(
            "training/dagger_replay",
            json.dumps(dagger_contract, ensure_ascii=False, sort_keys=True),
            completed_step,
        )
        writer.flush()

    checkpoint_common = dict(
        model=model,
        optimizer=optimizer,
        model_cfg=model_cfg,
        action_space=action_space,
        vocab_path=vocab_path,
        distance_fsq=distance_fsq,
        parameter_execution_contract=parameter_contract,
        dataset_contracts=dataset_contracts,
        config_path=config_path,
        config=config,
        dataset_admission=dataset_admission,
    )

    def best_state() -> dict[str, Any]:
        return {
            name: {
                "step": best_steps[name],
                "score": None if not math.isfinite(best_scores[name]) else best_scores[name],
            }
            for name in PHASE_NAMES
        }

    def save_checkpoint(name: str, step: int, *, deployment_ready: bool) -> Path:
        payload = production_train._checkpoint_payload(step=step, **checkpoint_common)
        next_phase = phase_for_completed_step(schedule, step)
        payload["profile_curriculum"] = {
            "schema": CURRICULUM_CHECKPOINT_SCHEMA,
            "schedule": schedule,
            "schedule_sha256": schedule_digest,
            "exposure_robustness": exposure_contract,
            "exposure_robustness_sha256": exposure_digest,
            "self_recovery": self_recovery_contract,
            "self_recovery_sha256": self_recovery_digest,
            "profile_fsq_training": profile_fsq_contract,
            "profile_fsq_training_sha256": profile_fsq_digest,
            "profile_fsq_quantizer_migration": profile_fsq_migration,
            "profile_fsq_quantizer_migration_sha256": (
                profile_fsq_migration_digest
            ),
            "dagger_replay": dagger_contract,
            "source_balance": source_balance_contract,
            "initialization": initialization_contract,
            "optimizer_parameter_groups": optimizer_group_contract,
            "optimizer_parameter_groups_sha256": optimizer_group_digest,
            "optimizer_parameter_group_audit": optimizer_group_audit,
            "dataset_admission_file_sha256": _dataset_admission_identity(
                dataset_admission
            ),
            "completed_step": step,
            "next_phase_index": next_phase.index,
            "next_phase": next_phase.name,
            "baseline_trainability_sha256": baseline_digest,
            "baseline_trainable_parameter_names": [
                parameter_name for parameter_name, enabled in baseline if enabled
            ],
            "best": best_state(),
            "fsq_best_restored": fsq_best_restored,
            "fsq_restore_source_step": fsq_restore_source_step,
            "profile_best_restored": profile_best_restored,
            "profile_restore_source_step": profile_restore_source_step,
            "deployment_ready": bool(deployment_ready),
            "curriculum_resume_entrypoint": (
                None if deployment_ready else "train_profile_curriculum.py"
            ),
            "curriculum_resume_forbidden": bool(deployment_ready),
            "ordinary_train_py_resume_forbidden": True,
            "train_rows": len(train_dataset),
            "effective_train_rows": effective_train_rows,
            "val_rows": len(val_dataset),
            "batches_per_epoch": batches_per_epoch,
            "validation_batches": validation_batches,
            "tensorboard_status": tensorboard_status,
        }
        payload["curriculum_rng_state"] = _checkpoint_rng_state(_rng_state())
        if not deployment_ready:
            # Standard R4 train/rollout fail closed on this schema.  Only the
            # curriculum entrypoint may resume bootstrap/Profile-focus state.
            payload["schema"] = TRAINING_STATE_CHECKPOINT_SCHEMA
        else:
            # Deployment checkpoints deliberately omit the potentially large
            # Python/NumPy/CUDA RNG payload. Resume always uses latest.pt.
            payload.pop("curriculum_rng_state", None)
        path = run_dir / name
        _atomic_torch_save(payload, path)
        return path

    def write_best_metadata(
        phase: Phase,
        step: int,
        score: float,
        weights: Mapping[str, float],
        validation: Mapping[str, float],
        checkpoint_path: Path,
    ) -> None:
        if phase.name == PHASE_FSQ:
            schema = "cad_vla_flow.profile_fsq_curriculum_best_fsq.v1"
            name = "best_profile_fsq_validation.json"
        elif phase.name == PHASE_PROFILE:
            schema = BEST_PROFILE_SCHEMA
            name = "best_profile_validation.json"
        elif phase.name == PHASE_JOINT:
            schema = BEST_JOINT_SCHEMA
            name = "best_validation.json"
        else:
            schema = "cad_vla_flow.profile_curriculum_best_bootstrap.v1"
            name = "best_bootstrap_validation.json"
        _atomic_json(
            run_dir / name,
            {
                "schema": schema,
                "phase": phase.name,
                "step": step,
                "score": score,
                "lower_is_better": True,
                "validation_seed": validation_seed,
                "validation_batches": validation_batches,
                "weights": dict(weights),
                "metrics": dict(validation),
                "checkpoint": checkpoint_path.as_posix(),
                "schedule_sha256": schedule_digest,
            },
        )

    phase = phase_for_completed_step(schedule, completed_step)
    # ``latest.pt`` is intentionally saved at every phase boundary before the
    # next update.  If a process stops exactly at the Profile->joint boundary,
    # resume must still perform the configured best-Profile restoration.
    if (
        phase.name == PHASE_PROFILE
        and not fsq_best_restored
        and bool(schedule["restore_best_fsq_before_profile"])
    ):
        best_fsq_path = run_dir / "best_profile_fsq.pt"
        if not best_fsq_path.is_file() or best_steps[PHASE_FSQ] is None:
            raise RuntimeError(
                "Profile-boundary resume requires best_profile_fsq.pt"
            )
        boundary_payload = torch.load(
            best_fsq_path, map_location="cpu", weights_only=False
        )
        _validate_resume(
            boundary_payload,
            schedule=schedule,
            baseline=baseline,
            dataset_contracts=dataset_contracts,
            dataset_admission=dataset_admission,
            action_space=action_space,
            distance_fsq=distance_fsq,
            parameter_execution_contract=parameter_contract,
            profile_enabled=True,
            base_loss=base_loss,
            config=config,
            model=model,
            exposure_contract=exposure_contract,
            self_recovery_contract=self_recovery_contract,
            self_recovery_digest=self_recovery_digest,
            profile_fsq_contract=profile_fsq_contract,
            profile_fsq_migration=profile_fsq_migration,
            profile_fsq_migration_digest=profile_fsq_migration_digest,
            dagger_contract=dagger_contract,
            source_balance_contract=source_balance_contract,
            initialization_contract=initialization_contract,
            optimizer_group_contract=optimizer_group_contract,
            optimizer_group_digest=optimizer_group_digest,
        )
        restored_fsq_tensors = _restore_fsq_weights_only(
            model, boundary_payload["model"]
        )
        cleared_fsq_optimizer_states = _clear_fsq_optimizer_state(
            model, optimizer
        )
        fsq_best_restored = True
        fsq_restore_source_step = int(boundary_payload["step"])
        _append_jsonl(
            metrics_path,
            {
                "schema": "cad_vla_flow.profile_curriculum_event.v1",
                "event": "fsq_best_restore",
                "step": completed_step,
                "phase": PHASE_PROFILE,
                "restored_fsq_checkpoint": best_fsq_path.as_posix(),
                "restored_fsq_step": fsq_restore_source_step,
                "restored_fsq_state_tensors": restored_fsq_tensors,
                "optimizer_state_restored": False,
                "fsq_optimizer_states_cleared": (
                    cleared_fsq_optimizer_states
                ),
                "rng_state_restored": False,
                "data_cursor_rewound": False,
            },
        )
    if (
        phase.name == PHASE_JOINT
        and not profile_best_restored
        and bool(schedule["restore_best_profile_before_joint"])
    ):
        best_profile_path = run_dir / "best_profile.pt"
        if not best_profile_path.is_file() or best_steps[PHASE_PROFILE] is None:
            raise RuntimeError(
                "joint-boundary resume requires the signed best_profile.pt"
            )
        boundary_payload = torch.load(
            best_profile_path, map_location="cpu", weights_only=False
        )
        _validate_resume(
            boundary_payload,
            schedule=schedule,
            baseline=baseline,
            dataset_contracts=dataset_contracts,
            dataset_admission=dataset_admission,
            action_space=action_space,
            distance_fsq=distance_fsq,
            parameter_execution_contract=parameter_contract,
            profile_enabled=True,
            base_loss=base_loss,
            config=config,
            model=model,
            exposure_contract=exposure_contract,
            self_recovery_contract=self_recovery_contract,
            self_recovery_digest=self_recovery_digest,
            profile_fsq_contract=profile_fsq_contract,
            profile_fsq_migration=profile_fsq_migration,
            profile_fsq_migration_digest=profile_fsq_migration_digest,
            dagger_contract=dagger_contract,
            source_balance_contract=source_balance_contract,
            initialization_contract=initialization_contract,
            optimizer_group_contract=optimizer_group_contract,
            optimizer_group_digest=optimizer_group_digest,
        )
        restored_profile_tensors = _restore_profile_weights_only(
            model, boundary_payload["model"]
        )
        cleared_profile_optimizer_states = _clear_profile_optimizer_state(
            model, optimizer
        )
        profile_best_restored = True
        profile_restore_source_step = int(boundary_payload["step"])
        _append_jsonl(
            metrics_path,
            {
                "schema": "cad_vla_flow.profile_curriculum_event.v1",
                "event": "profile_best_restore",
                "step": completed_step,
                "phase": PHASE_JOINT,
                "restored_profile_checkpoint": best_profile_path.as_posix(),
                "restored_profile_step": profile_restore_source_step,
                "restored_profile_state_tensors": restored_profile_tensors,
                "optimizer_state_restored": False,
                "profile_optimizer_states_cleared": (
                    cleared_profile_optimizer_states
                ),
                "rng_state_restored": False,
                "data_cursor_rewound": False,
            },
        )
    phase_audit = _apply_phase(model, baseline, phase, optimizer, base_lr)
    start_wall = time.monotonic()
    run_start_step = completed_step
    start_record = {
        "schema": "cad_vla_flow.profile_curriculum_event.v1",
        "event": "start" if args.resume is None else "resume",
        "step": completed_step,
        "phase": phase.name,
        "schedule_sha256": schedule_digest,
        "total_steps": maximum_steps,
        "train_rows": len(train_dataset),
        "effective_train_rows": effective_train_rows,
        "val_rows": len(val_dataset),
        "batch_size": batch_size,
        "batches_per_epoch": batches_per_epoch,
        "validation_batches": validation_batches,
        "total_parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "baseline_trainable_parameters": sum(
            dict(model.named_parameters())[name].numel()
            for name, enabled in baseline
            if enabled
        ),
        "frozen_parameters": sum(
            dict(model.named_parameters())[name].numel()
            for name, enabled in baseline
            if not enabled
        ),
        "tensorboard_status": tensorboard_status,
        "exposure_robustness_sha256": exposure_digest,
        "exposure_robustness": exposure_contract,
        "self_recovery_sha256": self_recovery_digest,
        "self_recovery": self_recovery_contract,
        "profile_fsq_training_sha256": profile_fsq_digest,
        "profile_fsq_training": profile_fsq_contract,
        "dagger_replay": dagger_contract,
        "source_balance": source_balance_contract,
        "initialization": initialization_contract,
        "phase_audit": phase_audit,
    }
    print(json.dumps(start_record, ensure_ascii=False, allow_nan=False), flush=True)
    _append_jsonl(metrics_path, start_record)

    current_epoch = completed_step // batches_per_epoch
    offset = completed_step % batches_per_epoch
    train_loader = _make_train_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        seed=seed,
        epoch=current_epoch,
        sample_weights=train_sample_weights,
        effective_sample_count=effective_train_rows,
    )
    iterator = iter(train_loader)
    for _ in range(offset):
        next(iterator)

    try:
        for step in range(completed_step + 1, maximum_steps + 1):
            desired_phase = phase_for_update(schedule, step)
            if desired_phase.name != phase.name:
                if desired_phase.name not in {
                    PHASE_FSQ,
                    PHASE_PROFILE,
                    PHASE_JOINT,
                }:
                    raise AssertionError("unexpected curriculum transition")
                if (
                    desired_phase.name == PHASE_PROFILE
                    and bool(schedule["restore_best_fsq_before_profile"])
                    and not fsq_best_restored
                ):
                    best_fsq_path = run_dir / "best_profile_fsq.pt"
                    if (
                        not best_fsq_path.is_file()
                        or best_steps[PHASE_FSQ] is None
                    ):
                        raise RuntimeError(
                            "cannot enter Profile phase without best_profile_fsq.pt"
                        )
                    best_payload = torch.load(
                        best_fsq_path, map_location="cpu", weights_only=False
                    )
                    best_metadata = _validate_resume(
                        best_payload,
                        schedule=schedule,
                        baseline=baseline,
                        dataset_contracts=dataset_contracts,
                        dataset_admission=dataset_admission,
                        action_space=action_space,
                        distance_fsq=distance_fsq,
                        parameter_execution_contract=parameter_contract,
                        profile_enabled=True,
                        base_loss=base_loss,
                        config=config,
                        model=model,
                        exposure_contract=exposure_contract,
                        self_recovery_contract=self_recovery_contract,
                        self_recovery_digest=self_recovery_digest,
                        profile_fsq_contract=profile_fsq_contract,
                        profile_fsq_migration=profile_fsq_migration,
                        profile_fsq_migration_digest=(
                            profile_fsq_migration_digest
                        ),
                        dagger_contract=dagger_contract,
                        source_balance_contract=source_balance_contract,
                        initialization_contract=initialization_contract,
                        optimizer_group_contract=optimizer_group_contract,
                        optimizer_group_digest=optimizer_group_digest,
                    )
                    restored_fsq_tensors = _restore_fsq_weights_only(
                        model, best_payload["model"]
                    )
                    cleared_fsq_optimizer_states = _clear_fsq_optimizer_state(
                        model, optimizer
                    )
                    fsq_best_restored = True
                    fsq_restore_source_step = int(best_payload["step"])
                    _append_jsonl(
                        metrics_path,
                        {
                            "schema": "cad_vla_flow.profile_curriculum_event.v1",
                            "event": "phase_transition",
                            "step": step - 1,
                            "phase": PHASE_PROFILE,
                            "restored_fsq_checkpoint": (
                                best_fsq_path.as_posix()
                            ),
                            "restored_fsq_step": fsq_restore_source_step,
                            "restored_fsq_score": best_metadata["best"][
                                PHASE_FSQ
                            ]["score"],
                            "restored_fsq_state_tensors": (
                                restored_fsq_tensors
                            ),
                            "optimizer_state_restored": False,
                            "fsq_optimizer_states_cleared": (
                                cleared_fsq_optimizer_states
                            ),
                            "rng_state_restored": False,
                            "data_cursor_rewound": False,
                        },
                    )
                if desired_phase.name == PHASE_JOINT and bool(schedule["restore_best_profile_before_joint"]) and not profile_best_restored:
                    best_profile_path = run_dir / "best_profile.pt"
                    if not best_profile_path.is_file() or best_steps[PHASE_PROFILE] is None:
                        raise RuntimeError("cannot enter joint phase without best_profile.pt")
                    best_payload = torch.load(best_profile_path, map_location="cpu", weights_only=False)
                    best_metadata = _validate_resume(
                        best_payload,
                        schedule=schedule,
                        baseline=baseline,
                        dataset_contracts=dataset_contracts,
                        dataset_admission=dataset_admission,
                        action_space=action_space,
                        distance_fsq=distance_fsq,
                        parameter_execution_contract=parameter_contract,
                        profile_enabled=True,
                        base_loss=base_loss,
                        config=config,
                        model=model,
                        exposure_contract=exposure_contract,
                        self_recovery_contract=self_recovery_contract,
                        self_recovery_digest=self_recovery_digest,
                        profile_fsq_contract=profile_fsq_contract,
                        profile_fsq_migration=profile_fsq_migration,
                        profile_fsq_migration_digest=(
                            profile_fsq_migration_digest
                        ),
                        dagger_contract=dagger_contract,
                        source_balance_contract=source_balance_contract,
                        initialization_contract=initialization_contract,
                        optimizer_group_contract=optimizer_group_contract,
                        optimizer_group_digest=optimizer_group_digest,
                    )
                    restored_profile_tensors = _restore_profile_weights_only(
                        model, best_payload["model"]
                    )
                    cleared_profile_optimizer_states = _clear_profile_optimizer_state(
                        model, optimizer
                    )
                    profile_best_restored = True
                    profile_restore_source_step = int(best_payload["step"])
                    _append_jsonl(
                        metrics_path,
                        {
                            "schema": "cad_vla_flow.profile_curriculum_event.v1",
                            "event": "phase_transition",
                            "step": step - 1,
                            "phase": PHASE_JOINT,
                            "restored_profile_checkpoint": best_profile_path.as_posix(),
                            "restored_profile_step": profile_restore_source_step,
                            "restored_profile_score": best_metadata["best"][PHASE_PROFILE]["score"],
                            "restored_profile_state_tensors": restored_profile_tensors,
                            "optimizer_state_restored": False,
                            "profile_optimizer_states_cleared": (
                                cleared_profile_optimizer_states
                            ),
                            "rng_state_restored": False,
                            "data_cursor_rewound": False,
                        },
                    )
                phase = desired_phase
                phase_audit = _apply_phase(model, baseline, phase, optimizer, base_lr)
                save_checkpoint("latest.pt", step - 1, deployment_ready=False)
                transition = {
                    "schema": "cad_vla_flow.profile_curriculum_event.v1",
                    "event": "phase_ready",
                    "step": step - 1,
                    "phase": phase.name,
                    "phase_audit": phase_audit,
                }
                print(json.dumps(transition, ensure_ascii=False), flush=True)
                _append_jsonl(metrics_path, transition)
                _write_tensorboard(writer, transition, step - 1)

            group_lrs = apply_group_learning_rates(
                optimizer,
                base_lr=base_lr,
                phase_lr_scale=phase.lr_scale,
                step=step,
                warmup_steps=warmup_steps,
                contract=optimizer_group_contract,
            )

            try:
                raw = next(iterator)
            except StopIteration:
                current_epoch += 1
                train_loader = _make_train_loader(
                    train_dataset,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    pin_memory=device.type == "cuda",
                    seed=seed,
                    epoch=current_epoch,
                    sample_weights=train_sample_weights,
                    effective_sample_count=effective_train_rows,
                )
                iterator = iter(train_loader)
                raw = next(iterator)
            batch = production_train._move(raw, device)
            loss_cfg = phase_loss_config(
                base_loss, phase.name, profile_fsq_contract
            )
            step_exposure = exposure_for_step(
                exposure_contract, step=step
            )
            if phase.name == PHASE_FSQ:
                step_exposure.update(
                    {
                        "skeleton_student_probability": 0.0,
                        "profile_student_probability": 0.0,
                        "parameter_parent_probability": 0.0,
                        "categorical_corruption_probability": 0.0,
                        "context_noise_std": 0.0,
                        "verifier_ranking_weight": 0.0,
                    }
                )
            elif phase.name == PHASE_PROFILE:
                step_exposure["profile_student_probability"] = 0.0
                step_exposure["parameter_parent_probability"] = 0.0
                step_exposure["verifier_ranking_weight"] = 0.0
            loss_cfg["exposure_robust"] = step_exposure
            recall_set_step = dict(
                loss_cfg.get("recall_set_training") or {}
            )
            if recall_set_step:
                if phase.name == PHASE_FSQ:
                    recall_set_step["profile_best_of_k_weight"] = 0.0
                    recall_set_step["distance_best_of_k_weight"] = 0.0
                    recall_set_step["residual_diversity_weight"] = 0.0
                elif phase.name == PHASE_PROFILE:
                    recall_set_step["distance_best_of_k_weight"] = 0.0
                loss_cfg["recall_set_training"] = recall_set_step
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_enabled,
            ):
                loss, metrics = model.compute_losses(batch, loss_cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite curriculum loss at step {step}")
            loss.backward()
            suppressed_pretrained_gradients = suppress_frozen_pretrained_gradients(
                optimizer,
                step=step,
                contract=optimizer_group_contract,
            )
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
            if not math.isfinite(float(gradient_norm)):
                raise FloatingPointError(f"non-finite gradient norm at step {step}")
            optimizer.step()

            elapsed = max(time.monotonic() - start_wall, 1.0e-9)
            rate = (step - run_start_step) / elapsed
            eta_seconds = (maximum_steps - step) / rate if rate > 0.0 else None
            phase_completed, phase_fraction = phase_progress(phase, step)
            record = {
                "schema": "cad_vla_flow.profile_curriculum_event.v1",
                "event": "train",
                "step": step,
                "phase": phase.name,
                "phase_step": phase_completed,
                "phase_steps": phase.steps,
                "phase_progress": phase_fraction,
                "overall_progress": step / maximum_steps,
                "steps_per_hour": rate * 3600.0,
                "eta_seconds": eta_seconds,
                "eta": format_duration(eta_seconds),
                "lr": float(optimizer.param_groups[0]["lr"]),
                **{
                    f"train/lr_{name}": value
                    for name, value in group_lrs.items()
                },
                "train/pretrained_frozen_gradient_tensors": (
                    suppressed_pretrained_gradients
                ),
                **{f"train/{key}": value for key, value in metrics.items()},
                "train/grad_norm": float(gradient_norm),
            }
            _append_jsonl(metrics_path, record)
            _write_tensorboard(writer, record, step)
            if step == 1 or step % log_every == 0:
                print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

            must_evaluate = (
                step % eval_every == 0
                or step == phase.end_step
                or step == maximum_steps
            )
            if must_evaluate:
                validation = production_train.evaluate(
                    model,
                    val_loader,
                    device,
                    phase_loss_config(
                        base_loss, phase.name, profile_fsq_contract
                    ),
                    max_batches=validation_batches,
                    autocast_enabled=autocast_enabled,
                    autocast_dtype=autocast_dtype,
                    deterministic_seed=validation_seed,
                )
                phase_audit = _apply_phase(model, baseline, phase, optimizer, base_lr)
                if phase.name == PHASE_FSQ:
                    weights = fsq_weights
                elif phase.name == PHASE_PROFILE:
                    weights = profile_weights
                else:
                    weights = joint_weights
                score = weighted_validation_score(validation, weights)
                validation_record = {
                    "schema": "cad_vla_flow.profile_curriculum_event.v1",
                    "event": "validation",
                    "step": step,
                    "phase": phase.name,
                    "validation_seed": validation_seed,
                    "validation_batches": validation_batches,
                    "val/checkpoint_selection_score": score,
                    **validation,
                }
                _append_jsonl(metrics_path, validation_record)
                _write_tensorboard(writer, validation_record, step)
                print(json.dumps(validation_record, ensure_ascii=False, allow_nan=False), flush=True)
                if score < best_scores[phase.name]:
                    best_scores[phase.name] = score
                    best_steps[phase.name] = step
                    # Save deployment checkpoints after mutating the in-memory
                    # best state so resume metadata and best_validation.json
                    # describe the same selection.
                    if phase.name == PHASE_FSQ:
                        checkpoint_name = "best_profile_fsq.pt"
                    elif phase.name == PHASE_PROFILE:
                        checkpoint_name = "best_profile.pt"
                    elif phase.name == PHASE_JOINT:
                        checkpoint_name = "best.pt"
                    else:
                        checkpoint_name = "best_bootstrap.pt"
                    checkpoint_path = save_checkpoint(
                        checkpoint_name,
                        step,
                        deployment_ready=phase.name == PHASE_JOINT,
                    )
                    write_best_metadata(
                        phase, step, score, weights, validation, checkpoint_path
                    )

            if step % save_every == 0 or step == phase.end_step:
                save_checkpoint(
                    f"checkpoint_step_{step:06d}.pt",
                    step,
                    deployment_ready=False,
                )
                save_checkpoint(
                    "latest.pt", step, deployment_ready=False
                )

        if best_steps[PHASE_FSQ] is None:
            raise RuntimeError("Profile FSQ focus produced no validation checkpoint")
        if best_steps[PHASE_PROFILE] is None:
            raise RuntimeError("Profile focus produced no validation checkpoint")
        if best_steps[PHASE_JOINT] is None:
            raise RuntimeError("joint fine-tuning produced no validation checkpoint")
        final = save_checkpoint("final.pt", maximum_steps, deployment_ready=True)
        save_checkpoint("latest.pt", maximum_steps, deployment_ready=False)
        summary = {
            "schema": SUMMARY_SCHEMA,
            "status": "PASS",
            "run_dir": run_dir.as_posix(),
            "dataset_admission": admission_path.as_posix(),
            "dataset_admission_file_sha256": _dataset_admission_identity(
                dataset_admission
            ),
            "train_rows": len(train_dataset),
            "effective_train_rows": effective_train_rows,
            "val_rows": len(val_dataset),
            "test_manifest": test_manifest.as_posix(),
            "schedule": schedule,
            "schedule_sha256": schedule_digest,
            "exposure_robustness": exposure_contract,
            "exposure_robustness_sha256": exposure_digest,
            "self_recovery": self_recovery_contract,
            "self_recovery_sha256": self_recovery_digest,
            "profile_fsq_training": profile_fsq_contract,
            "profile_fsq_training_sha256": profile_fsq_digest,
            "profile_fsq_quantizer_migration": profile_fsq_migration,
            "profile_fsq_quantizer_migration_sha256": (
                profile_fsq_migration_digest
            ),
            "dagger_replay": dagger_contract,
            "source_balance": source_balance_contract,
            "initialization": initialization_contract,
            "optimizer_parameter_groups": optimizer_group_contract,
            "optimizer_parameter_groups_sha256": optimizer_group_digest,
            "optimizer_parameter_group_audit": optimizer_group_audit,
            "steps": maximum_steps,
            "total_parameters": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "baseline_trainable_parameters": sum(
                dict(model.named_parameters())[name].numel()
                for name, enabled in baseline
                if enabled
            ),
            "frozen_parameters": sum(
                dict(model.named_parameters())[name].numel()
                for name, enabled in baseline
                if not enabled
            ),
            "best_profile_fsq_step": best_steps[PHASE_FSQ],
            "best_profile_fsq_score": best_scores[PHASE_FSQ],
            "best_profile_step": best_steps[PHASE_PROFILE],
            "best_profile_score": best_scores[PHASE_PROFILE],
            "best_joint_step": best_steps[PHASE_JOINT],
            "best_joint_score": best_scores[PHASE_JOINT],
            "profile_best_restored": profile_best_restored,
            "profile_restore_source_step": profile_restore_source_step,
            "fsq_best_restored": fsq_best_restored,
            "fsq_restore_source_step": fsq_restore_source_step,
            "best_checkpoint": (run_dir / "best.pt").as_posix(),
            "final_checkpoint": final.as_posix(),
            "metrics": metrics_path.as_posix(),
            "tensorboard": (run_dir / "tensorboard").as_posix(),
            "tensorboard_status": tensorboard_status,
        }
        _atomic_json(run_dir / "training_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
