"""Train the causal CAD flow-matching architecture on real Fusion data."""

from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
from itertools import islice
import json
import math
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from cad_foundation.training.train_cad_vla import load_config, resolve_path
from cad_vla_flow.dataset import (
    FusionFlowMatchingDataset,
    PROFILE_NORMALIZATION_SCALE_POLICY,
    assert_profile_normalization_scale_policy,
    flow_matching_collate,
)
from cad_vla_flow.action_contract import ACTION_CONTRACT_SCHEMA, ActionSpace
from cad_vla_flow.curve_contract import (
    configured_curve_replacement,
    configured_profile_curve_types,
)
from cad_vla_flow.check_profile_capacity import validate_configured_capacity
from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_CONTRACT,
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    assert_cad_length_quantization_contract,
)
from cad_vla_flow.dataset_contract import (
    assert_dataset_contract_set,
    build_dataset_contract_set,
)
from cad_vla_flow.canonical_dataset import validate_admission_contract
from cad_vla_flow.profile_flow import ProfileFlowCapacity
from cad_vla_flow.profile_geometry_contract import (
    PROFILE_CHECKPOINT_SCHEMA,
    PROFILE_GEOMETRY_FLOW_CONTRACT,
    PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256,
    PROFILE_TRAINING_OBJECTIVE_CONTRACT,
    PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256,
    SOFTWARE_VERSION,
    assert_profile_geometry_fsq_contract,
    assert_runtime_profile_geometry_fsq_contract_matches,
    assert_profile_geometry_flow_contract,
    assert_profile_training_objective_contract,
    validate_profile_training_objective,
)
from cad_vla_flow.parameter_contract import (
    Direction,
    OrderedMagnitudeFSQ,
    ParameterExecutionContract,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
)
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
from cad_vla_flow.dense1088_contract import assert_dense1088_checkpoint

if TYPE_CHECKING:
    from cad_vla_flow.causal_model import CADFlowMatchingSmokeModel


SMOKE_CHECKPOINT_SCHEMA = "cad_vla_flow.causal_flow_matching_smoke_checkpoint.v2"


def _ordered_magnitude_fsq(model_cfg: dict[str, Any]) -> OrderedMagnitudeFSQ:
    payload = model_cfg.get("ordered_magnitude_fsq")
    if not isinstance(payload, dict):
        raise ValueError(
            "model.ordered_magnitude_fsq must contain the complete formal FSQ contract"
        )
    return OrderedMagnitudeFSQ.from_dict(payload)


def _parameter_execution_contract(
    model_cfg: dict[str, Any],
    vocab: FusionPointDeltaVocabulary,
    distance_fsq: OrderedMagnitudeFSQ,
) -> ParameterExecutionContract:
    payload = model_cfg.get("parameter_execution_contract")
    if not isinstance(payload, dict):
        raise ValueError(
            "model.parameter_execution_contract must explicitly declare the "
            "deployed CAD executor extent subset"
        )
    return ParameterExecutionContract.from_config(
        payload,
        vocabulary_operations=vocab.operations,
        vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance_fsq.bin_count,
    )


def _validate_resume_causal_contracts(
    payload: dict[str, Any],
    *,
    action_space: ActionSpace,
    distance_fsq: OrderedMagnitudeFSQ,
    parameter_execution_contract: ParameterExecutionContract,
    profile_enabled: bool,
    profile_geometry_fsq_config: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed before any model or optimizer state is restored."""

    if payload.get("action_contract_schema") != ACTION_CONTRACT_SCHEMA:
        raise ValueError(
            "Resume checkpoint Action contract differs: "
            f"checkpoint={payload.get('action_contract_schema')!r}, "
            f"expected={ACTION_CONTRACT_SCHEMA!r}"
        )
    if payload.get("action_space") != action_space.__dict__:
        raise ValueError(
            "Resume checkpoint/current ActionSpace differ: "
            f"checkpoint={payload.get('action_space')!r}, "
            f"current={action_space.__dict__!r}"
        )
    fsq_payload = payload.get("ordered_magnitude_fsq")
    if fsq_payload != distance_fsq.to_dict():
        raise ValueError(
            "Resume checkpoint/current ordered magnitude FSQ contracts differ: "
            f"checkpoint={fsq_payload!r}, current={distance_fsq.to_dict()!r}"
        )
    if payload.get("ordered_magnitude_fsq_sha256") != distance_fsq.contract_sha256:
        raise ValueError(
            "Resume checkpoint ordered magnitude FSQ digest is missing or differs"
        )
    if (
        payload.get("parameter_execution_contract")
        != parameter_execution_contract.to_dict()
        or payload.get("parameter_execution_contract_sha256")
        != parameter_execution_contract.contract_sha256
    ):
        raise ValueError(
            "Resume checkpoint/current Parameter Execution contracts differ"
        )
    if profile_enabled:
        if (
            payload.get("profile_representation_contract")
            != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        ):
            raise ValueError(
                "Resume checkpoint/current shared-vertex Profile representation contracts differ"
            )
        if (
            payload.get("profile_representation_sha256")
            != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ):
            raise ValueError(
                "Resume checkpoint shared-vertex Profile representation digest is missing or differs"
            )
        assert_profile_geometry_flow_contract(
            payload.get("profile_geometry_flow_contract"),
            payload.get("profile_geometry_flow_contract_sha256"),
            label="Resume checkpoint",
        )
        if profile_geometry_fsq_config is None:
            assert_profile_geometry_fsq_contract(
                payload.get("profile_geometry_fsq_contract"),
                payload.get("profile_geometry_fsq_contract_sha256"),
                label="Resume checkpoint",
            )
        else:
            assert_runtime_profile_geometry_fsq_contract_matches(
                payload.get("profile_geometry_fsq_contract"),
                payload.get("profile_geometry_fsq_contract_sha256"),
                expected_config=profile_geometry_fsq_config,
                label="Resume checkpoint",
            )


def _validate_resume_profile_training_objective(
    payload: dict[str, Any],
    *,
    loss_config: Mapping[str, Any],
    profile_enabled: bool,
) -> None:
    if not profile_enabled:
        return
    current = validate_profile_training_objective(loss_config)
    assert_profile_training_objective_contract(
        payload.get("profile_training_objective_contract"),
        payload.get("profile_training_objective_contract_sha256"),
        label="Resume checkpoint",
    )
    if payload.get("profile_training_objective") != current:
        raise ValueError(
            "Resume checkpoint/current Profile training objectives differ: "
            f"checkpoint={payload.get('profile_training_objective')!r}, "
            f"current={current!r}"
        )


def _validate_resume_checkpoint_schema(
    payload: dict[str, Any],
    *,
    profile_enabled: bool,
) -> str:
    expected = (
        PROFILE_CHECKPOINT_SCHEMA if profile_enabled else SMOKE_CHECKPOINT_SCHEMA
    )
    if payload.get("schema") != expected:
        raise ValueError(
            f"Resume requires checkpoint schema {expected!r}, "
            f"got {payload.get('schema')!r}"
        )
    return expected


def _validate_resume_profile_normalization(
    payload: dict[str, Any],
    *,
    profile_enabled: bool,
) -> None:
    if profile_enabled:
        assert_profile_normalization_scale_policy(
            payload.get("profile_normalization_scale_policy"),
            label="resume checkpoint",
        )


def _validate_resume_cad_length_quantization(
    payload: dict[str, Any],
    *,
    profile_enabled: bool,
) -> None:
    if not profile_enabled:
        return
    assert_cad_length_quantization_contract(
        payload.get("cad_length_quantization"),
        label="resume checkpoint CAD length quantization",
    )
    digest = payload.get("cad_length_quantization_sha256")
    if digest != CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256:
        raise ValueError(
            "Resume checkpoint CAD length quantization digest differs: "
            f"checkpoint={digest!r}, "
            f"expected={CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256!r}"
        )


def _checkpoint_payload(
    *,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    model_cfg: dict[str, Any],
    action_space: ActionSpace,
    vocab_path: Path,
    distance_fsq: OrderedMagnitudeFSQ,
    parameter_execution_contract: ParameterExecutionContract,
    dataset_contracts: dict[str, Any],
    config_path: Path,
    config: dict[str, Any],
    dataset_admission: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the exact checkpoint payload without constructing the model graph.

    Presence of the real Profile Flow module is the single runtime source of
    truth.  In particular, the causal model intentionally has no legacy
    deprecated boolean compatibility flag.
    """

    profile_enabled = model.profile_flow is not None  # type: ignore[attr-defined]
    return {
        "schema": (
            PROFILE_CHECKPOINT_SCHEMA
            if profile_enabled
            else SMOKE_CHECKPOINT_SCHEMA
        ),
        "step": int(step),
        "software_version": SOFTWARE_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model_cfg,
        "dense1088_architecture": getattr(model, "architecture_contract", None),
        "dense1088_initialization": getattr(model, "initialization_receipt", None),
        "action_space": action_space.__dict__,
        "action_contract_schema": ACTION_CONTRACT_SCHEMA,
        "vocab_path": vocab_path.as_posix(),
        "ordered_magnitude_fsq": distance_fsq.to_dict(),
        "ordered_magnitude_fsq_sha256": distance_fsq.contract_sha256,
        "parameter_execution_contract": parameter_execution_contract.to_dict(),
        "parameter_execution_contract_sha256": (
            parameter_execution_contract.contract_sha256
        ),
        "dataset_contracts": dataset_contracts,
        "dataset_admission": dataset_admission,
        "config_path": config_path.as_posix(),
        "profile_flow_capacity": (
            model.profile_flow.capacity.__dict__  # type: ignore[attr-defined]
            if profile_enabled
            else None
        ),
        "profile_normalization_scale_policy": (
            PROFILE_NORMALIZATION_SCALE_POLICY if profile_enabled else None
        ),
        "profile_representation_contract": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
            if profile_enabled
            else None
        ),
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
            if profile_enabled
            else None
        ),
        "profile_geometry_flow_contract": (
            PROFILE_GEOMETRY_FLOW_CONTRACT if profile_enabled else None
        ),
        "profile_geometry_flow_contract_sha256": (
            PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256
            if profile_enabled
            else None
        ),
        "profile_geometry_fsq_contract": (
            model.profile_flow.geometry_fsq.to_dict()  # type: ignore[attr-defined]
            if profile_enabled
            else None
        ),
        "profile_geometry_fsq_contract_sha256": (
            model.profile_flow.geometry_fsq.contract_sha256  # type: ignore[attr-defined]
            if profile_enabled
            else None
        ),
        "profile_training_objective": (
            validate_profile_training_objective(config.get("loss") or {})
            if profile_enabled
            else None
        ),
        "profile_training_objective_contract": (
            PROFILE_TRAINING_OBJECTIVE_CONTRACT
            if profile_enabled
            else None
        ),
        "profile_training_objective_contract_sha256": (
            PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256
            if profile_enabled
            else None
        ),
        "cad_length_quantization": (
            CAD_LENGTH_QUANTIZATION_CONTRACT if profile_enabled else None
        ),
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
            if profile_enabled
            else None
        ),
        "allowed_profile_curve_types": sorted(
            configured_profile_curve_types(config)
        ),
        "profile_curve_replacement": configured_curve_replacement(
            config
        ).to_dict(),
        "inference_curve_replacement_allowed": False,
    }


def _save_checkpoint(
    path: Path,
    **payload_kwargs: Any,
) -> Path:
    """Atomically persist one checkpoint through the train CLI contract."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(_checkpoint_payload(**payload_kwargs), temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument(
        "--focus-module",
        choices=(
            "operation",
            "pointer",
            "profile_topology",
            "profile_fsq",
            "profile_residual",
            "direction",
            "distance_fsq",
            "distance_residual",
        ),
    )
    return parser.parse_args()


MODULE_FOCUS_PREFIXES = {
    "operation": ("skeleton_flow.operation_head.",),
    "pointer": (
        "pointer_brep_encoder.",
        "skeleton_flow.pointer_query.",
        "skeleton_flow.legacy_pointer_key.",
        "skeleton_flow.pointer_logit_scale",
    ),
    "profile_topology": ("profile_flow.topology_flow.",),
    "profile_fsq": ("profile_flow.geometry_code_flow.",),
    "profile_residual": ("profile_flow.geometry_flow.",),
    "direction": ("parameter_flow.direction_head.",),
    "distance_fsq": ("parameter_flow.distance_head.",),
    "distance_residual": ("distance_residual_flow.",),
}


def _configure_module_focus(
    model: torch.nn.Module,
    module_name: str | None,
) -> tuple[str, ...]:
    if module_name is None:
        return tuple(
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        )
    prefixes = MODULE_FOCUS_PREFIXES[module_name]
    selected: list[str] = []
    for name, parameter in model.named_parameters():
        enabled = any(name == prefix or name.startswith(prefix) for prefix in prefixes)
        parameter.requires_grad_(enabled)
        if enabled:
            selected.append(name)
        else:
            parameter.grad = None
    if not selected:
        raise RuntimeError(f"module focus {module_name!r} selected no parameters")
    return tuple(sorted(selected))


def _module_focus_loss_config(
    base: Mapping[str, Any],
    module_name: str | None,
) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    if module_name is None:
        return result
    for key in (
        "skeleton_action", "action", "skeleton_state", "skeleton_delta",
        "profile", "parameter", "distance", "full_state", "full_delta",
    ):
        result[key] = 0.0
    geals = result.get("geals_training")
    if isinstance(geals, dict):
        geals["enabled"] = False
    recall = result.get("recall_set_training")
    if isinstance(recall, dict):
        recall["enabled"] = False
    result.update({
        "skeleton_operation_weight": 0.0,
        "skeleton_pointer_weight": 0.0,
        "parameter_extent_weight": 0.0,
        "parameter_direction_weight": 0.0,
        "parameter_distance_weight": 0.0,
    })
    if module_name == "operation":
        result.update(skeleton_action=1.0, skeleton_operation_weight=1.0)
    elif module_name == "pointer":
        result.update(skeleton_action=1.0, skeleton_pointer_weight=1.0)
    elif module_name == "profile_topology":
        result.update(
            profile=1.0,
            profile_topology_weight=1.0,
            profile_geometry_weight=0.0,
        )
    elif module_name == "profile_fsq":
        result.update(
            profile=1.0,
            profile_topology_weight=0.0,
            profile_geometry_weight=1.0,
            geometry_fsq_weight=1.0,
            geometry_residual_weight=0.0,
            cell_consistency_weight=0.0,
        )
    elif module_name == "profile_residual":
        result.update(
            profile=1.0,
            profile_topology_weight=0.0,
            profile_geometry_weight=1.0,
            geometry_fsq_weight=0.0,
            geometry_residual_weight=1.0,
            cell_consistency_weight=0.0,
        )
    elif module_name == "direction":
        result.update(parameter=1.0, parameter_direction_weight=1.0)
    elif module_name == "distance_fsq":
        result.update(parameter=1.0, parameter_distance_weight=1.0)
    elif module_name == "distance_residual":
        result["distance"] = 1.0
    else:  # pragma: no cover - argparse closes the set
        raise ValueError(f"unsupported focus module: {module_name}")
    return result


def _set_module_focus_train_mode(
    model: torch.nn.Module,
    module_name: str | None,
) -> None:
    if module_name is None:
        model.train()
        return
    model.eval()
    trainable_ids = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    for module in model.modules():
        if any(id(parameter) in trainable_ids for parameter in module.parameters(recurse=False)):
            module.train()


def _device(value: str) -> torch.device:
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(value)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def _fixed_validation_rng(seed: int):
    """Make validation noise/time deterministic without perturbing training RNG."""

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        _seed_everything(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _validation_selection_weights(
    training_config: Mapping[str, Any],
) -> dict[str, float]:
    configured = training_config.get("best_validation_metric")
    if configured is None:
        weights = {"val/loss_total": 1.0}
    elif isinstance(configured, Mapping):
        weights = {str(key): float(value) for key, value in configured.items()}
    else:
        raise ValueError("training.best_validation_metric must be a mapping")
    if not weights or any(weight < 0.0 or not math.isfinite(weight) for weight in weights.values()):
        raise ValueError("best_validation_metric requires finite non-negative weights")
    positive = {key: weight for key, weight in weights.items() if weight > 0.0}
    if not positive:
        raise ValueError("best_validation_metric must contain a positive weight")
    return positive


def _validation_selection_score(
    validation: Mapping[str, float],
    training_config: Mapping[str, Any],
) -> tuple[float, dict[str, float]]:
    """Return the explicit lower-is-better validation checkpoint score."""

    positive = _validation_selection_weights(training_config)
    missing = sorted(key for key in positive if key not in validation)
    if missing:
        raise KeyError(f"validation metrics required for best.pt are missing: {missing}")
    values = {key: float(validation[key]) for key in positive}
    if any(not math.isfinite(value) for value in values.values()):
        raise FloatingPointError(f"non-finite best.pt validation metrics: {values}")
    denominator = sum(positive.values())
    score = sum(positive[key] * values[key] for key in positive) / denominator
    return float(score), positive


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _dataset(
    path: Path,
    vocab: FusionPointDeltaVocabulary,
    cfg: dict[str, Any],
    distance_fsq: OrderedMagnitudeFSQ,
    parameter_execution_contract: ParameterExecutionContract,
    *,
    training: bool,
) -> FusionFlowMatchingDataset:
    return FusionFlowMatchingDataset(
        path,
        vocab,
        tokenizer=None,
        num_points=int(cfg.get("num_points", 1024)),
        max_text_tokens=int(cfg.get("max_text_tokens", 96)),
        max_entities=int(cfg.get("max_entities", 64)),
        entity_feature_dim=int(cfg.get("entity_feature_dim", 16)),
        distance_fsq=distance_fsq,
        parameter_execution_contract=parameter_execution_contract,
        seed=int(cfg.get("seed", 20260801)),
        training=training,
        max_rows=(
            int(cfg.get("max_train_rows", 0)) or None
            if training
            else int(cfg.get("max_val_rows", 0)) or None
        ),
        profile_capacity=cfg.get("profile_capacity"),
        require_profile_target=bool(cfg.get("require_profile_target", False)),
        require_surrogate_supervision_ready=bool(
            cfg.get("require_surrogate_supervision_ready", True)
        ),
        max_pointer_match_score=float(cfg.get("max_pointer_match_score", 0.02)),
        min_pointer_match_margin=float(cfg.get("min_pointer_match_margin", 0.005)),
        pointer_brep_topology_index=cfg.get("pointer_brep_topology_index"),
        pointer_face_samples=int(cfg.get("pointer_face_samples", 64)),
        pointer_equivalence_offset_mm=float(
            cfg.get("pointer_equivalence_offset_mm", 0.001)
        ),
        pointer_equivalence_normal_error=float(
            cfg.get("pointer_equivalence_normal_error", 1.0e-6)
        ),
        require_pointer_brep_topology=bool(
            cfg.get("require_pointer_brep_topology", True)
        ),
        pointercad_brep_index=cfg.get("pointercad_brep_index"),
        pointercad_max_edges=int(cfg.get("pointercad_max_edges", 1000)),
        require_pointercad_brep=bool(
            cfg.get("require_pointercad_brep", False)
        ),
    )


@torch.no_grad()
def evaluate(
    model: CADFlowMatchingSmokeModel,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: dict[str, Any],
    *,
    max_batches: int,
    autocast_enabled: bool,
    autocast_dtype: torch.dtype,
    deterministic_seed: int | None = None,
) -> dict[str, float]:
    """Evaluate all batches when max_batches=0; a positive value caps batches."""
    if max_batches < 0:
        raise ValueError("training.val_max_batches must be non-negative; 0 means all batches")

    def run() -> dict[str, float]:
        model.eval()
        totals: dict[str, float] = {}
        count = 0
        try:
            batches = loader if max_batches == 0 else islice(loader, max_batches)
            for raw in batches:
                batch = _move(raw, device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_enabled,
                ):
                    _, metrics = model.compute_losses(batch, loss_cfg)
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(value)
                count += 1
        finally:
            model.train()
        if count == 0:
            raise RuntimeError(
                "validation DataLoader produced zero batches "
                f"(val_max_batches={max_batches}; 0 means all batches)"
            )
        return {f"val/{key}": value / count for key, value in totals.items()}

    if deterministic_seed is None:
        return run()
    with _fixed_validation_rng(int(deterministic_seed)):
        return run()


def main() -> None:
    # Import the full neural graph only for an actual training run.  Contract
    # validation remains usable by checkpoint tooling without constructing
    # Sonata or any CUDA-dependent model component.
    from cad_vla_flow.causal_model import CADFlowMatchingSmokeModel

    args = parse_args()
    if args.resume is not None and args.initialize_from is not None:
        raise ValueError("--resume and --initialize-from are mutually exclusive")
    if args.focus_module is not None and args.initialize_from is None:
        raise ValueError("--focus-module requires --initialize-from")
    if args.focus_module is not None and args.resume is not None:
        raise ValueError("focused training resumes through a new initialized run")
    config_path = args.config.resolve()
    config = load_config(config_path)
    seed = int((config.get("training") or {}).get("seed", 20260801))
    _seed_everything(seed)
    device = _device(args.device)
    paths = config["paths"]
    data_cfg = config["data"]
    train_cfg = config["training"]
    if int(train_cfg.get("val_max_batches", 4)) < 0:
        raise ValueError("training.val_max_batches must be non-negative; 0 means all batches")
    model_cfg = config["model"]
    loss_cfg = config.get("loss") or {}
    project_cfg = config.get("project") or {}
    strict_production = bool(project_cfg.get("strict_production", False))
    if strict_production and str((model_cfg.get("sonata") or {}).get("backend", "")).lower() != "sonata":
        raise ValueError("strict_production requires the official Sonata point encoder backend")
    profile_enabled = bool((model_cfg.get("profile_flow") or {}).get("enabled", False))
    if profile_enabled:
        validate_configured_capacity(config)
        if not bool(data_cfg.get("require_profile_target", False)):
            raise ValueError(
                "enabled Profile Flow requires data.require_profile_target=true; "
                "legacy truncated sketch summaries are not valid supervision"
            )
        validate_profile_training_objective(loss_cfg)
    active_loss_cfg = _module_focus_loss_config(loss_cfg, args.focus_module)
    run_dir = resolve_path(paths["run_dir"], config_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = resolve_path(paths["vocab"], config_path)
    distance_fsq = _ordered_magnitude_fsq(model_cfg)
    train_manifest = resolve_path(data_cfg["train_manifest"], config_path)
    val_manifest = resolve_path(data_cfg["val_manifest"], config_path)
    test_manifest = (
        resolve_path(data_cfg["test_manifest"], config_path)
        if data_cfg.get("test_manifest")
        else None
    )
    require_canonical_admission = bool(
        project_cfg.get("require_canonical_dataset_admission", False)
    )
    admission_value = data_cfg.get("canonical_dataset_admission")
    if require_canonical_admission and not admission_value:
        raise ValueError(
            "project.require_canonical_dataset_admission=true requires "
            "data.canonical_dataset_admission"
        )
    if data_cfg.get("smoke_subset_receipt"):
        from cad_vla_flow.smoke_subset import validate_subset
        dataset_admission = validate_subset(config)
        print("[SMOKE DATA] selected-row admission: " + json.dumps(dataset_admission), flush=True)
    elif admission_value:
        if test_manifest is None:
            raise ValueError(
                "canonical dataset admission requires an explicit test manifest"
            )
        admission_path = resolve_path(admission_value, config_path)
        dataset_admission = validate_admission_contract(
            admission_path,
            train_manifest,
            val_manifest,
            test_manifest,
        )
    else:
        dataset_admission = None
    dataset_contracts = build_dataset_contract_set(
        train_manifest,
        val_manifest,
        require_profile_assets=profile_enabled,
        test_manifest=test_manifest,
    )
    vocab = FusionPointDeltaVocabulary.load(vocab_path)
    parameter_execution_contract = _parameter_execution_contract(
        model_cfg, vocab, distance_fsq
    )
    train_dataset = _dataset(
        train_manifest,
        vocab,
        data_cfg,
        distance_fsq,
        parameter_execution_contract,
        training=True,
    )
    val_dataset = _dataset(
        val_manifest,
        vocab,
        data_cfg,
        distance_fsq,
        parameter_execution_contract,
        training=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg.get("batch_size", 2)),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=device.type == "cuda",
        collate_fn=flow_matching_collate,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(train_cfg.get("batch_size", 2)),
        shuffle=False,
        num_workers=max(0, min(int(data_cfg.get("num_workers", 2)), 2)),
        pin_memory=device.type == "cuda",
        collate_fn=flow_matching_collate,
    )
    batch_size = int(train_cfg.get("batch_size", 2))
    if len(train_dataset) < batch_size:
        raise ValueError(
            "training dataset is smaller than training.batch_size while drop_last=true: "
            f"rows={len(train_dataset)}, batch_size={batch_size}"
        )
    if len(val_dataset) == 0:
        raise ValueError("validation dataset is empty")
    action_space = ActionSpace(
        operation_count=len(vocab.operations),
        max_entities=int(data_cfg.get("max_entities", 64)),
        extent_count=len(vocab.extent_types),
        direction_count=len(Direction),
        parameter_codebook_size=distance_fsq.bin_count,
    )
    if int(train_dataset.parameter_codebook_size) != distance_fsq.bin_count:
        raise ValueError(
            "Dataset and configured ordered magnitude FSQ codebook sizes differ: "
            f"dataset={train_dataset.parameter_codebook_size}, "
            f"config={distance_fsq.bin_count}"
        )
    model = CADFlowMatchingSmokeModel(model_cfg, action_space).to(device)
    model.prepare_for_execution(device)
    if model.dense_point_memory:
        _atomic_write_json(run_dir / "architecture.json", model.architecture_contract)
        print("[R21] dense geometry memory: all point tokens, width=1088; auxiliary state tokens=8", flush=True)
        warm_start = train_cfg.get("r20_c_checkpoint")
        if warm_start and args.resume is None and args.initialize_from is None:
            from cad_vla_flow.dense1088_initialization import load_r20_c_geometry
            model.initialization_receipt = load_r20_c_geometry(
                model, resolve_path(warm_start, config_path), config)
            _atomic_write_json(run_dir / "initialization.json", model.initialization_receipt)
    if args.initialize_from is not None:
        initial_payload = torch.load(
            args.initialize_from.resolve(), map_location="cpu", weights_only=False
        )
        assert_dense1088_checkpoint(initial_payload, model_cfg)
        _validate_resume_checkpoint_schema(
            initial_payload,
            profile_enabled=profile_enabled,
        )
        if initial_payload.get("model_config") != model_cfg:
            raise ValueError("initial checkpoint/current model configs differ")
        if initial_payload.get("action_space") != action_space.__dict__:
            raise ValueError("initial checkpoint/current ActionSpace differ")
        assert_dataset_contract_set(
            initial_payload.get("dataset_contracts"), dataset_contracts
        )
        if initial_payload.get("dataset_admission") != dataset_admission:
            raise ValueError("initial checkpoint/current dataset admission differs")
        _validate_resume_causal_contracts(
            initial_payload,
            action_space=action_space,
            distance_fsq=distance_fsq,
            parameter_execution_contract=parameter_execution_contract,
            profile_enabled=profile_enabled,
            profile_geometry_fsq_config=(model_cfg.get("profile_flow") or {}).get("geometry_fsq"),
        )
        _validate_resume_profile_normalization(
            initial_payload, profile_enabled=profile_enabled
        )
        _validate_resume_cad_length_quantization(
            initial_payload, profile_enabled=profile_enabled
        )
        _validate_resume_profile_training_objective(
            initial_payload,
            loss_config=loss_cfg,
            profile_enabled=profile_enabled,
        )
        model.load_state_dict(initial_payload["model"], strict=True)
    focused_parameter_names = _configure_module_focus(model, args.focus_module)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float((config.get("optimizer") or {}).get("lr", 2.0e-4)),
        weight_decay=float((config.get("optimizer") or {}).get("weight_decay", 0.01)),
    )
    start_step = 0
    if args.resume is not None:
        payload = torch.load(args.resume.resolve(), map_location="cpu", weights_only=False)
        if model.dense_point_memory and payload.get("model_config") != model_cfg:
            raise ValueError("R21 resume requires the exact full model config")
        _validate_resume_checkpoint_schema(
            payload,
            profile_enabled=profile_enabled,
        )
        assert_dataset_contract_set(payload.get("dataset_contracts"), dataset_contracts)
        if payload.get("dataset_admission") != dataset_admission:
            raise ValueError(
                "Resume checkpoint/current canonical dataset admission differ"
            )
        _validate_resume_causal_contracts(
            payload,
            action_space=action_space,
            distance_fsq=distance_fsq,
            parameter_execution_contract=parameter_execution_contract,
            profile_enabled=profile_enabled,
            profile_geometry_fsq_config=(model_cfg.get("profile_flow") or {}).get("geometry_fsq"),
        )
        _validate_resume_profile_normalization(
            payload,
            profile_enabled=profile_enabled,
        )
        _validate_resume_cad_length_quantization(
            payload,
            profile_enabled=profile_enabled,
        )
        _validate_resume_profile_training_objective(
            payload,
            loss_config=loss_cfg,
            profile_enabled=profile_enabled,
        )
        if profile_enabled:
            assert model.profile_flow is not None
            current_capacity = model.profile_flow.capacity.__dict__
            checkpoint_capacity = payload.get("profile_flow_capacity")
            if checkpoint_capacity != current_capacity:
                raise ValueError(
                    "Resume checkpoint/current Profile Flow capacities differ: "
                    f"checkpoint={checkpoint_capacity!r}, current={current_capacity!r}"
                )
            resumed_profile = (payload.get("model_config") or {}).get("profile_flow") or {}
            resumed_capacity = ProfileFlowCapacity.from_dict(
                resumed_profile.get("capacity") or {}
            ).__dict__
            if checkpoint_capacity != resumed_capacity:
                raise ValueError(
                    "Resume checkpoint Profile capacity metadata disagrees with its model config: "
                    f"metadata={checkpoint_capacity!r}, model={resumed_capacity!r}"
                )
        current_curve_types = configured_profile_curve_types(config)
        resumed_curve_types = configured_profile_curve_types({
            "model": payload.get("model_config") or {}
        })
        if resumed_curve_types != current_curve_types:
            raise ValueError(
                "Resume checkpoint/config Profile curve contracts differ: "
                f"checkpoint={sorted(resumed_curve_types)}, "
                f"config={sorted(current_curve_types)}"
            )
        current_replacement = configured_curve_replacement(config).to_dict()
        resumed_replacement = payload.get("profile_curve_replacement")
        if resumed_replacement != current_replacement:
            raise ValueError(
                "Resume checkpoint/config Profile replacement contracts differ: "
                f"checkpoint={resumed_replacement!r}, config={current_replacement!r}"
            )
        assert_dense1088_checkpoint(payload, model_cfg)
        model.load_state_dict(payload["model"], strict=True)
        model.initialization_receipt = payload.get("dense1088_initialization")
        if payload.get("optimizer"):
            optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0))

    precision = str(train_cfg.get("precision", "bf16")).lower()
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    maximum_steps = int(args.max_train_steps or train_cfg.get("max_train_steps", 200))
    if maximum_steps <= start_step:
        raise ValueError(
            "--max-train-steps is the absolute final step and must be greater than "
            f"the resumed checkpoint step: requested={maximum_steps}, resume={start_step}"
        )
    log_every = max(1, int(train_cfg.get("log_every_steps", 5)))
    eval_every = max(0, int(train_cfg.get("eval_every_steps", 50)))
    save_every = max(0, int(train_cfg.get("save_every_steps", 100)))
    grad_clip = float(train_cfg.get("max_grad_norm", 1.0))
    metrics_path = run_dir / "metrics.jsonl"
    resolved_path = run_dir / "config_resolved.json"
    resolved_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.focus_module is not None:
        _atomic_write_json(
            run_dir / "module_focus_audit.json",
            {
                "schema": "cad_vla_flow.module_focus_training.v1",
                "module": args.focus_module,
                "initial_checkpoint": args.initialize_from.resolve().as_posix(),
                "trainable_parameter_names": list(focused_parameter_names),
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ),
                "loss_config": active_loss_cfg,
            },
        )
    validation_seed = int(train_cfg.get("validation_seed", seed + 1))
    best_path = run_dir / "best.pt"
    best_metadata_path = run_dir / "best_validation.json"
    best_score = math.inf
    best_step: int | None = None
    if args.resume is not None and best_path.exists():
        if not best_metadata_path.is_file():
            raise RuntimeError(
                f"best checkpoint exists without its validation metadata: {best_path}"
            )
        best_metadata = json.loads(best_metadata_path.read_text(encoding="utf-8"))
        if int(best_metadata.get("validation_seed", -1)) != validation_seed:
            raise ValueError("resume changed training.validation_seed for existing best.pt")
        configured_weights = _validation_selection_weights(train_cfg)
        if best_metadata.get("weights") != configured_weights:
            raise ValueError("resume changed training.best_validation_metric for existing best.pt")
        best_score = float(best_metadata["score"])
        best_step = int(best_metadata["step"])

    def save(step: int, name: str) -> Path:
        return _save_checkpoint(
            run_dir / name,
            step=step,
            model=model,
            optimizer=optimizer,
            model_cfg=model_cfg,
            action_space=action_space,
            vocab_path=vocab_path,
            distance_fsq=distance_fsq,
            parameter_execution_contract=parameter_execution_contract,
            dataset_contracts=dataset_contracts,
            config_path=config_path,
            config=config,
            dataset_admission=dataset_admission,
        )

    _set_module_focus_train_mode(model, args.focus_module)
    iterator = iter(train_loader)
    for step in range(start_step + 1, maximum_steps + 1):
        _set_module_focus_train_mode(model, args.focus_module)
        if model.dense_point_memory:
            warmup = max(0, int((config.get("optimizer") or {}).get("warmup_steps", 0)))
            learning_rate = float(config["optimizer"]["lr"]) * min(1.0, step / max(1, warmup))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
        try:
            raw = next(iterator)
        except StopIteration:
            train_dataset.set_epoch(step)
            iterator = iter(train_loader)
            raw = next(iterator)
        batch = _move(raw, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
            loss, metrics = model.compute_losses(batch, active_loss_cfg)
        if model.dense_point_memory and step == start_step + 1:
            _atomic_write_json(run_dir / "first_batch_shapes.json", model.last_geometry_shapes)
            print("[R21] actual tensor shapes: " + json.dumps(model.last_geometry_shapes), flush=True)
        if not torch.isfinite(loss):
            nonfinite_components = {
                name: value
                for name, value in metrics.items()
                if isinstance(value, (int, float))
                and not math.isfinite(float(value))
            }
            raise FloatingPointError(
                f"Non-finite causal flow loss at step {step}: "
                f"{float(loss.detach())}; "
                f"nonfinite_components={nonfinite_components}"
            )
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if not math.isfinite(float(gradient_norm)):
            raise FloatingPointError(f"Non-finite gradient norm at step {step}")
        optimizer.step()
        record = {
            "event": "train",
            "step": step,
            **{f"train/{key}": value for key, value in metrics.items()},
            "train/grad_norm": float(gradient_norm),
            "train/lr": float(optimizer.param_groups[0]["lr"]),
        }
        if step % log_every == 0 or step == 1:
            print(json.dumps(record, ensure_ascii=False), flush=True)
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        # Persist the scheduled training step before validation, which can fail
        # independently. The checkpoint still passes all normal resume contracts.
        if save_every and step % save_every == 0:
            save(step, f"checkpoint_step_{step:06d}.pt")
            save(step, "latest.pt")
        if eval_every and step % eval_every == 0:
            validation = evaluate(
                model,
                val_loader,
                device,
                active_loss_cfg,
                max_batches=int(train_cfg.get("val_max_batches", 4)),
                autocast_enabled=autocast_enabled,
                autocast_dtype=autocast_dtype,
                deterministic_seed=validation_seed,
            )
            selection_score, selection_weights = _validation_selection_score(
                validation, train_cfg
            )
            validation_record = {
                "event": "validation",
                "step": step,
                "validation_seed": validation_seed,
                "val/checkpoint_selection_score": selection_score,
                **validation,
            }
            print(json.dumps(validation_record, ensure_ascii=False), flush=True)
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(validation_record, ensure_ascii=False, separators=(",", ":")) + "\n")
            if selection_score < best_score:
                save(step, "best.pt")
                best_score = selection_score
                best_step = step
                _atomic_write_json(
                    best_metadata_path,
                    {
                        "schema": "cad_vla_flow.best_validation_checkpoint.v1",
                        "step": step,
                        "score": selection_score,
                        "lower_is_better": True,
                        "validation_seed": validation_seed,
                        "weights": selection_weights,
                        "metrics": validation,
                        "checkpoint": best_path.as_posix(),
                    },
                )
    if best_step is None:
        raise RuntimeError(
            "No best.pt was produced; configure eval_every_steps so validation runs "
            "at least once before max_train_steps"
        )
    final = save(maximum_steps, "final.pt")
    save(maximum_steps, "latest.pt")
    print(json.dumps({
        "status": "PASS",
        "checkpoint": final.as_posix(),
        "best_checkpoint": best_path.as_posix(),
        "best_step": best_step,
        "best_validation_score": best_score,
        "steps": maximum_steps,
    }, ensure_ascii=False))


if __name__ == "__main__":
    # Environment variables are expanded by the shared CAD-VLA config loader.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
