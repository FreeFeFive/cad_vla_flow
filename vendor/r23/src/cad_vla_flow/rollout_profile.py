"""Strict one-step inference with learned Action, State, Delta and Profile Flow.

Unlike the legacy smoke rollout, this module never calls the point-delta
primitive solver.  Every executable curve is decoded by Profile Flow, strictly
validated, compiled and sent to the real FreeCAD/OpenCascade executor.  The
primary geometric comparison is the real next state, not the final goal.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from cad_foundation.training.train_cad_vla import load_config, resolve_path
from cad_foundation.vla.action_ir import CanonicalActionIR, EntityReference, GeometryArgument
from cad_foundation.vla.executor import (
    CandidateScoreWeights,
    ExecutionContext,
    rank_execution_results,
    score_execution_result,
)
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

from cad_vla_flow.dataset import (
    FusionFlowMatchingDataset,
    SUPPORTED_EXTENT_DEFINITION,
    SUPPORTED_EXTENT_MODE,
    assert_profile_normalization_scale_policy,
    flow_matching_collate,
    shared_profile_normalization_scale,
    support_plane_from_entity,
)
from cad_vla_flow.check_profile_capacity import validate_configured_capacity
from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    assert_cad_length_quantization_contract,
)
from cad_vla_flow.dataset_contract import (
    DATASET_CONTRACT_SET_SCHEMA,
    assert_dataset_contract,
    assert_dataset_contract_set,
    build_dataset_contract,
)
from cad_vla_flow.executor import CompiledProfileFreeCADExecutor
from cad_vla_flow.geals_search import (
    GEALS_SEARCH_SCHEMA,
    AdaptiveTopKPolicy,
    EffectCandidate,
    adaptive_top_k,
    effect_signature_from_prediction,
    normalized_entropy,
    prune_effect_equivalent,
)
from cad_vla_flow.nested_module_search import (
    normalise_nested_module_topk,
    profile_fsq_prefix_acceptance,
)
from cad_vla_flow.repair_search import normalize_search, choose_page, STAGES
from cad_vla_flow.curve_contract import (
    configured_curve_replacement,
    configured_profile_curve_types,
)
from cad_vla_flow.action_contract import (
    ACTION_CONTRACT_SCHEMA,
    ACTION_SLOT_NAMES,
    ActionSpace,
)
from cad_vla_flow.causal_model import CADFlowMatchingSmokeModel
from cad_vla_flow.parameter_contract import (
    Direction,
    OrderedMagnitudeFSQ,
    ParameterContractError,
    ParameterExecutionContract,
    extent_rule,
)
from cad_vla_flow.profile_compiler import (
    PROFILE_GEOMETRY_FSQ_PROVENANCE_SCHEMA,
    ProfileCompilerConfig,
    StrictProfileCompiler,
)
from cad_vla_flow.profile_flow import (
    ProfileFlowCapacity,
    ProfileSketchFlow,
    ProfileTopology,
    _to_profile_geometry_slots,
    continuous_from_schema_tensors,
    topology_from_schema_tensors,
)
from cad_vla_flow.profile_geometry_contract import (
    PROFILE_CHECKPOINT_SCHEMA,
    PROFILE_GEOMETRY_FLOW_CONTRACT,
    PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256,
    PROFILE_ROLLOUT_SCHEMA,
    PROFILE_TRAINING_OBJECTIVE_CONTRACT,
    PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256,
    SOFTWARE_VERSION,
    assert_runtime_profile_geometry_fsq_contract_matches,
    assert_profile_geometry_flow_contract,
    assert_profile_training_objective_contract,
    validate_runtime_profile_geometry_fsq_config,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
    ProfileCapacity,
    ProfileSchema,
    SupportPlane,
)


ROLLOUT_SCHEMA = PROFILE_ROLLOUT_SCHEMA
CHECKPOINT_SCHEMA = PROFILE_CHECKPOINT_SCHEMA
CAUSAL_INFERENCE_ORDER = (
    "sample_skeletons",
    "predict_skeleton_prior",
    "sample_profiles",
    "encode_profile",
    "sample_parameter_plans",
    "sample_distance_residual",
    "predict_full_effects",
    "compile_execute",
)
GEALS_CAUSAL_INFERENCE_ORDER = (
    "topk_skeletons",
    "predict_skeleton_prior",
    "effect_cluster_skeletons",
    "sample_profiles",
    "encode_profile",
    "topk_parameter_plans",
    "sample_distance_residual",
    "predict_full_effects",
    "effect_cluster_full_actions",
    "compile_execute_top8",
)
NESTED_MODULE_CAUSAL_INFERENCE_ORDER = (
    "topk_skeletons",
    "predict_skeleton_prior",
    "sample_profile_topology_trajectories",
    "factorized_topk_profile_geometry_fsq_per_topology",
    "sample_profile_geometry_residual_trajectories_per_fsq",
    "topk_parameter_plans_per_profile",
    "sample_distance_residual_trajectories_per_parameter",
    "predict_full_effects",
    "compile_execute_every_complete_candidate",
)
SERIAL_TOP8_CAUSAL_INFERENCE_ORDER = (
    "top8_skeletons",
    "serial_expand_top8_profile_topology_then_oracle_retain8",
    "serial_expand_top8_profile_geometry_fsq_then_oracle_retain8",
    "serial_expand_8_profile_residual_trajectories_then_oracle_retain8",
    "serial_expand_top8_parameter_plans_then_oracle_retain8",
    "serial_expand_8_distance_residual_trajectories_then_oracle_retain8",
    "compile_execute_retained_top8",
)
MODEL_PAGED_TOP8_CAUSAL_INFERENCE_ORDER = tuple(
    step.replace("oracle_retain8", "model_diverse_page_retain8")
    for step in SERIAL_TOP8_CAUSAL_INFERENCE_ORDER
)
PROFILE_INTERNAL_CAUSAL_ORDER = (
    "profile_topology",
    "profile_geometry_fsq",
    "profile_geometry_residual",
)
POINTERCAD_ROLLOUT_BATCH_KEYS = (
    "pointercad_face_grids",
    "pointercad_face_mask",
    "pointercad_edge_grids",
    "pointercad_edge_faces",
    "pointercad_edge_mask",
    "pointercad_edge_reverse_index",
)
ORACLE_MODULE_NAMES = frozenset({
    "operation",
    "pointer",
    "profile",
    "extent",
    "direction",
    "distance_fsq",
    "distance_residual",
})


def _pointercad_rollout_dataset_kwargs(
    model_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Bind rollout data loading to the checkpoint Pointer-CAD contract."""

    pointer_brep_cfg = model_cfg.get("pointer_brep_encoder")
    if pointer_brep_cfg is not None and not isinstance(pointer_brep_cfg, dict):
        raise ValueError("model.pointer_brep_encoder must be a mapping")
    # Match CADFlowMatchingSmokeModel: an absent/empty block selects the
    # faithful Pointer-CAD encoder, while enabled=false selects the legacy
    # topology encoder.
    pointercad_enabled = bool(
        (pointer_brep_cfg or {"enabled": True}).get("enabled", True)
    )
    require_pointercad_brep = bool(
        data_cfg.get("require_pointercad_brep", False)
    )
    pointercad_brep_index = data_cfg.get("pointercad_brep_index")
    if pointercad_enabled and not require_pointercad_brep:
        raise ValueError(
            "Pointer-CAD checkpoint rollout requires "
            "data.require_pointercad_brep=true"
        )
    if pointercad_enabled and not pointercad_brep_index:
        raise ValueError(
            "Pointer-CAD checkpoint rollout requires "
            "data.pointercad_brep_index"
        )
    return pointercad_enabled, {
        "pointer_brep_topology_index": data_cfg.get(
            "pointer_brep_topology_index"
        ),
        "pointer_face_samples": int(data_cfg.get("pointer_face_samples", 64)),
        "pointer_equivalence_offset_mm": float(
            data_cfg.get("pointer_equivalence_offset_mm", 0.001)
        ),
        "pointer_equivalence_normal_error": float(
            data_cfg.get("pointer_equivalence_normal_error", 1.0e-6)
        ),
        "require_pointer_brep_topology": bool(
            data_cfg.get("require_pointer_brep_topology", True)
        ),
        "pointercad_brep_index": pointercad_brep_index,
        "pointercad_max_edges": int(data_cfg.get("pointercad_max_edges", 1000)),
        "require_pointercad_brep": require_pointercad_brep,
    }


def _assert_pointercad_rollout_batch(
    batch: dict[str, Any],
    *,
    enabled: bool,
) -> None:
    """Fail before model construction if a faithful rollout lost B-Rep data."""

    if not enabled:
        return
    missing = [key for key in POINTERCAD_ROLLOUT_BATCH_KEYS if key not in batch]
    if missing:
        raise ValueError(
            "Pointer-CAD rollout dataset is missing required tensors before "
            f"model construction: {missing}"
        )
    non_tensors = [
        key
        for key in POINTERCAD_ROLLOUT_BATCH_KEYS
        if not isinstance(batch[key], torch.Tensor)
    ]
    if non_tensors:
        raise TypeError(
            "Pointer-CAD rollout batch values must be tensors: "
            f"{non_tensors}"
        )


def _resolve_pointer_intervention(
    *,
    mode: str,
    pointer_local_id: int | None,
    item: dict[str, Any],
) -> tuple[int | None, dict[str, Any]]:
    """Resolve predicted, dataset-oracle, or externally fixed support faces."""

    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in {"predicted", "oracle", "fixed"}:
        raise ValueError(f"unsupported pointer mode: {mode!r}")
    if normalized_mode == "predicted":
        if pointer_local_id is not None:
            raise ValueError("--pointer-local-id requires --pointer-mode fixed")
        return None, {
            "mode": "predicted",
            "forced": False,
            "policy_log_probability": "joint_operation_pointer",
        }
    if normalized_mode == "oracle":
        if pointer_local_id is not None:
            raise ValueError("oracle pointer mode forbids --pointer-local-id")
        skeleton = item.get("skeleton_slots")
        if not isinstance(skeleton, torch.Tensor) or skeleton.numel() < 2:
            raise ValueError("oracle pointer mode requires dataset skeleton_slots")
        resolved = int(skeleton[1].item())
        source = "dataset_ground_truth"
    else:
        if pointer_local_id is None:
            raise ValueError("fixed pointer mode requires --pointer-local-id")
        resolved = int(pointer_local_id)
        source = "external_local_entity_id"
    mask = item.get("pointer_mask")
    entities = item.get("entities")
    if not isinstance(mask, torch.Tensor) or mask.ndim != 1:
        raise ValueError("pointer intervention requires a 1D pointer_mask")
    if not isinstance(entities, list) or not 0 <= resolved < len(entities):
        raise ValueError("forced pointer is outside the entity table")
    if resolved >= mask.shape[0] or not bool(mask[resolved]):
        raise ValueError("forced pointer is not an eligible support face")
    return resolved, {
        "mode": normalized_mode,
        "forced": True,
        "source": source,
        "pointer_local_id": resolved,
        "pointer_stable_id": str(entities[resolved]["stable_id"]),
        "policy_log_probability": (
            "conditional_operation_given_external_pointer; "
            "forced_pointer_contributes_zero_log_probability"
        ),
    }


def _resolve_oracle_modules(
    raw: str,
    *,
    pointer_mode: str,
) -> tuple[frozenset[str], dict[str, Any]]:
    """Normalize explicit module interventions and their causal dependencies."""

    requested = {
        value.strip().lower()
        for value in str(raw or "").split(",")
        if value.strip()
    }
    unknown = sorted(requested - ORACLE_MODULE_NAMES)
    if unknown:
        raise ValueError(f"unknown oracle modules: {unknown}")
    effective = set(requested)
    if pointer_mode == "oracle":
        effective.add("pointer")
    # A GT Profile is expressed in the GT support-face UV frame.  A bounded
    # distance residual is defined only inside its GT direction and FSQ cell.
    dependencies: dict[str, list[str]] = {}
    if "profile" in effective and "pointer" not in effective:
        effective.add("pointer")
        dependencies["profile"] = ["pointer"]
    if "distance_residual" in effective:
        added = []
        for name in ("direction", "distance_fsq"):
            if name not in effective:
                effective.add(name)
                added.append(name)
        if added:
            dependencies["distance_residual"] = added
    return frozenset(effective), {
        "schema": "cad_vla_flow.module_oracle_intervention.v1",
        "requested_modules": sorted(requested),
        "effective_modules": sorted(effective),
        "causal_dependencies_added": dependencies,
        "forced_values_contribute_zero_policy_log_probability": True,
        "diagnostic_only_not_autonomous": bool(effective),
    }


def _oracle_profile_payload(
    model: CADFlowMatchingSmokeModel,
    batch: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, object]]:
    """Return the canonical GT Profile with complete FSQ provenance tensors."""

    if model.profile_flow is None:
        raise RuntimeError("oracle Profile requires model.profile_flow")
    tensors = {
        name: value.clone()
        for name, value in model._profile_target_tensors(batch).items()
    }
    topology = topology_from_schema_tensors(tensors, model.profile_flow.capacity)
    masks = topology.valid_masks(model.profile_flow.capacity)
    continuous = continuous_from_schema_tensors(
        tensors, topology, model.profile_flow.capacity
    )
    values, active = _to_profile_geometry_slots(
        continuous, topology, masks, model.profile_flow.capacity
    )
    encoded = model.profile_flow.geometry_fsq.encode_torch(
        values,
        model.profile_flow.geometry_fsq.slot_kinds,
        active,
    )
    zero = torch.zeros(1, dtype=torch.float32, device=values.device)
    diagnostics: dict[str, object] = {
        "profile_topology_log_probability": zero,
        "profile_geometry_fsq_log_probability": zero.clone(),
        "profile_geometry_fsq_codes": encoded.codes,
        "profile_geometry_fsq_active_mask": active,
        "profile_geometry_residual_latent": encoded.residual_latent,
        "profile_geometry_residual_unit": encoded.residual_unit,
        "profile_geometry_interval_features": encoded.interval_features,
        "profile_geometry_fsq_contract_sha256": (
            model.profile_flow.geometry_fsq.contract_sha256
        ),
        "profile_geometry_fsq_search": "dataset_ground_truth",
        "profile_geometry_fsq_beam_width": 1,
        "profile_geometry_fsq_beam_rank": 0,
        "profile_topology_search": "dataset_ground_truth",
        "raw_absolute_geometry_fallback_used": False,
    }
    return tensors, zero, diagnostics


def _oracle_distance_payload(
    model: CADFlowMatchingSmokeModel,
    batch: dict[str, Any],
    parameter_slots: torch.Tensor,
    distance_valid: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return the exact GT within-bin residual for a GT direction/FSQ cell."""

    if not bool(distance_valid.all()):
        raise ValueError("oracle distance residual requires a valid distance slot")
    gt_parameter = batch["parameter_slots"][0].long()
    if not torch.equal(parameter_slots[0, 1:], gt_parameter[1:]):
        raise ValueError(
            "oracle distance residual requires GT direction and distance FSQ parents"
        )
    interval = model.fsq_interval_features(parameter_slots)
    latent = batch["distance_residual_latent_target"].float().reshape(1, 1)
    residual = batch["distance_residual_unit_target"].float().reshape(1, 1)
    distance_mm = batch["signed_distance_mm"].float().reshape(1, 1)
    scale = batch["normalization_scale"].float().reshape(1, 1)
    return {
        "interval_features": interval,
        "residual_latent": latent,
        "residual_unit": residual,
        "signed_distance_mm": distance_mm,
        "signed_distance_normalized": distance_mm / scale,
    }


def _full_candidate_score(
    *,
    skeleton_log_probability: float,
    profile_log_probability: float,
    parameter_log_probability: float,
    full_state_goal_mse: float,
) -> tuple[float, float]:
    """Score only after the entire executable action has been assembled."""

    values = (
        skeleton_log_probability,
        profile_log_probability,
        parameter_log_probability,
        full_state_goal_mse,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("full candidate score inputs must be finite")
    combined = sum(float(value) for value in values[:3])
    return combined, combined - 5.0 * float(full_state_goal_mse)


def _profile_topology_fingerprint(topology: ProfileTopology) -> str:
    """Stable value identity used only to remove duplicate CTMC trajectories."""

    digest = hashlib.sha256()
    for name, value in sorted(topology.tensors().items()):
        tensor = value.detach().to("cpu").contiguous()
        digest.update(name.encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _topology_hamming_error(
    candidate: ProfileTopology,
    target: ProfileTopology,
) -> int:
    """Deterministic structural distance used by the diagnostic oracle."""

    candidate_tensors = candidate.tensors()
    target_tensors = target.tensors()
    if candidate_tensors.keys() != target_tensors.keys():
        return 1_000_000
    return sum(
        int(candidate_tensors[name].ne(target_tensors[name]).sum().item())
        for name in target_tensors
    )


def _diagnostic_tensor(
    diagnostics: dict[str, object],
    name: str,
) -> torch.Tensor:
    value = diagnostics.get(name)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"serial Top-8 diagnostic {name} must be a tensor")
    return value


def _profile_fsq_oracle_error(
    candidate: dict[str, object],
    target: dict[str, object],
) -> tuple[int, float]:
    candidate_codes = _diagnostic_tensor(
        candidate, "profile_geometry_fsq_codes"
    )
    candidate_active = _diagnostic_tensor(
        candidate, "profile_geometry_fsq_active_mask"
    ).bool()
    target_codes = _diagnostic_tensor(target, "profile_geometry_fsq_codes")
    target_active = _diagnostic_tensor(
        target, "profile_geometry_fsq_active_mask"
    ).bool()
    if candidate_codes.shape != target_codes.shape or (
        candidate_active.shape != target_active.shape
    ):
        return 1_000_000, float("inf")
    mask_error = int(candidate_active.ne(target_active).sum().item())
    active = target_active
    if not bool(active.any()):
        return mask_error, 0.0
    code_error = float(
        candidate_codes[active].sub(target_codes[active]).abs().float().mean().item()
    )
    return mask_error, code_error


def _profile_residual_oracle_error(
    candidate: dict[str, object],
    target: dict[str, object],
) -> tuple[int, float]:
    candidate_active = _diagnostic_tensor(
        candidate, "profile_geometry_fsq_active_mask"
    ).bool()
    target_active = _diagnostic_tensor(
        target, "profile_geometry_fsq_active_mask"
    ).bool()
    candidate_residual = _diagnostic_tensor(
        candidate, "profile_geometry_residual_unit"
    ).float()
    target_residual = _diagnostic_tensor(
        target, "profile_geometry_residual_unit"
    ).float()
    if candidate_residual.shape != target_residual.shape or (
        candidate_active.shape != target_active.shape
    ):
        return 1_000_000, float("inf")
    mask_error = int(candidate_active.ne(target_active).sum().item())
    active = target_active
    if not bool(active.any()):
        return mask_error, 0.0
    residual_mse = float(
        candidate_residual[active]
        .sub(target_residual[active])
        .square()
        .mean()
        .item()
    )
    return mask_error, residual_mse


def _profile_sampling_steps(
    inference: dict[str, Any],
) -> tuple[int, int, int]:
    """Resolve the three v3.2 Profile stages without a legacy fallback."""

    if "profile_geometry_steps" in inference:
        raise ValueError(
            "legacy inference.profile_geometry_steps is ambiguous and forbidden; "
            "configure profile_geometry_fsq_steps and "
            "profile_geometry_residual_steps separately"
        )
    names = (
        "profile_topology_steps",
        "profile_geometry_fsq_steps",
        "profile_geometry_residual_steps",
    )
    values: list[int] = []
    for name in names:
        value = inference.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"inference.{name} must be a positive integer")
        values.append(value)
    return values[0], values[1], values[2]


def _sparse_profile_geometry_audit(
    diagnostics: dict[str, object],
    *,
    expected_contract_sha256: str,
    expected_total_log_probability: float,
) -> tuple[float, float, dict[str, object]]:
    """Validate Profile sampling diagnostics and remove dense padding.

    The rollout JSON contains only active ``[profile, loop, curve, slot]``
    scalars.  Parallel arrays keep the exact code/cell/residual association
    auditable without serializing the large padded Profile capacity tensor.
    """

    if diagnostics.get("raw_absolute_geometry_fallback_used") is not False:
        raise ValueError(
            "Profile sampler must explicitly prove raw geometry fallback=false"
        )
    contract_sha256 = diagnostics.get(
        "profile_geometry_fsq_contract_sha256"
    )
    if contract_sha256 != expected_contract_sha256:
        raise ValueError(
            "Profile sampler/checkpoint geometry FSQ contract digests differ"
        )

    def scalar(name: str) -> float:
        value = diagnostics.get(name)
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError(f"Profile diagnostic {name} must be one tensor scalar")
        result = float(value.detach().cpu().reshape(-1)[0])
        if not math.isfinite(result):
            raise ValueError(f"Profile diagnostic {name} must be finite")
        return result

    topology_logp = scalar("profile_topology_log_probability")
    geometry_fsq_logp = scalar("profile_geometry_fsq_log_probability")
    if not math.isclose(
        expected_total_log_probability,
        topology_logp + geometry_fsq_logp,
        rel_tol=1.0e-6,
        abs_tol=1.0e-5,
    ):
        raise ValueError(
            "Total Profile log probability must equal topology plus geometry "
            "FSQ log probability exactly once"
        )

    tensor_names = (
        "profile_geometry_fsq_codes",
        "profile_geometry_fsq_active_mask",
        "profile_geometry_residual_latent",
        "profile_geometry_residual_unit",
        "profile_geometry_interval_features",
    )
    tensors: dict[str, torch.Tensor] = {}
    for name in tensor_names:
        value = diagnostics.get(name)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Profile diagnostic {name} must be a tensor")
        tensors[name] = value.detach().cpu()

    codes = tensors["profile_geometry_fsq_codes"]
    active = tensors["profile_geometry_fsq_active_mask"]
    residual_latent = tensors["profile_geometry_residual_latent"]
    residual_unit = tensors["profile_geometry_residual_unit"]
    intervals = tensors["profile_geometry_interval_features"]
    if active.dtype != torch.bool or active.ndim != 5 or active.shape[0] != 1:
        raise ValueError(
            "Profile geometry active mask must be bool [1,P,L,C,5]"
        )
    if (
        codes.shape != active.shape
        or residual_latent.shape != active.shape
        or residual_unit.shape != active.shape
        or intervals.shape != (*active.shape, 3)
    ):
        raise ValueError("Profile FSQ diagnostic tensor shapes differ")
    if not active.any():
        raise ValueError("Profile FSQ audit has no active geometry scalar")
    if (
        codes[~active].ne(0).any()
        or residual_latent[~active].ne(0).any()
        or residual_unit[~active].ne(0).any()
        or intervals[~active].ne(0).any()
    ):
        raise ValueError("Profile FSQ inactive padding must be canonical zero")
    if (
        not torch.isfinite(residual_latent).all()
        or not torch.isfinite(residual_unit).all()
        or not torch.isfinite(intervals).all()
    ):
        raise ValueError("Profile FSQ audit contains non-finite values")

    active_without_batch = active[0]
    active_indices = torch.nonzero(
        active_without_batch, as_tuple=False
    )
    index_tuple = tuple(active_indices.unbind(1))
    return topology_logp, geometry_fsq_logp, {
        "schema": "cad_vla_flow.profile_geometry_fsq_sparse_audit.v1",
        "contract_sha256": contract_sha256,
        "raw_absolute_geometry_fallback_used": False,
        "index_columns": ["profile", "loop", "curve", "slot"],
        "interval_columns": ["lower", "center", "upper"],
        "active_scalar_count": int(active_indices.shape[0]),
        "active_indices": active_indices.tolist(),
        "codes": codes[0][index_tuple].long().tolist(),
        "residual_latent": residual_latent[0][index_tuple].float().tolist(),
        "residual_unit": residual_unit[0][index_tuple].float().tolist(),
        "intervals": intervals[0][index_tuple].float().tolist(),
    }


def _json_payload_sha256(value: object) -> str:
    """Use the compiler's exact finite JSON digest algorithm."""

    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _profile_geometry_fsq_provenance(
    *,
    profile_tensors: dict[str, torch.Tensor],
    profile_schema: ProfileSchema,
    profile_flow: ProfileSketchFlow,
    sampling_diagnostics: dict[str, object],
    sparse_audit: dict[str, object],
) -> dict[str, object]:
    """Re-encode the decoded Profile before granting compiler authority."""

    sampled_codes = sampling_diagnostics.get("profile_geometry_fsq_codes")
    sampled_active = sampling_diagnostics.get(
        "profile_geometry_fsq_active_mask"
    )
    if not isinstance(sampled_codes, torch.Tensor) or not isinstance(
        sampled_active, torch.Tensor
    ):
        raise ValueError("Profile sampling diagnostics omit FSQ code tensors")
    topology = topology_from_schema_tensors(
        profile_tensors, profile_flow.capacity
    )
    masks = topology.valid_masks(profile_flow.capacity)
    continuous = continuous_from_schema_tensors(
        profile_tensors, topology, profile_flow.capacity
    )
    values, reencoded_active = _to_profile_geometry_slots(
        continuous,
        topology,
        masks,
        profile_flow.capacity,
    )
    reencoded = profile_flow.geometry_fsq.encode_torch(
        values,
        profile_flow.geometry_fsq.slot_kinds,
        reencoded_active,
    )
    reencode_codes_match = bool(
        torch.equal(reencoded_active, sampled_active)
        and torch.equal(reencoded.codes, sampled_codes)
    )
    if not reencode_codes_match:
        raise ValueError(
            "Decoded Profile does not re-encode to its sampled geometry FSQ codes"
        )

    topology_payload = {
        "schema": "cad_vla_flow.profile_topology_payload.v1",
        "fields": {
            name: tensor.detach().cpu().tolist()
            for name, tensor in sorted(topology.tensors().items())
        },
    }
    code_payload = {
        "schema": "cad_vla_flow.profile_geometry_fsq_code_residual_payload.v1",
        "index_columns": sparse_audit["index_columns"],
        "active_indices": sparse_audit["active_indices"],
        "codes": sparse_audit["codes"],
        "residual_latent": sparse_audit["residual_latent"],
        "residual_unit": sparse_audit["residual_unit"],
        "intervals": sparse_audit["intervals"],
    }
    return {
        "schema": PROFILE_GEOMETRY_FSQ_PROVENANCE_SCHEMA,
        "contract_sha256": profile_flow.geometry_fsq.contract_sha256,
        "topology_payload_sha256": _json_payload_sha256(topology_payload),
        "code_payload_sha256": _json_payload_sha256(code_payload),
        "decoded_profile_payload_sha256": _json_payload_sha256(
            profile_schema.to_dict()
        ),
        "active_code_count": int(sparse_audit["active_scalar_count"]),
        "reencode_codes_match": True,
        "raw_absolute_geometry_fallback_used": False,
    }


def _validate_checkpoint_schema(checkpoint: dict[str, Any]) -> str:
    if checkpoint.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(
            f"Profile rollout requires {CHECKPOINT_SCHEMA}, "
            f"got {checkpoint.get('schema')!r}"
        )
    return CHECKPOINT_SCHEMA


def _configured_ordered_fsq(config: dict[str, Any]) -> OrderedMagnitudeFSQ:
    payload = ((config.get("model") or {}).get("ordered_magnitude_fsq"))
    if not isinstance(payload, dict):
        raise ValueError(
            "model.ordered_magnitude_fsq must contain the complete formal FSQ contract"
        )
    return OrderedMagnitudeFSQ.from_dict(payload)


def _configured_parameter_execution_contract(
    config: dict[str, Any],
    vocab: FusionPointDeltaVocabulary,
    distance_fsq: OrderedMagnitudeFSQ,
) -> ParameterExecutionContract:
    payload = ((config.get("model") or {}).get(
        "parameter_execution_contract"
    ))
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


def _validate_checkpoint_causal_contracts(
    checkpoint: dict[str, Any],
    *,
    action_space: ActionSpace,
    distance_fsq: OrderedMagnitudeFSQ,
    parameter_execution_contract: ParameterExecutionContract,
    profile_geometry_fsq_config: dict[str, object],
) -> None:
    if checkpoint.get("action_contract_schema") != ACTION_CONTRACT_SCHEMA:
        raise ValueError("Checkpoint/current causal Action contracts differ")
    if checkpoint.get("action_space") != action_space.__dict__:
        raise ValueError("Checkpoint/current causal ActionSpace values differ")
    if checkpoint.get("ordered_magnitude_fsq") != distance_fsq.to_dict():
        raise ValueError("Checkpoint/current ordered magnitude FSQ contracts differ")
    if checkpoint.get("ordered_magnitude_fsq_sha256") != distance_fsq.contract_sha256:
        raise ValueError("Checkpoint ordered magnitude FSQ digest is missing or differs")
    if (
        checkpoint.get("parameter_execution_contract")
        != parameter_execution_contract.to_dict()
        or checkpoint.get("parameter_execution_contract_sha256")
        != parameter_execution_contract.contract_sha256
    ):
        raise ValueError(
            "Checkpoint/current Parameter Execution contracts differ"
        )
    if (
        checkpoint.get("profile_representation_contract")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
    ):
        raise ValueError(
            "Checkpoint/current shared-vertex Profile representation contracts differ"
        )
    if (
        checkpoint.get("profile_representation_sha256")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
    ):
        raise ValueError(
            "Checkpoint shared-vertex Profile representation digest is missing or differs"
        )
    assert_profile_geometry_flow_contract(
        checkpoint.get("profile_geometry_flow_contract"),
        checkpoint.get("profile_geometry_flow_contract_sha256"),
        label="Rollout checkpoint",
    )
    assert_runtime_profile_geometry_fsq_contract_matches(
        checkpoint.get("profile_geometry_fsq_contract"),
        checkpoint.get("profile_geometry_fsq_contract_sha256"),
        expected_config=profile_geometry_fsq_config,
        label="Rollout checkpoint",
    )
    assert_profile_training_objective_contract(
        checkpoint.get("profile_training_objective_contract"),
        checkpoint.get("profile_training_objective_contract_sha256"),
        label="Rollout checkpoint",
    )


def _extent_compatibility(
    vocab: FusionPointDeltaVocabulary,
    contract: ParameterExecutionContract,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    """Build the exact vocabulary-indexed parameter compatibility table.

    Unsupported vocabulary entries keep stable token ids but receive no valid
    class in any downstream mask and can therefore never be sampled.
    """

    if contract.vocabulary_extent_types != tuple(vocab.extent_types):
        raise ValueError("Parameter Execution contract vocabulary differs")
    _, executable, directions, distance_valid = contract.tensors()
    report: list[dict[str, Any]] = []
    for index, extent in enumerate(vocab.extent_types):
        if not executable[index]:
            report.append({
                "extent_id": index,
                "extent_type": extent,
                "executable": False,
                "allowed_directions": [],
                "distance_valid": False,
            })
            continue
        try:
            rule = extent_rule(extent)
        except ParameterContractError as exc:
            raise ValueError(
                f"Vocabulary extent {extent!r} has no formal parameter rule"
            ) from exc
        report.append({
            "extent_id": index,
            "extent_type": extent,
            "executable": True,
            "kind": rule.kind.value,
            "allowed_directions": [
                direction.label for direction in rule.allowed_directions
            ],
            "magnitude_count": rule.magnitude_count,
            "distance_valid": bool(distance_valid[index]),
        })
    return executable, directions, distance_valid, report


def _validate_checkpoint_profile_normalization(
    checkpoint: dict[str, Any],
) -> str:
    return assert_profile_normalization_scale_policy(
        checkpoint.get("profile_normalization_scale_policy"),
        label="rollout checkpoint",
    )


def _validate_checkpoint_cad_length_quantization(
    checkpoint: dict[str, Any],
) -> dict[str, object]:
    value = checkpoint.get("cad_length_quantization")
    assert_cad_length_quantization_contract(
        value,
        label="rollout checkpoint CAD length quantization",
    )
    digest = checkpoint.get("cad_length_quantization_sha256")
    if digest != CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256:
        raise ValueError(
            "Rollout checkpoint CAD length quantization digest differs: "
            f"checkpoint={digest!r}, "
            f"expected={CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256!r}"
        )
    return copy.deepcopy(dict(value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--dataset-split",
        choices=("val", "test"),
        default="val",
        help="Checkpoint-bound dataset role used for strict manifest validation.",
    )
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-candidates", type=int)
    parser.add_argument("--execute-top-k", type=int)
    parser.add_argument("--freecad-cmd", default="freecadcmd")
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument(
        "--pointer-mode",
        choices=("predicted", "oracle", "fixed"),
        default="predicted",
    )
    parser.add_argument("--pointer-local-id", type=int)
    parser.add_argument(
        "--oracle-modules",
        default="",
        help=(
            "Comma-separated diagnostic GT modules: operation,pointer,profile,"
            "extent,direction,distance_fsq,distance_residual"
        ),
    )
    parser.add_argument("--require-success", action="store_true")
    return parser.parse_args()


def _move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _expand(encoded: dict[str, torch.Tensor], count: int) -> dict[str, torch.Tensor]:
    return {
        key: value.expand(count, *value.shape[1:])
        for key, value in encoded.items()
    }


def _slice_encoded(
    encoded: dict[str, torch.Tensor], index: int
) -> dict[str, torch.Tensor]:
    """Keep Profile sampling failures local to one rollout candidate."""

    return {key: value[index : index + 1] for key, value in encoded.items()}


def _score_weights(config: dict[str, Any]) -> CandidateScoreWeights:
    values = ((config.get("inference") or {}).get("score_weights") or {})
    return CandidateScoreWeights(
        policy=float(values.get("policy", 0.1)),
        learned_value=0.0,
        execution=float(values.get("execution", 1.0)),
        solid_validity=float(values.get("solid_validity", 1.0)),
        goal_distance=float(values.get("goal_distance", 4.0)),
        goal_fscore=float(values.get("goal_fscore", 1.0)),
        constraints=float(values.get("constraints", 0.5)),
        program_cost=float(values.get("program_cost", 0.05)),
    )


def _success_thresholds(config: dict[str, Any]) -> dict[str, float]:
    values = ((config.get("inference") or {}).get("success_thresholds") or {})
    return {
        "max_point_chamfer_norm": float(values.get("max_point_chamfer_norm", 0.05)),
        "min_point_fscore_2pct": float(values.get("min_point_fscore_2pct", 0.75)),
        "max_volume_rel_error": float(values.get("max_volume_rel_error", 0.25)),
        "max_area_rel_error": float(values.get("max_area_rel_error", 0.25)),
        "max_kernel_symmetric_difference_rel_change": float(
            values.get("max_kernel_symmetric_difference_rel_change", 0.35)
        ),
    }


def _quality_gate(result: Any, thresholds: dict[str, float]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not result.executed:
        reasons.append("not_executed")
    if not result.solid_valid:
        reasons.append("invalid_solid")
    if result.output_step is None:
        reasons.append("missing_step")
    metrics = result.metrics

    def finite(name: str) -> float | None:
        try:
            value = float(metrics[name])
        except (KeyError, TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    for metric, threshold, comparison in (
        ("point_chamfer_norm", thresholds["max_point_chamfer_norm"], "max"),
        ("point_fscore_2pct", thresholds["min_point_fscore_2pct"], "min"),
        ("volume_rel_error", thresholds["max_volume_rel_error"], "max"),
        ("area_rel_error", thresholds["max_area_rel_error"], "max"),
        (
            "kernel_symmetric_difference_rel_change",
            thresholds["max_kernel_symmetric_difference_rel_change"],
            "max",
        ),
    ):
        value = finite(metric)
        if value is None:
            reasons.append(f"missing_{metric}")
        elif comparison == "max" and value > threshold:
            reasons.append(f"{metric}_above_threshold")
        elif comparison == "min" and value < threshold:
            reasons.append(f"{metric}_below_threshold")
    if metrics.get("kernel_metric_available") is not True:
        reasons.append("kernel_metric_unavailable")
    if finite("extra_body_count") not in (None, 0.0):
        reasons.append("extra_body")
    if finite("missing_body_count") not in (None, 0.0):
        reasons.append("missing_body")
    return not reasons, reasons


def _validate_checkpoint_profile_capacity(
    checkpoint: dict[str, Any], config: dict[str, Any]
) -> dict[str, int]:
    """Bind checkpoint metadata to both current data and model capacities."""

    # This proves the five tensor axes in data.profile_capacity and the current
    # model profile capacity are equal before either is instantiated.
    validate_configured_capacity(config)
    current_profile = ((config.get("model") or {}).get("profile_flow") or {})
    current_capacity = ProfileFlowCapacity.from_dict(
        current_profile.get("capacity") or {}
    ).__dict__
    checkpoint_capacity = checkpoint.get("profile_flow_capacity")
    if checkpoint_capacity != current_capacity:
        raise ValueError(
            "Checkpoint/current Profile Flow capacities differ: "
            f"checkpoint={checkpoint_capacity!r}, current={current_capacity!r}"
        )
    checkpoint_profile = (
        (checkpoint.get("model_config") or {}).get("profile_flow") or {}
    )
    checkpoint_model_capacity = ProfileFlowCapacity.from_dict(
        checkpoint_profile.get("capacity") or {}
    ).__dict__
    if checkpoint_capacity != checkpoint_model_capacity:
        raise ValueError(
            "Checkpoint Profile capacity metadata disagrees with its model config: "
            f"metadata={checkpoint_capacity!r}, model={checkpoint_model_capacity!r}"
        )
    return current_capacity


def _plane_tensor(
    supports: list[SupportPlane],
    *,
    max_profiles: int,
    normalization_scale: float,
    device: torch.device,
) -> torch.Tensor:
    result = torch.zeros(
        (len(supports), max_profiles, 4, 3), dtype=torch.float32, device=device
    )
    for batch_index, plane in enumerate(supports):
        value = torch.tensor(
            [plane.origin, plane.axis_u, plane.axis_v, plane.normal],
            dtype=torch.float32,
            device=device,
        )
        value[0] /= float(normalization_scale)
        result[batch_index] = value.unsqueeze(0).expand(max_profiles, -1, -1)
    return result


def _candidate_support_planes(
    action_slots: torch.Tensor,
    entities: list[dict[str, Any]],
) -> list[SupportPlane]:
    """Resolve candidate pointer frames through the shared CAD contract."""

    supports: list[SupportPlane] = []
    for candidate_slots in action_slots.detach().cpu().tolist():
        pointer_id = int(candidate_slots[1])
        if not 0 <= pointer_id < len(entities):
            raise ValueError(
                f"candidate pointer {pointer_id} outside entity table of "
                f"length {len(entities)}"
            )
        supports.append(support_plane_from_entity(entities[pointer_id]))
    return supports


def _cad_action(operation: str, extent: str, signed_distance_mm: float) -> dict[str, Any]:
    if operation not in {"JoinFeatureOperation", "CutFeatureOperation"}:
        raise ValueError(f"strict profile smoke only supports Join/Cut, got {operation}")
    if extent != SUPPORTED_EXTENT_MODE:
        raise ValueError(
            f"strict profile smoke only supports {SUPPORTED_EXTENT_MODE}, got {extent}"
        )
    return {
        "freecad_action_schema": "freecad.part.extrude_boolean.v2",
        "action_type": "ExtrudeFeature",
        "operation": operation,
        "extent_type": extent,
        "start_extent": {"type": "ProfilePlaneStartDefinition"},
        "extent_one": {
            "type": SUPPORTED_EXTENT_DEFINITION,
            "distance": {
                "type": "ModelParameter",
                "value": float(signed_distance_mm),
                "unit": "mm",
                "source": "ordered_magnitude_fsq_plus_bounded_residual_flow",
            },
            "taper_angle": {"type": "ModelParameter", "value": 0.0, "unit": "rad"},
        },
        "extent_two": None,
        "profile_refs": [],
        "sketch_refs": [],
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    allowed_curve_types = configured_profile_curve_types(config)
    replacement_config = configured_curve_replacement(config)
    distance_fsq = _configured_ordered_fsq(config)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but unavailable")

    checkpoint = torch.load(
        args.checkpoint.resolve(), map_location="cpu", weights_only=False
    )
    _validate_checkpoint_schema(checkpoint)
    action_space = ActionSpace(**checkpoint["action_space"])
    checkpoint_scale_policy = _validate_checkpoint_profile_normalization(
        checkpoint
    )
    checkpoint_quantization = _validate_checkpoint_cad_length_quantization(
        checkpoint
    )
    model_cfg = checkpoint["model_config"]
    checkpoint_profile_model = model_cfg.get("profile_flow")
    runtime_profile_model = (config.get("model") or {}).get("profile_flow")
    resolved_geometry_fsq: list[tuple[str, dict[str, object]]] = []
    for label, profile_model in (
        ("Rollout checkpoint model_config", checkpoint_profile_model),
        ("Rollout runtime config", runtime_profile_model),
    ):
        if not isinstance(profile_model, dict):
            raise ValueError(f"{label} Profile Flow config must be a mapping")
        geometry_fsq = profile_model.get("geometry_fsq")
        if not isinstance(geometry_fsq, dict):
            raise ValueError(f"{label} Profile geometry FSQ must be a mapping")
        resolved_geometry_fsq.append(
            (
                label,
                validate_runtime_profile_geometry_fsq_config(geometry_fsq),
            )
        )
    if resolved_geometry_fsq[0][1] != resolved_geometry_fsq[1][1]:
        raise ValueError(
            "Rollout checkpoint/runtime Profile geometry FSQ contracts differ"
        )
    _validate_checkpoint_profile_capacity(checkpoint, config)
    if configured_profile_curve_types({"model": model_cfg}) != allowed_curve_types:
        raise ValueError("Checkpoint/config Profile curve contracts differ")
    if checkpoint.get("profile_curve_replacement") != replacement_config.to_dict():
        raise ValueError("Checkpoint/config Profile replacement contracts differ")
    if not bool((model_cfg.get("profile_flow") or {}).get("enabled", False)):
        raise ValueError("Checkpoint does not contain an enabled Profile Flow")

    data_cfg = config["data"]
    schema_capacity = ProfileCapacity(**{
        key: int(value)
        for key, value in (data_cfg.get("profile_capacity") or {}).items()
    })
    schema_capacity.validate()
    manifest_key = f"{args.dataset_split}_manifest"
    if args.manifest is None and not data_cfg.get(manifest_key):
        raise ValueError(
            f"runtime config has no data.{manifest_key}; provide --manifest only "
            "after the checkpoint has bound that dataset role"
        )
    manifest = (
        args.manifest.resolve()
        if args.manifest
        else resolve_path(data_cfg[manifest_key], config_path)
    )
    checkpoint_contracts = checkpoint.get("dataset_contracts")
    if (
        not isinstance(checkpoint_contracts, dict)
        or checkpoint_contracts.get("schema") != DATASET_CONTRACT_SET_SCHEMA
    ):
        raise ValueError("Checkpoint has no valid train/val/test dataset contract set")
    assert_dataset_contract_set(checkpoint_contracts, checkpoint_contracts)
    assert_dataset_contract(
        checkpoint_contracts.get(args.dataset_split),
        build_dataset_contract(manifest, require_profile_assets=True),
        label=f"rollout {args.dataset_split} manifest",
    )
    vocab_path = Path(
        checkpoint.get("vocab_path")
        or resolve_path(config["paths"]["vocab"], config_path)
    )
    vocab = FusionPointDeltaVocabulary.load(vocab_path)
    parameter_execution_contract = (
        _configured_parameter_execution_contract(config, vocab, distance_fsq)
    )
    operation_executable = torch.tensor(
        parameter_execution_contract.executable_operation_mask,
        dtype=torch.bool,
    )
    _validate_checkpoint_causal_contracts(
        checkpoint,
        action_space=action_space,
        distance_fsq=distance_fsq,
        parameter_execution_contract=parameter_execution_contract,
        profile_geometry_fsq_config=resolved_geometry_fsq[0][1],
    )
    (
        extent_executable,
        extent_directions,
        extent_distance_valid,
        extent_contract_report,
    ) = (
        _extent_compatibility(vocab, parameter_execution_contract)
    )
    if action_space.direction_count != len(Direction):
        raise ValueError("Checkpoint direction space differs from formal Direction enum")
    if action_space.extent_count != len(vocab.extent_types):
        raise ValueError("Checkpoint extent space differs from runtime vocabulary")
    if action_space.parameter_codebook_size != distance_fsq.bin_count:
        raise ValueError("Checkpoint codebook differs from ordered magnitude FSQ")

    pointercad_enabled, pointercad_dataset_kwargs = (
        _pointercad_rollout_dataset_kwargs(model_cfg, data_cfg)
    )
    dataset = FusionFlowMatchingDataset(
        manifest,
        vocab,
        tokenizer=None,
        num_points=int(data_cfg.get("num_points", 1024)),
        max_text_tokens=int(data_cfg.get("max_text_tokens", 96)),
        max_entities=int(data_cfg.get("max_entities", 64)),
        entity_feature_dim=int(data_cfg.get("entity_feature_dim", 16)),
        distance_fsq=distance_fsq,
        parameter_execution_contract=parameter_execution_contract,
        seed=int(data_cfg.get("seed", 20260802)),
        training=False,
        profile_capacity=schema_capacity,
        require_profile_target=True,
        max_pointer_match_score=float(
            data_cfg.get("max_pointer_match_score", 0.02)
        ),
        min_pointer_match_margin=float(
            data_cfg.get("min_pointer_match_margin", 0.005)
        ),
        **pointercad_dataset_kwargs,
    )
    if dataset.distance_fsq_sha256 != distance_fsq.contract_sha256:
        raise ValueError("Dataset and rollout ordered magnitude FSQ differ")
    if not 0 <= int(args.row_index) < len(dataset):
        raise IndexError(
            f"row-index {args.row_index} outside dataset of length {len(dataset)}"
        )
    item = dataset[int(args.row_index)]
    assert_cad_length_quantization_contract(
        item.get("cad_length_quantization"),
        label="rollout dataset item CAD length quantization",
    )
    if (
        item.get("cad_length_quantization_sha256")
        != CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
    ):
        raise ValueError("Rollout dataset CAD quantization digest differs")
    if item.get("distance_fsq_sha256") != distance_fsq.contract_sha256:
        raise ValueError("Rollout item ordered magnitude FSQ digest differs")
    if (
        item.get("parameter_execution_contract_sha256")
        != parameter_execution_contract.contract_sha256
    ):
        raise ValueError("Rollout item Parameter Execution contract differs")
    forced_pointer_id, pointer_intervention = _resolve_pointer_intervention(
        mode=args.pointer_mode,
        pointer_local_id=args.pointer_local_id,
        item=item,
    )
    oracle_modules, module_intervention = _resolve_oracle_modules(
        args.oracle_modules,
        pointer_mode=args.pointer_mode,
    )
    if "pointer" in oracle_modules and forced_pointer_id is None:
        forced_pointer_id, pointer_intervention = _resolve_pointer_intervention(
            mode="oracle",
            pointer_local_id=None,
            item=item,
        )
    gt_skeleton = item["skeleton_slots"].long()
    forced_operation_id = (
        int(gt_skeleton[0]) if "operation" in oracle_modules else None
    )
    gt_parameter = item["parameter_slots"].long()
    forced_parameter_slots = (
        int(gt_parameter[0]) if "extent" in oracle_modules else None,
        int(gt_parameter[1]) if "direction" in oracle_modules else None,
        int(gt_parameter[2]) if "distance_fsq" in oracle_modules else None,
    )
    batch = _move(flow_matching_collate([item]), device)
    _assert_pointercad_rollout_batch(batch, enabled=pointercad_enabled)

    from cad_vla_flow.dense1088_contract import assert_dense1088_checkpoint, validate_dense1088_model_config
    representation = assert_dense1088_checkpoint(checkpoint, model_cfg)
    if representation != validate_dense1088_model_config(config["model"]):
        raise ValueError("rollout config / checkpoint geometry representation differs")
    model = CADFlowMatchingSmokeModel(model_cfg, action_space).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.prepare_for_execution(device)
    if model.profile_flow is None or (
        model.profile_flow.capacity.__dict__ != checkpoint["profile_flow_capacity"]
    ):
        raise ValueError(
            "Instantiated Profile Flow capacity differs from checkpoint metadata"
        )
    model.eval()

    inference = config.get("inference") or {}
    if not isinstance(inference, dict):
        raise ValueError("config.inference must be a mapping")
    (
        profile_topology_steps,
        profile_geometry_fsq_steps,
        profile_geometry_residual_steps,
    ) = _profile_sampling_steps(inference)
    candidate_count = int(
        args.num_candidates or inference.get("candidate_count", 8)
    )
    if candidate_count < 1:
        raise ValueError("num-candidates must be positive")
    search = inference.get("structured_search") or {}
    if not isinstance(search, dict):
        raise ValueError("inference.structured_search must be a mapping")
    structured_search = bool(search.get("enabled", False))
    geals = inference.get("geals") or {
        "schema": GEALS_SEARCH_SCHEMA,
        "enabled": False,
    }
    if not isinstance(geals, dict):
        raise ValueError("inference.geals must be a mapping")
    if geals.get("schema") != GEALS_SEARCH_SCHEMA:
        raise ValueError("inference.geals has the wrong schema")
    geals_enabled = bool(geals.get("enabled", False))
    geals_recall_first = bool(geals.get("recall_first", False))
    nested_module_topk = normalise_nested_module_topk(
        inference.get("nested_module_topk")
    )
    nested_module_topk_enabled = nested_module_topk.enabled
    serial_top8_enabled = bool(
        nested_module_topk_enabled
        and nested_module_topk.search_semantics == "serial_fixed_beam"
    )
    r18_search = normalize_search(inference.get("r18_search"))
    r18_alternatives: list[dict[str, Any]] = []
    repair_settings = inference.get("geometry_repair") or {}
    if not isinstance(repair_settings, dict):
        raise ValueError("inference.geometry_repair must be a mapping")
    if r18_search["enabled"] and not serial_top8_enabled:
        raise ValueError("R18 search requires serial_fixed_beam")
    if r18_search["enabled"] and r18_search["selector"] == "model":
        if oracle_modules or forced_pointer_id is not None:
            raise ValueError("R18 model search cannot use oracle/forced action slots")
        if repair_settings.get("diagnostic_only_gt_parents", False):
            raise ValueError("R18 full search cannot filter repair seeds using GT")
    if repair_settings.get("enabled", False) and not r18_search["enabled"]:
        raise ValueError("geometry repair requires an explicit R18 protocol")
    hard_skeleton_effect_pruning = bool(
        geals.get("hard_skeleton_effect_pruning", not geals_recall_first)
    )
    hard_full_effect_pruning = bool(
        geals.get("hard_full_effect_pruning", not geals_recall_first)
    )
    enabled_searches = sum(
        (geals_enabled, structured_search, nested_module_topk_enabled)
    )
    if enabled_searches > 1:
        raise ValueError(
            "GEALS, legacy structured_search and nested_module_topk are "
            "mutually exclusive"
        )
    unsupported_nested_oracles = oracle_modules - {"operation", "pointer"}
    if nested_module_topk_enabled and unsupported_nested_oracles:
        raise ValueError(
            "nested_module_topk currently permits only operation/pointer oracle "
            f"interventions, got {sorted(unsupported_nested_oracles)}"
        )
    if geals_enabled:
        candidate_count = int(geals.get("global_neural_beam_width", 32))
    elif nested_module_topk_enabled:
        candidate_count = nested_module_topk.requested_complete_candidates
        if args.num_candidates is not None and int(args.num_candidates) != candidate_count:
            raise ValueError(
                "--num-candidates cannot truncate nested module search; expected "
                f"the full Cartesian product {candidate_count}"
            )
    skeleton_beam_width = int(search.get("skeleton_beam_width", 4))
    descendants_per_skeleton = int(
        search.get("descendants_per_skeleton", 2)
    )
    profile_fsq_topk = bool(search.get("profile_fsq_topk", False))
    profile_fsq_beam_width = int(
        search.get("profile_fsq_beam_width", descendants_per_skeleton)
    )
    if structured_search:
        if skeleton_beam_width <= 0 or descendants_per_skeleton <= 0:
            raise ValueError("structured beam widths must be positive")
        expected_candidates = skeleton_beam_width * descendants_per_skeleton
        if candidate_count != expected_candidates:
            raise ValueError(
                "candidate_count must equal skeleton_beam_width * "
                "descendants_per_skeleton under structured search: "
                f"{candidate_count} != {expected_candidates}"
            )
        if profile_fsq_topk and profile_fsq_beam_width != descendants_per_skeleton:
            raise ValueError(
                "profile_fsq_beam_width must equal descendants_per_skeleton "
                "so every factorized FSQ beam has one complete Action candidate"
            )
    scale = shared_profile_normalization_scale(item)
    geals_search_report: dict[str, Any] | None = None
    with torch.no_grad():
        encoded_one = model.encode_geometry(batch, include_next=False)
        if nested_module_topk_enabled:
            skeleton_slots, skeleton_log_probability = model.topk_skeletons(
                encoded_one,
                batch["pointer_mask"],
                operation_executable_mask=operation_executable,
                count=nested_module_topk.skeleton_k,
                temperature=float(inference.get("temperature", 0.8)),
                forced_pointer_id=forced_pointer_id,
                forced_operation_id=forced_operation_id,
            )
            if skeleton_slots.shape[0] != nested_module_topk.skeleton_k:
                raise RuntimeError(
                    "nested module search returned fewer Skeleton candidates "
                    "than requested"
                )
            encoded = _expand(encoded_one, nested_module_topk.skeleton_k)
            skeleton_prior = model.predict_skeleton_prior(
                encoded,
                skeleton_slots,
                state_steps=int(inference.get("state_flow_steps", 8)),
            )
        elif geals_enabled:
            maximum_skeletons = int(geals.get("skeleton_max_k", 12))
            raw_skeletons, raw_skeleton_logp = model.topk_skeletons(
                encoded_one,
                batch["pointer_mask"],
                operation_executable_mask=operation_executable,
                count=maximum_skeletons,
                temperature=float(inference.get("temperature", 0.8)),
                forced_pointer_id=forced_pointer_id,
                forced_operation_id=forced_operation_id,
            )
            policy = AdaptiveTopKPolicy(
                choices=tuple(
                    int(value)
                    for value in geals.get("adaptive_k_choices", [1, 4, 8, 12])
                ),
                entropy_thresholds=tuple(
                    float(value)
                    for value in geals.get(
                        "entropy_thresholds", [0.18, 0.42, 0.68]
                    )
                ),
            )
            adaptive_skeleton_count = adaptive_top_k(
                raw_skeleton_logp,
                policy=policy,
                maximum=maximum_skeletons,
            )
            policy_skeleton_count = int(adaptive_skeleton_count)
            if geals_recall_first:
                minimum_skeleton_k = min(
                    maximum_skeletons,
                    int(geals.get("minimum_skeleton_k", maximum_skeletons)),
                )
                adaptive_skeleton_count = max(
                    policy_skeleton_count, minimum_skeleton_k
                )
            raw_skeletons = raw_skeletons[:adaptive_skeleton_count]
            raw_skeleton_logp = raw_skeleton_logp[:adaptive_skeleton_count]
            raw_encoded = _expand(encoded_one, adaptive_skeleton_count)
            raw_prior = model.predict_skeleton_prior(
                raw_encoded,
                raw_skeletons,
                state_steps=int(inference.get("state_flow_steps", 8)),
            )
            skeleton_candidates = [
                EffectCandidate(
                    candidate_id=f"skeleton_{index:02d}",
                    score=float(raw_skeleton_logp[index].cpu()),
                    effect_signature=effect_signature_from_prediction(
                        dict(raw_prior), index
                    ),
                    payload=index,
                )
                for index in range(adaptive_skeleton_count)
            ]
            clustered_skeletons, skeleton_cluster_report = prune_effect_equivalent(
                skeleton_candidates,
                beam_width=int(geals.get("skeleton_beam_width", 8)),
                distance_threshold=float(
                    geals.get("skeleton_effect_distance_threshold", 0.025)
                ),
                minimum_candidates=min(
                    int(geals.get("minimum_diverse_candidates", 4)),
                    adaptive_skeleton_count,
                ),
            )
            selected_skeletons = (
                clustered_skeletons
                if hard_skeleton_effect_pruning
                else skeleton_candidates
            )
            skeleton_cluster_report.update({
                "hard_pruning_applied": hard_skeleton_effect_pruning,
                "audit_selected_candidates": len(clustered_skeletons),
                "retained_for_generation": len(selected_skeletons),
            })
            selected_indices = torch.tensor(
                [int(candidate.payload) for candidate in selected_skeletons],
                dtype=torch.long,
                device=device,
            )
            unique_skeletons = raw_skeletons[selected_indices]
            unique_skeleton_logp = raw_skeleton_logp[selected_indices]
            per_skeleton_budget = max(
                1, candidate_count // max(1, unique_skeletons.shape[0])
            )
            profile_limit = min(
                int(geals.get("profile_samples_per_skeleton", 12)),
                int(geals.get("profile_fsq_max_k", 12)),
                per_skeleton_budget,
            )
            if geals_recall_first:
                # Recall-first uses the complete budget. Restricting this count to
                # adaptive policy choices (1/4/8/12) silently turned a 12 x 3
                # request into 12 x 1 and invalidated coverage measurements.
                descendants_per_skeleton = max(1, profile_limit)
            else:
                profile_choices = [
                    value for value in policy.choices if value <= profile_limit
                ]
                descendants_per_skeleton = (
                    max(profile_choices) if profile_choices else 1
                )
            skeleton_slots = unique_skeletons.repeat_interleave(
                descendants_per_skeleton, dim=0
            )[:candidate_count]
            skeleton_log_probability = unique_skeleton_logp.repeat_interleave(
                descendants_per_skeleton, dim=0
            )[:candidate_count]
            candidate_count = int(skeleton_slots.shape[0])
            geals_search_report = {
                "schema": GEALS_SEARCH_SCHEMA,
                "policy": "geometry_effect_aware_adaptive_lazy_search",
                "skeleton_distribution_entropy": float(
                    normalized_entropy(raw_skeleton_logp).cpu()
                ),
                "policy_skeleton_k": policy_skeleton_count,
                "adaptive_skeleton_k": int(adaptive_skeleton_count),
                "retained_skeleton_k": int(unique_skeletons.shape[0]),
                "descendants_per_skeleton": int(descendants_per_skeleton),
                "neural_candidate_budget": int(candidate_count),
                "skeleton_effect_clustering": skeleton_cluster_report,
            }
        elif structured_search:
            skeleton_slots, skeleton_log_probability = model.topk_skeletons(
                encoded_one,
                batch["pointer_mask"],
                operation_executable_mask=operation_executable,
                count=skeleton_beam_width,
                temperature=float(inference.get("temperature", 0.8)),
                forced_pointer_id=forced_pointer_id,
                forced_operation_id=forced_operation_id,
            )
            if skeleton_slots.shape[0] != skeleton_beam_width:
                raise RuntimeError(
                    "structured Skeleton search returned fewer pairs than its "
                    "configured beam width"
                )
            skeleton_slots = skeleton_slots.repeat_interleave(
                descendants_per_skeleton, dim=0
            )
            skeleton_log_probability = (
                skeleton_log_probability.repeat_interleave(
                    descendants_per_skeleton, dim=0
                )
            )
        else:
            skeleton_slots, skeleton_log_probability = model.sample_skeletons(
                encoded_one,
                batch["pointer_mask"],
                operation_executable_mask=operation_executable,
                num_samples=candidate_count,
                steps=int(inference.get("action_flow_steps", 12)),
                temperature=float(inference.get("temperature", 0.8)),
                seed=int(args.seed),
                forced_pointer_id=forced_pointer_id,
                forced_operation_id=forced_operation_id,
            )
        if not nested_module_topk_enabled:
            encoded = _expand(encoded_one, candidate_count)
            skeleton_prior = model.predict_skeleton_prior(
                encoded,
                skeleton_slots,
                state_steps=int(inference.get("state_flow_steps", 8)),
            )

    supports = _candidate_support_planes(skeleton_slots, item["entities"])
    planes = _plane_tensor(
        supports,
        max_profiles=schema_capacity.max_profiles,
        normalization_scale=scale,
        device=device,
    )
    profile_geometry_fsq_sha256 = checkpoint.get(
        "profile_geometry_fsq_contract_sha256"
    )
    compiler = StrictProfileCompiler(ProfileCompilerConfig(
        allowed_curve_types=tuple(sorted(allowed_curve_types)),
        profile_geometry_fsq_contract_sha256=profile_geometry_fsq_sha256,
    ))
    nested_leaves: list[dict[str, Any]] = []
    nested_search_report: dict[str, Any] | None = None
    if (
        nested_module_topk_enabled
        and nested_module_topk.search_semantics == "serial_fixed_beam"
    ):
        beam_width = nested_module_topk.beam_width
        profile_fsq_bin_tolerance = (
            nested_module_topk.profile_fsq_mean_abs_bin_tolerance
        )
        if nested_module_topk.skeleton_k != beam_width:
            raise ValueError(
                "serial fixed beam requires skeleton_k == beam_width so the "
                "first module also preserves exactly Top-K"
            )
        temperature = float(inference.get("temperature", 0.8))
        serial_stage_reports: list[dict[str, Any]] = []
        topology_parent_reports: list[dict[str, Any]] = []
        gt_profile_tensors, _, gt_profile_diagnostics = _oracle_profile_payload(
            model, batch
        )
        gt_topology = topology_from_schema_tensors(
            gt_profile_tensors, model.profile_flow.capacity
        )
        gt_parameter_tuple = tuple(int(value) for value in gt_parameter.tolist())
        gt_signed_distance_mm = float(item["signed_distance_mm"])

        def retain_top8(
            stage: str,
            candidates: list[dict[str, Any]],
        ) -> list[dict[str, Any]]:
            if len(candidates) < beam_width:
                raise RuntimeError(
                    f"serial Top-8 stage {stage} generated only "
                    f"{len(candidates)} candidates"
                )
            if r18_search["enabled"] and r18_search["selector"] == "model":
                retained, alternatives, ordered = choose_page(
                    candidates, stage=stage, settings=r18_search,
                    beam_width=beam_width,
                )
                r18_alternatives.extend(alternatives)
                selector = "model_score_family_diversity_page_no_gt"
            else:
                ordered = sorted(
                    candidates,
                    key=lambda value: (
                        tuple(value["oracle_key"]),
                        -float(value["model_score"]),
                        tuple(value["lineage_key"]),
                    ),
                )
                retained = ordered[:beam_width]
                selector = "ground_truth_distance_for_boundary_audit_only"
            serial_stage_reports.append({
                "stage": stage,
                "selector": selector,
                "selected_page": r18_search["choices"][STAGES.index(stage)],
                "retained_lineages": [list(x["lineage_key"]) for x in retained],
                "generated_candidates": len(candidates),
                "retained_candidates": len(retained),
                "beam_width": beam_width,
                "best_oracle_error": list(min(
                    candidates, key=lambda x: tuple(x["oracle_key"])
                )["oracle_key"]),
                "exact_discrete_prefixes_generated": sum(
                    bool(value.get("discrete_prefix_exact", False))
                    for value in candidates
                ),
                "exact_discrete_prefixes_retained": sum(
                    bool(value.get("discrete_prefix_exact", False))
                    for value in retained
                ),
                "tolerant_prefixes_generated": sum(
                    bool(value.get("tolerant_prefix_acceptable", False))
                    for value in candidates
                ),
                "tolerant_prefixes_retained": sum(
                    bool(value.get("tolerant_prefix_acceptable", False))
                    for value in retained
                ),
                "profile_hard_constraint_prefixes_generated": sum(
                    bool(
                        value.get(
                            "profile_hard_constraints_satisfied", False
                        )
                    )
                    for value in candidates
                ),
                "profile_hard_constraint_prefixes_retained": sum(
                    bool(
                        value.get(
                            "profile_hard_constraints_satisfied", False
                        )
                    )
                    for value in retained
                ),
                "profile_fsq_mean_abs_bin_tolerance": (
                    profile_fsq_bin_tolerance
                ),
            })
            return retained

        beam: list[dict[str, Any]] = []
        for skeleton_rank in range(nested_module_topk.skeleton_k):
            skeleton_i = skeleton_slots[skeleton_rank : skeleton_rank + 1]
            predicted_skeleton = tuple(
                int(value) for value in skeleton_i[0].detach().cpu().tolist()
            )
            skeleton_error = sum(
                predicted != target
                for predicted, target in zip(
                    predicted_skeleton,
                    (int(gt_skeleton[0]), int(gt_skeleton[1])),
                    strict=True,
                )
            )
            skeleton_score = float(
                skeleton_log_probability[skeleton_rank].detach().cpu()
            )
            beam.append({
                "encoded": _slice_encoded(encoded, skeleton_rank),
                "skeleton": skeleton_i,
                "skeleton_prior": _slice_encoded(
                    dict(skeleton_prior), skeleton_rank
                ),
                "skeleton_log_probability": skeleton_log_probability[
                    skeleton_rank : skeleton_rank + 1
                ],
                "support": supports[skeleton_rank],
                "plane": planes[skeleton_rank : skeleton_rank + 1],
                "model_score": skeleton_score,
                "oracle_key": (skeleton_error,),
                "lineage_key": (skeleton_rank,),
                "discrete_prefix_exact": skeleton_error == 0,
                "tolerant_prefix_acceptable": skeleton_error == 0,
                "lineage": {"skeleton_rank": skeleton_rank},
            })
        beam = retain_top8("skeleton", beam)

        topology_expanded: list[dict[str, Any]] = []
        topology_attempts = (
            nested_module_topk.profile_topology_k
            * nested_module_topk.profile_topology_oversample_factor
        )
        with torch.no_grad():
            for parent_index, parent in enumerate(beam):
                sampled_topologies: list[
                    tuple[float, str, int, ProfileTopology, torch.Tensor]
                ] = []
                failures: list[str] = []
                for trajectory_index in range(topology_attempts):
                    topology_seed = (
                        int(args.seed)
                        + 1_000_003
                        + parent_index * 100_003
                        + trajectory_index
                    )
                    try:
                        topology, topology_logp = model.sample_profile_topology(
                            parent["encoded"],
                            parent["skeleton"],
                            parent["skeleton_prior"],
                            topology_steps=profile_topology_steps,
                            temperature=temperature,
                            seed=topology_seed,
                        )
                        sampled_topologies.append((
                            float(topology_logp[0].detach().cpu()),
                            _profile_topology_fingerprint(topology),
                            topology_seed,
                            topology,
                            topology_logp,
                        ))
                    except Exception as exc:
                        failures.append(f"{type(exc).__name__}:{exc}")
                if len(sampled_topologies) < nested_module_topk.profile_topology_k:
                    raise RuntimeError(
                        "serial Top-8 Profile topology produced fewer valid "
                        f"trajectories than requested: {len(sampled_topologies)} < "
                        f"{nested_module_topk.profile_topology_k}; "
                        f"failures={failures[:3]}"
                    )
                sampled_topologies.sort(key=lambda value: value[0], reverse=True)
                unique: list[
                    tuple[float, str, int, ProfileTopology, torch.Tensor]
                ] = []
                duplicates: list[
                    tuple[float, str, int, ProfileTopology, torch.Tensor]
                ] = []
                seen: set[str] = set()
                for candidate in sampled_topologies:
                    if candidate[1] in seen:
                        duplicates.append(candidate)
                    else:
                        seen.add(candidate[1])
                        unique.append(candidate)
                selected = (unique + duplicates)[
                    : nested_module_topk.profile_topology_k
                ]
                topology_parent_reports.append({
                    "parent_beam_index": parent_index,
                    "skeleton_rank": parent["lineage"]["skeleton_rank"],
                    "attempted_trajectories": topology_attempts,
                    "valid_trajectories": len(sampled_topologies),
                    "unique_topologies": len(unique),
                    "selected_trajectories": len(selected),
                    "failures": failures,
                })
                for topology_rank, candidate in enumerate(selected):
                    (
                        topology_score,
                        topology_fingerprint,
                        topology_seed,
                        topology,
                        topology_logp,
                    ) = candidate
                    topology_error = _topology_hamming_error(
                        topology, gt_topology
                    )
                    child = dict(parent)
                    child.update({
                        "topology": topology,
                        "topology_log_probability": topology_logp,
                        "model_score": (
                            float(parent["model_score"]) + topology_score
                        ),
                        "oracle_key": (
                            *tuple(parent["oracle_key"]), topology_error
                        ),
                        "lineage_key": (
                            *tuple(parent["lineage_key"]), topology_rank
                        ),
                        "discrete_prefix_exact": bool(
                            parent["discrete_prefix_exact"]
                            and topology_error == 0
                        ),
                        "tolerant_prefix_acceptable": bool(
                            parent["tolerant_prefix_acceptable"]
                            and topology_error == 0
                        ),
                        "lineage": {
                            **dict(parent["lineage"]),
                            "profile_topology_rank": topology_rank,
                            "profile_topology_seed": topology_seed,
                            "profile_topology_log_probability": topology_score,
                            "profile_topology_fingerprint": topology_fingerprint,
                        },
                    })
                    topology_expanded.append(child)
        beam = retain_top8("profile_topology", topology_expanded)
        del topology_expanded

        fsq_expanded: list[dict[str, Any]] = []
        with torch.no_grad():
            for parent_index, parent in enumerate(beam):
                for profile_fsq_rank in range(nested_module_topk.profile_fsq_k):
                    profile_seed = (
                        int(args.seed)
                        + 2_000_003
                        + parent_index * 100_003
                        + profile_fsq_rank * 10_007
                    )
                    profile_tensors, profile_logp, diagnostics = (
                        model.sample_profiles(
                            parent["encoded"],
                            parent["skeleton"],
                            parent["plane"],
                            parent["skeleton_prior"],
                            topology_steps=profile_topology_steps,
                            geometry_fsq_steps=profile_geometry_fsq_steps,
                            geometry_residual_steps=(
                                profile_geometry_residual_steps
                            ),
                            temperature=temperature,
                            seed=profile_seed,
                            geometry_fsq_beam_width=(
                                nested_module_topk.profile_fsq_k
                            ),
                            geometry_fsq_beam_rank=profile_fsq_rank,
                            topology_override=parent["topology"],
                            topology_log_probability_override=parent[
                                "topology_log_probability"
                            ],
                        )
                    )
                    mask_error, code_error = _profile_fsq_oracle_error(
                        diagnostics, gt_profile_diagnostics
                    )
                    (
                        profile_hard_constraints_satisfied,
                        profile_fsq_within_tolerance,
                    ) = profile_fsq_prefix_acceptance(
                        parent_topology_prefix_exact=bool(
                            parent["discrete_prefix_exact"]
                        ),
                        active_mask_error=mask_error,
                        mean_abs_bin_error=code_error,
                        tolerance=profile_fsq_bin_tolerance,
                    )
                    child = dict(parent)
                    child.update({
                        "profile_tensors": profile_tensors,
                        "profile_log_probability": profile_logp,
                        "profile_sampling_diagnostics": diagnostics,
                        "profile_context": model.encode_profile(profile_tensors),
                        "model_score": (
                            float(parent["skeleton_log_probability"][0])
                            + float(profile_logp[0].detach().cpu())
                        ),
                        "oracle_key": (
                            *tuple(parent["oracle_key"]),
                            mask_error,
                            code_error,
                        ),
                        "lineage_key": (
                            *tuple(parent["lineage_key"]), profile_fsq_rank
                        ),
                        "discrete_prefix_exact": bool(
                            profile_hard_constraints_satisfied
                            and code_error == 0.0
                        ),
                        "profile_hard_constraints_satisfied": (
                            profile_hard_constraints_satisfied
                        ),
                        "tolerant_prefix_acceptable": (
                            profile_fsq_within_tolerance
                        ),
                        "lineage": {
                            **dict(parent["lineage"]),
                            "profile_fsq_rank": profile_fsq_rank,
                            "profile_fsq_seed": profile_seed,
                        },
                    })
                    fsq_expanded.append(child)
        beam = retain_top8("profile_geometry_fsq", fsq_expanded)
        del fsq_expanded

        residual_expanded: list[dict[str, Any]] = []
        with torch.no_grad():
            for parent_index, parent in enumerate(beam):
                fsq_rank = int(parent["lineage"]["profile_fsq_rank"])
                for residual_rank in range(
                    nested_module_topk.profile_residual_trajectories
                ):
                    profile_seed = (
                        int(args.seed)
                        + 3_000_017
                        + parent_index * 100_003
                        + fsq_rank * 10_007
                        + residual_rank
                    )
                    profile_tensors, profile_logp, diagnostics = (
                        model.sample_profiles(
                            parent["encoded"],
                            parent["skeleton"],
                            parent["plane"],
                            parent["skeleton_prior"],
                            topology_steps=profile_topology_steps,
                            geometry_fsq_steps=profile_geometry_fsq_steps,
                            geometry_residual_steps=(
                                profile_geometry_residual_steps
                            ),
                            temperature=temperature,
                            seed=profile_seed,
                            geometry_fsq_beam_width=(
                                nested_module_topk.profile_fsq_k
                            ),
                            geometry_fsq_beam_rank=fsq_rank,
                            topology_override=parent["topology"],
                            topology_log_probability_override=parent[
                                "topology_log_probability"
                            ],
                        )
                    )
                    mask_error, residual_mse = _profile_residual_oracle_error(
                        diagnostics, gt_profile_diagnostics
                    )
                    child = dict(parent)
                    child.update({
                        "profile_tensors": profile_tensors,
                        "profile_log_probability": profile_logp,
                        "profile_sampling_diagnostics": diagnostics,
                        "profile_context": model.encode_profile(profile_tensors),
                        "model_score": (
                            float(parent["skeleton_log_probability"][0])
                            + float(profile_logp[0].detach().cpu())
                        ),
                        "oracle_key": (
                            *tuple(parent["oracle_key"]),
                            mask_error,
                            residual_mse,
                        ),
                        "lineage_key": (
                            *tuple(parent["lineage_key"]), residual_rank
                        ),
                        "discrete_prefix_exact": bool(
                            parent["discrete_prefix_exact"]
                            and mask_error == 0
                        ),
                        "profile_hard_constraints_satisfied": bool(
                            parent.get(
                                "profile_hard_constraints_satisfied", False
                            )
                            and mask_error == 0
                        ),
                        "tolerant_prefix_acceptable": bool(
                            parent["tolerant_prefix_acceptable"]
                            and mask_error == 0
                        ),
                        "lineage": {
                            **dict(parent["lineage"]),
                            "profile_residual_trajectory_rank": residual_rank,
                            "profile_residual_seed": profile_seed,
                        },
                    })
                    residual_expanded.append(child)
        beam = retain_top8("profile_geometry_residual", residual_expanded)
        del residual_expanded

        parameter_expanded: list[dict[str, Any]] = []
        with torch.no_grad():
            for parent_index, parent in enumerate(beam):
                parameter_beam, parameter_logp, parameter_valid = (
                    model.topk_parameter_plans(
                        parent["encoded"],
                        parent["skeleton_prior"]["skeleton_context"],
                        parent["profile_context"],
                        extent_executable_mask=extent_executable,
                        extent_direction_compatibility=extent_directions,
                        extent_distance_valid=extent_distance_valid,
                        count=nested_module_topk.parameter_k,
                        temperature=temperature,
                        forced_slots=forced_parameter_slots,
                    )
                )
                if parameter_beam.shape[0] != nested_module_topk.parameter_k:
                    raise RuntimeError(
                        "serial Top-8 Parameter search returned the wrong width"
                    )
                for parameter_rank in range(nested_module_topk.parameter_k):
                    slots = parameter_beam[parameter_rank : parameter_rank + 1]
                    predicted = tuple(
                        int(value) for value in slots[0].detach().cpu().tolist()
                    )
                    parameter_error = (
                        int(predicted[0] != gt_parameter_tuple[0])
                        + int(predicted[1] != gt_parameter_tuple[1])
                    )
                    distance_bin_error = abs(
                        predicted[2] - gt_parameter_tuple[2]
                    )
                    child = dict(parent)
                    child.update({
                        "parameter_slots": slots,
                        "parameter_log_probability": parameter_logp[
                            parameter_rank : parameter_rank + 1
                        ],
                        "parameter_valid": parameter_valid[
                            parameter_rank : parameter_rank + 1
                        ],
                        "model_score": (
                            float(parent["model_score"])
                            + float(parameter_logp[parameter_rank].detach().cpu())
                        ),
                        "oracle_key": (
                            *tuple(parent["oracle_key"]),
                            parameter_error,
                            distance_bin_error,
                        ),
                        "lineage_key": (
                            *tuple(parent["lineage_key"]), parameter_rank
                        ),
                        "discrete_prefix_exact": bool(
                            parent["discrete_prefix_exact"]
                            and parameter_error == 0
                            and distance_bin_error == 0
                        ),
                        "tolerant_prefix_acceptable": bool(
                            parent["tolerant_prefix_acceptable"]
                            and parameter_error == 0
                            and distance_bin_error == 0
                        ),
                        "lineage": {
                            **dict(parent["lineage"]),
                            "parameter_rank": parameter_rank,
                        },
                    })
                    parameter_expanded.append(child)
        beam = retain_top8("parameter", parameter_expanded)
        del parameter_expanded

        distance_expanded: list[dict[str, Any]] = []
        with torch.no_grad():
            for parent_index, parent in enumerate(beam):
                for residual_rank in range(
                    nested_module_topk.distance_residual_trajectories
                ):
                    distance_seed = (
                        int(args.seed)
                        + 4_000_037
                        + parent_index * 100_003
                        + residual_rank
                    )
                    distance = model.sample_distance_residual(
                        parent["encoded"],
                        parent["skeleton_prior"]["skeleton_context"],
                        parent["profile_context"],
                        parent["parameter_slots"],
                        torch.tensor(
                            [scale], dtype=torch.float32, device=device
                        ),
                        parent["parameter_valid"][:, 2],
                        steps=int(inference.get("distance_flow_steps", 16)),
                        seed=distance_seed,
                    )
                    predicted_mm = float(
                        distance["signed_distance_mm"][0, 0].detach().cpu()
                    )
                    distance_error = abs(predicted_mm - gt_signed_distance_mm)
                    child = dict(parent)
                    child.update({
                        "distance": distance,
                        "oracle_key": (
                            *tuple(parent["oracle_key"]), distance_error
                        ),
                        "lineage_key": (
                            *tuple(parent["lineage_key"]), residual_rank
                        ),
                        "lineage": {
                            **dict(parent["lineage"]),
                            "distance_residual_trajectory_rank": residual_rank,
                            "distance_residual_seed": distance_seed,
                        },
                    })
                    distance_expanded.append(child)
        beam = retain_top8("distance_residual", distance_expanded)
        del distance_expanded

        with torch.no_grad():
            for parent in beam:
                parent["lineage"] = {
                    **dict(parent["lineage"]),
                    "serial_oracle_key": list(parent["oracle_key"]),
                    "serial_pre_execution_model_score": float(
                        parent["model_score"]
                    ),
                    "serial_beam_width": beam_width,
                }
                parent["full_effects"] = model.predict_full_effects(
                    parent["encoded"],
                    parent["skeleton"],
                    parent["profile_tensors"],
                    parent["parameter_slots"],
                    parent["distance"],
                    state_steps=int(inference.get("state_flow_steps", 8)),
                )
                nested_leaves.append(parent)
        candidate_count = len(nested_leaves)
        if candidate_count != beam_width:
            raise RuntimeError(
                "serial Top-8 search failed to retain exactly its fixed beam"
            )
        nested_search_report = nested_module_topk.to_report()
        nested_search_report.update({
            "diagnostic_only_not_autonomous": r18_search["selector"] != "model",
            "actual_complete_candidates": candidate_count,
            "serial_stage_reports": serial_stage_reports,
            "topology_parents": topology_parent_reports,
        })

    if (
        nested_module_topk_enabled
        and nested_module_topk.search_semantics
        == "conditional_cartesian_product"
    ):
        topology_parent_reports: list[dict[str, Any]] = []
        temperature = float(inference.get("temperature", 0.8))
        topology_attempts = (
            nested_module_topk.profile_topology_k
            * nested_module_topk.profile_topology_oversample_factor
        )
        with torch.no_grad():
            for skeleton_rank in range(nested_module_topk.skeleton_k):
                encoded_i = _slice_encoded(encoded, skeleton_rank)
                skeleton_i = skeleton_slots[skeleton_rank : skeleton_rank + 1]
                prior_i = _slice_encoded(dict(skeleton_prior), skeleton_rank)
                sampled_topologies: list[
                    tuple[float, str, int, ProfileTopology, torch.Tensor]
                ] = []
                topology_failures: list[str] = []
                for trajectory_index in range(topology_attempts):
                    topology_seed = (
                        int(args.seed)
                        + 1_000_003
                        + skeleton_rank * 100_003
                        + trajectory_index
                    )
                    try:
                        topology, topology_logp = model.sample_profile_topology(
                            encoded_i,
                            skeleton_i,
                            prior_i,
                            topology_steps=profile_topology_steps,
                            temperature=temperature,
                            seed=topology_seed,
                        )
                        sampled_topologies.append(
                            (
                                float(topology_logp[0].detach().cpu()),
                                _profile_topology_fingerprint(topology),
                                topology_seed,
                                topology,
                                topology_logp,
                            )
                        )
                    except Exception as exc:
                        topology_failures.append(
                            f"{type(exc).__name__}:{exc}"
                        )
                if len(sampled_topologies) < nested_module_topk.profile_topology_k:
                    raise RuntimeError(
                        "Profile topology CTMC produced fewer valid trajectories than "
                        f"requested for Skeleton rank {skeleton_rank}: "
                        f"{len(sampled_topologies)} < "
                        f"{nested_module_topk.profile_topology_k}; failures="
                        f"{topology_failures[:3]}"
                    )

                sampled_topologies.sort(key=lambda value: value[0], reverse=True)
                unique: list[
                    tuple[float, str, int, ProfileTopology, torch.Tensor]
                ] = []
                duplicates: list[
                    tuple[float, str, int, ProfileTopology, torch.Tensor]
                ] = []
                seen_fingerprints: set[str] = set()
                for candidate in sampled_topologies:
                    if candidate[1] in seen_fingerprints:
                        duplicates.append(candidate)
                    else:
                        seen_fingerprints.add(candidate[1])
                        unique.append(candidate)
                selected_topologies = (
                    unique + duplicates
                )[: nested_module_topk.profile_topology_k]
                topology_parent_reports.append({
                    "skeleton_rank": skeleton_rank,
                    "attempted_trajectories": topology_attempts,
                    "valid_trajectories": len(sampled_topologies),
                    "unique_topologies": len(unique),
                    "selected_trajectories": len(selected_topologies),
                    "selected_unique_topologies": len(
                        {value[1] for value in selected_topologies}
                    ),
                    "failures": topology_failures,
                })

                for topology_rank, topology_candidate in enumerate(
                    selected_topologies
                ):
                    (
                        topology_score,
                        topology_fingerprint,
                        topology_seed,
                        topology,
                        topology_logp,
                    ) = topology_candidate
                    topology_duplicate = any(
                        value[1] == topology_fingerprint
                        for value in selected_topologies[:topology_rank]
                    )
                    for profile_fsq_rank in range(
                        nested_module_topk.profile_fsq_k
                    ):
                        for profile_residual_rank in range(
                            nested_module_topk.profile_residual_trajectories
                        ):
                            profile_seed = (
                                int(args.seed)
                                + 2_000_003
                                + skeleton_rank * 1_000_003
                                + topology_rank * 100_003
                                + profile_fsq_rank * 10_007
                                + profile_residual_rank
                            )
                            (
                                profile_tensors,
                                profile_logp_tensor,
                                profile_sampling_diagnostics,
                            ) = model.sample_profiles(
                                encoded_i,
                                skeleton_i,
                                planes[skeleton_rank : skeleton_rank + 1],
                                prior_i,
                                topology_steps=profile_topology_steps,
                                geometry_fsq_steps=profile_geometry_fsq_steps,
                                geometry_residual_steps=(
                                    profile_geometry_residual_steps
                                ),
                                temperature=temperature,
                                seed=profile_seed,
                                geometry_fsq_beam_width=(
                                    nested_module_topk.profile_fsq_k
                                ),
                                geometry_fsq_beam_rank=profile_fsq_rank,
                                topology_override=topology,
                                topology_log_probability_override=topology_logp,
                            )
                            profile_context = model.encode_profile(profile_tensors)
                            (
                                parameter_beam,
                                parameter_beam_logp,
                                parameter_beam_valid,
                            ) = model.topk_parameter_plans(
                                encoded_i,
                                prior_i["skeleton_context"],
                                profile_context,
                                extent_executable_mask=extent_executable,
                                extent_direction_compatibility=extent_directions,
                                extent_distance_valid=extent_distance_valid,
                                count=nested_module_topk.parameter_k,
                                temperature=temperature,
                                forced_slots=forced_parameter_slots,
                            )
                            if parameter_beam.shape[0] != nested_module_topk.parameter_k:
                                raise RuntimeError(
                                    "Parameter search produced fewer plans than its "
                                    "configured Top-K under a complete Profile parent: "
                                    f"{parameter_beam.shape[0]} != "
                                    f"{nested_module_topk.parameter_k}"
                                )
                            for parameter_rank in range(
                                nested_module_topk.parameter_k
                            ):
                                parameter_slots = parameter_beam[
                                    parameter_rank : parameter_rank + 1
                                ]
                                parameter_logp_tensor = parameter_beam_logp[
                                    parameter_rank : parameter_rank + 1
                                ]
                                parameter_valid = parameter_beam_valid[
                                    parameter_rank : parameter_rank + 1
                                ]
                                for distance_residual_rank in range(
                                    nested_module_topk.distance_residual_trajectories
                                ):
                                    distance_seed = (
                                        int(args.seed)
                                        + 3_000_017
                                        + skeleton_rank * 10_000_019
                                        + topology_rank * 1_000_003
                                        + profile_fsq_rank * 100_003
                                        + profile_residual_rank * 10_007
                                        + parameter_rank * 101
                                        + distance_residual_rank
                                    )
                                    distance = model.sample_distance_residual(
                                        encoded_i,
                                        prior_i["skeleton_context"],
                                        profile_context,
                                        parameter_slots,
                                        torch.tensor(
                                            [scale],
                                            dtype=torch.float32,
                                            device=device,
                                        ),
                                        parameter_valid[:, 2],
                                        steps=int(
                                            inference.get(
                                                "distance_flow_steps", 16
                                            )
                                        ),
                                        seed=distance_seed,
                                    )
                                    full_effects = model.predict_full_effects(
                                        encoded_i,
                                        skeleton_i,
                                        profile_tensors,
                                        parameter_slots,
                                        distance,
                                        state_steps=int(
                                            inference.get("state_flow_steps", 8)
                                        ),
                                    )
                                    nested_leaves.append({
                                        "encoded": encoded_i,
                                        "skeleton": skeleton_i,
                                        "skeleton_prior": prior_i,
                                        "skeleton_log_probability": (
                                            skeleton_log_probability[
                                                skeleton_rank : skeleton_rank + 1
                                            ]
                                        ),
                                        "support": supports[skeleton_rank],
                                        "profile_tensors": profile_tensors,
                                        "profile_log_probability": (
                                            profile_logp_tensor
                                        ),
                                        "profile_sampling_diagnostics": (
                                            profile_sampling_diagnostics
                                        ),
                                        "profile_context": profile_context,
                                        "parameter_slots": parameter_slots,
                                        "parameter_log_probability": (
                                            parameter_logp_tensor
                                        ),
                                        "parameter_valid": parameter_valid,
                                        "distance": distance,
                                        "full_effects": full_effects,
                                        "lineage": {
                                            "skeleton_rank": skeleton_rank,
                                            "profile_topology_rank": topology_rank,
                                            "profile_topology_seed": topology_seed,
                                            "profile_topology_log_probability": (
                                                topology_score
                                            ),
                                            "profile_topology_fingerprint": (
                                                topology_fingerprint
                                            ),
                                            "profile_topology_duplicate": (
                                                topology_duplicate
                                            ),
                                            "profile_fsq_rank": profile_fsq_rank,
                                            "profile_residual_trajectory_rank": (
                                                profile_residual_rank
                                            ),
                                            "profile_residual_seed": profile_seed,
                                            "parameter_rank": parameter_rank,
                                            "distance_residual_trajectory_rank": (
                                                distance_residual_rank
                                            ),
                                            "distance_residual_seed": distance_seed,
                                        },
                                    })
        if len(nested_leaves) != nested_module_topk.requested_complete_candidates:
            raise RuntimeError(
                "nested module search failed to materialize its complete Cartesian "
                f"product: {len(nested_leaves)} != "
                f"{nested_module_topk.requested_complete_candidates}"
            )
        candidate_count = len(nested_leaves)
        nested_search_report = nested_module_topk.to_report()
        nested_search_report.update({
            "actual_complete_candidates": candidate_count,
            "topology_parents": topology_parent_reports,
        })
    records: list[dict[str, Any]] = []
    repair_seeds: list[dict[str, Any]] = []
    prepared: list[tuple[float, CanonicalActionIR, Any, dict[str, Any]]] = []
    full_effect_signatures: dict[str, torch.Tensor] = {}
    for index in range(candidate_count):
        nested_leaf = nested_leaves[index] if nested_module_topk_enabled else None
        skeleton_for_candidate = (
            nested_leaf["skeleton"]
            if nested_leaf is not None
            else skeleton_slots[index : index + 1]
        )
        operation_id, pointer_id = (
            int(value)
            for value in skeleton_for_candidate[0].detach().cpu().tolist()
        )
        operation = vocab.operations[operation_id]
        entity = item["entities"][pointer_id]
        record: dict[str, Any] = {
            "candidate_id": f"causal_profile_flow_{index:03d}",
            "causal_stage": "skeleton_sampled",
            "module_lineage": (
                dict(nested_leaf["lineage"])
                if nested_leaf is not None
                else None
            ),
            "skeleton_beam_rank": (
                int(nested_leaf["lineage"]["skeleton_rank"])
                if nested_leaf is not None
                else (
                    index // descendants_per_skeleton
                    if structured_search or geals_enabled
                    else None
                )
            ),
            "descendant_rank": (
                index % descendants_per_skeleton
                if structured_search or geals_enabled
                else None
            ),
            "profile_geometry_fsq_beam_rank": (
                int(nested_leaf["lineage"]["profile_fsq_rank"])
                if nested_leaf is not None
                else (
                    index % descendants_per_skeleton
                    if (structured_search and profile_fsq_topk) or geals_enabled
                    else None
                )
            ),
            "action_skeleton": {
                "operation": operation,
                "pointer": entity["stable_id"],
                "pointer_local_id": pointer_id,
            },
            "skeleton_log_probability": float(
                (
                    nested_leaf["skeleton_log_probability"][0]
                    if nested_leaf is not None
                    else skeleton_log_probability[index]
                ).cpu()
            ),
            "skeleton_prior_used_for_ranking": False,
            "profile_topology_log_probability": None,
            "profile_geometry_fsq_log_probability": None,
            "profile_log_probability": None,
            "profile_geometry_fsq_audit": None,
            "parameter_log_probability": None,
            "full_action_log_probability": None,
            "full_state_goal_mse": None,
            "pre_execution_score": None,
        }
        try:
            if nested_leaf is not None:
                encoded_i = nested_leaf["encoded"]
                skeleton_i = nested_leaf["skeleton"]
                prior_i = nested_leaf["skeleton_prior"]
                profile_tensors = nested_leaf["profile_tensors"]
                profile_logp_tensor = nested_leaf[
                    "profile_log_probability"
                ]
                profile_sampling_diagnostics = nested_leaf[
                    "profile_sampling_diagnostics"
                ]
                profile_context = nested_leaf["profile_context"]
                parameter_slots = nested_leaf["parameter_slots"]
                parameter_logp_tensor = nested_leaf[
                    "parameter_log_probability"
                ]
                parameter_valid = nested_leaf["parameter_valid"]
                distance = nested_leaf["distance"]
                full_effects = nested_leaf["full_effects"]
                record["parameter_beam_rank"] = int(
                    nested_leaf["lineage"]["parameter_rank"]
                )
            else:
                encoded_i = _slice_encoded(encoded, index)
                skeleton_i = skeleton_slots[index : index + 1]
                prior_i = _slice_encoded(dict(skeleton_prior), index)
                with torch.no_grad():
                    # Profile is completed before any Parameter field is sampled.
                    if "profile" in oracle_modules:
                        (
                            profile_tensors,
                            profile_logp_tensor,
                            profile_sampling_diagnostics,
                        ) = _oracle_profile_payload(model, batch)
                    else:
                        (
                            profile_tensors,
                            profile_logp_tensor,
                            profile_sampling_diagnostics,
                        ) = model.sample_profiles(
                            encoded_i,
                            skeleton_i,
                            planes[index : index + 1],
                            prior_i,
                            topology_steps=profile_topology_steps,
                            geometry_fsq_steps=profile_geometry_fsq_steps,
                            geometry_residual_steps=profile_geometry_residual_steps,
                            temperature=float(inference.get("temperature", 0.8)),
                            seed=(
                                int(args.seed)
                                + 2000
                                + (
                                    index // descendants_per_skeleton
                                    if (structured_search and profile_fsq_topk)
                                    or geals_enabled
                                    else index
                                )
                            ),
                            geometry_fsq_beam_width=(
                                profile_fsq_beam_width
                                if structured_search and profile_fsq_topk
                                else (
                                    descendants_per_skeleton if geals_enabled else 1
                                )
                            ),
                            geometry_fsq_beam_rank=(
                                index % descendants_per_skeleton
                                if (structured_search and profile_fsq_topk)
                                or geals_enabled
                                else 0
                            ),
                        )
                    profile_context = model.encode_profile(profile_tensors)
                    if geals_enabled:
                        (
                            parameter_beam,
                            parameter_beam_logp,
                            parameter_beam_valid,
                        ) = model.topk_parameter_plans(
                            encoded_i,
                            prior_i["skeleton_context"],
                            profile_context,
                            extent_executable_mask=extent_executable,
                            extent_direction_compatibility=extent_directions,
                            extent_distance_valid=extent_distance_valid,
                            count=int(geals.get("parameter_max_k", 12)),
                            temperature=float(inference.get("temperature", 0.8)),
                            forced_slots=forced_parameter_slots,
                        )
                        adaptive_parameter_count = adaptive_top_k(
                            parameter_beam_logp,
                            policy=policy,
                            maximum=int(geals.get("parameter_max_k", 12)),
                        )
                        parameter_rank = min(
                            index % descendants_per_skeleton,
                            int(adaptive_parameter_count) - 1,
                        )
                        parameter_slots = parameter_beam[
                            parameter_rank : parameter_rank + 1
                        ]
                        parameter_logp_tensor = parameter_beam_logp[
                            parameter_rank : parameter_rank + 1
                        ]
                        parameter_valid = parameter_beam_valid[
                            parameter_rank : parameter_rank + 1
                        ]
                        record["parameter_adaptive_k"] = int(
                            adaptive_parameter_count
                        )
                        record["parameter_beam_rank"] = int(parameter_rank)
                    else:
                        (
                            parameter_slots,
                            parameter_logp_tensor,
                            parameter_valid,
                        ) = model.sample_parameter_plans(
                            encoded_i,
                            prior_i["skeleton_context"],
                            profile_context,
                            extent_executable_mask=extent_executable,
                            extent_direction_compatibility=extent_directions,
                            extent_distance_valid=extent_distance_valid,
                            steps=int(inference.get("parameter_flow_steps", 12)),
                            temperature=float(inference.get("temperature", 0.8)),
                            seed=int(args.seed) + 3000 + index,
                            forced_slots=forced_parameter_slots,
                        )
                    if "distance_residual" in oracle_modules:
                        distance = _oracle_distance_payload(
                            model, batch, parameter_slots, parameter_valid[:, 2]
                        )
                    else:
                        distance = model.sample_distance_residual(
                            encoded_i,
                            prior_i["skeleton_context"],
                            profile_context,
                            parameter_slots,
                            torch.tensor(
                                [scale], dtype=torch.float32, device=device
                            ),
                            parameter_valid[:, 2],
                            steps=int(inference.get("distance_flow_steps", 16)),
                            seed=(
                                int(args.seed)
                                + 4000
                                + index
                                + (
                                    (
                                        index
                                        % int(
                                            geals.get(
                                                "distance_residual_samples", 2
                                            )
                                        )
                                    )
                                    * 100_003
                                    if geals_enabled
                                    else 0
                                )
                            ),
                        )
                    full_effects = model.predict_full_effects(
                        encoded_i,
                        skeleton_i,
                        profile_tensors,
                        parameter_slots,
                        distance,
                        state_steps=int(inference.get("state_flow_steps", 8)),
                    )

            extent_id, direction_id, distance_code = (
                int(value)
                for value in parameter_slots[0].detach().cpu().tolist()
            )
            extent = vocab.extent_types[extent_id]
            direction = Direction(direction_id)
            if not bool(parameter_valid[0, 2]) or not bool(
                extent_distance_valid[extent_id]
            ):
                raise ValueError(
                    f"extent {extent!r} has no single executable distance"
                )
            signed_distance_mm = float(
                distance["signed_distance_mm"][0, 0].detach().cpu()
            )
            residual_unit = float(
                distance["residual_unit"][0, 0].detach().cpu()
            )
            residual_latent = float(
                distance["residual_latent"][0, 0].detach().cpu()
            )
            interval = distance_fsq.bin_for_code(distance_code)
            profile_logp = float(profile_logp_tensor[0].cpu())
            (
                profile_topology_logp,
                profile_geometry_fsq_logp,
                profile_geometry_fsq_audit,
            ) = _sparse_profile_geometry_audit(
                profile_sampling_diagnostics,
                expected_contract_sha256=(
                    profile_geometry_fsq_sha256
                ),
                expected_total_log_probability=profile_logp,
            )
            parameter_logp = float(parameter_logp_tensor[0].cpu())
            full_state_goal_mse = float(
                full_effects["state_goal_mse"][0].cpu()
            )
            recovery_decision_id = int(
                full_effects["recovery_decision"][0].cpu()
            )
            recovery_labels = (
                "continue",
                "backtrack_skeleton",
                "backtrack_profile",
                "backtrack_parameter",
            )
            recovery_probabilities = [
                float(value)
                for value in full_effects["recovery_probabilities"][0]
                .detach()
                .cpu()
                .tolist()
            ]
            combined_logp, pre_score = _full_candidate_score(
                skeleton_log_probability=float(
                    record["skeleton_log_probability"]
                ),
                profile_log_probability=profile_logp,
                parameter_log_probability=parameter_logp,
                full_state_goal_mse=full_state_goal_mse,
            )
            record.update({
                "causal_stage": "full_action_verified",
                "profile_topology_log_probability": profile_topology_logp,
                "profile_geometry_fsq_log_probability": (
                    profile_geometry_fsq_logp
                ),
                "profile_log_probability": profile_logp,
                "profile_geometry_fsq_audit": (
                    profile_geometry_fsq_audit
                ),
                "parameter_log_probability": parameter_logp,
                "full_action_log_probability": combined_logp,
                "full_state_goal_mse": full_state_goal_mse,
                "self_recovery_decision": recovery_labels[
                    recovery_decision_id
                ],
                "self_recovery_probabilities": {
                    label: probability
                    for label, probability in zip(
                        recovery_labels,
                        recovery_probabilities,
                        strict=True,
                    )
                },
                "self_recovery_role": "audit_only_never_hard_prunes",
                "pre_execution_score": pre_score,
                "full_verifier_used_for_ranking": True,
                "action_schema": {
                    "operation": operation,
                    "pointer": entity["stable_id"],
                    "pointer_local_id": pointer_id,
                    "extent_type": extent,
                    "direction": direction.label,
                    "parameters": {
                        "ordered_fsq": {
                            "schema": distance_fsq.schema,
                            "code": distance_code,
                            "bin_count": distance_fsq.bin_count,
                            "interval_ratio": {
                                "lower_inclusive": interval.lower_ratio,
                                "center": interval.center_ratio,
                                "upper": interval.upper_ratio,
                                "upper_inclusive": (
                                    distance_code
                                    == distance_fsq.bin_count - 1
                                ),
                            },
                            "interval_mm_magnitude": {
                                "lower_inclusive": interval.lower_ratio * scale,
                                "center": interval.center_ratio * scale,
                                "upper": interval.upper_ratio * scale,
                            },
                        },
                        "within_bin_residual_unit": residual_unit,
                        "within_bin_residual_atanh": residual_latent,
                        "signed_distance_mm": signed_distance_mm,
                        "authoritative_source": (
                            "ordered_magnitude_fsq_plus_bounded_residual_flow"
                        ),
                    },
                },
            })
            if geals_enabled:
                full_effect_signatures[str(record["candidate_id"])] = (
                    effect_signature_from_prediction(dict(full_effects), 0)
                )
            sample = {
                key: value[0].detach().cpu()
                for key, value in profile_tensors.items()
            }
            schema = ProfileSchema.from_tensors(
                sample,
                normalization_scale=scale,
                support_plane=(
                    nested_leaf["support"]
                    if nested_leaf is not None
                    else supports[index]
                ),
                source={
                    "generator": "causal_typed_profile_flow",
                    "candidate": index,
                },
            )
            if model.profile_flow is None:
                raise AssertionError("formal rollout requires Profile Flow")
            profile_geometry_fsq_provenance = (
                _profile_geometry_fsq_provenance(
                    profile_tensors=profile_tensors,
                    profile_schema=schema,
                    profile_flow=model.profile_flow,
                    sampling_diagnostics=profile_sampling_diagnostics,
                    sparse_audit=profile_geometry_fsq_audit,
                )
            )
            compiled = compiler.compile_flow_action(
                schema,
                profile_geometry_fsq_provenance=(
                    profile_geometry_fsq_provenance
                ),
                cad_action=_cad_action(operation, extent, signed_distance_mm),
                action="extrude",
                referenced_entities=[str(entity["stable_id"])],
                diagnostics={
                    "source": "causal_skeleton_profile_parameter_full_verifier",
                    "primitive_fallback_used": False,
                    "full_state_goal_mse": full_state_goal_mse,
                    "ordered_magnitude_fsq_sha256": (
                        distance_fsq.contract_sha256
                    ),
                },
            )
            verified_profile_provenance = compiled.diagnostics.get(
                "profile_geometry_fsq_provenance"
            )
            if (
                not isinstance(verified_profile_provenance, dict)
                or verified_profile_provenance.get("verified") is not True
                or not isinstance(
                    verified_profile_provenance.get("binding_sha256"), str
                )
            ):
                raise ValueError(
                    "Profile compiler did not return a verified FSQ binding"
                )
            profile_geometry_fsq_binding_sha256 = str(
                verified_profile_provenance["binding_sha256"]
            )
            executed_signed_distance_mm = float(
                compiled.cad_action["extent_one"]["distance"]["value"]
            )
            record["action_schema"]["parameters"].update({
                "pre_quantization_signed_distance_mm": signed_distance_mm,
                "signed_distance_mm": executed_signed_distance_mm,
                "cad_authoritative_source": "compiled_int64_cad_ticks",
            })
            action_ir = CanonicalActionIR(
                action="extrude",
                dataset="fusion360",
                task="one_step_causal_profile_flow",
                enums={
                    "operation": operation,
                    "extent_type": extent,
                    "direction": direction.label,
                },
                pointers={
                    "SUPPORT_FACE_REF": [EntityReference(
                        role="SUPPORT_FACE_REF",
                        local_id=pointer_id,
                        stable_id=str(entity["stable_id"]),
                        entity_type=str(entity["entity_type"]),
                    )]
                },
                geometry=[GeometryArgument(
                    group="ORDERED_MAGNITUDE_FSQ",
                    field="extrude.distance_one",
                    code=distance_code,
                    coarse_value=interval.center_ratio * scale,
                    refined_value=executed_signed_distance_mm,
                    scale=scale,
                    metadata={
                        "schema": distance_fsq.schema,
                        "contract_sha256": distance_fsq.contract_sha256,
                        "direction": direction.label,
                        "lower_ratio": interval.lower_ratio,
                        "upper_ratio": interval.upper_ratio,
                        "residual_unit": residual_unit,
                        "residual_atanh": residual_latent,
                        "authoritative_source": "compiled_int64_cad_ticks",
                    },
                )],
                policy_log_probability=combined_logp,
                metadata={
                    "pre_execution_score": pre_score,
                    "full_state_goal_mse": full_state_goal_mse,
                    "skeleton_prior_used_for_ranking": False,
                    "profile_geometry_fsq_binding_sha256": (
                        profile_geometry_fsq_binding_sha256
                    ),
                },
            )
            record["profile_geometry_fsq_binding_sha256"] = (
                profile_geometry_fsq_binding_sha256
            )
            record["profile_schema_raw_decoded"] = schema.to_dict()
            record["profile_schema"] = compiler.validate(schema).to_dict()
            record["profile_diagnostics"] = compiler.diagnostics(schema).to_json()
            record["compiled_action"] = compiled.to_json()
            prepared.append((pre_score, action_ir, compiled, record))
            if repair_settings.get("enabled", False):
                # GT comparisons are diagnostic metadata only in full_search.
                # Geometry/FSQ code values are never copied from the target.
                actual_topology = topology_from_schema_tensors(
                    profile_tensors, model.profile_flow.capacity
                )
                actual_mask_error, _ = _profile_fsq_oracle_error(
                    profile_sampling_diagnostics, gt_profile_diagnostics
                )
                hard_parent_exact = bool(
                    torch.equal(skeleton_for_candidate[0].detach().cpu(), gt_skeleton.cpu())
                    and _topology_hamming_error(actual_topology, gt_topology) == 0
                    and actual_mask_error == 0
                )
                repair_seeds.append({
                    "profile_tensors": profile_tensors,
                    "profile_sampling_diagnostics": profile_sampling_diagnostics,
                    "schema": schema, "record": record,
                    "action_ir": action_ir, "compiled": compiled,
                    "hard_parent_exact": hard_parent_exact,
                })
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}:{exc}"
        records.append(record)

    prepared.sort(key=lambda value: value[0], reverse=True)
    geals_full_effect_report: dict[str, Any] | None = None
    if geals_enabled:
        complete_candidates = [
            EffectCandidate(
                candidate_id=str(value[3]["candidate_id"]),
                score=float(value[0]),
                effect_signature=full_effect_signatures[
                    str(value[3]["candidate_id"])
                ],
                payload=value,
            )
            for value in prepared
            if str(value[3]["candidate_id"]) in full_effect_signatures
        ]
        retained, geals_full_effect_report = prune_effect_equivalent(
            complete_candidates,
            beam_width=int(geals.get("execute_budget", 8)),
            distance_threshold=float(
                geals.get("full_effect_distance_threshold", 0.015)
            ),
            minimum_candidates=min(
                int(geals.get("minimum_diverse_candidates", 4)),
                len(complete_candidates),
            ),
        )
        geals_full_effect_report.update({
            "hard_pruning_applied": hard_full_effect_pruning,
            "audit_selected_candidates": len(retained),
            "retained_for_execution_ranking": (
                len(retained) if hard_full_effect_pruning else len(prepared)
            ),
        })
        if hard_full_effect_pruning:
            prepared = [candidate.payload for candidate in retained]
    executor = CompiledProfileFreeCADExecutor(
        freecad_cmd=args.freecad_cmd,
        timeout=int(inference.get("freecad_timeout", 240)),
        tessellation_tolerance=float(inference.get("tessellation_tolerance", 0.2)),
        point_sample_count=int(inference.get("executor_point_sample_count", 4096)),
        allowed_curve_types=allowed_curve_types,
    )
    if args.require_success and not executor.available():
        raise FileNotFoundError(f"Real FreeCAD command is unavailable: {args.freecad_cmd}")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    context = ExecutionContext(
        current_step=Path(item["current_step_path"]),
        # Primary one-step evaluation target: never substitute final goal.step.
        goal_step=Path(item["next_step_path"]),
        current_point_path=Path(item["current_surface_path"]),
        goal_point_path=Path(item["next_surface_path"]),
        output_root=output_dir / "executor",
        entities=item["entities"],
        metadata={
            "comparison_target": "surrogate_next.step",
            "original_next_retained_for_audit": True,
        },
    )
    execution_results = []
    execute_top_k = int(
        args.execute_top_k
        or (
            geals.get("execute_budget", 8)
            if geals_enabled
            else inference.get("execute_top_k", candidate_count)
        )
    )
    if geals_recall_first and execute_top_k < len(prepared):
        raise ValueError(
            "Recall-first evaluation must execute every compilable complete "
            f"candidate: execute_top_k={execute_top_k}, complete={len(prepared)}"
        )
    if not geals_enabled and execute_top_k < candidate_count:
        raise ValueError(
            "formal one-step Profile smoke must execute every sampled candidate; "
            f"execute_top_k={execute_top_k} < candidate_count={candidate_count}. "
            "Final-goal latent progress is not a safe pre-execution filter."
        )
    quality_by_candidate: dict[str, tuple[bool, list[str]]] = {}
    thresholds = _success_thresholds(config)
    pre_execution_selected_id = (
        str(prepared[0][3]["candidate_id"]) if prepared else None
    )
    execution_prepared = prepared[:execute_top_k]
    selected_ids = {
        str(value[3]["candidate_id"]) for value in execution_prepared
    }
    for rank, value in enumerate(prepared, start=1):
        record = value[3]
        selected_for_execution = str(record["candidate_id"]) in selected_ids
        record["pre_execution_rank"] = rank
        record["selected_for_execution"] = selected_for_execution
        record["geals_pruned_before_execution"] = (
            "compiled_action" in record and not selected_for_execution
        )
    for _, action_ir, compiled, record in execution_prepared:
        result = executor.execute(
            compiled, action_ir, context, candidate_id=str(record["candidate_id"])
        )
        score_execution_result(
            result,
            action_ir,
            weights=_score_weights(config),
            program_tokens=len(ACTION_SLOT_NAMES),
        )
        record["execution"] = result.to_json()
        quality = _quality_gate(result, thresholds)
        quality_by_candidate[result.candidate_id] = quality
        record["next_step_quality_pass"] = quality[0]
        record["next_step_quality_failures"] = quality[1]
        execution_results.append(result)
    geometry_repair_report = None
    if repair_settings.get("enabled", False):
        from cad_vla_flow.geometry_repair import run_geometry_repair
        geometry_repair_report = run_geometry_repair(
            seeds=repair_seeds, model=model, compiler=compiler,
            executor=executor, context=context, distance_fsq=distance_fsq,
            scale=scale,
            config={**repair_settings, "evaluation_config": config,
                    "total_decoded_candidates": len(records)},
        )
    passing_results = [
        result
        for result in execution_results
        if quality_by_candidate.get(result.candidate_id, (False, []))[0]
    ]
    ranked = rank_execution_results(passing_results or execution_results)
    selected = ranked[0] if ranked else None
    successful = bool(passing_results)
    report = {
        "schema": ROLLOUT_SCHEMA,
        "r18_search": {
            **r18_search, "alternatives": r18_alternatives,
            "stage_order": list(STAGES),
            "learned_rl_controller": False,
            "ground_truth_used_for_branch_selection": r18_search["selector"] == "gt_oracle",
            "legacy_selected_candidate_role": "GT_quality_assisted_audit_only",
            "feedback_observation": "provided_single_step_target_next_surface_pointcloud",
            "feedback_target_point_path": str(context.goal_point_path),
            "target_STEP_used_only_for_quality_audit": True,
            "not_full_cartesian_enumeration": True,
        } if r18_search["enabled"] else None,
        "geometry_repair": geometry_repair_report,
        "software_version": SOFTWARE_VERSION,
        "causal_order": list(
            (
                (
                    MODEL_PAGED_TOP8_CAUSAL_INFERENCE_ORDER
                    if r18_search["enabled"] and r18_search["selector"] == "model"
                    else SERIAL_TOP8_CAUSAL_INFERENCE_ORDER
                )
                if nested_module_topk.search_semantics == "serial_fixed_beam"
                else NESTED_MODULE_CAUSAL_INFERENCE_ORDER
            )
            if nested_module_topk_enabled
            else (
                GEALS_CAUSAL_INFERENCE_ORDER
                if geals_enabled
                else CAUSAL_INFERENCE_ORDER
            )
        ),
        "profile_internal_causal_order": list(
            PROFILE_INTERNAL_CAUSAL_ORDER
        ),
        "pointer_intervention": pointer_intervention,
        "module_oracle_intervention": (
            {
                **module_intervention,
                "serial_top8_stage_selector": (
                    "model_score_family_diversity_page_no_gt"
                    if r18_search["selector"] == "model"
                    else "ground_truth_distance_for_boundary_audit_only"
                ),
                "diagnostic_only_not_autonomous": r18_search["selector"] != "model",
            }
            if serial_top8_enabled
            else module_intervention
        ),
        "candidate_search": {
            "policy": (
                (
                    ("serial_top8_model_pages_with_bounded_backtracking"
                     if r18_search["selector"] == "model"
                     else "serial_fixed_width_top8_gt_oracle_boundary")
                    if nested_module_topk.search_semantics == "serial_fixed_beam"
                    else "exhaustive_conditional_module_cartesian_product"
                )
                if nested_module_topk_enabled
                else (
                    (
                        "recall_first_lazy_search"
                        if geals_recall_first
                        else "geometry_effect_aware_adaptive_lazy_search"
                    )
                    if geals_enabled
                    else (
                        "exact_skeleton_cartesian_topk_with_diverse_downstream_descendants"
                        if structured_search
                        else "legacy_stochastic_skeleton_sampling"
                    )
                )
            ),
            "candidate_count": candidate_count,
            "neural_candidates_completed": sum(
                "compiled_action" in record for record in records
            ),
            "freecad_execute_budget": execute_top_k,
            "freecad_candidates_executed": len(execution_results),
            "geals": geals_search_report,
            "nested_module_topk": nested_search_report,
            "full_effect_clustering": geals_full_effect_report,
            "skeleton_beam_width": (
                skeleton_beam_width if structured_search else None
            ),
            "descendants_per_skeleton": (
                descendants_per_skeleton if structured_search else None
            ),
            "profile_fsq_topk": (
                profile_fsq_topk if structured_search else False
            ),
            "profile_fsq_beam_width": (
                profile_fsq_beam_width
                if structured_search and profile_fsq_topk
                else 1
            ),
            "all_complete_candidates_executed": (
                len(execution_prepared) == len(prepared)
            ),
            "all_compilable_candidates_executed": (
                len(execution_prepared) == len(prepared)
            ),
            "pre_execution_effect_pruning": (
                geals_enabled and hard_full_effect_pruning
            ),
        },
        "profile_sampling_steps": {
            "topology": profile_topology_steps,
            "geometry_fsq": profile_geometry_fsq_steps,
            "geometry_residual": profile_geometry_residual_steps,
        },
        "action_contract_schema": ACTION_CONTRACT_SCHEMA,
        "ordered_magnitude_fsq": distance_fsq.to_dict(),
        "ordered_magnitude_fsq_sha256": distance_fsq.contract_sha256,
        "parameter_execution_contract": (
            parameter_execution_contract.to_dict()
        ),
        "parameter_execution_contract_sha256": (
            parameter_execution_contract.contract_sha256
        ),
        "profile_representation_contract": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        ),
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        "profile_geometry_flow_contract": PROFILE_GEOMETRY_FLOW_CONTRACT,
        "profile_geometry_flow_contract_sha256": (
            PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256
        ),
        "profile_geometry_fsq_contract": checkpoint.get(
            "profile_geometry_fsq_contract"
        ),
        "profile_geometry_fsq_config": checkpoint.get(
            "profile_geometry_fsq_contract"
        ),
        "profile_geometry_fsq_contract_sha256": checkpoint.get(
            "profile_geometry_fsq_contract_sha256"
        ),
        "profile_training_objective_contract": (
            PROFILE_TRAINING_OBJECTIVE_CONTRACT
        ),
        "profile_training_objective_contract_sha256": (
            PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256
        ),
        "profile_training_objective": checkpoint.get(
            "profile_training_objective"
        ),
        "extent_parameter_compatibility": extent_contract_report,
        "cad_length_quantization": checkpoint_quantization,
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
        "sample_id": item["sample_id"],
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "dense1088_architecture": getattr(model, "architecture_contract", None),
        "comparison_target": "surrogate_next.step",
        "original_next_usage": "audit_only",
        "final_goal_usage": "conditioning_and_progress_only",
        "profile_source": (
            "dataset_ground_truth" if "profile" in oracle_modules
            else "learned_typed_profile_flow"
        ),
        "profile_normalization_contract": {
            "point_scale": scale,
            "profile_scale": scale,
            "shared_scale": True,
            "policy": checkpoint_scale_policy,
            "inverse_multiply_in_tensor_dtype": True,
        },
        "allowed_profile_curve_types": sorted(allowed_curve_types),
        "profile_curve_replacement": replacement_config.to_dict(),
        "training_target_curve_replacement": item.get("profile_curve_replacement"),
        "surrogate_supervision": item.get("surrogate_supervision"),
        "inference_curve_replacement_allowed": False,
        "primitive_fallback_used": False,
        "raw_absolute_profile_geometry_fallback_used": False,
        "profile_sampling_isolated_per_candidate": True,
        "all_sampled_candidates_executed_if_compilable": (
            len(execution_prepared) == len(prepared)
        ),
        "success_thresholds": thresholds,
        "target_action_slots": item["action_slots"].tolist(),
        "target_action_schema": {
            "operation": vocab.operations[int(item["action_slots"][0])],
            "pointer": item["entities"][int(item["action_slots"][1])]["stable_id"],
            "pointer_local_id": int(item["action_slots"][1]),
            "extent_type": vocab.extent_types[int(item["action_slots"][2])],
            "direction": Direction(int(item["action_slots"][3])).label,
            "ordered_fsq_code": int(item["action_slots"][4]),
            "within_bin_residual_unit": float(
                item["distance_residual_unit_target"]
            ),
            "within_bin_residual_atanh": float(
                item["distance_residual_latent_target"]
            ),
            "signed_distance_mm": float(item["signed_distance_mm"]),
        },
        "target_signed_distance_mm": float(item["signed_distance_mm"]),
        "target_profile_statistics": item.get("profile_target_statistics") or {},
        "candidates": records,
        "selected_candidate_id": selected.candidate_id if selected else None,
        "selected_execution": selected.to_json() if selected else None,
        "selected_next_step_quality": (
            {
                "pass": quality_by_candidate[selected.candidate_id][0],
                "failures": quality_by_candidate[selected.candidate_id][1],
            }
            if selected is not None and selected.candidate_id in quality_by_candidate
            else None
        ),
        "geals_evaluation": {
            "oracle_at_execute_budget": bool(passing_results),
            "pre_execution_selected_candidate_id": pre_execution_selected_id,
            "pre_execution_selected_at1_pass": (
                quality_by_candidate.get(
                    pre_execution_selected_id, (False, [])
                )[0]
                if pre_execution_selected_id is not None
                else False
            ),
            "execute_budget": execute_top_k,
            "executed_candidates": len(execution_results),
            "recall_first": geals_recall_first,
            "hard_skeleton_effect_pruning": hard_skeleton_effect_pruning,
            "hard_full_effect_pruning": hard_full_effect_pruning,
            "pass_at_k": {
                str(k): {
                    "requested_k": k,
                    "evaluated_candidates": min(k, len(execution_prepared)),
                    "pass": any(
                        quality_by_candidate.get(
                            str(value[3]["candidate_id"]), (False, [])
                        )[0]
                        for value in execution_prepared[:k]
                    ),
                }
                for k in tuple(
                    int(value)
                    for value in geals.get(
                        "coverage_k_values", [1, 4, 8, 12, 32]
                    )
                )
            },
        }
        if geals_enabled
        else None,
        "nested_module_evaluation": {
            "authoritative_success_rule": (
                "any_executed_complete_candidate_is_execution_equivalent"
            ),
            "requested_complete_candidates": (
                nested_module_topk.requested_complete_candidates
            ),
            "materialized_complete_candidates": len(nested_leaves),
            "compiled_candidates": len(prepared),
            "executed_candidates": len(execution_results),
            "passing_candidates": len(passing_results),
            "oracle_at_all": bool(passing_results),
            "passing_lineages": [
                dict(record["module_lineage"])
                for record in records
                if record.get("next_step_quality_pass") is True
                and isinstance(record.get("module_lineage"), dict)
            ],
            "pass_at_k_after_neural_ranking": {
                str(k): {
                    "requested_k": k,
                    "evaluated_candidates": min(k, len(execution_prepared)),
                    "pass": any(
                        quality_by_candidate.get(
                            str(value[3]["candidate_id"]), (False, [])
                        )[0]
                        for value in execution_prepared[:k]
                    ),
                }
                for k in nested_module_topk.coverage_k_values
            },
        }
        if nested_module_topk_enabled
        else None,
        "status": "PASS" if successful else "FAIL",
    }
    report_path = output_dir / "profile_flow_rollout.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": report_path.as_posix()}, ensure_ascii=False))
    if args.require_success and not successful:
        raise RuntimeError(
            "Profile Flow produced no strictly valid executed STEP; inspect profile_flow_rollout.json"
        )


if __name__ == "__main__":
    main()
