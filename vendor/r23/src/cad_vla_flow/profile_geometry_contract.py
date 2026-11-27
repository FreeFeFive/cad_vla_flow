"""Content-addressed contracts for the v3.3.3 Fusion-frame Profile pilot."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from cad_vla_flow.cad_quantization import canonical_sha256
from cad_vla_flow.profile_geometry_fsq import (
    PROFILE_GEOMETRY_FSQ_SCHEMA,
    PROFILE_GEOMETRY_SLOT_KINDS,
    ProfileGeometryFSQ,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
)


SOFTWARE_VERSION = "3.3.3"
PROFILE_CHECKPOINT_SCHEMA = "cad_vla_flow.causal_profile_flow_checkpoint.v10"
PROFILE_ROLLOUT_SCHEMA = "cad_vla_flow.causal_profile_flow_rollout.v9"
CAUSAL_MODEL_API_CONTRACT_SCHEMA = (
    "cad_vla_flow.causal_model_api_contract.v2"
)

PROFILE_GEOMETRY_FLOW_CONTRACT_SCHEMA = (
    "cad_vla_flow.profile_geometry_flow_contract.v3"
)
PROFILE_TRAINING_OBJECTIVE_SCHEMA = (
    "cad_vla_flow.profile_geometry_training_objective.v3"
)


# The deployed FSQ parameters are owned by this release contract rather than
# by profile_geometry_fsq.py, whose public API deliberately provides no
# defaults.  Keep a normalized runtime dictionary for direct comparison with
# YAML and a float-free exact representation for the outer canonical digest.
_PROFILE_GEOMETRY_FSQ_EXACT_CONFIG: dict[str, object] = {
    "schema": PROFILE_GEOMETRY_FSQ_SCHEMA,
    "slot_kinds": list(PROFILE_GEOMETRY_SLOT_KINDS),
    "bin_count": 128,
    "max_normalized_magnitude": "4.0",
    "latent_contraction": "0.999755859375",
}
_PROFILE_GEOMETRY_FSQ = ProfileGeometryFSQ.from_dict(
    _PROFILE_GEOMETRY_FSQ_EXACT_CONFIG
)
PROFILE_GEOMETRY_FSQ_CONFIG = _PROFILE_GEOMETRY_FSQ.to_dict()
PROFILE_GEOMETRY_FSQ_CONFIG_SHA256 = (
    _PROFILE_GEOMETRY_FSQ.contract_sha256
)


PROFILE_GEOMETRY_FLOW_CONTRACT: dict[str, object] = {
    "schema": PROFILE_GEOMETRY_FLOW_CONTRACT_SCHEMA,
    "software_version": SOFTWARE_VERSION,
    "causal_model_api_contract": CAUSAL_MODEL_API_CONTRACT_SCHEMA,
    "profile_representation_sha256": (
        PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
    ),
    "geometry_parameterization": (
        "canonical_shared_vertex_fsq_code_plus_within_cell_residual"
    ),
    "geometry_fsq": {
        "config": _PROFILE_GEOMETRY_FSQ_EXACT_CONFIG,
        "normalized_config_sha256": PROFILE_GEOMETRY_FSQ_CONFIG_SHA256,
        "mask_token": 128,
        "code_semantics": "ordered_companded_physical_interval",
        "canonical_scalar_slots": [
            "shared_vertex_u",
            "shared_vertex_v",
            "typed_auxiliary_u",
            "typed_auxiliary_v",
            "positive_circle_radius",
        ],
        "type_masks": {
            "Line3D": [1, 1, 0, 0, 0],
            "Arc3D": [1, 1, 1, 1, 0],
            "Circle3D": [0, 0, 1, 1, 1],
        },
        "arc_auxiliary_semantics": "effective_mid_uv",
        "circle_auxiliary_semantics": "center_uv",
        "shared_endpoint_rule": "end_is_next_ordered_shared_vertex",
        "nurbs_policy": "formal_preprocessing_replacement_required",
    },
    "causal_stages": [
        "profile_topology",
        "profile_geometry_fsq",
        "profile_geometry_residual",
    ],
    "fsq_probability_path": {
        "source": "absorbing_mask_token",
        "target": "canonical_profile_geometry_fsq_code",
        "process": "categorical_ctmc_unmasking",
    },
    "residual_probability_path": {
        "source": "topology_masked_bounded_uniform_finite_atanh_latent",
        "target": "canonical_within_cell_atanh_residual",
        "interpolation": "linear_noise_to_clean",
        "time_zero": "noise",
        "time_one": "within_cell_residual",
    },
    "heads": {
        "geometry_fsq": "categorical_ctmc_code_logits",
        "geometry_residual_velocity": (
            "conditional_flow_matching_vector_field"
        ),
        "clean_endpoint": "independent_direct_canonical_endpoint",
    },
    "sampling": {
        "geometry_fsq_authority": "categorical_ctmc_code_sample",
        "geometry_residual_authority": "velocity_head_only",
        "residual_integrator": (
            "boundary_preserving_exponential_room_left_endpoint"
        ),
        "clean_endpoint_head_may_replace_ode": False,
        "bin_center_fallback_allowed": False,
        "raw_continuous_geometry_bypass_allowed": False,
    },
    "decoded_geometry_authority": (
        "canonical_fsq_code_plus_residual_decode_only"
    ),
    "training_endpoint_paths": [
        "local_velocity_extrapolation",
        "independent_clean_endpoint",
        "complete_differentiable_velocity_ode_rollout",
    ],
    "shape_objectives": {
        "shared_vertex": [
            "centroid",
            "bounding_box",
            "edge_vector",
            "edge_length",
            "turning_angle",
            "dihedral_vertex_agreement",
        ],
        "line_loop_exact": [
            "signed_area",
            "sampled_boundary_chamfer",
            "proper_self_intersection",
        ],
        "curved_geometry": "typed_velocity_and_clean_endpoint_fields",
    },
}
PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256 = canonical_sha256(
    PROFILE_GEOMETRY_FLOW_CONTRACT
)


_FLOAT_FIELDS = (
    "profile",
    "profile_topology_weight",
    "profile_geometry_weight",
    "geometry_fsq_weight",
    "geometry_residual_weight",
    "cell_consistency_weight",
    "profile_local_endpoint_weight",
    "profile_clean_endpoint_weight",
    "profile_rollout_endpoint_weight",
    "profile_constraint_weight",
    "profile_shape_weight",
    "profile_shape_centroid_weight",
    "profile_shape_bbox_weight",
    "profile_shape_edge_vector_weight",
    "profile_shape_edge_length_weight",
    "profile_shape_signed_area_weight",
    "profile_shape_turning_angle_weight",
    "profile_shape_dihedral_vertex_weight",
    "profile_shape_boundary_chamfer_weight",
    "profile_shape_self_intersection_weight",
)
_INTEGER_FIELDS = (
    "profile_state_steps",
    "profile_rollout_steps",
    "profile_boundary_samples_per_edge",
)
_PROFILE_FIELDS = frozenset(("schema", *_FLOAT_FIELDS, *_INTEGER_FIELDS))

PROFILE_TRAINING_OBJECTIVE_CONTRACT: dict[str, object] = {
    "schema": PROFILE_TRAINING_OBJECTIVE_SCHEMA,
    "profile_geometry_flow_contract_sha256": (
        PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256
    ),
    "required_nonnegative_float_fields": list(_FLOAT_FIELDS),
    "required_positive_integer_fields": list(_INTEGER_FIELDS),
    "integer_safety_maximum": 64,
    "legacy_fields_forbidden": ["profile_endpoint_weight"],
    "geometry_stage_weights": [
        "geometry_fsq_weight",
        "geometry_residual_weight",
        "cell_consistency_weight",
    ],
    "resume_policy": "exact_resolved_profile_objective_match",
}
PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256 = canonical_sha256(
    PROFILE_TRAINING_OBJECTIVE_CONTRACT
)


def validate_profile_training_objective(
    loss_config: Mapping[str, Any],
) -> dict[str, object]:
    """Validate and return the exact Profile objective bound to checkpoints."""

    schema = loss_config.get("schema")
    if schema != PROFILE_TRAINING_OBJECTIVE_SCHEMA:
        raise ValueError(
            "Profile training requires loss.schema "
            f"{PROFILE_TRAINING_OBJECTIVE_SCHEMA!r}, got {schema!r}"
        )
    if "profile_endpoint_weight" in loss_config:
        raise ValueError(
            "legacy loss.profile_endpoint_weight is ambiguous; use the "
            "explicit local/clean/rollout endpoint weights"
        )
    unknown_profile_fields = sorted(
        key
        for key in loss_config
        if key.startswith("profile_") and key not in _PROFILE_FIELDS
    )
    if unknown_profile_fields:
        raise ValueError(
            "unknown Profile objective fields: "
            f"{unknown_profile_fields}"
        )
    missing = sorted(_PROFILE_FIELDS - set(loss_config))
    if missing:
        raise ValueError(
            "Profile objective is incomplete; missing " + ", ".join(missing)
        )

    resolved: dict[str, object] = {"schema": schema}
    for name in _FLOAT_FIELDS:
        value = loss_config[name]
        if isinstance(value, bool):
            raise ValueError(f"loss.{name} must be a finite nonnegative number")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"loss.{name} must be a finite nonnegative number")
        resolved[name] = number
    for name in _INTEGER_FIELDS:
        value = loss_config[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"loss.{name} must be a positive integer")
        if value <= 0:
            raise ValueError(f"loss.{name} must be a positive integer")
        if value > 64:
            raise ValueError(
                f"loss.{name}={value} exceeds the fail-closed safety limit 64"
            )
        resolved[name] = int(value)
    return resolved


def validate_profile_geometry_fsq_config(
    config: Mapping[str, Any],
) -> dict[str, object]:
    """Validate the exact deployed v3.2 Profile geometry FSQ config."""

    fsq = ProfileGeometryFSQ.from_dict(config)
    resolved = fsq.to_dict()
    if resolved != PROFILE_GEOMETRY_FSQ_CONFIG:
        raise ValueError(
            "Profile geometry FSQ config differs from the v3.2 contract"
        )
    if fsq.contract_sha256 != PROFILE_GEOMETRY_FSQ_CONFIG_SHA256:
        raise ValueError("Profile geometry FSQ config digest differs")
    return resolved


def validate_runtime_profile_geometry_fsq_config(
    config: Mapping[str, Any],
) -> dict[str, object]:
    """Validate a complete v1 FSQ contract without fixing its bin count."""

    return ProfileGeometryFSQ.from_dict(config).to_dict()


def assert_runtime_profile_geometry_fsq_contract(
    config: object,
    digest: object,
    *,
    label: str,
) -> dict[str, object]:
    """Validate that a serialized runtime FSQ contract is self-consistent."""

    if not isinstance(config, Mapping):
        raise ValueError(f"{label} Profile geometry FSQ config must be an object")
    try:
        fsq = ProfileGeometryFSQ.from_dict(config)
    except ValueError as exc:
        raise ValueError(f"{label} Profile geometry FSQ contract is invalid") from exc
    if digest != fsq.contract_sha256:
        raise ValueError(f"{label} Profile geometry FSQ digest differs")
    return fsq.to_dict()


def assert_runtime_profile_geometry_fsq_contract_matches(
    config: object,
    digest: object,
    *,
    expected_config: Mapping[str, Any],
    label: str,
) -> dict[str, object]:
    """Require a self-consistent runtime contract to equal an expected FSQ."""

    resolved = assert_runtime_profile_geometry_fsq_contract(
        config,
        digest,
        label=label,
    )
    try:
        expected = validate_runtime_profile_geometry_fsq_config(expected_config)
    except ValueError as exc:
        raise ValueError(
            f"{label} expected Profile geometry FSQ contract is invalid"
        ) from exc
    if resolved != expected:
        raise ValueError(
            f"{label} Profile geometry FSQ contract differs from runtime"
        )
    return resolved


def assert_profile_geometry_fsq_contract(
    config: object,
    digest: object,
    *,
    label: str,
) -> None:
    if not isinstance(config, Mapping):
        raise ValueError(f"{label} Profile geometry FSQ config must be an object")
    try:
        validate_profile_geometry_fsq_config(config)
    except ValueError as exc:
        raise ValueError(f"{label} Profile geometry FSQ contract differs") from exc
    if digest != PROFILE_GEOMETRY_FSQ_CONFIG_SHA256:
        raise ValueError(f"{label} Profile geometry FSQ digest differs")


def assert_profile_geometry_flow_contract(
    contract: object,
    digest: object,
    *,
    label: str,
) -> None:
    if contract != PROFILE_GEOMETRY_FLOW_CONTRACT:
        if (
            isinstance(contract, Mapping)
            and contract.get("schema")
            == "cad_vla_flow.profile_geometry_flow_contract.v2"
        ):
            raise ValueError(
                f"{label} legacy Profile geometry flow contract v2 is rejected"
            )
        raise ValueError(f"{label} Profile geometry flow contract differs")
    if digest != PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256:
        raise ValueError(f"{label} Profile geometry flow digest differs")


def assert_profile_training_objective_contract(
    contract: object,
    digest: object,
    *,
    label: str,
) -> None:
    if contract != PROFILE_TRAINING_OBJECTIVE_CONTRACT:
        if (
            isinstance(contract, Mapping)
            and contract.get("schema")
            == "cad_vla_flow.profile_geometry_training_objective.v2"
        ):
            raise ValueError(
                f"{label} legacy Profile training objective contract v2 is rejected"
            )
        raise ValueError(f"{label} Profile training objective contract differs")
    if digest != PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256:
        raise ValueError(f"{label} Profile training objective digest differs")


__all__ = [
    "CAUSAL_MODEL_API_CONTRACT_SCHEMA",
    "PROFILE_CHECKPOINT_SCHEMA",
    "PROFILE_GEOMETRY_FSQ_CONFIG",
    "PROFILE_GEOMETRY_FSQ_CONFIG_SHA256",
    "PROFILE_GEOMETRY_FLOW_CONTRACT",
    "PROFILE_GEOMETRY_FLOW_CONTRACT_SCHEMA",
    "PROFILE_GEOMETRY_FLOW_CONTRACT_SHA256",
    "PROFILE_ROLLOUT_SCHEMA",
    "PROFILE_TRAINING_OBJECTIVE_CONTRACT",
    "PROFILE_TRAINING_OBJECTIVE_CONTRACT_SHA256",
    "PROFILE_TRAINING_OBJECTIVE_SCHEMA",
    "SOFTWARE_VERSION",
    "assert_profile_geometry_fsq_contract",
    "assert_runtime_profile_geometry_fsq_contract",
    "assert_runtime_profile_geometry_fsq_contract_matches",
    "assert_profile_geometry_flow_contract",
    "assert_profile_training_objective_contract",
    "validate_profile_geometry_fsq_config",
    "validate_runtime_profile_geometry_fsq_config",
    "validate_profile_training_objective",
]
