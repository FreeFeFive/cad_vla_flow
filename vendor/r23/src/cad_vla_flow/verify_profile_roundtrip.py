"""Verify the full GT ProfileSchema through the real FreeCAD/OpenCascade path."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

from cad_foundation.vla.action_ir import CanonicalActionIR
from cad_foundation.vla.executor import ExecutionContext
from cad_foundation.training.train_cad_vla import load_config, resolve_path
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

from cad_vla_flow.build_profile_targets import PROFILE_TARGET_SCHEMA
from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_AUDIT_SCHEMA,
    CAD_LENGTH_QUANTIZATION_CONTRACT,
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    CAD_LENGTH_QUANTIZATION_FIELD_SCHEMA,
    CADQuantizationError,
    assert_cad_length_quantization_contract,
    canonical_sha256,
    canonical_tick_payload_sha256,
)
from cad_vla_flow.dataset import (
    FusionFlowMatchingDataset,
    shared_profile_normalization_scale,
)
from cad_vla_flow.executor import CompiledProfileFreeCADExecutor
from cad_vla_flow.parameter_contract import (
    OrderedMagnitudeFSQ,
    ParameterExecutionContract,
)
from cad_vla_flow.curve_contract import (
    configured_curve_replacement,
    configured_profile_curve_types,
)
from cad_vla_flow.profile_compiler import ProfileCompilerConfig, StrictProfileCompiler
from cad_vla_flow.profile_flow import (
    ProfileFlowCapacity,
    _profile_geometry_slots_to_continuous,
    _to_profile_geometry_slots,
    continuous_from_schema_tensors,
    topology_and_continuous_to_schema_tensors,
    topology_from_schema_tensors,
)
from cad_vla_flow.profile_geometry_fsq import (
    PROFILE_GEOMETRY_SLOT_KINDS,
    ProfileGeometryFSQ,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
    ProfileCapacity,
    ProfileSchema,
    SupportPlane,
    denormalize_cad_tensor_scalar,
)


ROUNDTRIP_SCHEMA = "cad_vla_flow.profile_gt_roundtrip.v7"
REFERENCE_TICK_STAGE = "pointer_reframe_exact_distance"
FORMAL_STAGE = "profile_fsq_roundtrip_model_float32_distance"
REQUIRED_TICK_STAGES = (
    "tensor_roundtrip_exact_distance",
    "tensor_roundtrip_model_float32_distance",
    FORMAL_STAGE,
    "tensor_roundtrip_legacy_python_promoted_distance",
)


def _assert_finite_json_numbers(value: Any, *, path: str = "$") -> None:
    """Reject every non-finite JSON number with an actionable field path."""

    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RuntimeError(
                f"round-trip report contains a non-finite float at {path}: {value!r}"
            )
        return
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_finite_json_numbers(child, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_finite_json_numbers(child, path=f"{path}[{index}]")


def _roundtrip_execution_json(result: Any) -> dict[str, Any]:
    """Project an executor result into the finite round-trip report contract.

    ``ExecutionResult`` uses ``-inf`` as an internal sentinel until candidate
    ranking is applied.  GT round-trip verification deliberately does not rank
    candidates, so that one sentinel means "not applicable", not a numerical
    score.  It is represented as JSON ``null`` with an explicit status.  No
    other NaN/Inf value is accepted.
    """

    payload = copy.deepcopy(result.to_json())
    total_score = payload.get("total_score")
    score_terms = payload.get("score_terms")
    if not isinstance(score_terms, dict):
        raise RuntimeError("round-trip execution score_terms must be a mapping")
    if (
        total_score is None
        and not score_terms
    ) or (
        isinstance(total_score, float)
        and total_score == -math.inf
        and not score_terms
    ):
        payload["total_score"] = None
        payload["total_score_status"] = "not_applicable_roundtrip_verification"
    elif (
        isinstance(total_score, (int, float))
        and not isinstance(total_score, bool)
        and math.isfinite(float(total_score))
    ):
        payload["total_score_status"] = "computed"
    else:
        raise RuntimeError(
            "round-trip execution has an invalid total_score sentinel: "
            f"total_score={total_score!r}, score_terms={score_terms!r}"
        )
    _assert_finite_json_numbers(payload)
    return payload


def _canonical_tick_payload_from_compiled(compiled: Any) -> dict[str, Any]:
    """Extract a float-free, order-stable tick payload from compiler audit data.

    The compiler owns quantization and records both raw millimetres and integer
    ticks for diagnostics.  Only ``path`` and ``ticks`` are canonical: raw
    floating values are intentionally excluded from equality and hashing.
    """

    diagnostics = getattr(compiled, "diagnostics", None)
    if not isinstance(diagnostics, dict):
        raise RuntimeError("compiled action has no diagnostics mapping")
    audit = diagnostics.get("cad_length_quantization")
    if not isinstance(audit, dict):
        raise RuntimeError(
            "compiled action is missing cad_length_quantization audit"
        )
    if audit.get("schema") != CAD_LENGTH_QUANTIZATION_AUDIT_SCHEMA:
        raise RuntimeError(
            "compiled CAD length quantization audit schema differs: "
            f"value={audit.get('schema')!r}, "
            f"expected={CAD_LENGTH_QUANTIZATION_AUDIT_SCHEMA!r}"
        )
    contract = audit.get("contract")
    try:
        assert_cad_length_quantization_contract(
            contract,
            label="compiled CAD length quantization contract",
        )
    except CADQuantizationError as exc:
        raise RuntimeError(str(exc)) from exc
    if (
        audit.get("contract_sha256")
        != CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
    ):
        raise RuntimeError(
            "compiled CAD length quantization contract hash differs: "
            f"value={audit.get('contract_sha256')!r}, "
            f"expected={CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256!r}"
        )
    embedded_audit_sha256 = audit.get("audit_sha256")
    audit_body = {
        key: value for key, value in audit.items() if key != "audit_sha256"
    }
    try:
        computed_audit_sha256 = canonical_sha256(audit_body)
    except CADQuantizationError as exc:
        raise RuntimeError(
            f"compiled CAD length quantization audit is not canonical: {exc}"
        ) from exc
    if embedded_audit_sha256 != computed_audit_sha256:
        raise RuntimeError(
            "compiled CAD length quantization audit hash differs: "
            f"value={embedded_audit_sha256!r}, "
            f"expected={computed_audit_sha256!r}"
        )
    raw_fields = audit.get("fields")
    if not isinstance(raw_fields, list) or not raw_fields:
        raise RuntimeError(
            "compiled cad_length_quantization.fields must be a non-empty list"
        )
    payload: dict[str, int] = {}
    seen_paths: set[str] = set()
    for index, field in enumerate(raw_fields):
        if not isinstance(field, dict):
            raise RuntimeError(
                f"cad_length_quantization.fields[{index}] must be a mapping"
            )
        if field.get("schema") != CAD_LENGTH_QUANTIZATION_FIELD_SCHEMA:
            raise RuntimeError(
                f"cad_length_quantization.fields[{index}].schema is invalid"
            )
        path = field.get("path")
        quantized = field.get("quantized")
        if not isinstance(quantized, dict):
            raise RuntimeError(
                "cad_length_quantization.fields"
                f"[{index}].quantized must be a mapping"
            )
        ticks = quantized.get("ticks")
        if not isinstance(path, str) or not path:
            raise RuntimeError(
                f"cad_length_quantization.fields[{index}].path must be non-empty"
            )
        if isinstance(ticks, bool) or not isinstance(ticks, int):
            raise RuntimeError(
                "cad_length_quantization.fields"
                f"[{index}].quantized.ticks must be an integer"
            )
        if path in seen_paths:
            raise RuntimeError(
                f"cad_length_quantization contains duplicate path {path!r}"
            )
        seen_paths.add(path)
        payload[path] = ticks
    summary = audit.get("summary")
    if (
        not isinstance(summary, dict)
        or summary.get("field_count") != len(payload)
    ):
        raise RuntimeError(
            "compiled CAD length quantization summary.field_count differs "
            "from the canonical payload"
        )
    payload = dict(sorted(payload.items()))
    try:
        payload_sha256 = canonical_tick_payload_sha256(payload)
    except CADQuantizationError as exc:
        raise RuntimeError(
            f"compiled canonical tick payload is invalid: {exc}"
        ) from exc
    if audit.get("canonical_tick_payload_sha256") != payload_sha256:
        raise RuntimeError(
            "compiled canonical tick payload hash differs: "
            f"value={audit.get('canonical_tick_payload_sha256')!r}, "
            f"expected={payload_sha256!r}"
        )
    return payload


def _canonical_tick_contract(
    compiled_stages: dict[str, Any],
) -> dict[str, Any]:
    """Build the formal tick-equality gate across every tensor distance path."""

    required = (REFERENCE_TICK_STAGE, *REQUIRED_TICK_STAGES)
    missing = [name for name in required if name not in compiled_stages]
    if missing:
        raise RuntimeError(f"compiled stages are missing tick audits: {missing}")
    payloads = {
        name: _canonical_tick_payload_from_compiled(compiled_stages[name])
        for name in required
    }
    hashes = {
        name: canonical_tick_payload_sha256(payload)
        for name, payload in payloads.items()
    }
    reference_payload = payloads[REFERENCE_TICK_STAGE]
    reference_hash = hashes[REFERENCE_TICK_STAGE]
    stages = {
        name: {
            "payload": payloads[name],
            "sha256": hashes[name],
            "matches_reference_payload": payloads[name] == reference_payload,
            "matches_reference_sha256": hashes[name] == reference_hash,
        }
        for name in REQUIRED_TICK_STAGES
    }
    match = all(
        stage["matches_reference_payload"]
        and stage["matches_reference_sha256"]
        for stage in stages.values()
    )
    return {
        "required": True,
        "contract": CAD_LENGTH_QUANTIZATION_CONTRACT,
        "reference_stage": REFERENCE_TICK_STAGE,
        "formal_stage": FORMAL_STAGE,
        "reference_payload": reference_payload,
        "reference_sha256": reference_hash,
        "stages": stages,
        "match": match,
    }


def _finite_metric(metrics: dict[str, Any], key: str) -> float | None:
    try:
        value = float(metrics[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _integer_metric(metrics: dict[str, Any], key: str) -> int | None:
    value = metrics.get(key)
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--freecad-cmd", default="freecadcmd")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--point-sample-count", type=int, default=4096)
    parser.add_argument("--max-chamfer-norm", type=float, default=0.02)
    parser.add_argument("--min-fscore-2pct", type=float, default=0.90)
    parser.add_argument("--max-volume-rel-error", type=float, default=0.01)
    parser.add_argument("--max-area-rel-error", type=float, default=0.01)
    parser.add_argument(
        "--max-kernel-symmetric-difference-rel-change",
        type=float,
        default=0.02,
    )
    return parser.parse_args()


def schema_from_dataset_item(item: dict[str, Any]) -> ProfileSchema:
    """Run the exact pointer-frame tensor decoder used by formal inference."""

    tensor_names = {
        "profile_mask",
        "plane",
        "loop_mask",
        "loop_is_outer",
        "loop_vertex_uv",
        "loop_vertex_mask",
        "curve_mask",
        "curve_type_ids",
        "curve_geometry",
        "curve_geometry_mask",
        "curve_normal_sign",
        "nurbs_degree",
        "nurbs_rational",
        "nurbs_periodic",
        "nurbs_control_points",
        "nurbs_control_mask",
        "nurbs_knots",
        "nurbs_knot_mask",
        "nurbs_weights",
        "nurbs_weight_mask",
    }
    missing = sorted(
        name for name in tensor_names if f"profile_{name}" not in item
    )
    if missing:
        raise ValueError(
            "formal v5 Profile round-trip requires shared-vertex tensors; "
            f"missing={missing}"
        )
    tensors = {
        name: item[f"profile_{name}"]
        for name in tensor_names
    }
    source_schema = item.get("profile_schema_json") or {}
    profiles = source_schema.get("profiles") or []
    profile_ids = [str(profile["profile_id"]) for profile in profiles]
    sketch_ids = [profile.get("sketch_id") for profile in profiles]
    normalization_scale = shared_profile_normalization_scale(item)
    return ProfileSchema.from_tensors(
        tensors,
        normalization_scale=normalization_scale,
        support_plane=SupportPlane.from_dict(item["profile_pointer_plane"]),
        profile_ids=profile_ids,
        sketch_ids=sketch_ids,
        source={
            "source": "dataset_pointer_tensor_roundtrip",
            "transition_id": item.get("sample_id"),
        },
    )


def profile_fsq_schema_from_dataset_item(
    item: dict[str, Any],
    *,
    flow_capacity: ProfileFlowCapacity,
    geometry_fsq: ProfileGeometryFSQ,
) -> tuple[ProfileSchema, dict[str, Any]]:
    """Exercise the exact train/inference code+residual decoder on GT tensors."""

    tensor_names = {
        "profile_mask", "plane", "loop_mask", "loop_is_outer",
        "loop_vertex_uv", "loop_vertex_mask", "curve_mask", "curve_type_ids",
        "curve_geometry", "curve_geometry_mask", "curve_normal_sign",
        "nurbs_degree", "nurbs_rational", "nurbs_periodic",
        "nurbs_control_points", "nurbs_control_mask", "nurbs_knots",
        "nurbs_knot_mask", "nurbs_weights", "nurbs_weight_mask",
    }
    tensors = {name: item[f"profile_{name}"] for name in tensor_names}
    topology = topology_from_schema_tensors(tensors, flow_capacity)
    continuous = continuous_from_schema_tensors(tensors, topology, flow_capacity)
    masks = topology.valid_masks(flow_capacity)
    values, active = _to_profile_geometry_slots(
        continuous, topology, masks, flow_capacity
    )
    encoded = geometry_fsq.encode_torch(
        values, PROFILE_GEOMETRY_SLOT_KINDS, active
    )
    decoded_values = geometry_fsq.decode_latent_torch(
        encoded.codes,
        encoded.residual_latent,
        PROFILE_GEOMETRY_SLOT_KINDS,
        active,
    )
    reencoded = geometry_fsq.encode_torch(
        decoded_values, PROFILE_GEOMETRY_SLOT_KINDS, active
    )
    if not reencoded.codes.equal(encoded.codes):
        raise RuntimeError("GT Profile FSQ decode/re-encode changed coarse codes")
    decoded_continuous, valid, _diagnostics, _packed = (
        _profile_geometry_slots_to_continuous(
            decoded_values, active, topology, masks, flow_capacity
        )
    )
    if not valid.all():
        raise RuntimeError("GT Profile FSQ round-trip produced invalid geometry")
    plane = tensors["plane"]
    if plane.ndim == 3:
        plane = plane.unsqueeze(0)
    decoded_tensors = topology_and_continuous_to_schema_tensors(
        topology, decoded_continuous, flow_capacity, plane
    )
    one = {
        name: value[0]
        for name, value in decoded_tensors.items()
        if name != "geometry"
    }
    source_schema = item.get("profile_schema_json") or {}
    profiles = source_schema.get("profiles") or []
    schema = ProfileSchema.from_tensors(
        one,
        normalization_scale=shared_profile_normalization_scale(item),
        support_plane=SupportPlane.from_dict(item["profile_pointer_plane"]),
        profile_ids=[str(profile["profile_id"]) for profile in profiles],
        sketch_ids=[profile.get("sketch_id") for profile in profiles],
        source={
            "source": "dataset_profile_geometry_fsq_roundtrip",
            "transition_id": item.get("sample_id"),
        },
    )
    error = (decoded_values[active] - values[active]).abs()
    return schema, {
        "contract_sha256": geometry_fsq.contract_sha256,
        "active_code_count": int(active.sum().item()),
        "reencode_codes_match": True,
        "max_abs_normalized_reconstruction_error": (
            float(error.max().item()) if error.numel() else 0.0
        ),
        "raw_absolute_geometry_fallback_used": False,
    }


def _canonical_pointer_reference_schema(
    native_schema: ProfileSchema,
    pointer_plane: SupportPlane,
) -> ProfileSchema:
    """Build the tick reference in the same canonical UV order as tensors.

    Tensorisation deliberately chooses the minimum typed tick signature over
    every cyclic rotation and traversal direction of a closed loop.  A raw
    Fusion loop may describe the identical wire from another starting vertex
    or in the opposite direction.  The reference must therefore be reframed
    first and canonicalised second; otherwise path-indexed tick comparison
    mistakes an equivalent curve permutation for coordinate drift.
    """

    return native_schema.reframe(pointer_plane).canonicalize_shared_vertices()


def _oriented_cad_action(
    cad_action: dict[str, Any], signed_distance_mm: float
) -> dict[str, Any]:
    result = copy.deepcopy(cad_action)
    extent_one = result.get("extent_one")
    if not isinstance(extent_one, dict):
        raise ValueError("GT CAD action has no extent_one mapping")
    distance = extent_one.get("distance")
    if not isinstance(distance, dict):
        raise ValueError("GT CAD action has no extent_one.distance mapping")
    distance["value"] = float(signed_distance_mm)
    distance["unit"] = "mm"
    distance["source"] = "pointer_oriented_full_profile_gt"
    return result


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    allowed_curve_types = configured_profile_curve_types(config)
    replacement_config = configured_curve_replacement(config)
    data_cfg = config["data"]
    capacity = ProfileCapacity(**{
        key: int(value)
        for key, value in (data_cfg.get("profile_capacity") or {}).items()
    })
    capacity.validate()
    vocab = FusionPointDeltaVocabulary.load(
        resolve_path(config["paths"]["vocab"], config_path)
    )
    distance_fsq = OrderedMagnitudeFSQ.from_dict(
        config["model"]["ordered_magnitude_fsq"]
    )
    profile_flow_config = config["model"].get("profile_flow")
    if not isinstance(profile_flow_config, dict):
        raise ValueError("model.profile_flow is required")
    flow_capacity = ProfileFlowCapacity.from_dict(
        profile_flow_config.get("capacity") or {}
    )
    profile_geometry_fsq = ProfileGeometryFSQ.from_dict(
        profile_flow_config.get("geometry_fsq") or {}
    )
    execution_payload = config["model"].get("parameter_execution_contract")
    if not isinstance(execution_payload, dict):
        raise ValueError(
            "model.parameter_execution_contract must explicitly declare the "
            "deployed CAD executor subset"
        )
    parameter_execution_contract = ParameterExecutionContract.from_config(
        execution_payload,
        vocabulary_operations=vocab.operations,
        vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance_fsq.bin_count,
    )
    dataset = FusionFlowMatchingDataset(
        args.manifest.resolve(),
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
        profile_capacity=capacity,
        require_profile_target=True,
        max_pointer_match_score=float(data_cfg.get("max_pointer_match_score", 0.02)),
        min_pointer_match_margin=float(data_cfg.get("min_pointer_match_margin", 0.005)),
    )
    if not 0 <= int(args.row_index) < len(dataset):
        raise IndexError(f"row-index {args.row_index} outside dataset of length {len(dataset)}")
    item = dataset[int(args.row_index)]
    shared_scale = shared_profile_normalization_scale(item)
    asset_path = Path(str(item.get("profile_target_path") or "")).resolve()
    if not asset_path.is_file():
        raise FileNotFoundError(f"Full profile target is missing: {asset_path}")
    asset = json.loads(asset_path.read_text(encoding="utf-8"))
    if asset.get("schema") != PROFILE_TARGET_SCHEMA:
        raise ValueError(f"Unsupported profile target schema: {asset.get('schema')!r}")
    if (
        asset.get("profile_representation_contract")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        or asset.get("profile_representation_sha256")
        != PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
    ):
        raise ValueError(
            "Profile target is not bound to the formal v5 shared-vertex "
            "representation; rebuild Profile targets"
        )
    native_cad_action = copy.deepcopy(asset.get("cad_action_step") or {})
    profile_specs = asset.get("profile_specs") or []
    if not profile_specs or not native_cad_action:
        raise ValueError("Profile target must contain profile_specs and cad_action_step")
    # This is deliberately the full training/inference contract, not the
    # shorter raw-profile converter path.
    tensor_schema = schema_from_dataset_item(item)
    fsq_schema, profile_geometry_fsq_audit = (
        profile_fsq_schema_from_dataset_item(
            item,
            flow_capacity=flow_capacity,
            geometry_fsq=profile_geometry_fsq,
        )
    )
    pointer_plane = SupportPlane.from_dict(item["profile_pointer_plane"])
    native_schema = ProfileSchema.from_profile_specs(
        profile_specs,
        source={
            "source": "native_profile_asset",
            "transition_id": item.get("sample_id"),
        },
    )
    pointer_schema = _canonical_pointer_reference_schema(
        native_schema,
        pointer_plane,
    )
    exact_signed_distance_mm = float(item["signed_distance_mm"].item())
    model_signed_distance_normalized = float(
        item["signed_distance_target"].item()
    )
    model_reconstructed_distance_mm = denormalize_cad_tensor_scalar(
        item["signed_distance_target"],
        shared_scale,
        path="gt.model_signed_distance",
    )
    # Diagnostic only: reproduce the removed asymmetric path that promoted the
    # normalized float32 quotient to Python float64 before multiplying by the
    # sample scale.
    legacy_python_promoted_distance_mm = (
        float(item["signed_distance_target"].item())
        * shared_scale
    )
    pointer_exact_cad_action = _oriented_cad_action(
        native_cad_action,
        exact_signed_distance_mm,
    )
    pointer_model_cad_action = _oriented_cad_action(
        native_cad_action,
        model_reconstructed_distance_mm,
    )
    pointer_legacy_python_cad_action = _oriented_cad_action(
        native_cad_action,
        legacy_python_promoted_distance_mm,
    )
    compiler = StrictProfileCompiler(ProfileCompilerConfig(
        allowed_curve_types=tuple(sorted(allowed_curve_types))
    ))
    diagnostics = compiler.diagnostics(tensor_schema).to_json()
    expected_statistics = asset.get("statistics") or {}
    for key in (
        "profile_count",
        "loop_count",
        "outer_loop_count",
        "inner_loop_count",
        "curve_count",
    ):
        if key in expected_statistics and int(diagnostics[key]) != int(expected_statistics[key]):
            raise RuntimeError(
                f"Profile tensor round-trip changed {key}: "
                f"expected={expected_statistics[key]}, decoded={diagnostics[key]}"
            )
    def compile_stage(
        stage_schema: ProfileSchema,
        stage_action: dict[str, Any],
        source: str,
    ):
        return compiler.compile_action(
            stage_schema,
            cad_action=stage_action,
            diagnostics={
                "source": source,
                "complete_executable_profile": True,
                "dataset_nurbs_replacement_count": int(
                    (item.get("profile_curve_replacement") or {}).get(
                        "replacement_count", 0
                    )
                ),
                "primitive_fallback_used": False,
            },
        )

    compiled_stages = {
        "native_asset_exact_distance": compile_stage(
            native_schema,
            native_cad_action,
            "native_profile_asset",
        ),
        "pointer_reframe_exact_distance": compile_stage(
            pointer_schema,
            pointer_exact_cad_action,
            "authoritative_pointer_reframe",
        ),
        "tensor_roundtrip_exact_distance": compile_stage(
            tensor_schema,
            pointer_exact_cad_action,
            "dataset_pointer_tensor_roundtrip_exact_distance",
        ),
        "tensor_roundtrip_model_float32_distance": compile_stage(
            tensor_schema,
            pointer_model_cad_action,
            "dataset_pointer_tensor_roundtrip_model_float32_distance",
        ),
        "profile_fsq_roundtrip_model_float32_distance": compile_stage(
            fsq_schema,
            pointer_model_cad_action,
            "dataset_profile_geometry_fsq_roundtrip_model_float32_distance",
        ),
        "tensor_roundtrip_legacy_python_promoted_distance": compile_stage(
            tensor_schema,
            pointer_legacy_python_cad_action,
            "dataset_pointer_tensor_roundtrip_legacy_python_promoted_distance",
        ),
    }
    canonical_ticks = _canonical_tick_contract(compiled_stages)
    action_ir = CanonicalActionIR(
        action="extrude",
        dataset="fusion360",
        task="profile_gt_roundtrip",
        enums={
            "operation": pointer_exact_cad_action.get("operation"),
            "extent_type": pointer_exact_cad_action.get("extent_type"),
        },
    )
    output_dir = args.output_dir.resolve()
    context = ExecutionContext(
        current_step=Path(item["current_step_path"]),
        # This is the executed polyline target used by State/Delta training,
        # never the final design goal and never the unreplaced original next.
        goal_step=Path(item["next_step_path"]),
        current_point_path=Path(item["current_surface_path"]),
        goal_point_path=Path(item["next_surface_path"]),
        output_root=output_dir,
        entities=item["entities"],
        metadata={"comparison_target": "surrogate_next.step"},
    )
    executor = CompiledProfileFreeCADExecutor(
        freecad_cmd=args.freecad_cmd,
        timeout=int(args.timeout),
        point_sample_count=int(args.point_sample_count),
        allowed_curve_types=allowed_curve_types,
    )
    if not executor.available():
        raise FileNotFoundError(f"Real FreeCAD command is unavailable: {args.freecad_cmd}")
    stage_results = {
        stage_name: executor.execute(
            stage_compiled,
            action_ir,
            context,
            candidate_id=stage_name,
        )
        for stage_name, stage_compiled in compiled_stages.items()
    }
    stage_payloads = {
        stage_name: _roundtrip_execution_json(stage_result)
        for stage_name, stage_result in stage_results.items()
    }
    # The formal path is the production tensor decoder plus the continuous
    # float32 distance path.  Native/exact/legacy executions remain migration
    # diagnostics.  Their compiler-quantized tick payloads must nevertheless
    # equal the formal payload, proving that raw numerical residue cannot alter
    # the CAD action delivered to the kernel.
    result = stage_results[FORMAL_STAGE]
    chamfer = _finite_metric(result.metrics, "point_chamfer_norm")
    fscore = _finite_metric(result.metrics, "point_fscore_2pct")
    volume_error = _finite_metric(result.metrics, "volume_rel_error")
    area_error = _finite_metric(result.metrics, "area_rel_error")
    symmetric_change_error = _finite_metric(
        result.metrics, "kernel_symmetric_difference_rel_change"
    )
    result_body_count = _integer_metric(
        result.metrics, "serialized_result_body_count"
    )
    target_body_count = _integer_metric(
        result.metrics, "serialized_target_body_count"
    )
    result_face_count = _integer_metric(
        result.metrics, "serialized_result_face_count"
    )
    target_face_count = _integer_metric(
        result.metrics, "serialized_target_face_count"
    )
    result_edge_count = _integer_metric(
        result.metrics, "serialized_result_edge_count"
    )
    target_edge_count = _integer_metric(
        result.metrics, "serialized_target_edge_count"
    )
    serialized_topology_match = (
        result_body_count is not None
        and target_body_count is not None
        and result_face_count is not None
        and target_face_count is not None
        and result_edge_count is not None
        and target_edge_count is not None
        and result_body_count == target_body_count
        and result_face_count == target_face_count
        and result_edge_count == target_edge_count
    )
    fidelity_pass = (
        result.executed
        and result.solid_valid
        and result.output_step is not None
        and chamfer is not None
        and fscore is not None
        and volume_error is not None
        and area_error is not None
        and result.metrics.get("kernel_metric_available") is True
        and result.metrics.get("serialized_result_metric_available") is True
        and result.metrics.get("metric_world_state")
        == "serialized_result_step_reimport"
        and canonical_ticks["match"] is True
        and serialized_topology_match
        and symmetric_change_error is not None
        and chamfer <= float(args.max_chamfer_norm)
        and fscore >= float(args.min_fscore_2pct)
        and volume_error <= float(args.max_volume_rel_error)
        and area_error <= float(args.max_area_rel_error)
        and symmetric_change_error
        <= float(args.max_kernel_symmetric_difference_rel_change)
    )
    pointer_entity = item["entities"][int(item["pointer_target"])]
    report = {
        "schema": ROUNDTRIP_SCHEMA,
        "transition_id": item.get("sample_id"),
        "comparison_target": "surrogate_next.step",
        "original_next_usage": "approximation_audit_only",
        "allowed_profile_curve_types": sorted(allowed_curve_types),
        "profile_curve_replacement": replacement_config.to_dict(),
        "target_curve_replacement": item.get("profile_curve_replacement"),
        "profile_representation_contract": copy.deepcopy(
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        ),
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        "profile_geometry_fsq": profile_geometry_fsq_audit,
        "parameter_execution_contract": (
            parameter_execution_contract.to_dict()
        ),
        "parameter_execution_contract_sha256": (
            parameter_execution_contract.contract_sha256
        ),
        "surrogate_supervision": item.get("surrogate_supervision"),
        "inference_curve_replacement_allowed": False,
        "verified_contract": [
            "support_pointer_selection",
            "pointer_support_plane",
            "complete_executable_profile_tensorize",
            "profile_shared_vertices_v5",
            "profile_schema_from_tensors",
            "profile_geometry_fsq_code_plus_residual_roundtrip",
            "strict_profile_compiler",
            "cad_length_quantization_canonical_ticks",
            "canonical_tick_payload_sha256",
            "real_freecad_opencascade",
        ],
        "pointer": {
            "local_id": int(item["pointer_target"]),
            "stable_id": pointer_entity["stable_id"],
            "match_score": float(item["pointer_match_score"]),
            "match_margin": float(item["pointer_match_margin"]),
            "support_origin_mm": pointer_entity.get("support_origin_mm"),
            "support_geometry_source": pointer_entity.get(
                "support_geometry_source"
            ),
            "support_plane": item.get("profile_pointer_plane"),
            "native_to_pointer_alignment": item.get(
                "profile_support_alignment"
            ),
        },
        "decoded_profile_diagnostics": diagnostics,
        "distance_contract": {
            "exact_cad_signed_distance_mm": exact_signed_distance_mm,
            "exact_cad_dtype": str(item["signed_distance_mm"].dtype),
            "model_normalized_float32": model_signed_distance_normalized,
            "model_reconstructed_distance_mm": model_reconstructed_distance_mm,
            "model_quantization_error_mm": (
                model_reconstructed_distance_mm - exact_signed_distance_mm
            ),
            "legacy_python_promoted_distance_mm": (
                legacy_python_promoted_distance_mm
            ),
            "legacy_python_promoted_quantization_error_mm": (
                legacy_python_promoted_distance_mm - exact_signed_distance_mm
            ),
            "raw_exact_stage_is_migration_diagnostic": True,
            "formal_roundtrip_stage": FORMAL_STAGE,
            "formal_roundtrip_uses_compiler_quantized_model_value": True,
        },
        "profile_normalization_contract": {
            "point_scale": shared_scale,
            "profile_scale": shared_scale,
            "policy": item.get("profile_normalization_scale_policy"),
            "shared_scale": True,
            "inverse_multiply_in_tensor_dtype": True,
        },
        "serialized_topology_contract": {
            "required": True,
            "formal_stage": FORMAL_STAGE,
            "match": serialized_topology_match,
            "result_body_count": result_body_count,
            "target_body_count": target_body_count,
            "result_face_count": result_face_count,
            "target_face_count": target_face_count,
            "result_edge_count": result_edge_count,
            "target_edge_count": target_edge_count,
        },
        "canonical_tick_contract": canonical_ticks,
        "execution_score_contract": {
            "candidate_ranking_applied": False,
            "unscored_total_score_representation": "null",
            "unscored_total_score_status": (
                "not_applicable_roundtrip_verification"
            ),
            "non_finite_json_numbers_allowed": False,
        },
        "diagnostic_stages": {
            stage_name: copy.deepcopy(stage_payload)
            for stage_name, stage_payload in stage_payloads.items()
        },
        "thresholds": {
            "max_point_chamfer_norm": float(args.max_chamfer_norm),
            "min_point_fscore_2pct": float(args.min_fscore_2pct),
            "max_volume_rel_error": float(args.max_volume_rel_error),
            "max_area_rel_error": float(args.max_area_rel_error),
            "max_kernel_symmetric_difference_rel_change": float(
                args.max_kernel_symmetric_difference_rel_change
            ),
            "point_sample_count": int(args.point_sample_count),
        },
        "execution": copy.deepcopy(stage_payloads[FORMAL_STAGE]),
        "status": "PASS" if fidelity_pass else "FAIL",
    }
    _assert_finite_json_numbers(report)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "profile_gt_roundtrip.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(
        {"status": report["status"], "report": report_path.as_posix()},
        ensure_ascii=False,
        allow_nan=False,
    ))
    if not fidelity_pass:
        raise RuntimeError(
            "GT Profile round-trip did not reproduce the canonical 0.001 mm "
            "tick payload and surrogate_next.step within the configured thresholds; "
            "do not train Profile Flow until profile_gt_roundtrip.json is fixed"
        )


if __name__ == "__main__":
    main()
