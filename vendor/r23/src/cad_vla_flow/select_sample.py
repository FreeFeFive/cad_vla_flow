"""Select one fully valid real Fusion transition for a deterministic smoke run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cad_foundation.training.train_cad_vla import load_config
from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.point_delta import load_change_supervision, load_surface_points
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
from cad_vla_flow.dataset import (
    FusionFlowMatchingDataset,
    SUPPORTED_EXTENT_DEFINITION,
    SUPPORTED_EXTENT_MODE,
    support_plane_from_entity,
)
from cad_vla_flow.build_profile_targets import (
    action_to_step_units,
    prepare_profile_specs_for_contract,
    resolve_row_profile_specs,
)
from cad_vla_flow.fusion_profile_frame import (
    FUSION_PROFILE_COORDINATE_CONTRACT,
    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256,
    fusion_profiles_to_step_model_space,
)
from cad_vla_flow.curve_contract import (
    configured_curve_replacement,
    configured_profile_curve_types,
)
from cad_vla_flow.profile_compiler import (
    ProfileCompilerConfig,
    StrictProfileCompiler,
)
from cad_vla_flow.parameter_contract import (
    OrderedMagnitudeFSQ,
    ParameterExecutionContract,
)
from cad_vla_flow.action_contract import ACTION_CONTRACT_SCHEMA
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
    ProfileSchema,
)


SUPPORTED_START_EXTENT = "ProfilePlaneStartDefinition"
FUSION_DISTANCE_UNITS = frozenset({"cm", "centimeter", "centimeters"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scan-limit", type=int, default=20000)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path)
    return parser.parse_args()


def _asset(row: dict, state: str, key: str) -> Path:
    return Path(str((row.get(state) or {}).get(key) or ""))


def _model_parameter(container: object, key: str) -> float | None:
    if not isinstance(container, dict):
        return None
    value = container.get(key)
    if isinstance(value, dict):
        value = value.get("value")
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def _eligible(row: dict) -> tuple[bool, str]:
    action = row.get("macro_action") or {}
    macro_operation = str(action.get("operation") or "")
    if macro_operation not in {"JoinFeatureOperation", "CutFeatureOperation"}:
        return False, "operation"
    if str(action.get("extent_type", "")) != SUPPORTED_EXTENT_MODE:
        return False, "extent_mode"
    target_action = row.get("target_action") or {}
    cad_action = target_action.get("cad_action") or {}
    cad_operation = cad_action.get("operation")
    if not isinstance(cad_operation, str) or not cad_operation:
        return False, "missing_cad_operation"
    if cad_operation != macro_operation:
        return False, "operation_mismatch"
    extent_one = cad_action.get("extent_one") or {}
    if str(cad_action.get("extent_type") or "") != SUPPORTED_EXTENT_MODE:
        return False, "cad_extent_mode"
    if str(extent_one.get("type") or "") != SUPPORTED_EXTENT_DEFINITION:
        return False, "extent_definition"
    if cad_action.get("extent_two") not in (None, {}):
        return False, "two_sided_extent"
    # Both values originate in the Fusion manifest and are signed centimetres.
    # STEP conversion happens later and scales both by 10.  Requiring the two
    # independent source fields to agree here prevents target preparation from
    # publishing an action whose schema and continuous target disagree.
    theta = target_action.get("theta") or {}
    theta_distance_value = theta.get("distance_one")
    if theta_distance_value is None:
        return False, "missing_distance"
    if isinstance(theta_distance_value, bool):
        return False, "invalid_distance"
    try:
        distance = float(theta_distance_value)
    except (TypeError, ValueError):
        return False, "invalid_distance"
    if not np.isfinite(distance) or abs(distance) <= 1.0e-8:
        return False, "invalid_distance"
    cad_distance_parameter = extent_one.get("distance")
    if (
        not isinstance(cad_distance_parameter, dict)
        or cad_distance_parameter.get("value") is None
    ):
        return False, "missing_cad_distance"
    if isinstance(cad_distance_parameter["value"], bool):
        return False, "invalid_cad_distance"
    try:
        cad_distance = float(cad_distance_parameter["value"])
    except (TypeError, ValueError):
        return False, "invalid_cad_distance"
    if not np.isfinite(cad_distance):
        return False, "invalid_cad_distance"
    cad_distance_unit = cad_distance_parameter.get("unit")
    normalized_cad_distance_unit = str(cad_distance_unit).strip().lower()
    if (
        cad_distance_unit is not None
        and normalized_cad_distance_unit not in FUSION_DISTANCE_UNITS
    ):
        return False, "cad_distance_unit"
    if not np.isclose(distance, cad_distance, rtol=1.0e-9, atol=1.0e-10):
        return False, "distance_mismatch"
    # The formal v2 executor currently predicts signed distance only.  Do not
    # select a sample whose GT also needs taper or a start offset and then
    # silently execute a different action.
    taper = _model_parameter(extent_one, "taper_angle")
    if taper is None:
        try:
            taper = float(theta.get("taper_angle_one", 0.0))
        except (TypeError, ValueError):
            return False, "invalid_taper"
    if not np.isfinite(taper) or abs(taper) > 1.0e-8:
        return False, "unsupported_nonzero_taper"
    start_extent = cad_action.get("start_extent")
    start_extent_type = (
        start_extent.get("type") if isinstance(start_extent, dict) else None
    ) or cad_action.get("start_extent_type")
    if str(start_extent_type or "") != SUPPORTED_START_EXTENT:
        return False, "unsupported_start_extent"
    start_offset = _model_parameter(start_extent, "offset")
    if start_offset is not None and abs(start_offset) > 1.0e-8:
        return False, "unsupported_start_offset"
    for state in ("current", "next", "goal"):
        for key in ("surface_point_path", "step_path"):
            if not _asset(row, state, key).is_file():
                return False, f"missing_{state}_{key}"
    change_path = Path(str(row.get("change_supervision_path") or ""))
    if not change_path.is_file():
        return False, "missing_change"
    current = load_surface_points(_asset(row, "current", "surface_point_path"))
    if current["points"].shape[0] < 64 or not np.any(current["face_ids"] >= 0):
        return False, "current_brep_entities"
    goal = load_surface_points(_asset(row, "goal", "surface_point_path"))
    if goal["points"].shape[0] < 64:
        return False, "goal_points"
    change = load_change_supervision(change_path)
    removed = int(np.asarray(change["current_removed_mask"]).sum())
    added = int(np.asarray(change["next_added_mask"]).sum())
    changed = removed + added
    if changed < 16:
        return False, "trivial_delta"
    if str(action.get("operation")) == "JoinFeatureOperation" and added < 16:
        return False, "join_without_added_region"
    if str(action.get("operation")) == "CutFeatureOperation" and removed < 16:
        return False, "cut_without_removed_region"
    geometry = target_action.get("geometry") or {}
    required_geometry = [f"sketch_origin_{axis}" for axis in "xyz"] + [
        f"sketch_normal_{axis}" for axis in "xyz"
    ]
    if any(geometry.get(key) is None for key in required_geometry):
        return False, "missing_pointer_geometry"
    return True, "ok"


def main() -> None:
    args = parse_args()
    allowed_profile_curves = None
    curve_replacement = None
    max_curves_per_loop = None
    max_entities = 64
    entity_feature_dim = 16
    max_pointer_match_score = 0.02
    min_pointer_match_margin = 0.005
    config = load_config(args.config.resolve())
    data_config = config.get("data") or {}
    model_config = config.get("model") or {}
    fsq_payload = model_config.get("ordered_magnitude_fsq")
    if not isinstance(fsq_payload, dict):
        raise ValueError(
            "model.ordered_magnitude_fsq must contain the complete formal FSQ contract"
        )
    distance_fsq = OrderedMagnitudeFSQ.from_dict(fsq_payload)
    if args.fusion_root is not None:
        allowed_profile_curves = configured_profile_curve_types(config)
        curve_replacement = configured_curve_replacement(config)
        data_capacity = data_config.get("profile_capacity") or {}
        model_capacity = (
            ((config.get("model") or {}).get("profile_flow") or {}).get("capacity")
            or {}
        )
        data_max_curves = int(data_capacity.get("max_curves", 0))
        model_max_curves = int(model_capacity.get("max_curves", 0))
        if data_max_curves != model_max_curves or data_max_curves <= 0:
            raise ValueError("data/model max_curves must match and be positive")
        max_curves_per_loop = data_max_curves
    max_entities = int(data_config.get("max_entities", max_entities))
    entity_feature_dim = int(
        data_config.get("entity_feature_dim", entity_feature_dim)
    )
    max_pointer_match_score = float(
        data_config.get("max_pointer_match_score", max_pointer_match_score)
    )
    min_pointer_match_margin = float(
        data_config.get("min_pointer_match_margin", min_pointer_match_margin)
    )
    if max_entities <= 0:
        raise ValueError("data.max_entities must be positive")
    if entity_feature_dim <= 0:
        raise ValueError("data.entity_feature_dim must be positive")
    if not np.isfinite(max_pointer_match_score) or max_pointer_match_score < 0.0:
        raise ValueError("data.max_pointer_match_score must be finite and non-negative")
    if not np.isfinite(min_pointer_match_margin) or min_pointer_match_margin < 0.0:
        raise ValueError("data.min_pointer_match_margin must be finite and non-negative")
    source = args.manifest.resolve()
    vocab = FusionPointDeltaVocabulary.load(args.vocab.resolve())
    execution_payload = model_config.get("parameter_execution_contract")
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reasons: dict[str, int] = {}
    selected = None
    selected_index = -1
    selected_profile_statistics = None
    selected_original_profile_statistics = None
    selected_replacement_report = None
    selected_tick_payload_sha256 = None
    design_cache: dict[str, dict] = {}
    for index, row in enumerate(iter_jsonl(source)):
        if index >= args.scan_limit:
            break
        try:
            valid, reason = _eligible(row)
        except Exception as exc:
            valid, reason = False, type(exc).__name__
        reasons[reason] = reasons.get(reason, 0) + 1
        if not valid:
            continue
        converted_profile_specs = None
        if allowed_profile_curves is not None:
            try:
                profile_specs = resolve_row_profile_specs(
                    row, args.fusion_root, design_cache=design_cache
                )
                profiles_mm = fusion_profiles_to_step_model_space(profile_specs)
                (
                    converted_profile_specs,
                    original_statistics,
                    statistics,
                    replacement_report,
                ) = prepare_profile_specs_for_contract(
                    profiles_mm,
                    allowed_curve_types=allowed_profile_curves,
                    replacement=curve_replacement,
                    max_curves_per_loop=max_curves_per_loop,
                    transition_id=str(
                        row.get("transition_id") or row.get("sample_id") or index
                    ),
                )
            except Exception as exc:
                reason = f"profile_contract_{type(exc).__name__}"
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
        args.out.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            # Final contract validation includes face aggregation, pointer
            # derivation, next-state loading, and typed parameter encoding.
            candidate = FusionFlowMatchingDataset(
                args.out,
                vocab,
                tokenizer=None,
                num_points=128,
                max_entities=max_entities,
                entity_feature_dim=entity_feature_dim,
                distance_fsq=distance_fsq,
                parameter_execution_contract=parameter_execution_contract,
                max_pointer_match_score=max_pointer_match_score,
                min_pointer_match_margin=min_pointer_match_margin,
            )[0]
        except Exception as exc:
            reason = f"adapter_{type(exc).__name__}"
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        if float(candidate["pointer_match_score"].item()) > max_pointer_match_score:
            reasons["pointer_plane_mismatch"] = reasons.get("pointer_plane_mismatch", 0) + 1
            continue
        if float(candidate["pointer_match_margin"].item()) < min_pointer_match_margin:
            reasons["pointer_plane_ambiguous"] = reasons.get("pointer_plane_ambiguous", 0) + 1
            continue
        if allowed_profile_curves is not None:
            try:
                pointer_plane = support_plane_from_entity(
                    candidate["entities"][int(candidate["pointer_target"])]
                )
            except Exception as exc:
                reason = f"pointer_plane_{type(exc).__name__}"
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            try:
                native_schema = ProfileSchema.from_profile_specs(
                    converted_profile_specs or [],
                    source={"selection_row_index": index},
                )
            except Exception as exc:
                reason = f"native_profile_{type(exc).__name__}"
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            try:
                pointer_schema = native_schema.reframe(pointer_plane)
            except Exception as exc:
                reason = f"pointer_profile_reframe_{type(exc).__name__}"
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            try:
                cad_action_mm = action_to_step_units(
                    dict((row.get("target_action") or {}).get("cad_action") or {})
                )
                compiled_candidate = StrictProfileCompiler(ProfileCompilerConfig(
                    allowed_curve_types=tuple(sorted(allowed_profile_curves))
                )).compile_action(
                    pointer_schema,
                    cad_action=cad_action_mm,
                    diagnostics={"source": "strict_smoke_sample_selection"},
                )
                selected_tick_payload_sha256 = compiled_candidate.diagnostics[
                    "cad_length_quantization"
                ]["canonical_tick_payload_sha256"]
            except Exception as exc:
                reason = f"quantized_profile_{type(exc).__name__}"
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
        selected = candidate
        selected_index = index
        if allowed_profile_curves is not None:
            selected_profile_statistics = statistics
            selected_original_profile_statistics = original_statistics
            selected_replacement_report = replacement_report
        break
    if selected is None:
        if args.out.exists():
            args.out.unlink()
        raise RuntimeError(
            f"No strict Fusion flow smoke sample found in first {args.scan_limit} rows: {reasons}"
        )
    summary = {
        "schema": "cad_vla_flow.selected_smoke_sample.v3",
        "fusion_profile_coordinate_contract": (
            FUSION_PROFILE_COORDINATE_CONTRACT
        ),
        "fusion_profile_coordinate_contract_sha256": (
            FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
        ),
        "action_contract_schema": ACTION_CONTRACT_SCHEMA,
        "source_manifest": source.as_posix(),
        "source_row_index": selected_index,
        "sample_id": selected["sample_id"],
        "operation_target": int(selected["operation_target"]),
        "pointer_target": int(selected["pointer_target"]),
        "pointer_entity": selected["entities"][int(selected["pointer_target"])],
        "pointer_match_score": float(selected["pointer_match_score"]),
        "pointer_match_margin": float(selected["pointer_match_margin"]),
        "extent_target": int(selected["extent_target"]),
        "distance_code_target": int(selected["distance_code_target"]),
        "ordered_magnitude_fsq": distance_fsq.to_dict(),
        "ordered_magnitude_fsq_sha256": distance_fsq.contract_sha256,
        "parameter_execution_contract": parameter_execution_contract.to_dict(),
        "parameter_execution_contract_sha256": (
            parameter_execution_contract.contract_sha256
        ),
        "profile_representation_contract": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
            if allowed_profile_curves is not None
            else None
        ),
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
            if allowed_profile_curves is not None
            else None
        ),
        "rejected_reasons": reasons,
        "allowed_profile_curve_types": (
            sorted(allowed_profile_curves)
            if allowed_profile_curves is not None
            else None
        ),
        "selected_profile_curve_types": (
            selected_profile_statistics.get("curve_types")
            if selected_profile_statistics is not None
            else None
        ),
        "selected_original_profile_curve_types": (
            selected_original_profile_statistics.get("curve_types")
            if selected_original_profile_statistics is not None
            else None
        ),
        "profile_curve_replacement": selected_replacement_report,
        "cad_length_tick_payload_sha256": selected_tick_payload_sha256,
        "profile_filter_policy": (
            curve_replacement.policy if curve_replacement is not None else None
        ),
        "sample_drop_allowed": False,
        "inference_profile_fallback_allowed": False,
        "selection_data_contract": {
            "max_entities": max_entities,
            "entity_feature_dim": entity_feature_dim,
            "max_pointer_match_score": max_pointer_match_score,
            "min_pointer_match_margin": min_pointer_match_margin,
        },
        "output_manifest": args.out.resolve().as_posix(),
    }
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
