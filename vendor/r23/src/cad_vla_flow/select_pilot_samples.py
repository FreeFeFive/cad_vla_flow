"""Select a strict, design-disjoint multi-part Profile Flow pilot split.

This entry point deliberately runs the same real Fusion eligibility, Profile
curve replacement, point/BRep adapter, pointer-plane, quantized Profile and
typed distance contracts as :mod:`cad_vla_flow.select_sample`.  It only adds
dataset-level selection: one singleton or one two-transition combination is
retained for every design and a deterministic search balances only factors
that actually occur in the strict candidate pool.

No row is weakened to make a quota.  If the requested design counts or the
declared coverage policy cannot be met, only ``selection_summary.json`` is
committed and the process exits with an error.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from cad_foundation.training.train_cad_vla import load_config
from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

from cad_vla_flow.action_contract import ACTION_CONTRACT_SCHEMA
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
    ProfileCurveReplacementConfig,
    configured_curve_replacement,
    configured_profile_curve_types,
)
from cad_vla_flow.dataset import FusionFlowMatchingDataset, support_plane_from_entity
from cad_vla_flow.nurbs_approximation import NurbsApproximationError
from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ, ParameterExecutionContract
from cad_vla_flow.profile_compiler import (
    ProfileCompilationError,
    ProfileCompilerConfig,
    StrictProfileCompiler,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
    ProfileSchemaError,
    ProfileSchema,
    SupportPlane,
)
from cad_vla_flow.select_sample import _eligible


SCHEMA = "cad_vla_flow.pilot_selection.v3"
SPLITS = ("train", "val", "test")
OPERATIONS = ("JoinFeatureOperation", "CutFeatureOperation")
POINTER_BUCKETS = ("XY", "XZ", "YZ", "dynamic_face")
FSQ_BUCKETS = ("q0", "q1", "q2", "q3")
DISTANCE_SIGNS = ("positive", "negative")


class CandidateRejected(RuntimeError):
    """Expected, audited rejection of one raw Fusion transition."""

    def __init__(self, reason: str, detail: str | None = None) -> None:
        self.reason = str(reason)
        self.detail = None if detail is None else str(detail)
        super().__init__(
            self.reason if self.detail is None else f"{self.reason}: {self.detail}"
        )


class SelectionFailure(RuntimeError):
    """Fail-closed inability to satisfy the published pilot contract."""

    def __init__(self, message: str, *, summary_path: Path) -> None:
        self.summary_path = summary_path
        super().__init__(message)


@dataclass(frozen=True)
class PilotProfileScope:
    """Explicit Tier-0 curriculum bounds, always capped by model capacity."""

    min_profiles: int
    max_profiles: int
    min_outer_loops: int
    max_outer_loops: int
    max_inner_loops: int
    min_curves: int
    max_curves: int

    def to_dict(self) -> dict[str, int]:
        return {
            "profile_count_min": self.min_profiles,
            "profile_count_max": self.max_profiles,
            "outer_loop_count_min": self.min_outer_loops,
            "outer_loop_count_max": self.max_outer_loops,
            "inner_loop_count_max": self.max_inner_loops,
            "curve_count_min": self.min_curves,
            "curve_count_max": self.max_curves,
        }


@dataclass(frozen=True)
class PilotCoverageConfig:
    require_all_available_globally: bool
    minimum_distinct_categories_per_split: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "require_all_available_globally": (
                self.require_all_available_globally
            ),
            "minimum_distinct_categories_per_split": (
                self.minimum_distinct_categories_per_split
            ),
        }


@dataclass(frozen=True)
class ValidationContext:
    vocab: FusionPointDeltaVocabulary
    distance_fsq: OrderedMagnitudeFSQ
    parameter_execution_contract: ParameterExecutionContract
    allowed_profile_curves: frozenset[str]
    curve_replacement: ProfileCurveReplacementConfig
    max_curves_per_loop: int
    profile_scope: PilotProfileScope
    coverage: PilotCoverageConfig
    max_entities: int
    entity_feature_dim: int
    max_pointer_match_score: float
    min_pointer_match_margin: float


@dataclass(frozen=True)
class Candidate:
    row_index: int
    row: dict[str, Any]
    transition_id: str
    design_id: str
    operation: str
    pointer_bucket: str
    pointer_stable_id: str
    distance_sign: str
    distance_code: int
    fsq_bucket: str
    profile_statistics: dict[str, Any]
    original_profile_statistics: dict[str, Any]
    replacement_count: int
    pointer_match_score: float
    pointer_match_margin: float
    tick_payload_sha256: str

    def public_record(self) -> dict[str, Any]:
        return {
            "source_row_index": self.row_index,
            "transition_id": self.transition_id,
            "design_id": self.design_id,
            "operation": self.operation,
            "pointer_bucket": self.pointer_bucket,
            "pointer_stable_id": self.pointer_stable_id,
            "distance_sign": self.distance_sign,
            "distance_code": self.distance_code,
            "fsq_bucket": self.fsq_bucket,
            "profile_statistics": copy.deepcopy(self.profile_statistics),
            "original_profile_statistics": copy.deepcopy(
                self.original_profile_statistics
            ),
            "replacement_count": self.replacement_count,
            "pointer_match_score": self.pointer_match_score,
            "pointer_match_margin": self.pointer_match_margin,
            "cad_length_tick_payload_sha256": self.tick_payload_sha256,
        }

    def committed_row(self) -> dict[str, Any]:
        """Bind the explicit pilot identity used by every downstream audit."""

        value = copy.deepcopy(self.row)
        value["pilot_design_id"] = self.design_id
        value["pilot_operation"] = self.operation
        value["pilot_selection"] = {
            "schema": SCHEMA,
            "source_row_index": self.row_index,
            "pointer_bucket": self.pointer_bucket,
            "distance_sign": self.distance_sign,
            "distance_fsq_quartile": self.fsq_bucket,
            "cad_length_tick_payload_sha256": self.tick_payload_sha256,
        }
        return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-designs", type=int, default=24)
    parser.add_argument("--val-designs", type=int, default=8)
    parser.add_argument("--test-designs", type=int, default=8)
    parser.add_argument(
        "--transitions-per-design",
        "--max-per-design",
        dest="transitions_per_design",
        type=int,
        choices=(1, 2),
        default=1,
        help="Retain one singleton or a diverse pair for every selected design.",
    )
    parser.add_argument("--scan-limit", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=20260804)
    return parser.parse_args()


def _finite_nonnegative(value: object, *, name: str) -> float:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return numeric


def _reason_component(value: object) -> str:
    normalized = "".join(
        character if character.isalnum() or character == "_" else "_"
        for character in str(value)
    ).strip("_")
    return normalized or "unknown"


def _build_validation_context(
    *, config_path: Path, vocab_path: Path
) -> ValidationContext:
    config = load_config(config_path.resolve())
    data_config = config.get("data") or {}
    model_config = config.get("model") or {}
    fsq_payload = model_config.get("ordered_magnitude_fsq")
    if not isinstance(fsq_payload, dict):
        raise ValueError(
            "model.ordered_magnitude_fsq must contain the complete formal FSQ contract"
        )
    distance_fsq = OrderedMagnitudeFSQ.from_dict(fsq_payload)
    vocab = FusionPointDeltaVocabulary.load(vocab_path.resolve())
    execution_payload = model_config.get("parameter_execution_contract")
    if not isinstance(execution_payload, dict):
        raise ValueError(
            "model.parameter_execution_contract must declare the deployed executor subset"
        )
    execution_contract = ParameterExecutionContract.from_config(
        execution_payload,
        vocabulary_operations=vocab.operations,
        vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance_fsq.bin_count,
    )
    allowed_curves = configured_profile_curve_types(config)
    replacement = configured_curve_replacement(config)
    data_capacity = data_config.get("profile_capacity") or {}
    model_capacity = (
        ((model_config.get("profile_flow") or {}).get("capacity") or {})
    )
    data_max_curves = int(data_capacity.get("max_curves", 0))
    model_max_curves = int(model_capacity.get("max_curves", 0))
    if data_max_curves <= 0 or data_max_curves != model_max_curves:
        raise ValueError("data/model Profile max_curves must match and be positive")
    data_max_profiles = int(data_capacity.get("max_profiles", 0))
    model_max_profiles = int(model_capacity.get("max_profiles", 0))
    data_max_loops = int(data_capacity.get("max_loops", 0))
    model_max_loops = int(model_capacity.get("max_loops", 0))
    if data_max_profiles <= 0 or data_max_profiles != model_max_profiles:
        raise ValueError("data/model Profile max_profiles must match and be positive")
    if data_max_loops <= 0 or data_max_loops != model_max_loops:
        raise ValueError("data/model Profile max_loops must match and be positive")

    raw_scope = data_config.get("pilot_profile_scope") or {}
    if not isinstance(raw_scope, Mapping):
        raise TypeError("data.pilot_profile_scope must be a mapping")
    allowed_scope_keys = {
        "profile_count_min",
        "profile_count_max",
        "outer_loop_count_min",
        "outer_loop_count_max",
        "inner_loop_count_max",
        "curve_count_min",
        "curve_count_max",
    }
    unknown_scope_keys = set(raw_scope) - allowed_scope_keys
    if unknown_scope_keys:
        raise ValueError(
            "data.pilot_profile_scope has unknown fields: "
            f"{sorted(unknown_scope_keys)}"
        )
    profile_scope = PilotProfileScope(
        min_profiles=int(raw_scope.get("profile_count_min", 1)),
        max_profiles=int(raw_scope.get("profile_count_max", 1)),
        min_outer_loops=int(raw_scope.get("outer_loop_count_min", 1)),
        max_outer_loops=int(raw_scope.get("outer_loop_count_max", 1)),
        max_inner_loops=int(raw_scope.get("inner_loop_count_max", 0)),
        min_curves=int(raw_scope.get("curve_count_min", 1)),
        max_curves=int(raw_scope.get("curve_count_max", model_max_curves)),
    )
    if not 1 <= profile_scope.min_profiles <= profile_scope.max_profiles:
        raise ValueError("pilot profile_count bounds must be positive and ordered")
    if profile_scope.max_profiles > model_max_profiles:
        raise ValueError("pilot profile_count_max exceeds model capacity")
    if not 1 <= profile_scope.min_outer_loops <= profile_scope.max_outer_loops:
        raise ValueError("pilot outer_loop_count bounds must be positive and ordered")
    if profile_scope.max_outer_loops > model_max_loops:
        raise ValueError("pilot outer_loop_count_max exceeds model capacity")
    if not 0 <= profile_scope.max_inner_loops <= model_max_loops:
        raise ValueError("pilot inner_loop_count_max exceeds model capacity")
    if not 1 <= profile_scope.min_curves <= profile_scope.max_curves:
        raise ValueError("pilot curve_count bounds must be positive and ordered")
    if profile_scope.max_curves > model_max_curves:
        raise ValueError("pilot curve_count_max exceeds model capacity")

    raw_coverage = data_config.get("pilot_coverage") or {}
    if not isinstance(raw_coverage, Mapping):
        raise TypeError("data.pilot_coverage must be a mapping")
    allowed_coverage_keys = {
        "require_all_available_globally",
        "minimum_distinct_categories_per_split",
    }
    unknown_coverage_keys = set(raw_coverage) - allowed_coverage_keys
    if unknown_coverage_keys:
        raise ValueError(
            "data.pilot_coverage has unknown fields: "
            f"{sorted(unknown_coverage_keys)}"
        )
    require_global = raw_coverage.get("require_all_available_globally", True)
    if not isinstance(require_global, bool):
        raise TypeError(
            "data.pilot_coverage.require_all_available_globally must be boolean"
        )
    minimum_distinct = int(
        raw_coverage.get("minimum_distinct_categories_per_split", 1)
    )
    if minimum_distinct < 1 or minimum_distinct > 4:
        raise ValueError(
            "pilot minimum_distinct_categories_per_split must be in [1, 4]"
        )
    coverage = PilotCoverageConfig(
        require_all_available_globally=require_global,
        minimum_distinct_categories_per_split=minimum_distinct,
    )
    max_entities = int(data_config.get("max_entities", 64))
    entity_feature_dim = int(data_config.get("entity_feature_dim", 16))
    if max_entities <= 0 or entity_feature_dim <= 0:
        raise ValueError("entity capacities must be positive")
    return ValidationContext(
        vocab=vocab,
        distance_fsq=distance_fsq,
        parameter_execution_contract=execution_contract,
        allowed_profile_curves=frozenset(allowed_curves),
        curve_replacement=replacement,
        max_curves_per_loop=data_max_curves,
        profile_scope=profile_scope,
        coverage=coverage,
        max_entities=max_entities,
        entity_feature_dim=entity_feature_dim,
        max_pointer_match_score=_finite_nonnegative(
            data_config.get("max_pointer_match_score", 0.02),
            name="data.max_pointer_match_score",
        ),
        min_pointer_match_margin=_finite_nonnegative(
            data_config.get("min_pointer_match_margin", 0.005),
            name="data.min_pointer_match_margin",
        ),
    )


def _profile_scope_reason(
    statistics: Mapping[str, Any],
    *,
    scope: PilotProfileScope | None = None,
    allowed_curve_types: Iterable[str] = ("Line3D", "Arc3D", "Circle3D"),
) -> str | None:
    """Return why a converted Profile lies outside the declared Tier-0 scope."""

    scope = scope or PilotProfileScope(1, 1, 1, 1, 0, 1, 128)
    profile_count = int(statistics.get("profile_count", -1))
    if not scope.min_profiles <= profile_count <= scope.max_profiles:
        return "pilot_profile_count"
    outer_count = int(statistics.get("outer_loop_count", -1))
    if not scope.min_outer_loops <= outer_count <= scope.max_outer_loops:
        return "pilot_outer_loop_count"
    inner_count = int(statistics.get("inner_loop_count", -1))
    if not 0 <= inner_count <= scope.max_inner_loops:
        return "pilot_inner_loop_count"
    loop_count = int(statistics.get("loop_count", -1))
    if loop_count != outer_count + inner_count:
        return "pilot_loop_count_inconsistent"
    curve_count = int(statistics.get("curve_count", -1))
    if not scope.min_curves <= curve_count <= scope.max_curves:
        return "pilot_curve_count"
    curve_types = statistics.get("curve_types") or {}
    if not isinstance(curve_types, Mapping):
        return "pilot_curve_types"
    normalized = {
        str(key): int(value)
        for key, value in curve_types.items()
        if int(value) != 0
    }
    if sum(normalized.values()) != curve_count:
        return "pilot_curve_count_inconsistent"
    unsupported = set(normalized) - {str(value) for value in allowed_curve_types}
    if unsupported:
        return "pilot_unsupported_curve_type"
    return None


def _pointer_bucket(entity: Mapping[str, Any]) -> tuple[str, str]:
    stable_id = str(entity.get("stable_id") or "")
    entity_type = str(entity.get("entity_type") or "")
    if stable_id in {"XY", "XZ", "YZ"}:
        if entity_type != "construction_plane":
            raise CandidateRejected("pointer_plane_entity_type_mismatch")
        return stable_id, stable_id
    if entity_type == "construction_plane":
        raise CandidateRejected("unsupported_construction_plane")
    if not stable_id:
        raise CandidateRejected("missing_pointer_stable_id")
    return "dynamic_face", stable_id


def _fsq_bucket(code: int, bin_count: int) -> str:
    if not 0 <= code < bin_count:
        raise CandidateRejected("distance_code_out_of_range")
    quartile = min(3, (code * 4) // bin_count)
    return f"q{quartile}"


def _orientation_sign(schema: ProfileSchema, pointer: SupportPlane) -> float:
    if not schema.profiles:
        raise CandidateRejected("profile_schema_empty")
    dot = float(np.dot(
        np.asarray(pointer.normal, dtype=np.float64),
        np.asarray(schema.profiles[0].plane.normal, dtype=np.float64),
    ))
    if not math.isfinite(dot) or abs(dot) < 1.0 - 1.0e-8:
        raise CandidateRejected("profile_pointer_normal_mismatch")
    return 1.0 if dot >= 0.0 else -1.0


def _candidate_from_prepared_item(
    row: dict[str, Any],
    *,
    row_index: int,
    context: ValidationContext,
    converted_specs: Sequence[Mapping[str, Any]],
    original_statistics: Mapping[str, Any],
    statistics: Mapping[str, Any],
    replacement_report: Mapping[str, Any],
    item: Mapping[str, Any],
) -> Candidate:
    """Apply the shared post-adapter compiler/tick candidate contract."""

    transition_id = str(row.get("transition_id") or row.get("sample_id") or "")
    design_id = str(row.get("design_id") or "")
    if not transition_id:
        raise CandidateRejected("missing_transition_id")
    if not design_id:
        raise CandidateRejected("missing_design_id")
    pointer_score = float(item["pointer_match_score"].item())
    pointer_margin = float(item["pointer_match_margin"].item())
    if pointer_score > context.max_pointer_match_score:
        raise CandidateRejected("pointer_plane_mismatch")
    if pointer_margin < context.min_pointer_match_margin:
        raise CandidateRejected("pointer_plane_ambiguous")
    pointer_target = int(item["pointer_target"].item())
    entities = item["entities"]
    if not 0 <= pointer_target < len(entities):
        raise CandidateRejected("pointer_target_out_of_range")
    pointer_entity = entities[pointer_target]
    pointer_bucket, pointer_stable_id = _pointer_bucket(pointer_entity)

    try:
        pointer_plane = support_plane_from_entity(pointer_entity)
    except ValueError as exc:
        raise CandidateRejected("pointer_plane_contract", str(exc)) from exc
    try:
        native_schema = ProfileSchema.from_profile_specs(
            converted_specs,
            source={"selection_row_index": row_index, "transition_id": transition_id},
        )
    except ProfileSchemaError as exc:
        raise CandidateRejected(
            "native_profile_ProfileSchemaError", str(exc)
        ) from exc
    try:
        orientation = _orientation_sign(native_schema, pointer_plane)
    except CandidateRejected as exc:
        raise CandidateRejected(
            "pointer_profile_orientation_mismatch", exc.detail or str(exc)
        ) from exc
    try:
        pointer_schema = native_schema.reframe(pointer_plane)
    except ProfileSchemaError as exc:
        raise CandidateRejected(
            "pointer_profile_reframe_ProfileSchemaError", str(exc)
        ) from exc
    try:
        compiled = StrictProfileCompiler(ProfileCompilerConfig(
            allowed_curve_types=tuple(sorted(context.allowed_profile_curves))
        )).compile_action(
            pointer_schema,
            cad_action=action_to_step_units(
                dict((row.get("target_action") or {}).get("cad_action") or {})
            ),
            diagnostics={"source": "strict_multi_part_pilot_selection"},
        )
    except ProfileCompilationError as exc:
        raise CandidateRejected(
            "quantized_profile_ProfileCompilationError", str(exc)
        ) from exc
    diagnostics = compiled.diagnostics
    if not isinstance(diagnostics, Mapping):
        raise RuntimeError("compiled Profile diagnostics must be an object")
    quantization = diagnostics.get("cad_length_quantization")
    if not isinstance(quantization, Mapping):
        raise RuntimeError(
            "compiled Profile diagnostics are missing cad_length_quantization"
        )
    tick_payload_sha256 = quantization.get("canonical_tick_payload_sha256")
    if not isinstance(tick_payload_sha256, str):
        raise RuntimeError(
            "compiled Profile diagnostics are missing canonical_tick_payload_sha256"
        )
    if (
        len(tick_payload_sha256) != 64
        or any(character not in "0123456789abcdef" for character in tick_payload_sha256)
    ):
        raise RuntimeError(
            "compiled Profile diagnostics contain an invalid canonical tick hash"
        )

    signed_distance_mm = float(item["signed_distance_mm"].item()) * orientation
    if not math.isfinite(signed_distance_mm) or signed_distance_mm == 0.0:
        raise CandidateRejected("invalid_executable_distance")
    distance_sign = "positive" if signed_distance_mm > 0.0 else "negative"
    distance_code = int(item["distance_code_target"].item())
    operation = str((row.get("macro_action") or {}).get("operation") or "")
    if operation not in OPERATIONS:
        raise CandidateRejected("operation_after_adapter")

    return Candidate(
        row_index=row_index,
        row=copy.deepcopy(row),
        transition_id=transition_id,
        design_id=design_id,
        operation=operation,
        pointer_bucket=pointer_bucket,
        pointer_stable_id=pointer_stable_id,
        distance_sign=distance_sign,
        distance_code=distance_code,
        fsq_bucket=_fsq_bucket(distance_code, context.distance_fsq.bin_count),
        profile_statistics=copy.deepcopy(statistics),
        original_profile_statistics=copy.deepcopy(original_statistics),
        replacement_count=int(replacement_report.get("replacement_count", 0)),
        pointer_match_score=pointer_score,
        pointer_match_margin=pointer_margin,
        tick_payload_sha256=tick_payload_sha256,
    )


def _strict_candidate_from_row(
    row: dict[str, Any],
    *,
    row_index: int,
    context: ValidationContext,
    fusion_root: Path,
    candidate_manifest: Path,
    design_cache: dict[str, dict[str, Any]],
) -> Candidate:
    eligible, reason = _eligible(row)
    if not eligible:
        raise CandidateRejected(reason)
    transition_id = str(row.get("transition_id") or row.get("sample_id") or "")
    design_id = str(row.get("design_id") or "")
    if not transition_id:
        raise CandidateRejected("missing_transition_id")
    if not design_id:
        raise CandidateRejected("missing_design_id")

    try:
        native_specs = resolve_row_profile_specs(
            row, fusion_root, design_cache=design_cache
        )
        converted_specs, original_statistics, statistics, replacement_report = (
            prepare_profile_specs_for_contract(
                fusion_profiles_to_step_model_space(native_specs),
                allowed_curve_types=context.allowed_profile_curves,
                replacement=context.curve_replacement,
                max_curves_per_loop=context.max_curves_per_loop,
                transition_id=transition_id,
            )
        )
    except NurbsApproximationError as exc:
        raise CandidateRejected(
            "profile_contract_NurbsApproximationError_"
            + _reason_component(exc.code),
            exc.detail,
        ) from exc
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise CandidateRejected(
            f"profile_contract_{type(exc).__name__}", str(exc)
        ) from exc
    scope_reason = _profile_scope_reason(
        statistics,
        scope=context.profile_scope,
        allowed_curve_types=context.allowed_profile_curves,
    )
    if scope_reason is not None:
        raise CandidateRejected(scope_reason)

    candidate_manifest.write_text(
        json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    try:
        item = FusionFlowMatchingDataset(
            candidate_manifest,
            context.vocab,
            tokenizer=None,
            num_points=128,
            max_entities=context.max_entities,
            entity_feature_dim=context.entity_feature_dim,
            distance_fsq=context.distance_fsq,
            parameter_execution_contract=context.parameter_execution_contract,
            max_pointer_match_score=context.max_pointer_match_score,
            min_pointer_match_margin=context.min_pointer_match_margin,
        )[0]
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise CandidateRejected(f"adapter_{type(exc).__name__}", str(exc)) from exc

    return _candidate_from_prepared_item(
        row,
        row_index=row_index,
        context=context,
        converted_specs=converted_specs,
        original_statistics=original_statistics,
        statistics=statistics,
        replacement_report=replacement_report,
        item=item,
    )


def _stable_tiebreak(seed: int, values: Iterable[str]) -> int:
    payload = f"{seed}:" + "\x1f".join(values)
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def _option_diversity(option: Sequence[Candidate]) -> int:
    return (
        16 * len({candidate.operation for candidate in option})
        + 8 * len({candidate.pointer_bucket for candidate in option})
        + 4 * len({candidate.distance_sign for candidate in option})
        + 2 * len({candidate.fsq_bucket for candidate in option})
    )


def _design_options(
    candidates: Sequence[Candidate],
    *,
    transitions_per_design: int,
    seed: int,
) -> list[tuple[Candidate, ...]]:
    if transitions_per_design not in {1, 2}:
        raise ValueError("transitions_per_design must be one or two")
    # Feasibility depends only on the categorical coverage signature.  Group
    # raw transitions before forming pairs so the public two-transition mode
    # is bounded by the 64 possible signatures instead of materialising O(n²)
    # row pairs for a design with many transitions.
    by_signature: dict[
        frozenset[tuple[str, str]], list[Candidate]
    ] = defaultdict(list)
    for candidate in candidates:
        by_signature[_option_coverage_atoms((candidate,))].append(candidate)
    for values in by_signature.values():
        values.sort(key=lambda candidate: (
            _stable_tiebreak(seed, (candidate.transition_id,)),
            candidate.row_index,
        ))

    signatures = sorted(
        by_signature,
        key=lambda signature: sorted(signature),
    )
    if transitions_per_design == 1:
        options = [(by_signature[signature][0],) for signature in signatures]
    else:
        options: list[tuple[Candidate, ...]] = []
        for signature in signatures:
            values = by_signature[signature]
            if len(values) >= 2:
                options.append((values[0], values[1]))
        for left_index, left in enumerate(signatures):
            for right in signatures[left_index + 1:]:
                options.append((by_signature[left][0], by_signature[right][0]))
    options.sort(key=lambda option: (
        -_option_diversity(option),
        _stable_tiebreak(seed, sorted(item.transition_id for item in option)),
    ))
    # Options with the same categorical coverage mask are interchangeable for
    # feasibility.  Retain the highest-ranked representative of every unique
    # mask instead of an arbitrary top-K prefix that could delete the only
    # executable path to a rare category.
    unique: list[tuple[Candidate, ...]] = []
    seen: set[frozenset[tuple[str, str]]] = set()
    for option in options:
        atoms = _option_coverage_atoms(option)
        if atoms in seen:
            continue
        seen.add(atoms)
        unique.append(option)
    return unique


def _empirical_fsq_rebucket(
    candidates: Sequence[Candidate],
) -> tuple[list[Candidate], dict[str, Any]]:
    """Assign frequency-weighted ordered buckets in the strict pool.

    A code is assigned by the midpoint rank of all candidates carrying that
    code.  Equal codes therefore never split across buckets, while common
    codes contribute their real population mass.  Missing empirical buckets
    remain missing and are reported rather than invented as coverage targets.
    """

    code_counts = Counter(candidate.distance_code for candidate in candidates)
    unique_codes = sorted(code_counts)
    if not unique_codes:
        return [], {
            "method": "candidate_frequency_weighted_code_midpoint_quartiles_v1",
            "semantics": "strict_candidate_population_frequency",
            "candidate_count": 0,
            "unique_code_count": 0,
            "code_counts": {},
            "code_to_bucket": {},
            "available_buckets": [],
        }
    total = sum(code_counts.values())
    cumulative = 0
    code_to_bucket: dict[int, str] = {}
    if len(unique_codes) == 1:
        code_to_bucket[unique_codes[0]] = "q0"
    else:
        for code in unique_codes:
            count = code_counts[code]
            midpoint_twice = 2 * cumulative + count
            quartile = min(3, (midpoint_twice * 4) // (2 * total))
            code_to_bucket[code] = f"q{quartile}"
            cumulative += count
    rebucketed = [
        replace(candidate, fsq_bucket=code_to_bucket[candidate.distance_code])
        for candidate in candidates
    ]
    bucket_counts = Counter(candidate.fsq_bucket for candidate in rebucketed)
    return rebucketed, {
        "method": "candidate_frequency_weighted_code_midpoint_quartiles_v1",
        "semantics": "strict_candidate_population_frequency",
        "candidate_count": total,
        "unique_code_count": len(unique_codes),
        "minimum_code": unique_codes[0],
        "maximum_code": unique_codes[-1],
        "code_counts": {
            str(code): int(code_counts[code]) for code in unique_codes
        },
        "code_to_bucket": {
            str(code): code_to_bucket[code] for code in unique_codes
        },
        "bucket_counts": {
            bucket: int(bucket_counts.get(bucket, 0)) for bucket in FSQ_BUCKETS
        },
        "available_buckets": [
            bucket for bucket in FSQ_BUCKETS if bucket in set(code_to_bucket.values())
        ],
    }


def _distribution(candidates: Sequence[Candidate]) -> dict[str, dict[str, int]]:
    fields = {
        "operation": (OPERATIONS, lambda candidate: candidate.operation),
        "pointer": (POINTER_BUCKETS, lambda candidate: candidate.pointer_bucket),
        "distance_sign": (DISTANCE_SIGNS, lambda candidate: candidate.distance_sign),
        "fsq_quartile": (FSQ_BUCKETS, lambda candidate: candidate.fsq_bucket),
    }
    result: dict[str, dict[str, int]] = {}
    for name, (categories, getter) in fields.items():
        counts = Counter(getter(candidate) for candidate in candidates)
        result[name] = {category: int(counts.get(category, 0)) for category in categories}
    return result


def _build_coverage_policy(
    candidates: Sequence[Candidate],
    *,
    split_transition_counts: Mapping[str, int],
    config: PilotCoverageConfig | None = None,
) -> dict[str, Any]:
    config = config or PilotCoverageConfig(True, 1)
    distribution = _distribution(candidates)
    fields = {
        "operation": OPERATIONS,
        "pointer": POINTER_BUCKETS,
        "distance_sign": DISTANCE_SIGNS,
        "fsq_quartile": FSQ_BUCKETS,
    }
    nonempty_splits = sum(int(value) > 0 for value in split_transition_counts.values())
    policy_fields: dict[str, Any] = {}
    for field, categories in fields.items():
        design_support = {
            category: len({
                candidate.design_id
                for candidate in candidates
                if (
                    candidate.operation if field == "operation"
                    else candidate.pointer_bucket if field == "pointer"
                    else candidate.distance_sign if field == "distance_sign"
                    else candidate.fsq_bucket
                ) == category
            })
            for category in categories
        }
        available = [
            category for category in categories if distribution[field][category] > 0
        ]
        universal = [
            category
            for category in available
            if design_support[category] >= nonempty_splits
        ]
        per_split = {
            split: min(
                int(split_transition_counts[split]),
                len(available),
                config.minimum_distinct_categories_per_split,
                len(universal) if universal else 1,
            )
            for split in SPLITS
        }
        policy_fields[field] = {
            "available_categories": available,
            "available_counts": {
                category: distribution[field][category] for category in available
            },
            "available_design_counts": {
                category: design_support[category] for category in available
            },
            "required_global_categories": (
                available if config.require_all_available_globally else []
            ),
            "universally_available_categories": universal,
            "minimum_distinct_categories_per_split": per_split,
        }
    return {
        "schema": "cad_vla_flow.availability_aware_coverage.v1",
        "source": "strict_candidate_pool",
        "fixed_codebook_quartiles_required": False,
        "unavailable_categories_required": False,
        "configured": config.to_dict(),
        "fields": policy_fields,
    }


def _coverage_violations(
    selected: Mapping[str, Sequence[Candidate]],
    coverage_policy: Mapping[str, Any],
) -> list[str]:
    violations: list[str] = []
    policy_fields = coverage_policy.get("fields") or {}
    for split in SPLITS:
        rows = list(selected.get(split, ()))
        distribution = _distribution(rows)
        for field in ("operation", "pointer", "distance_sign", "fsq_quartile"):
            block = policy_fields.get(field) or {}
            target = int(
                (block.get("minimum_distinct_categories_per_split") or {}).get(
                    split, 0
                )
            )
            actual = sum(value > 0 for value in distribution[field].values())
            if actual < target:
                violations.append(f"{split}:{field}:distinct<{target}")

    all_rows = [candidate for split in SPLITS for candidate in selected.get(split, ())]
    global_distribution = _distribution(all_rows)
    for field in ("operation", "pointer", "distance_sign", "fsq_quartile"):
        required = (policy_fields.get(field) or {}).get(
            "required_global_categories"
        ) or []
        for category in required:
            if global_distribution[field][category] == 0:
                violations.append(f"global:{field}:{category}=0")
    return violations


def _balance_score(
    selected: Mapping[str, Sequence[Candidate]],
    coverage_policy: Mapping[str, Any],
) -> float:
    score = 0.0
    specifications = (
        ("operation", OPERATIONS, 4.0),
        ("distance_sign", DISTANCE_SIGNS, 4.0),
        ("pointer", POINTER_BUCKETS, 2.0),
        ("fsq_quartile", FSQ_BUCKETS, 1.0),
    )
    for split in SPLITS:
        rows = list(selected[split])
        distribution = _distribution(rows)
        for field, categories, weight in specifications:
            categories = tuple(
                ((coverage_policy.get("fields") or {}).get(field) or {}).get(
                    "available_categories"
                ) or ()
            )
            if not categories:
                continue
            target = len(rows) / len(categories)
            score += weight * sum(
                (distribution[field][category] - target) ** 2
                for category in categories
            ) / max(len(rows), 1)
    all_rows = [candidate for split in SPLITS for candidate in selected[split]]
    distribution = _distribution(all_rows)
    for field, categories, weight in specifications:
        categories = tuple(
            ((coverage_policy.get("fields") or {}).get(field) or {}).get(
                "available_categories"
            ) or ()
        )
        if not categories:
            continue
        target = len(all_rows) / len(categories)
        score += 0.5 * weight * sum(
            (distribution[field][category] - target) ** 2
            for category in categories
        ) / max(len(all_rows), 1)
    return float(score)


def _option_coverage_atoms(
    option: Sequence[Candidate],
) -> frozenset[tuple[str, str]]:
    return frozenset(
        (field, value)
        for candidate in option
        for field, value in (
            ("operation", candidate.operation),
            ("pointer", candidate.pointer_bucket),
            ("distance_sign", candidate.distance_sign),
            ("fsq_quartile", candidate.fsq_bucket),
        )
    )


def _exact_coverage_selection(
    options_by_design: Mapping[str, Sequence[tuple[Candidate, ...]]],
    *,
    split_design_counts: Mapping[str, int],
    coverage_policy: Mapping[str, Any],
) -> tuple[dict[str, list[Candidate]] | None, dict[str, Any]]:
    """Solve the complete pilot split contract as one binary MILP.

    Each binary ``x[design, option, split]`` selects at most one option for a
    design and places it in exactly one split.  Auxiliary presence variables
    make both global category coverage and the per-split distinct-category
    lower bounds explicit linear constraints.  HiGHS therefore supplies a
    feasibility witness or an infeasibility proof; random trials never decide
    whether the published split contract is satisfiable.
    """

    fields = ("operation", "pointer", "distance_sign", "fsq_quartile")
    policy_fields = coverage_policy.get("fields") or {}
    x_records: list[tuple[str, int, str, tuple[Candidate, ...]]] = []
    x_atoms: list[frozenset[tuple[str, str]]] = []
    for design_id in sorted(options_by_design):
        for option_index, option in enumerate(options_by_design[design_id]):
            atoms = _option_coverage_atoms(option)
            for split in SPLITS:
                x_records.append((design_id, option_index, split, option))
                x_atoms.append(atoms)

    y_records: list[tuple[str, str, str]] = []
    for split in SPLITS:
        for field in fields:
            block = policy_fields.get(field) or {}
            for category in block.get("available_categories") or ():
                y_records.append((split, field, str(category)))

    x_count = len(x_records)
    y_index = {
        record: x_count + offset for offset, record in enumerate(y_records)
    }
    variable_count = x_count + len(y_records)
    if variable_count == 0:
        return None, {
            "method": "scipy_milp_highs_exact_split_coverage_v1",
            "solver_status": "empty_model",
            "proof_complete": True,
            "binary_variable_count": 0,
            "constraint_count": 0,
        }

    design_variables: dict[str, list[int]] = defaultdict(list)
    split_variables: dict[str, list[int]] = defaultdict(list)
    split_atom_variables: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    global_atom_variables: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, ((design_id, _option_index, split, _option), atoms) in enumerate(
        zip(x_records, x_atoms)
    ):
        design_variables[design_id].append(index)
        split_variables[split].append(index)
        for field, category in atoms:
            split_atom_variables[(split, field, category)].append(index)
            global_atom_variables[(field, category)].append(index)

    matrix_rows: list[int] = []
    matrix_columns: list[int] = []
    matrix_values: list[float] = []
    lower_bounds: list[float] = []
    upper_bounds: list[float] = []

    def add_constraint(
        coefficients: Iterable[tuple[int, float]],
        *,
        lower: float = -np.inf,
        upper: float = np.inf,
    ) -> None:
        row = len(lower_bounds)
        for column, value in coefficients:
            matrix_rows.append(row)
            matrix_columns.append(int(column))
            matrix_values.append(float(value))
        lower_bounds.append(float(lower))
        upper_bounds.append(float(upper))

    for design_id in sorted(design_variables):
        add_constraint(
            ((index, 1.0) for index in design_variables[design_id]),
            upper=1.0,
        )
    for split in SPLITS:
        required = int(split_design_counts[split])
        add_constraint(
            ((index, 1.0) for index in split_variables[split]),
            lower=required,
            upper=required,
        )

    required_global_atoms: list[tuple[str, str]] = []
    for field in fields:
        block = policy_fields.get(field) or {}
        for category in block.get("required_global_categories") or ():
            atom = (field, str(category))
            required_global_atoms.append(atom)
            add_constraint(
                ((index, 1.0) for index in global_atom_variables[atom]),
                lower=1.0,
            )

    for record, variable in y_index.items():
        split, field, category = record
        supporting = split_atom_variables[(split, field, category)]
        add_constraint(
            itertools.chain(
                ((variable, 1.0),),
                ((index, -1.0) for index in supporting),
            ),
            upper=0.0,
        )
    for split in SPLITS:
        for field in fields:
            block = policy_fields.get(field) or {}
            target = int(
                (block.get("minimum_distinct_categories_per_split") or {}).get(
                    split, 0
                )
            )
            if target <= 0:
                continue
            categories = [
                str(value) for value in block.get("available_categories") or ()
            ]
            add_constraint(
                (
                    (y_index[(split, field, category)], 1.0)
                    for category in categories
                ),
                lower=target,
            )

    objective = np.zeros(variable_count, dtype=np.float64)
    if x_count:
        # All split cardinalities are fixed.  This bounded perturbation only
        # makes ties stable and can never outweigh one additional y presence.
        objective[:x_count] = (
            np.arange(1, x_count + 1, dtype=np.float64)
            / float(x_count + 1)
            * 1.0e-4
        )
    for variable in y_index.values():
        objective[variable] = -1.0
    constraint_matrix = coo_matrix(
        (matrix_values, (matrix_rows, matrix_columns)),
        shape=(len(lower_bounds), variable_count),
        dtype=np.float64,
    ).tocsr()
    result = milp(
        c=objective,
        integrality=np.ones(variable_count, dtype=np.uint8),
        bounds=Bounds(
            np.zeros(variable_count, dtype=np.float64),
            np.ones(variable_count, dtype=np.float64),
        ),
        constraints=LinearConstraint(
            constraint_matrix,
            np.asarray(lower_bounds, dtype=np.float64),
            np.asarray(upper_bounds, dtype=np.float64),
        ),
        options={"presolve": True, "mip_rel_gap": 0.0},
    )
    diagnostics = {
        "method": "scipy_milp_highs_exact_split_coverage_v1",
        "solver_status_code": int(result.status),
        "solver_message": str(result.message),
        "proof_complete": int(result.status) in {0, 2},
        "binary_variable_count": variable_count,
        "selection_variable_count": x_count,
        "presence_variable_count": len(y_records),
        "constraint_count": len(lower_bounds),
        "required_global_atoms": [list(atom) for atom in required_global_atoms],
        "objective_value": (
            None
            if getattr(result, "fun", None) is None
            else float(result.fun)
        ),
        "mip_node_count": (
            None
            if getattr(result, "mip_node_count", None) is None
            else int(result.mip_node_count)
        ),
        "mip_gap": (
            None
            if getattr(result, "mip_gap", None) is None
            else float(result.mip_gap)
        ),
    }
    if int(result.status) == 2:
        return None, diagnostics
    if not result.success or result.x is None or int(result.status) != 0:
        raise RuntimeError(
            "exact pilot coverage MILP did not reach an optimal feasibility "
            f"decision: status={result.status}, message={result.message}"
        )

    selected: dict[str, list[Candidate]] = {split: [] for split in SPLITS}
    assignments: list[dict[str, Any]] = []
    for index, value in enumerate(result.x[:x_count]):
        if float(value) <= 0.5:
            continue
        design_id, option_index, split, option = x_records[index]
        selected[split].extend(option)
        assignments.append({
            "design_id": design_id,
            "option_index": option_index,
            "split": split,
            "transition_ids": [item.transition_id for item in option],
        })
    violations = _coverage_violations(selected, coverage_policy)
    if violations:
        raise RuntimeError(
            "exact pilot coverage MILP returned an invalid witness: "
            + ", ".join(violations)
        )
    diagnostics["selected_design_count"] = len(assignments)
    diagnostics["assignments"] = assignments
    return selected, diagnostics


def _search_selection(
    options_by_design: Mapping[str, Sequence[tuple[Candidate, ...]]],
    *,
    split_design_counts: Mapping[str, int],
    coverage_policy: Mapping[str, Any],
    seed: int,
    trials: int = 4096,
) -> tuple[dict[str, list[Candidate]] | None, dict[str, Any]]:
    required_designs = sum(split_design_counts.values())
    design_ids = sorted(options_by_design)
    if len(design_ids) < required_designs:
        return None, {
            "reason": "insufficient_complete_designs",
            "available_complete_designs": len(design_ids),
            "required_designs": required_designs,
        }
    rng = random.Random(int(seed))
    split_slots = [
        split
        for split in SPLITS
        for _ in range(int(split_design_counts[split]))
    ]
    exact, exact_diagnostics = _exact_coverage_selection(
        options_by_design,
        split_design_counts=split_design_counts,
        coverage_policy=coverage_policy,
    )
    if exact is None:
        return None, {
            "reason": "exact_split_coverage_infeasible",
            "search_trials": 0,
            "global_coverage_seeded": False,
            "global_coverage_seed": exact_diagnostics,
            "exact_feasibility": exact_diagnostics,
            "best_balance_score": None,
            "best_unsatisfied_coverage": [
                "complete split coverage MILP proved the contract infeasible"
            ],
        }

    # Feasibility is supplied by the exact witness.  Seeded random trials may
    # improve balance, but a missed random draw can never turn a feasible
    # contract into a false failure.
    best_valid: dict[str, list[Candidate]] | None = exact
    best_valid_score = _balance_score(exact, coverage_policy)
    best_invalid_violations: list[str] | None = None
    best_invalid_score = float("inf")

    for _ in range(max(1, int(trials))):
        chosen_options: list[tuple[str, tuple[Candidate, ...]]] = []
        for design_id in rng.sample(design_ids, required_designs):
            chosen_options.append(
                (design_id, rng.choice(list(options_by_design[design_id])))
            )
        rng.shuffle(chosen_options)
        slots = list(split_slots)
        rng.shuffle(slots)
        selected: dict[str, list[Candidate]] = {split: [] for split in SPLITS}
        for (_design_id, option), split in zip(chosen_options, slots):
            selected[split].extend(option)
        violations = _coverage_violations(selected, coverage_policy)
        score = _balance_score(selected, coverage_policy)
        if not violations and score < best_valid_score:
            best_valid = selected
            best_valid_score = score
        invalid_rank = len(violations) * 1_000_000.0 + score
        if invalid_rank < best_invalid_score:
            best_invalid_score = invalid_rank
            best_invalid_violations = violations

    diagnostics = {
        "search_trials": max(1, int(trials)),
        "global_coverage_seeded": True,
        "global_coverage_seed": exact_diagnostics,
        "exact_feasibility": exact_diagnostics,
        "random_trials_are_feasibility_authoritative": False,
        "best_balance_score": (
            best_valid_score if best_valid is not None else None
        ),
        "best_unsatisfied_coverage": best_invalid_violations or [],
    }
    return best_valid, diagnostics


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def _base_summary(
    *,
    manifest: Path,
    output_dir: Path,
    split_design_counts: Mapping[str, int],
    transitions_per_design: int,
    scan_limit: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": "building",
        "action_contract_schema": ACTION_CONTRACT_SCHEMA,
        "source_manifest": manifest.resolve().as_posix(),
        "output_dir": output_dir.resolve().as_posix(),
        "seed": int(seed),
        "scan_limit": int(scan_limit),
        "split_design_counts": dict(split_design_counts),
        "transitions_per_design": int(transitions_per_design),
        "design_option_mode": (
            "singleton" if int(transitions_per_design) == 1 else "combination"
        ),
        "design_ids_disjoint_between_splits": True,
    }


def select_pilot_samples(
    *,
    manifest: Path,
    vocab: Path,
    config: Path,
    fusion_root: Path,
    output_dir: Path,
    train_designs: int = 24,
    val_designs: int = 8,
    test_designs: int = 8,
    transitions_per_design: int = 1,
    max_per_design: int | None = None,
    scan_limit: int = 200000,
    seed: int = 20260804,
) -> dict[str, Any]:
    split_design_counts = {
        "train": int(train_designs),
        "val": int(val_designs),
        "test": int(test_designs),
    }
    if any(value <= 0 for value in split_design_counts.values()):
        raise ValueError("train/val/test design counts must all be positive")
    if max_per_design is not None:
        if int(transitions_per_design) != 1 and int(max_per_design) != int(
            transitions_per_design
        ):
            raise ValueError(
                "max_per_design alias conflicts with transitions_per_design"
            )
        transitions_per_design = int(max_per_design)
    transitions_per_design = int(transitions_per_design)
    if transitions_per_design not in {1, 2}:
        raise ValueError("transitions_per_design must be one or two")
    if int(scan_limit) <= 0:
        raise ValueError("scan_limit must be positive")
    manifest = manifest.resolve()
    fusion_root = fusion_root.resolve()
    output_dir = output_dir.resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not fusion_root.is_dir():
        raise FileNotFoundError(fusion_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "selection_summary.json"
    output_paths = {split: output_dir / f"raw_{split}.jsonl" for split in SPLITS}
    occupied = [path for path in (*output_paths.values(), summary_path) if path.exists()]
    if occupied:
        raise FileExistsError(
            "pilot selection refuses to overwrite committed outputs: "
            + ", ".join(path.as_posix() for path in occupied)
        )
    summary = _base_summary(
        manifest=manifest,
        output_dir=output_dir,
        split_design_counts=split_design_counts,
        transitions_per_design=transitions_per_design,
        scan_limit=scan_limit,
        seed=seed,
    )
    context = _build_validation_context(config_path=config, vocab_path=vocab)
    summary.update({
        "fusion_profile_coordinate_contract": (
            FUSION_PROFILE_COORDINATE_CONTRACT
        ),
        "fusion_profile_coordinate_contract_sha256": (
            FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
        ),
        "ordered_magnitude_fsq": context.distance_fsq.to_dict(),
        "ordered_magnitude_fsq_sha256": context.distance_fsq.contract_sha256,
        "parameter_execution_contract": context.parameter_execution_contract.to_dict(),
        "parameter_execution_contract_sha256": (
            context.parameter_execution_contract.contract_sha256
        ),
        "profile_representation_contract": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        ),
        "profile_representation_sha256": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
        ),
        "allowed_profile_curve_types": sorted(context.allowed_profile_curves),
        "profile_curve_replacement": context.curve_replacement.to_dict(),
        "pilot_profile_scope": context.profile_scope.to_dict(),
        "pilot_coverage_config": context.coverage.to_dict(),
        "profile_curriculum": {
            **context.profile_scope.to_dict(),
            "curve_types_after_formal_replacement": sorted(
                context.allowed_profile_curves
            ),
            "capacity_enforced": True,
        },
    })

    candidates_by_design: dict[str, list[Candidate]] = defaultdict(list)
    reasons: Counter[str] = Counter()
    rejection_examples: dict[str, list[dict[str, str]]] = {}
    seen_transitions: set[str] = set()
    scanned_rows = 0
    design_cache: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="cad_vla_pilot_select_") as temporary:
        candidate_manifest = Path(temporary) / "candidate.jsonl"
        for row_index, row in enumerate(iter_jsonl(manifest)):
            if row_index >= scan_limit:
                break
            scanned_rows += 1
            try:
                candidate = _strict_candidate_from_row(
                    row,
                    row_index=row_index,
                    context=context,
                    fusion_root=fusion_root,
                    candidate_manifest=candidate_manifest,
                    design_cache=design_cache,
                )
                if candidate.transition_id in seen_transitions:
                    raise CandidateRejected("duplicate_transition_id")
            except CandidateRejected as exc:
                reasons[exc.reason] += 1
                examples = rejection_examples.setdefault(exc.reason, [])
                if len(examples) < 3:
                    examples.append({
                        "transition_id": str(
                            row.get("transition_id")
                            or row.get("sample_id")
                            or row_index
                        ),
                        "detail": (exc.detail or "")[:500],
                    })
                continue
            except Exception as exc:
                reason = f"strict_internal_{type(exc).__name__}"
                reasons[reason] += 1
                examples = rejection_examples.setdefault(reason, [])
                if len(examples) < 3:
                    examples.append({
                        "transition_id": str(
                            row.get("transition_id")
                            or row.get("sample_id")
                            or row_index
                        ),
                        "detail": str(exc)[:500],
                    })
                summary.update({
                    "status": "FAIL",
                    "rows_scanned": scanned_rows,
                    "strict_candidates_before_internal_failure": sum(
                        len(values) for values in candidates_by_design.values()
                    ),
                    "rejected_reasons": dict(sorted(reasons.items())),
                    "rejection_examples": dict(sorted(rejection_examples.items())),
                    "failure": {
                        "code": "strict_internal_exception",
                        "row_index": row_index,
                        "transition_id": str(
                            row.get("transition_id")
                            or row.get("sample_id")
                            or row_index
                        ),
                        "exception_type": type(exc).__name__,
                        "detail": str(exc)[:2000],
                    },
                })
                _atomic_json(summary_path, summary)
                raise SelectionFailure(
                    "unexpected strict candidate exception; selection aborted "
                    f"at row {row_index}: {type(exc).__name__}: {exc}",
                    summary_path=summary_path,
                ) from exc
            seen_transitions.add(candidate.transition_id)
            candidates_by_design[candidate.design_id].append(candidate)

    raw_candidates = [
        candidate for values in candidates_by_design.values() for candidate in values
    ]
    raw_candidate_design_count = len(candidates_by_design)
    complete_raw_candidates = {
        design_id: values
        for design_id, values in candidates_by_design.items()
        if len(values) >= transitions_per_design
    }
    selectable_raw_candidates = [
        candidate
        for values in complete_raw_candidates.values()
        for candidate in values
    ]
    all_candidates, empirical_fsq = _empirical_fsq_rebucket(
        selectable_raw_candidates
    )
    candidates_by_design = defaultdict(list)
    for candidate in all_candidates:
        candidates_by_design[candidate.design_id].append(candidate)
    complete_candidates = {
        design_id: values
        for design_id, values in candidates_by_design.items()
        if len(values) >= transitions_per_design
    }
    split_transition_counts = {
        split: split_design_counts[split] * transitions_per_design
        for split in SPLITS
    }
    coverage_policy = _build_coverage_policy(
        all_candidates,
        split_transition_counts=split_transition_counts,
        config=context.coverage,
    )
    summary.update({
        "rows_scanned": scanned_rows,
        "strict_candidates": len(raw_candidates),
        "candidate_designs": raw_candidate_design_count,
        "selectable_candidates_after_design_multiplicity": len(all_candidates),
        "complete_candidate_designs": len(complete_candidates),
        "rejected_reasons": dict(sorted(reasons.items())),
        "rejection_examples": dict(sorted(rejection_examples.items())),
        "available_distribution": _distribution(all_candidates),
        "availability_population": (
            "strict_candidates_from_designs_meeting_transition_multiplicity"
        ),
        "empirical_fsq_quartiles": empirical_fsq,
        "coverage_policy": coverage_policy,
    })

    required_designs = sum(split_design_counts.values())
    if len(complete_candidates) < required_designs:
        summary.update({
            "status": "FAIL",
            "failure": {
                "code": "insufficient_complete_designs",
                "required": required_designs,
                "available": len(complete_candidates),
                "transitions_per_design": transitions_per_design,
            },
        })
        _atomic_json(summary_path, summary)
        raise SelectionFailure(
            f"strict pilot needs {required_designs} designs with "
            f"{transitions_per_design} transition(s); "
            f"found {len(complete_candidates)} in {scanned_rows} rows",
            summary_path=summary_path,
        )

    options_by_design = {
        design_id: _design_options(
            values,
            transitions_per_design=transitions_per_design,
            seed=seed,
        )
        for design_id, values in complete_candidates.items()
    }
    selected, search = _search_selection(
        options_by_design,
        split_design_counts=split_design_counts,
        coverage_policy=coverage_policy,
        seed=seed,
    )
    summary["selection_search"] = search
    if selected is None:
        summary.update({
            "status": "FAIL",
            "failure": {
                "code": "coverage_unsatisfied",
                "violations": search.get("best_unsatisfied_coverage") or [],
            },
        })
        _atomic_json(summary_path, summary)
        raise SelectionFailure(
            "strict candidate pool cannot satisfy the published pilot coverage policy",
            summary_path=summary_path,
        )

    for split in SPLITS:
        selected[split].sort(key=lambda candidate: candidate.row_index)
    violations = _coverage_violations(selected, coverage_policy)
    if violations:
        raise AssertionError(f"selection search returned invalid coverage: {violations}")
    design_sets = {
        split: {candidate.design_id for candidate in selected[split]}
        for split in SPLITS
    }
    if any(
        design_sets[left] & design_sets[right]
        for left, right in itertools.combinations(SPLITS, 2)
    ):
        raise AssertionError("selection search leaked a design across splits")
    for split in SPLITS:
        design_counts = Counter(candidate.design_id for candidate in selected[split])
        if (
            len(design_counts) != split_design_counts[split]
            or set(design_counts.values()) != {transitions_per_design}
        ):
            raise AssertionError(
                f"{split} does not have exactly {transitions_per_design} "
                "row(s) per design"
            )

    for split in SPLITS:
        _atomic_jsonl(
            output_paths[split],
            [candidate.committed_row() for candidate in selected[split]],
        )
    summary.update({
        "status": "PASS",
        "failure": None,
        "balance_score": _balance_score(selected, coverage_policy),
        "coverage_violations": [],
        "splits": {
            split: {
                "manifest": output_paths[split].as_posix(),
                "design_count": len(design_sets[split]),
                "transition_count": len(selected[split]),
                "design_ids": sorted(design_sets[split]),
                "distribution": _distribution(selected[split]),
                "rows": [candidate.public_record() for candidate in selected[split]],
            }
            for split in SPLITS
        },
        "design_intersections": {
            f"{left}_{right}": sorted(design_sets[left] & design_sets[right])
            for left, right in itertools.combinations(SPLITS, 2)
        },
        "sample_drop_allowed": False,
        "contract_relaxation_used": False,
    })
    _atomic_json(summary_path, summary)
    return summary


def main() -> None:
    args = parse_args()
    try:
        summary = select_pilot_samples(
            manifest=args.manifest,
            vocab=args.vocab,
            config=args.config,
            fusion_root=args.fusion_root,
            output_dir=args.output_dir,
            train_designs=args.train_designs,
            val_designs=args.val_designs,
            test_designs=args.test_designs,
            transitions_per_design=args.transitions_per_design,
            scan_limit=args.scan_limit,
            seed=args.seed,
        )
    except SelectionFailure as exc:
        print(json.dumps({
            "status": "FAIL",
            "summary": exc.summary_path.as_posix(),
            "error": str(exc),
        }, ensure_ascii=False))
        raise
    print(json.dumps({
        "status": summary["status"],
        "summary": (args.output_dir.resolve() / "selection_summary.json").as_posix(),
        "splits": {
            split: {
                "designs": summary["splits"][split]["design_count"],
                "transitions": summary["splits"][split]["transition_count"],
            }
            for split in SPLITS
        },
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
