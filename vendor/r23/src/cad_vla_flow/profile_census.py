"""Audit the real Profile pilot input population without relaxing contracts.

The census follows the same eligibility, Profile preparation and dataset
adapter path as strict pilot selection.  It does not select, rewrite or drop
samples.  Instead it records exactly where every scanned row stopped, keeping
the original :class:`NurbsApproximationError` code/detail whenever one is
present in an exception chain.

The output is committed atomically.  A fatal run-level error also commits a
``status=FAIL`` report before the command exits non-zero, so a server scan never
fails without diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from cad_foundation.vla.io import iter_jsonl

from cad_vla_flow.build_profile_targets import (
    prepare_profile_specs_for_contract,
    profile_statistics,
    resolve_row_profile_specs,
)
from cad_vla_flow.fusion_profile_frame import (
    FUSION_PROFILE_COORDINATE_CONTRACT,
    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256,
    fusion_profiles_to_step_model_space,
)
from cad_vla_flow.dataset import FusionFlowMatchingDataset
from cad_vla_flow.nurbs_approximation import NurbsApproximationError
from cad_vla_flow.select_pilot_samples import (
    Candidate,
    CandidateRejected,
    ValidationContext,
    _build_validation_context,
    _candidate_from_prepared_item,
    _distribution,
    _empirical_fsq_rebucket,
    _fsq_bucket,
    _pointer_bucket,
    _profile_scope_reason,
)
from cad_vla_flow.select_sample import _eligible


SCHEMA = "cad_vla_flow.profile_population_census.v2"


class ProfileCensusFailure(RuntimeError):
    """A fatal census error whose diagnostic report was already committed."""

    def __init__(self, message: str, *, report_path: Path) -> None:
        self.report_path = report_path
        super().__init__(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="raw Fusion point-delta JSONL manifest")
    parser.add_argument("--vocab", type=Path, required=True,
                        help="Fusion point-delta vocabulary JSON")
    parser.add_argument("--config", type=Path, required=True,
                        help="Profile Flow YAML contract/configuration")
    parser.add_argument("--fusion-root", type=Path, required=True,
                        help="Fusion 360 r1.0.1 dataset root")
    parser.add_argument("--output", type=Path, required=True,
                        help="atomic JSON census report path")
    parser.add_argument(
        "--scan-limit", type=int, default=0,
        help="maximum rows to scan; 0 scans the complete manifest",
    )
    parser.add_argument(
        "--max-details-per-bucket", type=int, default=64,
        help="maximum distinct exact error details retained per code/type",
    )
    parser.add_argument(
        "--max-examples-per-bucket", type=int, default=5,
        help="maximum row examples retained per error code/type/reason",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="atomically replace an existing census report",
    )
    return parser.parse_args()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _exception_type(exc: BaseException) -> str:
    return f"{type(exc).__module__}.{type(exc).__qualname__}"


def _find_nurbs_error(exc: BaseException) -> NurbsApproximationError | None:
    """Return a wrapped NURBS error without losing its machine-readable code."""

    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, NurbsApproximationError):
            return current
        current = current.__cause__ or current.__context__
    return None


def _sample_context(
    row: Mapping[str, Any],
    row_index: int,
    *,
    detail: str | None = None,
    original_statistics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "row_index": int(row_index),
        "transition_id": str(
            row.get("transition_id") or row.get("sample_id") or row_index
        ),
        "design_id": str(row.get("design_id") or ""),
    }
    if detail is not None:
        value["detail"] = str(detail)
    if original_statistics is not None:
        value["original_profile_statistics"] = dict(original_statistics)
    return value


class _FailureBuckets:
    """Bounded exact-detail aggregation for audited row-level failures."""

    def __init__(self, *, max_details: int, max_examples: int) -> None:
        self.max_details = int(max_details)
        self.max_examples = int(max_examples)
        self.counts: Counter[str] = Counter()
        self.details: dict[str, Counter[str]] = defaultdict(Counter)
        self.examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def add(
        self,
        key: str,
        detail: str,
        example: Mapping[str, Any],
    ) -> None:
        bucket = str(key)
        normalized_detail = str(detail)
        self.counts[bucket] += 1
        self.details[bucket][normalized_detail] += 1
        if len(self.examples[bucket]) < self.max_examples:
            self.examples[bucket].append(dict(example))

    def to_dict(self) -> dict[str, Any]:
        by_bucket: dict[str, Any] = {}
        for key in sorted(self.counts):
            ranked_details = sorted(
                self.details[key].items(), key=lambda item: (-item[1], item[0])
            )
            retained = ranked_details[: self.max_details]
            by_bucket[key] = {
                "count": int(self.counts[key]),
                "distinct_detail_count": len(ranked_details),
                "details": [
                    {"detail": detail, "count": int(count)}
                    for detail, count in retained
                ],
                "details_truncated": max(0, len(ranked_details) - len(retained)),
                "examples": list(self.examples[key]),
            }
        return {
            "total": int(sum(self.counts.values())),
            "by_bucket": by_bucket,
        }


def _record_example(
    examples: dict[str, list[dict[str, Any]]],
    key: str,
    example: Mapping[str, Any],
    *,
    limit: int,
) -> None:
    if len(examples[key]) < limit:
        examples[key].append(dict(example))


def _update_profile_distribution(
    aggregate: dict[str, Any], statistics: Mapping[str, Any]
) -> None:
    aggregate["rows"] += 1
    for curve_type, count in (statistics.get("curve_types") or {}).items():
        aggregate["curve_types"][str(curve_type)] += int(count)
    for key in (
        "profile_count",
        "loop_count",
        "outer_loop_count",
        "inner_loop_count",
        "curve_count",
    ):
        count = int(statistics.get(key, 0))
        aggregate[f"{key}_histogram"][str(count)] += 1
        aggregate["maxima"][key] = max(aggregate["maxima"][key], count)


def _new_profile_distribution() -> dict[str, Any]:
    return {
        "rows": 0,
        "curve_types": Counter(),
        "profile_count_histogram": Counter(),
        "loop_count_histogram": Counter(),
        "outer_loop_count_histogram": Counter(),
        "inner_loop_count_histogram": Counter(),
        "curve_count_histogram": Counter(),
        "maxima": {
            "profile_count": 0,
            "loop_count": 0,
            "outer_loop_count": 0,
            "inner_loop_count": 0,
            "curve_count": 0,
        },
    }


def _finalize_profile_distribution(value: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "rows": int(value["rows"]),
        "maxima": {key: int(count) for key, count in value["maxima"].items()},
    }
    for key in (
        "curve_types",
        "profile_count_histogram",
        "loop_count_histogram",
        "outer_loop_count_histogram",
        "inner_loop_count_histogram",
        "curve_count_histogram",
    ):
        result[key] = {
            str(category): int(count)
            for category, count in sorted(value[key].items())
        }
    return result


def _design_multiplicity(values: Mapping[str, int]) -> dict[str, Any]:
    multiplicity = Counter(int(count) for count in values.values())
    return {
        "design_count": len(values),
        "transition_count": int(sum(values.values())),
        "transitions_per_design_histogram": {
            str(count): int(designs) for count, designs in sorted(multiplicity.items())
        },
        "designs_with_at_least_2_transitions": sum(
            1 for count in values.values() if count >= 2
        ),
        "designs_with_at_least_3_transitions": sum(
            1 for count in values.values() if count >= 3
        ),
        "maximum_transitions_per_design": max(values.values(), default=0),
    }


def _increment_design(counter: Counter[str], row: Mapping[str, Any]) -> None:
    design_id = str(row.get("design_id") or "")
    if design_id:
        counter[design_id] += 1


def _scalar_item(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _scan_census(
    *,
    manifest: Path,
    fusion_root: Path,
    context: ValidationContext,
    scan_limit: int,
    max_details: int,
    max_examples: int,
) -> dict[str, Any]:
    eligibility_reasons: Counter[str] = Counter()
    eligibility_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    eligibility_exceptions = _FailureBuckets(
        max_details=max_details, max_examples=max_examples
    )
    nurbs_failures = _FailureBuckets(
        max_details=max_details, max_examples=max_examples
    )
    profile_other_failures = _FailureBuckets(
        max_details=max_details, max_examples=max_examples
    )
    adapter_failures = _FailureBuckets(
        max_details=max_details, max_examples=max_examples
    )
    strict_candidate_failures = _FailureBuckets(
        max_details=max_details, max_examples=max_examples
    )

    scope_counts: Counter[str] = Counter()
    scope_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    original_distribution = _new_profile_distribution()
    converted_distribution = _new_profile_distribution()
    replacement_counts: Counter[str] = Counter()
    design_stages: dict[str, Counter[str]] = {
        key: Counter()
        for key in (
            "manifest",
            "eligible",
            "profile_resolved",
            "profile_prepared",
            "pilot_scope_in",
            "adapter_loaded",
            "adapter_contract_success",
            "strict_candidate",
        )
    }
    pointer_buckets: Counter[str] = Counter()
    pointer_targets: Counter[str] = Counter()
    pointer_stable_ids: Counter[str] = Counter()
    distance_codes: Counter[str] = Counter()
    distance_quartiles: Counter[str] = Counter()
    distance_signs: Counter[str] = Counter()
    operations: Counter[str] = Counter()
    seen_transition_ids: Counter[str] = Counter()
    strict_seen_transitions: set[str] = set()
    missing_transition_ids = 0
    rows_scanned = 0
    eligible_rows = 0
    profile_resolved_rows = 0
    profile_prepared_rows = 0
    pilot_scope_rows = 0
    adapter_loaded_rows = 0
    adapter_contract_rows = 0
    strict_candidates: list[Candidate] = []

    design_cache: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="cad_vla_profile_census_") as temporary:
        candidate_manifest = Path(temporary) / "candidate.jsonl"
        for row_index, row in enumerate(iter_jsonl(manifest)):
            if scan_limit > 0 and row_index >= scan_limit:
                break
            rows_scanned += 1
            _increment_design(design_stages["manifest"], row)
            transition_id = str(
                row.get("transition_id") or row.get("sample_id") or ""
            )
            if transition_id:
                seen_transition_ids[transition_id] += 1
            else:
                missing_transition_ids += 1

            try:
                eligible, reason = _eligible(row)
            except Exception as exc:
                key = _exception_type(exc)
                example = _sample_context(row, row_index, detail=str(exc))
                eligibility_exceptions.add(key, str(exc), example)
                continue
            if not eligible:
                reason = str(reason)
                eligibility_reasons[reason] += 1
                _record_example(
                    eligibility_examples,
                    reason,
                    _sample_context(row, row_index),
                    limit=max_examples,
                )
                continue

            eligible_rows += 1
            _increment_design(design_stages["eligible"], row)
            original_statistics: dict[str, Any] | None = None
            try:
                native_specs = resolve_row_profile_specs(
                    row, fusion_root, design_cache=design_cache
                )
                profiles_mm = fusion_profiles_to_step_model_space(native_specs)
                original_statistics = profile_statistics(profiles_mm)
                profile_resolved_rows += 1
                _increment_design(design_stages["profile_resolved"], row)
                _update_profile_distribution(
                    original_distribution, original_statistics
                )
                (
                    converted_specs,
                    _prepared_original_statistics,
                    converted_statistics,
                    replacement_report,
                ) = prepare_profile_specs_for_contract(
                    profiles_mm,
                    allowed_curve_types=context.allowed_profile_curves,
                    replacement=context.curve_replacement,
                    max_curves_per_loop=context.max_curves_per_loop,
                    transition_id=(transition_id or str(row_index)),
                )
            except Exception as exc:
                example = _sample_context(
                    row,
                    row_index,
                    detail=str(exc),
                    original_statistics=original_statistics,
                )
                nurbs_error = _find_nurbs_error(exc)
                if nurbs_error is not None:
                    nurbs_failures.add(
                        nurbs_error.code, nurbs_error.detail, example
                    )
                else:
                    profile_other_failures.add(
                        _exception_type(exc), str(exc), example
                    )
                continue

            profile_prepared_rows += 1
            _increment_design(design_stages["profile_prepared"], row)
            _update_profile_distribution(
                converted_distribution, converted_statistics
            )
            replacement_counts["rows"] += 1
            replacement_counts["source_nurbs"] += int(
                replacement_report.get("source_nurbs_count", 0)
            )
            replacement_counts["replacements"] += int(
                replacement_report.get("replacement_count", 0)
            )
            replacement_counts["fallbacks"] += int(
                replacement_report.get("fallback_count", 0)
            )
            replacement_counts["budget_relaxed"] += int(
                replacement_report.get("budget_relaxed_count", 0)
            )

            scope = _profile_scope_reason(
                converted_statistics,
                scope=context.profile_scope,
                allowed_curve_types=context.allowed_profile_curves,
            ) or "in_scope"
            scope_counts[scope] += 1
            _record_example(
                scope_examples,
                scope,
                _sample_context(
                    row,
                    row_index,
                    original_statistics=original_statistics,
                ),
                limit=max_examples,
            )
            if scope == "in_scope":
                pilot_scope_rows += 1
                _increment_design(design_stages["pilot_scope_in"], row)
            else:
                # Match strict selector ordering exactly: a row outside the
                # declared Tier-0 scope is reported, but never enters the
                # dataset adapter or its downstream distributions.
                continue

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
                    parameter_execution_contract=(
                        context.parameter_execution_contract
                    ),
                    max_pointer_match_score=context.max_pointer_match_score,
                    min_pointer_match_margin=context.min_pointer_match_margin,
                )[0]
                adapter_loaded_rows += 1
                _increment_design(design_stages["adapter_loaded"], row)

                distance_code = int(_scalar_item(item["distance_code_target"]))
                distance_codes[str(distance_code)] += 1
                distance_quartiles[
                    _fsq_bucket(distance_code, context.distance_fsq.bin_count)
                ] += 1
                signed_distance = float(_scalar_item(item["signed_distance_mm"]))
                if not math.isfinite(signed_distance):
                    raise ValueError("adapter signed_distance_mm is non-finite")
                distance_signs[
                    "positive" if signed_distance > 0.0
                    else "negative" if signed_distance < 0.0
                    else "zero"
                ] += 1

                pointer_target = int(_scalar_item(item["pointer_target"]))
                entities = item["entities"]
                if not 0 <= pointer_target < len(entities):
                    raise IndexError(
                        f"pointer_target={pointer_target}, entities={len(entities)}"
                    )
                pointer_targets[str(pointer_target)] += 1
                pointer_bucket, stable_id = _pointer_bucket(
                    entities[pointer_target]
                )
                pointer_buckets[pointer_bucket] += 1
                pointer_stable_ids[stable_id] += 1
                operation = str(
                    (row.get("macro_action") or {}).get("operation") or ""
                )
                operations[operation] += 1
            except Exception as exc:
                adapter_failures.add(
                    _exception_type(exc),
                    str(exc),
                    _sample_context(row, row_index, detail=str(exc)),
                )
                continue

            adapter_contract_rows += 1
            _increment_design(design_stages["adapter_contract_success"], row)
            try:
                candidate = _candidate_from_prepared_item(
                    row,
                    row_index=row_index,
                    context=context,
                    converted_specs=converted_specs,
                    original_statistics=original_statistics or {},
                    statistics=converted_statistics,
                    replacement_report=replacement_report,
                    item=item,
                )
            except CandidateRejected as exc:
                strict_candidate_failures.add(
                    exc.reason,
                    exc.detail or str(exc),
                    _sample_context(row, row_index, detail=exc.detail or str(exc)),
                )
                continue
            except Exception as exc:
                strict_candidate_failures.add(
                    "strict_internal_" + _exception_type(exc),
                    str(exc),
                    _sample_context(row, row_index, detail=str(exc)),
                )
                continue
            if candidate.transition_id in strict_seen_transitions:
                strict_candidate_failures.add(
                    "duplicate_transition_id",
                    candidate.transition_id,
                    _sample_context(
                        row, row_index, detail=candidate.transition_id
                    ),
                )
                continue
            strict_seen_transitions.add(candidate.transition_id)
            strict_candidates.append(candidate)
            _increment_design(design_stages["strict_candidate"], row)

    duplicate_ids = {
        transition_id: int(count)
        for transition_id, count in sorted(seen_transition_ids.items())
        if count > 1
    }
    empirical_candidates, empirical_fsq = _empirical_fsq_rebucket(
        strict_candidates
    )
    return {
        "rows_scanned": rows_scanned,
        "transition_identity": {
            "missing_transition_ids": missing_transition_ids,
            "duplicate_transition_ids": duplicate_ids,
            "duplicate_transition_id_count": len(duplicate_ids),
        },
        "eligibility": {
            "attempted": rows_scanned,
            "eligible": eligible_rows,
            "rejected": int(sum(eligibility_reasons.values())),
            "reasons": {
                key: int(value) for key, value in sorted(eligibility_reasons.items())
            },
            "examples": {
                key: value for key, value in sorted(eligibility_examples.items())
            },
            "exceptions": eligibility_exceptions.to_dict(),
        },
        "profile_preparation": {
            "attempted": eligible_rows,
            "profile_resolved": profile_resolved_rows,
            "prepared": profile_prepared_rows,
            "nurbs_errors": nurbs_failures.to_dict(),
            "other_errors": profile_other_failures.to_dict(),
            "replacement_totals": {
                key: int(value) for key, value in sorted(replacement_counts.items())
            },
        },
        "profile_distributions": {
            "original_resolved": _finalize_profile_distribution(
                original_distribution
            ),
            "converted_prepared": _finalize_profile_distribution(
                converted_distribution
            ),
        },
        "pilot_scope": {
            "attempted": profile_prepared_rows,
            "counts": {
                key: int(value) for key, value in sorted(scope_counts.items())
            },
            "examples": {
                key: value for key, value in sorted(scope_examples.items())
            },
            "note": (
                "scope is a strict gate; only in_scope rows reach the unchanged "
                "dataset adapter contract"
            ),
        },
        "adapter": {
            "attempted": pilot_scope_rows,
            "loaded": adapter_loaded_rows,
            "contract_success": adapter_contract_rows,
            "failures": adapter_failures.to_dict(),
            "distributions": {
                "operation": {
                    key: int(value) for key, value in sorted(operations.items())
                },
                "pointer_bucket": {
                    key: int(value) for key, value in sorted(pointer_buckets.items())
                },
                "pointer_target_code": {
                    key: int(value)
                    for key, value in sorted(
                        pointer_targets.items(), key=lambda item: int(item[0])
                    )
                },
                "pointer_stable_id": {
                    key: int(value)
                    for key, value in sorted(pointer_stable_ids.items())
                },
                "distance_code": {
                    key: int(value)
                    for key, value in sorted(
                        distance_codes.items(), key=lambda item: int(item[0])
                    )
                },
                "distance_fixed_codebook_quartile": {
                    key: int(value)
                    for key, value in sorted(distance_quartiles.items())
                },
                "signed_distance_sign": {
                    key: int(value) for key, value in sorted(distance_signs.items())
                },
            },
            "distance_bucket_contract": {
                "method": "fixed_full_codebook_quartiles_v1",
                "bin_count": int(context.distance_fsq.bin_count),
                "semantics": (
                    "diagnostic only; selector reports separately named "
                    "candidate-frequency empirical buckets"
                ),
            },
        },
        "strict_candidates": {
            "attempted": adapter_contract_rows,
            "accepted": len(empirical_candidates),
            "failures": strict_candidate_failures.to_dict(),
            "distribution": _distribution(empirical_candidates),
            "empirical_fsq_buckets": empirical_fsq,
            "includes": [
                "pointer_score_and_margin",
                "support_plane_reframe",
                "profile_schema_validation",
                "strict_profile_compiler",
                "canonical_tick_payload_sha256",
                "orientation_corrected_distance_sign",
            ],
        },
        "design_multiplicity": {
            stage: _design_multiplicity(counts)
            for stage, counts in design_stages.items()
        },
        "contract_relaxation_used": False,
        "sample_drop_used": False,
    }


def run_profile_census(
    *,
    manifest: Path,
    vocab: Path,
    config: Path,
    fusion_root: Path,
    output: Path,
    scan_limit: int = 0,
    max_details_per_bucket: int = 64,
    max_examples_per_bucket: int = 5,
    overwrite: bool = False,
) -> dict[str, Any]:
    if int(scan_limit) < 0:
        raise ValueError("scan_limit must be non-negative")
    if int(max_details_per_bucket) <= 0:
        raise ValueError("max_details_per_bucket must be positive")
    if int(max_examples_per_bucket) <= 0:
        raise ValueError("max_examples_per_bucket must be positive")
    manifest = manifest.resolve()
    vocab = vocab.resolve()
    config = config.resolve()
    fusion_root = fusion_root.resolve()
    output = output.resolve()
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"census output already exists; pass --overwrite to replace it: {output}"
        )

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "building",
        "source_manifest": manifest.as_posix(),
        "vocabulary": vocab.as_posix(),
        "config": config.as_posix(),
        "fusion_root": fusion_root.as_posix(),
        "output": output.as_posix(),
        "scan_limit": int(scan_limit),
        "error_retention": {
            "max_exact_details_per_bucket": int(max_details_per_bucket),
            "max_examples_per_bucket": int(max_examples_per_bucket),
        },
    }
    try:
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        if not vocab.is_file():
            raise FileNotFoundError(vocab)
        if not config.is_file():
            raise FileNotFoundError(config)
        if not fusion_root.is_dir():
            raise FileNotFoundError(fusion_root)
        context = _build_validation_context(
            config_path=config, vocab_path=vocab
        )
        report["contracts"] = {
            "fusion_profile_coordinate_contract": (
                FUSION_PROFILE_COORDINATE_CONTRACT
            ),
            "fusion_profile_coordinate_contract_sha256": (
                FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
            ),
            "allowed_profile_curve_types": sorted(
                context.allowed_profile_curves
            ),
            "profile_curve_replacement": context.curve_replacement.to_dict(),
            "ordered_magnitude_fsq": context.distance_fsq.to_dict(),
            "ordered_magnitude_fsq_sha256": (
                context.distance_fsq.contract_sha256
            ),
            "parameter_execution_contract": (
                context.parameter_execution_contract.to_dict()
            ),
            "parameter_execution_contract_sha256": (
                context.parameter_execution_contract.contract_sha256
            ),
            "max_curves_per_loop": context.max_curves_per_loop,
            "pilot_profile_scope": context.profile_scope.to_dict(),
            "max_pointer_match_score": context.max_pointer_match_score,
            "min_pointer_match_margin": context.min_pointer_match_margin,
        }
        report.update(_scan_census(
            manifest=manifest,
            fusion_root=fusion_root,
            context=context,
            scan_limit=int(scan_limit),
            max_details=int(max_details_per_bucket),
            max_examples=int(max_examples_per_bucket),
        ))
        report["status"] = "PASS"
        report["failure"] = None
    except Exception as exc:
        report["status"] = "FAIL"
        report["failure"] = {
            "exception_type": _exception_type(exc),
            "detail": str(exc),
        }
        _atomic_json(output, report)
        raise ProfileCensusFailure(
            f"Profile census failed: {type(exc).__name__}: {exc}",
            report_path=output,
        ) from exc

    _atomic_json(output, report)
    return report


def main() -> None:
    args = parse_args()
    try:
        report = run_profile_census(
            manifest=args.manifest,
            vocab=args.vocab,
            config=args.config,
            fusion_root=args.fusion_root,
            output=args.output,
            scan_limit=args.scan_limit,
            max_details_per_bucket=args.max_details_per_bucket,
            max_examples_per_bucket=args.max_examples_per_bucket,
            overwrite=args.overwrite,
        )
    except ProfileCensusFailure as exc:
        print(json.dumps({
            "status": "FAIL",
            "report": exc.report_path.as_posix(),
            "error": str(exc),
        }, ensure_ascii=False))
        raise
    print(json.dumps({
        "status": report["status"],
        "report": args.output.resolve().as_posix(),
        "rows_scanned": report["rows_scanned"],
        "profile_prepared": report["profile_preparation"]["prepared"],
        "adapter_success": report["adapter"]["contract_success"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
