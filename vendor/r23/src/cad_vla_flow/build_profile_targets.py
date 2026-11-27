"""Build complete, executable Profile/Sketch supervision assets.

The point-delta manifest intentionally contains a compact, fixed-slot sketch
summary.  That summary is useful for legacy heads but is not a valid target for
the Profile Flow: complex sketches are silently truncated after 32 curves.
This command resolves the original ``sketch_refs``/``profile_refs`` against the
Fusion reconstruction JSON and writes a separate, unbounded JSON asset for
every transition.  By default this remains a lossless four-curve builder.  A
formal three-curve run may explicitly request the audited ``adaptive_polyline``
policy: complete NURBS curves are then converted to ordered Line3D segments,
the original payload is retained, and downstream code must regenerate the
next-state/Point-Delta supervision from the geometry actually executed.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable

from cad_foundation.training.train_cad_vla import load_config

from cad_vla_flow.curve_contract import (
    ALL_PROFILE_CURVE_TYPES,
    ProfileCurveReplacementConfig,
    configured_curve_replacement,
    configured_profile_curve_types,
    enforce_replacement_quality,
    normalize_profile_curve_types,
)
from cad_vla_flow.cad_quantization import (
    CAD_LENGTH_QUANTIZATION_CONTRACT,
    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256,
    quantize_mm,
    ticks_to_mm,
)
from cad_vla_flow.nurbs_approximation import (
    convert_profile_specs_nurbs_to_lines,
)
from cad_vla_flow.fusion_profile_frame import (
    FUSION_CENTIMETER_TO_STEP_MILLIMETER,
    FUSION_PROFILE_COORDINATE_CONTRACT,
    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256,
    fusion_profiles_to_step_model_space,
)
from cad_vla_flow.profile_compiler import (
    ProfileCompilerConfig,
    StrictProfileCompiler,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
    ProfileSchema,
)


PROFILE_TARGET_SCHEMA = "cad_vla_flow.profile_target.v6"
PROFILE_MANIFEST_SCHEMA = "cad_vla_flow.profile_augmented_manifest.v6"
SUPPORTED_CURVES = ALL_PROFILE_CURVE_TYPES


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: manifest row must be an object")
            yield value


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return value


def resolve_profile_specs(
    design: dict[str, Any],
    cad_action: dict[str, Any],
) -> list[dict[str, Any]]:
    """Resolve every referenced Fusion profile without a fixed curve limit."""

    entities = design.get("entities") or {}
    requested_profiles = {str(value) for value in cad_action.get("profile_refs") or []}
    requested_sketches = [str(value) for value in cad_action.get("sketch_refs") or []]
    if not requested_sketches:
        raise ValueError("CAD action has no sketch_refs; full Profile GT cannot be resolved")
    resolved: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for sketch_id in dict.fromkeys(requested_sketches):
        sketch = entities.get(sketch_id)
        if not isinstance(sketch, dict) or sketch.get("type") != "Sketch":
            raise KeyError(f"Referenced sketch is missing or not a Sketch: {sketch_id}")
        profiles = sketch.get("profiles") or {}
        if not isinstance(profiles, dict):
            raise TypeError(f"Sketch {sketch_id} has a non-object profiles payload")
        for profile_id_raw, profile in profiles.items():
            profile_id = str(profile_id_raw)
            if requested_profiles and profile_id not in requested_profiles:
                continue
            key = (sketch_id, profile_id)
            if key in seen:
                continue
            if not isinstance(profile, dict):
                raise TypeError(f"Profile {profile_id} is not an object")
            loops = profile.get("loops") or []
            if not isinstance(loops, list) or not loops:
                raise ValueError(f"Profile {profile_id} contains no loops")
            resolved.append({
                "profile_id": profile_id,
                "sketch_id": sketch_id,
                "reference_plane": copy.deepcopy(sketch.get("reference_plane")),
                "transform": copy.deepcopy(sketch.get("transform")),
                "loops": copy.deepcopy(loops),
            })
            seen.add(key)
    missing = requested_profiles - {str(value["profile_id"]) for value in resolved}
    if missing:
        raise KeyError(f"Referenced profiles were not found: {sorted(missing)}")
    if not resolved:
        raise ValueError("No referenced profile could be resolved")
    return resolved


def profiles_to_step_units(
    profiles: list[dict[str, Any]],
    *,
    scale: float = FUSION_CENTIMETER_TO_STEP_MILLIMETER,
) -> list[dict[str, Any]]:
    """Compatibility spelling for the strict Fusion frame conversion.

    This function no longer performs a unit-only rewrite.  Raw Reconstruction
    Profiles are sketch-local, so omitting ``Sketch.transform`` is a coordinate
    contract violation rather than a supported legacy mode.
    """

    return fusion_profiles_to_step_model_space(profiles, scale=scale)


def action_to_step_units(cad_action: dict[str, Any]) -> dict[str, Any]:
    """Convert dimensional action parameters while preserving their sign."""

    converted = copy.deepcopy(cad_action)
    for extent_name, parameter_name in (
        ("extent_one", "distance"),
        ("extent_two", "distance"),
        ("start_extent", "offset"),
    ):
        extent = converted.get(extent_name)
        parameter = extent.get(parameter_name) if isinstance(extent, dict) else None
        if not isinstance(parameter, dict) or parameter.get("value") is None:
            continue
        numeric = float(parameter["value"])
        if not math.isfinite(numeric):
            raise ValueError(f"Non-finite CAD parameter: {extent_name}.{parameter_name}")
        parameter["value"] = numeric * FUSION_CENTIMETER_TO_STEP_MILLIMETER
        parameter["unit"] = "mm"
    return converted


def profile_statistics(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    curve_types: dict[str, int] = {}
    loop_count = 0
    outer_count = 0
    inner_count = 0
    control_point_count = 0
    maximum_control_points = 0
    maximum_knots = 0
    maximum_degree = 0
    maximum_loops_per_profile = 0
    maximum_curves_per_loop = 0
    for profile in profiles:
        profile_loops = profile.get("loops") or []
        maximum_loops_per_profile = max(
            maximum_loops_per_profile, len(profile_loops)
        )
        for loop in profile_loops:
            loop_count += 1
            if bool(loop.get("is_outer", False)):
                outer_count += 1
            else:
                inner_count += 1
            loop_curves = loop.get("profile_curves") or []
            maximum_curves_per_loop = max(
                maximum_curves_per_loop, len(loop_curves)
            )
            for curve in loop_curves:
                curve_type = str(curve.get("type"))
                if curve_type not in SUPPORTED_CURVES:
                    raise ValueError(f"Unsupported full-profile curve type: {curve_type}")
                curve_types[curve_type] = curve_types.get(curve_type, 0) + 1
                controls = curve.get("control_points") or curve.get("poles") or []
                knots = curve.get("knots") or []
                if curve_type == "NurbsCurve3D":
                    maximum_degree = max(maximum_degree, int(curve.get("degree", 0)))
                control_point_count += len(controls)
                maximum_control_points = max(maximum_control_points, len(controls))
                maximum_knots = max(maximum_knots, len(knots))
    curve_count = sum(curve_types.values())
    if curve_count <= 0:
        raise ValueError("Full Profile GT contains no curves")
    return {
        "profile_count": len(profiles),
        "loop_count": loop_count,
        "outer_loop_count": outer_count,
        "inner_loop_count": inner_count,
        "curve_count": curve_count,
        "curve_types": curve_types,
        "control_point_count": control_point_count,
        "maximum_control_points_per_curve": maximum_control_points,
        "maximum_knots_per_curve": maximum_knots,
        "maximum_nurbs_degree": maximum_degree,
        "maximum_loops_per_profile": maximum_loops_per_profile,
        "maximum_curves_per_loop": maximum_curves_per_loop,
    }


def _reconstruction_dir(fusion_root: Path) -> Path:
    direct = fusion_root / "reconstruction"
    if direct.is_dir():
        return direct
    if fusion_root.name == "reconstruction" and fusion_root.is_dir():
        return fusion_root
    raise FileNotFoundError(
        f"Fusion root must contain reconstruction/*.json: {fusion_root}"
    )


def _target_action(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    target = row.get("target_action") or {}
    cad_action = target.get("cad_action") or row.get("cad_action") or {}
    if not isinstance(target, dict) or not isinstance(cad_action, dict):
        raise TypeError("Manifest target_action/cad_action must be objects")
    return target, cad_action


def resolve_row_profile_specs(
    row: dict[str, Any],
    fusion_root: Path,
    *,
    design_cache: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Resolve the lossless Profile GT for one manifest row."""

    transition_id = str(row.get("transition_id") or row.get("sample_id") or "<row>")
    design_id = str(row.get("design_id") or "")
    if not design_id:
        raise ValueError(f"{transition_id}: design_id is missing")
    design_path = _reconstruction_dir(fusion_root.resolve()) / f"{design_id}.json"
    if not design_path.is_file():
        raise FileNotFoundError(f"{transition_id}: missing reconstruction {design_path}")
    cache_key = design_path.as_posix()
    design = design_cache.get(cache_key) if design_cache is not None else None
    if design is None:
        design = _load_json(design_path)
        if design_cache is not None:
            # Fusion manifests group nearby transitions by design.  A small
            # bounded cache avoids repeated large-JSON reads without retaining
            # every design encountered in a 20k-row scan.
            if len(design_cache) >= 16:
                design_cache.pop(next(iter(design_cache)))
            design_cache[cache_key] = design
    _, cad_action = _target_action(row)
    return resolve_profile_specs(design, cad_action)


def enforce_profile_curve_contract(
    statistics: dict[str, Any],
    allowed_curve_types: Iterable[object],
    *,
    transition_id: str,
) -> None:
    """Reject unsupported GT curves; never convert them to another primitive."""

    allowed = normalize_profile_curve_types(allowed_curve_types)
    observed = frozenset(str(value) for value in (statistics.get("curve_types") or {}))
    rejected = observed - allowed
    if rejected:
        raise ValueError(
            f"{transition_id}: Profile GT uses curves outside the executable contract: "
            f"{sorted(rejected)}; allowed={sorted(allowed)}; no fallback is permitted"
        )


def _no_replacement_report(
    statistics: dict[str, Any],
    *,
    policy: str,
) -> dict[str, Any]:
    """Build the canonical audit for a profile that was not transformed.

    ``policy`` records the active dataset policy, not an inferred operation.
    In particular, an ``adaptive_polyline`` run may legitimately observe a
    primitive-only profile and perform zero replacements.  Labelling that row
    as ``reject`` would make its per-row audit disagree with the configured
    contract even though no source geometry required conversion.
    """

    curve_count = int(statistics["curve_count"])
    return {
        "schema": "cad_vla_flow.nurbs_replacement_report.v1",
        "policy": str(policy),
        "replacement_count": 0,
        "source_curve_count": curve_count,
        "output_curve_count": curve_count,
        "source_nurbs_count": int(
            (statistics.get("curve_types") or {}).get("NurbsCurve3D", 0)
        ),
        "output_nurbs_count": int(
            (statistics.get("curve_types") or {}).get("NurbsCurve3D", 0)
        ),
        "max_error": None,
        "maximum_available_estimated_error": None,
        "error_estimate_complete": True,
        "fallback_count": 0,
        "budget_relaxed_count": 0,
        "curve_drop_count": 0,
        "curve_drop_allowed": False,
        "loops": [],
    }


def prepare_profile_specs_for_contract(
    profiles_mm: list[dict[str, Any]],
    *,
    allowed_curve_types: Iterable[object],
    replacement: ProfileCurveReplacementConfig | None,
    max_curves_per_loop: int | None,
    transition_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Apply the explicit data policy and prove that no source curve vanished."""

    allowed = normalize_profile_curve_types(allowed_curve_types)
    policy = replacement or ProfileCurveReplacementConfig()
    policy.validate()
    original_statistics = profile_statistics(profiles_mm)
    source_nurbs = int(
        (original_statistics.get("curve_types") or {}).get("NurbsCurve3D", 0)
    )

    if policy.enabled:
        if "NurbsCurve3D" in allowed:
            raise ValueError(
                f"{transition_id}: adaptive_polyline is inconsistent with an executable "
                "contract that already includes NurbsCurve3D"
            )
        if "Line3D" not in allowed:
            raise ValueError(
                f"{transition_id}: adaptive_polyline requires Line3D in the executable contract"
            )

    if policy.enabled and source_nurbs:
        if max_curves_per_loop is None or int(max_curves_per_loop) <= 0:
            raise ValueError(
                f"{transition_id}: adaptive_polyline requires positive max_curves_per_loop"
            )
        unsupported = (
            frozenset(original_statistics.get("curve_types") or {})
            - allowed
            - {"NurbsCurve3D"}
        )
        if unsupported:
            raise ValueError(
                f"{transition_id}: profile contains unsupported, non-replaceable curves: "
                f"{sorted(unsupported)}"
            )
        converted, report = convert_profile_specs_nurbs_to_lines(
            profiles_mm,
            chord_tolerance=policy.chord_tolerance_mm,
            max_curves_per_loop=int(max_curves_per_loop),
            max_segments_per_nurbs=policy.max_segments_per_nurbs,
            closure_tolerance=policy.closure_tolerance_mm,
            max_depth=policy.max_subdivision_depth,
        )
        replacement_report = dict(report)
        replacement_report["policy"] = policy.policy
        replacement_report["curve_drop_allowed"] = False
    else:
        # Primitive-only profiles must not be parsed by the NURBS conversion
        # adapter.  They are copied losslessly and still pass through the
        # executable curve contract below.  Real NURBS profiles continue to
        # use the strict conversion branch above, including all structural and
        # capacity failures.
        converted = copy.deepcopy(profiles_mm)
        replacement_report = _no_replacement_report(
            original_statistics,
            policy=policy.policy,
        )

    statistics = profile_statistics(converted)
    enforce_profile_curve_contract(
        statistics,
        allowed,
        transition_id=transition_id,
    )
    output_nurbs = int(
        (statistics.get("curve_types") or {}).get("NurbsCurve3D", 0)
    )
    replacement_count = int(replacement_report.get("replacement_count", 0))
    curve_drop_count = int(replacement_report.get("curve_drop_count", 0))
    if policy.enabled and replacement_count != source_nurbs:
        raise RuntimeError(
            f"{transition_id}: NURBS replacement coverage mismatch: "
            f"source={source_nurbs}, replaced={replacement_count}"
        )
    if policy.enabled and output_nurbs:
        raise RuntimeError(
            f"{transition_id}: adaptive_polyline left {output_nurbs} NURBS curves"
        )
    if curve_drop_count:
        raise RuntimeError(
            f"{transition_id}: curve replacement reported {curve_drop_count} dropped curves"
        )
    if int(replacement_report.get("source_curve_count", original_statistics["curve_count"])) != int(
        original_statistics["curve_count"]
    ):
        raise RuntimeError(f"{transition_id}: replacement source curve count is inconsistent")
    if int(replacement_report.get("output_curve_count", statistics["curve_count"])) != int(
        statistics["curve_count"]
    ):
        raise RuntimeError(f"{transition_id}: replacement output curve count is inconsistent")
    replacement_report["source_nurbs_count"] = source_nurbs
    replacement_report["output_nurbs_count"] = output_nurbs
    replacement_report["regenerate_surrogate_next_state"] = bool(
        policy.regenerate_surrogate_next_state
    )
    replacement_report["replacement_config"] = policy.to_dict()
    replacement_report["units"] = {
        "coordinates": "mm",
        "chord_tolerance": "mm",
        "estimated_chord_error": "mm",
        "knots": "dimensionless",
        "weights": "dimensionless",
    }
    # The adaptive estimator samples seven interior positions per segment.  It
    # is a reproducible estimate, not a mathematically certified error bound.
    replacement_report["error_bound_certified"] = False
    replacement_report["dataset_control_polygon_fallback_count"] = int(
        replacement_report.get("fallback_count", 0)
    )
    quality_issues = enforce_replacement_quality(
        replacement_report,
        policy,
        context=transition_id,
    )
    replacement_report["quality_issues"] = list(quality_issues)
    replacement_report["bounded_sampled_error_contract_met"] = not quality_issues
    replacement_report["unbounded_replacement_error_explicitly_allowed"] = bool(
        quality_issues and policy.allow_unbounded_replacement_error
    )
    return converted, original_statistics, statistics, replacement_report


def build_profile_targets(
    manifest: Path,
    fusion_root: Path,
    output_manifest: Path,
    asset_dir: Path,
    *,
    limit: int = 0,
    allowed_curve_types: Iterable[object] | None = None,
    replacement_config: ProfileCurveReplacementConfig | None = None,
    max_curves_per_loop: int | None = None,
) -> dict[str, Any]:
    reconstruction = _reconstruction_dir(fusion_root.resolve())
    output_manifest = output_manifest.resolve()
    asset_dir = asset_dir.resolve()
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)
    total_profiles = total_loops = total_curves = 0
    total_original_curves = 0
    total_curve_types: dict[str, int] = {}
    total_original_curve_types: dict[str, int] = {}
    total_replacements = 0
    total_budget_relaxed = 0
    total_error_estimate_unavailable = 0
    total_quality_issues: set[str] = set()
    maximum_estimated_chord_error: float | None = None
    maxima = {
        "profiles": 0,
        "loops": 0,
        "curves": 0,
        "control_points": 0,
        "knots": 0,
        "nurbs_degree": 0,
    }
    rows_written = 0
    allowed_curves = normalize_profile_curve_types(allowed_curve_types)
    replacement_policy = replacement_config or ProfileCurveReplacementConfig()
    replacement_policy.validate()
    with output_manifest.open("w", encoding="utf-8") as output:
        for row_index, row in enumerate(_iter_jsonl(manifest.resolve())):
            if limit > 0 and rows_written >= limit:
                break
            transition_id = str(row.get("transition_id") or row.get("sample_id") or row_index)
            design_id = str(row.get("design_id") or "")
            if not design_id:
                raise ValueError(f"{transition_id}: design_id is missing")
            design_path = reconstruction / f"{design_id}.json"
            if not design_path.is_file():
                raise FileNotFoundError(f"{transition_id}: missing reconstruction {design_path}")
            target, cad_action = _target_action(row)
            profiles_fusion = resolve_profile_specs(_load_json(design_path), cad_action)
            original_profiles_mm = fusion_profiles_to_step_model_space(
                profiles_fusion
            )
            cad_action_mm = action_to_step_units(cad_action)
            (
                profiles_mm,
                original_statistics,
                statistics,
                replacement_report,
            ) = prepare_profile_specs_for_contract(
                original_profiles_mm,
                allowed_curve_types=allowed_curves,
                replacement=replacement_policy,
                max_curves_per_loop=max_curves_per_loop,
                transition_id=transition_id,
            )
            theta = target.get("theta") or {}
            signed_distance_fusion = theta.get("distance_one")
            signed_distance_mm = None
            if signed_distance_fusion is not None:
                raw_signed_distance_mm = (
                    float(signed_distance_fusion)
                    * FUSION_CENTIMETER_TO_STEP_MILLIMETER
                )
                if not math.isfinite(raw_signed_distance_mm):
                    raise ValueError(f"{transition_id}: non-finite signed distance")
                signed_distance_mm = ticks_to_mm(
                    quantize_mm(raw_signed_distance_mm)
                )

            # v5 Profile targets are not merely labelled with the grid
            # contract: their executable profile and action payloads are
            # produced by the same strict compiler used at inference.  The
            # original pre-grid profile remains available below as migration
            # evidence and is never used as the formal training target.
            target_schema = ProfileSchema.from_profile_specs(
                profiles_mm,
                source={
                    "transition_id": transition_id,
                    "source": "profile_target_pre_grid",
                },
            )
            target_compiler = StrictProfileCompiler(ProfileCompilerConfig(
                allowed_curve_types=tuple(sorted(allowed_curves))
            ))
            compiled_target = target_compiler.compile_action(
                target_schema,
                cad_action=cad_action_mm,
                action="extrude",
                diagnostics={
                    "source": "profile_target_builder",
                    "transition_id": transition_id,
                },
            )
            profiles_mm = compiled_target.profile_specs
            cad_action_mm = compiled_target.cad_action
            quantization_audit = copy.deepcopy(
                compiled_target.diagnostics["cad_length_quantization"]
            )
            quantized_statistics = profile_statistics(profiles_mm)
            for key in (
                "profile_count",
                "loop_count",
                "outer_loop_count",
                "inner_loop_count",
                "curve_count",
                "curve_types",
            ):
                if quantized_statistics.get(key) != statistics.get(key):
                    raise RuntimeError(
                        f"{transition_id}: CAD-grid quantization changed Profile "
                        f"topology statistic {key}: "
                        f"before={statistics.get(key)!r}, "
                        f"after={quantized_statistics.get(key)!r}"
                    )
            statistics = quantized_statistics
            compiled_distance = (
                ((cad_action_mm.get("extent_one") or {}).get("distance") or {})
                .get("value")
            )
            if signed_distance_mm is not None and (
                compiled_distance is None
                or float(compiled_distance) != signed_distance_mm
            ):
                raise RuntimeError(
                    f"{transition_id}: quantized theta/action distance mismatch: "
                    f"theta={signed_distance_mm!r}, action={compiled_distance!r}"
                )
            asset_path = asset_dir / f"{transition_id}.profile.json"
            asset = {
                "schema": PROFILE_TARGET_SCHEMA,
                "fusion_profile_coordinate_contract": copy.deepcopy(
                    FUSION_PROFILE_COORDINATE_CONTRACT
                ),
                "fusion_profile_coordinate_contract_sha256": (
                    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
                ),
                "profile_representation_contract": copy.deepcopy(
                    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
                ),
                "profile_representation_sha256": (
                    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
                ),
                "cad_length_quantization": copy.deepcopy(
                    CAD_LENGTH_QUANTIZATION_CONTRACT
                ),
                "cad_length_quantization_sha256": (
                    CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
                ),
                "cad_length_quantization_audit": quantization_audit,
                "transition_id": transition_id,
                "design_id": design_id,
                "source_reconstruction": design_path.as_posix(),
                "units": "mm",
                "unit_scale_from_fusion": FUSION_CENTIMETER_TO_STEP_MILLIMETER,
                "signed_distance_mm": signed_distance_mm,
                "cad_action_step": cad_action_mm,
                "profile_specs": profiles_mm,
                "original_profile_specs": original_profiles_mm,
                "original_profile_specs_usage": "migration_audit_only",
                "statistics": statistics,
                "original_statistics": original_statistics,
                "nurbs_replacement": replacement_report,
                "surrogate_supervision_required": bool(
                    replacement_report.get("replacement_count", 0)
                ),
            }
            asset_path.write_text(
                json.dumps(asset, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            augmented = copy.deepcopy(row)
            augmented["profile_target_schema"] = PROFILE_TARGET_SCHEMA
            augmented["fusion_profile_coordinate_contract"] = copy.deepcopy(
                FUSION_PROFILE_COORDINATE_CONTRACT
            )
            augmented["fusion_profile_coordinate_contract_sha256"] = (
                FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
            )
            augmented["profile_representation_contract"] = copy.deepcopy(
                PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
            )
            augmented["profile_representation_sha256"] = (
                PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256
            )
            augmented["cad_length_quantization"] = copy.deepcopy(
                CAD_LENGTH_QUANTIZATION_CONTRACT
            )
            augmented["cad_length_quantization_sha256"] = (
                CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
            )
            augmented["cad_length_tick_payload_sha256"] = (
                quantization_audit["canonical_tick_payload_sha256"]
            )
            augmented["profile_target_path"] = asset_path.as_posix()
            augmented["profile_target_statistics"] = statistics
            augmented["profile_target_original_statistics"] = original_statistics
            augmented["profile_curve_replacement"] = replacement_report
            augmented["profile_target_is_complete"] = True
            augmented["signed_distance_mm"] = signed_distance_mm
            output.write(json.dumps(augmented, ensure_ascii=False, separators=(",", ":")) + "\n")
            rows_written += 1
            total_profiles += int(statistics["profile_count"])
            total_loops += int(statistics["loop_count"])
            total_curves += int(statistics["curve_count"])
            total_original_curves += int(original_statistics["curve_count"])
            for curve_type, count in statistics["curve_types"].items():
                total_curve_types[str(curve_type)] = (
                    total_curve_types.get(str(curve_type), 0) + int(count)
                )
            for curve_type, count in original_statistics["curve_types"].items():
                total_original_curve_types[str(curve_type)] = (
                    total_original_curve_types.get(str(curve_type), 0) + int(count)
                )
            total_replacements += int(replacement_report.get("replacement_count", 0))
            total_budget_relaxed += int(replacement_report.get("budget_relaxed_count", 0))
            total_error_estimate_unavailable += int(
                replacement_report.get("fallback_count", 0)
            )
            total_quality_issues.update(
                str(value) for value in replacement_report.get("quality_issues", [])
            )
            row_max_error = replacement_report.get(
                "maximum_available_estimated_error"
            )
            if row_max_error is not None:
                row_max_error = float(row_max_error)
                maximum_estimated_chord_error = (
                    row_max_error
                    if maximum_estimated_chord_error is None
                    else max(maximum_estimated_chord_error, row_max_error)
                )
            maxima["profiles"] = max(maxima["profiles"], int(statistics["profile_count"]))
            # Capacity axes are hierarchical.  Report the largest number of
            # loops in one profile and curves in one loop, not per-action
            # totals; otherwise users may provision a much larger model than
            # the lossless target actually requires.
            maxima["loops"] = max(
                maxima["loops"], int(statistics["maximum_loops_per_profile"])
            )
            maxima["curves"] = max(
                maxima["curves"], int(statistics["maximum_curves_per_loop"])
            )
            maxima["control_points"] = max(
                maxima["control_points"], int(statistics["maximum_control_points_per_curve"])
            )
            maxima["knots"] = max(maxima["knots"], int(statistics["maximum_knots_per_curve"]))
            maxima["nurbs_degree"] = max(
                maxima["nurbs_degree"], int(statistics["maximum_nurbs_degree"])
            )
    if rows_written <= 0:
        raise RuntimeError("No profile targets were written")
    summary = {
        "schema": PROFILE_MANIFEST_SCHEMA,
        "fusion_profile_coordinate_contract": copy.deepcopy(
            FUSION_PROFILE_COORDINATE_CONTRACT
        ),
        "fusion_profile_coordinate_contract_sha256": (
            FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
        ),
        "cad_length_quantization": copy.deepcopy(
            CAD_LENGTH_QUANTIZATION_CONTRACT
        ),
        "cad_length_quantization_sha256": (
            CAD_LENGTH_QUANTIZATION_CONTRACT_SHA256
        ),
        "source_manifest": manifest.resolve().as_posix(),
        "output_manifest": output_manifest.as_posix(),
        "asset_dir": asset_dir.as_posix(),
        "rows": rows_written,
        "totals": {
            "profiles": total_profiles,
            "loops": total_loops,
            "curves": total_curves,
            "original_curves": total_original_curves,
            "nurbs_replacements": total_replacements,
        },
        "required_capacity": maxima,
        "observed_curve_types": total_curve_types,
        "original_curve_types": total_original_curve_types,
        "allowed_profile_curve_types": sorted(allowed_curves),
        "profile_curve_replacement": {
            **replacement_policy.to_dict(),
            "replacement_count": total_replacements,
            "budget_relaxed_count": total_budget_relaxed,
            "fallback_count": total_error_estimate_unavailable,
            "maximum_available_estimated_error": maximum_estimated_chord_error,
            "max_error": (
                maximum_estimated_chord_error
                if total_error_estimate_unavailable == 0
                else None
            ),
            "error_estimate_complete": total_error_estimate_unavailable == 0,
            "curve_drop_count": 0,
            "dataset_control_polygon_fallback_count": (
                total_error_estimate_unavailable
            ),
            "error_bound_certified": False,
            "units": "mm",
            "quality_issues": sorted(total_quality_issues),
            "bounded_sampled_error_contract_met": not total_quality_issues,
            "unbounded_replacement_error_explicitly_allowed": bool(
                total_quality_issues
                and replacement_policy.allow_unbounded_replacement_error
            ),
        },
        "surrogate_supervision_required": bool(total_replacements),
        "sample_drop_count": 0,
        "sample_drop_allowed": False,
        "inference_profile_fallback_allowed": False,
    }
    output_manifest.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--config", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    allowed_curve_types = None
    replacement_config = None
    max_curves_per_loop = None
    if args.config is not None:
        config = load_config(args.config.resolve())
        allowed_curve_types = configured_profile_curve_types(config)
        replacement_config = configured_curve_replacement(config)
        data_capacity = (config.get("data") or {}).get("profile_capacity") or {}
        model_capacity = (
            ((config.get("model") or {}).get("profile_flow") or {}).get("capacity")
            or {}
        )
        data_max_curves = int(data_capacity.get("max_curves", 0))
        model_max_curves = int(model_capacity.get("max_curves", 0))
        if data_max_curves != model_max_curves or data_max_curves <= 0:
            raise ValueError(
                "data/model max_curves must be equal and positive before Profile conversion"
            )
        max_curves_per_loop = data_max_curves
    summary = build_profile_targets(
        args.manifest,
        args.fusion_root,
        args.output_manifest,
        args.asset_dir,
        limit=max(int(args.limit), 0),
        allowed_curve_types=allowed_curve_types,
        replacement_config=replacement_config,
        max_curves_per_loop=max_curves_per_loop,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
