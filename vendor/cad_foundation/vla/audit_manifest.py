"""Audit CAD-VLA action, pointer, candidate, and geometry-token coverage."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from cad_foundation.data.cad_geometry_quality import (
    DEFAULT_MAX_ABS_COORDINATE,
    DEFAULT_MAX_ENTITY_FEATURE_ABS,
    DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
    inspect_cad_vla_row,
)
from cad_foundation.vla.io import iter_jsonl, write_json
from cad_foundation.vla.generation import validate_typed_sequence
from cad_foundation.vla.schema import count_from_token, deserialize_tokens


def _percentile(values: list[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return float(ordered[index])


def audit_manifest(
    path: Path,
    *,
    max_action_tokens: int,
    max_entities: int,
    max_entity_feature_abs: float = DEFAULT_MAX_ENTITY_FEATURE_ABS,
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
    max_spatial_to_goal_ratio: float = DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    max_volume_to_goal_cube_ratio: float = DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
) -> dict[str, Any]:
    actions: Counter[str] = Counter()
    schemas: Counter[str] = Counter()
    datasets: Counter[str] = Counter()
    geometry_modes: Counter[str] = Counter()
    operations: Counter[str] = Counter()
    geometry_groups: Counter[str] = Counter()
    pointer_roles: Counter[str] = Counter()
    pointer_rows: set[str] = set()
    role_candidate_counts: dict[str, list[int]] = defaultdict(list)
    role_first: Counter[str] = Counter()
    role_last: Counter[str] = Counter()
    sequence_lengths: list[int] = []
    entity_counts: list[int] = []
    rows = 0
    too_long = 0
    too_many_entities = 0
    invalid_pointer = 0
    invalid_typed_sequences = 0
    structure_count_mismatches = 0
    duplicate_pointer_lists = 0
    structure_count_tokens: Counter[str] = Counter()
    structural_error_examples: list[dict[str, Any]] = []
    invalid_numeric_rows = 0
    numeric_quality_reasons: Counter[str] = Counter()
    numeric_quality_examples: list[dict[str, Any]] = []

    for row in iter_jsonl(path):
        rows += 1
        sample_id = str(row.get("sample_id", rows))
        schemas[str(row.get("schema", "unknown"))] += 1
        quality_issue = inspect_cad_vla_row(
            row,
            max_entity_feature_abs=max_entity_feature_abs,
            max_abs_coordinate=max_abs_coordinate,
            max_spatial_to_goal_ratio=max_spatial_to_goal_ratio,
            max_volume_to_goal_cube_ratio=max_volume_to_goal_cube_ratio,
        )
        if quality_issue is not None:
            invalid_numeric_rows += 1
            numeric_quality_reasons[quality_issue.code] += 1
            if len(numeric_quality_examples) < 20:
                numeric_quality_examples.append(
                    {"sample_id": sample_id, "issue": quality_issue.to_dict()}
                )
        datasets[str(row.get("dataset", "unknown"))] += 1
        actions[str((row.get("target_ir") or {}).get("action", "unknown"))] += 1
        geometry_modes[str((row.get("geometry_tokenizer") or {}).get("mode", "unknown"))] += 1
        sequence = row.get("target_sequence") or []
        try:
            typed_sequence = deserialize_tokens(sequence)
            validate_typed_sequence(typed_sequence)
        except (KeyError, TypeError, ValueError) as exc:
            invalid_typed_sequences += 1
            message = str(exc)
            structure_count_mismatches += int("declares" in message and "contains" in message)
            duplicate_pointer_lists += int("duplicate" in message.lower())
            if len(structural_error_examples) < 20:
                structural_error_examples.append({"sample_id": sample_id, "error": message})
        entities = row.get("entities") or []
        sequence_lengths.append(len(sequence))
        entity_counts.append(len(entities))
        too_long += int(len(sequence) > max_action_tokens)
        too_many_entities += int(len(entities) > max_entities)
        for token in sequence:
            kind = str(token.get("kind", "")).lower()
            value_text = str(token.get("value", ""))
            parsed_count = count_from_token(value_text) if kind == "static" else None
            if parsed_count is not None:
                structure_count_tokens[parsed_count[0]] += 1
            if kind == "static" and value_text.startswith("<ENUM:OPERATION="):
                operations[value_text] += 1
            if kind == "geometry":
                geometry_groups[str(token.get("aux", "unknown"))] += 1
                continue
            if kind != "pointer":
                continue
            pointer_rows.add(sample_id)
            role = str(token.get("aux", "unknown"))
            pointer_roles[role] += 1
            target = int(token.get("value", -1))
            if target < 0 or target >= len(entities):
                invalid_pointer += 1
                continue
            target_type = str(entities[target].get("entity_type", "unknown"))
            candidates = [
                index for index, entity in enumerate(entities)
                if str(entity.get("entity_type", "unknown")) == target_type
            ]
            role_candidate_counts[role].append(len(candidates))
            if candidates:
                role_first[role] += int(target == candidates[0])
                role_last[role] += int(target == candidates[-1])

    pointer_detail = {}
    for role, count in sorted(pointer_roles.items()):
        candidates = role_candidate_counts[role]
        pointer_detail[role] = {
            "tokens": count,
            "candidate_mean": sum(candidates) / max(len(candidates), 1),
            "candidate_p50": _percentile(candidates, 0.50),
            "candidate_p90": _percentile(candidates, 0.90),
            "single_candidate_share": sum(value == 1 for value in candidates) / max(len(candidates), 1),
            "first_candidate_target_share": role_first[role] / max(count, 1),
            "last_candidate_target_share": role_last[role] / max(count, 1),
        }
    return {
        "manifest": path.resolve().as_posix(),
        "rows": rows,
        "schemas": dict(schemas),
        "datasets": dict(datasets),
        "actions": dict(actions),
        "operations": dict(operations),
        "geometry_tokenizers": dict(geometry_modes),
        "geometry_groups": dict(geometry_groups),
        "pointer_rows": len(pointer_rows),
        "pointer_row_share": len(pointer_rows) / max(rows, 1),
        "pointer_tokens": sum(pointer_roles.values()),
        "pointer_roles": pointer_detail,
        "invalid_pointer_tokens": invalid_pointer,
        "structure": {
            "count_tokens": sum(structure_count_tokens.values()),
            "count_tokens_by_name": dict(structure_count_tokens.most_common()),
            "invalid_typed_sequences": invalid_typed_sequences,
            "count_mismatches": structure_count_mismatches,
            "duplicate_pointer_lists": duplicate_pointer_lists,
            "examples": structural_error_examples,
        },
        "numeric_quality": {
            "invalid_rows": invalid_numeric_rows,
            "reasons": dict(numeric_quality_reasons.most_common()),
            "examples": numeric_quality_examples,
            "max_entity_feature_abs": max_entity_feature_abs,
            "max_abs_coordinate": max_abs_coordinate,
            "max_spatial_to_goal_ratio": max_spatial_to_goal_ratio,
            "max_volume_to_goal_cube_ratio": max_volume_to_goal_cube_ratio,
        },
        "sequence_length": {
            "mean": sum(sequence_lengths) / max(len(sequence_lengths), 1),
            "p50": _percentile(sequence_lengths, 0.50),
            "p90": _percentile(sequence_lengths, 0.90),
            "max": max(sequence_lengths, default=0),
            "rows_over_limit": too_long,
        },
        "entity_count": {
            "mean": sum(entity_counts) / max(len(entity_counts), 1),
            "p50": _percentile(entity_counts, 0.50),
            "p90": _percentile(entity_counts, 0.90),
            "max": max(entity_counts, default=0),
            "rows_over_limit": too_many_entities,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a CAD-VLA manifest before training.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-action-tokens", type=int, default=160)
    parser.add_argument("--max-entities", type=int, default=96)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero when structural errors are found.")
    parser.add_argument("--require-pointer-tokens", action="store_true")
    parser.add_argument("--require-geometry-tokens", action="store_true")
    parser.add_argument(
        "--require-geometry-tokenizer",
        default=None,
        help="Require every row to declare exactly this geometry_tokenizer.mode.",
    )
    parser.add_argument(
        "--require-geometry-group-prefix",
        default=None,
        help="Require every emitted geometry group to start with this prefix.",
    )
    parser.add_argument("--require-schema", default=None)
    parser.add_argument("--max-entity-feature-abs", type=float, default=DEFAULT_MAX_ENTITY_FEATURE_ABS)
    parser.add_argument("--max-abs-coordinate", type=float, default=DEFAULT_MAX_ABS_COORDINATE)
    parser.add_argument(
        "--max-spatial-to-goal-ratio",
        type=float,
        default=DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    )
    parser.add_argument(
        "--max-volume-to-goal-cube-ratio",
        type=float,
        default=DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
    )
    args = parser.parse_args()
    report = audit_manifest(
        args.manifest,
        max_action_tokens=args.max_action_tokens,
        max_entities=args.max_entities,
        max_entity_feature_abs=args.max_entity_feature_abs,
        max_abs_coordinate=args.max_abs_coordinate,
        max_spatial_to_goal_ratio=args.max_spatial_to_goal_ratio,
        max_volume_to_goal_cube_ratio=args.max_volume_to_goal_cube_ratio,
    )
    if args.out:
        write_json(args.out.resolve(), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    failures: list[str] = []
    if report["rows"] <= 0:
        failures.append("manifest contains no rows")
    if report["invalid_pointer_tokens"] > 0:
        failures.append(f"invalid pointer tokens={report['invalid_pointer_tokens']}")
    if report["structure"]["invalid_typed_sequences"] > 0:
        failures.append(
            f"invalid typed sequences={report['structure']['invalid_typed_sequences']}"
        )
    if report["sequence_length"]["rows_over_limit"] > 0:
        failures.append(f"sequences over limit={report['sequence_length']['rows_over_limit']}")
    if report["entity_count"]["rows_over_limit"] > 0:
        failures.append(f"entity tables over limit={report['entity_count']['rows_over_limit']}")
    if report["numeric_quality"]["invalid_rows"] > 0:
        failures.append(f"numerically invalid rows={report['numeric_quality']['invalid_rows']}")
    if args.require_pointer_tokens and report["pointer_tokens"] <= 0:
        failures.append("no pointer tokens")
    if args.require_geometry_tokens and not report["geometry_groups"]:
        failures.append("no geometry tokens")
    if args.require_geometry_tokenizer:
        observed_modes = set(report["geometry_tokenizers"])
        if observed_modes != {args.require_geometry_tokenizer}:
            failures.append(
                "geometry tokenizer mismatch: expected only "
                f"{args.require_geometry_tokenizer}, got {sorted(observed_modes)}"
            )
    if args.require_geometry_group_prefix:
        invalid_groups = sorted(
            group
            for group in report["geometry_groups"]
            if not str(group).startswith(args.require_geometry_group_prefix)
        )
        if invalid_groups:
            failures.append(
                f"geometry groups without prefix {args.require_geometry_group_prefix}: "
                f"{invalid_groups[:20]}"
            )
    if args.require_schema and set(report["schemas"]) != {args.require_schema}:
        failures.append(
            f"schema mismatch: expected only {args.require_schema}, got {sorted(report['schemas'])}"
        )
    if args.strict and failures:
        raise SystemExit("CAD-VLA manifest audit failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
