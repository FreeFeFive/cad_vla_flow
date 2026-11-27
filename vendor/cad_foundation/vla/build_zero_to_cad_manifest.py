"""Convert executable Zero-to-CAD traces to canonical CAD-VLA steps."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Iterator

from cad_foundation.data.cad_geometry_quality import (
    DEFAULT_MAX_ABS_COORDINATE,
    DEFAULT_MAX_ENTITY_FEATURE_ABS,
    DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
    inspect_zero_to_cad_event,
)
from cad_foundation.vla.builders_common import (
    add_count,
    add_enum,
    add_pointer_list,
    add_quantized_numeric,
    finish_sequence,
    make_sequence_prefix,
)
from cad_foundation.vla.io import iter_jsonl, write_json
from cad_foundation.vla.quantization import TypedScalarQuantizer, infer_geometry_group
from cad_foundation.vla.schema import BEGIN_LIST_TOKEN, END_LIST_TOKEN, key_token, static


SKIP_PARAM_KEYS = {
    "source",
    "lineno",
    "col_offset",
    "runtime_type",
    "raw_args",
    "raw_kwargs",
}


def _asset(asset: dict[str, Any] | None, brep_root: Path | None) -> dict[str, Any]:
    asset = asset or {}
    sample_id = asset.get("sample_id")
    brep_graph_path = asset.get("brep_graph_path")
    if sample_id and brep_root is not None:
        candidate = brep_root / f"{sample_id}.pt"
        if candidate.exists():
            brep_graph_path = candidate.resolve().as_posix()
    return {
        "sample_id": sample_id,
        "point_path": asset.get("point_path"),
        "step_path": asset.get("step_path"),
        "brep_graph_path": brep_graph_path,
        "summary": asset.get("summary") or {},
    }


def goal_numeric_scale(trace: dict[str, Any]) -> float:
    sizes = ((trace.get("goal") or {}).get("summary") or {}).get("bbox_size") or []
    finite = [abs(float(value)) for value in sizes if isinstance(value, (int, float)) and math.isfinite(float(value))]
    return max(max(finite, default=1.0), 1.0e-3)


def serialize_parameter(
    *,
    tokens: list,
    value: Any,
    path: str,
    quantizer: TypedScalarQuantizer,
    numeric_scale: float,
    depth: int = 0,
    schema_path: str | None = None,
) -> int:
    """Serialize one runtime parameter tree into static and geometry tokens."""

    if depth > 12:
        return 0
    schema_path = path if schema_path is None else schema_path
    if isinstance(value, dict):
        count = 0
        for key in sorted(value):
            if str(key).lower() in SKIP_PARAM_KEYS:
                continue
            child_path = f"{path}.{key}" if path else str(key)
            child_schema_path = f"{schema_path}.{key}" if schema_path else str(key)
            count += serialize_parameter(
                tokens=tokens,
                value=value[key],
                path=child_path,
                quantizer=quantizer,
                numeric_scale=numeric_scale,
                depth=depth + 1,
                schema_path=child_schema_path,
            )
        return count
    if isinstance(value, (list, tuple)):
        tokens.append(static(key_token(schema_path)))
        tokens.append(static(BEGIN_LIST_TOKEN))
        count = 0
        for index, child in enumerate(value):
            count += serialize_parameter(
                tokens=tokens,
                value=child,
                path=f"{path}[{index}]",
                quantizer=quantizer,
                numeric_scale=numeric_scale,
                depth=depth + 1,
                schema_path=f"{schema_path}.item",
            )
        tokens.append(static(END_LIST_TOKEN))
        return count
    if isinstance(value, bool) or value is None or isinstance(value, str):
        add_enum(tokens, schema_path, value)
        return 0
    if isinstance(value, int) and not isinstance(value, bool):
        inferred_group = infer_geometry_group(schema_path, float(value))
        if inferred_group == "INTEGER":
            # Structural cardinalities must remain exact. Numeric CAD fields
            # such as radius=3 or x=0 still belong to the geometry tokenizer.
            if value >= 0:
                add_count(tokens, schema_path, value)
            else:
                add_enum(tokens, schema_path, value)
            return 0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric):
            add_quantized_numeric(
                tokens,
                quantizer=quantizer,
                field=schema_path,
                value=numeric,
                scale=numeric_scale,
                raw_field=path,
            )
            return 1
        return 0
    add_enum(tokens, path, type(value).__name__)
    return 0


def trace_to_rows(
    trace: dict[str, Any],
    *,
    brep_root: Path | None,
    max_target_tokens: int,
    strict_assets: bool,
    max_entity_feature_abs: float = DEFAULT_MAX_ENTITY_FEATURE_ABS,
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
    max_spatial_to_goal_ratio: float = DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    max_volume_to_goal_cube_ratio: float = DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
    quality_examples: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    quantizer = TypedScalarQuantizer()
    rows: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    episode_id = str(trace.get("episode_id"))
    split = str(trace.get("split") or "train")
    goal = _asset(trace.get("goal"), brep_root)
    if strict_assets and not goal.get("point_path"):
        skipped["missing_goal_points"] += len(trace.get("events") or [])
        return rows, skipped
    events = list(trace.get("events") or [])
    history: list[str] = []
    scale = goal_numeric_scale(trace)
    for event_position, event in enumerate(events):
        quality_issue = inspect_zero_to_cad_event(
            event,
            goal=trace.get("goal") or {},
            max_entity_feature_abs=max_entity_feature_abs,
            max_abs_coordinate=max_abs_coordinate,
            max_spatial_to_goal_ratio=max_spatial_to_goal_ratio,
            max_volume_to_goal_cube_ratio=max_volume_to_goal_cube_ratio,
        )
        if quality_issue is not None:
            # Once an intermediate state is invalid, every later row depends on
            # that state and history.  Keep the clean prefix and quarantine the
            # complete suffix instead of treating later rows as independent.
            skipped[f"quality_{quality_issue.code}"] += len(events) - event_position
            if quality_examples is not None and len(quality_examples) < 50:
                quality_examples.append(
                    {
                        "episode_id": episode_id,
                        "event_index": int(event.get("event_index", event_position)),
                        "action": str(event.get("action") or "unknown"),
                        "source": event.get("source") or {},
                        "quarantined_suffix_rows": len(events) - event_position,
                        "issue": quality_issue.to_dict(),
                    }
                )
            break
        action = str(event.get("action") or "unknown")
        entities = list(event.get("entities") or [])
        local_ids = {int(entity.get("local_id", -1)) for entity in entities}
        tokens = make_sequence_prefix("zero_to_cad", "next_action", action)
        pointer_count = 0
        invalid_pointer = False
        for pointer_target in event.get("pointer_targets") or []:
            role = str(pointer_target.get("role") or "UNKNOWN_REF")
            target_ids = [int(value) for value in pointer_target.get("local_ids") or []]
            if any(target not in local_ids for target in target_ids):
                invalid_pointer = True
                break
            if target_ids:
                add_pointer_list(
                    tokens,
                    role=role,
                    target_local_ids=target_ids,
                    raw=pointer_target.get("stable_ids"),
                )
                pointer_count += len(target_ids)
        if invalid_pointer:
            skipped["pointer_target_missing_from_entities"] += 1
            continue
        geometry_count = serialize_parameter(
            tokens=tokens,
            value=event.get("params") or {},
            path="action",
            quantizer=quantizer,
            numeric_scale=scale,
        )
        finish_sequence(tokens)
        if len(tokens) > max_target_tokens:
            skipped["target_too_long"] += 1
            continue
        current = _asset(event.get("current"), brep_root)
        next_asset = _asset(event.get("next"), brep_root)
        if strict_assets:
            if current.get("sample_id") and not current.get("point_path"):
                skipped["missing_current_points"] += 1
                continue
            if not next_asset.get("point_path"):
                skipped["missing_next_points"] += 1
                continue
        event_index = int(event.get("event_index", len(rows)))
        rows.append(
            {
                "schema": "cad_vla.step.v2",
                "dataset": "zero_to_cad",
                "sample_id": f"{episode_id}::{event_index:04d}",
                "episode_id": episode_id,
                "split": split,
                "step_index": event_index,
                "instruction": str(
                    trace.get("instruction")
                    or "Reconstruct the target editable CAD model from the goal geometry."
                ),
                "current": current,
                "next": next_asset,
                "goal": goal,
                "history_static_tokens": list(history),
                "entities": entities,
                "target_sequence": [token.to_json() for token in tokens],
                "target_ir": {
                    "action": action,
                    "params": event.get("params") or {},
                    "pointer_targets": event.get("pointer_targets") or [],
                    "source": event.get("source") or {},
                    "geometry_token_count": geometry_count,
                    "pointer_token_count": pointer_count,
                },
                "geometry_group_specs": quantizer.metadata(),
                "geometry_tokenizer": {
                    "mode": "fixed_scalar",
                    "layout": "zero_to_cad_runtime_params_v1",
                    "numeric_scale": scale,
                },
                "source_metadata": trace.get("source_metadata") or {},
                "trace_coverage": trace.get("coverage") or {},
            }
        )
        history.extend([f"<ACTION:{action.upper()}>", "<END_ACTION>"])
    return rows, skipped


def iter_training_rows(
    trace_manifest: Path,
    *,
    brep_root: Path | None,
    max_target_tokens: int,
    strict_assets: bool,
    max_entity_feature_abs: float,
    max_abs_coordinate: float,
    max_spatial_to_goal_ratio: float,
    max_volume_to_goal_cube_ratio: float,
    limit: int,
    state: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    episodes = 0
    for trace in iter_jsonl(trace_manifest):
        if limit > 0 and episodes >= limit:
            break
        episodes += 1
        rows, skipped = trace_to_rows(
            trace,
            brep_root=brep_root,
            max_target_tokens=max_target_tokens,
            strict_assets=strict_assets,
            max_entity_feature_abs=max_entity_feature_abs,
            max_abs_coordinate=max_abs_coordinate,
            max_spatial_to_goal_ratio=max_spatial_to_goal_ratio,
            max_volume_to_goal_cube_ratio=max_volume_to_goal_cube_ratio,
            quality_examples=state["quality_examples"],
        )
        state["episodes"] += 1
        if any(key.startswith("quality_") and value > 0 for key, value in skipped.items()):
            state["quality_quarantined_episodes"] += 1
        state["skipped"].update(skipped)
        for row in rows:
            state["rows"] += 1
            state["actions"][str((row.get("target_ir") or {}).get("action"))] += 1
            for token in row.get("target_sequence") or []:
                state["token_kinds"][str(token.get("kind"))] += 1
                if token.get("kind") == "pointer":
                    state["pointer_roles"][str(token.get("aux"))] += 1
                elif token.get("kind") == "geometry":
                    state["geometry_groups"][str(token.get("aux"))] += 1
            yield row


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Zero-to-CAD CAD-VLA training manifests.")
    parser.add_argument("--trace-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--brep-root", type=Path)
    parser.add_argument("--max-target-tokens", type=int, default=384)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--strict-assets", action="store_true")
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
    for name in (
        "max_entity_feature_abs",
        "max_abs_coordinate",
        "max_spatial_to_goal_ratio",
        "max_volume_to_goal_cube_ratio",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value <= 0.0:
            parser.error(f"{name.replace('_', '-')} must be finite and positive")
    state: dict[str, Any] = {
        "episodes": 0,
        "rows": 0,
        "skipped": Counter(),
        "actions": Counter(),
        "token_kinds": Counter(),
        "pointer_roles": Counter(),
        "geometry_groups": Counter(),
        "quality_quarantined_episodes": 0,
        "quality_examples": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = iter_training_rows(
        args.trace_manifest.resolve(),
        brep_root=args.brep_root.resolve() if args.brep_root else None,
        max_target_tokens=max(16, args.max_target_tokens),
        strict_assets=args.strict_assets,
        max_entity_feature_abs=args.max_entity_feature_abs,
        max_abs_coordinate=args.max_abs_coordinate,
        max_spatial_to_goal_ratio=args.max_spatial_to_goal_ratio,
        max_volume_to_goal_cube_ratio=args.max_volume_to_goal_cube_ratio,
        limit=max(0, args.limit),
        state=state,
    )
    with args.out.resolve().open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema": "zero_to_cad.cad_vla_summary.v1",
        "trace_manifest": args.trace_manifest.resolve().as_posix(),
        "saved_manifest": args.out.resolve().as_posix(),
        "episodes": state["episodes"],
        "rows": state["rows"],
        "skipped": dict(state["skipped"]),
        "actions": dict(state["actions"].most_common()),
        "token_kinds": dict(state["token_kinds"]),
        "pointer_roles": dict(state["pointer_roles"].most_common()),
        "geometry_groups": dict(state["geometry_groups"].most_common()),
        "quality_quarantined_episodes": state["quality_quarantined_episodes"],
        "quality_examples": state["quality_examples"],
    }
    if args.summary:
        write_json(args.summary.resolve(), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if state["rows"] == 0:
        raise SystemExit("No Zero-to-CAD CAD-VLA rows were produced")


if __name__ == "__main__":
    main()
