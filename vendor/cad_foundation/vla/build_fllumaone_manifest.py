"""Build generic typed CAD-VLA steps from FllumaOne feature trees.

The adapter intentionally follows the released canonical feature tree instead
of hard-coding all operation labels.  Operation and key names become static
tokens, references to already-created features become dynamic pointers, and
finite numeric arguments become typed geometry codes.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable

from cad_foundation.vla.builders_common import (
    add_enum,
    add_pointer,
    add_quantized_numeric,
    entity_index,
    finish_sequence,
    make_entity,
    make_sequence_prefix,
    manifest_stats,
)
from cad_foundation.vla.io import flatten_numeric_values, iter_jsonl, load_json, resolve_path, write_json, write_jsonl
from cad_foundation.vla.quantization import TypedScalarQuantizer
from cad_foundation.vla.schema import BEGIN_LIST_TOKEN, END_LIST_TOKEN, key_token, static


_SKIP_KEYS = {
    "id",
    "name",
    "type",
    "op",
    "rebuild_order",
    "validation",
    "validation_report",
    "topology_audit",
    "output_topology",
    "mesh",
    "shape",
    "brep",
}
_REFERENCE_WORDS = {
    "ref",
    "reference",
    "dependency",
    "dependencies",
    "selector",
    "source",
    "target",
    "tool",
    "parent",
    "profile",
    "sketch",
    "feature",
    "face",
    "edge",
    "body",
    "axis",
    "plane",
}


def feature_sort_key(feature: dict[str, Any]) -> tuple[int, str]:
    try:
        order = int(feature.get("rebuild_order"))
    except Exception:
        order = 10**9
    return order, str(feature.get("id") or feature.get("name") or "")


def feature_id(feature: dict[str, Any], index: int) -> str:
    return str(feature.get("id") or feature.get("name") or f"feature_{index:04d}")


def feature_op(feature: dict[str, Any]) -> str:
    return str(feature.get("op") or ("OP_" + str(feature.get("type") or "unknown").upper()))


def sample_dirs(dataset_root: Path, split: str) -> list[Path]:
    split_path = dataset_root / "splits" / f"{split}.txt"
    if split_path.exists():
        rows = []
        for line in split_path.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if item:
                rows.append(dataset_root / item)
        return rows
    return sorted(dataset_root.glob("shard_*/*"))


def descriptions_for_sample(sample_dir: Path) -> str:
    descriptions_path = sample_dir / "text" / "descriptions.json"
    if descriptions_path.exists():
        payload = load_json(descriptions_path)
        instructions = payload.get("instruction_variants") or []
        if instructions:
            first = instructions[0]
            if isinstance(first, dict) and first.get("input"):
                return str(first["input"])
            return str(first)
        captions = payload.get("caption_variants") or []
        if captions:
            return str(captions[0])
    llm_path = sample_dir / "text" / "llm_descriptions.jsonl"
    if llm_path.exists():
        for row in iter_jsonl(llm_path):
            for key in ("user_prompt", "prompt", "caption", "technical_description"):
                if row.get(key):
                    return str(row[key])
    return f"Reconstruct the editable CAD model {sample_dir.name}."


def _numeric_summary(feature: dict[str, Any], index: int) -> list[float]:
    values = [numeric for _, numeric in flatten_numeric_values(feature)]
    finite = [value for value in values if math.isfinite(value)]
    if finite:
        mean = sum(finite) / len(finite)
        abs_mean = sum(abs(value) for value in finite) / len(finite)
        maximum = max(finite)
        minimum = min(finite)
    else:
        mean = abs_mean = maximum = minimum = 0.0
    dependencies = feature.get("dependencies") or []
    if not isinstance(dependencies, list):
        dependencies = [dependencies]
    return [
        math.log1p(index),
        math.log1p(len(finite)),
        math.asinh(mean),
        math.asinh(abs_mean),
        math.asinh(maximum),
        math.asinh(minimum),
        math.log1p(len(dependencies)),
    ]


def build_entities(features: list[dict[str, Any]], prefix_count: int) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for plane, normal in (
        ("PLANE_XY", (0.0, 0.0, 1.0)),
        ("PLANE_XZ", (0.0, 1.0, 0.0)),
        ("PLANE_YZ", (1.0, 0.0, 0.0)),
    ):
        entities.append(
            make_entity(
                local_id=len(entities),
                stable_id=plane,
                entity_type="construction_plane",
                source="canonical",
                numeric_features=[0.0, *normal],
            )
        )
    for index, feature in enumerate(features[:prefix_count]):
        stable = feature_id(feature, index)
        op = feature_op(feature)
        entities.append(
            make_entity(
                local_id=len(entities),
                stable_id=stable,
                entity_type=f"feature:{op.lower()}",
                source="flluma_history",
                numeric_features=_numeric_summary(feature, index),
                metadata={
                    "feature_index": index,
                    "operation": op,
                    "semantic_type": feature.get("semantic_type"),
                    "role": feature.get("role"),
                },
            )
        )
    return entities


def _path_is_reference(path: str) -> bool:
    lowered = path.lower().replace("[", ".").replace("]", ".")
    words = {word for word in lowered.replace("-", "_").split(".") for word in word.split("_") if word}
    return bool(words & _REFERENCE_WORDS)


def _pointer_role(path: str) -> str:
    return "FLLUMA_REF:" + path.replace("[", ".").replace("]", "").upper()


def _serialize_value(
    *,
    tokens: list,
    value: Any,
    path: str,
    entities_by_id: dict[str, int],
    quantizer: TypedScalarQuantizer,
    numeric_scale: float,
    depth: int = 0,
) -> None:
    if depth > 12:
        return
    if isinstance(value, dict):
        for key in sorted(value):
            if str(key).lower() in _SKIP_KEYS:
                continue
            child_path = f"{path}.{key}" if path else str(key)
            tokens.append(static(key_token(child_path)))
            _serialize_value(
                tokens=tokens,
                value=value[key],
                path=child_path,
                entities_by_id=entities_by_id,
                quantizer=quantizer,
                numeric_scale=numeric_scale,
                depth=depth + 1,
            )
        return
    if isinstance(value, list):
        tokens.append(static(BEGIN_LIST_TOKEN))
        for index, child in enumerate(value):
            _serialize_value(
                tokens=tokens,
                value=child,
                path=f"{path}[{index}]",
                entities_by_id=entities_by_id,
                quantizer=quantizer,
                numeric_scale=numeric_scale,
                depth=depth + 1,
            )
        tokens.append(static(END_LIST_TOKEN))
        return
    if isinstance(value, bool) or value is None:
        add_enum(tokens, path, value)
        return
    if isinstance(value, str):
        if value in entities_by_id and _path_is_reference(path):
            add_pointer(
                tokens,
                role=_pointer_role(path),
                target_local_id=entities_by_id[value],
                raw=value,
            )
        else:
            add_enum(tokens, path, value)
        return
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric):
            add_quantized_numeric(
                tokens,
                quantizer=quantizer,
                field=path,
                value=numeric,
                scale=numeric_scale,
            )
        return
    add_enum(tokens, path, str(value))


def _state_id(sample_id: str, prefix_count: int, total: int) -> str | None:
    if prefix_count <= 0:
        return None
    return sample_id if prefix_count == total else f"{sample_id}_{prefix_count:04d}"


def _state_asset(
    sample_id: str | None,
    state_rows: dict[str, dict[str, Any]],
    brep_root: Path | None,
) -> dict[str, Any]:
    if sample_id is None:
        return {"sample_id": None, "point_path": None, "step_path": None, "brep_graph_path": None}
    state = state_rows.get(sample_id) or {}
    brep = None
    if brep_root is not None:
        candidate = brep_root / f"{sample_id}.pt"
        if candidate.exists():
            brep = candidate.as_posix()
    return {
        "sample_id": sample_id,
        "point_path": state.get("point_path"),
        "step_path": state.get("step_path"),
        "brep_graph_path": brep,
        "obj_path": state.get("obj_path"),
    }


def build_rows(
    *,
    dataset_root: Path,
    state_manifest: Path,
    split: str,
    brep_root: Path | None,
    limit: int,
    max_target_tokens: int,
) -> list[dict[str, Any]]:
    state_rows = {str(row["sample_id"]): row for row in iter_jsonl(state_manifest)}
    quantizer = TypedScalarQuantizer()
    rows_out: list[dict[str, Any]] = []
    dirs = sample_dirs(dataset_root, split)
    if limit > 0:
        dirs = dirs[:limit]
    for sample_dir in dirs:
        tree_path = sample_dir / "feature_tree.json"
        if not tree_path.exists():
            continue
        tree = load_json(tree_path)
        sample_id = str(tree.get("sample_id") or sample_dir.name)
        features = sorted(list(tree.get("features") or []), key=feature_sort_key)
        if not features:
            continue
        instruction = descriptions_for_sample(sample_dir)
        history_static: list[str] = []
        numeric_scale = 10.0
        metadata_path = sample_dir / "metadata.json"
        if metadata_path.exists():
            metadata = load_json(metadata_path)
            bbox = metadata.get("bbox") or metadata.get("bounding_box") or {}
            if isinstance(bbox, dict):
                sizes = [
                    value
                    for key, value in bbox.items()
                    if "size" in str(key).lower() and isinstance(value, (int, float))
                ]
                if sizes:
                    numeric_scale = max(max(abs(float(value)) for value in sizes), 1.0e-3)
        for target_index, feature in enumerate(features):
            current_prefix = target_index
            next_prefix = target_index + 1
            entities = build_entities(features, current_prefix)
            index = entity_index(entities)
            op = feature_op(feature)
            tokens = make_sequence_prefix("fllumaone", "next_action", op)
            _serialize_value(
                tokens=tokens,
                value=feature,
                path="feature",
                entities_by_id=index,
                quantizer=quantizer,
                numeric_scale=numeric_scale,
            )
            finish_sequence(tokens)
            if len(tokens) > max_target_tokens:
                continue
            current_id = _state_id(sample_id, current_prefix, len(features))
            next_id = _state_id(sample_id, next_prefix, len(features))
            goal_id = sample_id
            rows_out.append(
                {
                    "schema": "cad_vla.step.v1",
                    "dataset": "fllumaone",
                    "sample_id": f"{sample_id}::{target_index:04d}",
                    "episode_id": sample_id,
                    "split": split,
                    "step_index": target_index,
                    "instruction": instruction,
                    "current": _state_asset(current_id, state_rows, brep_root),
                    "next": _state_asset(next_id, state_rows, brep_root),
                    "goal": _state_asset(goal_id, state_rows, brep_root),
                    "history_static_tokens": list(history_static),
                    "entities": entities,
                    "target_sequence": [token.to_json() for token in tokens],
                    "target_ir": {
                        "action": op,
                        "feature_id": feature_id(feature, target_index),
                        "raw_feature": feature,
                    },
                    "geometry_group_specs": quantizer.metadata(),
                }
            )
            history_static.extend([f"<ACTION:{op.upper()}>", "<END_ACTION>"])
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FllumaOne CAD-VLA manifests.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--state-manifest", type=Path, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--brep-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-target-tokens", type=int, default=384)
    args = parser.parse_args()
    rows = build_rows(
        dataset_root=args.dataset_root.resolve(),
        state_manifest=args.state_manifest.resolve(),
        split=args.split,
        brep_root=args.brep_root.resolve() if args.brep_root else None,
        limit=max(0, args.limit),
        max_target_tokens=max(16, args.max_target_tokens),
    )
    count = write_jsonl(args.out.resolve(), rows)
    summary = manifest_stats(rows)
    summary["saved_manifest"] = args.out.resolve().as_posix()
    if args.summary:
        write_json(args.summary.resolve(), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if count == 0:
        raise SystemExit("No FllumaOne CAD-VLA rows were produced")


if __name__ == "__main__":
    main()
