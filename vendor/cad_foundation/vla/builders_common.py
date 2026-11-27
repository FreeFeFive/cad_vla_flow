"""Shared helpers for building canonical CAD-VLA manifests."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable

from cad_foundation.data.cad_geometry_quality import require_number
from cad_foundation.vla.quantization import TypedScalarQuantizer, infer_geometry_group
from cad_foundation.vla.schema import (
    BEGIN_ACTION_TOKEN,
    BEGIN_LIST_TOKEN,
    BOS_TOKEN,
    END_ACTION_TOKEN,
    END_LIST_TOKEN,
    EOS_TOKEN,
    SequenceToken,
    action_token,
    dataset_token,
    enum_token,
    geometry,
    geometry_slot_token,
    count_token,
    key_token,
    pointer,
    pointer_slot_token,
    static,
    task_token,
    validate_sequence,
)


ENTITY_FEATURE_DIM = 32


def pad_features(values: Iterable[float], dim: int = ENTITY_FEATURE_DIM) -> list[float]:
    features = [
        require_number(value, location=f"entity.numeric_features[{index}]")
        for index, value in enumerate(values)
    ]
    if len(features) >= dim:
        return features[:dim]
    return features + [0.0] * (dim - len(features))


def make_entity(
    *,
    local_id: int,
    stable_id: str,
    entity_type: str,
    source: str,
    numeric_features: Iterable[float] = (),
    parent_stable_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "local_id": int(local_id),
        "stable_id": str(stable_id),
        "entity_type": str(entity_type).lower(),
        "source": str(source).lower(),
        "numeric_features": pad_features(numeric_features),
        "parent_stable_id": parent_stable_id,
        "metadata": metadata or {},
    }


def entity_index(entities: list[dict[str, Any]]) -> dict[str, int]:
    return {str(entity["stable_id"]): int(entity["local_id"]) for entity in entities}


def make_sequence_prefix(dataset: str, task: str, action: str) -> list[SequenceToken]:
    return [
        static(BOS_TOKEN),
        static(dataset_token(dataset)),
        static(task_token(task)),
        static(BEGIN_ACTION_TOKEN),
        static(action_token(action)),
    ]


def finish_sequence(tokens: list[SequenceToken]) -> list[SequenceToken]:
    tokens.extend([static(END_ACTION_TOKEN), static(EOS_TOKEN)])
    validate_sequence(tokens)
    return tokens


def add_enum(tokens: list[SequenceToken], key: str, value: Any) -> None:
    tokens.append(static(key_token(key)))
    tokens.append(static(enum_token(key, value)))


def add_count(tokens: list[SequenceToken], key: str, value: int) -> None:
    tokens.append(static(key_token(key)))
    tokens.append(static(count_token(key, value)))


def add_pointer(
    tokens: list[SequenceToken],
    *,
    role: str,
    target_local_id: int,
    raw: Any | None = None,
) -> None:
    tokens.append(static(pointer_slot_token(role)))
    tokens.append(pointer(target_local_id, role, raw=raw))


def add_pointer_list(
    tokens: list[SequenceToken],
    *,
    role: str,
    target_local_ids: Iterable[int],
    raw: Any | None = None,
) -> None:
    # Pointer lists are sets in the executable CAD IR. Stable de-duplication
    # prevents contradictory supervision and gives generation a precise count.
    values = list(dict.fromkeys(int(value) for value in target_local_ids))
    tokens.append(static(key_token(role)))
    tokens.append(static(count_token(f"pointer.{role}", len(values))))
    tokens.append(static(BEGIN_LIST_TOKEN))
    for target in values:
        add_pointer(tokens, role=role, target_local_id=target, raw=raw)
    tokens.append(static(END_LIST_TOKEN))


def add_geometry_code(
    tokens: list[SequenceToken],
    *,
    group: str,
    code: int,
    field: str,
    raw: Any | None = None,
) -> None:
    tokens.append(static(geometry_slot_token(group, field)))
    tokens.append(geometry(code, group, raw=raw))


def add_quantized_numeric(
    tokens: list[SequenceToken],
    *,
    quantizer: TypedScalarQuantizer,
    field: str,
    value: float,
    scale: float | None = None,
    group: str | None = None,
    raw_field: str | None = None,
) -> tuple[str, int]:
    selected_group = group or infer_geometry_group(field, value)
    code = quantizer.encode(value, selected_group, scale=scale)
    add_geometry_code(
        tokens,
        group=selected_group,
        code=code,
        field=field,
        raw={"field": raw_field or field, "value": value, "scale": scale},
    )
    return selected_group, code


def manifest_stats(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    datasets: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    pointer_roles: Counter[str] = Counter()
    geometry_groups: Counter[str] = Counter()
    geometry_tokenizers: Counter[str] = Counter()
    candidate_counts: list[int] = []
    row_count = 0
    for row in rows:
        row_count += 1
        datasets[str(row.get("dataset"))] += 1
        actions[str((row.get("target_ir") or {}).get("action"))] += 1
        candidate_counts.append(len(row.get("entities") or []))
        geometry_tokenizers[str((row.get("geometry_tokenizer") or {}).get("mode", "unknown"))] += 1
        for token in row.get("target_sequence") or []:
            kind = str(token.get("kind"))
            kinds[kind] += 1
            if kind == "pointer":
                pointer_roles[str(token.get("aux"))] += 1
            elif kind == "geometry":
                geometry_groups[str(token.get("aux"))] += 1
    return {
        "rows": row_count,
        "datasets": dict(datasets),
        "actions": dict(actions),
        "token_kinds": dict(kinds),
        "pointer_roles": dict(pointer_roles),
        "geometry_groups": dict(geometry_groups),
        "geometry_tokenizers": dict(geometry_tokenizers),
        "candidate_entities_mean": sum(candidate_counts) / max(row_count, 1),
        "candidate_entities_max": max(candidate_counts, default=0),
    }


def load_jsonl_by_key(path: Path, key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if key in row:
                out[str(row[key])] = row
    return out
