"""Vocabulary and schema registry for typed CAD-VLA action streams."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Iterable

from cad_foundation.vla.quantization import GeometryGroupSpec
from cad_foundation.vla.schema import (
    SPECIAL_STATIC_TOKENS,
    TokenKind,
    UNK_TOKEN,
    deserialize_tokens,
    entity_type_name,
)


@dataclass
class CADVLAVocabulary:
    static_to_id: dict[str, int]
    pointer_role_to_id: dict[str, int]
    geometry_group_to_id: dict[str, int]
    entity_type_to_id: dict[str, int]
    geometry_specs: dict[str, GeometryGroupSpec]
    pointer_role_allowed_entity_types: dict[str, list[str]]
    static_successors: dict[str, list[str]]
    schema_version: str = "cad_vla_vocab.v2"

    @property
    def id_to_static(self) -> list[str]:
        values = [UNK_TOKEN] * len(self.static_to_id)
        for token, index in self.static_to_id.items():
            values[index] = token
        return values

    @property
    def id_to_pointer_role(self) -> list[str]:
        values = ["UNKNOWN_ROLE"] * len(self.pointer_role_to_id)
        for token, index in self.pointer_role_to_id.items():
            values[index] = token
        return values

    @property
    def id_to_geometry_group(self) -> list[str]:
        values = ["GENERIC"] * len(self.geometry_group_to_id)
        for token, index in self.geometry_group_to_id.items():
            values[index] = token
        return values

    @property
    def id_to_entity_type(self) -> list[str]:
        values = ["unknown"] * len(self.entity_type_to_id)
        for token, index in self.entity_type_to_id.items():
            values[index] = token
        return values

    @property
    def max_geometry_codebook_size(self) -> int:
        return max((spec.codebook_size for spec in self.geometry_specs.values()), default=1)

    def static_id(self, token: str) -> int:
        return self.static_to_id.get(token, self.static_to_id[UNK_TOKEN])

    def role_id(self, role: str) -> int:
        return self.pointer_role_to_id.get(role, 0)

    def group_id(self, group: str) -> int:
        return self.geometry_group_to_id.get(group, self.geometry_group_to_id.get("GENERIC", 0))

    def entity_type_id(self, entity_type: str) -> int:
        return self.entity_type_to_id.get(entity_type_name(entity_type), self.entity_type_to_id.get("unknown", 0))

    def geometry_codebook_size(self, group_id: int) -> int:
        group = self.id_to_geometry_group[int(group_id)]
        return self.geometry_specs[group].codebook_size

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "static_to_id": self.static_to_id,
            "pointer_role_to_id": self.pointer_role_to_id,
            "geometry_group_to_id": self.geometry_group_to_id,
            "entity_type_to_id": self.entity_type_to_id,
            "geometry_specs": {key: asdict(value) for key, value in self.geometry_specs.items()},
            "pointer_role_allowed_entity_types": self.pointer_role_allowed_entity_types,
            "static_successors": self.static_successors,
        }

    @staticmethod
    def from_json(payload: dict[str, Any]) -> "CADVLAVocabulary":
        return CADVLAVocabulary(
            static_to_id={str(k): int(v) for k, v in payload["static_to_id"].items()},
            pointer_role_to_id={str(k): int(v) for k, v in payload["pointer_role_to_id"].items()},
            geometry_group_to_id={str(k): int(v) for k, v in payload["geometry_group_to_id"].items()},
            entity_type_to_id={str(k): int(v) for k, v in payload["entity_type_to_id"].items()},
            geometry_specs={str(k): GeometryGroupSpec.from_json(v) for k, v in payload["geometry_specs"].items()},
            pointer_role_allowed_entity_types={
                str(k): [entity_type_name(item) for item in value]
                for k, value in payload.get("pointer_role_allowed_entity_types", {}).items()
            },
            static_successors={str(k): [str(item) for item in value] for k, value in payload.get("static_successors", {}).items()},
            schema_version=str(payload.get("schema_version", "cad_vla_vocab.v1")),
        )

    @staticmethod
    def load(path: Path) -> "CADVLAVocabulary":
        return CADVLAVocabulary.from_json(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def build_vocabulary(
    manifests: list[Path],
    *,
    min_static_frequency: int = 1,
    max_static_tokens: int = 50000,
    base_vocab: CADVLAVocabulary | None = None,
) -> CADVLAVocabulary:
    static_counts: Counter[str] = Counter(SPECIAL_STATIC_TOKENS)
    role_counts: Counter[str] = Counter({"UNKNOWN_ROLE": 1})
    group_specs: dict[str, GeometryGroupSpec] = {
        "GENERIC": GeometryGroupSpec("GENERIC")
    }
    entity_counts: Counter[str] = Counter({"unknown": 1})
    role_type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    static_successors: dict[str, Counter[str]] = defaultdict(Counter)

    for manifest in manifests:
        for row in load_jsonl(manifest):
            entities = row.get("entities") or []
            local_type_by_id: dict[int, str] = {}
            for entity in entities:
                entity_type = entity_type_name(entity.get("entity_type"))
                entity_counts[entity_type] += 1
                local_type_by_id[int(entity.get("local_id", len(local_type_by_id)))] = entity_type

            sequence = deserialize_tokens(row.get("target_sequence") or [])
            previous_static: str | None = None
            for token in sequence:
                if token.kind is TokenKind.STATIC:
                    value = str(token.value)
                    static_counts[value] += 1
                    if previous_static is not None:
                        static_successors[previous_static][value] += 1
                    previous_static = value
                elif token.kind is TokenKind.POINTER:
                    role = str(token.aux or "UNKNOWN_ROLE")
                    role_counts[role] += 1
                    entity_type = local_type_by_id.get(int(token.value), "unknown")
                    role_type_counts[role][entity_type] += 1
                elif token.kind is TokenKind.GEOMETRY:
                    group = str(token.aux or "GENERIC")
                    metadata = (row.get("geometry_group_specs") or {}).get(group) or {}
                    codebook_size = max(int(metadata.get("codebook_size", int(token.value) + 1)), int(token.value) + 1)
                    existing = group_specs.get(group)
                    if existing is None:
                        group_specs[group] = GeometryGroupSpec(
                            name=group,
                            codebook_size=codebook_size,
                            transform=str(metadata.get("transform", "identity_code")),
                            default_scale=float(metadata.get("default_scale", 1.0)),
                            minimum=metadata.get("minimum"),
                            maximum=metadata.get("maximum"),
                        )
                    elif codebook_size > existing.codebook_size:
                        group_specs[group] = GeometryGroupSpec(
                            name=existing.name,
                            codebook_size=codebook_size,
                            transform=existing.transform,
                            default_scale=existing.default_scale,
                            minimum=existing.minimum,
                            maximum=existing.maximum,
                        )

    required = list(dict.fromkeys(SPECIAL_STATIC_TOKENS))
    candidates = [
        token
        for token, count in static_counts.most_common()
        if token not in required and count >= min_static_frequency
    ]
    if max_static_tokens > 0:
        candidates = candidates[: max(0, max_static_tokens - len(required))]
    static_tokens = required + candidates
    static_to_id = {token: index for index, token in enumerate(static_tokens)}

    role_tokens = ["UNKNOWN_ROLE"] + sorted(token for token in role_counts if token != "UNKNOWN_ROLE")
    pointer_role_to_id = {token: index for index, token in enumerate(role_tokens)}
    group_tokens = ["GENERIC"] + sorted(token for token in group_specs if token != "GENERIC")
    geometry_group_to_id = {token: index for index, token in enumerate(group_tokens)}
    entity_tokens = ["unknown"] + sorted(token for token in entity_counts if token != "unknown")
    entity_type_to_id = {token: index for index, token in enumerate(entity_tokens)}

    role_allowed = {
        role: sorted(counter)
        for role, counter in role_type_counts.items()
        if counter
    }
    successors = {
        token: [candidate for candidate, _ in counter.most_common()]
        for token, counter in static_successors.items()
    }
    discovered = CADVLAVocabulary(
        static_to_id=static_to_id,
        pointer_role_to_id=pointer_role_to_id,
        geometry_group_to_id=geometry_group_to_id,
        entity_type_to_id=entity_type_to_id,
        geometry_specs={group: group_specs[group] for group in group_tokens},
        pointer_role_allowed_entity_types=role_allowed,
        static_successors=successors,
    )
    if base_vocab is None:
        return discovered
    return extend_vocabulary(base_vocab, discovered)


def _append_only_mapping(
    base: dict[str, int],
    discovered: dict[str, int],
) -> dict[str, int]:
    """Keep every existing id stable and append newly discovered symbols."""

    ordered_base = sorted(base, key=base.__getitem__)
    ordered_new = [
        token
        for token in sorted(discovered, key=discovered.__getitem__)
        if token not in base
    ]
    return {token: index for index, token in enumerate(ordered_base + ordered_new)}


def extend_vocabulary(
    base: CADVLAVocabulary,
    discovered: CADVLAVocabulary,
) -> CADVLAVocabulary:
    """Extend a production vocabulary without changing existing token ids.

    Rebuilding a frequency-sorted vocabulary can silently assign an old id to a
    different CAD token.  That is especially damaging when resuming a trained
    policy because the checkpoint still associates each embedding row with the
    old meaning.  Native-IR data therefore uses append-only vocabulary growth.
    """

    static_to_id = _append_only_mapping(base.static_to_id, discovered.static_to_id)
    pointer_role_to_id = _append_only_mapping(
        base.pointer_role_to_id,
        discovered.pointer_role_to_id,
    )
    geometry_group_to_id = _append_only_mapping(
        base.geometry_group_to_id,
        discovered.geometry_group_to_id,
    )
    entity_type_to_id = _append_only_mapping(
        base.entity_type_to_id,
        discovered.entity_type_to_id,
    )

    geometry_specs: dict[str, GeometryGroupSpec] = {}
    for group in sorted(geometry_group_to_id, key=geometry_group_to_id.__getitem__):
        old = base.geometry_specs.get(group)
        new = discovered.geometry_specs.get(group)
        if old is None and new is None:
            raise ValueError(f"Missing geometry specification for group {group}")
        if old is None:
            assert new is not None
            geometry_specs[group] = new
        elif new is None:
            geometry_specs[group] = old
        else:
            geometry_specs[group] = GeometryGroupSpec(
                name=group,
                codebook_size=max(old.codebook_size, new.codebook_size),
                transform=new.transform,
                default_scale=new.default_scale,
                minimum=new.minimum,
                maximum=new.maximum,
            )

    role_allowed: dict[str, list[str]] = {}
    for role in pointer_role_to_id:
        old_types = base.pointer_role_allowed_entity_types.get(role, [])
        new_types = discovered.pointer_role_allowed_entity_types.get(role, [])
        allowed = list(dict.fromkeys([*old_types, *new_types]))
        if allowed:
            role_allowed[role] = allowed

    successors: dict[str, list[str]] = {}
    for token in static_to_id:
        old_values = base.static_successors.get(token, [])
        new_values = discovered.static_successors.get(token, [])
        values = list(dict.fromkeys([*old_values, *new_values]))
        if values:
            successors[token] = values

    return CADVLAVocabulary(
        static_to_id=static_to_id,
        pointer_role_to_id=pointer_role_to_id,
        geometry_group_to_id=geometry_group_to_id,
        entity_type_to_id=entity_type_to_id,
        geometry_specs=geometry_specs,
        pointer_role_allowed_entity_types=role_allowed,
        static_successors=successors,
        schema_version="cad_vla_vocab.v3.append_only",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a CAD-VLA vocabulary from training manifests.")
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-static-frequency", type=int, default=1)
    parser.add_argument("--max-static-tokens", type=int, default=50000)
    parser.add_argument(
        "--base-vocab",
        type=Path,
        help="Preserve all ids from this vocabulary and append newly discovered symbols.",
    )
    args = parser.parse_args()
    base_vocab = CADVLAVocabulary.load(args.base_vocab.resolve()) if args.base_vocab else None
    vocab = build_vocabulary(
        [path.resolve() for path in args.manifest],
        min_static_frequency=args.min_static_frequency,
        max_static_tokens=args.max_static_tokens,
        base_vocab=base_vocab,
    )
    vocab.save(args.out.resolve())
    print(json.dumps({
        "saved_vocab": args.out.resolve().as_posix(),
        "static_tokens": len(vocab.static_to_id),
        "pointer_roles": len(vocab.pointer_role_to_id),
        "geometry_groups": len(vocab.geometry_group_to_id),
        "entity_types": len(vocab.entity_type_to_id),
        "max_geometry_codebook_size": vocab.max_geometry_codebook_size,
        "base_vocab": args.base_vocab.resolve().as_posix() if args.base_vocab else None,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
