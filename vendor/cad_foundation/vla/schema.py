"""Canonical typed action schema for the CAD-VLA training stack.

The policy emits one autoregressive stream, but every target position has one of
three value domains:

* STATIC: fixed CAD/action/grammar vocabulary.
* POINTER: index into the current sample's dynamic entity table.
* GEOMETRY: code index in a typed geometry code stream.

Keeping the domains explicit preserves the single-sequence VLA interface while
avoiding a global vocabulary of sample-local face/profile identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import re
from typing import Any, Iterable


class TokenKind(IntEnum):
    PAD = -1
    STATIC = 0
    POINTER = 1
    GEOMETRY = 2


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
BEGIN_ACTION_TOKEN = "<BEGIN_ACTION>"
END_ACTION_TOKEN = "<END_ACTION>"
BEGIN_LIST_TOKEN = "<BEGIN_LIST>"
END_LIST_TOKEN = "<END_LIST>"
BEGIN_LOOP_TOKEN = "<BEGIN_LOOP>"
END_LOOP_TOKEN = "<END_LOOP>"
BEGIN_CURVE_TOKEN = "<BEGIN_CURVE>"
END_CURVE_TOKEN = "<END_CURVE>"
EMPTY_TOKEN = "<EMPTY>"

SPECIAL_STATIC_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    BEGIN_ACTION_TOKEN,
    END_ACTION_TOKEN,
    BEGIN_LIST_TOKEN,
    END_LIST_TOKEN,
    BEGIN_LOOP_TOKEN,
    END_LOOP_TOKEN,
    BEGIN_CURVE_TOKEN,
    END_CURVE_TOKEN,
    EMPTY_TOKEN,
]


@dataclass(frozen=True)
class SequenceToken:
    kind: TokenKind
    value: str | int
    aux: str | None = None
    raw: Any | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": self.kind.name.lower(),
            "value": self.value,
        }
        if self.aux is not None:
            payload["aux"] = self.aux
        if self.raw is not None:
            payload["raw"] = self.raw
        return payload

    @staticmethod
    def from_json(payload: dict[str, Any]) -> "SequenceToken":
        kind = TokenKind[str(payload["kind"]).upper()]
        return SequenceToken(kind=kind, value=payload["value"], aux=payload.get("aux"), raw=payload.get("raw"))


def static(value: str, *, raw: Any | None = None) -> SequenceToken:
    return SequenceToken(TokenKind.STATIC, canonical_token(value), raw=raw)


def pointer(entity_local_id: int, role: str, *, raw: Any | None = None) -> SequenceToken:
    return SequenceToken(TokenKind.POINTER, int(entity_local_id), canonical_role(role), raw=raw)


def geometry(code: int, group: str, *, raw: Any | None = None) -> SequenceToken:
    return SequenceToken(TokenKind.GEOMETRY, int(code), canonical_group(group), raw=raw)


def pointer_slot_token(role: str) -> str:
    return f"<POINTER_SLOT:{canonical_role(role)}>"


def geometry_slot_token(group: str, field: str | None = None) -> str:
    suffix = canonical_group(group)
    if field:
        suffix += ":" + canonical_name(field)
    return f"<GEOMETRY_SLOT:{suffix}>"


def pointer_role_from_slot_token(value: Any) -> str | None:
    """Return the dynamic pointer role encoded by a static slot token."""
    token = canonical_token(value)
    prefix = "<POINTER_SLOT:"
    if not token.startswith(prefix) or not token.endswith(">"):
        return None
    role = token[len(prefix) : -1]
    return canonical_role(role) if role else None


def geometry_group_from_slot_token(value: Any) -> str | None:
    """Return the geometry group encoded by a static geometry slot token."""
    token = canonical_token(value)
    prefix = "<GEOMETRY_SLOT:"
    if not token.startswith(prefix) or not token.endswith(">"):
        return None
    payload = token[len(prefix) : -1]
    group = payload.split(":", 1)[0]
    return canonical_group(group) if group else None


def geometry_slot_parts(value: Any) -> tuple[str, str | None] | None:
    """Decode the typed group and optional field carried by a geometry slot."""

    token = canonical_token(value)
    prefix = "<GEOMETRY_SLOT:"
    if not token.startswith(prefix) or not token.endswith(">"):
        return None
    payload = token[len(prefix) : -1]
    group, separator, field = payload.partition(":")
    if not group:
        return None
    return canonical_group(group), canonical_name(field) if separator and field else None


def action_token(name: str) -> str:
    return f"<ACTION:{canonical_name(name)}>"


def key_token(name: str) -> str:
    return f"<KEY:{canonical_name(name)}>"


def enum_token(name: str, value: Any) -> str:
    return f"<ENUM:{canonical_name(name)}={canonical_name(value)}>"


def count_token(name: str, value: int) -> str:
    """Encode a non-negative structural cardinality as a static token."""

    count = int(value)
    if count < 0:
        raise ValueError(f"Structural count must be non-negative, got {count}")
    return f"<COUNT:{canonical_name(name)}={count}>"


def count_from_token(value: Any) -> tuple[str, int] | None:
    """Decode ``<COUNT:NAME=N>`` without relying on target-side metadata."""

    token = canonical_token(value)
    match = re.fullmatch(r"<COUNT:([^=<>]+)=([0-9]+)>", token)
    if match is None:
        return None
    return canonical_name(match.group(1)), int(match.group(2))


def dataset_token(name: str) -> str:
    return f"<DATASET:{canonical_name(name)}>"


def task_token(name: str) -> str:
    return f"<TASK:{canonical_name(name)}>"


def entity_type_name(value: Any) -> str:
    text = str(value or "unknown").strip().lower()
    text = re.sub(r"[^a-z0-9_:+.-]+", "_", text)
    return text[:96] or "unknown"


def canonical_name(value: Any) -> str:
    text = str(value if value is not None else "none").strip()
    text = text.replace("<", "").replace(">", "")
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9_:+./=-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return (text or "NONE")[:160].upper()


def canonical_token(value: Any) -> str:
    text = str(value)
    if text.startswith("<") and text.endswith(">"):
        inner = text[1:-1]
        return f"<{canonical_name(inner)}>"
    return f"<{canonical_name(text)}>"


def canonical_role(value: Any) -> str:
    return canonical_name(value)


def canonical_group(value: Any) -> str:
    return canonical_name(value)


def serialize_tokens(tokens: Iterable[SequenceToken]) -> list[dict[str, Any]]:
    return [token.to_json() for token in tokens]


def deserialize_tokens(tokens: Iterable[dict[str, Any]]) -> list[SequenceToken]:
    return [SequenceToken.from_json(token) for token in tokens]


def validate_sequence(tokens: list[SequenceToken]) -> None:
    if not tokens:
        raise ValueError("Action sequence is empty")
    if tokens[0].kind is not TokenKind.STATIC or tokens[0].value != BOS_TOKEN:
        raise ValueError("Action sequence must start with <BOS>")
    if tokens[-1].kind is not TokenKind.STATIC or tokens[-1].value != EOS_TOKEN:
        raise ValueError("Action sequence must end with <EOS>")
    for index, token in enumerate(tokens):
        if token.kind is TokenKind.POINTER:
            if token.aux is None:
                raise ValueError(f"Pointer token at position {index} is missing a role")
            if int(token.value) < 0:
                raise ValueError(f"Pointer token at position {index} has a negative local id")
        elif token.kind is TokenKind.GEOMETRY:
            if token.aux is None:
                raise ValueError(f"Geometry token at position {index} is missing a group")
            if int(token.value) < 0:
                raise ValueError(f"Geometry token at position {index} has a negative code")
