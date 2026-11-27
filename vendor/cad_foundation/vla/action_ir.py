"""Canonical executable action representation for CAD-VLA.

The autoregressive policy intentionally predicts three token domains.  This
module turns that typed stream into one kernel-neutral action object before a
FreeCAD/CadQuery adapter sees it.  Keeping the compiler boundary explicit is
important: sample-local pointer ids, scalar codes, and FSQ codes are training
representations, not CAD API arguments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from pathlib import Path
from typing import Any, Iterable

import torch
import yaml

from cad_foundation.models.typed_fsq_geometry import TypedFSQGeometryTokenizer
from cad_foundation.training.train_typed_fsq_geometry_tokenizer import build_tokenizer
from cad_foundation.vla.quantization import TypedScalarQuantizer
from cad_foundation.vla.schema import (
    SequenceToken,
    TokenKind,
    canonical_name,
    count_from_token,
)


_ACTION_RE = re.compile(r"^<ACTION:(.+)>$")
_DATASET_RE = re.compile(r"^<DATASET:(.+)>$")
_TASK_RE = re.compile(r"^<TASK:(.+)>$")
_ENUM_RE = re.compile(r"^<ENUM:([^=]+)=(.*)>$")
_KEY_RE = re.compile(r"^<KEY:(.+)>$")
_POINTER_SLOT_RE = re.compile(r"^<POINTER_SLOT:(.+)>$")
_GEOMETRY_SLOT_RE = re.compile(r"^<GEOMETRY_SLOT:([^:>]+)(?::(.*))?>$")
_TRAILING_INDEX_RE = re.compile(r"(?:_|\[)(\d+)\]?$", re.IGNORECASE)


@dataclass
class EntityReference:
    role: str
    local_id: int
    stable_id: str | None = None
    entity_type: str | None = None
    parent_stable_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GeometryArgument:
    group: str
    field: str
    code: int
    coarse_value: float | None = None
    refined_value: float | None = None
    scale: float | None = None
    fsq_position: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def value(self) -> float | None:
        return self.refined_value if self.refined_value is not None else self.coarse_value


@dataclass
class CanonicalActionIR:
    action: str
    dataset: str = "unknown"
    task: str = "next_action"
    enums: dict[str, Any] = field(default_factory=dict)
    pointers: dict[str, list[EntityReference]] = field(default_factory=dict)
    geometry: list[GeometryArgument] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    raw_tokens: list[dict[str, Any]] = field(default_factory=list)
    policy_log_probability: float = 0.0
    learned_value: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema: str = "cad_vla.canonical_action_ir.v1"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "CanonicalActionIR":
        pointers = {
            str(role): [EntityReference(**item) for item in values]
            for role, values in (payload.get("pointers") or {}).items()
        }
        geometry = [GeometryArgument(**item) for item in payload.get("geometry") or []]
        known = {
            "action", "dataset", "task", "enums", "pointers", "geometry",
            "attributes", "raw_tokens", "policy_log_probability", "learned_value",
            "metadata", "schema",
        }
        kwargs = {key: value for key, value in payload.items() if key in known}
        kwargs["pointers"] = pointers
        kwargs["geometry"] = geometry
        attributes = dict(kwargs.get("attributes") or {})
        legacy_counts = attributes.get("structure_counts")
        if isinstance(legacy_counts, dict):
            attributes["structure_counts"] = [
                {"name": str(name).lower(), "value": int(value)}
                for name, value in legacy_counts.items()
            ]
        kwargs["attributes"] = attributes
        return cls(**kwargs)

    def geometry_by_field(self) -> dict[str, GeometryArgument]:
        return {item.field: item for item in self.geometry}

    def pointer_values(self, role: str) -> list[EntityReference]:
        return self.pointers.get(canonical_name(role), [])


def _entity_lookup(entities: Iterable[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {
        int(entity.get("local_id", index)): entity
        for index, entity in enumerate(entities)
    }


def _slot_index(field_name: str) -> int | None:
    match = _TRAILING_INDEX_RE.search(field_name)
    return int(match.group(1)) if match else None


def parse_action_tokens(
    tokens: Iterable[SequenceToken],
    *,
    entities: Iterable[dict[str, Any]] = (),
    quantizer: TypedScalarQuantizer | None = None,
    scalar_residuals: dict[int, float] | None = None,
    policy_log_probability: float = 0.0,
    learned_value: float | None = None,
) -> CanonicalActionIR:
    """Parse one complete typed stream into a canonical action.

    ``scalar_residuals`` is keyed by the token index in the full BOS-to-EOS
    sequence.  Values are expressed in quantization-bin units, so a residual of
    one moves the decoded scalar by one local code-bin width.
    """

    quantizer = quantizer or TypedScalarQuantizer()
    scalar_residuals = scalar_residuals or {}
    sequence = list(tokens)
    lookup = _entity_lookup(entities)
    action = "unknown"
    dataset = "unknown"
    task = "next_action"
    enums: dict[str, Any] = {}
    attributes: dict[str, Any] = {}
    pointers: dict[str, list[EntityReference]] = {}
    geometry_args: list[GeometryArgument] = []
    pending_pointer: str | None = None
    pending_geometry: tuple[str, str] | None = None
    pending_key: str | None = None

    for token_index, token in enumerate(sequence):
        if token.kind is TokenKind.STATIC:
            value = str(token.value)
            if parsed_count := count_from_token(value):
                count_name, count_value = parsed_count
                attributes.setdefault("structure_counts", []).append(
                    {"name": count_name.lower(), "value": count_value}
                )
            elif match := _ACTION_RE.match(value):
                action = match.group(1).lower()
            elif match := _DATASET_RE.match(value):
                dataset = match.group(1).lower()
            elif match := _TASK_RE.match(value):
                task = match.group(1).lower()
            elif match := _ENUM_RE.match(value):
                key = match.group(1).lower()
                enum_value = match.group(2)
                enums[key] = enum_value
                if pending_key == key:
                    pending_key = None
            elif match := _KEY_RE.match(value):
                pending_key = match.group(1).lower()
            elif match := _POINTER_SLOT_RE.match(value):
                pending_pointer = canonical_name(match.group(1))
            elif match := _GEOMETRY_SLOT_RE.match(value):
                group = canonical_name(match.group(1))
                field_name = str(match.group(2) or group).lower()
                pending_geometry = (group, field_name)
            continue

        if token.kind is TokenKind.POINTER:
            role = canonical_name(token.aux or pending_pointer or pending_key or "UNKNOWN_REF")
            local_id = int(token.value)
            entity = lookup.get(local_id, {})
            pointers.setdefault(role, []).append(
                EntityReference(
                    role=role,
                    local_id=local_id,
                    stable_id=str(entity.get("stable_id")) if entity.get("stable_id") is not None else None,
                    entity_type=str(entity.get("entity_type")) if entity.get("entity_type") is not None else None,
                    parent_stable_id=(
                        str(entity.get("parent_stable_id"))
                        if entity.get("parent_stable_id") is not None
                        else None
                    ),
                    metadata=dict(entity.get("metadata") or {}),
                )
            )
            pending_pointer = None
            continue

        if token.kind is TokenKind.GEOMETRY:
            group = canonical_name(token.aux or (pending_geometry or ("GENERIC", ""))[0])
            field_name = (pending_geometry or (group, group))[1]
            code = int(token.value)
            raw = dict(token.raw) if isinstance(token.raw, dict) else {}
            scale = raw.get("scale")
            coarse: float | None = None
            refined: float | None = None
            is_joint_fsq = group.startswith("JOINT_") or raw.get("tokenizer") == "joint_typed_fsq_v7"
            spec = quantizer.spec(group)
            if is_joint_fsq:
                raw_value = raw.get("value")
                if raw_value is not None and math.isfinite(float(raw_value)):
                    # Demonstration rows retain exact values. Generated rows are
                    # decoded later by JointTypedFSQValueDecoder in the compiler.
                    refined = float(raw_value)
            elif spec.transform != "identity_code":
                coarse = quantizer.decode(code, group, scale=scale)
                residual = float(scalar_residuals.get(token_index, 0.0))
                raw_value = raw.get("value")
                if raw_value is not None and math.isfinite(float(raw_value)):
                    # Demonstration tokens retain the exact scalar. Generated
                    # tokens do not carry this field and therefore use the
                    # coarse code plus the learned residual below.
                    refined = float(raw_value)
                elif residual:
                    lower = quantizer.decode(max(code - 1, 0), group, scale=scale)
                    upper = quantizer.decode(min(code + 1, spec.codebook_size - 1), group, scale=scale)
                    width = max(abs(upper - lower) * 0.5, 1.0e-8)
                    refined = coarse + residual * width
                    if spec.transform == "angle":
                        refined = math.atan2(math.sin(refined), math.cos(refined))
            position = raw.get("fsq_position")
            if position is None and spec.transform == "identity_code":
                local = _slot_index(field_name)
                offsets = {
                    "FUSION_EXECUTION": 0,
                    "FUSION_PLANE": 1,
                    "FUSION_BBOX": 3,
                    "FUSION_CURVE": 4,
                }
                if local is not None and group in offsets:
                    position = offsets[group] + local
            geometry_args.append(
                GeometryArgument(
                    group=group,
                    field=field_name,
                    code=code,
                    coarse_value=coarse,
                    refined_value=refined,
                    scale=float(scale) if scale is not None else None,
                    fsq_position=int(position) if position is not None else None,
                    metadata=raw,
                )
            )
            pending_geometry = None

    return CanonicalActionIR(
        action=action,
        dataset=dataset,
        task=task,
        enums=enums,
        pointers=pointers,
        geometry=geometry_args,
        attributes=attributes,
        raw_tokens=[token.to_json() for token in sequence],
        policy_log_probability=float(policy_log_probability),
        learned_value=learned_value,
    )


class TypedFSQDecoder:
    """Frozen target-side FSQ decoder used by the action compiler."""

    def __init__(
        self,
        tokenizer: TypedFSQGeometryTokenizer,
        *,
        curve_vocab: dict[str, dict[str, int]],
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.tokenizer = tokenizer.to(self.device).eval()
        for parameter in self.tokenizer.parameters():
            parameter.requires_grad_(False)
        self.curve_vocab = curve_vocab

    @classmethod
    def load(
        cls,
        *,
        config_path: Path,
        checkpoint_path: Path,
        device: torch.device | str = "cpu",
    ) -> "TypedFSQDecoder":
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        curve_vocab = checkpoint.get("curve_vocab")
        if not isinstance(curve_vocab, dict):
            raise ValueError("FSQ checkpoint is missing curve_vocab")
        tokenizer = build_tokenizer(config, curve_vocab)
        state = checkpoint.get("tokenizer") or checkpoint.get("model")
        if not isinstance(state, dict):
            raise ValueError("FSQ checkpoint is missing tokenizer state_dict")
        tokenizer.load_state_dict(state, strict=True)
        return cls(tokenizer, curve_vocab=curve_vocab, device=device)

    def _curve_type_id(self, name: str) -> int:
        key = str(name or "<none>")
        mapping = self.curve_vocab.get("profile_curve_type") or {}
        if key in mapping:
            return int(mapping[key])
        lower = key.lower()
        aliases = {
            "line": "Line3D",
            "circle": "Circle3D",
            "arc": "Arc3D",
            "ellipse": "Ellipse3D",
        }
        alias = aliases.get(lower, key)
        return int(mapping.get(alias, mapping.get("<none>", 0)))

    @torch.no_grad()
    def decode(
        self,
        action_ir: CanonicalActionIR,
        *,
        curve_types: list[str] | None = None,
        curve_valid: list[bool] | None = None,
    ) -> dict[str, Any]:
        layout = self.tokenizer.layout
        indices = torch.zeros((1, layout.total_tokens), dtype=torch.long, device=self.device)
        present = torch.zeros_like(indices, dtype=torch.bool)
        for argument in action_ir.geometry:
            if argument.fsq_position is None:
                continue
            position = int(argument.fsq_position)
            if 0 <= position < layout.total_tokens:
                indices[0, position] = int(argument.code)
                present[0, position] = True

        types = list(curve_types or action_ir.metadata.get("curve_types") or [])
        valid = list(curve_valid or action_ir.metadata.get("curve_valid") or [])
        type_ids = torch.zeros((1, layout.curve_slots), dtype=torch.long, device=self.device)
        valid_mask = torch.zeros((1, layout.curve_slots), dtype=torch.bool, device=self.device)
        for index in range(layout.curve_slots):
            name = types[index] if index < len(types) else "<none>"
            type_ids[0, index] = self._curve_type_id(name)
            active_codes = present[0, layout.curve_slice.start + index * layout.curve_tokens_per_slot:
                                   layout.curve_slice.start + (index + 1) * layout.curve_tokens_per_slot].any()
            valid_mask[0, index] = bool(valid[index]) if index < len(valid) else bool(active_codes.item())

        decoded = self.tokenizer.decode_indices(
            indices,
            curve_type_ids=type_ids,
            curve_valid_mask=valid_mask,
        )
        return {
            key: value[0].detach().cpu().float().tolist()
            for key, value in decoded.items()
            if isinstance(value, torch.Tensor)
        } | {
            "token_mask": present[0].detach().cpu().tolist(),
            "curve_type_ids": type_ids[0].detach().cpu().tolist(),
            "curve_valid": valid_mask[0].detach().cpu().tolist(),
        }


def curve_metadata_from_enums(action_ir: CanonicalActionIR) -> tuple[list[str], list[bool], list[int], list[str]]:
    """Extract generated curve type/loop metadata from indexed enum keys."""

    rows: dict[int, dict[str, Any]] = {}
    # canonical_name() turns ``CURVE[3]`` into ``CURVE_3_``. Accept both the
    # human-facing and canonical token spellings so old/new manifests compile.
    pattern = re.compile(
        r"SKETCH\.CURVE(?:\[(\d+)]|_(\d+)_?)\.(TYPE|LOOP_ID|OUTER)",
        re.IGNORECASE,
    )
    for key, value in action_ir.enums.items():
        match = pattern.fullmatch(key)
        if not match:
            continue
        index = int(match.group(1) if match.group(1) is not None else match.group(2))
        rows.setdefault(index, {})[match.group(3).lower()] = value
    if not rows:
        return [], [], [], []
    last = max(rows)
    types: list[str] = []
    valid: list[bool] = []
    loops: list[int] = []
    outer: list[str] = []
    for index in range(last + 1):
        row = rows.get(index, {})
        curve_type = str(row.get("type", "<none>"))
        types.append(curve_type)
        valid.append(curve_type.lower() not in {"<none>", "none", "invalid"})
        try:
            loops.append(int(row.get("loop_id", 0)))
        except (TypeError, ValueError):
            loops.append(0)
        outer.append(str(row.get("outer", "outer" if loops[-1] == 0 else "inner")))
    return types, valid, loops, outer
