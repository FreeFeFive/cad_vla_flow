"""FreeCAD-native action contracts and stable entity handles.

The policy token stream is intentionally sample-local.  This module owns the
runtime identity layer that survives one executor step and turns model
pointers into concrete FreeCAD document objects or BRep sub-elements.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Iterable


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_]+")


def freecad_object_name(value: Any, *, fallback: str = "Entity") -> str:
    """Return a deterministic FreeCAD-safe object name."""

    text = _SAFE_NAME_RE.sub("_", str(value or fallback)).strip("_")
    if not text:
        text = fallback
    if text[0].isdigit():
        text = f"{fallback}_{text}"
    return text[:96]


@dataclass(frozen=True)
class NativeEntityHandle:
    """Stable semantic id mapped to one FreeCAD object/sub-element."""

    stable_id: str
    entity_type: str
    object_name: str
    document_id: str = "CADVLA"
    subelement: str | None = None
    parent_stable_id: str | None = None
    source: str = "runtime"
    metadata: dict[str, Any] = field(default_factory=dict)
    schema: str = "cad_vla.freecad_entity_handle.v1"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "NativeEntityHandle":
        known = {
            "stable_id", "entity_type", "object_name", "document_id",
            "subelement", "parent_stable_id", "source", "metadata", "schema",
        }
        return cls(**{key: value for key, value in payload.items() if key in known})


@dataclass
class NativeEntityRegistry:
    """Serializable stable-id registry shared by compiler and executor."""

    handles: dict[str, NativeEntityHandle] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)
    schema: str = "cad_vla.freecad_entity_registry.v1"

    def clone(self) -> "NativeEntityRegistry":
        return NativeEntityRegistry.from_json(self.to_json())

    def register(
        self,
        handle: NativeEntityHandle,
        *,
        aliases: Iterable[str] = (),
        replace: bool = False,
    ) -> NativeEntityHandle:
        stable_id = str(handle.stable_id)
        previous = self.handles.get(stable_id)
        if previous is not None and previous != handle and not replace:
            raise ValueError(f"Native entity handle already registered: {stable_id}")
        self.handles[stable_id] = handle
        for alias in aliases:
            alias_key = str(alias)
            if alias_key:
                self.aliases[alias_key] = stable_id
        return handle

    def resolve(self, stable_id: Any) -> NativeEntityHandle | None:
        key = str(stable_id)
        key = self.aliases.get(key, key)
        return self.handles.get(key)

    def allocate(
        self,
        entity_type: str,
        *,
        stable_id: str | None = None,
        object_prefix: str | None = None,
        parent_stable_id: str | None = None,
        source: str = "generated",
        metadata: dict[str, Any] | None = None,
    ) -> NativeEntityHandle:
        kind = str(entity_type or "entity").strip().lower()
        index = int(self.counters.get(kind, 0))
        self.counters[kind] = index + 1
        semantic_id = stable_id or f"generated::{kind}:{index:04d}"
        prefix = object_prefix or kind.title().replace("_", "")
        handle = NativeEntityHandle(
            stable_id=semantic_id,
            entity_type=kind,
            object_name=freecad_object_name(f"{prefix}_{index:04d}"),
            parent_stable_id=parent_stable_id,
            source=source,
            metadata=dict(metadata or {}),
        )
        return self.register(handle)

    def update(self, handles: Iterable[dict[str, Any] | NativeEntityHandle]) -> None:
        for value in handles:
            handle = value if isinstance(value, NativeEntityHandle) else NativeEntityHandle.from_json(value)
            self.register(handle, replace=True)

    def retain_active(
        self,
        stable_ids: Iterable[str],
        *,
        entity_types: Iterable[str],
    ) -> None:
        """Remove stale runtime handles for replace-on-execution entity types."""

        active = {str(value) for value in stable_ids}
        replaceable = {str(value).lower() for value in entity_types}
        removed = {
            stable_id
            for stable_id, handle in self.handles.items()
            if handle.entity_type.lower() in replaceable and stable_id not in active
        }
        for stable_id in removed:
            self.handles.pop(stable_id, None)
        self.aliases = {
            alias: stable_id
            for alias, stable_id in self.aliases.items()
            if stable_id not in removed
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "handles": [
                self.handles[key].to_json()
                for key in sorted(self.handles)
            ],
            "aliases": dict(sorted(self.aliases.items())),
            "counters": dict(self.counters),
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any] | None) -> "NativeEntityRegistry":
        payload = payload or {}
        values = payload.get("handles") or []
        if isinstance(values, dict):
            values = list(values.values())
        registry = cls(
            aliases={str(key): str(value) for key, value in (payload.get("aliases") or {}).items()},
            counters={str(key): int(value) for key, value in (payload.get("counters") or {}).items()},
        )
        registry.update(value for value in values if isinstance(value, dict))
        return registry

    @classmethod
    def from_entities(cls, entities: Iterable[dict[str, Any]]) -> "NativeEntityRegistry":
        registry = cls()
        type_counts: dict[str, int] = {}
        for entity in entities:
            stable_id = entity.get("stable_id")
            if stable_id is None:
                continue
            entity_type = str(entity.get("entity_type") or "entity").lower()
            metadata = dict(entity.get("metadata") or {})
            native = metadata.get("native_handle")
            if isinstance(native, dict):
                payload = dict(native)
                payload.setdefault("stable_id", str(stable_id))
                payload.setdefault("entity_type", entity_type)
                payload.setdefault("object_name", freecad_object_name(stable_id))
                registry.register(NativeEntityHandle.from_json(payload), replace=True)
                continue

            index = type_counts.get(entity_type, 0)
            type_counts[entity_type] = index + 1
            subelement = None
            object_name = freecad_object_name(stable_id)
            handle_metadata = {"local_id": entity.get("local_id")}
            if entity_type == "body":
                object_name = f"Body_{index:04d}"
                handle_metadata["solid_index"] = index
            elif entity_type in {"face", "planar_face", "cylindrical_face"}:
                object_name = "CurrentState"
                subelement = f"Face{index + 1}"
                handle_metadata["face_index"] = index
            elif entity_type == "edge":
                object_name = "CurrentState"
                subelement = f"Edge{index + 1}"
                handle_metadata["edge_index"] = index
            registry.register(
                NativeEntityHandle(
                    stable_id=str(stable_id),
                    entity_type=entity_type,
                    object_name=object_name,
                    subelement=subelement,
                    parent_stable_id=(
                        str(entity["parent_stable_id"])
                        if entity.get("parent_stable_id") is not None
                        else None
                    ),
                    source=str(entity.get("source") or "manifest"),
                    metadata=handle_metadata,
                ),
                replace=True,
            )
        registry.counters.update({key: max(registry.counters.get(key, 0), value) for key, value in type_counts.items()})
        return registry


@dataclass
class FreeCADNativeAction:
    """Executor-complete semantic contract produced by the deterministic compiler."""

    action: str
    operation: str | None = None
    profile_refs: list[str] = field(default_factory=list)
    support_refs: list[str] = field(default_factory=list)
    target_body_refs: list[str] = field(default_factory=list)
    body_selection: str = "AUTO_INTERSECT"
    extent: dict[str, Any] = field(default_factory=dict)
    result_handle_policy: str = "REGISTER_EXECUTOR_OUTPUT"
    attributes: dict[str, Any] = field(default_factory=dict)
    schema: str = "cad_vla.freecad_native_action.v1"

    def validation_errors(self) -> list[str]:
        errors: list[str] = []
        action = str(self.action).lower()
        operation = str(self.operation or "").lower()
        selection = str(self.body_selection or "").upper()
        if action == "extrude" and not self.profile_refs:
            errors.append("missing_profile_ref")
        if action == "extrude" and selection == "EXPLICIT" and not self.target_body_refs:
            errors.append("missing_explicit_target_body")
        if "newbody" in operation and selection != "NEW_BODY":
            errors.append("new_body_requires_new_body_selection")
        if selection not in {"NEW_BODY", "EXPLICIT", "AUTO_INTERSECT", "ALL_BODIES"}:
            errors.append("unsupported_body_selection")
        return errors

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["validation_errors"] = self.validation_errors()
        payload["valid"] = not payload["validation_errors"]
        return payload
