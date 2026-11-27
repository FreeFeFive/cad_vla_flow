"""Compile canonical CAD-VLA actions into executor-facing CAD commands."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from cad_foundation.vla.action_ir import (
    CanonicalActionIR,
    TypedFSQDecoder,
    curve_metadata_from_enums,
)
from cad_foundation.models.joint_typed_fsq import JointTypedFSQValueDecoder
from cad_foundation.vla.native_ir import FreeCADNativeAction
from cad_foundation.vla.refinement import (
    DEFAULT_REFINEMENT_LAYOUT,
    denormalize_structured_values,
)


def _canonical_curve_type(value: str) -> str:
    normalized = str(value).strip().lower().replace("_", "")
    if normalized in {"line", "line3d"}:
        return "Line3D"
    if normalized in {"circle", "circle3d"}:
        return "Circle3D"
    if normalized in {"arc", "arc3d"}:
        return "Arc3D"
    if normalized in {"ellipse", "ellipse3d"}:
        return "Ellipse3D"
    return str(value)


def _point3(origin: list[float], axis_u: list[float], axis_v: list[float], xy: list[float]) -> dict[str, float]:
    return {
        "x": float(origin[0] + xy[0] * axis_u[0] + xy[1] * axis_v[0]),
        "y": float(origin[1] + xy[0] * axis_u[1] + xy[1] * axis_v[1]),
        "z": float(origin[2] + xy[0] * axis_u[2] + xy[1] * axis_v[2]),
    }


def _vector3(value: list[float]) -> dict[str, float]:
    norm = math.sqrt(sum(float(item) ** 2 for item in value))
    if norm < 1.0e-8:
        value = [0.0, 0.0, 1.0]
        norm = 1.0
    return {"x": value[0] / norm, "y": value[1] / norm, "z": value[2] / norm}


def _declared_counts(action_ir: CanonicalActionIR, name: str) -> list[int]:
    expected = str(name).lower()
    return [
        int(item["value"])
        for item in action_ir.attributes.get("structure_counts") or []
        if str(item.get("name", "")).lower() == expected
    ]


def _fusion_enum(value: Any, default: str) -> str:
    normalized = str(value or default).strip().lower().replace("_", "")
    aliases = {
        "cutfeatureoperation": "CutFeatureOperation",
        "joinfeatureoperation": "JoinFeatureOperation",
        "newbodyfeatureoperation": "NewBodyFeatureOperation",
        "intersectfeatureoperation": "IntersectFeatureOperation",
        "onesidefeatureextenttype": "OneSideFeatureExtentType",
        "symmetricfeatureextenttype": "SymmetricFeatureExtentType",
        "twosidesfeatureextenttype": "TwoSidesFeatureExtentType",
        "distanceextenttype": "DistanceExtentType",
        "distanceextentdefinition": "DistanceExtentDefinition",
        "profileplanestartdefinition": "ProfilePlaneStartDefinition",
        "profileplaneextenttype": "ProfilePlaneExtentType",
        "none": "None",
    }
    return aliases.get(normalized, str(value or default))


@dataclass
class CompiledCADAction:
    action: str
    cad_action: dict[str, Any]
    profile_specs: list[dict[str, Any]] = field(default_factory=list)
    referenced_entities: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    native_action: dict[str, Any] = field(default_factory=dict)
    schema: str = "cad_vla.compiled_action.v2"

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "action": self.action,
            "cad_action": self.cad_action,
            "profile_specs": self.profile_specs,
            "referenced_entities": self.referenced_entities,
            "diagnostics": self.diagnostics,
            "native_action": self.native_action,
        }


class CADActionCompiler:
    """Deterministic compiler from model IR to a kernel-neutral command."""

    def __init__(
        self,
        fsq_decoder: TypedFSQDecoder | None = None,
        joint_fsq_decoder: JointTypedFSQValueDecoder | None = None,
        max_extrude_profile_refs: int | None = None,
    ) -> None:
        self.fsq_decoder = fsq_decoder
        self.joint_fsq_decoder = joint_fsq_decoder
        self.max_extrude_profile_refs = (
            None
            if max_extrude_profile_refs is None
            else max(1, int(max_extrude_profile_refs))
        )

    def _decode_joint_scalars(self, action_ir: CanonicalActionIR, geometry_scale: float | None) -> None:
        if self.joint_fsq_decoder is None:
            return
        for argument in action_ir.geometry:
            if not argument.group.startswith("JOINT_") or argument.value is not None:
                continue
            argument.coarse_value = self.joint_fsq_decoder.decode(
                group=argument.group,
                field=argument.field,
                code=argument.code,
                scale=argument.scale if argument.scale is not None else geometry_scale,
            )

    def _decoded_structured_geometry(
        self,
        action_ir: CanonicalActionIR,
        structured_refinement: list[float] | None,
        structured_mask: list[bool] | None,
        structured_source: str | None,
    ) -> dict[str, Any]:
        curve_types, curve_valid, loop_ids, outer = curve_metadata_from_enums(action_ir)
        action_ir.metadata.update({
            "curve_types": curve_types,
            "curve_valid": curve_valid,
            "curve_loop_ids": loop_ids,
            "curve_outer": outer,
        })
        if structured_refinement is not None:
            layout = DEFAULT_REFINEMENT_LAYOUT
            scales = layout.default_scales()
            values = list(structured_refinement[: layout.total_dim])
            values.extend([0.0] * (layout.total_dim - len(values)))
            decoded = denormalize_structured_values(values, scales)
            mask = list(structured_mask or [True] * layout.total_dim)
            mask.extend([False] * (layout.total_dim - len(mask)))
            curves = []
            flat = decoded[layout.curve_slice]
            for index in range(layout.curve_slots):
                start = index * layout.curve_dim
                curves.append(flat[start:start + layout.curve_dim])
            return {
                "sketch": decoded[layout.sketch_slice],
                "bbox_local": decoded[layout.bbox_slice],
                "curve_params_local": curves,
                "curve_valid": [
                    bool(curve_valid[index]) if index < len(curve_valid) else any(
                        mask[layout.curve_slice.start + index * layout.curve_dim:
                             layout.curve_slice.start + (index + 1) * layout.curve_dim]
                    )
                    for index in range(layout.curve_slots)
                ],
                "source": structured_source or "structured_refinement",
            }
        if self.fsq_decoder is not None and any(item.group.startswith("FUSION_") for item in action_ir.geometry):
            decoded = self.fsq_decoder.decode(
                action_ir,
                curve_types=curve_types,
                curve_valid=curve_valid,
            )
            decoded["source"] = "typed_fsq"
            return decoded
        return {"source": "typed_scalar"}

    @staticmethod
    def _profile_specs(
        action_ir: CanonicalActionIR,
        decoded: dict[str, Any],
    ) -> list[dict[str, Any]]:
        curve_types, curve_valid, loop_ids, outer = curve_metadata_from_enums(action_ir)
        sketch = decoded.get("sketch") or [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        curve_params = decoded.get("curve_params_local") or []
        valid = decoded.get("curve_valid") or curve_valid
        origin = [float(value) for value in sketch[:3]]
        normal = [float(value) for value in sketch[3:6]]
        axis_u = [float(value) for value in sketch[6:9]]
        axis_v = [float(value) for value in sketch[9:12]]
        loops: dict[int, dict[str, Any]] = {}
        for index, params in enumerate(curve_params):
            if index >= len(curve_types):
                break
            if index < len(valid) and not bool(valid[index]):
                continue
            curve_type = _canonical_curve_type(curve_types[index])
            if curve_type not in {"Line3D", "Circle3D", "Arc3D"}:
                continue
            values = [float(value) for value in params]
            if len(values) < 7:
                continue
            loop_id = int(loop_ids[index]) if index < len(loop_ids) else 0
            loop = loops.setdefault(
                loop_id,
                {
                    "loop_id": loop_id,
                    "is_outer": str(outer[index] if index < len(outer) else "outer").lower() == "outer",
                    "profile_curves": [],
                },
            )
            curve: dict[str, Any] = {
                "type": curve_type,
                "normal": _vector3(normal),
                "start_point": _point3(origin, axis_u, axis_v, values[0:2]),
                "end_point": _point3(origin, axis_u, axis_v, values[2:4]),
                "center_point": _point3(origin, axis_u, axis_v, values[4:6]),
                "radius": max(float(values[6]), 1.0e-6),
                "loop_id": loop_id,
                "outer": "outer" if loop["is_outer"] else "inner",
            }
            loop["profile_curves"].append(curve)
        ordered = [loops[key] for key in sorted(loops)]
        if ordered and not any(loop["is_outer"] for loop in ordered):
            ordered[0]["is_outer"] = True
        if not ordered:
            return []
        return [{
            "profile_id": "generated_profile_0",
            "sketch_id": "generated_sketch_0",
            "source": decoded.get("source", "generated"),
            "reference_plane": {
                "origin": {"x": origin[0], "y": origin[1], "z": origin[2]},
                "normal": _vector3(normal),
            },
            "transform": {
                "origin": {"x": origin[0], "y": origin[1], "z": origin[2]},
                "x_axis": _vector3(axis_u),
                "y_axis": _vector3(axis_v),
                "z_axis": _vector3(normal),
            },
            "loops": ordered,
        }]

    @staticmethod
    def _scalar_fields(action_ir: CanonicalActionIR) -> dict[str, float]:
        return {
            item.field.lower(): float(item.value)
            for item in action_ir.geometry
            if item.value is not None
        }

    @staticmethod
    def _pointer_ids(action_ir: CanonicalActionIR, *roles: str) -> list[str]:
        values: list[str] = []
        for role in roles:
            for reference in action_ir.pointer_values(role):
                if reference.stable_id is not None:
                    values.append(str(reference.stable_id))
        return list(dict.fromkeys(values))

    def compile(
        self,
        action_ir: CanonicalActionIR,
        *,
        structured_refinement: list[float] | None = None,
        structured_mask: list[bool] | None = None,
        structured_source: str | None = None,
        geometry_scale: float | None = None,
    ) -> CompiledCADAction:
        self._decode_joint_scalars(action_ir, geometry_scale)
        action = action_ir.action.lower()
        scalars = self._scalar_fields(action_ir)
        references = [
            reference.stable_id
            for values in action_ir.pointers.values()
            for reference in values
            if reference.stable_id is not None
        ]
        decoded = self._decoded_structured_geometry(
            action_ir,
            structured_refinement,
            structured_mask,
            structured_source,
        )
        profile_specs = self._profile_specs(action_ir, decoded) if action in {
            "create_sketch_profile", "sketch", "create_sketch"
        } else []

        if action in {"create_sketch_profile", "sketch", "create_sketch"}:
            compiled_loop_count = sum(len(profile.get("loops") or []) for profile in profile_specs)
            compiled_curve_count = sum(
                len(loop.get("profile_curves") or [])
                for profile in profile_specs
                for loop in profile.get("loops") or []
            )
            declared_loop_counts = (
                _declared_counts(action_ir, "sketch.loops")
                or _declared_counts(action_ir, "sketch.loop_count")
            )
            declared_curve_counts = (
                _declared_counts(action_ir, "sketch.curve_count")
                or _declared_counts(action_ir, "sketch.curves")
            )
            loop_consistent = not declared_loop_counts or declared_loop_counts[-1] == compiled_loop_count
            curve_consistent = not declared_curve_counts or declared_curve_counts[-1] == compiled_curve_count
            structure_diagnostics = {
                "declared": list(action_ir.attributes.get("structure_counts") or []),
                "compiled_profile_count": len(profile_specs),
                "compiled_loop_count": compiled_loop_count,
                "compiled_curve_count": compiled_curve_count,
                "loop_count_consistent": loop_consistent,
                "curve_count_consistent": curve_consistent,
                "structure_consistent": loop_consistent and curve_consistent,
            }
            cad_action = {
                "action_type": "SketchFeature",
                "operation": "CreateSketchProfile",
                "profile": {"curves": [
                    curve
                    for profile in profile_specs
                    for loop in profile.get("loops") or []
                    for curve in loop.get("profile_curves") or []
                ]},
            }
            native_contract = FreeCADNativeAction(
                action="create_sketch_profile",
                operation="CreateSketchProfile",
                support_refs=self._pointer_ids(action_ir, "SKETCH_SUPPORT_REF", "SUPPORT_REF"),
                body_selection="AUTO_INTERSECT",
                result_handle_policy=str(
                    action_ir.enums.get("output_handle_policy", "REGISTER_NEW_ENTITIES")
                ),
                attributes={
                    "profile_count": len(profile_specs),
                    "loop_count": compiled_loop_count,
                    "curve_count": compiled_curve_count,
                },
            )
            return CompiledCADAction(
                action,
                cad_action,
                profile_specs,
                references,
                {
                    "geometry_source": decoded.get("source"),
                    **structure_diagnostics,
                },
                native_contract.to_json(),
            )

        if action == "extrude":
            raw_profile_refs = action_ir.pointer_values("EXTRUDE_PROFILE_REF")
            all_profile_refs = []
            seen_profile_refs: set[tuple[str | None, int]] = set()
            for reference in raw_profile_refs:
                key = (reference.stable_id, int(reference.local_id))
                if key in seen_profile_refs:
                    continue
                seen_profile_refs.add(key)
                all_profile_refs.append(reference)
            profile_refs = (
                all_profile_refs
                if self.max_extrude_profile_refs is None
                else all_profile_refs[: self.max_extrude_profile_refs]
            )
            clipped_profile_refs = max(0, len(all_profile_refs) - len(profile_refs))
            sketch_refs = list(dict.fromkeys(
                reference.parent_stable_id
                for reference in profile_refs
                if reference.parent_stable_id
            ))
            distance = scalars.get("extrude.distance_one", scalars.get("extrude.distance", 1.0))
            taper = scalars.get("extrude.taper_angle_one", 0.0)
            distance_two = scalars.get("extrude.distance_two", 0.0)
            taper_two = scalars.get("extrude.taper_angle_two", 0.0)
            start_offset = scalars.get("extrude.start_offset", 0.0)
            cad_action = {
                "action_type": "ExtrudeFeature",
                "operation": _fusion_enum(action_ir.enums.get("operation"), "NewBodyFeatureOperation"),
                "extent_type": _fusion_enum(action_ir.enums.get("extent_type"), "DistanceExtentType"),
                "start_extent_type": _fusion_enum(
                    action_ir.enums.get("start_extent_type"),
                    "ProfilePlaneStartDefinition",
                ),
                "extent_one_type": _fusion_enum(action_ir.enums.get("extent_one_type"), "DistanceExtentDefinition"),
                "extent_two_type": _fusion_enum(action_ir.enums.get("extent_two_type"), "None"),
                "profile_refs": [reference.stable_id for reference in profile_refs if reference.stable_id],
                "sketch_refs": sketch_refs,
                "extent_one": {
                    "distance": {"value": float(distance)},
                    "taper_angle": {"value": float(taper)},
                },
                "extent_two": {
                    "distance": {"value": float(distance_two)},
                    "taper_angle": {"value": float(taper_two)},
                },
                "start_extent": {"offset": {"value": float(start_offset)}},
            }
            operation = cad_action["operation"]
            target_body_refs = self._pointer_ids(
                action_ir,
                "EXTRUDE_TARGET_BODY_REF",
                "TARGET_BODY_REF",
                "BOOLEAN_TARGET_BODY_REF",
                "ACTIVE_BODY_REF",
            )
            requested_selection = str(action_ir.enums.get("body_selection") or "").upper()
            if "newbody" in operation.lower():
                body_selection = "NEW_BODY"
            elif target_body_refs:
                body_selection = "EXPLICIT"
            elif requested_selection in {"ALL_BODIES", "AUTO_INTERSECT"}:
                body_selection = requested_selection
            else:
                # Fusion reconstruction rows do not expose a reliable input
                # target-body id.  Intersecting current solids is the only
                # deterministic inference-safe fallback.
                body_selection = "AUTO_INTERSECT"
            direction = str(action_ir.enums.get("extrude_direction") or "").upper()
            if not direction:
                extent_key = str(cad_action["extent_type"]).lower()
                direction = "SYMMETRIC" if "symmetric" in extent_key else (
                    "TWO_SIDES" if str(cad_action["extent_two_type"]).lower() != "none" else "POSITIVE"
                )
            native_contract = FreeCADNativeAction(
                action="extrude",
                operation=operation,
                profile_refs=[reference.stable_id for reference in profile_refs if reference.stable_id],
                target_body_refs=target_body_refs,
                body_selection=body_selection,
                extent={
                    "kind": cad_action["extent_type"],
                    "direction": direction,
                    "distance_one": float(distance),
                    "distance_two": float(distance_two),
                    "taper_angle_one": float(taper),
                    "taper_angle_two": float(taper_two),
                    "start_offset": float(start_offset),
                    "unit": "dataset_length",
                },
                result_handle_policy=str(
                    action_ir.enums.get("result_handle_policy", "REGISTER_EXECUTOR_OUTPUT")
                ),
            )
            return CompiledCADAction(
                action,
                cad_action,
                [],
                references,
                {
                    "geometry_source": decoded.get("source"),
                    "structure_counts": list(action_ir.attributes.get("structure_counts") or []),
                    "profile_ref_count": len(all_profile_refs),
                    "raw_profile_ref_count": len(raw_profile_refs),
                    "duplicate_profile_refs": len(raw_profile_refs) - len(all_profile_refs),
                    "compiled_profile_ref_count": len(profile_refs),
                    "clipped_profile_refs": clipped_profile_refs,
                    "profile_refs_clipped": clipped_profile_refs > 0,
                    "profile_ref_limit": self.max_extrude_profile_refs,
                    "body_selection": body_selection,
                    "target_body_ref_count": len(target_body_refs),
                    "native_contract_valid": not native_contract.validation_errors(),
                    "native_contract_errors": native_contract.validation_errors(),
                },
                native_contract.to_json(),
            )

        # Generic actions from Zero-to-CAD/FllumaOne preserve their typed
        # arguments for a registry-based executor adapter.
        cad_action = {
            "action_type": action,
            "operation": action_ir.enums.get("operation", action),
            "enums": dict(action_ir.enums),
            "parameters": scalars,
            "references": {
                role: [reference.stable_id or reference.local_id for reference in values]
                for role, values in action_ir.pointers.items()
            },
        }
        return CompiledCADAction(
            action,
            cad_action,
            [],
            references,
            {
                "geometry_source": decoded.get("source"),
                "structure_counts": list(action_ir.attributes.get("structure_counts") or []),
            },
            {},
        )
