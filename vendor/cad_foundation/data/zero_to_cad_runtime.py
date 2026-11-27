"""Execute Zero-to-CAD programs and capture executable intermediate states.

The released Zero-to-CAD rows contain executable CadQuery source and a final
STEP model, but no intermediate geometry.  This module instruments CadQuery
method calls in the source AST.  Every successful solid-producing operation is
then exported as STEP and as a deterministic surface point cloud.

CadQuery is imported lazily so manifest conversion and unit tests can run in a
normal PyTorch environment.  Actual trajectory export must run in an isolated
environment that provides ``cadquery``.
"""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
from pathlib import Path
import traceback
from typing import Any, Iterable

import numpy as np

from cad_foundation.data.cad_geometry_quality import (
    DEFAULT_MAX_ABS_COORDINATE,
    DataQualityError,
    DataQualityIssue,
    inspect_number,
    require_number,
)


# Methods are intentionally divided by semantics.  Only known CadQuery calls
# are rewritten, so similarly named methods on arbitrary user classes are not
# intercepted unless they are part of the supported CAD vocabulary.
CONTEXT_METHODS = {
    "Workplane",
    "Sketch",
    "newObject",
    "end",
    "tag",
    "workplane",
    "workplaneFromTagged",
    "copyWorkplane",
    "transformed",
}
SELECTION_METHODS = {
    "all",
    "first",
    "item",
    "last",
    "faces",
    "edges",
    "vertices",
    "solids",
    "shells",
    "wires",
    "objects",
    "filter",
}
SKETCH_METHODS = {
    "center",
    "move",
    "moveTo",
    "line",
    "lineTo",
    "hLine",
    "hLineTo",
    "vLine",
    "vLineTo",
    "polarLine",
    "polarLineTo",
    "polyline",
    "spline",
    "parametricCurve",
    "threePointArc",
    "sagittaArc",
    "radiusArc",
    "tangentArcPoint",
    "ellipseArc",
    "rect",
    "circle",
    "ellipse",
    "polygon",
    "slot2D",
    "slot",
    "close",
    "wire",
    "offset2D",
    "pushPoints",
    "rarray",
    "polarArray",
    "eachpoint",
    "placeSketch",
}
PRIMITIVE_METHODS = {
    "box",
    "sphere",
    "cylinder",
    "wedge",
    "makeBox",
    "makeCylinder",
    "makeCone",
    "makeSphere",
    "makeTorus",
}
FEATURE_METHODS = {
    *PRIMITIVE_METHODS,
    "extrude",
    "twistExtrude",
    "revolve",
    "sweep",
    "loft",
    "hole",
    "cboreHole",
    "cskHole",
    "cutBlind",
    "cutThruAll",
    "fillet",
    "chamfer",
    "shell",
    "cut",
    "union",
    "intersect",
    "combine",
    "add",
    "split",
    "mirror",
    "translate",
    "rotate",
}
TRACEABLE_METHODS = CONTEXT_METHODS | SELECTION_METHODS | SKETCH_METHODS | FEATURE_METHODS

BOOLEAN_METHODS = {"cut", "union", "intersect", "combine", "add"}
EDGE_POINTER_METHODS = {"fillet", "chamfer"}
FACE_POINTER_METHODS = {"shell", "hole", "cboreHole", "cskHole", "cutBlind", "cutThruAll"}
PROFILE_METHODS = {"extrude", "twistExtrude", "revolve", "sweep", "loft"}


def json_safe(value: Any, *, depth: int = 0) -> Any:
    """Convert runtime CadQuery arguments to compact JSON values."""

    if depth > 8:
        return "<MAX_DEPTH>"
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        return value if math.isfinite(numeric) else str(value)
    if isinstance(value, dict):
        return {
            str(key): json_safe(child, depth=depth + 1)
            for key, child in list(value.items())[:128]
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(child, depth=depth + 1) for child in list(value)[:256]]
    if hasattr(value, "toTuple"):
        try:
            return [float(item) for item in value.toTuple()]
        except Exception:
            pass
    # CadQuery objects and OCCT shapes are intentionally represented by type;
    # serializing their internals can make a single trace hundreds of MB.
    module = type(value).__module__.lower()
    if "cadquery" in module or "ocp" in module:
        return {"runtime_type": f"{type(value).__module__}.{type(value).__name__}"}
    text = repr(value)
    return text[:512]


def named_call_arguments(
    receiver: Any,
    method: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Bind runtime values to CadQuery parameter names when introspection allows."""

    try:
        signature = inspect.signature(getattr(receiver, method))
        bound = signature.bind_partial(*args, **kwargs)
        return {str(name): json_safe(value) for name, value in bound.arguments.items()}
    except Exception:
        payload = {f"arg_{index}": json_safe(value) for index, value in enumerate(args)}
        payload.update({str(name): json_safe(value) for name, value in kwargs.items()})
        return payload


class CadQueryCallInstrumenter(ast.NodeTransformer):
    """Rewrite supported ``receiver.method(...)`` calls through the tracer."""

    def __init__(self, source: str) -> None:
        self.source = source

    def visit_Call(self, node: ast.Call) -> ast.AST:  # noqa: N802 - AST API
        node = self.generic_visit(node)
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            return node
        method = node.func.attr
        if method not in TRACEABLE_METHODS:
            return node
        source_text = ast.get_source_segment(self.source, node) or method
        kwargs = ast.Dict(
            keys=[ast.Constant(keyword.arg) if keyword.arg is not None else None for keyword in node.keywords],
            values=[keyword.value for keyword in node.keywords],
        )
        rewritten = ast.Call(
            func=ast.Attribute(value=ast.Name(id="__zcad_trace__", ctx=ast.Load()), attr="invoke", ctx=ast.Load()),
            args=[
                node.func.value,
                ast.Constant(method),
                ast.Tuple(elts=node.args, ctx=ast.Load()),
                kwargs,
                ast.Constant(getattr(node, "lineno", -1)),
                ast.Constant(getattr(node, "col_offset", -1)),
                ast.Constant(source_text[:2048]),
            ],
            keywords=[],
        )
        return ast.copy_location(rewritten, node)


def instrument_source(source: str) -> ast.Module:
    tree = ast.parse(source, filename="<zero-to-cad>", mode="exec")
    tree = CadQueryCallInstrumenter(source).visit(tree)
    ast.fix_missing_locations(tree)
    return tree


def _shape_type(shape: Any) -> str:
    try:
        return str(shape.ShapeType()).lower()
    except Exception:
        return type(shape).__name__.lower()


def _is_same(left: Any, right: Any) -> bool:
    if left is right:
        return True
    try:
        return bool(left.isSame(right))
    except Exception:
        return False


def _deduplicate_shapes(shapes: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for shape in shapes:
        if shape is None or any(_is_same(shape, current) for current in out):
            continue
        out.append(shape)
    return out


def _expand_shape(shape: Any) -> list[Any]:
    shape_type = _shape_type(shape)
    if shape_type == "solid":
        return [shape]
    for name in ("Solids", "solids"):
        method = getattr(shape, name, None)
        if callable(method):
            try:
                values = list(method())
                if values:
                    return values
            except Exception:
                pass
    return []


def extract_solids(value: Any, *, include_parent: bool = True) -> list[Any]:
    """Extract unique CadQuery solids from a Workplane, Shape, or collection."""

    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return _deduplicate_shapes(
            shape for child in value for shape in extract_solids(child, include_parent=include_parent)
        )
    solids: list[Any] = []
    if hasattr(value, "vals"):
        try:
            for item in value.vals():
                solids.extend(_expand_shape(item))
        except Exception:
            pass
    solids.extend(_expand_shape(value))
    if not solids and include_parent and hasattr(value, "findSolid"):
        try:
            solids.extend(_expand_shape(value.findSolid(searchStack=True, searchParents=True)))
        except TypeError:
            try:
                solids.extend(_expand_shape(value.findSolid()))
            except Exception:
                pass
        except Exception:
            pass
    return _deduplicate_shapes(solids)


def selected_shapes(value: Any) -> list[Any]:
    if value is None or not hasattr(value, "vals"):
        return []
    try:
        return _deduplicate_shapes(value.vals())
    except Exception:
        return []


def _bbox_values(
    shape: Any,
    *,
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
) -> tuple[list[float], list[float]]:
    try:
        bbox = shape.BoundingBox()
    except Exception as exc:
        raise DataQualityError(
            DataQualityIssue(
                "bbox_unavailable",
                "shape.BoundingBox",
                f"CAD kernel could not compute a usable bounding box: {exc}",
            )
        ) from exc
    names = ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")
    values = [
        require_number(
            getattr(bbox, name),
            location=f"shape.bbox.{name}",
            absolute_limit=max_abs_coordinate,
        )
        for name in names
    ]
    low, high = values[:3], values[3:]
    for axis, (minimum, maximum) in enumerate(zip(low, high)):
        if minimum > maximum:
            raise DataQualityError(
                DataQualityIssue(
                    "inverted_bbox",
                    f"shape.bbox.axis[{axis}]",
                    "bounding-box minimum is greater than maximum",
                    value=[minimum, maximum],
                )
            )
    return low, high


def _shape_measure(
    shape: Any,
    name: str,
    *,
    max_abs_coordinate: float,
) -> float:
    raw = getattr(shape, name, None)
    if raw is None:
        return 0.0
    try:
        value = float(raw() if callable(raw) else raw)
    except Exception as exc:
        raise DataQualityError(
            DataQualityIssue(
                "measure_unavailable",
                f"shape.{name}",
                f"CAD kernel could not compute {name}: {exc}",
            )
        ) from exc
    power = {"Length": 1, "Area": 2, "Volume": 3}.get(name, 1)
    limit = max(float(max_abs_coordinate), 1.0) ** power
    issue = inspect_number(
        value,
        location=f"shape.{name}",
        absolute_limit=limit,
        require_float32=False,
    )
    if issue is not None:
        raise DataQualityError(
            DataQualityIssue(
                f"invalid_{name.lower()}",
                issue.location,
                issue.message,
                issue.value,
                issue.limit,
            )
        )
    if value < 0.0:
        raise DataQualityError(
            DataQualityIssue(
                f"negative_{name.lower()}",
                f"shape.{name}",
                f"{name} must be non-negative",
                value=value,
            )
        )
    return value


def validate_shape_geometry(
    shape: Any,
    *,
    location: str = "shape",
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
) -> dict[str, Any]:
    """Validate a CadQuery shape before exporting it or deriving model inputs."""

    if shape is None:
        raise DataQualityError(DataQualityIssue("missing_shape", location, "shape is None"))
    validity = getattr(shape, "isValid", None)
    if callable(validity):
        try:
            valid = bool(validity())
        except Exception as exc:
            raise DataQualityError(
                DataQualityIssue(
                    "shape_validity_unavailable",
                    f"{location}.isValid",
                    f"CAD kernel validity check failed: {exc}",
                )
            ) from exc
        if not valid:
            raise DataQualityError(
                DataQualityIssue("invalid_shape", location, "CAD kernel marked the shape invalid")
            )
    low, high = _bbox_values(shape, max_abs_coordinate=max_abs_coordinate)
    size = [maximum - minimum for minimum, maximum in zip(low, high)]
    volume = _shape_measure(shape, "Volume", max_abs_coordinate=max_abs_coordinate)
    bbox_volume = math.prod(size)
    if volume > 0.0 and bbox_volume <= 0.0:
        raise DataQualityError(
            DataQualityIssue(
                "volume_without_bbox_extent",
                location,
                "shape has positive volume but a degenerate bounding box",
                value={"volume": volume, "bbox_size": size},
            )
        )
    if bbox_volume > 0.0 and volume > bbox_volume * 1.0e6:
        raise DataQualityError(
            DataQualityIssue(
                "volume_bbox_mismatch",
                location,
                "shape volume is implausibly larger than its bounding box",
                value=volume,
                limit=bbox_volume * 1.0e6,
            )
        )
    return {"bbox_min": low, "bbox_max": high, "bbox_size": size, "volume": volume}


def shape_numeric_features(
    shape: Any,
    *,
    kind_index: float = 0.0,
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
) -> list[float]:
    low, high = _bbox_values(shape, max_abs_coordinate=max_abs_coordinate)
    center = [(a + b) * 0.5 for a, b in zip(low, high)]
    size = [max(0.0, b - a) for a, b in zip(low, high)]

    counts = []
    for name in ("Vertices", "Edges", "Faces", "Wires", "Solids"):
        try:
            counts.append(float(len(getattr(shape, name)())))
        except Exception:
            counts.append(0.0)
    values = [
        kind_index,
        *center,
        *size,
        math.log1p(_shape_measure(shape, "Volume", max_abs_coordinate=max_abs_coordinate)),
        math.log1p(_shape_measure(shape, "Area", max_abs_coordinate=max_abs_coordinate)),
        math.log1p(_shape_measure(shape, "Length", max_abs_coordinate=max_abs_coordinate)),
        *[math.log1p(max(0.0, item)) for item in counts],
    ]
    features = (values + [0.0] * max(0, 32 - len(values)))[:32]
    for index, value in enumerate(features):
        require_number(
            value,
            location=f"shape.numeric_features[{index}]",
            absolute_limit=max_abs_coordinate,
        )
    return features


def sample_triangle_surface(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted deterministic triangle sampling, independent of CadQuery."""

    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] < 3:
        raise ValueError(f"Expected vertices [N,3], got {vertices.shape}")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
        raise ValueError(f"Expected triangles [M,3], got {triangles.shape}")
    tri = vertices[triangles, :3]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = np.isfinite(double_area) & (double_area > 1.0e-14)
    if not np.any(valid):
        raise ValueError("Tessellation contains no non-degenerate triangles")
    tri = tri[valid]
    cross = cross[valid]
    weights = double_area[valid]
    weights = weights / weights.sum()
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
    chosen = rng.choice(len(tri), size=int(count), replace=True, p=weights)
    chosen_tri = tri[chosen]
    u = rng.random(int(count))
    v = rng.random(int(count))
    reflected = u + v > 1.0
    u[reflected] = 1.0 - u[reflected]
    v[reflected] = 1.0 - v[reflected]
    points = (
        chosen_tri[:, 0]
        + u[:, None] * (chosen_tri[:, 1] - chosen_tri[:, 0])
        + v[:, None] * (chosen_tri[:, 2] - chosen_tri[:, 0])
    )
    normals = cross[chosen]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-12)
    return points.astype(np.float32), normals.astype(np.float32)


def tessellated_point_cloud(shape: Any, *, count: int, seed_text: str, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    vertices_raw, triangles_raw = shape.tessellate(float(tolerance))
    vertices = np.asarray(
        [item.toTuple() if hasattr(item, "toTuple") else item for item in vertices_raw],
        dtype=np.float64,
    )
    triangles = np.asarray(triangles_raw, dtype=np.int64)
    digest = hashlib.blake2b(seed_text.encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(digest, "little", signed=False)
    return sample_triangle_surface(vertices, triangles, count=count, seed=seed)


@dataclass
class ObjectContext:
    plane: str | None = None
    pending_sketch: list[dict[str, Any]] = field(default_factory=list)
    selection_kind: str | None = None
    selector: Any = None
    selected: list[Any] = field(default_factory=list, repr=False)
    support_selected: list[Any] = field(default_factory=list, repr=False)

    def clone(self) -> "ObjectContext":
        return ObjectContext(
            plane=self.plane,
            pending_sketch=deepcopy(self.pending_sketch),
            selection_kind=self.selection_kind,
            selector=deepcopy(self.selector),
            selected=list(self.selected),
            support_selected=list(self.support_selected),
        )


@dataclass
class LiveBody:
    stable_id: str
    shape: Any = field(repr=False)
    created_by: int = -1


def _entity_type_for_shape(shape: Any) -> str:
    value = _shape_type(shape)
    if "face" in value:
        return "face"
    if "edge" in value:
        return "edge"
    if "vertex" in value:
        return "vertex"
    if "wire" in value:
        return "wire"
    if "solid" in value or "compound" in value:
        return "body"
    return value or "unknown"


class ZeroToCADTracer:
    def __init__(
        self,
        *,
        sample_id: str,
        split: str,
        out_root: Path,
        point_count: int,
        tessellation_tolerance: float,
        max_entities: int,
        max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
    ) -> None:
        import cadquery as cq  # type: ignore[import-not-found]

        self.cq = cq
        self.sample_id = str(sample_id)
        self.split = str(split)
        self.out_root = Path(out_root)
        self.point_count = int(point_count)
        self.tessellation_tolerance = float(tessellation_tolerance)
        self.max_entities = int(max_entities)
        self.max_abs_coordinate = float(max_abs_coordinate)
        if not math.isfinite(self.max_abs_coordinate) or self.max_abs_coordinate <= 0.0:
            raise ValueError(
                f"max_abs_coordinate must be finite and positive, got {self.max_abs_coordinate!r}"
            )
        self.contexts: dict[int, ObjectContext] = {}
        self.live_bodies: list[LiveBody] = []
        self.events: list[dict[str, Any]] = []
        self.history_entities: list[dict[str, Any]] = []
        self.call_counts: dict[str, int] = {}
        self.skipped_feature_calls: list[dict[str, Any]] = []

    def _context(self, value: Any) -> ObjectContext:
        return self.contexts.get(id(value), ObjectContext()).clone()

    def _set_context(self, value: Any, context: ObjectContext) -> None:
        if value is not None:
            self.contexts[id(value)] = context.clone()

    def invoke(
        self,
        receiver: Any,
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        lineno: int,
        col_offset: int,
        source_text: str,
    ) -> Any:
        self.call_counts[method] = self.call_counts.get(method, 0) + 1
        context = self._context(receiver)
        arguments = named_call_arguments(receiver, method, args, kwargs)
        result = getattr(receiver, method)(*args, **kwargs)

        if method == "Workplane":
            context = ObjectContext(plane=str(args[0]) if args else str(kwargs.get("inPlane", "XY")))
        elif method in SELECTION_METHODS:
            context.selection_kind = method
            context.selector = json_safe(args[0]) if args else None
            context.selected = selected_shapes(result)
        elif method in CONTEXT_METHODS:
            if method == "workplane" and context.selected:
                context.support_selected = list(context.selected)
            if method == "transformed":
                context.pending_sketch.append(
                    self._call_payload(method, args, kwargs, arguments, lineno, source_text)
                )
        elif method in SKETCH_METHODS:
            context.pending_sketch.append(
                self._call_payload(method, args, kwargs, arguments, lineno, source_text)
            )

        self._set_context(result, context)
        if method in FEATURE_METHODS:
            solids = extract_solids(result)
            if solids:
                self._record_feature(
                    receiver=receiver,
                    result=result,
                    method=method,
                    args=args,
                    kwargs=kwargs,
                    arguments=arguments,
                    context=context,
                    lineno=lineno,
                    col_offset=col_offset,
                    source_text=source_text,
                )
                next_context = context.clone()
                next_context.pending_sketch = []
                next_context.selection_kind = None
                next_context.selector = None
                next_context.selected = []
                self._set_context(result, next_context)
            else:
                self.skipped_feature_calls.append(
                    {"method": method, "lineno": lineno, "reason": "no_solid_output", "source": source_text}
                )
        return result

    @staticmethod
    def _call_payload(
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        arguments: dict[str, Any],
        lineno: int,
        source_text: str,
    ) -> dict[str, Any]:
        return {
            "op": method,
            "raw_args": json_safe(args),
            "raw_kwargs": json_safe(kwargs),
            "arguments": arguments,
            "lineno": int(lineno),
            "source": source_text,
        }

    def _matching_live_ids(self, shapes: Iterable[Any]) -> list[str]:
        matches: list[str] = []
        for candidate in shapes:
            for body in self.live_bodies:
                if _is_same(candidate, body.shape) and body.stable_id not in matches:
                    matches.append(body.stable_id)
        return matches

    def _receiver_body_ids(self, receiver: Any) -> list[str]:
        shapes = extract_solids(receiver)
        return self._matching_live_ids(shapes)

    def _tool_body_ids(self, args: tuple[Any, ...]) -> list[str]:
        ids: list[str] = []
        for value in args:
            for stable_id in self._matching_live_ids(extract_solids(value)):
                if stable_id not in ids:
                    ids.append(stable_id)
        return ids

    def _build_entities(
        self,
        *,
        selected: list[Any],
        pointer_roles: list[tuple[str, list[Any] | list[str]]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        entities: list[dict[str, Any]] = []
        shape_entries: list[tuple[str, str, Any, str | None, dict[str, Any]]] = []
        for plane, normal in (
            ("PLANE_XY", (0.0, 0.0, 1.0)),
            ("PLANE_XZ", (0.0, 1.0, 0.0)),
            ("PLANE_YZ", (1.0, 0.0, 0.0)),
        ):
            entities.append(
                {
                    "local_id": len(entities),
                    "stable_id": plane,
                    "entity_type": "construction_plane",
                    "source": "canonical",
                    "numeric_features": [0.0, *normal] + [0.0] * 28,
                    "parent_stable_id": None,
                    "metadata": {},
                }
            )

        required_shapes: list[Any] = list(selected)
        required_body_ids: list[str] = []
        for _, targets in pointer_roles:
            for target in targets:
                if isinstance(target, str):
                    required_body_ids.append(target)
                else:
                    required_shapes.append(target)

        for body in self.live_bodies:
            shape_entries.append((body.stable_id, "body", body.shape, None, {"created_by": body.created_by}))
            faces = list(body.shape.Faces()) if hasattr(body.shape, "Faces") else []
            edges = list(body.shape.Edges()) if hasattr(body.shape, "Edges") else []
            for index, face in enumerate(faces):
                shape_entries.append((f"{body.stable_id}/face/{index}", "face", face, body.stable_id, {}))
            for index, edge in enumerate(edges):
                shape_entries.append((f"{body.stable_id}/edge/{index}", "edge", edge, body.stable_id, {}))

        def is_required(entry: tuple[str, str, Any, str | None, dict[str, Any]]) -> bool:
            stable_id, _, shape, _, _ = entry
            return stable_id in required_body_ids or any(_is_same(shape, target) for target in required_shapes)

        ordered = [item for item in shape_entries if is_required(item)]
        required_ids = {item[0] for item in ordered}
        ordered.extend(item for item in shape_entries if item[0] not in required_ids)
        capacity = max(0, self.max_entities - len(entities) - len(self.history_entities))
        ordered = ordered[:capacity]
        shape_to_local: list[tuple[Any, int]] = []
        for stable_id, entity_type, shape, parent, metadata in ordered:
            local_id = len(entities)
            entities.append(
                {
                    "local_id": local_id,
                    "stable_id": stable_id,
                    "entity_type": entity_type,
                    "source": "zero_to_cad_history",
                    "numeric_features": shape_numeric_features(
                        shape,
                        max_abs_coordinate=self.max_abs_coordinate,
                    ),
                    "parent_stable_id": parent,
                    "metadata": metadata,
                }
            )
            shape_to_local.append((shape, local_id))

        for history in self.history_entities:
            if len(entities) >= self.max_entities:
                break
            copied = deepcopy(history)
            copied["local_id"] = len(entities)
            entities.append(copied)

        pointer_targets: list[dict[str, Any]] = []
        stable_to_local = {str(entity["stable_id"]): int(entity["local_id"]) for entity in entities}
        for role, targets in pointer_roles:
            local_ids: list[int] = []
            stable_ids: list[str] = []
            for target in targets:
                if isinstance(target, str):
                    local_id = stable_to_local.get(target)
                    stable_id = target
                else:
                    local_id = next((index for shape, index in shape_to_local if _is_same(shape, target)), None)
                    stable_id = next(
                        (str(entity["stable_id"]) for entity in entities if int(entity["local_id"]) == local_id),
                        None,
                    )
                if local_id is not None and local_id not in local_ids:
                    local_ids.append(local_id)
                    stable_ids.append(str(stable_id))
            if local_ids:
                pointer_targets.append({"role": role, "local_ids": local_ids, "stable_ids": stable_ids})
        return entities, pointer_targets

    def _scene_shape(self, bodies: list[LiveBody] | None = None) -> Any:
        selected = bodies if bodies is not None else self.live_bodies
        shapes = [body.shape for body in selected]
        if not shapes:
            return None
        if len(shapes) == 1:
            return shapes[0]
        return self.cq.Compound.makeCompound(shapes)

    def _export_state(self, *, state_id: str, shape: Any) -> dict[str, Any]:
        reconstruction = self.out_root / "reconstruction"
        points_root = self.out_root / "point_clouds"
        reconstruction.mkdir(parents=True, exist_ok=True)
        points_root.mkdir(parents=True, exist_ok=True)
        step_path = reconstruction / f"{state_id}.step"
        point_path = points_root / f"{state_id}.npz"
        geometry = validate_shape_geometry(
            shape,
            location=f"state[{state_id}]",
            max_abs_coordinate=self.max_abs_coordinate,
        )
        self.cq.exporters.export(shape, str(step_path))
        points, normals = tessellated_point_cloud(
            shape,
            count=self.point_count,
            seed_text=state_id,
            tolerance=self.tessellation_tolerance,
        )
        if not np.isfinite(points).all() or not np.isfinite(normals).all():
            raise DataQualityError(
                DataQualityIssue(
                    "nonfinite_tessellation",
                    f"state[{state_id}].point_cloud",
                    "tessellation produced NaN or Inf",
                )
            )
        point_max = float(np.max(np.abs(points))) if points.size else 0.0
        if point_max > self.max_abs_coordinate:
            raise DataQualityError(
                DataQualityIssue(
                    "point_cloud_absolute_limit",
                    f"state[{state_id}].point_cloud",
                    "tessellated points exceed the configured CAD coordinate limit",
                    value=point_max,
                    limit=self.max_abs_coordinate,
                )
            )
        np.savez_compressed(point_path, points=points, normals=normals)
        low = geometry["bbox_min"]
        high = geometry["bbox_max"]
        faces = list(shape.Faces()) if hasattr(shape, "Faces") else []
        solids = extract_solids(shape, include_parent=False)
        volume = float(geometry["volume"])
        if volume == 0.0 and solids:
            volume = sum(
                _shape_measure(item, "Volume", max_abs_coordinate=self.max_abs_coordinate)
                for item in solids
            )
        return {
            "sample_id": state_id,
            "step_path": step_path.resolve().as_posix(),
            "point_path": point_path.resolve().as_posix(),
            "brep_graph_path": None,
            "summary": {
                "bbox_min": low,
                "bbox_max": high,
                "bbox_size": [b - a for a, b in zip(low, high)],
                "volume": volume,
                "face_count": len(faces),
                "solid_count": len(solids),
                "quality_validated": True,
            },
        }

    def _record_feature(
        self,
        *,
        receiver: Any,
        result: Any,
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        arguments: dict[str, Any],
        context: ObjectContext,
        lineno: int,
        col_offset: int,
        source_text: str,
    ) -> None:
        event_index = len(self.events)
        current_asset = self.events[-1]["next"] if self.events else {
            "sample_id": None,
            "step_path": None,
            "point_path": None,
            "brep_graph_path": None,
            "summary": {"bbox_min": [0.0] * 3, "bbox_max": [0.0] * 3, "bbox_size": [0.0] * 3},
        }
        receiver_ids = self._receiver_body_ids(receiver)
        tool_ids = self._tool_body_ids(args) if method in BOOLEAN_METHODS else []
        selected = context.selected or selected_shapes(receiver)
        pointer_roles: list[tuple[str, list[Any] | list[str]]] = []
        if method in EDGE_POINTER_METHODS and selected:
            pointer_roles.append((f"{method.upper()}_EDGE_REF", selected))
        if method in FACE_POINTER_METHODS and (context.support_selected or selected):
            pointer_roles.append((f"{method.upper()}_FACE_REF", context.support_selected or selected))
        if method in BOOLEAN_METHODS:
            if receiver_ids:
                pointer_roles.append((f"{method.upper()}_TARGET_BODY_REF", receiver_ids))
            if tool_ids:
                pointer_roles.append((f"{method.upper()}_TOOL_BODY_REF", tool_ids))
        if method in PROFILE_METHODS and context.support_selected:
            pointer_roles.append((f"{method.upper()}_SUPPORT_FACE_REF", context.support_selected))

        entities, pointer_targets = self._build_entities(selected=selected, pointer_roles=pointer_roles)
        consumed = set(receiver_ids)
        if method in BOOLEAN_METHODS:
            consumed.update(tool_ids)
        self.live_bodies = [body for body in self.live_bodies if body.stable_id not in consumed]
        output_solids = extract_solids(result)
        for index, shape in enumerate(output_solids):
            self.live_bodies.append(
                LiveBody(stable_id=f"feature_{event_index:04d}/body/{index}", shape=shape, created_by=event_index)
            )

        state_shape = self._scene_shape()
        if state_shape is None:
            raise RuntimeError(f"Feature {method} produced no exportable state")
        next_asset = self._export_state(state_id=f"{self.sample_id}_state_{event_index + 1:04d}", shape=state_shape)
        params = {
            "arguments": arguments,
            "raw_args": json_safe(args),
            "raw_kwargs": json_safe(kwargs),
            "workplane": context.plane,
            "selector": context.selector,
            "profile_ops": deepcopy(context.pending_sketch),
        }
        self.events.append(
            {
                "event_index": event_index,
                "action": method,
                "current": current_asset,
                "next": next_asset,
                "entities": entities,
                "pointer_targets": pointer_targets,
                "params": params,
                "source": {
                    "lineno": int(lineno),
                    "col_offset": int(col_offset),
                    "expression": source_text,
                },
                "receiver_body_ids": receiver_ids,
                "tool_body_ids": tool_ids,
            }
        )
        self.history_entities.append(
            {
                "local_id": -1,
                "stable_id": f"feature_{event_index:04d}",
                "entity_type": f"feature:{method.lower()}",
                "source": "zero_to_cad_history",
                "numeric_features": shape_numeric_features(
                    state_shape,
                    kind_index=float(event_index + 1),
                    max_abs_coordinate=self.max_abs_coordinate,
                ),
                "parent_stable_id": None,
                "metadata": {"action": method, "event_index": event_index},
            }
        )

    def finalize(self, result: Any, *, expected_num_faces: int | None, source_metadata: dict[str, Any]) -> dict[str, Any]:
        solids = extract_solids(result)
        if not solids:
            raise RuntimeError("The executed program did not expose an exportable `result` solid")
        goal_shape = solids[0] if len(solids) == 1 else self.cq.Compound.makeCompound(solids)
        goal = self._export_state(state_id=f"{self.sample_id}_goal", shape=goal_shape)
        actual_faces = int((goal.get("summary") or {}).get("face_count", 0))
        face_match = expected_num_faces is None or int(expected_num_faces) == actual_faces
        operations_payload = source_metadata.get("cadquery_ops_json")
        if isinstance(operations_payload, str):
            try:
                operations_payload = json.loads(operations_payload)
            except Exception:
                operations_payload = []
        metadata_operation_counts: dict[str, int] = {}
        expected_feature_counts: dict[str, int] = {}
        expected_traceable_counts: dict[str, int] = {}
        unsupported_operation_counts: dict[str, int] = {}
        for operation in operations_payload or []:
            name = str((operation or {}).get("op_name") or "")
            if not name:
                continue
            metadata_operation_counts[name] = metadata_operation_counts.get(name, 0) + 1
            if name in FEATURE_METHODS:
                expected_feature_counts[name] = expected_feature_counts.get(name, 0) + 1
            if name in TRACEABLE_METHODS:
                expected_traceable_counts[name] = expected_traceable_counts.get(name, 0) + 1
            else:
                unsupported_operation_counts[name] = unsupported_operation_counts.get(name, 0) + 1
        captured_feature_counts: dict[str, int] = {}
        for event in self.events:
            name = str(event.get("action") or "")
            captured_feature_counts[name] = captured_feature_counts.get(name, 0) + 1
        missing_feature_counts = {
            name: expected - captured_feature_counts.get(name, 0)
            for name, expected in expected_feature_counts.items()
            if captured_feature_counts.get(name, 0) < expected
        }
        missing_traceable_counts = {
            name: expected - self.call_counts.get(name, 0)
            for name, expected in expected_traceable_counts.items()
            if self.call_counts.get(name, 0) < expected
        }
        operation_coverage_match = not missing_feature_counts and not missing_traceable_counts
        if not self.events:
            raise RuntimeError("No supported solid-producing CadQuery operations were captured")
        # The true final result is authoritative.  Replacing the last next state
        # also removes any unused temporary construction bodies from supervision.
        superseded = self.events[-1].get("next") or {}
        self.events[-1]["next"] = goal
        for key in ("point_path", "step_path"):
            old_path = superseded.get(key)
            if old_path and old_path != goal.get(key):
                Path(old_path).unlink(missing_ok=True)
        return {
            "schema": "zero_to_cad.trace.v1",
            "dataset": "zero_to_cad",
            "episode_id": self.sample_id,
            "split": self.split,
            "instruction": "Reconstruct the target editable CAD model from the goal geometry.",
            "goal": goal,
            "events": self.events,
            "source_metadata": source_metadata,
            "coverage": {
                "captured_events": len(self.events),
                "instrumented_call_counts": self.call_counts,
                "skipped_feature_calls": self.skipped_feature_calls,
                "expected_num_faces": expected_num_faces,
                "actual_num_faces": actual_faces,
                "face_count_match": face_match,
                "expected_feature_counts": expected_feature_counts,
                "captured_feature_counts": captured_feature_counts,
                "missing_feature_counts": missing_feature_counts,
                "metadata_operation_counts": metadata_operation_counts,
                "expected_traceable_counts": expected_traceable_counts,
                "missing_traceable_counts": missing_traceable_counts,
                "unsupported_operation_counts": unsupported_operation_counts,
                "operation_coverage_match": operation_coverage_match,
            },
        }


def execute_job(job: dict[str, Any]) -> dict[str, Any]:
    source = str(job["source"])
    tracer = ZeroToCADTracer(
        sample_id=str(job["sample_id"]),
        split=str(job.get("split", "train")),
        out_root=Path(job["out_root"]),
        point_count=int(job.get("point_count", 4096)),
        tessellation_tolerance=float(job.get("tessellation_tolerance", 0.1)),
        max_entities=int(job.get("max_entities", 256)),
        max_abs_coordinate=float(job.get("max_abs_coordinate", DEFAULT_MAX_ABS_COORDINATE)),
    )
    tree = instrument_source(source)
    namespace: dict[str, Any] = {
        "__name__": "__zero_to_cad_sample__",
        "__file__": f"<zero-to-cad:{job['sample_id']}>",
        "__zcad_trace__": tracer,
    }
    exec(compile(tree, namespace["__file__"], "exec"), namespace, namespace)
    result = namespace.get("result")
    return tracer.finalize(
        result,
        expected_num_faces=job.get("num_faces"),
        source_metadata={
            "cadquery_ops_json": job.get("cadquery_ops_json"),
            "cadquery_ops_count": job.get("cadquery_ops_count"),
            "source_row_index": job.get("source_row_index"),
            "source_file": job.get("source_file"),
        },
    )


def worker_main(job_path: Path, result_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    try:
        trace = execute_job(job)
        payload = {"ok": True, "trace": trace}
    except Exception as exc:
        payload = {
            "ok": False,
            "sample_id": job.get("sample_id"),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not payload["ok"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute one isolated Zero-to-CAD trace job.")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    worker_main(args.job.resolve(), args.result.resolve())


if __name__ == "__main__":
    main()
