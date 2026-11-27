"""Read-only planar validity checks for complete Line/Circle/Arc profiles.

Intersections use analytic primitives, including tangencies and coincident
arcs. Containment uses exact circular ray crossings, not polygonal chords.
No curve is repaired, resampled or replaced in the action sent to the kernel.
The kernel still owns solid/boolean validity and the existing quality checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from cad_vla_flow.profile_schema import ArcCurveUV, CircleCurveUV, LineCurveUV

TAU = 2 * math.pi
SKETCH_EXECUTOR_CONTRACT = "minimal_cad.outer_minus_holes_kernel.v1"


class SketchGeometryError(ValueError):
    def __init__(self, code: str, path: str, detail: str):
        self.code, self.path, self.detail = code, path, detail
        super().__init__(f"{code} at {path}: {detail}")


def _sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _distance(a, b):
    return math.hypot(*_sub(a, b))


@dataclass(frozen=True)
class _Edge:
    start: tuple[float, float]
    end: tuple[float, float]
    center: tuple[float, float] | None = None
    radius: float = 0.0
    angle: float = 0.0
    sweep: float = 0.0

    def point(self, fraction):
        if self.center is None:
            return tuple(a + fraction * (b - a) for a, b in zip(self.start, self.end))
        angle = self.angle + fraction * self.sweep
        return (self.center[0] + self.radius * math.cos(angle),
                self.center[1] + self.radius * math.sin(angle))

    def has(self, point, eps):
        if self.center is None:
            delta, relative = _sub(self.end, self.start), _sub(point, self.start)
            length = math.hypot(*delta)
            return (abs(_cross(delta, relative)) <= eps * length
                    and -eps * length <= _dot(delta, relative) <= length * length + eps * length)
        if abs(_distance(point, self.center) - self.radius) > eps:
            return False
        angle = math.atan2(point[1] - self.center[1], point[0] - self.center[0])
        relative = ((angle - self.angle) if self.sweep > 0 else (self.angle - angle)) % TAU
        return (relative <= abs(self.sweep) + eps / self.radius
                or TAU - relative <= eps / self.radius)


def _edge(curve, path, eps):
    if isinstance(curve, LineCurveUV):
        if _distance(curve.start_uv, curve.end_uv) <= eps:
            raise SketchGeometryError("degenerate_line", path, "line has zero length")
        return _Edge(curve.start_uv, curve.end_uv)
    if isinstance(curve, CircleCurveUV):
        if curve.radius <= eps:
            raise SketchGeometryError("degenerate_circle", path, "circle radius is zero")
        start = (curve.center_uv[0] + curve.radius, curve.center_uv[1])
        return _Edge(start, start, curve.center_uv, curve.radius, 0.0, TAU)
    if isinstance(curve, ArcCurveUV):
        if curve.mid_uv is None:
            raise SketchGeometryError("ambiguous_arc", path, "explicit arc midpoint is required")
        orientation = _cross(_sub(curve.mid_uv, curve.start_uv), _sub(curve.end_uv, curve.start_uv))
        if abs(orientation) <= eps * max(1.0, curve.radius):
            raise SketchGeometryError("degenerate_arc", path, "arc points are collinear")
        angle = math.atan2(curve.start_uv[1] - curve.center_uv[1],
                           curve.start_uv[0] - curve.center_uv[0])
        end = math.atan2(curve.end_uv[1] - curve.center_uv[1],
                         curve.end_uv[0] - curve.center_uv[0])
        sweep = ((end - angle) % TAU) if orientation > 0 else -((angle - end) % TAU)
        return _Edge(curve.start_uv, curve.end_uv, curve.center_uv, curve.radius, angle, sweep)
    raise SketchGeometryError("unsupported_curve", path, "only Line, Circle and Arc are supported; NURBS is out of scope")


def _unique(points, eps):
    result = []
    for point in points:
        if not any(_distance(point, other) <= eps for other in result):
            result.append(point)
    return result


def _angle_intervals(edge):
    start = (edge.angle + min(0.0, edge.sweep)) % TAU
    end = start + abs(edge.sweep)
    return [(start, min(end, TAU))] + ([(0.0, end - TAU)] if end > TAU else [])


def _intersections(a, b, eps):
    """Return isolated intersections and whether a positive length overlaps."""
    if a.center is None and b.center is None:
        da, db, offset = _sub(a.end, a.start), _sub(b.end, b.start), _sub(b.start, a.start)
        denominator = _cross(da, db)
        if abs(denominator) <= eps * max(math.hypot(*da), math.hypot(*db)):
            points = _unique([p for p in (a.start, a.end, b.start, b.end)
                              if a.has(p, eps) and b.has(p, eps)], eps)
            return points, len(points) > 1
        fraction = _cross(offset, db) / denominator
        point = a.point(fraction)
        return ([point] if a.has(point, eps) and b.has(point, eps) else []), False
    if a.center is None or b.center is None:
        line, arc = (a, b) if a.center is None else (b, a)
        delta, offset = _sub(line.end, line.start), _sub(arc.center, line.start)
        length = math.hypot(*delta)
        foot = line.point(_dot(offset, delta) / (length * length))
        separation = _distance(foot, arc.center)
        if separation > arc.radius + eps:
            return [], False
        half = math.sqrt(max(0.0, arc.radius * arc.radius - separation * separation))
        points = [(foot[0] + sign * half * delta[0] / length,
                   foot[1] + sign * half * delta[1] / length) for sign in (-1, 1)]
        return _unique([p for p in points if line.has(p, eps) and arc.has(p, eps)], eps), False
    separation = _distance(a.center, b.center)
    if separation <= eps and abs(a.radius - b.radius) <= eps:
        overlap = any(min(a1, b1) - max(a0, b0) > eps / a.radius
                      for a0, a1 in _angle_intervals(a) for b0, b1 in _angle_intervals(b))
        points = [p for p in (a.start, a.end, b.start, b.end) if a.has(p, eps) and b.has(p, eps)]
        return _unique(points, eps), overlap
    if (separation <= eps or separation > a.radius + b.radius + eps
            or separation < abs(a.radius - b.radius) - eps):
        return [], False
    along = (a.radius * a.radius - b.radius * b.radius + separation * separation) / (2 * separation)
    height = math.sqrt(max(0.0, a.radius * a.radius - along * along))
    unit = tuple(v / separation for v in _sub(b.center, a.center))
    foot = (a.center[0] + along * unit[0], a.center[1] + along * unit[1])
    points = [(foot[0] - sign * height * unit[1], foot[1] + sign * height * unit[0]) for sign in (-1, 1)]
    return _unique([p for p in points if a.has(p, eps) and b.has(p, eps)], eps), False


def _inside(point, edges, eps):
    """Ray parity after splitting only the calculation at circular Y extrema."""
    if any(edge.has(point, eps) for edge in edges):
        return False  # Strict containment excludes touching boundaries.
    x, y = point
    crossings = 0
    for edge in edges:
        if edge.center is None:
            ax, ay = edge.start
            bx, by = edge.end
            if (ay > y) != (by > y) and ax + (y - ay) * (bx - ax) / (by - ay) > x:
                crossings += 1
            continue
        fractions = [0.0, 1.0]
        for extremum in (math.pi / 2, 3 * math.pi / 2):
            relative = ((extremum - edge.angle) if edge.sweep > 0 else (edge.angle - extremum)) % TAU
            fraction = relative / abs(edge.sweep)
            if 0 < fraction < 1:
                fractions.append(fraction)
        fractions.sort()
        for low, high in zip(fractions, fractions[1:]):
            start, end = edge.point(low), edge.point(high)
            if (start[1] > y) == (end[1] > y):
                continue
            dx = math.sqrt(max(0.0, edge.radius * edge.radius - (y - edge.center[1]) ** 2))
            # Every interval is Y-monotone, so its midpoint selects the unique
            # left/right root, including horizontal tangencies at its ends.
            right = math.cos(edge.angle + (low + high) * edge.sweep / 2) > 0
            if edge.center[0] + (dx if right else -dx) > x:
                crossings += 1
    return bool(crossings % 2)


def _loop_area(edges):
    twice = 0.0
    for edge in edges:
        if edge.center is None:
            twice += _cross(edge.start, edge.end)
        else:
            a, b = edge.angle, edge.angle + edge.sweep
            cx, cy = edge.center
            twice += (edge.radius * cx * (math.sin(b) - math.sin(a))
                      - edge.radius * cy * (math.cos(b) - math.cos(a))
                      + edge.radius * edge.radius * edge.sweep)
    return abs(twice) / 2


def validate_sketch_geometry(schema):
    """Reject self intersections, crossing/outside/nested holes and overlaps.

    A profile inside another profile's hole is a valid disconnected region.
    Overlapping filled regions across profiles are rejected as ambiguous.
    Returns diagnostics suitable for binding alongside the compiled payload.
    """
    schema.validate(require_closed=True)
    profile_edges, tolerances, areas = [], [], []
    for pi, profile in enumerate(schema.profiles):
        path = f"profiles[{pi}]"
        outer_indices = [i for i, loop in enumerate(profile.loops) if loop.is_outer]
        if len(outer_indices) != 1:
            raise SketchGeometryError("outer_loop_count", path, "each profile requires exactly one outer loop")
        coordinates = [abs(value) for loop in profile.loops for curve in loop.curves
                       for field in ("start_uv", "end_uv", "center_uv", "mid_uv")
                       for value in (getattr(curve, field, None) or ())]
        eps = 1e-9 * max(1.0, *coordinates)
        loops = []
        for li, loop in enumerate(profile.loops):
            loop_path = f"{path}.loops[{li}]"
            if any(isinstance(c, CircleCurveUV) for c in loop.curves) and len(loop.curves) != 1:
                raise SketchGeometryError("mixed_circle_loop", loop_path, "a circle must be the sole curve")
            edges = [_edge(curve, f"{loop_path}.curves[{ci}]", eps) for ci, curve in enumerate(loop.curves)]
            for i, a in enumerate(edges):
                for j in range(i + 1, len(edges)):
                    points, overlap = _intersections(a, edges[j], eps)
                    allowed = []
                    if j == i + 1:
                        allowed.append(a.end)
                    if i == 0 and j == len(edges) - 1:
                        allowed.append(a.start)
                    if overlap or any(not any(_distance(p, q) <= eps for q in allowed) for p in points):
                        raise SketchGeometryError("self_intersection", loop_path,
                                                  f"curves[{i}] and curves[{j}] cross, touch or overlap")
            if _loop_area(edges) <= eps * eps:
                raise SketchGeometryError("degenerate_loop", loop_path, "enclosed area is zero")
            loops.append(edges)
        outer_index = outer_indices[0]
        outer = loops[outer_index]
        for i, a in enumerate(loops):
            for j in range(i + 1, len(loops)):
                if any(points or overlap for ea in a for eb in loops[j]
                       for points, overlap in [_intersections(ea, eb, eps)]):
                    raise SketchGeometryError("loop_intersection", path,
                                              f"loops[{i}] and loops[{j}] cross, touch or overlap")
        for i, inner in enumerate(loops):
            if i == outer_index:
                continue
            if not _inside(inner[0].start, outer, eps):
                raise SketchGeometryError("hole_outside_outer", f"{path}.loops[{i}]", "hole is not strictly inside its outer loop")
            for j, other in enumerate(loops):
                if j not in (i, outer_index) and _inside(inner[0].start, other, eps):
                    raise SketchGeometryError("nested_holes", f"{path}.loops[{i}]", f"hole lies inside hole loops[{j}]")
        profile_edges.append((outer, [loop for i, loop in enumerate(loops) if i != outer_index]))
        tolerances.append(eps)
        areas.append(_loop_area(outer) - sum(_loop_area(loop) for i, loop in enumerate(loops) if i != outer_index))
    for i, (outer, holes) in enumerate(profile_edges):
        for j in range(i + 1, len(profile_edges)):
            other, other_holes = profile_edges[j]
            eps = max(tolerances[i], tolerances[j])
            if any(points or overlap for a in [outer, *holes] for b in [other, *other_holes]
                   for ea in a for eb in b for points, overlap in [_intersections(ea, eb, eps)]):
                raise SketchGeometryError("profile_intersection", f"profiles[{i}],profiles[{j}]", "profile boundaries cross, touch or overlap")
            for point, boundary, exclusions in ((outer[0].start, other, other_holes),
                                                (other[0].start, outer, holes)):
                if _inside(point, boundary, eps) and not any(_inside(point, hole, eps) for hole in exclusions):
                    raise SketchGeometryError("profile_overlap", f"profiles[{i}],profiles[{j}]", "filled profile regions overlap")
    return {"validator": "minimal_cad.analytic_sketch_geometry.v1", "verified": True,
            "profile_count": len(profile_edges), "loop_count": sum(len(p.loops) for p in schema.profiles),
            "hole_count": sum(len(holes) for _, holes in profile_edges),
            "profile_area_mm2": areas, "intersection_method": "analytic_line_circle_arc",
            "geometry_repaired": False}
