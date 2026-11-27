"""Auditable adaptive Line3D approximation for clamped NURBS curves.

This module is deliberately a pure geometry layer.  It does not alter a
``ProfileSchema`` or participate in dataset selection, compilation, or CAD
execution.  Callers must opt in to replacing one complete ``NurbsCurveUV``
with the returned, ordered ``LineCurveUV`` segments.

Non-periodic clamped curves use homogeneous de Boor evaluation and adaptive
chord-error refinement.  Valid periodic/unclamped curves use an explicit,
audited control-polygon fallback whose metadata makes clear that no strict
curve-error estimate is available.  No curve or knot span is silently dropped.
"""

from __future__ import annotations

from bisect import bisect_right
import copy
from dataclasses import dataclass, replace
import heapq
import math
from typing import Any, Mapping, Sequence

from cad_vla_flow.profile_schema import (
    LineCurveUV,
    NurbsCurveUV,
    ProfileLoop,
    ProfileSchema,
    ProfileSchemaError,
    ProfileSpec,
    SupportPlane,
)


Vec2 = tuple[float, float]
_ERROR_SAMPLE_FRACTIONS = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)
_ADAPTIVE_METHOD = "adaptive_clamped_nurbs_chord_v1"
_FALLBACK_METHOD = "control_polygon_fallback_v1"
_GEOMETRIC_EPSILON = 1.0e-12


class NurbsApproximationError(ValueError):
    """Raised when a NURBS cannot be approximated without violating contract."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = str(code)
        self.detail = str(detail)
        super().__init__(f"{self.code}: {self.detail}")


@dataclass(frozen=True)
class NurbsApproximationMetadata:
    """Machine-readable audit record for one complete curve replacement."""

    original_curve_type: str
    source_curve_id: str | None
    segment_count: int
    requested_chord_tolerance: float
    effective_chord_tolerance: float | None
    maximum_estimated_chord_error: float | None
    maximum_segment_budget: int
    budget_relaxed: bool
    closed: bool
    closure_gap_before_enforcement: float
    degree: int
    rational: bool
    parameter_domain: tuple[float, float]
    knot_span_count: int
    estimator_samples_per_segment: int
    method: str
    evaluation_mode: str
    error_estimate_available: bool
    fallback_reason: str | None
    source_control_point_count: int
    source_polygon_segment_count: int | None
    collapsed_duplicate_vertex_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "original_curve_type": self.original_curve_type,
            "source_curve_id": self.source_curve_id,
            "segment_count": self.segment_count,
            "requested_chord_tolerance": self.requested_chord_tolerance,
            "effective_chord_tolerance": self.effective_chord_tolerance,
            "maximum_estimated_chord_error": self.maximum_estimated_chord_error,
            "maximum_segment_budget": self.maximum_segment_budget,
            "budget_relaxed": self.budget_relaxed,
            "closed": self.closed,
            "closure_gap_before_enforcement": self.closure_gap_before_enforcement,
            "degree": self.degree,
            "rational": self.rational,
            "parameter_domain": list(self.parameter_domain),
            "knot_span_count": self.knot_span_count,
            "estimator_samples_per_segment": self.estimator_samples_per_segment,
            "evaluation_mode": self.evaluation_mode,
            "error_estimate_available": self.error_estimate_available,
            "fallback_reason": self.fallback_reason,
            "source_control_point_count": self.source_control_point_count,
            "source_polygon_segment_count": self.source_polygon_segment_count,
            "collapsed_duplicate_vertex_count": self.collapsed_duplicate_vertex_count,
            "curve_drop_allowed": False,
        }


@dataclass(frozen=True)
class NurbsLineApproximation:
    """Ordered Line3D segments and their approximation audit metadata."""

    segments: tuple[LineCurveUV, ...]
    metadata: NurbsApproximationMetadata

    def __post_init__(self) -> None:
        if not self.segments:
            raise NurbsApproximationError(
                "empty_approximation", "a source NURBS must produce at least one Line3D"
            )
        if len(self.segments) != self.metadata.segment_count:
            raise NurbsApproximationError(
                "segment_count_mismatch",
                f"segments={len(self.segments)}, metadata={self.metadata.segment_count}",
            )


@dataclass(frozen=True)
class _PreparedNurbs:
    degree: int
    points: tuple[Vec2, ...]
    knots: tuple[float, ...]
    weights: tuple[float, ...]
    start: float
    end: float

    @property
    def last_control_index(self) -> int:
        return len(self.points) - 1

    def evaluate(self, parameter: float) -> Vec2:
        """Evaluate in homogeneous coordinates with the de Boor algorithm."""

        value = float(parameter)
        if not math.isfinite(value) or value < self.start or value > self.end:
            raise NurbsApproximationError(
                "parameter_out_of_domain",
                f"parameter={parameter!r}, domain=[{self.start}, {self.end}]",
            )
        n = self.last_control_index
        if value == self.end:
            span = n
        elif value == self.start:
            span = self.degree
        else:
            span = bisect_right(self.knots, value) - 1
            span = min(max(span, self.degree), n)

        homogeneous = [
            [
                self.points[span - self.degree + index][0]
                * self.weights[span - self.degree + index],
                self.points[span - self.degree + index][1]
                * self.weights[span - self.degree + index],
                self.weights[span - self.degree + index],
            ]
            for index in range(self.degree + 1)
        ]
        for level in range(1, self.degree + 1):
            for index in range(self.degree, level - 1, -1):
                control_index = span - self.degree + index
                denominator = (
                    self.knots[control_index + self.degree - level + 1]
                    - self.knots[control_index]
                )
                alpha = (
                    0.0
                    if denominator == 0.0
                    else (value - self.knots[control_index]) / denominator
                )
                if not math.isfinite(alpha):
                    raise NurbsApproximationError(
                        "invalid_de_boor_alpha",
                        f"level={level}, index={index}, denominator={denominator}",
                    )
                homogeneous[index] = [
                    (1.0 - alpha) * homogeneous[index - 1][component]
                    + alpha * homogeneous[index][component]
                    for component in range(3)
                ]
        x_weighted, y_weighted, weight = homogeneous[self.degree]
        if not math.isfinite(weight) or weight <= 0.0:
            raise NurbsApproximationError(
                "invalid_homogeneous_weight",
                f"parameter={value}, homogeneous_weight={weight}",
            )
        point = (x_weighted / weight, y_weighted / weight)
        if not all(math.isfinite(component) for component in point):
            raise NurbsApproximationError(
                "non_finite_evaluation", f"parameter={value}, point={point}"
            )
        return point


@dataclass(frozen=True)
class _Interval:
    identifier: int
    start_parameter: float
    end_parameter: float
    start_point: Vec2
    end_point: Vec2
    estimated_error: float
    depth: int


def _distance(first: Sequence[float], second: Sequence[float]) -> float:
    return math.hypot(float(first[0]) - float(second[0]), float(first[1]) - float(second[1]))


def _point_segment_distance(point: Vec2, start: Vec2, end: Vec2) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= 0.0:
        return _distance(point, start)
    projection = (
        (point[0] - start[0]) * dx + (point[1] - start[1]) * dy
    ) / length_squared
    projection = min(max(projection, 0.0), 1.0)
    closest = (start[0] + projection * dx, start[1] + projection * dy)
    return _distance(point, closest)


def _closed_polygon_area(vertices: Sequence[Vec2]) -> float:
    """Return absolute UV area for a closed or implicitly closed polygon."""

    if len(vertices) < 3:
        return 0.0
    origin_x, origin_y = float(vertices[0][0]), float(vertices[0][1])
    local = tuple(
        (float(vertex[0]) - origin_x, float(vertex[1]) - origin_y)
        for vertex in vertices
    )
    return 0.5 * abs(sum(
        float(first[0]) * float(second[1])
        - float(second[0]) * float(first[1])
        for first, second in zip(local, (*local[1:], local[0]))
    ))


def _validate_positive_float(value: float, name: str, *, allow_zero: bool = False) -> float:
    parsed = float(value)
    valid = parsed >= 0.0 if allow_zero else parsed > 0.0
    if not math.isfinite(parsed) or not valid:
        relation = "non-negative" if allow_zero else "positive"
        raise NurbsApproximationError("invalid_option", f"{name} must be finite and {relation}")
    return parsed


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise NurbsApproximationError("invalid_option", f"{name} must be a positive integer")
    parsed = int(value)
    if parsed <= 0:
        raise NurbsApproximationError("invalid_option", f"{name} must be a positive integer")
    return parsed


def _validate_curve_schema(curve: NurbsCurveUV) -> None:
    if not isinstance(curve, NurbsCurveUV):
        raise NurbsApproximationError(
            "wrong_curve_type", f"expected NurbsCurveUV, got {type(curve).__name__}"
        )
    try:
        curve.validate()
    except ProfileSchemaError as exc:
        raise NurbsApproximationError("invalid_nurbs_schema", str(exc)) from exc
    if not curve.rational and curve.weights and any(
        float(weight) != 1.0 for weight in curve.weights
    ):
        raise NurbsApproximationError(
            "non_rational_non_unit_weights", "non-unit weights require rational=true"
        )


def _is_clamped_nonperiodic(curve: NurbsCurveUV) -> bool:
    if curve.periodic:
        return False
    degree = int(curve.degree)
    knots = tuple(float(knot) for knot in curve.knots)
    points = curve.control_points_uv
    if len(knots) != len(points) + degree + 1:
        return False
    start = knots[degree]
    end = knots[len(points)]
    return (
        start < end
        and all(value == start for value in knots[: degree + 1])
        and all(value == end for value in knots[-(degree + 1) :])
    )


def _prepare(curve: NurbsCurveUV) -> _PreparedNurbs:
    _validate_curve_schema(curve)
    if curve.periodic:
        raise NurbsApproximationError(
            "periodic_not_clamped",
            "periodic NURBS are not clamped; provide a clamped closed representation",
        )

    degree = int(curve.degree)
    points = tuple((float(point[0]), float(point[1])) for point in curve.control_points_uv)
    knots = tuple(float(knot) for knot in curve.knots)
    expected_knot_count = len(points) + degree + 1
    if len(knots) != expected_knot_count:
        raise NurbsApproximationError(
            "pole_knot_count_mismatch",
            f"knots={len(knots)}, required={expected_knot_count}",
        )
    start = knots[degree]
    end = knots[len(points)]
    if not start < end:
        raise NurbsApproximationError(
            "degenerate_parameter_domain", f"domain=[{start}, {end}]"
        )
    if any(value != start for value in knots[: degree + 1]):
        raise NurbsApproximationError(
            "unclamped_start",
            f"first {degree + 1} knots must equal domain start {start}",
        )
    if any(value != end for value in knots[-(degree + 1) :]):
        raise NurbsApproximationError(
            "unclamped_end",
            f"last {degree + 1} knots must equal domain end {end}",
        )

    if curve.rational:
        if len(curve.weights) != len(points):
            raise NurbsApproximationError(
                "rational_weight_count_mismatch",
                f"weights={len(curve.weights)}, points={len(points)}",
            )
        weights = tuple(float(weight) for weight in curve.weights)
    else:
        if curve.weights and any(float(weight) != 1.0 for weight in curve.weights):
            raise NurbsApproximationError(
                "non_rational_non_unit_weights",
                "non-unit weights require rational=true",
            )
        weights = (1.0,) * len(points)
    if any(not math.isfinite(weight) or weight <= 0.0 for weight in weights):
        raise NurbsApproximationError(
            "invalid_weight", "all homogeneous weights must be finite and positive"
        )
    return _PreparedNurbs(degree, points, knots, weights, start, end)


def _knot_spans(prepared: _PreparedNurbs) -> tuple[tuple[float, float], ...]:
    boundaries = [prepared.start]
    for knot in prepared.knots:
        if prepared.start < knot < prepared.end and knot != boundaries[-1]:
            boundaries.append(knot)
    boundaries.append(prepared.end)
    spans = tuple(
        (start, end)
        for start, end in zip(boundaries, boundaries[1:])
        if start < end
    )
    if not spans:
        raise NurbsApproximationError(
            "no_nonzero_knot_span", "clamped NURBS has no evaluable parameter span"
        )
    return spans


def _uniform_vertex_indices(vertex_count: int, output_vertex_count: int) -> tuple[int, ...]:
    """Select ordered vertices, including both endpoints, without duplicates."""

    if output_vertex_count < 2 or output_vertex_count > vertex_count:
        raise NurbsApproximationError(
            "invalid_vertex_budget",
            f"output_vertices={output_vertex_count}, source_vertices={vertex_count}",
        )
    last = vertex_count - 1
    denominator = output_vertex_count - 1
    indices = tuple((index * last) // denominator for index in range(output_vertex_count))
    if len(set(indices)) != len(indices) or indices[0] != 0 or indices[-1] != last:
        raise NurbsApproximationError(
            "invalid_vertex_selection", f"selected indices are not strictly ordered: {indices}"
        )
    return indices


def _collapse_consecutive_vertices(vertices: Sequence[Vec2]) -> tuple[list[Vec2], int]:
    collapsed: list[Vec2] = []
    removed = 0
    for vertex in vertices:
        point = (float(vertex[0]), float(vertex[1]))
        if collapsed and _distance(collapsed[-1], point) <= _GEOMETRIC_EPSILON:
            removed += 1
            continue
        collapsed.append(point)
    return collapsed, removed


def _fallback_parameter_domain(curve: NurbsCurveUV) -> tuple[float, float]:
    knots = tuple(float(knot) for knot in curve.knots)
    if not knots:
        return (0.0, 1.0)
    if not curve.periodic and len(knots) > len(curve.control_points_uv):
        start = knots[int(curve.degree)]
        end = knots[len(curve.control_points_uv)]
        if start < end:
            return (start, end)
    return (knots[0], knots[-1])


def _control_polygon_fallback(
    curve: NurbsCurveUV,
    *,
    chord_tolerance: float,
    max_segments: int,
    closure_tolerance: float,
    fallback_reason: str,
) -> NurbsLineApproximation:
    """Produce an executable, explicitly coarse replacement without evaluation.

    This fallback intentionally makes no chord-error claim.  It is used for
    periodic or unclamped inputs that do not satisfy the strict de Boor path's
    contract.  Control-polygon coarsening is always recorded in metadata.
    """

    raw_vertices = [
        (float(point[0]), float(point[1])) for point in curve.control_points_uv
    ]
    vertices, collapsed_count = _collapse_consecutive_vertices(raw_vertices)
    if len(vertices) < 2:
        raise NurbsApproximationError(
            "degenerate_control_polygon",
            "the NURBS has fewer than two distinct consecutive control vertices",
        )

    closure_gap = _distance(vertices[0], vertices[-1])
    closed = bool(curve.periodic or closure_gap <= closure_tolerance)
    if closed and closure_gap <= closure_tolerance:
        # Treat a near-duplicate endpoint as the same topological vertex.  A
        # microscopic closing edge is both meaningless and fragile in OCCT.
        vertices.pop()
        collapsed_count += 1
    if closed:
        # A closed two-edge wire retraces itself and cannot define a usable
        # profile face.  Three non-collinear vertices are the minimum.
        distinct = {vertex for vertex in vertices}
        if len(distinct) < 3:
            raise NurbsApproximationError(
                "degenerate_closed_control_polygon",
                f"closed fallback requires at least three distinct vertices, got {len(distinct)}",
            )
        if max_segments < 3:
            raise NurbsApproximationError(
                "closed_curve_budget_too_small",
                f"closed fallback requires at least 3 segments, max_segments={max_segments}",
            )
        source_segment_count = len(vertices)
        output_vertex_count = min(len(vertices), max_segments)
        if output_vertex_count < len(vertices):
            # Select around the cycle without duplicating the closing vertex.
            indices = tuple(
                (index * len(vertices)) // output_vertex_count
                for index in range(output_vertex_count)
            )
            vertices = [vertices[index] for index in indices]
        output_vertices = [*vertices, vertices[0]]
    else:
        source_segment_count = len(vertices) - 1
        output_segment_count = min(source_segment_count, max_segments)
        indices = _uniform_vertex_indices(len(vertices), output_segment_count + 1)
        output_vertices = [vertices[index] for index in indices]

    output_vertices, extra_collapsed = _collapse_consecutive_vertices(output_vertices)
    collapsed_count += extra_collapsed
    if closed:
        if not output_vertices or _distance(output_vertices[0], output_vertices[-1]) > _GEOMETRIC_EPSILON:
            output_vertices.append(output_vertices[0])
        if len(output_vertices) < 4:
            raise NurbsApproximationError(
                "degenerate_closed_fallback",
                "control-polygon coarsening cannot form a three-segment closed wire",
            )
        polygon_vertices = output_vertices[:-1]
        xs = [vertex[0] for vertex in polygon_vertices]
        ys = [vertex[1] for vertex in polygon_vertices]
        # Degeneracy is translation invariant.  World-coordinate magnitude is
        # not a geometric scale (a valid 1 mm square at x=1e6 mm is still
        # valid), so use the local bounding-box extent.
        coordinate_scale = max(1.0, max(xs) - min(xs), max(ys) - min(ys))
        polygon_area = _closed_polygon_area(polygon_vertices)
        if polygon_area <= _GEOMETRIC_EPSILON * coordinate_scale * coordinate_scale:
            raise NurbsApproximationError(
                "degenerate_closed_control_polygon_area",
                f"closed fallback has zero/negligible UV area: area={polygon_area:.9g}",
            )
    if len(output_vertices) < 2:
        raise NurbsApproximationError(
            "degenerate_control_polygon", "fallback produced no executable Line3D"
        )

    segment_count = len(output_vertices) - 1
    segments: list[LineCurveUV] = []
    for index, (start_point, end_point) in enumerate(
        zip(output_vertices, output_vertices[1:])
    ):
        if _distance(start_point, end_point) <= _GEOMETRIC_EPSILON:
            raise NurbsApproximationError(
                "degenerate_line_segment",
                f"fallback segment={index} is zero length; no segment was silently dropped",
            )
        line = LineCurveUV(
            start_uv=start_point,
            end_uv=end_point,
            curve_id=(
                f"{curve.curve_id}:fallback-line:{index:04d}"
                if curve.curve_id is not None
                else f"nurbs-fallback-line:{index:04d}"
            ),
            metadata={
                "generated_by": _FALLBACK_METHOD,
                "source_curve_type": curve.type,
                "source_curve_id": curve.curve_id,
                "source_curve_metadata": copy.deepcopy(curve.metadata),
                "segment_index": index,
                "segment_count": segment_count,
                "evaluation_mode": "control_polygon_no_curve_evaluation",
                "fallback_reason": fallback_reason,
                "estimated_chord_error": None,
            },
        )
        try:
            line.validate()
        except ProfileSchemaError as exc:
            raise NurbsApproximationError(
                "invalid_generated_line", f"fallback segment={index}: {exc}"
            ) from exc
        segments.append(line)

    metadata = NurbsApproximationMetadata(
        original_curve_type=curve.type,
        source_curve_id=curve.curve_id,
        segment_count=segment_count,
        requested_chord_tolerance=chord_tolerance,
        effective_chord_tolerance=None,
        maximum_estimated_chord_error=None,
        maximum_segment_budget=max_segments,
        budget_relaxed=segment_count < source_segment_count,
        closed=closed,
        closure_gap_before_enforcement=closure_gap,
        degree=int(curve.degree),
        rational=bool(curve.rational),
        parameter_domain=_fallback_parameter_domain(curve),
        knot_span_count=0,
        estimator_samples_per_segment=0,
        method=_FALLBACK_METHOD,
        evaluation_mode="control_polygon_no_curve_evaluation",
        error_estimate_available=False,
        fallback_reason=fallback_reason,
        source_control_point_count=len(curve.control_points_uv),
        source_polygon_segment_count=source_segment_count,
        collapsed_duplicate_vertex_count=collapsed_count,
    )
    return NurbsLineApproximation(tuple(segments), metadata)


def approximate_nurbs_as_lines(
    curve: NurbsCurveUV,
    *,
    chord_tolerance: float,
    max_segments: int,
    closure_tolerance: float = 1.0e-9,
    max_depth: int = 32,
) -> NurbsLineApproximation:
    """Approximate one complete clamped NURBS with ordered Line3D segments.

    Each non-zero knot span receives at least one segment.  Intervals are then
    split by largest estimated chord error until the requested tolerance is
    met or ``max_segments`` is exhausted.  Budget exhaustion returns the best
    complete approximation and records ``budget_relaxed=True``; malformed,
    unclamped, periodic, or geometrically degenerate inputs raise explicitly.
    """

    tolerance = _validate_positive_float(chord_tolerance, "chord_tolerance")
    budget = _validate_positive_int(max_segments, "max_segments")
    closure_limit = _validate_positive_float(
        closure_tolerance, "closure_tolerance", allow_zero=True
    )
    depth_limit = _validate_positive_int(max_depth, "max_depth")
    _validate_curve_schema(curve)
    if not _is_clamped_nonperiodic(curve):
        reason = "periodic_not_clamped" if curve.periodic else "unclamped_knot_vector"
        return _control_polygon_fallback(
            curve,
            chord_tolerance=tolerance,
            max_segments=budget,
            closure_tolerance=closure_limit,
            fallback_reason=reason,
        )
    prepared = _prepare(curve)
    spans = _knot_spans(prepared)
    if len(spans) > budget:
        raise NurbsApproximationError(
            "knot_spans_exceed_budget",
            f"nonzero_knot_spans={len(spans)}, max_segments={budget}; "
            "no knot span was dropped",
        )

    evaluation_cache: dict[float, Vec2] = {}

    def evaluate(parameter: float) -> Vec2:
        if parameter not in evaluation_cache:
            evaluation_cache[parameter] = prepared.evaluate(parameter)
        return evaluation_cache[parameter]

    def estimate(start_parameter: float, end_parameter: float, start: Vec2, end: Vec2) -> float:
        width = end_parameter - start_parameter
        errors = [
            _point_segment_distance(
                evaluate(start_parameter + width * fraction), start, end
            )
            for fraction in _ERROR_SAMPLE_FRACTIONS
        ]
        result = max(errors, default=0.0)
        if not math.isfinite(result):
            raise NurbsApproximationError(
                "non_finite_error_estimate",
                f"interval=[{start_parameter}, {end_parameter}]",
            )
        return result

    next_identifier = 0

    def make_interval(start_parameter: float, end_parameter: float, depth: int) -> _Interval:
        nonlocal next_identifier
        start_point = evaluate(start_parameter)
        end_point = evaluate(end_parameter)
        interval = _Interval(
            identifier=next_identifier,
            start_parameter=start_parameter,
            end_parameter=end_parameter,
            start_point=start_point,
            end_point=end_point,
            estimated_error=estimate(
                start_parameter, end_parameter, start_point, end_point
            ),
            depth=depth,
        )
        next_identifier += 1
        return interval

    leaves: dict[int, _Interval] = {}
    refinement_queue: list[tuple[float, int]] = []
    true_start = evaluate(prepared.start)
    true_end = evaluate(prepared.end)
    closure_gap = _distance(true_start, true_end)
    closed = closure_gap <= closure_limit
    if closed and budget < 3:
        raise NurbsApproximationError(
            "closed_curve_budget_too_small",
            f"closed curve requires at least 3 segments, max_segments={budget}",
        )

    def requires_refinement(interval: _Interval) -> bool:
        return (
            interval.estimated_error > tolerance
            or _distance(interval.start_point, interval.end_point) <= _GEOMETRIC_EPSILON
        )

    def add(interval: _Interval) -> None:
        leaves[interval.identifier] = interval
        if requires_refinement(interval):
            priority = (
                math.inf
                if _distance(interval.start_point, interval.end_point)
                <= _GEOMETRIC_EPSILON
                else interval.estimated_error
            )
            heapq.heappush(refinement_queue, (-priority, interval.identifier))

    for span_start, span_end in spans:
        add(make_interval(span_start, span_end, 0))

    while refinement_queue and len(leaves) < budget:
        _negative_priority, identifier = heapq.heappop(refinement_queue)
        interval = leaves.get(identifier)
        if interval is None or not requires_refinement(interval):
            continue
        if interval.depth >= depth_limit:
            raise NurbsApproximationError(
                "maximum_subdivision_depth",
                f"interval=[{interval.start_parameter}, {interval.end_parameter}], "
                f"estimated_error={interval.estimated_error}",
            )
        midpoint = 0.5 * (interval.start_parameter + interval.end_parameter)
        if not interval.start_parameter < midpoint < interval.end_parameter:
            raise NurbsApproximationError(
                "parameter_resolution_exhausted",
                f"interval=[{interval.start_parameter}, {interval.end_parameter}]",
            )
        del leaves[identifier]
        add(make_interval(interval.start_parameter, midpoint, interval.depth + 1))
        add(make_interval(midpoint, interval.end_parameter, interval.depth + 1))

    ordered = sorted(leaves.values(), key=lambda interval: interval.start_parameter)
    for first, second in zip(ordered, ordered[1:]):
        if first.end_parameter != second.start_parameter:
            raise NurbsApproximationError(
                "parameter_gap",
                f"{first.end_parameter} != {second.start_parameter}; curve coverage is incomplete",
            )

    maximum_error = max(interval.estimated_error for interval in ordered)
    budget_relaxed = maximum_error > tolerance

    segments: list[LineCurveUV] = []
    segment_count = len(ordered)
    for index, interval in enumerate(ordered):
        start_point = true_start if index == 0 else interval.start_point
        end_point = true_end if index == segment_count - 1 else interval.end_point
        if closed and index == segment_count - 1:
            end_point = true_start
        if _distance(start_point, end_point) <= _GEOMETRIC_EPSILON:
            raise NurbsApproximationError(
                "degenerate_line_segment",
                f"segment={index}, parameter=[{interval.start_parameter}, "
                f"{interval.end_parameter}]; no segment was silently dropped",
            )
        line = LineCurveUV(
            start_uv=start_point,
            end_uv=end_point,
            curve_id=(
                f"{curve.curve_id}:line:{index:04d}"
                if curve.curve_id is not None
                else f"nurbs-line:{index:04d}"
            ),
            metadata={
                "generated_by": _ADAPTIVE_METHOD,
                "source_curve_type": curve.type,
                "source_curve_id": curve.curve_id,
                "source_curve_metadata": copy.deepcopy(curve.metadata),
                "segment_index": index,
                "segment_count": segment_count,
                "parameter_start": interval.start_parameter,
                "parameter_end": interval.end_parameter,
                "estimated_chord_error": interval.estimated_error,
            },
        )
        try:
            line.validate()
        except ProfileSchemaError as exc:
            raise NurbsApproximationError(
                "invalid_generated_line", f"segment={index}: {exc}"
            ) from exc
        segments.append(line)

    metadata = NurbsApproximationMetadata(
        original_curve_type=curve.type,
        source_curve_id=curve.curve_id,
        segment_count=len(segments),
        requested_chord_tolerance=tolerance,
        effective_chord_tolerance=max(tolerance, maximum_error),
        maximum_estimated_chord_error=maximum_error,
        maximum_segment_budget=budget,
        budget_relaxed=budget_relaxed,
        closed=closed,
        closure_gap_before_enforcement=closure_gap,
        degree=prepared.degree,
        rational=curve.rational,
        parameter_domain=(prepared.start, prepared.end),
        knot_span_count=len(spans),
        estimator_samples_per_segment=len(_ERROR_SAMPLE_FRACTIONS),
        method=_ADAPTIVE_METHOD,
        evaluation_mode="homogeneous_de_boor",
        error_estimate_available=True,
        fallback_reason=None,
        source_control_point_count=len(curve.control_points_uv),
        source_polygon_segment_count=None,
        collapsed_duplicate_vertex_count=0,
    )
    return NurbsLineApproximation(tuple(segments), metadata)


def _minimum_segment_budget(
    curve: NurbsCurveUV, *, closure_tolerance: float
) -> int:
    _validate_curve_schema(curve)
    if _is_clamped_nonperiodic(curve):
        prepared = _prepare(curve)
        minimum = len(_knot_spans(prepared))
        if _distance(prepared.evaluate(prepared.start), prepared.evaluate(prepared.end)) <= closure_tolerance:
            minimum = max(minimum, 3)
        return minimum

    vertices, _removed = _collapse_consecutive_vertices(curve.control_points_uv)
    if len(vertices) < 2:
        raise NurbsApproximationError(
            "degenerate_control_polygon",
            "the NURBS has fewer than two distinct consecutive control vertices",
        )
    closed = bool(curve.periodic or _distance(vertices[0], vertices[-1]) <= closure_tolerance)
    if closed:
        if _distance(vertices[0], vertices[-1]) <= closure_tolerance:
            vertices.pop()
        if len(set(vertices)) < 3:
            raise NurbsApproximationError(
                "degenerate_closed_control_polygon",
                "a closed NURBS fallback requires at least three distinct vertices",
            )
        # Three segments are topologically sufficient, but uniform selection
        # can choose three collinear vertices even when a later vertex makes
        # the full polygon valid.  Find the first actually executable budget
        # so the profile-level allocator never fails before using capacity it
        # already has.
        last_error: NurbsApproximationError | None = None
        for candidate_budget in range(3, len(vertices) + 1):
            try:
                result = _control_polygon_fallback(
                    curve,
                    chord_tolerance=1.0,
                    max_segments=candidate_budget,
                    closure_tolerance=closure_tolerance,
                    fallback_reason=(
                        "periodic_not_clamped"
                        if curve.periodic
                        else "unclamped_knot_vector"
                    ),
                )
            except NurbsApproximationError as exc:
                last_error = exc
                continue
            return len(result.segments)
        if last_error is not None:
            raise last_error
        raise NurbsApproximationError(
            "degenerate_closed_control_polygon",
            "no executable closed control-polygon budget exists",
        )
    return 1


def _refinement_priority(approximation: NurbsLineApproximation) -> float:
    metadata = approximation.metadata
    if not metadata.budget_relaxed:
        return -math.inf
    if metadata.maximum_estimated_chord_error is None:
        # Unknown fallback error remains eligible, while allocation count in
        # the caller's sort key prevents one fallback from monopolising budget.
        return math.inf
    return float(metadata.maximum_estimated_chord_error)


def convert_profile_schema_nurbs_to_lines(
    schema: ProfileSchema,
    *,
    chord_tolerance: float,
    max_curves_per_loop: int,
    max_segments_per_nurbs: int,
    closure_tolerance: float = 1.0e-9,
    max_depth: int = 32,
) -> tuple[ProfileSchema, dict[str, Any]]:
    """Replace every NURBS in a complete schema without dropping transitions.

    Capacity is enforced per loop.  Existing Line/Arc/Circle curves consume
    capacity first.  Every NURBS receives its minimum complete representation,
    then remaining capacity is allocated one segment at a time, fairly among
    still-budget-limited curves.  Any impossible representation fails with an
    auditable error instead of removing a curve, loop, profile, or transition.
    """

    if not isinstance(schema, ProfileSchema):
        raise NurbsApproximationError(
            "wrong_schema_type", f"expected ProfileSchema, got {type(schema).__name__}"
        )
    tolerance = _validate_positive_float(chord_tolerance, "chord_tolerance")
    loop_capacity = _validate_positive_int(max_curves_per_loop, "max_curves_per_loop")
    curve_capacity = _validate_positive_int(
        max_segments_per_nurbs, "max_segments_per_nurbs"
    )
    closure_limit = _validate_positive_float(
        closure_tolerance, "closure_tolerance", allow_zero=True
    )
    depth_limit = _validate_positive_int(max_depth, "max_depth")
    try:
        schema.validate()
    except ProfileSchemaError as exc:
        raise NurbsApproximationError("invalid_profile_schema", str(exc)) from exc

    converted_profiles: list[ProfileSpec] = []
    loop_reports: list[dict[str, Any]] = []
    source_curve_count = 0
    output_curve_count = 0
    replacement_count = 0
    budget_relaxed_count = 0
    fallback_count = 0
    available_errors: list[float] = []
    all_replacements_have_error = True

    for profile_index, profile in enumerate(schema.profiles):
        converted_loops: list[ProfileLoop] = []
        for loop_index, loop in enumerate(profile.loops):
            source_curve_count += len(loop.curves)
            nurbs_entries = [
                (curve_index, curve)
                for curve_index, curve in enumerate(loop.curves)
                if isinstance(curve, NurbsCurveUV)
            ]
            fixed_curve_count = len(loop.curves) - len(nurbs_entries)
            if fixed_curve_count > loop_capacity:
                raise NurbsApproximationError(
                    "loop_capacity_exceeded",
                    f"profile={profile.profile_id!r}, loop={loop.loop_id!r}: "
                    f"non_nurbs_curves={fixed_curve_count} > max_curves_per_loop={loop_capacity}",
                )

            minimum_budgets = [
                _minimum_segment_budget(curve, closure_tolerance=closure_limit)
                for _curve_index, curve in nurbs_entries
            ]
            if any(minimum > curve_capacity for minimum in minimum_budgets):
                curve_offset = next(
                    index
                    for index, minimum in enumerate(minimum_budgets)
                    if minimum > curve_capacity
                )
                source_index = nurbs_entries[curve_offset][0]
                raise NurbsApproximationError(
                    "per_nurbs_capacity_exceeded",
                    f"profile={profile.profile_id!r}, loop={loop.loop_id!r}, "
                    f"curve_index={source_index}: minimum_segments="
                    f"{minimum_budgets[curve_offset]} > max_segments_per_nurbs={curve_capacity}",
                )
            minimum_total = fixed_curve_count + sum(minimum_budgets)
            if minimum_total > loop_capacity:
                raise NurbsApproximationError(
                    "loop_capacity_exceeded",
                    f"profile={profile.profile_id!r}, loop={loop.loop_id!r}: "
                    f"minimum_complete_curves={minimum_total} > "
                    f"max_curves_per_loop={loop_capacity}; no source curve was dropped",
                )

            allocations = list(minimum_budgets)
            approximations = [
                approximate_nurbs_as_lines(
                    curve,
                    chord_tolerance=tolerance,
                    max_segments=allocation,
                    closure_tolerance=closure_limit,
                    max_depth=depth_limit,
                )
                for (_curve_index, curve), allocation in zip(nurbs_entries, allocations)
            ]
            used_curve_count = fixed_curve_count + sum(
                len(approximation.segments) for approximation in approximations
            )

            while used_curve_count < loop_capacity:
                candidates = [
                    index
                    for index, approximation in enumerate(approximations)
                    if allocations[index] < curve_capacity
                    and approximation.metadata.budget_relaxed
                ]
                if not candidates:
                    break
                selected = min(
                    candidates,
                    key=lambda index: (
                        allocations[index],
                        -_refinement_priority(approximations[index]),
                        index,
                    ),
                )
                allocations[selected] += 1
                previous_count = len(approximations[selected].segments)
                approximations[selected] = approximate_nurbs_as_lines(
                    nurbs_entries[selected][1],
                    chord_tolerance=tolerance,
                    max_segments=allocations[selected],
                    closure_tolerance=closure_limit,
                    max_depth=depth_limit,
                )
                used_curve_count += (
                    len(approximations[selected].segments) - previous_count
                )

            replacement_by_index = {
                source_index: approximation
                for (source_index, _curve), approximation in zip(
                    nurbs_entries, approximations
                )
            }
            converted_curves: list[Any] = []
            curve_reports: list[dict[str, Any]] = []
            for source_index, curve in enumerate(loop.curves):
                approximation = replacement_by_index.get(source_index)
                if approximation is None:
                    converted_curves.append(curve)
                    continue
                output_start = len(converted_curves)
                generated_segments = tuple(
                    replace(
                        segment,
                        curve_id=(
                            segment.curve_id
                            if curve.curve_id is not None
                            else (
                                f"profile:{profile_index}:loop:{loop_index}:"
                                f"source:{source_index}:line:{segment_index}"
                            )
                        ),
                    )
                    for segment_index, segment in enumerate(approximation.segments)
                )
                converted_curves.extend(generated_segments)
                metadata = approximation.metadata
                report_entry = {
                    "source_curve_index": source_index,
                    "source_curve_id": curve.curve_id,
                    "output_curve_start": output_start,
                    "output_curve_count": len(generated_segments),
                    "metadata": metadata.to_dict(),
                }
                curve_reports.append(report_entry)
                replacement_count += 1
                budget_relaxed_count += int(metadata.budget_relaxed)
                fallback_count += int(not metadata.error_estimate_available)
                if metadata.maximum_estimated_chord_error is None:
                    all_replacements_have_error = False
                else:
                    available_errors.append(metadata.maximum_estimated_chord_error)

            converted_loop = replace(loop, curves=tuple(converted_curves))
            try:
                converted_loop.validate()
            except ProfileSchemaError as exc:
                raise NurbsApproximationError(
                    "invalid_converted_loop",
                    f"profile={profile.profile_id!r}, loop={loop.loop_id!r}: {exc}",
                ) from exc
            converted_loops.append(converted_loop)
            output_curve_count += len(converted_curves)
            loop_reports.append(
                {
                    "profile_index": profile_index,
                    "profile_id": profile.profile_id,
                    "loop_index": loop_index,
                    "loop_id": loop.loop_id,
                    "source_curve_count": len(loop.curves),
                    "output_curve_count": len(converted_curves),
                    "max_curves_per_loop": loop_capacity,
                    "replacements": curve_reports,
                }
            )
        converted_profiles.append(replace(profile, loops=tuple(converted_loops)))

    converted = replace(schema, profiles=tuple(converted_profiles))
    try:
        converted.validate()
    except ProfileSchemaError as exc:
        raise NurbsApproximationError("invalid_converted_schema", str(exc)) from exc
    report: dict[str, Any] = {
        "schema": "cad_vla_flow.nurbs_replacement_report.v1",
        "replacement_count": replacement_count,
        "source_curve_count": source_curve_count,
        "output_curve_count": output_curve_count,
        "source_nurbs_count": replacement_count,
        "chord_tolerance": tolerance,
        "max_error": (
            max(available_errors, default=0.0)
            if all_replacements_have_error
            else None
        ),
        "maximum_available_estimated_error": max(available_errors, default=None),
        "error_estimate_complete": all_replacements_have_error,
        "budget_relaxed_count": budget_relaxed_count,
        "fallback_count": fallback_count,
        "max_curves_per_loop": loop_capacity,
        "max_segments_per_nurbs": curve_capacity,
        "curve_drop_count": 0,
        "loops": loop_reports,
    }
    return converted, report


def convert_profile_specs_nurbs_to_lines(
    profile_specs: Sequence[Mapping[str, Any]],
    *,
    chord_tolerance: float,
    max_curves_per_loop: int,
    max_segments_per_nurbs: int,
    closure_tolerance: float = 1.0e-9,
    max_depth: int = 32,
    support_plane: SupportPlane | Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop-in mapping-level adapter for profile-target asset builders."""

    try:
        schema = ProfileSchema.from_profile_specs(
            profile_specs,
            source={"nurbs_replacement_requested": True},
            support_plane=support_plane,
        )
    except ProfileSchemaError as exc:
        raise NurbsApproximationError("invalid_profile_specs", str(exc)) from exc
    converted, report = convert_profile_schema_nurbs_to_lines(
        schema,
        chord_tolerance=chord_tolerance,
        max_curves_per_loop=max_curves_per_loop,
        max_segments_per_nurbs=max_segments_per_nurbs,
        closure_tolerance=closure_tolerance,
        max_depth=max_depth,
    )
    return converted.to_profile_specs(), report


__all__ = [
    "NurbsApproximationError",
    "NurbsApproximationMetadata",
    "NurbsLineApproximation",
    "approximate_nurbs_as_lines",
    "convert_profile_schema_nurbs_to_lines",
    "convert_profile_specs_nurbs_to_lines",
]
