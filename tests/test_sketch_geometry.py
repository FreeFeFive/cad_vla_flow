"""Analytic validity cases that closure/radius-only compilation cannot detect."""
import math

import pytest

from cad_vla_flow.profile_schema import CircleCurveUV, LineCurveUV, ProfileLoop, ProfileSchema, ProfileSpec, SupportPlane
from minimal_cad.cad_validation import _arc
from minimal_cad.sketch_geometry import SketchGeometryError, validate_sketch_geometry


def polygon(points, *, outer=True, name="outer"):
    return ProfileLoop(loop_id=name, is_outer=outer, curves=tuple(
        LineCurveUV(start_uv=a, end_uv=points[(i + 1) % len(points)]) for i, a in enumerate(points)))


def rectangle(x0=-5, y0=-5, x1=5, y1=5, *, outer=True, name="outer"):
    return polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], outer=outer, name=name)


def circle(x=0, y=0, radius=1, *, outer=False, name="hole"):
    return ProfileLoop(loop_id=name, is_outer=outer,
                       curves=(CircleCurveUV(center_uv=(x, y), radius=radius),))


def schema(*loop_sets):
    plane = SupportPlane.from_origin_normal((0, 0, 0), (0, 0, 1))
    return ProfileSchema(profiles=tuple(ProfileSpec(profile_id=str(i), sketch_id="one_sketch",
        plane=plane, loops=tuple(loops)) for i, loops in enumerate(loop_sets)))


def test_rectangle_with_two_circle_holes_has_analytic_area():
    report = validate_sketch_geometry(schema([rectangle(), circle(-2, 0), circle(2, 0, name="hole2")]))
    assert report["hole_count"] == 2
    assert report["profile_area_mm2"] == pytest.approx([100 - 2 * math.pi])
    assert report["geometry_repaired"] is False


@pytest.mark.parametrize("hole,code", [
    (circle(8, 0), "hole_outside_outer"),
    (circle(5, 0), "loop_intersection"),
    (circle(4, 0), "loop_intersection"),
    (rectangle(-1, -1, 6, 1, outer=False, name="hole"), "loop_intersection"),
])
def test_invalid_hole_is_rejected_instead_of_deleted(hole, code):
    with pytest.raises(SketchGeometryError, match=code) as error:
        validate_sketch_geometry(schema([rectangle(), hole]))
    assert error.value.path.startswith("profiles[0]")


@pytest.mark.parametrize("second", [circle(.5, 0, name="hole2"), circle(2, 0, name="hole2")])
def test_hole_overlap_and_tangency_are_rejected(second):
    with pytest.raises(SketchGeometryError, match="loop_intersection"):
        validate_sketch_geometry(schema([rectangle(), circle(), second]))


def test_nested_holes_are_rejected():
    with pytest.raises(SketchGeometryError, match="nested_holes"):
        validate_sketch_geometry(schema([rectangle(), circle(radius=2), circle(radius=.5, name="hole2")]))


def test_self_crossing_lines_reject_closed_bowtie():
    with pytest.raises(SketchGeometryError, match="self_intersection"):
        validate_sketch_geometry(schema([polygon([(-2, -2), (2, 2), (-2, 2), (2, -2)])]))


def test_overlapping_line_segments_are_rejected():
    with pytest.raises(SketchGeometryError, match="self_intersection"):
        validate_sketch_geometry(schema([polygon([(-2, 0), (2, 0), (0, 0), (0, 2)])]))


def test_two_semicircle_arcs_share_endpoints_without_overlap():
    loop = ProfileLoop(loop_id="outer", is_outer=True, curves=(
        _arc((-2, 0), (0, -2), (2, 0)), _arc((2, 0), (0, 2), (-2, 0))))
    report = validate_sketch_geometry(schema([loop, circle(radius=.5)]))
    assert report["profile_area_mm2"] == pytest.approx([3.75 * math.pi])


def test_arc_and_line_half_disk_contains_hole_above_chord():
    loop = ProfileLoop(loop_id="outer", is_outer=True, curves=(
        _arc((3, 0), (0, 3), (-3, 0)), LineCurveUV(start_uv=(-3, 0), end_uv=(3, 0))))
    report = validate_sketch_geometry(schema([loop, circle(0, 1, .25)]))
    assert report["profile_area_mm2"] == pytest.approx([4.5 * math.pi - .0625 * math.pi])
    with pytest.raises(SketchGeometryError, match="hole_outside_outer"):
        validate_sketch_geometry(schema([loop, circle(0, -1, .25)]))


def test_major_arc_orientation_and_containment_use_middle_point():
    # Midpoint occurs after more than half a revolution from the start. The
    # cross product of start/mid radial vectors alone gives the wrong sign.
    arc = _arc((3, 0), (-1.5, -math.sqrt(6.75)), (0, -3))
    assert arc.normal_sign == 1
    loop = ProfileLoop(loop_id="outer", is_outer=True, curves=(
        arc, LineCurveUV(start_uv=(0, -3), end_uv=(3, 0))))
    report = validate_sketch_geometry(schema([loop, circle(-1, 0, .2)]))
    assert report["profile_area_mm2"][0] == pytest.approx(6.75 * math.pi + 4.5 - .04 * math.pi)


def test_coincident_arc_overlap_rejected():
    loop = ProfileLoop(loop_id="outer", is_outer=True, curves=(
        _arc((2, 0), (0, 2), (-2, 0)), _arc((-2, 0), (0, 2), (2, 0))))
    with pytest.raises(SketchGeometryError, match="self_intersection"):
        validate_sketch_geometry(schema([loop]))


def test_hole_tangent_to_circular_arc_is_rejected_analytically():
    loop = ProfileLoop(loop_id="outer", is_outer=True, curves=(
        _arc((3, 0), (0, 3), (-3, 0)), LineCurveUV(start_uv=(-3, 0), end_uv=(3, 0))))
    with pytest.raises(SketchGeometryError, match="loop_intersection"):
        validate_sketch_geometry(schema([loop, circle(0, 2.5, .5)]))


def test_disconnected_profile_inside_another_profiles_hole_is_valid():
    report = validate_sketch_geometry(schema([circle(radius=5, outer=True, name="outer"), circle(radius=3)],
                                             [circle(radius=1, outer=True, name="outer")]))
    assert report["profile_count"] == 2
    assert report["profile_area_mm2"] == pytest.approx([16 * math.pi, math.pi])


@pytest.mark.parametrize("second,code", [
    (circle(0, 0, 1, outer=True, name="outer"), "profile_overlap"),
    (circle(5, 0, 1, outer=True, name="outer"), "profile_intersection"),
    (circle(6, 0, 1, outer=True, name="outer"), "profile_intersection"),
])
def test_overlapping_or_touching_profiles_are_not_merged_silently(second, code):
    with pytest.raises(SketchGeometryError, match=code):
        validate_sketch_geometry(schema([circle(radius=5, outer=True, name="outer")], [second]))
