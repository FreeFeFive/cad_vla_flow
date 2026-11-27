"""Representation tests compare physical geometry, not shifted UV origins."""
import copy
import math

import numpy as np
import pytest

from external_baselines.native_codec import (
    ARC, CIRCLE, EOS, EXT, LINE, SOL, RepresentationError, angles_plane,
    decode_sequence, encode_schema, plane_angles,
)


def plane():
    return {"origin": [2., -3., 4.], "normal": [-1., 0., 0.],
            "axis_u": [0., -1., 0.], "axis_v": [0., 0., 1.]}


def circle_loop(center=(0., 0.), radius=1., outer=True):
    return {"is_outer": outer, "curves": [{"type": "Circle3D", "center_uv": list(center),
                                             "radius": radius, "normal_sign": 1}]}


def polygon_loop(points, outer=True):
    return {"is_outer": outer, "curves": [
        {"type": "Line3D", "start_uv": list(point), "end_uv": list(points[(i + 1) % len(points)])}
        for i, point in enumerate(points)]}


def arc_loop(clockwise=False, major=False):
    sweep = 3 * math.pi / 2 if major else math.pi
    sign = -1 if clockwise else 1
    end = [3 * math.cos(sign * sweep), 3 * math.sin(sign * sweep)]
    mid = [3 * math.cos(sign * sweep / 2), 3 * math.sin(sign * sweep / 2)]
    return {"is_outer": True, "curves": [
        {"type": "Arc3D", "start_uv": [3., 0.], "mid_uv": mid,
         "end_uv": end, "center_uv": [0., 0.], "radius": 3.},
        {"type": "Line3D", "start_uv": end, "end_uv": [3., 0.]}]}


def make_schema(*loop_sets):
    return {"profiles": [{"plane": plane(), "loops": list(loops)} for loops in loop_sets]}


def encode(schema, **overrides):
    kwargs = dict(operation="CutFeatureOperation", extent="OneSideFeatureExtentType",
                  distance_mm=-2.75, center=[0., 0., 0.], scale=100., max_length=60, quantize=False)
    kwargs.update(overrides)
    return encode_schema(schema, **kwargs)


def decode(sequence, **overrides):
    kwargs = dict(center=[0., 0., 0.], scale=100., quantized=False)
    kwargs.update(overrides)
    return decode_sequence(sequence.commands, sequence.parameters, **kwargs)


def world(plane, point):
    return (np.asarray(plane["origin"]) + point[0] * np.asarray(plane["axis_u"])
            + point[1] * np.asarray(plane["axis_v"]))


def assert_same_profile(before, after):
    np.testing.assert_allclose(before["plane"]["normal"], after["plane"]["normal"], atol=1e-12)
    expected_loops = sorted(before["loops"], key=lambda loop: not loop["is_outer"])
    assert len(expected_loops) == len(after["loops"])
    for original, reconstructed in zip(expected_loops, after["loops"]):
        assert original["is_outer"] == reconstructed["is_outer"]
        assert len(original["curves"]) == len(reconstructed["curves"])
        for a, b in zip(original["curves"], reconstructed["curves"]):
            assert a["type"] == b["type"]
            keys = {"Line3D": ("start_uv", "end_uv"),
                    "Circle3D": ("center_uv",),
                    "Arc3D": ("start_uv", "mid_uv", "end_uv", "center_uv")}[a["type"]]
            for key in keys:
                np.testing.assert_allclose(world(before["plane"], a[key]),
                                           world(after["plane"], b[key]), atol=2e-11)
            if "radius" in a:
                assert a["radius"] == pytest.approx(b["radius"], abs=1e-11)


@pytest.mark.parametrize("angles", [
    [0., 0., 0.], [math.pi, 0., 0.], [math.pi / 2, -math.pi / 2, 1.2],
    [2.3, -2.7, -1.8], [1.7, 2.9, 2.8],
])
def test_plane_angles_preserve_negative_axes_and_quadrants(angles):
    original = angles_plane(angles, [2., -3., 4.])
    rebuilt = angles_plane(plane_angles(original), original["origin"])
    for key in ("origin", "normal", "axis_u", "axis_v"):
        np.testing.assert_allclose(rebuilt[key], original[key], atol=1e-12)


@pytest.mark.parametrize("loop", [circle_loop((3., -4.), 2.),
    polygon_loop([(-3., -2.), (4., -2.), (4., 2.), (-3., 2.)]),
    arc_loop(), arc_loop(clockwise=True), arc_loop(major=True),
    arc_loop(clockwise=True, major=True)])
def test_float_roundtrip_preserves_world_circle_lines_and_signed_arcs(loop):
    schema = make_schema([loop])
    sequence = encode(schema)
    actions = decode(sequence)
    assert len(actions) == 1
    assert actions[0]["operation"] == "CutFeatureOperation"
    assert actions[0]["extent"] == "OneSideFeatureExtentType"
    assert actions[0]["distance_mm"] == pytest.approx(-2.75)
    assert_same_profile(schema["profiles"][0], actions[0]["schema"]["profiles"][0])


def test_float_roundtrip_keeps_profiles_and_holes_without_deletion():
    outer = polygon_loop([(-5., -5.), (5., -5.), (5., 5.), (-5., 5.)])
    hole1, hole2 = circle_loop((-2., 0.), .7, False), circle_loop((2., 0.), .8, False)
    schema = make_schema([hole1, outer, hole2], [circle_loop((8., 0.), 1.)])
    sequence = encode(schema)
    actions = decode(sequence)
    assert len(actions) == 2
    for before, action in zip(schema["profiles"], actions):
        assert_same_profile(before, action["schema"]["profiles"][0])
    assert sum(int(command == EXT) for command in sequence.commands[:sequence.length]) == 2
    assert sum(int(command == SOL) for command in sequence.commands[:sequence.length]) == 4


def test_float_mode_accepts_native_256_boundary_without_clipping_audit_failure():
    schema = make_schema([circle_loop()])
    schema["profiles"][0]["plane"]["normal"] = [0., 0., -1.]
    schema["profiles"][0]["plane"]["axis_u"] = [-1., 0., 0.]
    schema["profiles"][0]["plane"]["axis_v"] = [0., 1., 0.]
    sequence = encode(schema)
    assert sequence.parameters[sequence.commands == EXT, 5].item() == pytest.approx(256.)
    assert_same_profile(schema["profiles"][0], decode(sequence)[0]["schema"]["profiles"][0])


def test_capacity_error_instead_of_truncation_and_eos_padding():
    schema = make_schema([circle_loop()], [circle_loop((5., 0.))])
    sequence = encode(schema, max_length=7)
    assert sequence.length == 7
    assert sequence.commands.tolist() == [SOL, CIRCLE, EXT, SOL, CIRCLE, EXT, EOS]
    with pytest.raises(RepresentationError, match="capacity"):
        encode(schema, max_length=6)
    padded = encode(schema, max_length=12)
    assert padded.length == 7
    assert (padded.commands[7:] == EOS).all()
    assert (padded.parameters[7:] == -1).all()


@pytest.mark.parametrize("malformation", ["curve_before_sol", "unfinished", "missing_eos",
    "empty_loop", "unknown_command", "nonfinite", "out_of_range", "unsupported_extent",
    "unsupported_operation", "zero_radius", "mixed_circle_loop", "fractional_command",
    "fractional_operation"])
def test_invalid_sequences_are_rejected(malformation):
    sequence = encode(make_schema([circle_loop()]), max_length=4)
    commands, parameters = sequence.commands.copy(), sequence.parameters.copy()
    if malformation == "curve_before_sol":
        commands, parameters = commands[1:], parameters[1:]
    elif malformation == "unfinished":
        commands, parameters = commands[[0, 1, 3]], parameters[[0, 1, 3]]
    elif malformation == "missing_eos":
        commands, parameters = commands[:-1], parameters[:-1]
    elif malformation == "empty_loop":
        commands, parameters = commands[[0, 2, 3]], parameters[[0, 2, 3]]
    elif malformation == "unknown_command":
        commands[0] = 6
    elif malformation == "nonfinite":
        parameters[1, 0] = np.nan
    elif malformation == "out_of_range":
        parameters[1, 0] = 257
    elif malformation == "unsupported_extent":
        parameters[2, 15] = 1
    elif malformation == "unsupported_operation":
        parameters[2, 14] = 0
    elif malformation == "zero_radius":
        parameters[1, 4] = 0
    elif malformation == "mixed_circle_loop":
        commands = np.array([SOL, CIRCLE, LINE, EXT, EOS])
        parameters = np.stack([parameters[0], parameters[1], parameters[1], parameters[2], parameters[3]])
    elif malformation == "fractional_command":
        commands = commands.astype(float)
        commands[1] = 2.7
    elif malformation == "fractional_operation":
        parameters[2, 14] = 1.4
    with pytest.raises(RepresentationError):
        decode_sequence(commands, parameters, center=[0., 0., 0.], scale=100., quantized=False)


def test_quantized_sequence_is_8bit_and_has_explicit_lossy_geometry():
    schema = make_schema([circle_loop()])
    sequence = encode(schema, quantize=True)
    assert np.issubdtype(sequence.parameters.dtype, np.integer)
    assert ((sequence.parameters >= -1) & (sequence.parameters <= 255)).all()
    actions = decode(sequence, quantized=True)
    assert len(actions) == 1
    assert actions[0]["distance_mm"] != pytest.approx(-2.75, abs=1e-5)
