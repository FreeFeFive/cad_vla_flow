"""DeepCAD's six-command / sixteen-argument CAD representation.

The command order, 8-bit numericalization, sketch normalization (0.75),
and extrusion fields follow third_party/DeepCAD/cadlib. No FSQ64 or Flow is
used. Robust atan2 plane serialization fixes the upstream polar quadrant
ambiguity for continuation planes; this compatibility change is explicit.
Invalid predicted geometry is rejected, never replaced by a line or GT.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

LINE, ARC, CIRCLE, EOS, SOL, EXT = range(6)
COMMAND_NAMES = ("Line", "Arc", "Circle", "EOS", "SOL", "Ext")
OPERATIONS = ("NewBodyFeatureOperation", "JoinFeatureOperation",
              "CutFeatureOperation", "IntersectFeatureOperation")
EXTENTS = ("OneSideFeatureExtentType", "SymmetricFeatureExtentType", "TwoSidesFeatureExtentType")
ARGUMENT_MASK = np.array([
    [1, 1, 0, 0, 0] + [0] * 11,
    [1, 1, 1, 1, 0] + [0] * 11,
    [1, 1, 0, 0, 1] + [0] * 11,
    [0] * 16, [0] * 16, [0] * 5 + [1] * 11,
], dtype=bool)
SKETCH_FACTOR = 256 / 2 * 0.75 - 1  # upstream SketchBase.normalize


class RepresentationError(ValueError):
    pass


@dataclass
class NativeSequence:
    commands: np.ndarray
    parameters: np.ndarray
    length: int
    parameter_count: int
    clipping_count: int = 0


def plane_angles(plane):
    n = np.asarray(plane["normal"], dtype=float)
    u = np.asarray(plane["axis_u"], dtype=float)
    n /= np.linalg.norm(n)
    u /= np.linalg.norm(u)
    theta = math.acos(float(np.clip(n[2], -1, 1)))
    phi = math.atan2(n[1], n[0])
    ref = np.array([math.cos(theta) * math.cos(phi),
                    math.cos(theta) * math.sin(phi), -math.sin(theta)])
    gamma = math.atan2(float(np.dot(np.cross(ref, u), n)), float(np.dot(ref, u)))
    return np.array([theta, phi, gamma])


def angles_plane(angles, origin):
    theta, phi, gamma = angles
    n = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    ref = np.array([math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), -math.sin(theta)])
    u = ref * math.cos(gamma) + np.cross(n, ref) * math.sin(gamma)
    v = np.cross(n, u)
    return {"origin": np.asarray(origin).tolist(), "normal": n.tolist(),
            "axis_u": u.tolist(), "axis_v": v.tolist()}


def _arc(curve):
    start = np.asarray(curve["start_uv"], float)
    end = np.asarray(curve["end_uv"], float)
    mid = np.asarray(curve["mid_uv"], float)
    if "center_uv" in curve:
        center = np.asarray(curve["center_uv"], float)
    else:
        a, b = mid - start, end - start
        try:
            center = start + np.linalg.solve(2 * np.stack([a, b]), np.array([a @ a, b @ b]))
        except np.linalg.LinAlgError as error:
            raise RepresentationError("degenerate_arc") from error
    radius = float(np.linalg.norm(start - center))
    angles = [math.atan2(*(point - center)[::-1]) for point in (start, mid, end)]
    forward = (angles[2] - angles[0]) % math.tau
    ccw = (angles[1] - angles[0]) % math.tau < forward
    sweep = forward if ccw else math.tau - forward
    if radius <= 0 or not 0 < sweep < math.tau:
        raise RepresentationError("degenerate_arc")
    return start, end, center, radius, sweep, int(ccw)


def _curve_bounds(curve):
    kind = curve["type"]
    if kind == "Line3D":
        return np.array([curve["start_uv"], curve["end_uv"]], float)
    if kind == "Circle3D":
        c, r = np.asarray(curve["center_uv"], float), float(curve["radius"])
        return np.stack([c - r, c + r])
    start, end, center, radius, sweep, flag = _arc(curve)
    angle = math.atan2(*(start - center)[::-1])
    points = [start, end]
    for a in [0, math.pi / 2, math.pi, 3 * math.pi / 2]:
        delta = (a - angle) % math.tau if flag else (angle - a) % math.tau
        if delta <= sweep:
            points.append(center + radius * np.array([math.cos(a), math.sin(a)]))
    return np.stack(points)


def encode_schema(schema, *, operation, extent, distance_mm, center, scale,
                  max_length=60, quantize=True, reject_clipping=True):
    """Serialize one task edit; multiple profiles use native multiple EXT pairs.

    center/scale come only from the fixed task observation. Quantization is
    native 256-level (not FSQ). The float mode audits the adapter independently
    of quantization loss. Capacity errors are explicit and never truncate.
    """
    if not math.isfinite(scale) or scale <= 0:
        raise RepresentationError("invalid_scale")
    op = OPERATIONS.index(operation) if isinstance(operation, str) else int(operation)
    ex = EXTENTS.index(extent) if isinstance(extent, str) else int(extent)
    if op not in range(4) or ex not in range(3):
        raise RepresentationError("unknown_operation_or_extent")
    rows, clipped = [], 0

    def add(command, args=None):
        rows.append([command, *([-1.] * 16 if args is None else args)])

    for profile in schema["profiles"]:
        loops = sorted(profile["loops"], key=lambda loop: not loop["is_outer"])
        if sum(bool(loop["is_outer"]) for loop in loops) != 1:
            raise RepresentationError("native_profile_requires_one_outer")
        first = loops[0]["curves"][0]
        anchor = (np.asarray(first["center_uv"], float) - [float(first["radius"]), 0]
                  if first["type"] == "Circle3D" else np.asarray(first["start_uv"], float))
        bounds = np.concatenate([_curve_bounds(c) for loop in loops for c in loop["curves"]])
        size = float(np.abs(bounds - anchor).max())
        if not math.isfinite(size) or size <= 0:
            raise RepresentationError("empty_or_degenerate_profile")
        factor = SKETCH_FACTOR / size

        def xy(point):
            return (np.asarray(point, float) - anchor) * factor + 128

        for loop in loops:
            add(SOL)
            for curve in loop["curves"]:
                args = np.full(16, -1.)
                if curve["type"] == "Line3D":
                    command = LINE
                    args[:2] = xy(curve["end_uv"])
                elif curve["type"] == "Circle3D":
                    if len(loop["curves"]) != 1:
                        raise RepresentationError("circle_must_be_sole_curve")
                    command = CIRCLE
                    args[:2] = xy(curve["center_uv"])
                    args[4] = float(curve["radius"]) * factor
                elif curve["type"] == "Arc3D":
                    command = ARC
                    _, end, _, _, sweep, flag = _arc(curve)
                    args[:2], args[2], args[3] = xy(end), sweep / math.tau * 256, flag
                else:
                    raise RepresentationError("unsupported_curve:" + curve["type"])
                add(command, args)
        plane = profile["plane"]
        world_anchor = (np.asarray(plane["origin"]) + anchor[0] * np.asarray(plane["axis_u"])
                        + anchor[1] * np.asarray(plane["axis_v"]))
        args = np.full(16, -1.)
        args[5:8] = (plane_angles(plane) / math.pi + 1) / 2 * 256
        origin_norm = (world_anchor - np.asarray(center)) / scale
        distance_norm = float(distance_mm) / scale
        outside = int(np.count_nonzero(np.abs(origin_norm) > 1 + 1e-6)) + int(abs(distance_norm) > 1 + 1e-6) + int(size / scale > 2 + 1e-6)
        clipped += outside
        if reject_clipping and outside:
            raise RepresentationError("native_normalization_would_clip")
        args[8:11] = (origin_norm + 1) / 2 * 256
        args[11] = size / scale / 2 * 256
        args[12:16] = [(distance_norm + 1) / 2 * 256, 128, op, ex]
        add(EXT, args)
    add(EOS)
    if len(rows) > max_length:
        raise RepresentationError(f"native_command_capacity:{len(rows)}>{max_length}")
    length = len(rows)
    while len(rows) < max_length:
        add(EOS)
    array = np.asarray(rows)
    commands, parameters = array[:, 0].astype(np.int64), array[:, 1:]
    if quantize:
        parameters = np.where(ARGUMENT_MASK[commands], np.rint(parameters).clip(0, 255), -1).astype(np.int64)
        parameters[commands == CIRCLE, 4] = np.maximum(parameters[commands == CIRCLE, 4], 1)
        parameters[commands == ARC, 2] = np.maximum(parameters[commands == ARC, 2], 1)
    return NativeSequence(commands, parameters, length, int(ARGUMENT_MASK[commands].sum()), clipped)


def decode_sequence(commands, parameters, *, center, scale, require_eos=True, quantized=True):
    """Decode native tokens to independent world-plane sketch/extrude actions.

    The first loop in each native profile is the outer loop, as in DeepCAD.
    Predicted plane/origin/size and Boolean are retained. No face snapping,
    token replacement, predicted-loop removal, or GT-based repair is applied.
    """
    commands, parameters = np.asarray(commands), np.asarray(parameters, float)
    if commands.ndim != 1 or parameters.shape != (len(commands), 16):
        raise RepresentationError("invalid_sequence_shapes")
    if (not np.isfinite(commands).all() or
            np.any(commands != np.rint(commands)) or
            np.any((commands < LINE) | (commands > EXT))):
        raise RepresentationError("invalid_command_category")
    if not np.isfinite(parameters).all() or not math.isfinite(scale) or scale <= 0:
        raise RepresentationError("nonfinite_sequence_or_scale")
    upper = 255 + 1e-6 if quantized else 256 + 1e-6
    profiles, loops, loop = [], [], None
    saw_eos = False
    for cmd, args in zip(commands, parameters):
        cmd = int(cmd)
        active = args[ARGUMENT_MASK[cmd]]
        if quantized and np.any(active != np.rint(active)):
            raise RepresentationError("noninteger_quantized_parameter")
        categorical = args[[3]] if cmd == ARC else args[[14, 15]] if cmd == EXT else np.empty(0)
        if np.any(categorical != np.rint(categorical)):
            raise RepresentationError("invalid_parameter_category")
        if cmd == EOS:
            saw_eos = True
            if loop is not None or loops:
                raise RepresentationError("unfinished_profile_before_eos")
            break
        if cmd == SOL:
            if loop is not None:
                if not loop:
                    raise RepresentationError("empty_native_loop")
                loops.append(loop)
            loop = []
        elif cmd in (LINE, ARC, CIRCLE):
            if loop is None:
                raise RepresentationError("curve_before_sol")
            active = args[ARGUMENT_MASK[cmd]]
            if np.any(active < 0) or np.any(active > upper):
                raise RepresentationError("native_parameter_out_of_range")
            loop.append((cmd, args.copy()))
        elif cmd == EXT:
            if loop is None or not loop:
                raise RepresentationError("extrusion_without_profile")
            loops.append(loop)
            if np.any(args[5:] < 0) or np.any(args[5:] > upper):
                raise RepresentationError("native_extrusion_parameter_out_of_range")
            operation, extent = int(round(args[14])), int(round(args[15]))
            if operation not in (1, 2) or extent != 0:
                raise RepresentationError("unsupported_operation_or_extent")
            size = args[11] / 256 * 2 * scale
            if size <= 0:
                raise RepresentationError("zero_sketch_size")
            plane = angles_plane((args[5:8] / 256 * 2 - 1) * math.pi,
                                 (args[8:11] / 256 * 2 - 1) * scale + np.asarray(center))
            decoded_loops = []
            for li, encoded in enumerate(loops):
                if any(cmd == CIRCLE for cmd, _ in encoded) and len(encoded) != 1:
                    raise RepresentationError("mixed_circle_loop")
                curves = []
                start = (encoded[-1][1][:2] - 128) * size / SKETCH_FACTOR
                for kind, value in encoded:
                    end = (value[:2] - 128) * size / SKETCH_FACTOR
                    if kind == LINE:
                        curve = {"type": "Line3D", "start_uv": start.tolist(), "end_uv": end.tolist()}
                    elif kind == CIRCLE:
                        radius = value[4] * size / SKETCH_FACTOR
                        if radius <= 0:
                            raise RepresentationError("zero_circle_radius")
                        curve = {"type": "Circle3D", "center_uv": end.tolist(), "radius": radius, "normal_sign": 1}
                    else:
                        angle = value[2] / 256 * math.tau
                        flag = int(round(value[3]))
                        chord = end - start
                        norm = float(np.linalg.norm(chord))
                        if flag not in (0, 1) or norm <= 1e-12 or not 0 < angle < math.tau:
                            raise RepresentationError("degenerate_or_invalid_arc")
                        radius = norm / (2 * math.sin(angle / 2))
                        left = np.array([-chord[1], chord[0]]) / norm
                        arc_center = (start + end) / 2 + (1 if flag else -1) * left * radius * math.cos(angle / 2)
                        initial = math.atan2(*(start - arc_center)[::-1])
                        midpoint_angle = initial + (1 if flag else -1) * angle / 2
                        mid = arc_center + radius * np.array([math.cos(midpoint_angle), math.sin(midpoint_angle)])
                        curve = {"type": "Arc3D", "start_uv": start.tolist(), "end_uv": end.tolist(),
                                 "mid_uv": mid.tolist(), "center_uv": arc_center.tolist(), "radius": radius}
                    curves.append(curve)
                    start = end
                decoded_loops.append({"loop_id": str(li), "is_outer": li == 0, "curves": curves})
            profiles.append({"schema": {"schema": "cad_vla_flow.profile_schema.v1", "source": {"generator": "external_native_256"},
                                        "profiles": [{"profile_id": str(len(profiles)), "sketch_id": str(len(profiles)), "plane": plane, "loops": decoded_loops}]},
                             "operation": OPERATIONS[operation], "extent": EXTENTS[extent],
                             "distance_mm": float((args[12] / 256 * 2 - 1) * scale)})
            loops, loop = [], None
        else:
            raise RepresentationError("unknown_command")
    if require_eos and not saw_eos:
        raise RepresentationError("missing_eos")
    if not profiles:
        raise RepresentationError("empty_action")
    return profiles
