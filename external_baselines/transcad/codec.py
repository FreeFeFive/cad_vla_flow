"""Mapping between native TransCAD hierarchy and quantized DeepCAD vectors.

DeepCAD commands: Line=0, Arc=1, Circle=2, EOS=3, SOL=4, EXT=5.
The 16 argument slots are x,y,alpha,flag,r,theta,phi,gamma,px,py,pz,
size,e1,e2,boolean,extent. This module leaves all eleven EXT slots intact.
Loop continuous coordinates and refiner offsets use quantized-bin units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import EOS, EXTRUSION, LOOP

LINE, ARC, CIRCLE, DC_EOS, SOL, EXT = range(6)


@dataclass
class NativeSequence:
    types: np.ndarray
    loop_coords: np.ndarray
    extrusion_params: np.ndarray
    primitive_kinds: np.ndarray | None = None

    def targets(self, *, device=None, bins: int = 256) -> dict[str, torch.Tensor]:
        """Return unbatched training targets; stack these to form a minibatch."""
        if self.primitive_kinds is not None:
            active = np.broadcast_to((self.primitive_kinds >= 0)[..., None], self.loop_coords.shape).copy()
            active[..., 2:4] &= (self.primitive_kinds != LINE)[..., None]
        else:
            active = self.loop_coords != -1
        if np.any((self.loop_coords[active] < 0) | (self.loop_coords[active] > bins - 1)):
            raise ValueError("loop coordinate outside quantization range; no clipping is performed")
        quantized = np.where(active, np.rint(self.loop_coords), -1).astype(np.int64)
        ext_mask = self.types == EXTRUSION
        ext = np.rint(self.extrusion_params).astype(np.int64)
        if np.any((ext[ext_mask] < 0) | (ext[ext_mask] >= bins)):
            raise ValueError("extrusion parameter outside vocabulary")
        return dict(types=torch.as_tensor(self.types, device=device, dtype=torch.long),
                    loop_coords=torch.as_tensor(quantized, device=device, dtype=torch.long),
                    loop_coords_float=torch.as_tensor(self.loop_coords, device=device, dtype=torch.float32),
                    extrusion_params=torch.as_tensor(ext, device=device, dtype=torch.long))


def _arc_midpoint(start: np.ndarray, end: np.ndarray, alpha: float, flag: float,
                  bins: int) -> np.ndarray:
    angle = alpha / bins * (2 * np.pi)
    chord = end - start
    length = np.linalg.norm(chord)
    if length < 1e-10 or not 0 < angle < 2 * np.pi:
        raise ValueError("DeepCAD arc has zero chord or invalid sweep")
    # DeepCAD flag=1 denotes the CCW arc from start to end.
    left = np.array([-chord[1], chord[0]]) / length
    orientation = 1 if flag == 1 else -1
    center = (start + end) / 2 + orientation * left * length / (2 * np.tan(angle / 2))
    half = orientation * angle / 2
    rotation = np.array([[np.cos(half), -np.sin(half)], [np.sin(half), np.cos(half)]])
    return center + rotation @ (start - center)


def from_deepcad(vector: np.ndarray, *, max_steps: int = 16,
                 max_primitives: int = 16, bins: int = 256) -> NativeSequence:
    """Parse a numericalized [commands,17] sequence without a CAD dependency.

    Coordinates and sweep bins may be fractional to preserve continuous GT.
    Capacity overflow/unknown commands fail explicitly rather than truncating.
    """
    vector = np.asarray(vector, dtype=np.float64)
    if vector.ndim != 2 or vector.shape[1] != 17:
        raise ValueError("expected DeepCAD array [commands,17]")
    types = np.full(max_steps, EOS, dtype=np.int64)
    coords = np.full((max_steps, max_primitives, 6), -1.0)
    extrusion = np.full((max_steps, 11), -1.0)
    kinds = np.full((max_steps, max_primitives), -1, dtype=np.int64)
    position = 0
    pending: list[np.ndarray] = []

    def reserve():
        if position >= max_steps - 1:
            raise ValueError("native high-level capacity exceeded (must reserve EOS)")

    def flush():
        nonlocal position
        if not pending:
            return
        reserve()
        if len(pending) > max_primitives:
            raise ValueError("native primitive capacity exceeded")
        if any(int(row[0]) == CIRCLE for row in pending) and len(pending) != 1:
            raise ValueError("a native circle must be the sole primitive of its loop")
        start = pending[-1][1:3]
        for i, row in enumerate(pending):
            command = int(row[0])
            end = row[1:3]
            if command == CIRCLE:
                center, radius = end, row[5]
                if radius <= 0:
                    raise ValueError("nonpositive circle radius")
                left = center - np.array([radius, 0])
                right = center + np.array([radius, 0])
                primitive = np.concatenate((left, right, left))
            elif command == LINE:
                primitive = np.concatenate((start, [-1, -1], end))
            else:
                primitive = np.concatenate((start, _arc_midpoint(start, end, row[3], row[4], bins), end))
            coords[position, i] = primitive
            kinds[position, i] = command
            start = end
        types[position] = LOOP
        position += 1
        pending.clear()

    for row in vector:
        command = int(row[0])
        if row[0] != command or command not in range(6):
            raise ValueError("unknown DeepCAD command")
        if command in (LINE, ARC, CIRCLE):
            pending.append(row)
        elif command == SOL:
            flush()
        elif command == EXT:
            flush()
            reserve()
            types[position] = EXTRUSION
            extrusion[position] = row[6:17]
            position += 1
        else:
            flush()
            break
    else:
        flush()
    return NativeSequence(types, coords, extrusion, kinds)


def _arc_parameters(start: np.ndarray, mid: np.ndarray, end: np.ndarray,
                    bins: int) -> tuple[float, int]:
    matrix = 2 * np.stack((mid - start, end - start))
    right = np.array([mid @ mid - start @ start, end @ end - start @ start])
    if abs(np.linalg.det(matrix)) < 1e-9:
        raise ValueError("predicted arc points are collinear")
    center = np.linalg.solve(matrix, right)
    angles = np.arctan2(np.stack((start, mid, end))[:, 1] - center[1],
                        np.stack((start, mid, end))[:, 0] - center[0])
    ccw_end = (angles[2] - angles[0]) % (2 * np.pi)
    ccw_mid = (angles[1] - angles[0]) % (2 * np.pi)
    flag = int(ccw_mid < ccw_end)
    sweep = ccw_end if flag else (2 * np.pi - ccw_end)
    return sweep / (2 * np.pi) * bins, flag


def to_deepcad(sequence: NativeSequence, *, bins: int = 256) -> np.ndarray:
    """Decode native coordinates, retaining raw predicted EXT/boolean values.

    Primitive types are inferred from unrefined quantized coordinates by sample
    and supplied as primitive_kinds; they are not an auxiliary learned head.
    If kinds are omitted, exact dummy/equal-endpoint conventions are inferred.
    Closed-loop parameter sharing uses the preceding primitive's end point as
    start, including last->first, as specified in the paper and DeepCAD format.
    Invalid geometry raises rather than substituting a line or repairing a path.
    """
    rows: list[np.ndarray] = []
    saw_eos = False

    def command_row(command: int) -> np.ndarray:
        row = np.full(17, -1.0)
        row[0] = command
        return row

    for h, token in enumerate(sequence.types):
        if token == EOS:
            saw_eos = True
            break
        if token == EXTRUSION:
            row = command_row(EXT)
            row[6:17] = sequence.extrusion_params[h]
            rows.append(row)
            continue
        if token != LOOP:
            raise ValueError("unknown native high-level token")
        primitives = []
        for p, primitive in enumerate(sequence.loop_coords[h]):
            if sequence.primitive_kinds is None:
                if np.all(primitive == -1):
                    break
                kind = LINE if np.all(primitive[2:4] == -1) else (
                    CIRCLE if np.allclose(primitive[:2], primitive[4:], atol=1e-7) else ARC)
            else:
                kind = int(sequence.primitive_kinds[h, p])
                if kind == -1:
                    break
            if kind not in (LINE, ARC, CIRCLE):
                raise ValueError("unknown inferred primitive kind")
            primitives.append((kind, primitive))
        if not primitives:
            raise ValueError("predicted loop has no primitive")
        if len(primitives) != 1 and any(kind == CIRCLE for kind, _ in primitives):
            raise ValueError("circle appears in a multi-primitive loop")
        rows.append(command_row(SOL))
        for p, (kind, primitive) in enumerate(primitives):
            if not np.isfinite(primitive).all():
                raise ValueError("nonfinite predicted primitive")
            # A dummy is a categorical sentinel, never a sketch coordinate.
            # In particular, a partly dummy midpoint must not become an arc
            # control point or a circle diameter endpoint. Validate before the
            # coordinate-to-native projection could hide the invalid sentinel.
            active = np.ones(6, dtype=bool)
            if kind == LINE:
                if not np.all(primitive[2:4] == -1):
                    raise ValueError("predicted line midpoint must be fully dummy")
                active[2:4] = False
            if np.any(primitive[active] == -1):
                raise ValueError("dummy coordinate inside active predicted primitive")
            row = command_row(kind)
            start = primitives[p - 1][1][4:6]
            if kind == CIRCLE:
                row[1:3] = (primitive[:2] + primitive[2:4]) / 2
                row[5] = np.linalg.norm(primitive[2:4] - primitive[:2]) / 2
                if row[5] <= 0:
                    raise ValueError("predicted circle has zero radius")
            else:
                row[1:3] = primitive[4:6]
                if kind == ARC:
                    row[3], row[4] = _arc_parameters(start, primitive[2:4], primitive[4:6], bins)
            rows.append(row)
    if not saw_eos:
        raise ValueError("native high-level sequence has no predicted EOS")
    rows.append(command_row(DC_EOS))
    return np.stack(rows)


def sampled_sequence(sample: dict[str, torch.Tensor], batch_index: int = 0) -> NativeSequence:
    def array(name: str) -> np.ndarray:
        return sample[name][batch_index].detach().cpu().numpy()
    return NativeSequence(array("types"), array("loop_coords"),
                          array("extrusion_params"), array("primitive_kinds"))
