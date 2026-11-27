"""Kernel-side face builder embedded into this project's generated worker.

This module is executed inside FreeCAD, where Part/App and wire_from_loop are
provided by the shared renderer. It has no model, observation or target access.
"""


def face_from_profile(profile):
    loops = profile.get("loops") or []
    outer = [loop for loop in loops if loop.get("is_outer") is True]
    inner = [loop for loop in loops if loop.get("is_outer") is False]
    if len(outer) != 1 or len(outer) + len(inner) != len(loops):
        raise ValueError("sketch_kernel_outer_loop_count: exactly one explicit outer loop required")

    def loop_face(loop):
        wire = wire_from_loop(loop)
        if not wire.isClosed() or not wire.isValid():
            raise ValueError("sketch_kernel_invalid_wire:" + str(loop.get("loop_id")))
        face = Part.Face(wire)
        if not face.isValid() or len(face.Faces) != 1 or face.Area <= 1.0e-12:
            raise ValueError("sketch_kernel_invalid_loop_face:" + str(loop.get("loop_id")))
        return face, wire

    outer_face, outer_wire = loop_face(outer[0])
    holes = [loop_face(loop) for loop in inner]
    area_tolerance = 1.0e-8 * max(1.0, abs(outer_face.Area))
    distance_tolerance = 1.0e-7
    for index, (hole, wire) in enumerate(holes):
        if abs(outer_face.common(hole).Area - hole.Area) > area_tolerance:
            raise ValueError("sketch_kernel_hole_outside_outer:" + str(index))
        if outer_wire.distToShape(wire)[0] <= distance_tolerance:
            raise ValueError("sketch_kernel_hole_touches_outer:" + str(index))
        for other, other_wire in holes[:index]:
            if hole.common(other).Area > area_tolerance or wire.distToShape(other_wire)[0] <= distance_tolerance:
                raise ValueError("sketch_kernel_holes_intersect_or_nest:" + str(index))

    # Role-directed planar subtraction defines holes independently of wire
    # orientation. It does not alter, drop or repair any predicted boundary.
    result = outer_face
    for hole, _wire in holes:
        result = result.cut(hole)
    expected_area = outer_face.Area - sum(hole.Area for hole, _wire in holes)
    if (not result.isValid() or len(result.Faces) != 1
            or abs(result.Area - expected_area) > area_tolerance
            or len(result.Wires) != len(loops) or result.Area <= area_tolerance):
        raise ValueError("sketch_kernel_hole_face_contract_failed")
    face = result.Faces[0]
    expected_normal = profile_normal([profile], face)
    if face.normalAt(0, 0).dot(expected_normal) < 0:
        face.reverse()
    return face
