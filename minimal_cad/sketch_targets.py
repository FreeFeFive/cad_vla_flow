"""Bounded same-current sketch targets, with independent observation and GT paths.

All sketches belong to one plane and one action. Oracle geometry constructs
the goal and its supervision; the frontend receives only current/goal geometry.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping

import torch

from minimal_cad.data import CAPACITY, CAPACITY_SCHEMA, configure_legacy, sha256
from minimal_cad.io import atomic_json
from minimal_cad.probe_targets import FREECAD, _plain, inspect_steps

PANEL_SCHEMA = "cad_sketch.same_current_target_panel.v1"
SOURCE_DESIGN = "128043_30303218_0000"


def sketch_spec(source_spec: Mapping[str, Any]) -> dict:
    spec = copy.deepcopy(source_spec)
    spec.update(capacity=dict(CAPACITY), capacity_schema=CAPACITY_SCHEMA)
    sizes = {key: CAPACITY[key] for key in ("max_profiles", "max_loops", "max_curves")}
    spec.update(sizes)
    spec["model_config"].update(sizes, architecture_version=2, hierarchy_layers=1)
    spec["sketch_contract"] = {
        "schema": "cad_sketch.one_plane_one_action.v1",
        "one_sketch_per_action": True, "shared_support_pointer": True,
        "shared_operation_extent_direction_distance": True,
        "first_loop_outer_remaining_inner": True,
        "curves": ["Line3D", "Circle3D", "Arc3D"],
        "source_scope": "one_seen_current_part_predeclared_parameter_split",
    }
    return spec


def panel_parameters() -> list[dict]:
    """Declare the panel before model fitting; no model-dependent target search."""
    declared = [
        ("train", "circle", 1.0, 10.0, (0.0, 0.0)),
        ("train", "circle", .8, -.7, (.25, -.15)),
        ("train", "two_profiles", 1.0, 4.0, (0.0, 0.0)),
        ("train", "two_profiles", .85, -.6, (.1, -.1)),
        ("train", "one_hole", 1.0, 3.0, (0.0, 0.0)),
        ("train", "two_holes", 1.0, 3.5, (0.0, 0.0)),
        ("train", "mixed_12", 1.0, 4.5, (0.0, 0.0)),
        ("train", "mixed_12_hole", .9, 2.5, (0.0, -.1)),
        ("val", "two_profiles", .93, 4.4, (-.1, .1)),
        ("val", "one_hole", .92, -.8, (.1, 0.0)),
        ("val", "two_holes", .94, 3.8, (-.1, .05)),
        ("val", "mixed_12", .95, 4.1, (.05, -.05)),
    ]
    counts = {"train": 0, "val": 0}
    cases = []
    for split, family, factor, distance, offset in declared:
        index = counts[split]
        counts[split] += 1
        cases.append({"case_id": f"{split}_{index:02d}_{family}", "split": split,
                      "family": family, "factor": factor,
                      "signed_distance_mm": distance, "offset_uv_mm": list(offset)})
    return cases


def schema_for_case(plane, case: Mapping[str, Any]):
    configure_legacy()
    from cad_vla_flow.profile_schema import (
        CircleCurveUV, LineCurveUV, ProfileLoop, ProfileSchema, ProfileSpec,
    )
    from minimal_cad.cad_validation import _arc

    factor = float(case["factor"])
    du, dv = case["offset_uv_mm"]

    def uv(point):
        return (round(point[0] * factor + du, 3), round(point[1] * factor + dv, 3))

    def circle(center, radius, outer, identity):
        return ProfileLoop(identity, outer, (CircleCurveUV(
            uv(center), round(radius * factor, 3), normal_sign=1 if outer else -1),))

    def polygon(points):
        return ProfileLoop("outer", True, tuple(
            LineCurveUV(uv(point), uv(points[(i + 1) % len(points)]))
            for i, point in enumerate(points)))

    family = case["family"]
    if family == "circle":
        groups = [(circle((0, 0), 1.5, True, "outer"),)]
    elif family == "two_profiles":
        groups = [(circle((-1.15, 0), .65, True, "outer"),),
                  (circle((1.15, 0), .65, True, "outer"),)]
    elif family == "one_hole":
        groups = [(circle((0, 0), 2.2, True, "outer"),
                   circle((0, 0), .8, False, "hole_0"))]
    elif family == "two_holes":
        outer = polygon([(-2.15, -1.3), (2.15, -1.3), (2.15, 1.3), (-2.15, 1.3)])
        groups = [(outer, circle((-1.05, 0), .45, False, "hole_0"),
                   circle((1.05, 0), .45, False, "hole_1"))]
    elif family in ("mixed_12", "mixed_12_hole"):
        # Two semicircular sides and ten straight segments form a toothed cap.
        vertices = [(-1.4, -.8), (1.4, -.8), (1.4, .8), (.7, .8),
                    (.7, 1.2), (.25, 1.2), (.25, .8), (-.25, .8),
                    (-.25, 1.2), (-.7, 1.2), (-.7, .8), (-1.4, .8)]
        curves = []
        for i, start in enumerate(vertices):
            end = vertices[(i + 1) % len(vertices)]
            mid = (2.2, 0) if i == 1 else (-2.2, 0) if i == 11 else None
            curves.append(_arc(uv(start), uv(mid), uv(end)) if mid else LineCurveUV(uv(start), uv(end)))
        loops = [ProfileLoop("outer", True, tuple(curves))]
        if family.endswith("_hole"):
            loops.append(circle((0, -.1), .35, False, "hole_0"))
        groups = [tuple(loops)]
    else:
        raise ValueError(f"Unknown predeclared sketch family: {family}")
    return ProfileSchema(tuple(ProfileSpec(f"profile_{i}", "one_sketch", plane, loops)
                               for i, loops in enumerate(groups)),
                         source={"generator": PANEL_SCHEMA, "oracle_target_construction": True})


def encode_sketch_targets(item: Mapping[str, Any], metadata: Mapping[str, Any],
                          descriptor: Mapping[str, Any], spec: Mapping[str, Any]) -> dict:
    """General complete schema -> shared vertices -> FSQ labels, separate from inputs."""
    from minimal_cad.probe_inputs import encode_probe_targets

    if spec.get("capacity") != CAPACITY or spec.get("capacity_schema") != CAPACITY_SCHEMA:
        raise ValueError("Sketch target encoding requires the versioned P2/L3/C16 contract")
    # The existing observation-independent encoder already traverses every
    # profile/loop/curve and consults data.CAPACITY. It has no circle special case.
    targets = encode_probe_targets(item, metadata, descriptor, spec)
    shape = (CAPACITY["max_profiles"], CAPACITY["max_loops"], CAPACITY["max_curves"], 5)
    if tuple(targets["profile_values"].shape) != shape:
        raise ValueError("Target geometry shape differs from sketch capacity")
    if not torch.isfinite(targets["profile_values"]).all():
        raise ValueError("Nonfinite sketch target")
    return targets


def analytic_edit_check(schema, signed_distance_mm: float, current_volume_mm3: float,
                        inspection: Mapping[str, Any]) -> dict:
    """Independent Green-integral area, unrelated to Part.Face/boolean construction."""
    from cad_vla_flow.profile_schema import CircleCurveUV, LineCurveUV, ArcCurveUV

    areas = []
    for profile in schema.profiles:
        profile_area = 0.0
        for loop in profile.loops:
            signed_area = 0.0
            for curve in loop.curves:
                if isinstance(curve, CircleCurveUV):
                    signed_area += math.pi * curve.radius ** 2
                elif isinstance(curve, LineCurveUV):
                    a, b = curve.start_uv, curve.end_uv
                    signed_area += .5 * (a[0] * b[1] - a[1] * b[0])
                elif isinstance(curve, ArcCurveUV):
                    center, a, b, mid = curve.center_uv, curve.start_uv, curve.end_uv, curve.mid_uv
                    angle = lambda point: math.atan2(point[1] - center[1], point[0] - center[0])
                    ccw = (angle(b) - angle(a)) % (2 * math.pi)
                    delta = ccw if (angle(mid) - angle(a)) % (2 * math.pi) <= ccw + 1e-10 else ccw - 2 * math.pi
                    signed_area += .5 * (center[0] * (b[1] - a[1])
                        - center[1] * (b[0] - a[0]) + curve.radius ** 2 * delta)
                else:
                    raise ValueError("Analytic panel supports Line/Circle/Arc only")
            profile_area += abs(signed_area) * (1 if loop.is_outer else -1)
        if profile_area <= 0:
            raise ValueError("Sketch analytic area must be positive")
        areas.append(profile_area)
    expected_edit = sum(areas) * abs(signed_distance_mm)
    expected_volume = current_volume_mm3 + sum(areas) * signed_distance_mm
    observed_edit = inspection["comparisons"]["target__current"]["symmetric_difference_mm3"]
    observed_volume = inspection["shapes"]["target"]["volume_mm3"]
    tolerance = max(1e-5, expected_edit * 1e-7)
    if abs(observed_volume - expected_volume) > tolerance or abs(observed_edit - expected_edit) > tolerance:
        raise ValueError(f"Independent analytic edit check failed: expected volume/edit "
                         f"{expected_volume}/{expected_edit}, got {observed_volume}/{observed_edit}")
    return {"method": "Green_integral_per_loop_outer_minus_holes",
            "profile_areas_mm2": areas, "expected_edit_volume_mm3": expected_edit,
            "expected_target_volume_mm3": expected_volume, "volume_tolerance_mm3": tolerance,
            "observed_edit_volume_mm3": observed_edit,
            "observed_target_volume_mm3": observed_volume, "pass": True}


def render_encoded_target(record: Mapping[str, Any], targets: Mapping[str, Any],
                          spec: Mapping[str, Any], output: Path, *, freecad_cmd=FREECAD):
    """Execute oracle labels through the same strict compiler as predictions."""
    configure_legacy()
    from cad_foundation.vla.executor import ExecutionContext
    from minimal_cad.sketch_executor import SketchFreeCADExecutor
    from minimal_cad.cad_validation import compile_prediction, verify_binding

    output.mkdir(parents=True, exist_ok=False)
    compiled, ir, schema = compile_prediction(record, targets,
        {"spec": spec, "cad_validation": {"oracle_contract": True}})
    verify_binding(compiled, ir)
    meta = record["metadata"]
    executor = SketchFreeCADExecutor(freecad_cmd=freecad_cmd, timeout=120,
        point_sample_count=4096, allowed_curve_types=("Line3D", "Circle3D", "Arc3D"))
    context = ExecutionContext(current_step=Path(meta["current_step"]), goal_step=None,
        current_point_path=Path(meta["current_point_path"]), goal_point_path=None,
        output_root=output, entities=meta["entities"],
        metadata={"oracle_target_construction": True, "model_accuracy": False})
    result = executor.execute(compiled, ir, context, candidate_id="oracle_target")
    if not result.executed or not result.solid_valid or not result.output_step:
        raise ValueError(f"Oracle sketch failed: executed={result.executed}, "
                         f"solid_valid={result.solid_valid}, error={result.error}, output={result.output_step}")
    return Path(result.output_step), schema


def generate_sketch_panel(source_record: Mapping[str, Any], spec: Mapping[str, Any],
                           outdir: str | Path, *, freecad_cmd=FREECAD) -> dict:
    configure_legacy()
    from cad_vla_flow.profile_schema import SupportPlane
    from cad_vla_flow.surrogate_supervision import FreeCADSurfaceRenderer, SurfaceSamplingConfig

    output = Path(outdir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    meta = source_record["metadata"]
    if meta["design_id"] != SOURCE_DESIGN or int(meta["row_index"]) != 27:
        raise ValueError("Sketch smoke is restricted to the declared seen current row 27")
    pointer = int(source_record["targets"]["pointer"])
    plane = SupportPlane.from_dict(meta["candidate_planes"][pointer])
    current_proof = inspect_steps({"current": meta["current_step"]}, freecad_cmd=freecad_cmd)
    original = current_proof["shapes"]["current"]
    if not original["valid"] or original["solid_count"] != 1:
        raise ValueError("Source current is not a valid single solid")
    cases = []
    # Source masks and scale encode construction labels; frontend features are
    # never consumed by target geometry or regenerated goals.
    item = {"normalization_scale": torch.tensor(meta["scale_mm"]),
            "pointer_mask": source_record["features"]["pointer_mask"],
            "entity_mask": source_record["features"]["entity_mask"]}
    for case in panel_parameters():
        case_dir = output / case["case_id"]
        manifest_path = case_dir / "target_manifest.json"
        if manifest_path.exists():
            descriptor = json.loads(manifest_path.read_text())
            if any(descriptor.get(key) != value for key, value in case.items()):
                raise ValueError("Existing target parameters differ from predeclared panel")
            for key, claim in (("target_step", "target_sha256"), ("goal_point_path", "surface_sha256")):
                if sha256(descriptor[key]) != descriptor[claim]:
                    raise ValueError("Existing target asset changed")
            if descriptor["source_current_sha256"] != sha256(meta["current_step"]):
                raise ValueError("Existing target has a different current STEP")
            if (not descriptor["inspection"]["shapes"]["target"]["valid"]
                    or descriptor["inspection"]["shapes"]["target"]["solid_count"] != 1):
                raise ValueError("Existing target is missing valid single-solid evidence")
            descriptor["analytic_edit"] = analytic_edit_check(
                schema_for_case(plane, case), case["signed_distance_mm"], original["volume_mm3"],
                descriptor["inspection"])
            cases.append(descriptor)
            print(json.dumps({"event": "sketch_target_reused", "case_id": case["case_id"]}), flush=True)
            continue
        if case_dir.exists():
            # Failed native attempts remain inspectable. A retry writes new
            # assets in a fresh child, never replacing its previous evidence.
            attempt = 2
            while (case_dir / f"attempt_{attempt:02d}").exists():
                attempt += 1
            asset_dir = case_dir / f"attempt_{attempt:02d}"
        else:
            asset_dir = case_dir
        asset_dir.mkdir(parents=True, exist_ok=False)
        schema = schema_for_case(plane, case)
        descriptor = {**case, "profile_schema_json": schema.to_dict(), "pointer": pointer,
            "operation": "JoinFeatureOperation" if case["signed_distance_mm"] > 0 else "CutFeatureOperation",
            "extent": "OneSideFeatureExtentType"}
        targets = encode_sketch_targets(item, meta, descriptor, spec)
        result_step, compiled_schema = render_encoded_target(source_record, targets, spec,
            asset_dir / "oracle_execution", freecad_cmd=freecad_cmd)
        target_step = asset_dir / "target.step"
        shutil.copy2(result_step, target_step)
        inspection = inspect_steps({"target": target_step, "current": meta["current_step"]},
            comparisons=[("target", "current")], freecad_cmd=freecad_cmd)
        shape = inspection["shapes"]["target"]
        if not shape["valid"] or shape["solid_count"] != 1 or shape["volume_mm3"] <= 0:
            raise ValueError(f"{case['case_id']}: expected valid, nonempty single solid")
        change = inspection["comparisons"]["target__current"]["symmetric_difference_mm3"]
        if change <= 1e-5:
            raise ValueError(f"{case['case_id']}: oracle has no physical effect")
        if (shape["volume_mm3"] - original["volume_mm3"]) * case["signed_distance_mm"] <= 0:
            raise ValueError("Join/Cut volume change has the wrong direction")
        analytic = analytic_edit_check(schema, case["signed_distance_mm"], original["volume_mm3"], inspection)
        surface = asset_dir / "target.surface.npz"
        renderer = FreeCADSurfaceRenderer(freecad_cmd=freecad_cmd,
            config=SurfaceSamplingConfig(num_points=16384, seed=20260914))
        sampling = renderer.render(target_step, surface,
            sample_id=f"{meta['sample_id']}::sketch_panel_sampling", work_dir=asset_dir / "surface_worker")
        descriptor.update(profile_schema_json=compiled_schema.to_dict(),
            oracle_target_construction=True, model_accuracy=False,
            sample_id=meta["sample_id"], target_step=str(target_step), goal_step=str(target_step),
            target_point_path=str(surface), goal_point_path=str(surface),
            inspection=inspection, analytic_edit=analytic, surface_provenance=sampling,
            target_sha256=sha256(target_step), surface_sha256=sha256(surface),
            source_current_sha256=sha256(meta["current_step"]), oracle_action=_plain(targets))
        atomic_json(case_dir / "target_manifest.json", descriptor)
        cases.append(descriptor)
        print(json.dumps({"event": "sketch_target_generated", "case_id": case["case_id"],
                          "profiles": int(targets["profile_count"]),
                          "max_loops": int(targets["loop_count"].max()),
                          "max_curves": int(targets["curve_count"].max()),
                          "edit_volume_mm3": change}), flush=True)
    report = {"schema": PANEL_SCHEMA, "source_row_index": 27,
        "source_sample_id": meta["sample_id"], "source_design_id": meta["design_id"],
        "source_current_sha256": sha256(meta["current_step"]), "capacity": CAPACITY,
        "capacity_schema": CAPACITY_SCHEMA, "parameters": panel_parameters(),
        "oracle_target_construction": True, "model_accuracy": False,
        "train_count": 8, "val_count": 4, "source_inspection": current_proof,
        "scope": "same_seen_current_predeclared_parameter_split_not_dataset_generalization",
        "cases": cases}
    atomic_json(output / "targets.json", report)
    return report
