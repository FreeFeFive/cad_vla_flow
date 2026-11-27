"""Build held-out targets for a same-part inference probe.

Oracle actions are used only to create a new goal STEP and its evaluation label.
They are never a model prediction and must never be used to repair a prediction.
All outputs live in a fresh directory; existing source assets remain read-only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping

FREECAD = "/usr/lib/freecad/bin/freecadcmd-python3"
KERNEL_MARKER = "CAD_PROBE_KERNEL_JSON="


def _plain(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_steps(paths: Mapping[str, str | Path], *, comparisons=(), freecad_cmd=FREECAD,
                  timeout=120) -> dict[str, Any]:
    """Read STEP shapes and compare exact kernel volumes, without editing them."""
    payload = {"paths": {key: str(Path(value).resolve()) for key, value in paths.items()},
               "comparisons": list(comparisons)}
    env = {**os.environ, "CAD_PROBE_KERNEL_PAYLOAD": json.dumps(payload)}
    completed = subprocess.run([str(freecad_cmd), str(Path(__file__).resolve())],
                               env=env, capture_output=True, text=True, timeout=timeout)
    lines = [line[len(KERNEL_MARKER):] for line in completed.stdout.splitlines()
             if line.startswith(KERNEL_MARKER)]
    if completed.returncode != 0 or len(lines) != 1:
        raise RuntimeError(f"FreeCAD inspection failed ({completed.returncode}): "
                           f"{completed.stdout[-2000:]} {completed.stderr[-2000:]}")
    result = json.loads(lines[0])
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def _kernel_main():
    import Part

    def xyz(vector):
        return [float(vector.x), float(vector.y), float(vector.z)]

    def summary(shape):
        faces = []
        for index, face in enumerate(shape.Faces):
            u0, u1, v0, v1 = face.ParameterRange
            faces.append({"face_id": index, "surface_type": type(face.Surface).__name__,
                          "origin": xyz(face.CenterOfMass),
                          "normal": xyz(face.normalAt((u0+u1)/2, (v0+v1)/2)),
                          "area_mm2": float(face.Area)})
        box = shape.BoundBox
        return {"valid": bool(shape.isValid()), "solid_count": len(shape.Solids),
                "volume_mm3": float(shape.Volume), "area_mm2": float(shape.Area),
                "bounds_mm": [box.XMin, box.YMin, box.ZMin, box.XMax, box.YMax, box.ZMax],
                "faces": faces}

    try:
        payload = json.loads(os.environ["CAD_PROBE_KERNEL_PAYLOAD"])
        shapes = {}
        for name, path in payload["paths"].items():
            shape = Part.Shape()
            shape.read(path)
            if shape.isNull():
                raise ValueError(f"empty STEP shape: {path}")
            shapes[name] = shape
        output = {"shapes": {name: summary(shape) for name, shape in shapes.items()},
                  "comparisons": {}}
        for first, second in payload["comparisons"]:
            a, b = shapes[first], shapes[second]
            difference = abs(float(a.cut(b).Volume)) + abs(float(b.cut(a).Volume))
            output["comparisons"][f"{first}__{second}"] = {
                "symmetric_difference_mm3": difference,
                "symmetric_difference_relative": difference / max(abs(a.Volume), abs(b.Volume), 1e-12),
            }
    except Exception as error:
        output = {"error": f"{type(error).__name__}: {error}"}
    print(KERNEL_MARKER + json.dumps(output, allow_nan=False), flush=True)


def oracle_action(record: Mapping[str, Any], spec: Mapping[str, Any], variation: Mapping[str, Any]):
    """Clone GT, apply one admitted perturbation, and re-encode its FSQ labels.

    The shape is a single circle. Allowed changes are exactly one of signed
    distance, radius, or support pointer. They are intentionally modest and
    predeclared, without searching for targets the model can solve.
    """
    import torch
    from minimal_cad.quantizer import Quantizers

    target = {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor)
              else copy.deepcopy(value) for key, value in record["targets"].items()}
    if int(target["profile_count"]) != 1 or int(target["curve_count"].sum()) != 1:
        raise ValueError("probe currently admits one Circle profile")
    if int(target["curve_type"].flatten()[0]) != 2:
        raise ValueError("probe currently admits one Circle profile")
    known = {"kind", "distance_factor", "radius_factor", "pointer", "label"}
    if set(variation) - known:
        raise ValueError("unrecognized target perturbation")
    kind = variation["kind"]
    expected = {"baseline": set(), "distance": {"distance_factor"},
                "profile": {"radius_factor"}, "support": {"pointer"}}
    if kind not in expected or (set(variation) - {"kind", "label"}) != expected[kind]:
        raise ValueError("exactly one declared perturbation is required")
    if kind == "distance":
        factor = float(variation["distance_factor"])
        if not math.isfinite(factor) or not .8 <= factor <= 1.2 or factor == 1:
            raise ValueError("distance factor must change magnitude by at most 20%")
        target["distance_mm"] *= factor
    elif kind == "profile":
        factor = float(variation["radius_factor"])
        if not math.isfinite(factor) or not .8 <= factor <= 1.2 or factor == 1:
            raise ValueError("radius factor must change magnitude by at most 20%")
        target["profile_values"][0, 0, 0, 4] *= factor
    elif kind == "support":
        pointer = int(variation["pointer"])
        if pointer == int(target["pointer"]):
            raise ValueError("support perturbation must change the support face")
        if not 0 <= pointer < len(record["metadata"]["entities"]):
            raise ValueError("support pointer outside input entity table")
        entity = record["metadata"]["entities"][pointer]
        if entity["entity_type"] != "brep_face" or entity.get("surface_type_id") != 0:
            raise ValueError("support target must be an actual planar BRep face")
        if not bool(record["features"]["pointer_mask"][pointer]):
            raise ValueError("support target is masked as illegal")
        target["pointer"] = torch.tensor(pointer, dtype=torch.long)
        target["pointer_positive_mask"].zero_()
        target["pointer_positive_mask"][pointer] = True
    quantizers = Quantizers(spec["profile_contract"], spec["distance_contract"])
    encoded = quantizers.profile.encode_torch(target["profile_values"], quantizers.profile.slot_kinds,
                                               target["profile_active_mask"])
    target.update(profile_codes=encoded.codes, profile_residual_latent=encoded.residual_latent,
                  profile_residual_unit=encoded.residual_unit)
    target["profile_values"] = quantizers.decode_profile(encoded.codes, encoded.residual_latent,
                                                         target["profile_active_mask"])
    scale = float(record["metadata"]["scale_mm"])
    distance = quantizers.distance.encode_magnitude(abs(float(target["distance_mm"])), scale_mm=scale)
    target.update(distance_code=torch.tensor(distance.code, dtype=torch.long),
                  distance_residual_latent=torch.tensor(distance.atanh_latent, dtype=torch.float32),
                  distance_residual_unit=torch.tensor(distance.unit_residual, dtype=torch.float32))
    target["distance_mm"] = quantizers.decode_distance(target["distance_code"],
        target["distance_residual_latent"], target["direction"], torch.tensor(scale))
    target["distance_values"] = target["distance_mm"] / scale
    return target


def generate_probe_target(record: Mapping[str, Any], spec: Mapping[str, Any],
                          variation: Mapping[str, Any], outdir: str | Path,
                          *, freecad_cmd=FREECAD, surface_points=16384) -> dict[str, Any]:
    """Create exactly one oracle target, never an inferred/selected model action."""
    from cad_foundation.vla.executor import ExecutionContext
    from cad_vla_flow.executor import CompiledProfileFreeCADExecutor
    from cad_vla_flow.surrogate_supervision import FreeCADSurfaceRenderer, SurfaceSamplingConfig
    from minimal_cad.cad_validation import compile_prediction, verify_binding

    if surface_points != 16384:
        raise ValueError("probe surface sampling must match original 16384-point contract")
    output = Path(outdir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    action = oracle_action(record, spec, variation)
    config = {"spec": spec, "cad_validation": {"oracle_contract": True}}
    compiled, ir, schema = compile_prediction(record, action, config)
    verify_binding(compiled, ir)
    metadata = record["metadata"]
    executor = CompiledProfileFreeCADExecutor(freecad_cmd=freecad_cmd, timeout=120,
        point_sample_count=4096, allowed_curve_types=("Line3D", "Circle3D", "Arc3D"))
    context = ExecutionContext(current_step=Path(metadata["current_step"]), goal_step=None,
        current_point_path=Path(metadata["current_point_path"]), goal_point_path=None,
        output_root=output / "oracle_execution", entities=metadata["entities"],
        metadata={"oracle_target_construction": True, "model_accuracy": False})
    result = executor.execute(compiled, ir, context, candidate_id="oracle_target")
    if not result.executed or not result.solid_valid or not result.output_step:
        raise ValueError(f"Oracle target cannot execute: {result.error}")
    target_step = output / "target.step"
    shutil.copy2(result.output_step, target_step)
    inspection = inspect_steps({"target": target_step, "current": metadata["current_step"]},
                               comparisons=[("target", "current")], freecad_cmd=freecad_cmd)
    shape = inspection["shapes"]["target"]
    if not shape["valid"] or shape["solid_count"] != 1 or shape["volume_mm3"] <= 0:
        raise ValueError("New target is not a valid single solid")
    if inspection["comparisons"]["target__current"]["symmetric_difference_mm3"] <= 1e-5:
        raise ValueError("New target makes no material change to the current solid")
    target_surface = output / "target.surface.npz"
    # Stable ID deliberately identical across variants: same random stream.
    sampling_id = f"{metadata['sample_id']}::samepart_probe_sampling"
    renderer = FreeCADSurfaceRenderer(freecad_cmd=freecad_cmd,
        config=SurfaceSamplingConfig(num_points=surface_points, seed=20260914))
    surface_provenance = renderer.render(target_step, target_surface,
        sample_id=sampling_id, work_dir=output / "surface_worker")
    report = {"schema": "minimal_cad.samepart_oracle_target.v1",
        "oracle_target_construction": True, "model_accuracy": False,
        "sample_id": metadata["sample_id"], "variation": dict(variation),
        "goal_step": str(target_step), "goal_point_path": str(target_surface),
        "original_goal_step": metadata["goal_step"],
        "original_goal_point_path": metadata["goal_point_path"],
        "target_step": str(target_step), "target_point_path": str(target_surface),
        "source_scale_mm": metadata["scale_mm"], "oracle_action": _plain(action),
        "signed_distance_mm": float(action["distance_mm"]),
        "operation": int(action["operation"]), "extent": int(action["extent"]),
        "pointer": int(action["pointer"]),
        "profile_schema_json": schema.to_dict(), "inspection": inspection,
        "surface_provenance": surface_provenance,
        "target_sha256": _sha(target_step), "surface_sha256": _sha(target_surface),
        "source_current_sha256": _sha(metadata["current_step"]),
        "evaluation_warning": "Oracle labels only construct the goal and score a frozen prediction; never model inputs."}
    (output / "target_manifest.json").write_text(json.dumps(_plain(report), ensure_ascii=False,
        indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def generate_probe_panel(record: Mapping[str, Any], spec: Mapping[str, Any],
                         variations, outdir: str | Path, *, freecad_cmd=FREECAD):
    """Materialize a predeclared four-condition panel with exact source proof."""
    if len(variations) != 4 or [v["kind"] for v in variations] != [
            "baseline", "distance", "profile", "support"]:
        raise ValueError("Panel must contain exactly baseline/distance/profile/support")
    output = Path(outdir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    meta = record["metadata"]
    proof = inspect_steps({key: meta[key] for key in ("current_step", "target_step", "goal_step")},
        comparisons=[("target_step", "goal_step")], freecad_cmd=freecad_cmd)
    difference = proof["comparisons"]["target_step__goal_step"]
    if difference["symmetric_difference_relative"] > 1e-8:
        raise ValueError("Source goal includes later geometry: not a clean one-edit probe")
    cases = []
    for index, variation in enumerate(variations):
        case_id = f"{index:02d}_{variation['kind']}"
        descriptor = generate_probe_target(record, spec, variation, output / case_id,
                                            freecad_cmd=freecad_cmd)
        descriptor["case_id"] = case_id
        cases.append(descriptor)
    comparisons = inspect_steps({"original_goal": meta["goal_step"],
        **{case["case_id"]: case["goal_step"] for case in cases}},
        comparisons=[("original_goal", cases[0]["case_id"])] + [
            (cases[0]["case_id"], case["case_id"]) for case in cases[1:]],
        freecad_cmd=freecad_cmd)
    if comparisons["comparisons"][f"original_goal__{cases[0]['case_id']}"][
            "symmetric_difference_relative"] > 1e-8:
        raise ValueError("Reconstructed baseline differs from original goal")
    for case in cases[1:]:
        if comparisons["comparisons"][f"{cases[0]['case_id']}__{case['case_id']}"][
                "symmetric_difference_mm3"] <= 1e-5:
            raise ValueError("Perturbed target must differ from the baseline geometry")
    report = {"schema": "minimal_cad.samepart_target_panel.v1",
        "source_row_index": int(meta["row_index"]), "source_sample_id": meta["sample_id"],
        "oracle_target_construction": True, "model_accuracy": False,
        "condition_count": 4, "surface_point_count": 16384, "sampling_base_seed": 20260914,
        "source_inspection": proof, "geometry_exact_source_proof": difference,
        "target_comparisons": comparisons, "cases": cases}
    (output / "targets.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
        allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    _kernel_main()
