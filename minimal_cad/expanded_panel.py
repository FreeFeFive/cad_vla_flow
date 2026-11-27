"""A declared train32/val4 extension of the fixed same-current sketch experiment.

The twelve existing observations and labels are reused exactly. Only the 24
new training goals need observation reconstruction and frozen-C feature work.
This module also runs as a minimal FreeCAD measurement worker; torch imports
therefore remain inside CPU preparation functions.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

PANEL_SCHEMA = "cad_sketch.expanded_same_current_panel.v1"
PREFLIGHT_SCHEMA = "cad_sketch.expanded_observation_preflight.v1"
REFERENCE_RUN = Path("/home/amax/LFM/cad_vla_flow_runs/cad_sketch_smoke_20260914_v1")
OUTPUT_ROOT = Path("/home/amax/LFM/cad_vla_flow_runs/cad_sketch_train32_20260914_v1")
SOURCE_CACHE = Path("/data1/LFM_data/cad_vla_flow_runs/cad_minimal_cache_train32_20260914_100700/cache.pt")
FREECAD = "/usr/lib/freecad/bin/freecadcmd-python3"
MARKER = "CAD_EXPANDED_MEASUREMENT="
FAMILIES = ("circle", "two_profiles", "one_hole", "two_holes", "mixed_12", "mixed_12_hole")
CORE_FILES = ("minimal_cad/model.py", "minimal_cad/quantizer.py", "tools/train.py")


def expanded_parameters():
    from minimal_cad.sketch_targets import panel_parameters

    original = panel_parameters()
    training = [copy.deepcopy(case) for case in original if case["split"] == "train"]
    for family in FAMILIES:
        for factor, offset, distance in ((.8, [-.12, .08], 2.0), (.8, [-.12, .08], -.45),
                                          (1.1, [.1, -.05], 5.5), (1.1, [.1, -.05], -1.25)):
            training.append({"case_id": f"train_{len(training):02d}_{family}", "split": "train",
                "family": family, "factor": factor, "offset_uv_mm": offset,
                "signed_distance_mm": distance})
    return training + [copy.deepcopy(case) for case in original if case["split"] == "val"]


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save(path, value):
    from minimal_cad.io import atomic_json

    path = Path(path)
    if path.exists():
        if _json(path) != value:
            raise FileExistsError(f"Refusing to replace existing evidence: {path}")
        return
    atomic_json(path, value)


def tensor_dict_digest(values):
    import torch

    digest = hashlib.sha256()
    for key, tensor in sorted(values.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def assert_tensors_identical(expected, actual, label):
    import torch

    if set(expected) != set(actual):
        raise ValueError(f"{label}: tensor fields differ")
    for key, value in expected.items():
        other = actual[key]
        if value.dtype != other.dtype or value.shape != other.shape or not torch.equal(value, other):
            raise ValueError(f"{label}: tensor changed: {key}")


def _kernel_main():
    import sys
    import Part
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sketch_kernel_metrics import measure_isolated_booleans

    try:
        payload = json.loads(os.environ["CAD_EXPANDED_PAYLOAD"])

        def factory(path):
            def load():
                shape = Part.Shape()
                shape.read(path)
                return shape
            return load

        shapes = {}
        for name, path in payload["paths"].items():
            shape = factory(path)()
            shapes[name] = {"valid": not shape.isNull() and bool(shape.isValid()),
                "solid_count": len(shape.Solids), "volume_mm3": float(shape.Volume),
                "area_mm2": float(shape.Area)}
        output = {"shapes": shapes, "comparisons": {}, "measurement_worker": PANEL_SCHEMA}
        for first, second in payload["comparisons"]:
            metric = measure_isolated_booleans(factory(payload["paths"][first]),
                factory(payload["paths"][second]), factory(payload["current"]))
            if metric.get("kernel_metric_available") is not True:
                raise ValueError(f"Invalid Boolean measurement: {metric}")
            difference = metric["kernel_symmetric_difference_volume"]
            output["comparisons"][f"{first}__{second}"] = {
                "symmetric_difference_mm3": difference,
                "symmetric_difference_relative": difference / max(
                    shapes[first]["volume_mm3"], shapes[second]["volume_mm3"], 1e-12),
                "validated_kernel_metrics": metric}
    except Exception as error:
        output = {"error": type(error).__name__ + ":" + str(error)}
    print(MARKER + json.dumps(output, allow_nan=False), flush=True)


def inspect_steps_validated(paths, *, comparisons=(), current, freecad_cmd=FREECAD):
    payload = {"paths": {key: str(Path(value).resolve()) for key, value in paths.items()},
               "comparisons": list(comparisons), "current": str(Path(current).resolve())}
    completed = subprocess.run([freecad_cmd, str(Path(__file__).resolve())],
        env={**os.environ, "CAD_EXPANDED_PAYLOAD": json.dumps(payload)},
        capture_output=True, text=True, timeout=120)
    lines = [line[len(MARKER):] for line in completed.stdout.splitlines() if line.startswith(MARKER)]
    if completed.returncode or len(lines) != 1:
        raise RuntimeError(f"FreeCAD measurement failed: {completed.returncode}: "
                           f"{completed.stdout[-1500:]} {completed.stderr[-1500:]}")
    result = json.loads(lines[0])
    if "error" in result:
        raise ValueError(result["error"])
    return result


def validate_reference(reference_run, source_cache_path):
    import torch
    from minimal_cad.data import load_cache
    from tools.build_sketch_cache import validate_panel, validate_prepared

    reference_run = Path(reference_run).resolve()
    source_cache_path = Path(source_cache_path).resolve()
    if reference_run != REFERENCE_RUN or source_cache_path != SOURCE_CACHE:
        raise ValueError("Expanded experiment requires the declared immutable reference/source")
    report = _json(reference_run / "cache/cache_report.json")
    if (_sha(reference_run / "cache/cache.pt") != report["cache_sha256"]
            or _sha(reference_run / "cache/preflight.pt") != report["preflight_sha256"]):
        raise ValueError("Reference cache/preflight bytes differ from their receipt")
    reference = load_cache(reference_run / "cache/cache.pt")
    source = load_cache(source_cache_path)
    source_record = source["train"][27]
    prepared = torch.load(reference_run / "cache/preflight.pt", map_location="cpu", weights_only=False)
    if _sha(source_cache_path) != prepared["source_cache_sha256"]:
        raise ValueError("Source cache differs from reference preflight")
    manifest = _json(reference_run / "panel/targets.json")
    if _sha(reference_run / "panel/targets.json") != reference["spec"]["target_panel_sha256"]:
        raise ValueError("Reference panel manifest changed")
    validate_panel(manifest, source_record, reference_run / "panel")
    validate_prepared(prepared, source, source_record,
                      SimpleNamespace(source_index=27, panel_dir=reference_run / "panel"))
    training = _json(reference_run / "train_v2/config.json")
    if training["cache_sha256"] != report["cache_sha256"]:
        raise ValueError("Reference trained model is not bound to this cache")
    project = Path(__file__).resolve().parents[1]
    core_hashes = {key: _sha(project / key) for key in CORE_FILES}
    for key, value in core_hashes.items():
        if training["sources"][key] != value:
            raise ValueError(f"Model/training core changed from reference v2: {key}")
    for key in ("profile_contract", "distance_contract", "capacity", "parameter_execution_contract"):
        if training["spec"][key] != reference["spec"][key]:
            raise ValueError(f"Reference model/cache contract differs: {key}")
    for split in ("train", "val"):
        for index, row in enumerate(reference[split]):
            assert_tensors_identical(prepared[split][index]["targets"], row["targets"], "reference GT")
    binding = {"reference_run": str(reference_run), "source_cache": str(source_cache_path),
        "source_cache_sha256": prepared["source_cache_sha256"],
        "reference_cache_sha256": report["cache_sha256"],
        "reference_cache_report_sha256": _sha(reference_run / "cache/cache_report.json"),
        "reference_panel_sha256": _sha(reference_run / "panel/targets.json"),
        "reference_train_config_sha256": _sha(reference_run / "train_v2/config.json"),
        "reference_preflight_sha256": report["preflight_sha256"],
        "unchanged_model_core_sha256": core_hashes}
    return {"reference": reference, "source_record": source_record, "prepared": prepared,
            "manifest": manifest, "training": training, "binding": binding}


def _copy_exact(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(source, destination)
    if _sha(source) != _sha(destination):
        raise ValueError("Reused STEP/surface bytes differ")


def copy_reused_case(case, row, panel_dir, binding):
    result, record = copy.deepcopy(case), copy.deepcopy(row)
    folder = panel_dir / case["case_id"]
    copied = {"step": folder / "target.step", "surface": folder / "target.surface.npz"}
    _copy_exact(case["target_step"], copied["step"])
    _copy_exact(case["goal_point_path"], copied["surface"])
    result.update(target_step=str(copied["step"]), goal_step=str(copied["step"]),
        target_point_path=str(copied["surface"]), goal_point_path=str(copied["surface"]))
    reuse = {"kind": "immutable_reference_observation_and_label",
        "reference_cache_sha256": binding["reference_cache_sha256"],
        "reference_case_id": case["case_id"], "reference_split": row["metadata"]["split"],
        "reference_row_index": row["metadata"]["row_index"],
        "features_sha256": tensor_dict_digest(row["features"]),
        "targets_sha256": tensor_dict_digest(row["targets"]),
        "step_bytes_identical": True, "surface_bytes_identical": True,
        "reference_target_step": case["target_step"], "reference_goal_point_path": case["goal_point_path"]}
    result["reuse"] = reuse
    record["metadata"].update({key: result[key] for key in
                               ("target_step", "goal_step", "target_point_path", "goal_point_path")})
    record["metadata"].update(reuse=reuse, target_manifest=str(folder / "target_manifest.json"))
    assert_tensors_identical(row["features"], record["features"], "reused features")
    assert_tensors_identical(row["targets"], record["targets"], "reused targets")
    _save(folder / "target_manifest.json", result)
    return result, record


def _fresh_attempt(folder):
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=False)
        return folder
    index = 2
    while (folder / f"attempt_{index:03d}").exists():
        index += 1
    target = folder / f"attempt_{index:03d}"
    target.mkdir(exist_ok=False)
    return target


def generate_new_case(case, source_record, spec, panel_dir):
    import torch
    from cad_vla_flow.profile_schema import SupportPlane
    from cad_vla_flow.surrogate_supervision import FreeCADSurfaceRenderer, SurfaceSamplingConfig
    from minimal_cad.probe_targets import _plain
    from minimal_cad.sketch_targets import schema_for_case, encode_sketch_targets, render_encoded_target, analytic_edit_check

    folder = panel_dir / case["case_id"]
    manifest_path = folder / "target_manifest.json"
    if manifest_path.exists():
        result = _json(manifest_path)
        if any(result[key] != value for key, value in case.items()):
            raise ValueError("Attempted to change a predeclared expanded goal")
        for key, claim in (("target_step", "target_sha256"), ("goal_point_path", "surface_sha256")):
            if _sha(result[key]) != result[claim]:
                raise ValueError("Existing expanded target asset changed")
        if result.get("analytic_edit", {}).get("pass") is not True:
            raise ValueError("Existing target lacks independent analytic evidence")
        return result
    attempt = _fresh_attempt(folder)
    meta = source_record["metadata"]
    pointer = int(source_record["targets"]["pointer"])
    plane = SupportPlane.from_dict(meta["candidate_planes"][pointer])
    schema = schema_for_case(plane, case)
    result = {**case, "profile_schema_json": schema.to_dict(), "pointer": pointer,
        "operation": "JoinFeatureOperation" if case["signed_distance_mm"] > 0 else "CutFeatureOperation",
        "extent": "OneSideFeatureExtentType"}
    item = {"normalization_scale": torch.tensor(meta["scale_mm"]),
            "pointer_mask": source_record["features"]["pointer_mask"],
            "entity_mask": source_record["features"]["entity_mask"]}
    targets = encode_sketch_targets(item, meta, result, spec)
    generated_step, compiled_schema = render_encoded_target(source_record, targets, spec, attempt / "oracle_execution")
    step = attempt / "target.step"
    _copy_exact(generated_step, step)
    inspection = inspect_steps_validated({"target": step, "current": meta["current_step"]},
        comparisons=[("target", "current")], current=meta["current_step"])
    shape = inspection["shapes"]["target"]
    if not shape["valid"] or shape["solid_count"] != 1 or shape["volume_mm3"] <= 0:
        raise ValueError("Expanded target is not one valid nonempty solid")
    analytic = analytic_edit_check(schema, case["signed_distance_mm"],
        inspection["shapes"]["current"]["volume_mm3"], inspection)
    surface = attempt / "target.surface.npz"
    renderer = FreeCADSurfaceRenderer(freecad_cmd=FREECAD,
        config=SurfaceSamplingConfig(num_points=16384, seed=20260914))
    sampling = renderer.render(step, surface, sample_id=f"{meta['sample_id']}::sketch_panel_sampling",
                               work_dir=attempt / "surface_worker")
    result.update(profile_schema_json=compiled_schema.to_dict(), oracle_target_construction=True,
        model_accuracy=False, sample_id=meta["sample_id"], target_step=str(step), goal_step=str(step),
        target_point_path=str(surface), goal_point_path=str(surface), inspection=inspection,
        analytic_edit=analytic, surface_provenance=sampling, target_sha256=_sha(step),
        surface_sha256=_sha(surface), source_current_sha256=_sha(meta["current_step"]),
        oracle_action=_plain(targets), new_training_case=True)
    _save(manifest_path, result)
    print(json.dumps({"event": "expanded_target_generated", "case_id": case["case_id"],
                      "analytic_edit_volume_mm3": analytic["expected_edit_volume_mm3"]}), flush=True)
    return result


def prepare_expansion(reference_pack, output_root):
    import torch
    from minimal_cad.data import load_source
    from minimal_cad.io import source_hashes
    from minimal_cad.probe_inputs import rebuild_probe_observation
    from minimal_cad.sketch_targets import encode_sketch_targets, render_encoded_target

    output_root = Path(output_root).resolve()
    if output_root != OUTPUT_ROOT:
        raise ValueError("Expanded outputs require the declared fresh run root")
    panel_dir = output_root / "panel"
    panel_dir.mkdir(parents=True, exist_ok=True)
    ref = reference_pack["reference"]
    source_record, binding = reference_pack["source_record"], reference_pack["binding"]
    config, receipt, _, _, _, datasets = load_source(ref["spec"]["source_config"], train_limit=28, val_limit=1)
    spec = copy.deepcopy(ref["spec"])
    spec["model_config"] = copy.deepcopy(reference_pack["training"]["model_config"])
    spec["data_expansion"] = {"schema": PANEL_SCHEMA, **binding,
        "train_count": 32, "val_count": 4, "new_training_count": 24,
        "reused_training_count": 8, "reused_validation_count": 4,
        "validation_scope": "previously_observed_fixed_control_not_fresh_holdout",
        "unchanged_model_architecture": True}
    project = Path(__file__).resolve().parents[1]
    spec["source_hashes"] = {str(project / name): value for name, value in source_hashes(project).items()
                              if name.startswith("minimal_cad/")}
    original_cases = {case["case_id"]: case for case in reference_pack["manifest"]["cases"]}
    original_rows = {row["metadata"]["condition_id"]: row for split in ("train", "val") for row in ref[split]}
    rows, cases, observations, audits = {"train": [], "val": []}, [], {}, []
    for parameters in expanded_parameters():
        identity = parameters["case_id"]
        if identity in original_cases:
            case, record = copy_reused_case(original_cases[identity], original_rows[identity], panel_dir, binding)
            audit = {"case_id": identity, "source": "bitwise_reuse", **case["reuse"]}
        else:
            case = generate_new_case(parameters, source_record, spec, panel_dir)
            item, metadata = rebuild_probe_observation(datasets["train"], 27,
                case["goal_point_path"], case["goal_step"], condition_id=identity)
            targets = encode_sketch_targets(item, metadata, case, spec)
            metadata.update(split="train", row_index=len(rows["train"]), sketch_family=case["family"],
                profile_schema_json=copy.deepcopy(case["profile_schema_json"]),
                target_manifest=str(panel_dir / identity / "target_manifest.json"),
                expansion_new_training_case=True)
            record = {"features": {}, "targets": targets, "metadata": metadata}
            receipt_path = panel_dir / identity / "gt_roundtrip.json"
            if receipt_path.exists():
                proof = _json(receipt_path)
                if (proof["target_sha256"] != case["target_sha256"]
                        or proof["targets_sha256"] != tensor_dict_digest(targets)
                        or _sha(proof["roundtrip_step"]) != proof["roundtrip_sha256"]):
                    raise ValueError("Expanded GT roundtrip provenance differs")
            else:
                run = _fresh_attempt(panel_dir / identity / "gt_roundtrip")
                roundtrip_step, _ = render_encoded_target(record, targets, spec, run / "execution")
                inspection = inspect_steps_validated({"target": case["target_step"], "roundtrip": roundtrip_step},
                    comparisons=[("target", "roundtrip")], current=metadata["current_step"])
                difference = inspection["comparisons"]["target__roundtrip"]
                shape = inspection["shapes"]["roundtrip"]
                if (difference["symmetric_difference_relative"] > 1e-7
                        or not shape["valid"] or shape["solid_count"] != 1):
                    raise ValueError(f"Expanded GT tensor roundtrip failed: {identity}: {difference}")
                proof = {"case_id": identity, "target_sha256": case["target_sha256"],
                    "targets_sha256": tensor_dict_digest(targets), "roundtrip_step": str(roundtrip_step),
                    "roundtrip_sha256": _sha(roundtrip_step), "inspection": inspection,
                    "scale_mm": metadata["scale_mm"], "pass": True}
                _save(receipt_path, proof)
            observations[identity] = item
            audit = {"case_id": identity, "source": "new_training_case", "gt_roundtrip": proof,
                     "analytic_edit": case["analytic_edit"]}
        cases.append(case)
        rows[parameters["split"]].append(record)
        audits.append(audit)
        print(json.dumps({"event": "expanded_input_ready", "case_id": identity,
                          "source": audit["source"]}), flush=True)
    manifest = {"schema": PANEL_SCHEMA, "parameters": expanded_parameters(), "cases": cases,
        "train_count": 32, "val_count": 4, "binding": binding,
        "same_current_and_support_plane": True, "fixed_pointer": 6,
        "validation_scope": "previously_observed_fixed_control_not_fresh_holdout"}
    _save(panel_dir / "targets.json", manifest)
    spec["target_panel_sha256"] = _sha(panel_dir / "targets.json")
    return {"schema": PREFLIGHT_SCHEMA, "spec": spec, **rows, "observations": observations,
        "source_config": config, "source_receipt": receipt, "binding": binding,
        "panel_sha256": spec["target_panel_sha256"], "audits": audits,
        "observation_target_separation": True, "trained_frontend": False}


def validate_expansion(prepared, reference_pack, output_root):
    import torch
    from minimal_cad.data import OBSERVATION_FIELDS
    from minimal_cad.sketch_targets import encode_sketch_targets

    if prepared.get("schema") != PREFLIGHT_SCHEMA or prepared["binding"] != reference_pack["binding"]:
        raise ValueError("Expanded preflight reference binding differs")
    if len(prepared["train"]) != 32 or len(prepared["val"]) != 4 or len(prepared["observations"]) != 24:
        raise ValueError("Expanded experiment requires exactly train32/val4 and 24 new observations")
    if prepared["spec"]["model_config"] != reference_pack["training"]["model_config"]:
        raise ValueError("Expanded model configuration changed")
    if (prepared["source_config"] != reference_pack["prepared"]["source_config"]
            or prepared["source_receipt"] != reference_pack["prepared"]["source_receipt"]):
        raise ValueError("Expanded frontend source config/receipt differs from reference")
    for key in ("profile_contract", "distance_contract", "capacity", "capacity_schema", "parameter_execution_contract"):
        if prepared["spec"][key] != reference_pack["reference"]["spec"][key]:
            raise ValueError(f"Expanded quantizer/capacity contract changed: {key}")
    manifest_path = Path(output_root) / "panel/targets.json"
    if _sha(manifest_path) != prepared["panel_sha256"]:
        raise ValueError("Expanded panel changed after preflight")
    manifest = _json(manifest_path)
    parameters = expanded_parameters()
    if manifest["parameters"] != parameters or len(manifest["cases"]) != 36:
        raise ValueError("Expanded panel parameters differ from the declared grid")
    reference = reference_pack["reference"]
    for split, count in (("train", 8), ("val", 4)):
        for index in range(count):
            old, new = reference[split][index], prepared[split][index]
            if new["metadata"]["condition_id"] != old["metadata"]["condition_id"]:
                raise ValueError("Reused training/validation identity or ordering changed")
            assert_tensors_identical(old["features"], new["features"], "reused frontend features")
            assert_tensors_identical(old["targets"], new["targets"], "reused labels")
    allowed = set(OBSERVATION_FIELDS) | {"schema", "normalization_center", "normalization_scale",
        "extent_executable_mask", "extent_direction_compatibility", "extent_distance_valid"}
    seen_hashes, asset_hashes = set(), {}
    expected_source = reference_pack["source_record"]["metadata"]
    all_rows = prepared["train"] + prepared["val"]
    for row, case, expected in zip(all_rows, manifest["cases"], parameters, strict=True):
        meta = row["metadata"]
        if (any(case.get(key) != value for key, value in expected.items())
                or meta["condition_id"] != expected["case_id"] or meta["split"] != expected["split"]):
            raise ValueError("Expanded case/split/order differs; validation cannot enter training")
        if meta["current_step"] != expected_source["current_step"] or int(row["targets"]["pointer"]) != 6:
            raise ValueError("Expanded case changed its declared current/support face")
        for key, claim in (("target_step", "target_sha256"), ("goal_point_path", "surface_sha256")):
            if _sha(case[key]) != case[claim] or meta[key] != case[key]:
                raise ValueError("Expanded target/surface bytes or row asset binding changed")
        if case["target_sha256"] in seen_hashes:
            raise ValueError("Duplicate physical asset across expanded train/validation")
        seen_hashes.add(case["target_sha256"])
        if expected["case_id"] not in prepared["observations"]:
            continue
        item = prepared["observations"][expected["case_id"]]
        if row["features"] or set(item) - allowed:
            raise ValueError("New observation must be input-only and await frozen feature extraction")
        if float(item["normalization_scale"]) != meta["scale_mm"]:
            raise ValueError("Expanded observation scale differs from GT frame")
        for value in item.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError("Expanded observation has nonfinite tensor values")
        provenance = meta["probe_observation_contract"]
        if provenance["ground_truth_conditioning"] is not False:
            raise ValueError("GT conditioning in expanded observation")
        for path, claim in provenance["asset_sha256"].items():
            if path not in asset_hashes:
                asset_hashes[path] = _sha(path)
            if asset_hashes[path] != claim:
                raise ValueError("Expanded source observation asset changed")
        targets = encode_sketch_targets(item, meta, case, prepared["spec"])
        assert_tensors_identical(targets, row["targets"], "new physical-case targets")


if __name__ == "__main__":
    _kernel_main()
