#!/usr/bin/env python3
"""Probe local generalisation on already-seen parts.

The script deliberately does not train.  It constructs three predeclared
counterfactual goals from source parts present in the v13 training cache:

* ``support``: another planar BRep support face, same profile/action/distance;
* ``profile``: a small 0.9x/1.1x UV profile edit, same support/action/distance;
* ``operation``: Join <-> Cut, with every other action field unchanged.
* ``distance``: only the signed distance magnitude changes; support, operation,
  profile, and topology remain unchanged.

The optional ``--coupled-support`` panel is deliberately different from the
legacy single-factor probes.  It switches to a planar face with the opposite
normal, keeps the local sketch shape, lets the support-frame encoder flip the
effective signed distance, and switches Join/Cut so the new action remains a
real Boolean edit rather than an inward additive no-op.

The optional ``--fixed-support-coupled`` panel keeps the original support
pointer and profile frame, while swapping Join/Cut and negating the signed
distance.  It tests the operation--distance coupling without changing face
selection.

Every target is compiled and executed by FreeCAD before it is admitted.  The
frozen v13 actor then receives only the new current/goal observation.  Target
labels are used for scoring and are never used to alter the prediction.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
# Import order matters: ``minimal_cad.quantizer`` imports the legacy
# cad_vla_flow package before ``configure_legacy`` can run.
for _path in (ROOT, Path("/home/amax/LFM"),
              Path("/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src"),
              Path("/data1/models-sht/models/repos/sonata")):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
sys.path.insert(0, str(ROOT))

from minimal_cad.data import (
    DEFAULT_CHECKPOINT, DEFAULT_CONFIG, collate_rows, configure_legacy,
    frozen_features, load_frozen_c,
)
from minimal_cad.io import atomic_json, digest, tensor_digest
from minimal_cad.metrics import discrete_metrics, physical_metrics
from minimal_cad.model import MinimalCADModel, ModelConfig
from minimal_cad.probe_inputs import encode_probe_targets, rebuild_probe_observation
from minimal_cad.probe_targets import inspect_steps, _plain
from minimal_cad.sketch_targets import render_encoded_target
from minimal_cad.sketch_executor import SketchFreeCADExecutor
from minimal_cad.cad_validation import execute_prediction
from tools.train import evaluate, serialize_prediction

FREECAD = "/usr/lib/freecad/bin/freecadcmd-python3"
PROJECT_RUN = ROOT.parent / "cad_vla_flow_runs/cad_samepart128_smoke_20260920_v13"
DEFAULT_CACHE = PROJECT_RUN / "cache/cache.pt"
DEFAULT_CKPT = PROJECT_RUN / "train/final.pt"
DEFAULT_OUT = ROOT.parent / "cad_seen_part_variations_20260920_v1"
SOURCE_MANIFEST = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real1000_20260917_v1/selection/train.jsonl"
VISIBLE_GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "")
LOCK_PATH = Path("/tmp/cad_vla_seen_variations_gpu0.lock" if VISIBLE_GPU == "0"
                 else "/tmp/cad_vla_seen_variations_gpu3.lock")


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def transform_schema(value: dict, factor: float) -> dict:
    """Scale all supported UV geometry around the profile centroid."""
    out = copy.deepcopy(value)
    points: list[list[float]] = []

    def collect(node):
        if isinstance(node, dict):
            for key, child in node.items():
                if key in ("center_uv", "start_uv", "end_uv", "mid_uv") and isinstance(child, list) and len(child) == 2:
                    points.append([float(child[0]), float(child[1])])
                else:
                    collect(child)
        elif isinstance(node, list):
            for child in node:
                collect(child)

    collect(out)
    if not points:
        raise ValueError("profile schema has no editable UV geometry")
    center = np.asarray(points, dtype=np.float64).mean(axis=0)

    def edit(node):
        if isinstance(node, dict):
            for key, child in list(node.items()):
                if key in ("center_uv", "start_uv", "end_uv", "mid_uv") and isinstance(child, list) and len(child) == 2:
                    node[key] = [round(float(center[i] + (float(child[i]) - center[i]) * factor), 6) for i in range(2)]
                elif key == "radius" and isinstance(child, (int, float)):
                    node[key] = round(float(child) * factor, 6)
                else:
                    edit(child)
        elif isinstance(node, list):
            for child in node:
                edit(child)

    edit(out)
    return out


class _ProbeBase:
    """The observation-only dataset contract used by same-part preparation."""

    def __init__(self, source_records, legacy_dataset):
        config = json.loads(DEFAULT_CONFIG.read_text())
        self.base = type("Base", (), {})()
        self.base.training = False
        self.base.num_points = int(config["data"].get("num_points", 512))
        self.base.seed = int(config["data"].get("seed", 20260910))
        self.base.positive_sample_fraction = 0.25
        if not SOURCE_MANIFEST.is_file():
            raise FileNotFoundError(SOURCE_MANIFEST)
        self.base.rows = [json.loads(line) for line in SOURCE_MANIFEST.read_text().splitlines() if line.strip()]
        self.base.manifest = SOURCE_MANIFEST
        self.max_entities = int(config["data"]["max_entities"])
        self.entity_feature_dim = int(config["data"]["entity_feature_dim"])
        self.pointercad_max_edges = int(config["data"]["pointercad_max_edges"])
        self._assets = {}
        for record in source_records:
            metadata = record["metadata"]
            sid = str(metadata["source_sample_id"])
            paths = [Path(path) for path in metadata["probe_observation_contract"]["asset_sha256"] if str(path).endswith(".npz")]
            if not paths or not paths[-1].is_file():
                raise FileNotFoundError(f"No Pointer-CAD asset for {sid}")
            self._assets[sid] = paths[-1]
        for name in ("operation_executable_mask", "extent_executable_mask",
                     "extent_direction_compatibility", "extent_distance_valid"):
            setattr(self, name, getattr(legacy_dataset, name).clone())

    def _pointercad_asset_path(self, sample_id):
        return self._assets[str(sample_id)]

    def __len__(self):
        return len(self.base.rows)


def unique_base_records(cache):
    seen = {}
    for record in cache["train"]:
        sid = str(record["metadata"]["source_sample_id"])
        seen.setdefault(sid, record)
    return list(seen.values())


def _plane_candidates(record):
    metadata = record["metadata"]
    pointer_mask = record["features"]["pointer_mask"].bool()
    original = int(record["targets"]["pointer"])
    values = []
    for index, entity in enumerate(metadata["entities"]):
        if index == original or not bool(pointer_mask[index]):
            continue
        if entity.get("entity_type") != "brep_face" or int(entity.get("surface_type_id", -1)) != 0:
            continue
        plane = metadata.get("candidate_planes", [])[index]
        if plane is not None:
            values.append(index)
    return values


def _opposite_plane_candidate(record):
    """Return a real planar face whose outward normal is opposite the source.

    A support change is only admitted when the current BRep exposes an actual
    opposite face.  Construction-plane slots and unrelated tilted faces are
    rejected so the resulting target remains a meaningful same-part edit.
    """
    metadata = record["metadata"]
    pointer = int(record["targets"]["pointer"])
    source_plane = metadata["candidate_planes"][pointer]
    source_normal = np.asarray(source_plane["normal"], dtype=np.float64)
    candidates = []
    for index in _plane_candidates(record):
        plane = metadata["candidate_planes"][index]
        normal = np.asarray(plane["normal"], dtype=np.float64)
        alignment = float(np.dot(source_normal, normal))
        offset = float(np.linalg.norm(np.asarray(plane["origin"], dtype=np.float64)
                                      - np.asarray(source_plane["origin"], dtype=np.float64)))
        if alignment <= -1.0 + 1.0e-6 and offset > 1.0e-3:
            candidates.append((offset, index))
    if not candidates:
        raise ValueError("no opposite-oriented planar BRep support face")
    # The nearest true opposite face is the least surprising same-part edit.
    return min(candidates)[1]


def _coupled_schema_json(schema, target_support):
    """Place the same local sketch on an opposite-oriented target frame.

    ``encode_probe_targets`` intentionally resolves signed distance from the
    declared profile frame to the selected pointer frame.  We therefore build
    a temporary frame with the target origin but the opposite normal and flip
    its V coordinates.  The lifted 3-D profile stays unchanged while the
    frame alignment is -1, so the encoded signed distance changes sign once.
    """
    payload = copy.deepcopy(schema.to_dict())
    flipped_plane = {
        "origin": list(target_support["origin"]),
        "axis_u": list(target_support["axis_u"]),
        "axis_v": [-float(value) for value in target_support["axis_v"]],
        "normal": [-float(value) for value in target_support["normal"]],
    }
    for profile in payload["profiles"]:
        profile["plane"] = copy.deepcopy(flipped_plane)
        for loop in profile["loops"]:
            for curve in loop["curves"]:
                for key in ("start_uv", "end_uv", "center_uv", "mid_uv", "reference_uv"):
                    value = curve.get(key)
                    if isinstance(value, list) and len(value) == 2:
                        value[1] = -float(value[1])
                points = curve.get("control_points_uv")
                if isinstance(points, list):
                    for point in points:
                        if isinstance(point, list) and len(point) == 2:
                            point[1] = -float(point[1])
                if curve.get("type") in ("Circle3D", "Arc3D") and "normal_sign" in curve:
                    curve["normal_sign"] = -int(curve["normal_sign"])
    return payload


def _descriptor(record, spec, kind, variant_index):
    from dataclasses import replace
    from cad_vla_flow.profile_schema import ProfileSchema

    metadata = record["metadata"]
    targets = record["targets"]
    pointer = int(targets["pointer"])
    operation = int(targets["operation"])
    extent = int(targets["extent"])
    signed_distance = float(targets["distance_mm"])
    distance_source = None
    distance_factor = None
    schema = ProfileSchema.from_dict(metadata["profile_schema_json"])
    if kind == "support":
        candidates = _plane_candidates(record)
        if not candidates:
            raise ValueError("no alternative planar BRep support face")
        new_pointer = candidates[variant_index % len(candidates)]
        support = metadata["candidate_planes"][new_pointer]
        # ``ProfileSchema.reframe`` preserves the original global curve
        # geometry and only changes the pointer frame.  A support-face probe
        # needs the same local UV sketch copied onto the new plane, so replace
        # each ProfileSpec plane while retaining its typed UV curves.
        schema_support = schema.profiles[0].plane.__class__.from_dict(support)
        schema = replace(schema, profiles=tuple(
            replace(profile, plane=schema_support) for profile in schema.profiles
        ))
        pointer = new_pointer
        label = f"face_{new_pointer}"
    elif kind == "coupled_support":
        new_pointer = _opposite_plane_candidate(record)
        support = metadata["candidate_planes"][new_pointer]
        operation_names = spec["operations"]
        supported = {name: index for index, name in enumerate(operation_names)
                     if name in ("JoinFeatureOperation", "CutFeatureOperation")}
        if len(supported) != 2:
            raise ValueError("source contract does not expose Join and Cut")
        source_operation = operation
        operation = (supported["CutFeatureOperation"]
                     if source_operation == supported["JoinFeatureOperation"]
                     else supported["JoinFeatureOperation"])
        source_schema = ProfileSchema.from_dict(metadata["profile_schema_json"])
        schema = ProfileSchema.from_dict(_coupled_schema_json(source_schema, support))
        pointer = new_pointer
        label = f"opposite_face_{new_pointer}_distance_sign_flip"
    elif kind == "fixed_support_coupled":
        operation_names = spec["operations"]
        supported = {name: index for index, name in enumerate(operation_names)
                     if name in ("JoinFeatureOperation", "CutFeatureOperation")}
        if len(supported) != 2:
            raise ValueError("source contract does not expose Join and Cut")
        source_operation = operation
        operation = (supported["CutFeatureOperation"]
                     if source_operation == supported["JoinFeatureOperation"]
                     else supported["JoinFeatureOperation"])
        # The schema stays on the original support frame, so the descriptor
        # itself carries the sign change exactly once.
        signed_distance = -signed_distance
        label = "fixed_face_operation_distance_sign_flip"
    elif kind == "profile":
        factor = (0.90, 1.10)[variant_index % 2]
        schema = ProfileSchema.from_dict(transform_schema(metadata["profile_schema_json"], factor))
        label = f"scale_{factor:.2f}"
    elif kind == "operation":
        names = spec["operations"]
        supported = {name: index for index, name in enumerate(names)
                     if name in ("JoinFeatureOperation", "CutFeatureOperation")}
        if len(supported) != 2:
            raise ValueError("source contract does not expose Join and Cut")
        operation = supported["CutFeatureOperation"] if operation == supported["JoinFeatureOperation"] else supported["JoinFeatureOperation"]
        label = names[operation]
    elif kind == "distance":
        # Keep the action semantics fixed and perturb only the numeric extent.
        # These bounded factors exercise both a smaller and a larger familiar
        # distance without changing its sign or the selected support.
        factors = (0.50, 1.50, 0.75)
        distance_factor = factors[variant_index % len(factors)]
        distance_source = signed_distance
        signed_distance = distance_source * distance_factor
        label = f"distance_scale_{distance_factor:.2f}"
    else:
        raise ValueError(kind)
    result = {
        "pointer": pointer, "operation": operation, "extent": extent,
        "signed_distance_mm": signed_distance,
        "profile_schema_json": schema.to_dict(), "variation_label": label,
    }
    if kind == "coupled_support":
        source_operation_name = spec["operations"][int(targets["operation"])]
        result.update({
            "coupled": True,
            "coupling_rule": "opposite_support_normal => encoded_signed_distance_negated_and_join_cut_swapped",
            "source_pointer": int(targets["pointer"]),
            "source_operation": source_operation_name,
            "source_signed_distance_mm": signed_distance,
            "expected_effective_signed_distance_mm": -signed_distance,
            "target_support_pointer": pointer,
            "target_operation": spec["operations"][operation],
        })
    elif kind == "fixed_support_coupled":
        source_operation_name = spec["operations"][int(targets["operation"])]
        result.update({
            "coupled": True,
            "coupling_rule": "fixed_support => operation_swapped_and_signed_distance_negated",
            "source_pointer": int(targets["pointer"]),
            "source_operation": source_operation_name,
            "source_signed_distance_mm": -signed_distance,
            "expected_effective_signed_distance_mm": signed_distance,
            "target_support_pointer": pointer,
            "target_operation": spec["operations"][operation],
        })
    if kind == "distance":
        result.update({
            "numeric_only": True,
            "distance_scale": distance_factor,
            "source_signed_distance_mm": distance_source,
            "target_signed_distance_mm": signed_distance,
        })
    return result


def _make_probe_record(base, descriptor, dataset, source_index, spec, outdir, case_id):
    """Construct one fresh target and observation with a fixed-point scale pass."""
    outdir.mkdir(parents=True, exist_ok=False)
    metadata0 = copy.deepcopy(base["metadata"])
    item0 = {
        "normalization_scale": torch.tensor(float(metadata0["scale_mm"])),
        "pointer_mask": base["features"]["pointer_mask"],
        "entity_mask": base["features"]["entity_mask"],
    }
    record = {"features": {}, "targets": None, "metadata": metadata0}
    target_step = None
    observation = None
    metadata = metadata0
    targets = None
    for round_id in range(3):
        encode_item = item0 if observation is None else observation
        encode_meta = metadata0 if observation is None else metadata
        targets = encode_probe_targets(encode_item, encode_meta, descriptor, spec)
        oracle_dir = outdir / f"oracle_{round_id:02d}"
        render_metadata = metadata0 if observation is None else metadata
        target_step_result, compiled_schema = render_encoded_target(
            {"metadata": render_metadata, "features": {
                "pointer_mask": base["features"]["pointer_mask"]}},
            targets, spec, oracle_dir, freecad_cmd=FREECAD)
        target_step = outdir / "target.step"
        shutil.copy2(target_step_result, target_step)
        from cad_vla_flow.surrogate_supervision import FreeCADSurfaceRenderer, SurfaceSamplingConfig
        surface = outdir / f"surface_{round_id:02d}.npz"
        FreeCADSurfaceRenderer(
            freecad_cmd=FREECAD,
            config=SurfaceSamplingConfig(num_points=16384, seed=20260920),
        ).render(target_step, surface, sample_id=f"{metadata0['source_sample_id']}::{case_id}::{round_id}",
                 work_dir=outdir / f"surface_worker_{round_id:02d}")
        observation, metadata = rebuild_probe_observation(
            dataset, source_index, surface, target_step,
            condition_id=case_id, source_row_limit=1000,
        )
        # The current BRep is unchanged and its exact support planes are the
        # source contract; preserve these fields after recomputation.
        metadata["entities"] = copy.deepcopy(metadata0["entities"])
        metadata["candidate_planes"] = copy.deepcopy(metadata0["candidate_planes"])
        metadata["profile_schema_json"] = copy.deepcopy(descriptor["profile_schema_json"])
    if target_step is None or observation is None or targets is None:
        raise RuntimeError("target fixed-point generation produced no asset")
    inspection = inspect_steps({"current": metadata0["current_step"], "target": target_step},
                               comparisons=[("target", "current")], freecad_cmd=FREECAD)
    shape = inspection["shapes"]["target"]
    diff = inspection["comparisons"]["target__current"]["symmetric_difference_mm3"]
    if not shape["valid"] or int(shape["solid_count"]) != 1 or float(shape["volume_mm3"]) <= 0:
        raise ValueError(f"invalid target solid: {shape}")
    if diff <= 1e-5:
        raise ValueError("counterfactual target is a geometric no-op")
    final_targets = encode_probe_targets(observation, metadata, descriptor, spec)
    record = {
        "features": {}, "targets": final_targets, "metadata": metadata,
        "observation": observation,
        "target_descriptor": _plain(descriptor), "target_inspection": inspection,
        "target_symmetric_difference_mm3": float(diff),
        "oracle_target_construction": True, "model_accuracy": False,
    }
    return record


def _entry_metrics(prediction, record, diagnostics):
    target = {key: value.unsqueeze(0) for key, value in record["targets"].items()}
    # ``evaluate`` already scores the exact same free actor prediction.  The
    # per-case view below adds the actual metric payload needed for comparison.
    free = diagnostics["free"]
    geometry = diagnostics["free_geometry"]
    return {
        "operation_correct": bool(free["per_task"][0]["operation"]),
        "pointer_correct": bool(free["per_task"][0]["pointer"]),
        "topology_correct": bool(free["per_task"][0]["topology"]),
        "profile_module_exact": bool(free["per_task"][0]["profile_codes_with_topology"]),
        "distance_fsq_correct": bool(free["per_task"][0]["distance_code"]),
        "whole_action_discrete_exact": bool(free["per_task"][0]["whole_action_discrete"]),
        "profile_final_mae_mm": geometry["per_task"][0]["profile_final_mae_mm"],
        "profile_final_max_error_mm": geometry["per_task"][0]["profile_final_max_error_mm"],
        "distance_final_error_mm": geometry["per_task"][0]["distance_final_error_mm"],
        "free_discrete": free,
        "free_geometry": geometry,
    }


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--per-kind", type=int, default=4)
    p.add_argument("--source-bases", type=int, nargs="*", default=None,
                   help="indices in the v13 unique-source list; default searches all")
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--coupled-support", action="store_true",
                   help="run only coupled opposite-face probes with sign/op coupling")
    p.add_argument("--fixed-support-coupled", action="store_true",
                   help="keep support face fixed while swapping operation and distance sign")
    p.add_argument("--distance-only", action="store_true",
                   help="keep support, operation, and profile fixed while changing only distance magnitude")
    p.add_argument("--allow-cache-mismatch", action="store_true",
                   help="evaluate a checkpoint on a separate observation cache when model contracts match")
    return p.parse_args()


def one_prediction(predictions, index):
    return {key: value[index:index + 1].detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in predictions.items()}


def main():
    args = arguments()
    if args.per_kind < 1 or args.per_kind > 4:
        raise ValueError("per-kind must be in 1..4")
    selected_panels = sum(bool(value) for value in (
        args.coupled_support, args.fixed_support_coupled, args.distance_only))
    if selected_panels > 1:
        raise ValueError("coupled-support, fixed-support-coupled, and distance-only are mutually exclusive")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {args.output_dir}")
    physical_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not physical_gpu and args.device.startswith("cuda"):
        raise ValueError("set CUDA_VISIBLE_DEVICES to a physical GPU with sufficient HBM")
    if args.device not in ("cuda:0", "cpu"):
        raise ValueError("device must be cuda:0 or cpu")
    configure_legacy()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cache_identity_match = payload.get("cache_sha256") == digest(args.cache)
    if not cache_identity_match and not args.allow_cache_mismatch:
        raise ValueError("checkpoint/cache identity mismatch; pass --allow-cache-mismatch only for evaluation")
    spec = cache["spec"]
    checkpoint_spec = payload.get("spec")
    if checkpoint_spec != spec:
        if not args.allow_cache_mismatch:
            raise ValueError("checkpoint and cache specs differ")
        # Same-part probe caches carry panel provenance in ``samepart_panel``;
        # the learned model contract must still be exactly identical.
        def model_contract(value):
            return {key: item for key, item in value.items() if key != "samepart_panel"}
        if model_contract(checkpoint_spec) != model_contract(spec):
            raise ValueError("evaluation cache differs in the learned model contract")
        if checkpoint_spec.get("model_config") != spec.get("model_config"):
            raise ValueError("evaluation cache model configuration differs")
        if checkpoint_spec.get("profile_contract") != spec.get("profile_contract"):
            raise ValueError("evaluation cache Profile contract differs")
        if checkpoint_spec.get("distance_contract") != spec.get("distance_contract"):
            raise ValueError("evaluation cache Distance contract differs")
    bases = unique_base_records(cache)
    if args.source_bases is not None:
        bases = [bases[i] for i in args.source_bases]
    if not bases:
        raise ValueError("no source bases")
    # Loading the legacy dataset is bounded to its admitted 4-row smoke view;
    # the observation adapter below only uses its static execution masks.
    from minimal_cad.data import load_source
    source_config, source_receipt, source_vocab, _, _, legacy = load_source(
        DEFAULT_CONFIG, train_limit=1, val_limit=1)
    dataset = _ProbeBase(bases, legacy["train"])
    run = args.output_dir
    run.mkdir(parents=True, exist_ok=False)
    (run / "cases").mkdir()
    atomic_json(run / "status.json", {"status": "PREPARING", "pid": os.getpid()})
    candidate_kinds = (("coupled_support",) if args.coupled_support else
                       ("fixed_support_coupled",) if args.fixed_support_coupled else
                       ("distance",) if args.distance_only else
                       ("support", "profile", "operation"))
    manifest = {
        "schema": "cad_sketch.seen_part_variations.v2", "status": "PREPARING",
        "cache": str(args.cache), "cache_sha256": digest(args.cache),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint),
        "cache_identity_match": cache_identity_match,
        "allow_cache_mismatch": args.allow_cache_mismatch,
        "source_scope": "v13_seen_source_parts_only", "training_updates": 0,
        "rl_enabled": False, "target_generation_model_dependent": False,
        "requested_kinds": {kind: args.per_kind for kind in candidate_kinds},
        "coupled_support": args.coupled_support,
        "fixed_support_coupled": args.fixed_support_coupled,
        "distance_only": args.distance_only,
        "accepted": [], "rejected": [],
    }
    atomic_json(run / "manifest.json", manifest)
    candidates = {kind: [] for kind in candidate_kinds}
    for base_index, base in enumerate(bases):
        for kind in candidates:
            if len(candidates[kind]) >= args.per_kind:
                continue
            source_index = int(base["metadata"].get("samepart_source_row", -1))
            if not 0 <= source_index < len(dataset.base.rows):
                manifest["rejected"].append({"kind": kind, "base_index": base_index, "error": "source row out of manifest"})
                continue
            case_id = f"{kind}_{len(candidates[kind]):02d}_base{base_index:02d}"
            case_dir = run / "cases" / kind / case_id
            try:
                descriptor = _descriptor(base, spec, kind, len(candidates[kind]))
                record = _make_probe_record(base, descriptor, dataset, source_index, spec,
                                            case_dir / "oracle", case_id)
                # The final record is immutable input to the frozen frontend.
                candidates[kind].append({"case_id": case_id, "kind": kind, "base_index": base_index,
                                         "source_index": source_index, "base": base,
                                         "descriptor": descriptor, "record": record})
                manifest["accepted"].append({"case_id": case_id, "kind": kind,
                    "base_index": base_index, "source_sample_id": base["metadata"]["source_sample_id"],
                    "target_symmetric_difference_mm3": record["target_symmetric_difference_mm3"],
                    "target_step": record["metadata"]["target_step"],
                    "target_sha256": sha(record["metadata"]["target_step"])})
                atomic_json(run / "manifest.json", manifest)
                print(json.dumps({"event": "target_admitted", "case_id": case_id,
                                  "kind": kind, "source": base["metadata"]["source_sample_id"]}, ensure_ascii=False), flush=True)
            except Exception as exc:
                manifest["rejected"].append({"kind": kind, "base_index": base_index,
                                              "source_sample_id": base["metadata"]["source_sample_id"],
                                              "error": f"{type(exc).__name__}: {exc}"})
                atomic_json(run / "manifest.json", manifest)
                print(json.dumps({"event": "target_rejected", "kind": kind, "base_index": base_index,
                                  "error": repr(exc)}, ensure_ascii=False), flush=True)
    counts = {key: len(value) for key, value in candidates.items()}
    if any(value != args.per_kind for value in counts.values()):
        manifest.update(status="FAILED_TARGET_PANEL", accepted_counts=counts)
        atomic_json(run / "manifest.json", manifest)
        atomic_json(run / "status.json", {"status": "FAILED_TARGET_PANEL", "accepted_counts": counts})
        raise RuntimeError(f"could not admit {args.per_kind} cases per kind: {counts}")
    if args.preflight_only:
        manifest.update(status="PREFLIGHT_COMPLETE", accepted_counts=counts)
        atomic_json(run / "manifest.json", manifest)
        atomic_json(run / "status.json", {"status": "PREFLIGHT_COMPLETE", "accepted_counts": counts})
        print(json.dumps({"status": "PREFLIGHT_COMPLETE", "counts": counts}, ensure_ascii=False))
        return
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    started = time.monotonic()
    all_cases = [case for kind in candidate_kinds for case in candidates[kind]]
    with LOCK_PATH.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(args.device)
        frontend, initialization = load_frozen_c(
            DEFAULT_CHECKPOINT, source_config, source_receipt, source_vocab, device)
        records = []
        for case in all_cases:
            record = case["record"]
            features = frozen_features(frontend, record["observation"], device)
            from tools.prepare_autonomous_cache import REMOVED_FEATURES
            for key in REMOVED_FEATURES:
                features.pop(key, None)
            # Keep the seen-part probe on the same actor contract as the
            # checkpoint.  Fixed-language checkpoints receive a topology-only
            # instruction derived from the generated target row; the text does
            # not alter observations or target labels.
            if spec.get("model_config", {}).get("use_language", False):
                from minimal_cad.language import fixed_text_for_row, encode_fixed_scale_text
                language_contract = spec.get("language_contract")
                if not language_contract:
                    raise ValueError("language-enabled probe cache lacks language_contract")
                ids, mask = encode_fixed_scale_text(
                    fixed_text_for_row(record),
                    language_contract["vocab"],
                    int(language_contract["max_tokens"]),
                )
                features["language_token_ids"] = torch.tensor(ids, dtype=torch.long)
                features["language_token_mask"] = torch.tensor(mask, dtype=torch.bool)
            record["features"] = features
            records.append(record)
        frontend_digest = tensor_digest(frontend)
        del frontend
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model = MinimalCADModel(ModelConfig(**payload["model_config"]),
                                spec["profile_contract"], spec["distance_contract"]).to(device)
        model.load_state_dict(payload["model"], strict=True)
        model.eval().requires_grad_(False)
        model_digest_before = tensor_digest(model)
        batch = collate_rows(records, device=device)
        with torch.inference_mode():
            free = model(batch["features"])
            predictions = model.sample_flow(free)
            diagnostics = evaluate(model, batch, with_flow=True, save_predictions=True,
                                   executor_spec=spec)
        model_digest_after = tensor_digest(model)
        if model_digest_before != model_digest_after:
            raise RuntimeError("frozen decoder changed during inference")
        if any(value.grad is not None or value.requires_grad for value in model.parameters()):
            raise RuntimeError("inference model is not frozen")
        final_predictions = [one_prediction(predictions, index) for index in range(len(records))]
        del model, batch, free, predictions
        if device.type == "cuda":
            torch.cuda.empty_cache()

    atomic_json(run / "freeze_receipt.json", {
        "frontend": initialization, "frontend_state_digest": frontend_digest,
        "decoder_state_digest_before": model_digest_before,
        "decoder_state_digest_after": model_digest_after, "decoder_unchanged": True,
        "optimizer_created": False, "gradient_updates": 0,
        "free_inference_uses_teacher": False, "free_flow_uses_gt_codes": False,
    })
    output_entries = []
    for case, record, prediction in zip(all_cases, records, final_predictions):
        case_dir = run / "cases" / case["kind"] / case["case_id"]
        result_dir = case_dir / "model_execution"
        result = execute_prediction(record, prediction, result_dir,
                                    {"spec": spec, "cad_validation": {"freecad_cmd": FREECAD}})
        target_batch = collate_rows([record])["targets"]
        case_diag = {
            "free": diagnostics["free"]["per_task"][len(output_entries)],
            "free_geometry": diagnostics["free_geometry"]["per_task"][len(output_entries)],
            "module": _entry_metrics(prediction, record, {
                "free": {"per_task": [diagnostics["free"]["per_task"][len(output_entries)] ]},
                "free_geometry": {"per_task": [diagnostics["free_geometry"]["per_task"][len(output_entries)] ]},
            }),
        }
        execution = result.get("execution") or {}
        predicted_step = execution.get("output_step")
        # Keep the requested handoff folders to exactly the three STEP assets
        # when FreeCAD produced a prediction. Detailed execution artifacts live
        # in model_execution/ for failed cases and auditability.
        for source_path, filename in ((record["metadata"]["current_step"], "当前状态.step"),
                                      (record["metadata"]["target_step"], "目标.step"),
                                      (predicted_step, "预测.step")):
            if source_path and Path(source_path).is_file():
                shutil.copy2(source_path, case_dir / filename)
        entry = {
            "case_id": case["case_id"], "kind": case["kind"],
            "source_sample_id": case["base"]["metadata"]["source_sample_id"],
            "source_row_index": case["source_index"], "descriptor": case["descriptor"],
            "target_symmetric_difference_mm3": record["target_symmetric_difference_mm3"],
            "metrics": case_diag["module"], "cad": {
                "compiled": result.get("stage") in ("compiled", "executed"),
                "executed": execution.get("executed", False),
                "solid_valid": execution.get("solid_valid", False),
                "strict_success": result.get("success", False),
                "error": result.get("error") or execution.get("error"),
                "predicted_step": predicted_step,
                "quality_rejections": result.get("quality_rejections", []),
            },
            "current_step": record["metadata"]["current_step"],
            "target_step": record["metadata"]["target_step"],
            "ground_truth_action": _plain(record["targets"]),
            "prediction": serialize_prediction(prediction, 0),
            "prediction_json": result.get("prediction_path"),
        }
        output_entries.append(entry)
        atomic_json(run / "progress.json", {"status": "CAD_EVALUATION",
                                             "completed": len(output_entries), "cases": output_entries})
        print(json.dumps({"event": "case_complete", "case_id": case["case_id"],
                          "kind": case["kind"], "cad_success": result.get("success", False),
                          "operation": entry["metrics"]["operation_correct"],
                          "pointer": entry["metrics"]["pointer_correct"],
                          "profile_mae_mm": entry["metrics"]["profile_final_mae_mm"],
                          "distance_error_mm": entry["metrics"]["distance_final_error_mm"]}, ensure_ascii=False), flush=True)
    by_kind = {}
    for kind in candidate_kinds:
        rows = [e for e in output_entries if e["kind"] == kind]
        by_kind[kind] = {
            "count": len(rows),
            "operation_accuracy": sum(e["metrics"]["operation_correct"] for e in rows) / len(rows),
            "pointer_accuracy": sum(e["metrics"]["pointer_correct"] for e in rows) / len(rows),
            "topology_accuracy": sum(e["metrics"]["topology_correct"] for e in rows) / len(rows),
            "profile_module_exact": sum(e["metrics"]["profile_module_exact"] for e in rows) / len(rows),
            "distance_fsq_accuracy": sum(e["metrics"]["distance_fsq_correct"] for e in rows) / len(rows),
            "strict_cad_success": sum(e["cad"]["strict_success"] for e in rows) / len(rows),
            "profile_mae_mm": sum(e["metrics"]["profile_final_mae_mm"] for e in rows) / len(rows),
            "distance_mae_mm": sum(e["metrics"]["distance_final_error_mm"] for e in rows) / len(rows),
        }
    manifest.update(status="COMPLETE", accepted_counts={k: len(v) for k, v in candidates.items()},
                    elapsed_seconds=time.monotonic() - started)
    atomic_json(run / "manifest.json", manifest)
    atomic_json(run / "summary.json", {"status": "COMPLETE", "scope": manifest["source_scope"],
                                       "training_updates": 0, "rl_enabled": False,
                                       "by_kind": by_kind, "cases": output_entries,
                                       "elapsed_seconds": time.monotonic() - started})
    atomic_json(run / "status.json", {"status": "COMPLETE", "cases": len(output_entries),
                                       "training_updates": 0})
    print(json.dumps({"status": "COMPLETE", "run": str(run), "by_kind": by_kind}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # A target panel can be fully valid while the model/frontend fails at
        # runtime (for example, an unavailable CUDA driver).  Persist that
        # distinction so a stale PREPARING status is never mistaken for a run.
        try:
            parsed = arguments()
            if parsed.output_dir.exists():
                atomic_json(parsed.output_dir / "status.json", {
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}",
                    "pid": os.getpid(),
                })
                manifest_path = parsed.output_dir / "manifest.json"
                if manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text())
                    manifest.update(status="FAILED",
                                    error=f"{type(exc).__name__}: {exc}")
                    atomic_json(manifest_path, manifest)
        finally:
            raise
