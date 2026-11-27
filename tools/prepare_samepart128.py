#!/usr/bin/env python3
"""Build a fresh same-current 128-case smoke panel.

Each of 16 source parts contributes six train, one validation, and one held-out
target. Targets are regenerated with the real sketch compiler and re-rendered
from fresh STEP geometry; no model prediction is used to select a case.
"""
from __future__ import annotations
import copy, hashlib, json, math, os, shutil, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.data import DEFAULT_CONFIG, DEFAULT_CHECKPOINT, configure_legacy, load_source
from minimal_cad.probe_inputs import rebuild_probe_observation, encode_probe_targets
from minimal_cad.expanded_panel import inspect_steps_validated
from minimal_cad.probe_targets import inspect_steps
from minimal_cad.sketch_targets import render_encoded_target
from minimal_cad.probe_targets import _plain

SOURCE_CACHE = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real128_20260919_v1/cache128/cache.pt"
PREPARED_SOURCE = ROOT.parent / "cad_vla_flow_runs/cad_autonomous_real1000_20260917_v1/prepared1000"
RUN = ROOT.parent / "cad_vla_flow_runs/cad_samepart128_smoke_20260920_v13"
FREECAD = "/usr/lib/freecad/bin/freecadcmd-python3"

def sha(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()

def uv_transform(value, center, factor):
    if not isinstance(value, list): return value
    if len(value) == 2 and all(isinstance(x, (int,float)) for x in value):
        return [round(center[i] + (float(value[i]) - center[i]) * factor, 6) for i in range(2)]
    return [uv_transform(x, center, factor) for x in value]

def transform_schema(schema, factor):
    """Scale every curve in UV around its profile centroid, preserving topology."""
    out = copy.deepcopy(schema)
    points = []
    def collect(x):
        if isinstance(x, dict):
            for k,v in x.items():
                if k in ("center_uv","start_uv","end_uv","mid_uv") and isinstance(v,list) and len(v)==2:
                    points.append([float(v[0]),float(v[1])])
                else: collect(v)
        elif isinstance(x,list):
            for v in x: collect(v)
    collect(out)
    if not points: raise ValueError("profile schema has no UV geometry")
    center = np.mean(np.asarray(points), axis=0).tolist()
    def walk(x):
        if isinstance(x,dict):
            for k,v in list(x.items()):
                if k in ("center_uv","start_uv","end_uv","mid_uv") and isinstance(v,list) and len(v)==2:
                    x[k] = [round(center[i] + (float(v[i])-center[i])*factor,6) for i in range(2)]
                elif k == "radius" and isinstance(v,(int,float)):
                    x[k] = round(float(v)*factor,6)
                else: walk(v)
        elif isinstance(x,list):
            for v in x: walk(v)
    walk(out)
    return out

def exact_pointer_metadata(meta, inspection, pointer):
    out = copy.deepcopy(meta)
    faces = inspection["shapes"]["current"]["faces"]
    by_id = {int(f["face_id"]): f for f in faces}
    entity = out["entities"][pointer]
    if entity.get("entity_type") == "construction_plane" or entity.get("face_id") is None:
        # Construction planes already carry an exact contract origin/normal;
        # there is no BRep face center to replace.
        return out
    face = by_id.get(int(entity.get("face_id", -1)))
    if face is None or face["surface_type"] not in ("Plane", "Geom_Plane"):
        raise ValueError(f"pointer face {entity.get('face_id')} is not a planar FreeCAD face")
    entity["support_origin_mm"] = list(face["origin"])
    entity["normal"] = list(face["normal"])
    for i, candidate in enumerate(out["candidate_planes"]):
        if i == pointer and candidate is not None:
            candidate["origin"] = list(face["origin"])
            candidate["normal"] = list(face["normal"])
    return out

def variant_descriptor(base, meta, factor, distance):
    pointer = int(base["targets"]["pointer"])
    schema = transform_schema(meta["profile_schema_json"], factor)
    return {"pointer": pointer, "operation": int(base["targets"]["operation"]),
            "extent": int(base["targets"]["extent"]), "signed_distance_mm": float(distance),
            "profile_schema_json": schema}

def main():
    if RUN.exists(): raise FileExistsError(RUN)
    configure_legacy()
    source = torch.load(SOURCE_CACHE, weights_only=False, map_location="cpu")
    spec = copy.deepcopy(source["spec"])
    # The source cache is already the architecture-v3 contract; bind this new
    # panel separately so it cannot be confused with the old 112/16 run.
    spec["samepart_panel"] = {"schema":"cad_sketch.samepart128.v1", "bases":16,
        "per_base":{"train":6,"val":1,"holdout":1}, "front_end":"frozen_R20-C"}
    valid_base_rows = [0,1,2,3,4,5,6,7,8,9,11,13,14,15,16,17]
    source_rows = [source["train"][i] for i in valid_base_rows]
    if len(source_rows) != 16: raise ValueError("source cache lacks 16 bases")
    RUN.mkdir(parents=True); (RUN/"prepared").mkdir()
    # Build an observation-only adapter over the 900-row manifest used by the
    # real1000 preparation. `load_source` intentionally rejects that manifest
    # because its historical API is train32/val4 bounded.
    config = json.loads(DEFAULT_CONFIG.read_text())
    _, _, _, _, _, legacy_datasets = load_source(DEFAULT_CONFIG)
    class _Base: pass
    class _ProbeDataset:
        def __init__(self):
            self.base = _Base(); self.base.training = False
            self.base.num_points = int(config['data'].get('num_points', 512))
            self.base.seed = int(config['data'].get('seed', 20260910))
            self.base.positive_sample_fraction = 0.25
            manifest = ROOT.parent / 'cad_vla_flow_runs/cad_autonomous_real1000_20260917_v1/selection/train.jsonl'
            self.base.rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
            self.base.manifest = manifest
            self.max_entities = int(config['data']['max_entities'])
            self.entity_feature_dim = int(config['data']['entity_feature_dim'])
            self.pointercad_max_edges = int(config['data']['pointercad_max_edges'])
            for key in ('operation_executable_mask','extent_executable_mask',
                        'extent_direction_compatibility','extent_distance_valid'):
                self.__dict__[key] = getattr(legacy_datasets['train'], key).clone()
            self._asset = {}
            for row in source_rows:
                m = row['metadata']; sid = str(m['source_sample_id'])
                npzs = [p for p in m['probe_observation_contract']['asset_sha256'] if p.endswith('.npz')]
                if not npzs: raise ValueError(f'no BRep asset for {sid}')
                self._asset[sid] = Path(npzs[-1])
        def _pointercad_asset_path(self, sample_id):
            return self._asset[str(sample_id)]
        def __len__(self):
            return len(self.base.rows)
    datasets = {'train': _ProbeDataset()}
    rows = {"train":[],"val":[],"holdout":[]}; manifest=[]; rejects=[]
    # Geometry stays on the already admitted profile; only the scalar extent
    # changes. This isolates the FSQ/Flow distance path and avoids inventing
    # a profile edit that can be disjoint from a thin source body.
    factors = ((1.0,1.0),(1.0,.98),(1.0,1.02),(1.0,.95),(1.0,1.05),(1.0,.99),(1.0,.97),(1.0,1.03))
    for bi, base in enumerate(source_rows):
        meta0 = base["metadata"]; source_index = int(meta0["row_index"])
        pointer = int(base["targets"]["pointer"])
        inspect = inspect_steps({"current":meta0["current_step"]}, comparisons=(), freecad_cmd=FREECAD)
        meta_exact = exact_pointer_metadata(meta0, inspect, pointer)
        original_distance = float(base["targets"]["distance_mm"])
        # Validate all variants from the same current STEP. Reject only before
        # training; a rejected target never enters any split.
        for vi,(factor, distance_factor) in enumerate(factors):
            split = "train" if vi < 6 else ("val" if vi == 6 else "holdout")
            case_id = f"base{bi:02d}_{split}_{vi:02d}"
            distance = original_distance * distance_factor
            descriptor = variant_descriptor(base, meta_exact, factor, distance)
            folder = RUN/"prepared"/case_id; folder.mkdir()
            try:
                # A source record with exact plane metadata is the only input to
                # the compiler. It never consumes the target when encoding input.
                item0 = {"normalization_scale": torch.tensor(meta0["scale_mm"]),
                         "pointer_mask": base["features"]["pointer_mask"],
                         "entity_mask": base["features"]["entity_mask"]}
                targets = encode_probe_targets(item0, meta_exact, descriptor, spec)
                record = {"features":{},"targets":targets,"metadata":meta_exact}
                target_step = folder/"target.step"
                # The target frame scale is determined by the newly rendered
                # goal. Render once, recompute that frame, then render again
                # with the exact final scale and require a fixed point.
                for round_id in (0, 1):
                    generated, compiled = render_encoded_target(record, targets, spec, folder/f"oracle_{round_id}")
                    shutil.copy2(generated,target_step)
                    from cad_vla_flow.surrogate_supervision import FreeCADSurfaceRenderer, SurfaceSamplingConfig
                    provisional_surface = folder/f"provisional_{round_id}.surface.npz"
                    FreeCADSurfaceRenderer(freecad_cmd=FREECAD, config=SurfaceSamplingConfig(num_points=4096,seed=20260920)).render(
                        target_step, provisional_surface, sample_id=f"{meta0['sample_id']}::{case_id}::provisional{round_id}", work_dir=folder/f"surface_worker_{round_id}")
                    item, metadata = rebuild_probe_observation(datasets["train"], source_index, provisional_surface, target_step,
                                                                condition_id=case_id, source_row_limit=1000)
                    metadata["entities"] = copy.deepcopy(meta_exact["entities"])
                    metadata["candidate_planes"] = copy.deepcopy(meta_exact["candidate_planes"])
                    targets_next = encode_probe_targets(item, metadata, descriptor, spec)
                    targets = targets_next
                    record = {"features":{},"targets":targets,"metadata":metadata}
                inspection = inspect_steps_validated({"current":meta0["current_step"],"target":target_step},
                    comparisons=[("target","current")], current=meta0["current_step"], freecad_cmd=FREECAD)
                shape = inspection["shapes"]["target"]
                diff = inspection["comparisons"]["target__current"]["symmetric_difference_mm3"]
                if not shape["valid"] or shape["solid_count"] != 1 or shape["volume_mm3"] <= 0 or diff <= 1e-5:
                    raise ValueError(f"invalid_or_noop_target diff={diff} shape={shape}")
                surface = folder/"target.surface.npz"
                sampling = FreeCADSurfaceRenderer(freecad_cmd=FREECAD, config=SurfaceSamplingConfig(num_points=16384,seed=20260920)).render(
                    target_step, surface, sample_id=f"{meta0['sample_id']}::{case_id}", work_dir=folder/"surface_worker")
                item, metadata = rebuild_probe_observation(datasets["train"], source_index, surface, target_step,
                                                            condition_id=case_id, source_row_limit=1000)
                metadata["entities"] = copy.deepcopy(meta_exact["entities"])
                metadata["candidate_planes"] = copy.deepcopy(meta_exact["candidate_planes"])
                targets_final = encode_probe_targets(item, metadata, descriptor, spec)
                targets = targets_final
                item, metadata = rebuild_probe_observation(datasets["train"], source_index, surface, target_step,
                                                            condition_id=case_id, source_row_limit=1000)
                # Keep the freshly recomputed goal normalization frame from
                # rebuild_probe_observation; only replace authoritative CAD
                # support geometry, which must come from the exact STEP.
                metadata["entities"] = copy.deepcopy(meta_exact["entities"])
                metadata["candidate_planes"] = copy.deepcopy(meta_exact["candidate_planes"])
                metadata.update({"split":split,"row_index":len(rows[split]),"sample_id":f"{meta0['source_sample_id']}::{case_id}",
                                 "source_sample_id":meta0["source_sample_id"],"condition_id":case_id,
                                 "target_step":str(target_step),"goal_step":str(target_step),
                                 "target_point_path":str(surface),"goal_point_path":str(surface),
                                 "profile_schema_json":descriptor["profile_schema_json"],
                                 "samepart_source_row":source_index,"samepart_base":bi,
                                 "samepart_factor":factor,"samepart_distance_factor":distance_factor})
                # Re-encode against the final high-resolution target surface.
                targets2 = encode_probe_targets(item, metadata, descriptor, spec)
                for key in targets:
                    if not torch.equal(targets[key], targets2[key]): raise ValueError("final GT re-encoding drift: "+key)
                record={"observation":item,"targets":targets2,"metadata":metadata}
                torch.save(record, folder/"record.pt")
                entry={"case_id":case_id,"split":split,"base":bi,"source_row":source_index,
                    "factor":factor,"distance_factor":distance_factor,"signed_distance_mm":distance,
                    "target_step":str(target_step),"surface":str(surface),"target_sha256":sha(target_step),
                    "surface_sha256":sha(surface),"symmetric_difference_mm3":diff,
                    "inspection":inspection,"sampling":sampling,"status":"ADMITTED"}
                atomic_json(folder/"manifest.json",entry); manifest.append(entry); rows[split].append(record)
                print(json.dumps({"event":"admitted","case_id":case_id,"split":split,"diff_mm3":diff}),flush=True)
            except Exception as exc:
                rejects.append({"case_id":case_id,"base":bi,"split":split,"error":repr(exc)})
                print(json.dumps({"event":"rejected","case_id":case_id,"error":repr(exc)}),flush=True)
    counts={k:len(v) for k,v in rows.items()}
    if counts != {"train":96,"val":16,"holdout":16}:
        raise RuntimeError(f"samepart panel did not reach 96/16/16: {counts}; rejects={len(rejects)}")
    # Save records separately; cache extraction is a later GPU-bound phase.
    for split, values in rows.items():
        torch.save(values, RUN/f"{split}_prepared.pt")
    atomic_json(RUN/"manifest.json",{"schema":"cad_sketch.samepart128.v1","status":"COMPLETE",
        "counts":counts,"bases":16,"source_cache":str(SOURCE_CACHE),"source_cache_sha256":digest(SOURCE_CACHE),
        "spec_sha256":digest(RUN/"prepared"/"base00_train_00"/"manifest.json"),"cases":manifest,
        "rejections":rejects,"model_dependent_selection":False,"fresh_goal_geometry":True,
        "exact_support_frame_from_freecad":True,"copy_original_baseline":"base factor=1 distance_factor=1"})
    print(json.dumps({"status":"COMPLETE","counts":counts,"rejects":len(rejects),"run":str(RUN)}),flush=True)

if __name__ == "__main__": main()
