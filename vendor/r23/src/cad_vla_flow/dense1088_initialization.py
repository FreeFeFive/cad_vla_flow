"""Explicit R20-C geometry/Skeleton warm start, never an end-to-end resume."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import torch

PREFIXES = ("surface_encoder.", "pointer_brep_encoder.", "condition_encoder.", "skeleton_flow.")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_r20_c_geometry(model, path, config):
    if not model.dense_point_memory:
        raise ValueError("C warm start is restricted to the full R21 dense model")
    # This is an explicitly supplied local training checkpoint, not remote code.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "cad_vla_flow.face_selection_ablation_checkpoint.v1" or payload.get("variant") != "C":
        raise ValueError("warm start requires a genuine R20 variant C checkpoint")
    if payload.get("action_space") != model.action_space.__dict__:
        raise ValueError("R20-C / R21 action vocabularies and entity capacities differ")
    source_cfg = payload.get("model_config") or {}
    for key in ("sonata", "skeleton_flow", "pointer_brep_encoder"):
        if source_cfg.get(key) != config["model"].get(key):
            raise ValueError(f"R20-C / R21 {key} contract differs")
    contract = payload.get("data_contract") or payload.get("dataset_contract") or {}
    subset = None
    if config["data"].get("smoke_subset_receipt"):
        from cad_vla_flow.smoke_subset import SCHEMA
        if config.get("dense1088_run",{}).get("preset") != "smoke" or config["dense1088_run"].get("data_scope") != SCHEMA:
            raise ValueError("bounded C warm start requires an explicit smoke subset")
        subset = json.loads(Path(config["data"]["smoke_subset_receipt"]).read_text())
        if subset.get("schema") != SCHEMA:
            raise ValueError("invalid smoke subset receipt")
    required = {
        "admission_sha256": config["data"]["canonical_dataset_admission"],
        "vocab_sha256": config["paths"]["vocab"],
        "pointercad_brep_index_sha256": (subset["cache_indices"]["pointercad_brep_index"]["source_path"]
            if subset else config["data"]["pointercad_brep_index"]),
    }
    sonata = config["model"]["sonata"]
    sonata_path = Path(sonata["model_path"])
    if sonata_path.is_dir():
        sonata_path /= sonata.get("checkpoint_name", "sonata.pth")
    required["sonata_checkpoint_sha256"] = sonata_path
    for key, file in required.items():
        if contract.get(key) != sha256(file):
            raise ValueError(f"R20-C / R21 source binding differs: {key}")
    for split in ("train", "val", "test"):
        # The selected rows have already passed bounded admission in train.py.
        # In smoke, compare C's parent identity to the original admission claim;
        # do not open the full manifests or any test samples here.
        manifest_hash = (subset["parent_manifest_claims"][split]["manifest_sha256"]
            if subset else sha256(config["data"][f"{split}_manifest"]))
        if (contract.get("manifest_sha256") or {}).get(split) != manifest_hash:
            raise ValueError(f"R20-C / R21 {split} manifest differs")
    target = model.state_dict()
    expected = {k for k in target if k.startswith(PREFIXES) and not k.startswith("surface_encoder.backbone.")}
    source = payload.get("model") or {}
    if set(source) != expected:
        raise ValueError(f"R20-C tensor set mismatch: missing={sorted(expected-set(source))}, unexpected={sorted(set(source)-expected)}")
    for key in expected:
        if source[key].shape != target[key].shape or source[key].dtype != target[key].dtype:
            raise ValueError(f"R20-C tensor shape/dtype differs: {key}")
    target.update(source)
    model.load_state_dict(target, strict=True)
    return {"schema": "cad_vla_flow.r20c_to_r21_initialization.v1", "path": str(Path(path).resolve()),
            "sha256": sha256(path), "loaded_tensors": len(expected), "prefixes": list(PREFIXES),
            "optimizer_restored": False, "downstream_heads": "fresh", "full_model_trained": False,
            "manifest_binding": "parent_admission_claims_and_selected_rows" if subset else "full_manifest_hashes"}
