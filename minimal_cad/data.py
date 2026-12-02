"""Bounded, provenance-bound frozen observation cache for the minimal model.

The legacy dependency is limited to an explicitly loaded R20-C frontend and
the existing dataset/geometry contracts. Targets are never frontend inputs.
All trainable decoders are implemented by the new minimal project.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .runtime import DEFAULT_SOURCE, FRONTEND_ASSETS, WEIGHTS, configure_imports

SCHEMA = "cad_sketch.frozen_c_cache.v1"
LEGACY_SCHEMA = "cad_minimal.frozen_c_cache.v1"
CAPACITY_SCHEMA = "cad_sketch.single_plane_capacity.v1"
DEFAULT_CONFIG = FRONTEND_ASSETS / "config_resolved.json"
DEFAULT_CHECKPOINT = WEIGHTS / "r20-c" / "best.pt"
CAPACITY = {"max_profiles": 2, "max_loops": 3, "max_curves": 16,
            "max_control_points": 2, "max_knots": 4}
OBSERVATION_FIELDS = (
    "current_points", "current_normals", "goal_points", "goal_normals",
    "point_mask", "current_point_mask", "goal_point_mask", "entity_features",
    "entity_mask", "pointer_mask", "pointercad_face_grids", "pointercad_face_mask",
    "pointercad_edge_grids", "pointercad_edge_faces", "pointercad_edge_mask",
    "pointercad_edge_reverse_index", "operation_executable_mask",
)


def configure_legacy(source_root: str | Path = DEFAULT_SOURCE) -> Path:
    root = Path(source_root).resolve()
    configure_imports(root)
    return root


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_limits(train_limit: int, val_limit: int) -> None:
    if not 1 <= train_limit <= 32 or not 1 <= val_limit <= 4:
        raise ValueError("Require 1 <= train_limit <= 32 and 1 <= val_limit <= 4")


def load_source(config_path: str | Path = DEFAULT_CONFIG, *, train_limit: int = 8,
                val_limit: int = 4, source_root: str | Path = DEFAULT_SOURCE):
    """Load only the two existing bounded manifests, never the parent manifests."""
    _check_limits(train_limit, val_limit)
    configure_legacy(source_root)
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
    from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ, ParameterExecutionContract
    from cad_vla_flow.train import _dataset

    config = _json(config_path)
    data = copy.deepcopy(config["data"])
    receipt_path = data.get("smoke_subset_receipt")
    if not receipt_path:
        raise ValueError("Only an existing admitted bounded R21 smoke subset is accepted")
    receipt = _json(receipt_path)
    if receipt.get("schema") != "cad_vla_flow.bounded_smoke_subset.v1":
        raise ValueError("Unknown smoke subset receipt")
    for split, limit in (("train", train_limit), ("val", val_limit)):
        manifest = Path(data[f"{split}_manifest"]).resolve()
        claim = receipt["selected"][split]
        if manifest != Path(claim["path"]).resolve() or sha256(manifest) != claim["sha256"]:
            raise ValueError(f"Selected {split} manifest differs from its smoke receipt")
        count = 0
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    count += 1
                    if count > (32 if split == "train" else 4):
                        raise ValueError(f"{split} source exceeds the bounded smoke contract")
        if count < limit:
            raise ValueError(f"Requested {limit} {split} rows, only {count} are admitted")
    cache_claim = receipt["cache_indices"]["pointercad_brep_index"]
    if Path(data["pointercad_brep_index"]).resolve() != Path(cache_claim["path"]).resolve():
        raise ValueError("Pointer-CAD index is not the bounded subset index")
    if sha256(data["pointercad_brep_index"]) != cache_claim["sha256"]:
        raise ValueError("Bounded Pointer-CAD index changed")
    vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
    distance = OrderedMagnitudeFSQ.from_dict(config["model"]["ordered_magnitude_fsq"])
    execution = ParameterExecutionContract.from_config(
        config["model"]["parameter_execution_contract"],
        vocabulary_operations=vocab.operations, vocabulary_extent_types=vocab.extent_types,
        distance_codebook_size=distance.bin_count,
    )
    # Fixed experimental capacity, established from train metadata. The source
    # tensorizer fails before truncating any effective geometry.
    data["profile_capacity"] = dict(CAPACITY)
    datasets = {}
    for split, limit in (("train", train_limit), ("val", val_limit)):
        split_data = dict(data, max_val_rows=limit)
        # Cache observations once, deterministic sampling for both splits.
        datasets[split] = _dataset(Path(data[f"{split}_manifest"]), vocab, split_data,
                                   distance, execution, training=False)
        if len(datasets[split]) != limit:
            raise ValueError(f"Dataset loader did not respect {split} limit")
    return config, receipt, vocab, distance, execution, datasets


def targets_and_metadata(item: Mapping[str, Any], row: Mapping[str, Any], *,
                         profile_contract: Mapping[str, Any], split: str, index: int):
    from cad_vla_flow.dataset import support_plane_from_entity
    from cad_vla_flow.profile_flow import (
        ProfileFlowCapacity, topology_from_schema_tensors, continuous_from_schema_tensors,
        _to_profile_geometry_slots,
    )
    from cad_vla_flow.profile_geometry_fsq import ProfileGeometryFSQ, PROFILE_GEOMETRY_SLOT_KINDS
    from cad_vla_flow.parameter_contract import OrderedMagnitudeFSQ

    capacity = ProfileFlowCapacity.from_dict(CAPACITY)
    tensorized = {k[len("profile_"):]: v for k, v in item.items()
                  if k.startswith("profile_") and isinstance(v, torch.Tensor)}
    topology = topology_from_schema_tensors(tensorized, capacity)
    masks = topology.valid_masks(capacity)
    if topology.curve_type[masks["curve"]].gt(2).any():
        raise ValueError("Minimal experiment supports complete Line/Circle/Arc profiles only")
    continuous = continuous_from_schema_tensors(tensorized, topology, capacity)
    values, active = _to_profile_geometry_slots(continuous, topology, masks, capacity)
    quantizer = ProfileGeometryFSQ.from_dict(profile_contract)
    encoded = quantizer.encode_torch(values, PROFILE_GEOMETRY_SLOT_KINDS, active)
    decoded = quantizer.decode_latent_torch(encoded.codes, encoded.residual_latent,
                                           PROFILE_GEOMETRY_SLOT_KINDS, active)
    scale = float(item["normalization_scale"])
    roundtrip_mm = float(((decoded - values).abs() * active).max()) * scale
    if roundtrip_mm > 0.001:
        raise ValueError(f"Profile quantizer roundtrip exceeds 0.001 mm: {roundtrip_mm}")
    distance_quantizer = OrderedMagnitudeFSQ.from_dict(item["distance_fsq_contract"])
    distance_decoded = distance_quantizer.decode_latent_torch(
        item["distance_code_target"], item["distance_residual_latent_target"].double(),
        item["normalization_scale"].double(), item["direction_target"],
    )
    distance_roundtrip_mm = float((distance_decoded - item["signed_distance_mm"]).abs())
    if distance_roundtrip_mm > 0.001:
        raise ValueError(f"Distance quantizer roundtrip exceeds 0.001 mm: {distance_roundtrip_mm}")
    targets = {
        "operation": item["operation_target"].long(),
        "pointer": item["pointer_target"].long(),
        "pointer_positive_mask": item["pointer_positive_mask"].bool(),
        "extent": item["extent_target"].long(),
        "direction": item["direction_target"].long(),
        "distance_code": item["distance_code_target"].long(),
        "distance_residual_latent": item["distance_residual_latent_target"].float(),
        "distance_residual_unit": item["distance_residual_unit_target"].float(),
        "distance_values": item["signed_distance_target"].float(),
        "distance_mm": item["signed_distance_mm"].float(),
        "distance_valid": item["signed_distance_valid"].bool(),
        "profile_count": topology.profile_count[0], "loop_count": topology.loop_count[0],
        "curve_count": topology.curve_count[0],
        "loop_is_outer": (topology.loop_role[0].eq(0) & masks["loop"][0]).long(),
        "curve_type": (topology.curve_type[0] + 1) * masks["curve"][0].long(),
        # Original token 0 means -normal; the minimal head uses physical signs.
        "curve_normal_sign": torch.where(topology.curve_normal_sign[0].bool(), 1, -1),
        "profile_codes": encoded.codes[0], "profile_values": values[0].float(),
        "profile_active_mask": active[0],
        "profile_residual_latent": encoded.residual_latent[0].float(),
        "profile_residual_unit": encoded.residual_unit[0].float(),
    }
    entities = copy.deepcopy(item["entities"])
    planes = []
    for entity in entities:
        try:
            planes.append(support_plane_from_entity(entity).to_dict())
        except ValueError:
            # Nonplanar faces are masked from legal support candidates.
            if bool(item["pointer_mask"][int(entity["local_id"])]):
                raise
            planes.append(None)
    surrogate = item.get("surrogate_supervision") or {}
    metadata = {
        "split": split, "row_index": index, "sample_id": str(item["sample_id"]),
        "design_id": str(item["design_id"]), "scale_mm": scale,
        "normalization_center": item["normalization_center"].tolist(),
        "entities": entities, "candidate_planes": planes,
        "current_step": item["current_step_path"],
        "target_step": surrogate.get("surrogate_step_path", item["next_step_path"]),
        "goal_step": item["goal_step_path"],
        "current_point_path": item["current_surface_path"],
        "target_point_path": surrogate.get("surrogate_surface_path", item["next_surface_path"]),
        "goal_point_path": item["goal_surface_path"],
        "profile_target_path": item["profile_target_path"],
        "profile_schema_json": copy.deepcopy(item["profile_schema_json"]),
        "profile_pointer_plane": copy.deepcopy(item["profile_pointer_plane"]),
        "profile_curve_order": topology.curve_order[0].tolist(),
        "profile_quantizer_roundtrip_max_mm": roundtrip_mm,
        "distance_quantizer_roundtrip_mm": distance_roundtrip_mm,
        "source_row": copy.deepcopy(row),
        "target_state_source": (
            "surrogate_executed_profile" if surrogate else "native_recorded_next"
        ),
        "surrogate_supervision": {key: surrogate[key] for key in (
            "schema", "status", "surrogate_step_path", "surrogate_step_sha256",
            "surrogate_surface_path", "surrogate_surface_sha256", "report_path",
        ) if key in surrogate},
    }
    return targets, metadata


def load_frozen_c(checkpoint: str | Path, config: Mapping, receipt: Mapping, vocab,
                  device: torch.device):
    from cad_vla_flow.action_contract import ActionSpace
    from cad_vla_flow.face_selection_ablation import FaceSelectionAblationModel

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if payload.get("schema") != "cad_vla_flow.face_selection_ablation_checkpoint.v1" or payload.get("variant") != "C":
        raise ValueError("Expected a genuine R20-C checkpoint")
    action = ActionSpace(**payload["action_space"])
    if (action.operation_count != len(vocab.operations) or action.extent_count != len(vocab.extent_types)
            or action.max_entities != config["data"]["max_entities"] or action.direction_count != 4):
        raise ValueError("C checkpoint action vocabulary/capacity differs")
    contract = payload.get("data_contract") or payload.get("dataset_contract") or {}
    if contract.get("vocab_sha256") != sha256(config["paths"]["vocab"]):
        raise ValueError("C checkpoint vocabulary hash mismatch")
    if contract.get("admission_sha256") != sha256(config["data"]["canonical_dataset_admission"]):
        raise ValueError("C checkpoint parent admission identity mismatch")
    for split in ("train", "val", "test"):
        if contract.get("manifest_sha256", {}).get(split) != receipt["parent_manifest_claims"][split]["manifest_sha256"]:
            raise ValueError(f"C checkpoint {split} parent manifest claim differs")
    source_cfg = payload["model_config"]
    for key in ("sonata", "skeleton_flow", "pointer_brep_encoder", "ordered_magnitude_fsq",
                "parameter_execution_contract"):
        if source_cfg.get(key) != config["model"].get(key):
            raise ValueError(f"C frontend source contract differs for {key}")
    source_pointer_index = receipt["cache_indices"]["pointercad_brep_index"]["source_path"]
    if contract.get("pointercad_brep_index_sha256") != sha256(source_pointer_index):
        raise ValueError("C checkpoint parent Pointer-CAD index identity differs")
    runtime_cfg = copy.deepcopy(source_cfg)
    if Path(checkpoint).resolve() == DEFAULT_CHECKPOINT.resolve():
        runtime_cfg["sonata"]["model_path"] = str(WEIGHTS / "sonata")
    model = FaceSelectionAblationModel(runtime_cfg, action, "C")
    expected = {key for key in model.state_dict() if not key.startswith("surface_encoder.backbone.")}
    source = payload["model"]
    if expected != set(source):
        raise ValueError(f"C frontend tensor keys differ: missing={sorted(expected-set(source))}, extra={sorted(set(source)-expected)}")
    state = model.state_dict()
    for key in expected:
        if state[key].shape != source[key].shape or state[key].dtype != source[key].dtype:
            raise ValueError(f"C frontend incompatible tensor: {key}")
    state.update(source)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.prepare_for_execution(device)
    model.requires_grad_(False).eval()
    sonata_path = Path(runtime_cfg["sonata"]["model_path"])
    if sonata_path.is_dir():
        sonata_path /= source_cfg["sonata"].get("checkpoint_name", "sonata.pth")
    if sha256(sonata_path) != contract.get("sonata_checkpoint_sha256"):
        raise ValueError("C checkpoint frozen Sonata identity differs")
    return model, {
        "checkpoint": str(Path(checkpoint).resolve()), "checkpoint_sha256": sha256(checkpoint),
        "loaded_tensors": len(expected), "variant": "C", "frontend_frozen": True,
        "optimizer_loaded": False, "model_config": source_cfg,
        "source_step": payload.get("step"), "sonata_checkpoint_sha256": contract.get("sonata_checkpoint_sha256"),
        "parent_data_contract": contract,
    }


def _farthest_point_order(points: np.ndarray, count: int, first: int) -> np.ndarray:
    order = np.empty(count, dtype=np.int64)
    distances = np.full(len(points), np.inf, dtype=np.float32)
    index = first
    for step in range(count):
        order[step] = index
        delta = points - points[index]
        np.minimum(distances, np.einsum("ij,ij->i", delta, delta), out=distances)
        distances[index] = -1
        index = int(distances.argmax())
    return order


def sample_encoded_indices(item: Mapping[str, Any], count: int, seed: int, *, method: str = "random"):
    """Choose the original point indices to gather after Sonata restores its features."""
    if count < 1:
        raise ValueError("Post-Sonata point count must be positive")
    rng = np.random.default_rng(seed)
    indices = []
    for prefix in ("current", "goal"):
        mask = item.get(f"{prefix}_point_mask", item["point_mask"])
        valid = torch.where(mask)[0].cpu().numpy()
        selected = torch.full((count,), -1, dtype=torch.long)
        size = min(count, len(valid))
        if method == "random":
            order = rng.permutation(len(valid))[:size]
        elif method == "fps":
            points = item[f"{prefix}_points"][valid].cpu().numpy()
            order = _farthest_point_order(points, size, int(rng.integers(len(valid)))) if size else valid
        else:
            raise ValueError(f"Unknown post-Sonata point sampling method: {method}")
        selected[:size] = torch.from_numpy(valid[order])
        indices.append(selected)
    return tuple(indices)


@torch.no_grad()
def frozen_features(model, item: Mapping[str, Any], device: torch.device, *,
                    encoded_point_indices: tuple[torch.Tensor, torch.Tensor] | None = None
                    ) -> dict[str, torch.Tensor]:
    captured = {}

    def condition_hook(module, inputs, output):
        captured["memory"], captured["memory_mask"], captured["entities"] = output

    def pointer_hook(module, inputs, output):
        captured["pointer_keys"] = output[1]

    handles = [model.condition_encoder.register_forward_hook(condition_hook),
               model.pointer_brep_encoder.register_forward_hook(pointer_hook)]
    observation = {key: item[key].unsqueeze(0).to(device)
                   for key in OBSERVATION_FIELDS if key in item}
    try:
        if encoded_point_indices is None:
            output = model(observation)
            point_count = 1024
        else:
            output = model(observation, encoded_point_indices=tuple(
                indices.unsqueeze(0).to(device) for indices in encoded_point_indices
            ))
            point_count = sum(len(indices) for indices in encoded_point_indices)
    finally:
        for handle in handles:
            handle.remove()
    features = {key: value[0].detach().cpu().clone() for key, value in captured.items()}
    features.update({
        "entity_features": item["entity_features"].float().clone(),
        "entity_mask": item["entity_mask"].bool().clone(),
        "pointer_mask": item["pointer_mask"].bool().clone(),
        "operation_mask": item["operation_executable_mask"].bool().clone(),
        "extent_mask": item["extent_executable_mask"].bool().clone(),
        "direction_mask": item["extent_direction_compatibility"][item["extent_executable_mask"].bool()].any(0),
        "base_operation_logits": output["operation_logits"][0].detach().float().cpu(),
        "base_pointer_logits": output["pointer_logits"][0].detach().float().cpu(),
        "scale": item["normalization_scale"].float().clone(),
    })
    if features["memory"].shape != (9 + point_count + len(item["entity_mask"]), 1088):
        raise ValueError("C dense memory lost point tokens or changed channel width")
    for key in ("memory", "entities", "pointer_keys"):
        if not torch.isfinite(features[key]).all():
            raise ValueError(f"Nonfinite C observation feature: {key}")
    return features


def collate_rows(rows: Sequence[Mapping], device: str | torch.device = "cpu") -> dict:
    if not rows:
        raise ValueError("Cannot collate zero rows")
    result = {group: {key: torch.stack([row[group][key] for row in rows]).to(device)
                      for key in rows[0][group]} for group in ("features", "targets")}
    result["metadata"] = [row["metadata"] for row in rows]
    return result


def load_cache(path: str | Path, *, train_limit: int = 32, val_limit: int = 4) -> dict:
    path = Path(path)
    if path.suffix == ".json":
        from .sharded_cache import load_sharded_cache

        if train_limit < 0 or val_limit < 0:
            raise ValueError("sharded cache limits must be nonnegative; zero means all rows")
        return load_sharded_cache(
            path,
            train_limit=train_limit,
            val_limit=val_limit,
        )
    cache = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if cache.get("schema") not in (SCHEMA, LEGACY_SCHEMA):
        raise ValueError("Unknown minimal frozen feature cache")
    if not (1 <= train_limit <= 10000 and 1 <= val_limit <= 500
            and train_limit + val_limit <= 10500):
        raise ValueError(
            "Explicit cache budget must satisfy train<=10000, val<=500, total<=10500"
        )
    if not (1 <= len(cache["train"]) <= train_limit and 1 <= len(cache["val"]) <= val_limit):
        raise ValueError("Cache exceeds explicitly requested train_limit/val_limit budget")
    if cache["schema"] == SCHEMA:
        if cache.get("spec", {}).get("capacity") != CAPACITY:
            raise ValueError("Sketch cache capacity differs from the declared contract")
        if cache["spec"].get("capacity_schema") != CAPACITY_SCHEMA:
            raise ValueError("Unknown sketch capacity schema")
    return cache
