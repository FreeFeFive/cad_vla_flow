"""Observation-only adapter for bounded same-current/new-goal experiments.

The supervised legacy __getitem__ also loads change labels, signed distances,
profile assets and surrogate receipts. A counterfactual goal has no such old
receipt. We therefore reuse its exact geometry and sampling primitives here,
without presenting new goals as admitted historical supervision. The baseline
must match every frontend input from normal __getitem__ bit for bit.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from minimal_cad.data import CAPACITY, OBSERVATION_FIELDS, configure_legacy, sha256


PROBE_OBSERVATION_SCHEMA = "minimal_cad.same_current_goal_probe_observation.v1"
_CONTRACT_FIELDS = (
    "operation_executable_mask", "extent_executable_mask",
    "extent_direction_compatibility", "extent_distance_valid",
)


def _surface(path: Path) -> dict[str, np.ndarray]:
    from cad_foundation.vla.point_delta import load_surface_points

    surface = load_surface_points(path)
    for key in ("points", "normals"):
        value = surface[key]
        if value.ndim != 2 or value.shape[1] != 3 or not len(value):
            raise ValueError(f"{path}: invalid {key} shape {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"{path}: nonfinite {key}")
    if surface["points"].shape != surface["normals"].shape:
        raise ValueError(f"{path}: point/normal shapes differ")
    return surface


def rebuild_probe_observation(
    source_dataset: Any,
    source_index: int,
    goal_surface_path: str | Path,
    goal_step_path: str | Path,
    *,
    condition_id: str,
    source_row_limit: int = 32,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recompute a frozen-policy observation using the unchanged current BRep.

    ``source_dataset`` must come from ``data.load_source`` (already admitted,
    bounded, training=False). Its original sample ID is the sampling seed for
    *all* conditions, so the unchanged current receives identical raw samples.
    The condition ID names the new experiment; it never changes that seed.
    No target action, GT pointer, profile or change mask is read by this path.
    """
    configure_legacy()
    from cad_foundation.vla.point_delta import point_cloud_scale
    from cad_foundation.vla.point_delta_dataset import _sample_indices, _stable_seed
    from cad_vla_flow.dataset import (
        aggregate_face_entities, pointercad_brep_tensors, support_plane_from_entity,
    )

    if not 1 <= source_row_limit <= 100000 or not 1 <= len(source_dataset) <= source_row_limit:
        raise ValueError("Probe source exceeds its explicit row budget")
    if source_dataset.base.training:
        raise ValueError("Probe inputs require inference sampling (training=False)")
    if not 0 <= source_index < len(source_dataset):
        raise IndexError(source_index)
    if not condition_id or any(char in condition_id for char in "/\\"):
        raise ValueError("condition_id must be a nonempty path-free name")
    row = source_dataset.base.rows[source_index]
    sample_id = str(row.get("sample_id") or source_index)
    current_path = Path(row["current"]["surface_point_path"]).resolve()
    current_step = Path(row["current"]["step_path"]).resolve()
    goal_path, goal_step = Path(goal_surface_path).resolve(), Path(goal_step_path).resolve()
    for path in (current_path, current_step, goal_path, goal_step):
        if not path.is_file():
            raise FileNotFoundError(path)
    current, goal = _surface(current_path), _surface(goal_path)

    # Exactly FusionPointDeltaDataset.__getitem__'s goal-defined frame.
    center = 0.5 * (goal["points"].min(axis=0) + goal["points"].max(axis=0))
    point_scale = point_cloud_scale(goal["points"])
    if not math.isfinite(point_scale) or point_scale <= 1.0e-8:
        raise ValueError("New goal has invalid normalization scale")
    rng = np.random.default_rng(_stable_seed(sample_id, source_dataset.base.seed, 0))
    current_indices = _sample_indices(len(current["points"]), source_dataset.base.num_points,
                                      rng=rng, positive=None,
                                      positive_fraction=source_dataset.base.positive_sample_fraction)
    goal_indices = _sample_indices(len(goal["points"]), source_dataset.base.num_points,
                                   rng=rng, positive=None,
                                   positive_fraction=source_dataset.base.positive_sample_fraction)
    item: dict[str, Any] = {
        "schema": PROBE_OBSERVATION_SCHEMA,
        "current_points": torch.from_numpy(
            ((current["points"][current_indices] - center[None, :]) / point_scale).astype(np.float32)),
        "current_normals": torch.from_numpy(current["normals"][current_indices].astype(np.float32)),
        "goal_points": torch.from_numpy(
            ((goal["points"][goal_indices] - center[None, :]) / point_scale).astype(np.float32)),
        "goal_normals": torch.from_numpy(goal["normals"][goal_indices].astype(np.float32)),
        "point_mask": torch.ones(source_dataset.base.num_points, dtype=torch.bool),
        "normalization_center": torch.from_numpy(center.astype(np.float32)),
        "normalization_scale": torch.tensor(point_scale, dtype=torch.float32),
    }
    # FusionFlowMatchingDataset reads back the base float32 scale before its
    # entity/BRep normalisation; preserve that detail for bitwise baseline.
    entity_scale = float(item["normalization_scale"])
    entity_center = item["normalization_center"].numpy().astype(np.float32)
    entity_features, entity_mask, entities = aggregate_face_entities(
        current, center=entity_center, scale=entity_scale,
        max_entities=source_dataset.max_entities,
        feature_dim=source_dataset.entity_feature_dim,
    )
    pointer_mask = np.asarray([
        entity["entity_type"] == "construction_plane" or int(entity["surface_type_id"]) == 0
        for entity in entities
    ] + [False] * (source_dataset.max_entities - len(entities)), dtype=np.bool_)
    item.update(entity_features=torch.from_numpy(entity_features),
                entity_mask=torch.from_numpy(entity_mask), pointer_mask=torch.from_numpy(pointer_mask))
    brep_path = source_dataset._pointercad_asset_path(sample_id)
    brep_values = pointercad_brep_tensors(
        brep_path, entities, center=entity_center, scale=entity_scale,
        max_entities=source_dataset.max_entities, max_edges=source_dataset.pointercad_max_edges,
    )
    for key, value in zip(("pointercad_face_grids", "pointercad_face_mask",
                           "pointercad_edge_grids", "pointercad_edge_faces",
                           "pointercad_edge_mask", "pointercad_edge_reverse_index"), brep_values):
        item[key] = torch.from_numpy(value)
    for key in _CONTRACT_FIELDS:
        item[key] = getattr(source_dataset, key).clone()
    planes = []
    for entity in entities:
        if pointer_mask[int(entity["local_id"])]:
            planes.append(support_plane_from_entity(entity).to_dict())
        else:
            planes.append(None)
    proof = {
        "schema": PROBE_OBSERVATION_SCHEMA,
        "condition_id": condition_id,
        "source_manifest": str(source_dataset.base.manifest),
        "source_manifest_sha256": sha256(source_dataset.base.manifest),
        "source_row_index": source_index,
        "source_sample_id": sample_id,
        "source_rows_loaded": len(source_dataset),
        "sampling_seed_sample_id": sample_id,
        "sampling_seed": int(source_dataset.base.seed),
        "training": False,
        "ground_truth_conditioning": False,
        "historical_admission_claim_for_new_goal": False,
        "normalization_policy": "goal_bbox_center_and_goal_bbox_diagonal",
        "recomputed_modalities": ["current_points", "goal_points", "entity_features",
                                  "pointercad_face_grids", "pointercad_edge_grids"],
        "asset_sha256": {str(path): sha256(path) for path in
                         (current_step, current_path, goal_step, goal_path, brep_path)},
    }
    metadata = {
        "split": "same_current_probe", "row_index": source_index,
        "sample_id": f"{sample_id}::{condition_id}",
        "source_sample_id": sample_id, "condition_id": condition_id,
        "design_id": str(row.get("design_id") or ""),
        "scale_mm": entity_scale, "normalization_center": entity_center.tolist(),
        "entities": copy.deepcopy(entities), "candidate_planes": planes,
        "current_step": str(current_step), "target_step": str(goal_step),
        "goal_step": str(goal_step), "current_point_path": str(current_path),
        "target_point_path": str(goal_path), "goal_point_path": str(goal_path),
        "comparison_target": "explicit_counterfactual_target_not_historical_admission",
        "probe_observation_contract": proof,
    }
    return item, metadata


def rebuild_rollout_observation(
    template_item: Mapping[str, Any],
    template_metadata: Mapping[str, Any],
    current_surface_path: str | Path,
    current_step_path: str | Path,
    current_brep_path: str | Path,
    *,
    rollout_sample_id: str,
    sampling_protocol: Mapping[str, Any] | None = None,
    full_cloud: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Re-observe an executed STEP while retaining the row's final goal.

    The template supplies only fixed inference contracts and the final-goal
    paths. Current point, entity, face-grid, and edge-grid tensors are rebuilt
    from the executed state. No target or teacher tensor is read here.
    """
    configure_legacy()
    from cad_foundation.vla.point_delta import point_cloud_scale
    from cad_foundation.vla.point_delta_dataset import _sample_indices, _stable_seed
    from cad_vla_flow.dataset import (
        aggregate_face_entities, pointercad_brep_tensors, support_plane_from_entity,
    )

    if not rollout_sample_id or any(char in rollout_sample_id for char in "/\\"):
        raise ValueError("rollout_sample_id must be a nonempty path-free name")
    current_path = Path(current_surface_path).resolve()
    current_step = Path(current_step_path).resolve()
    brep_path = Path(current_brep_path).resolve()
    goal_path = Path(template_metadata["goal_point_path"]).resolve()
    goal_step = Path(template_metadata["goal_step"]).resolve()
    for path in (current_path, current_step, brep_path, goal_path, goal_step):
        if not path.is_file():
            raise FileNotFoundError(path)

    current, goal = _surface(current_path), _surface(goal_path)
    if sampling_protocol is None:
        center = 0.5 * (goal["points"].min(axis=0) + goal["points"].max(axis=0))
        point_scale = point_cloud_scale(goal["points"])
    else:
        # The full canonical goal fixes units for all views and all steps.
        # Do not let a random 512-point subset redefine labels or BRep frames.
        center = torch.as_tensor(template_item["normalization_center"]).detach().cpu().numpy().copy()
        point_scale = float(template_item["normalization_scale"])
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Multiview canonical normalization center is invalid")
        full_center = 0.5 * (goal["points"].min(axis=0) + goal["points"].max(axis=0))
        full_scale = np.float32(point_cloud_scale(goal["points"]))
        if (not np.array_equal(center.astype(np.float32), full_center.astype(np.float32))
                or np.float32(point_scale) != full_scale):
            raise ValueError("Multiview canonical frame differs from the full goal geometry")
    if not math.isfinite(point_scale) or point_scale <= 1.0e-8:
        raise ValueError("Rollout goal has invalid normalization scale")

    point_count = int(template_item["current_points"].shape[0])
    proof = template_metadata.get("probe_observation_contract") or {}
    seed = int(proof.get("sampling_seed", 20260910))
    source_sample_id = str(template_metadata.get("source_sample_id") or rollout_sample_id)
    sampling_proof = None
    if full_cloud:
        current_indices = goal_indices = slice(None)
    elif sampling_protocol is None:
        rng = np.random.default_rng(_stable_seed(source_sample_id, seed, 0))
        current_indices = _sample_indices(
            len(current["points"]), point_count, rng=rng, positive=None, positive_fraction=0.25
        )
        goal_indices = _sample_indices(
            len(goal["points"]), point_count, rng=rng, positive=None, positive_fraction=0.25
        )
    else:
        from minimal_cad.multiview import sample_multiview_indices

        current_indices, goal_indices, sampling_proof = sample_multiview_indices(
            len(current["points"]), len(goal["points"]), point_count, sampling_protocol)
    item: dict[str, Any] = {
        "schema": PROBE_OBSERVATION_SCHEMA,
        "current_points": torch.from_numpy(
            ((current["points"][current_indices] - center[None, :]) / point_scale).astype(np.float32)
        ),
        "current_normals": torch.from_numpy(current["normals"][current_indices].astype(np.float32)),
        "goal_points": torch.from_numpy(
            ((goal["points"][goal_indices] - center[None, :]) / point_scale).astype(np.float32)
        ),
        "goal_normals": torch.from_numpy(goal["normals"][goal_indices].astype(np.float32)),
        "point_mask": torch.ones(point_count, dtype=torch.bool),
        "normalization_center": torch.from_numpy(center.astype(np.float32)),
        "normalization_scale": torch.tensor(point_scale, dtype=torch.float32),
    }
    if full_cloud:
        for prefix in ("current", "goal"):
            item[f"{prefix}_point_mask"] = torch.ones(len(item[f"{prefix}_points"]), dtype=torch.bool)
        item["point_mask"] = item["current_point_mask"]

    max_entities = int(template_item["entity_features"].shape[0])
    feature_dim = int(template_item["entity_features"].shape[1])
    max_edges = int(template_item["pointercad_edge_grids"].shape[0])
    entity_center = item["normalization_center"].numpy().astype(np.float32)
    entity_scale = float(item["normalization_scale"])
    entity_features, entity_mask, entities = aggregate_face_entities(
        current, center=entity_center, scale=entity_scale,
        max_entities=max_entities, feature_dim=feature_dim,
    )
    pointer_mask = np.asarray([
        entity["entity_type"] == "construction_plane" or int(entity["surface_type_id"]) == 0
        for entity in entities
    ] + [False] * (max_entities - len(entities)), dtype=np.bool_)
    item.update(
        entity_features=torch.from_numpy(entity_features),
        entity_mask=torch.from_numpy(entity_mask),
        pointer_mask=torch.from_numpy(pointer_mask),
    )
    brep_values = pointercad_brep_tensors(
        brep_path, entities, center=entity_center, scale=entity_scale,
        max_entities=max_entities, max_edges=max_edges,
    )
    for key, value in zip(("pointercad_face_grids", "pointercad_face_mask",
                           "pointercad_edge_grids", "pointercad_edge_faces",
                           "pointercad_edge_mask", "pointercad_edge_reverse_index"), brep_values):
        item[key] = torch.from_numpy(value)
    for key in _CONTRACT_FIELDS:
        if key not in template_item:
            raise KeyError(f"Rollout template is missing contract field: {key}")
        item[key] = template_item[key].clone()

    planes = []
    for entity in entities:
        if pointer_mask[int(entity["local_id"])]:
            planes.append(support_plane_from_entity(entity).to_dict())
        else:
            planes.append(None)
    observation_proof = {
        "schema": "minimal_cad.executed_step_rollout_observation.v1",
        "rollout_sample_id": rollout_sample_id,
        "source_sample_id": source_sample_id,
        "ground_truth_conditioning": False,
        "current_state_source": "previous_autonomous_FreeCAD_execution",
        "goal_source": "fixed_design_final_goal",
        "normalization_policy": "goal_bbox_center_and_goal_bbox_diagonal",
        "asset_sha256": {str(path): sha256(path) for path in
                         (current_step, current_path, goal_step, goal_path, brep_path)},
    }
    metadata = copy.deepcopy(dict(template_metadata))
    metadata.update({
        "sample_id": rollout_sample_id,
        "scale_mm": entity_scale,
        "normalization_center": entity_center.tolist(),
        "entities": entities,
        "candidate_planes": planes,
        "current_step": str(current_step),
        "current_point_path": str(current_path),
        "closed_loop_observation_contract": observation_proof,
    })
    if sampling_proof is not None:
        observation_proof["normalization_policy"] = "canonical_full_goal_template_frame"
        metadata["multiview_sampling"] = sampling_proof
    return item, metadata


def assert_baseline_observation_matches(
    source_item: Mapping[str, Any], probe_item: Mapping[str, Any],
) -> dict[str, Any]:
    """Reject baseline drift in any actual frontend input or shared units."""
    fields = set(OBSERVATION_FIELDS) | set(_CONTRACT_FIELDS) | {
        "normalization_center", "normalization_scale",
    }
    checked = []
    for key in sorted(fields):
        if key not in source_item and key not in probe_item:
            continue
        if key not in source_item or key not in probe_item:
            raise ValueError(f"Baseline observation field presence differs: {key}")
        expected, actual = source_item[key], probe_item[key]
        if expected.dtype != actual.dtype or expected.shape != actual.shape or not torch.equal(expected, actual):
            raise ValueError(f"Baseline observation mismatch: {key}")
        checked.append(key)
    return {"status": "PASS", "bitwise_equal": True, "checked_fields": checked,
            "target_fields_compared": False}


def encode_probe_targets(
    item: Mapping[str, Any], metadata: Mapping[str, Any],
    descriptor: Mapping[str, Any], spec: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """Encode separately supplied experiment GT using the *new* goal scale.

    Descriptor fields: profile_schema, signed_distance_mm, operation, extent,
    pointer. Operation/extent may be vocabulary strings or integer IDs. This
    diagnostic-only function is never called by rebuild_probe_observation or
    the frozen frontend. It makes no historical surrogate/admission claim.
    """
    configure_legacy()
    from cad_vla_flow.dataset import equivalent_support_pointer_mask, support_plane_from_entity
    from cad_vla_flow.parameter_contract import (
        ExtentKind, OrderedMagnitudeFSQ, ParameterExecutionContract, extent_rule,
    )
    from cad_vla_flow.profile_compiler import StrictProfileCompiler
    from cad_vla_flow.profile_flow import (
        ProfileFlowCapacity, _to_profile_geometry_slots,
        continuous_from_schema_tensors, topology_from_schema_tensors,
    )
    from cad_vla_flow.profile_geometry_fsq import ProfileGeometryFSQ, PROFILE_GEOMETRY_SLOT_KINDS
    from cad_vla_flow.profile_schema import ProfileCapacity, ProfileSchema

    scale = float(item["normalization_scale"])
    if not math.isfinite(scale) or scale <= 0 or scale != float(metadata["scale_mm"]):
        raise ValueError("GT encoding scale differs from observation frame")
    action = descriptor.get("oracle_action", descriptor)
    pointer = int(action["pointer"])
    if not 0 <= pointer < len(metadata["entities"]) or not bool(item["pointer_mask"][pointer]):
        raise ValueError("GT pointer is not a legal observation support plane")
    plane = support_plane_from_entity(metadata["entities"][pointer])
    # A target-generation manifest can be passed directly; accept its names
    # as well as the compact descriptor names used in isolated tests.
    schema = ProfileSchema.from_dict(descriptor.get("profile_schema_json", descriptor.get("profile_schema")))
    original = schema.profiles[0].plane
    alignment = float(np.dot(original.normal, plane.normal))
    offset = abs(float(np.dot(np.asarray(original.origin) - np.asarray(plane.origin), plane.normal)))
    if abs(alignment) < 1.0 - 1.0e-6 or offset > 0.001:
        raise ValueError("GT profile schema is not on its declared support plane")
    schema = StrictProfileCompiler().validate(schema.reframe(plane)).canonicalize_shared_vertices()
    distance_mm = float(action.get("signed_distance_mm", action.get("distance_mm"))) * (1.0 if alignment >= 0 else -1.0)
    operation = action["operation"]
    operation = spec["operations"].index(operation) if isinstance(operation, str) else int(operation)
    extent = action["extent"]
    extent = spec["extent_types"].index(extent) if isinstance(extent, str) else int(extent)
    execution = ParameterExecutionContract.from_dict(spec["parameter_execution_contract"])
    execution.assert_executable_operation(spec["operations"][operation])
    execution.assert_executable_gt(spec["extent_types"][extent])
    if extent_rule(spec["extent_types"][extent]).kind is not ExtentKind.ONE_SIDE:
        raise ValueError("This bounded probe supports one-sided distance extrusions only")
    magnitude_quantizer = OrderedMagnitudeFSQ.from_dict(spec["distance_contract"])
    encoded_distance = magnitude_quantizer.encode_gt(
        distance_mm, scale_mm=scale, extent_type=spec["extent_types"][extent],
    )
    magnitude = encoded_distance.magnitudes[0]
    capacity = ProfileFlowCapacity.from_dict(CAPACITY)
    tensorized = schema.tensorize(ProfileCapacity(**CAPACITY), normalization_scale=scale)
    topology = topology_from_schema_tensors(tensorized, capacity)
    masks = topology.valid_masks(capacity)
    if topology.curve_type[masks["curve"]].gt(2).any():
        raise ValueError("Probe supports Line/Circle/Arc only")
    continuous = continuous_from_schema_tensors(tensorized, topology, capacity)
    values, active = _to_profile_geometry_slots(continuous, topology, masks, capacity)
    profile_quantizer = ProfileGeometryFSQ.from_dict(spec["profile_contract"])
    encoded_profile = profile_quantizer.encode_torch(values, PROFILE_GEOMETRY_SLOT_KINDS, active)
    decoded_profile = profile_quantizer.decode_latent_torch(
        encoded_profile.codes, encoded_profile.residual_latent, PROFILE_GEOMETRY_SLOT_KINDS, active,
    )
    if float(((decoded_profile - values).abs() * active).max()) * scale > 0.001:
        raise ValueError("Counterfactual Profile quantizer roundtrip exceeds 0.001 mm")
    positive = equivalent_support_pointer_mask(
        metadata["entities"], origin_mm=np.asarray(plane.origin, dtype=np.float64),
        axis=np.asarray(plane.normal, dtype=np.float64),
        max_plane_offset_mm=0.001, max_normal_error=1.0e-6,
    )
    positive = np.concatenate((positive, np.zeros(len(item["entity_mask"]) - len(positive), dtype=bool)))
    if not bool(positive[pointer]) or np.any(positive & ~item["pointer_mask"].numpy()):
        raise ValueError("Counterfactual equivalent support set is invalid")
    return {
        "operation": torch.tensor(operation), "pointer": torch.tensor(pointer),
        "pointer_positive_mask": torch.from_numpy(positive), "extent": torch.tensor(extent),
        "direction": torch.tensor(int(encoded_distance.direction)),
        "distance_code": torch.tensor(int(magnitude.code)),
        "distance_residual_latent": torch.tensor(float(magnitude.atanh_latent), dtype=torch.float32),
        "distance_residual_unit": torch.tensor(float(magnitude.unit_residual), dtype=torch.float32),
        "distance_values": torch.tensor(distance_mm / scale, dtype=torch.float32),
        "distance_mm": torch.tensor(distance_mm, dtype=torch.float32),
        "distance_valid": torch.tensor(True),
        "profile_count": topology.profile_count[0], "loop_count": topology.loop_count[0],
        "curve_count": topology.curve_count[0],
        "loop_is_outer": (topology.loop_role[0].eq(0) & masks["loop"][0]).long(),
        "curve_type": (topology.curve_type[0] + 1) * masks["curve"][0].long(),
        "curve_normal_sign": torch.where(topology.curve_normal_sign[0].bool(), 1, -1),
        "profile_codes": encoded_profile.codes[0], "profile_values": values[0].float(),
        "profile_active_mask": active[0],
        "profile_residual_latent": encoded_profile.residual_latent[0].float(),
        "profile_residual_unit": encoded_profile.residual_unit[0].float(),
    }
