"""CPU integration checks against one bounded source row, with no model run."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from minimal_cad.data import DEFAULT_CONFIG, load_source, targets_and_metadata
from minimal_cad.probe_inputs import (
    assert_baseline_observation_matches, encode_probe_targets, rebuild_probe_observation,
)


@pytest.fixture(scope="module")
def source():
    if not DEFAULT_CONFIG.is_file():
        pytest.skip("bounded source integration assets are unavailable")
    config, _, vocab, distance, execution, datasets = load_source(train_limit=28, val_limit=1)
    dataset = datasets["train"]
    item = dataset[27]
    row = dataset.base.rows[27]
    profile_contract = config["model"]["profile_flow"]["geometry_fsq"]
    targets, metadata = targets_and_metadata(item, row, profile_contract=profile_contract,
                                             split="train", index=27)
    spec = {"profile_contract": profile_contract, "distance_contract": distance.to_dict(),
            "parameter_execution_contract": execution.to_dict(),
            "operations": vocab.operations, "extent_types": vocab.extent_types}
    return dataset, row, item, targets, metadata, spec


def rebuild(source, condition="baseline", goal=None):
    dataset, row = source[:2]
    return rebuild_probe_observation(dataset, 27, goal or row["goal"]["surface_point_path"],
                                     row["goal"]["step_path"], condition_id=condition)


def descriptor(source):
    return {"profile_schema_json": source[4]["profile_schema_json"],
            "oracle_action": {key: source[3][key].item() for key in
                              ("distance_mm", "operation", "extent", "pointer")}}


def test_normal_getitem_baseline_is_bitwise_equal_and_new_id_preserves_sampling(source):
    item, metadata = rebuild(source)
    audit = assert_baseline_observation_matches(source[2], item)
    assert audit["bitwise_equal"] and len(audit["checked_fields"]) >= 20
    other, _ = rebuild(source, condition="different_experiment_label")
    for key in item:
        if isinstance(item[key], torch.Tensor):
            assert torch.equal(item[key], other[key]), key
    assert not metadata["probe_observation_contract"]["historical_admission_claim_for_new_goal"]


def test_no_ground_truth_or_change_supervision_read_by_observation_adapter(source):
    original, row = source[:2]
    dataset = copy.copy(original)
    dataset.base = copy.copy(original.base)
    # There is no target, profile, next-state, change mask or surrogate field
    # left to read. A regression to supervised __getitem__ fails this test.
    dataset.base.rows = [{key: copy.deepcopy(row[key]) for key in
                          ("sample_id", "design_id", "current", "goal")}]
    actual, _ = rebuild_probe_observation(dataset, 0, row["goal"]["surface_point_path"],
                                          row["goal"]["step_path"], condition_id="no_gt")
    assert_baseline_observation_matches(source[2], actual)
    assert not any(key.endswith("_target") or key.startswith("profile_") for key in actual)


def test_goal_frame_change_recomputes_current_entities_and_brep(source, tmp_path):
    with np.load(source[1]["goal"]["surface_point_path"], allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    payload["points"] = payload["points"] * 2.0 + np.array([13, -7, 4], dtype=np.float32)
    goal = tmp_path / "changed_goal.npz"
    np.savez(goal, **payload)
    old, _ = rebuild(source)
    new, metadata = rebuild(source, goal=goal)
    assert float(new["normalization_scale"]) == pytest.approx(2 * float(old["normalization_scale"]))
    assert metadata["normalization_center"] != old["normalization_center"].tolist()
    for key in ("current_points", "entity_features", "pointercad_face_grids", "pointercad_edge_grids"):
        assert not torch.equal(old[key], new[key]), key
    for key in ("current_normals", "entity_mask", "pointer_mask", "pointercad_edge_faces"):
        assert torch.equal(old[key], new[key]), key
    with pytest.raises(ValueError, match="Baseline observation mismatch"):
        assert_baseline_observation_matches(source[2], new)


def test_gt_reencoding_uses_exact_original_contract_and_new_scale(source):
    item, metadata = rebuild(source)
    actual = encode_probe_targets(item, metadata, descriptor(source), source[5])
    for key, expected in source[3].items():
        assert actual[key].dtype == expected.dtype, key
        assert actual[key].shape == expected.shape, key
        assert torch.equal(actual[key], expected), key
    rescaled_item, rescaled_metadata = copy.deepcopy(item), copy.deepcopy(metadata)
    rescaled_item["normalization_scale"] *= 2
    rescaled_metadata["scale_mm"] *= 2
    rescaled = encode_probe_targets(rescaled_item, rescaled_metadata, descriptor(source), source[5])
    assert torch.equal(rescaled["distance_mm"], actual["distance_mm"])
    active = actual["profile_active_mask"]
    assert torch.allclose(rescaled["profile_values"][active] * 2, actual["profile_values"][active])
    assert not torch.equal(rescaled["profile_codes"], actual["profile_codes"])


def test_gt_encoding_rejects_stale_scale_and_wrong_support_frame(source):
    item, metadata = rebuild(source)
    changed_metadata = copy.deepcopy(metadata)
    changed_metadata["scale_mm"] *= 2
    with pytest.raises(ValueError, match="scale differs"):
        encode_probe_targets(item, changed_metadata, descriptor(source), source[5])
    target = descriptor(source)
    target["oracle_action"]["pointer"] = 7
    with pytest.raises(ValueError, match="not on its declared support plane"):
        encode_probe_targets(item, metadata, target, source[5])
