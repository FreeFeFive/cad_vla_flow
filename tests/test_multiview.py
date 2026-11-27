"""Sampling invariants and real CPU observation rebuilding; no training/GPU."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from minimal_cad.multiview import (
    SAMPLING_SCHEMA, normalize_sampling_protocol, sample_multiview_indices, sampling_seeds, view_tasks,
)


def protocol(**updates):
    return {"schema": SAMPLING_SCHEMA, "trajectory_id": "train_00000", "view_id": 0,
            "stage": "canonical", "round_id": 0, "position": 0, "raw_points": 16384, **updates}


def test_five_different_views_are_reproducible():
    current_hashes, goal_hashes = set(), set()
    for view in range(5):
        current, goal, proof = sample_multiview_indices(16384, 16384, 512, protocol(view_id=view))
        repeated = sample_multiview_indices(16384, 16384, 512, protocol(view_id=view))
        assert np.array_equal(current, repeated[0])
        assert np.array_equal(goal, repeated[1])
        assert proof == repeated[2]
        current_hashes.add(proof["current_indices_sha256"])
        goal_hashes.add(proof["goal_indices_sha256"])
    assert len(current_hashes) == len(goal_hashes) == 5


def test_goal_is_fixed_across_steps_stages_and_rounds_current_is_independent():
    base = sample_multiview_indices(16384, 16384, 512, protocol())
    for updates in ({"position": 1}, {"round_id": 3}, {"stage": "rollout"}):
        altered = sample_multiview_indices(16384, 16384, 512, protocol(**updates))
        assert np.array_equal(base[1], altered[1])
        assert not np.array_equal(base[0], altered[0])
    seeds = sampling_seeds(protocol())
    assert seeds["current"] != seeds["goal"]
    # Consuming the current RNG (or changing its population) cannot touch goal RNG.
    rng = np.random.default_rng(seeds["current"])
    rng.choice(317, size=999, replace=True)
    from cad_foundation.vla.point_delta_dataset import _sample_indices

    goal = _sample_indices(16384, 512, rng=np.random.default_rng(seeds["goal"]),
                           positive=None, positive_fraction=0.25)
    assert np.array_equal(base[1], goal)


def test_disjoint_workers_cover_each_transition_view_once():
    one = list(view_tasks(7, 5, 0, 2))
    two = list(view_tasks(7, 5, 1, 2))
    assert set(one).isdisjoint(two)
    assert set(one) | set(two) == {(transition, view) for transition in range(7) for view in range(5)}


@pytest.mark.parametrize("updates", [{"view_id": -1}, {"view_id": True}, {"stage": ""},
                                     {"schema": "wrong"}, {"raw_points": 7}])
def test_invalid_protocol_rejected(updates):
    with pytest.raises(ValueError):
        normalize_sampling_protocol(protocol(**updates))


def test_raw_density_and_input_contract_rejected():
    with pytest.raises(ValueError, match="raw point populations"):
        sample_multiview_indices(4096, 16384, 512, protocol())
    with pytest.raises(ValueError, match="exactly 512"):
        sample_multiview_indices(16384, 16384, 256, protocol())


@pytest.fixture(scope="module")
def canonical():
    root = Path("/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_native_multistep_all_20261006_v1")
    prepared = root / "rollout_templates_full_v1"
    if not (prepared / "rows/0000.pt").is_file():
        pytest.skip("canonical server integration assets unavailable")
    from minimal_cad.data import configure_legacy
    from tools.build_multiview_cache import canonical_brep_index

    configure_legacy()
    template = torch.load(prepared / "rows/0000.pt", map_location="cpu", weights_only=False)
    index_path, index = canonical_brep_index(prepared)
    source_id = template["metadata"]["source_sample_id"]
    brep = index_path.parent / index["entries"][source_id]["path"]
    return template, brep


def rebuilt(canonical, **kwargs):
    from minimal_cad.probe_inputs import rebuild_rollout_observation

    template, brep = canonical
    metadata = template["metadata"]
    return rebuild_rollout_observation(
        template["observation"], metadata, metadata["current_point_path"], metadata["current_step"],
        brep, rollout_sample_id="sampling_test", **kwargs)


def test_legacy_none_preserves_old_sampling_and_no_new_metadata(canonical):
    default, metadata = rebuilt(canonical)
    explicit, _ = rebuilt(canonical, sampling_protocol=None)
    assert "multiview_sampling" not in metadata
    for key in default:
        if isinstance(default[key], torch.Tensor):
            assert torch.equal(default[key], explicit[key]), key
    template = canonical[0]["observation"]
    for key in ("current_points", "current_normals", "goal_points", "goal_normals"):
        assert torch.equal(default[key], template[key]), key


def test_real_five_views_keep_geometry_units_and_goal_fixed(canonical):
    template = canonical[0]["observation"]
    hashes = set()
    for view in range(5):
        item, metadata = rebuilt(canonical, sampling_protocol=protocol(view_id=view))
        assert torch.equal(item["normalization_center"], template["normalization_center"])
        assert torch.equal(item["normalization_scale"], template["normalization_scale"])
        assert torch.equal(item["entity_features"], template["entity_features"])
        assert item["current_points"].shape == (512, 3)
        hashes.add(metadata["multiview_sampling"]["current_indices_sha256"])
        later, _ = rebuilt(canonical, sampling_protocol=protocol(view_id=view, position=2, round_id=3,
                                                                 stage="rollout"))
        assert torch.equal(item["goal_points"], later["goal_points"])
        assert not torch.equal(item["current_points"], later["current_points"])
    assert len(hashes) == 5


def test_changed_canonical_normalization_is_rejected(canonical):
    template, brep = canonical
    changed = copy.deepcopy(template)
    changed["observation"]["normalization_scale"] *= 2
    with pytest.raises(ValueError, match="differs from the full goal geometry"):
        rebuilt((changed, brep), sampling_protocol=protocol())
