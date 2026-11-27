"""CPU boundary tests: observation-only caching and explicit bounded admission."""
import copy

import pytest
import torch

from minimal_cad.data import (
    CAPACITY, SCHEMA, _check_limits, collate_rows, configure_legacy,
    frozen_features, load_cache,
)


@pytest.mark.parametrize("train,val", [(0, 4), (33, 4), (8, 0), (8, 5), (-1, 1)])
def test_full_or_empty_dataset_limits_rejected(train, val):
    with pytest.raises(ValueError, match="train_limit"):
        _check_limits(train, val)


def test_highest_authorized_limits_accepted():
    _check_limits(32, 4)


def test_cache_loader_cannot_bypass_limits(tmp_path):
    path = tmp_path / "cache.pt"
    torch.save({"schema": SCHEMA, "train": [{}] * 33, "val": [{}]}, path)
    with pytest.raises(ValueError, match="train_limit"):
        load_cache(path)


@pytest.mark.parametrize("overflow", ["profile", "loop", "curve"])
def test_fixed_capacity_rejects_overflow_instead_of_truncating(overflow):
    configure_legacy()
    from cad_vla_flow.profile_schema import (
        CircleCurveUV, ProfileCapacity, ProfileCapacityError, ProfileLoop,
        ProfileSchema, ProfileSpec, SupportPlane,
    )
    plane = SupportPlane.from_origin_normal((0, 0, 0), (0, 0, 1))
    curves = tuple(CircleCurveUV((0, 0), 1, curve_id=str(i))
                   for i in range(CAPACITY["max_curves"] + 1 if overflow == "curve" else 1))
    loops = tuple(ProfileLoop(str(i), i == 0, curves)
                  for i in range(CAPACITY["max_loops"] + 1 if overflow == "loop" else 1))
    schema = ProfileSchema(tuple(ProfileSpec(str(i), None, plane, loops)
                                 for i in range(CAPACITY["max_profiles"] + 1 if overflow == "profile" else 1)))
    with pytest.raises(ProfileCapacityError):
        schema.tensorize(ProfileCapacity(**CAPACITY), normalization_scale=1.0)


class FakeFrozenFrontend(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.condition_encoder = torch.nn.Identity()
        self.pointer_brep_encoder = torch.nn.Identity()
        self.seen = None

    def forward(self, observation):
        self.seen = set(observation)
        seed = observation["current_points"].mean()
        self.pointer_brep_encoder((torch.zeros(1, 203, 1088), torch.zeros(1, 203, 128)))
        self.condition_encoder((seed.expand(1, 1236, 1088), torch.ones(1, 1236, dtype=torch.bool),
                                seed.expand(1, 203, 1088)))
        return {"operation_logits": seed.expand(1, 5), "pointer_logits": seed.expand(1, 203)}


def test_cache_frontend_does_not_receive_ground_truth_or_positive_pointer_mask():
    item = {
        "current_points": torch.ones(512, 3), "entity_features": torch.ones(203, 16),
        "entity_mask": torch.ones(203, dtype=torch.bool),
        "pointer_mask": torch.ones(203, dtype=torch.bool),
        "operation_executable_mask": torch.tensor([False, False, True, True, False]),
        "extent_executable_mask": torch.tensor([False, True, False, False]),
        "extent_direction_compatibility": torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0],
                                                        [0, 0, 0, 1], [0, 0, 0, 1]]).bool(),
        "normalization_scale": torch.tensor(10.0),
        "operation_target": torch.tensor(2), "pointer_target": torch.tensor(7),
        "pointer_positive_mask": torch.ones(203, dtype=torch.bool),
        "profile_curve_geometry": torch.full((1, 1, 8, 9), 123.0),
        "next_points": torch.full((512, 3), 456.0),
    }
    model = FakeFrozenFrontend()
    first = frozen_features(model, item, torch.device("cpu"))
    assert not model.seen.intersection({"operation_target", "pointer_target", "pointer_positive_mask",
                                       "profile_curve_geometry", "next_points"})
    changed = copy.deepcopy(item)
    for key in ("operation_target", "pointer_target", "profile_curve_geometry", "next_points"):
        changed[key] += 1
    changed["pointer_positive_mask"] = ~changed["pointer_positive_mask"]
    second = frozen_features(model, changed, torch.device("cpu"))
    for key in first:
        assert torch.equal(first[key], second[key]), key
    assert torch.equal(first["direction_mask"], torch.tensor([False, True, True, False]))


def test_collate_keeps_targets_and_metadata_out_of_features():
    rows = [{"features": {"scale": torch.tensor(float(i + 1))},
             "targets": {"operation": torch.tensor(i)},
             "metadata": {"profile_schema_json": {"private_gt": i}}} for i in range(2)]
    batch = collate_rows(rows)
    assert set(batch["features"]) == {"scale"}
    assert batch["features"]["scale"].shape == (2,)
    assert batch["targets"]["operation"].tolist() == [0, 1]
    assert batch["metadata"][1]["profile_schema_json"]["private_gt"] == 1
