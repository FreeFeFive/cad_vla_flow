"""No decision priors/semantic masks survive the independent cache adapter."""
import copy

import pytest
import torch

from tools.prepare_autonomous_cache import prepare_payload, REMOVED_FEATURES


def source_payload():
    row = {"features": {"memory": torch.randn(3, 4), "scale": torch.tensor(2.),
                        "pointer_mask": torch.tensor([True, False]),
                        **{name: torch.ones(3) for name in REMOVED_FEATURES}},
           "targets": {"operation": torch.tensor(2), "loop_is_outer": torch.tensor([[1, 0]])},
           "metadata": {"sample_id": "original"}}
    return {"spec": {"model_config": {"architecture_version": 2},
                     "sketch_contract": {"first_loop_outer_remaining_inner": True}},
            "train": [row], "val": [copy.deepcopy(row)]}


def test_cache_adapter_preserves_observations_and_labels_without_mutating_source():
    source = source_payload()
    before = copy.deepcopy(source)
    result, removed = prepare_payload(source, 1, 1)
    assert result["spec"]["model_config"]["architecture_version"] == 3
    assert source["spec"] == before["spec"]
    assert set(removed.values()) == {2}
    for split in ("train", "val"):
        row = result[split][0]
        assert not set(row["features"]).intersection(REMOVED_FEATURES)
        for key, value in row["features"].items():
            assert torch.equal(value, before[split][0]["features"][key])
        for key, value in row["targets"].items():
            assert torch.equal(value, before[split][0]["targets"][key])
        assert all(key in source[split][0]["features"] for key in REMOVED_FEATURES)


@pytest.mark.parametrize("train,val", [(33, 4), (32, 5), (0, 1), (1, 0)])
def test_cache_cannot_expand_authorized_limits(train, val):
    with pytest.raises(ValueError, match="train<=32"):
        prepare_payload(source_payload(), train, val)


def test_cache_rejects_insufficient_source_instead_of_repeating_rows():
    with pytest.raises(ValueError, match="fewer"):
        prepare_payload(source_payload(), 2, 1)
