"""Target-generation contracts; these synthetic tests are not model accuracy."""
import copy

import pytest
import torch

from minimal_cad.probe_targets import oracle_action
from minimal_cad.cad_validation import prediction_to_schema
from test_cad_validation import fixture_prediction


def source():
    record, target, config = fixture_prediction("circle")
    target["pointer_positive_mask"] = torch.tensor([True, False])
    target["distance_values"] = target["distance_mm"] / record["metadata"]["scale_mm"]
    record["targets"] = target
    record["features"] = {"pointer_mask": torch.tensor([True, True])}
    for entity in record["metadata"]["entities"]:
        entity.update(entity_type="brep_face", surface_type_id=0)
    return record, config["spec"]


@pytest.mark.parametrize("variation", [
    {"kind": "baseline"}, {"kind": "distance", "distance_factor": 1.2},
    {"kind": "profile", "radius_factor": .9}, {"kind": "support", "pointer": 1}])
def test_oracle_construction_preserves_source_and_has_consistent_fsq(variation):
    record, spec = source()
    original = copy.deepcopy(record)
    modified = oracle_action(record, spec, variation)
    for name, value in original["targets"].items():
        assert torch.equal(record["targets"][name], value), name
    _, proof = prediction_to_schema(record, modified,
        {"spec": spec, "cad_validation": {"oracle_contract": True}})
    assert proof["oracle"] is True
    assert proof["evaluation_mode"] == "oracle_contract_not_model_accuracy"
    old, new = original["targets"], modified
    if variation["kind"] == "distance":
        assert float(new["distance_mm"]) == pytest.approx(float(old["distance_mm"]) * 1.2, abs=1e-5)
        assert torch.allclose(new["profile_values"], old["profile_values"], atol=1e-6)
    elif variation["kind"] == "profile":
        assert float(new["profile_values"][0, 0, 0, 4]) == pytest.approx(
            float(old["profile_values"][0, 0, 0, 4]) * .9, abs=1e-6)
        assert float(new["distance_mm"]) == pytest.approx(float(old["distance_mm"]), abs=1e-5)
    elif variation["kind"] == "support":
        assert int(new["pointer"]) == 1
        assert new["pointer_positive_mask"].tolist() == [False, True]
        assert torch.allclose(new["profile_values"], old["profile_values"], atol=1e-6)


@pytest.mark.parametrize("variation", [
    {"kind": "distance", "distance_factor": 2.0},
    {"kind": "profile", "radius_factor": 0.0},
    {"kind": "profile", "radius_factor": float("nan")},
    {"kind": "support", "pointer": 0},
    {"kind": "support", "pointer": 10},
    {"kind": "distance", "distance_factor": 1.2, "radius_factor": .9},
    {"kind": "baseline", "unknown_override": 1},
])
def test_probe_rejects_excessive_undeclared_or_combined_changes(variation):
    record, spec = source()
    with pytest.raises(ValueError):
        oracle_action(record, spec, variation)


def test_support_change_requires_real_legal_planar_face():
    record, spec = source()
    record["features"]["pointer_mask"][1] = False
    with pytest.raises(ValueError, match="illegal"):
        oracle_action(record, spec, {"kind": "support", "pointer": 1})
    record["features"]["pointer_mask"][1] = True
    record["metadata"]["entities"][1]["surface_type_id"] = 1
    with pytest.raises(ValueError, match="planar"):
        oracle_action(record, spec, {"kind": "support", "pointer": 1})
