"""Expanded grid coverage, exact control reuse, and real measurement boundaries."""
import copy
import math
from pathlib import Path

import pytest
import torch

# These tests assert byte identity with the archived v2 model. The autonomous
# v3 project intentionally changes that model contract, so its v3-specific
# cache and execution tests replace this historical suite.
pytestmark = pytest.mark.skip(reason="archived v2 reference contract is incompatible with autonomous v3")

from minimal_cad.data import configure_legacy
from minimal_cad.expanded_panel import (
    FAMILIES, REFERENCE_RUN, SOURCE_CACHE, OUTPUT_ROOT, assert_tensors_identical, copy_reused_case,
    expanded_parameters, inspect_steps_validated, tensor_dict_digest, validate_expansion, validate_reference,
)
from minimal_cad.sketch_targets import panel_parameters, schema_for_case, encode_sketch_targets


@pytest.fixture(scope="module")
def reference():
    if not (REFERENCE_RUN / "cache/cache.pt").is_file():
        pytest.skip("reference run unavailable")
    configure_legacy()
    return validate_reference(REFERENCE_RUN, SOURCE_CACHE)


def test_original_train_and_validation_are_exactly_preserved_in_expanded_grid():
    original, expanded = panel_parameters(), expanded_parameters()
    assert expanded[:8] == original[:8]
    assert expanded[-4:] == original[-4:]
    assert len(expanded) == 36
    assert all(case["split"] == "train" for case in expanded[:32])
    assert all(case["split"] == "val" for case in expanded[32:])
    signature = lambda c: (c["family"], c["factor"], tuple(c["offset_uv_mm"]), c["signed_distance_mm"])
    assert len({signature(c) for c in expanded}) == 36
    for family in FAMILIES:
        rows = [case for case in expanded[8:32] if case["family"] == family]
        assert len(rows) == 4
        assert rows[0]["factor"] == rows[1]["factor"] == .8
        assert rows[2]["factor"] == rows[3]["factor"] == 1.1
        for first, second in ((rows[0], rows[1]), (rows[2], rows[3])):
            assert first["offset_uv_mm"] == second["offset_uv_mm"]
            assert first["signed_distance_mm"] > 0 > second["signed_distance_mm"] > -2


def test_declared_footprints_fit_inside_current_incircle_with_positive_floor():
    bound = math.hypot(2.15, 1.3)
    for case in expanded_parameters()[8:32]:
        assert bound * case["factor"] + math.hypot(*case["offset_uv_mm"]) < 3 - .12
        if case["signed_distance_mm"] < 0:
            assert 2 + case["signed_distance_mm"] >= .75


def test_reused_control_features_labels_and_assets_are_bitwise_equal(reference, tmp_path):
    source_row = reference["reference"]["val"][0]
    case = reference["manifest"]["cases"][8]
    copied_case, copied = copy_reused_case(case, source_row, tmp_path, reference["binding"])
    for group in ("features", "targets"):
        assert_tensors_identical(source_row[group], copied[group], group)
        assert tensor_dict_digest(source_row[group]) == tensor_dict_digest(copied[group])
    assert Path(copied_case["target_step"]).read_bytes() == Path(case["target_step"]).read_bytes()
    assert Path(copied_case["goal_point_path"]).read_bytes() == Path(case["goal_point_path"]).read_bytes()
    assert copied["metadata"]["reuse"]["reference_split"] == "val"
    changed = copy.deepcopy(copied["targets"])
    changed["distance_mm"] += .001
    with pytest.raises(ValueError, match="tensor changed"):
        assert_tensors_identical(source_row["targets"], changed, "control")


def test_all_24_added_geometries_encode_with_unchanged_quantizers(reference):
    from cad_vla_flow.profile_schema import SupportPlane
    from minimal_cad.cad_validation import compile_prediction

    record = reference["source_record"]
    spec = reference["reference"]["spec"]
    meta = record["metadata"]
    pointer = int(record["targets"]["pointer"])
    plane = SupportPlane.from_dict(meta["candidate_planes"][pointer])
    item = {"normalization_scale": torch.tensor(meta["scale_mm"]),
            "pointer_mask": record["features"]["pointer_mask"],
            "entity_mask": record["features"]["entity_mask"]}
    for case in expanded_parameters()[8:32]:
        schema = schema_for_case(plane, case)
        descriptor = {**case, "profile_schema_json": schema.to_dict(), "pointer": pointer,
            "operation": "JoinFeatureOperation" if case["signed_distance_mm"] > 0 else "CutFeatureOperation",
            "extent": "OneSideFeatureExtentType"}
        target = encode_sketch_targets(item, meta, descriptor, spec)
        compiled, _, _ = compile_prediction(record, target, {"spec": spec})
        assert len(compiled.profile_specs) == len(schema.profiles)
        assert tuple(target["profile_values"].shape) == (2, 3, 16, 5)


def test_real_worker_uses_validated_conserving_boolean_measurement(reference):
    current = reference["source_record"]["metadata"]["current_step"]
    proof = inspect_steps_validated({"left": current, "right": current},
        comparisons=[("left", "right")], current=current)
    metric = proof["comparisons"]["left__right"]
    assert metric["symmetric_difference_mm3"] == 0
    validation = metric["validated_kernel_metrics"]["kernel_boolean_validation"]
    assert validation["fresh_shapes_per_boolean"]
    assert validation["attempts"][validation["selected_attempt"]]["accepted"]


@pytest.mark.parametrize("change", ["validation_into_training", "gt_into_observation", "reused_feature"])
def test_expanded_gpu_boundary_rejects_control_or_input_corruption(reference, change):
    path = OUTPUT_ROOT / "cache/preflight.pt"
    if not path.is_file():
        pytest.skip("completed expanded CPU preflight unavailable")
    prepared = torch.load(path, map_location="cpu", weights_only=False)
    if change == "validation_into_training":
        prepared["train"][-1], prepared["val"][0] = prepared["val"][0], prepared["train"][-1]
        message = "validation identity or ordering"
    elif change == "gt_into_observation":
        prepared["observations"]["train_08_circle"]["oracle_profile"] = torch.ones(1)
        message = "input-only"
    else:
        prepared["val"][0]["features"]["memory"][0, 0] += .1
        message = "reused frontend features"
    with pytest.raises(ValueError, match=message):
        validate_expansion(prepared, reference, OUTPUT_ROOT)
