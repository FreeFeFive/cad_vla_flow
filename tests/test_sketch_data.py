"""Meaningful hierarchy/physical-unit boundaries for the new same-current panel."""
import copy
from pathlib import Path

import pytest
import torch

from minimal_cad.data import CAPACITY, CAPACITY_SCHEMA, LEGACY_SCHEMA, SCHEMA, configure_legacy, load_cache
from minimal_cad.sketch_targets import (
    analytic_edit_check, encode_sketch_targets, panel_parameters, schema_for_case, sketch_spec,
)

SOURCE_CACHE = Path("/data1/LFM_data/cad_vla_flow_runs/cad_minimal_cache_train32_20260914_100700/cache.pt")


@pytest.fixture(scope="module")
def source():
    if not SOURCE_CACHE.is_file():
        pytest.skip("bounded source cache unavailable")
    configure_legacy()
    cache = load_cache(SOURCE_CACHE)
    record = cache["train"][27]
    spec = sketch_spec(cache["spec"])
    from cad_vla_flow.profile_schema import SupportPlane
    pointer = int(record["targets"]["pointer"])
    plane = SupportPlane.from_dict(record["metadata"]["candidate_planes"][pointer])
    item = {"normalization_scale": torch.tensor(record["metadata"]["scale_mm"]),
            "pointer_mask": record["features"]["pointer_mask"],
            "entity_mask": record["features"]["entity_mask"]}
    return record, spec, plane, item, pointer


def encode_case(source, case):
    record, spec, plane, item, pointer = source
    schema = schema_for_case(plane, case)
    descriptor = {**case, "profile_schema_json": schema.to_dict(), "pointer": pointer,
                  "operation": "JoinFeatureOperation" if case["signed_distance_mm"] > 0 else "CutFeatureOperation",
                  "extent": "OneSideFeatureExtentType"}
    return encode_sketch_targets(item, record["metadata"], descriptor, spec), descriptor


def test_panel_covers_new_hierarchies_and_signed_operations(source):
    cases = panel_parameters()
    assert sum(c["split"] == "train" for c in cases) == 8
    assert sum(c["split"] == "val" for c in cases) == 4
    signatures = {(c["family"], c["factor"], c["signed_distance_mm"], tuple(c["offset_uv_mm"])) for c in cases}
    assert len(signatures) == 12
    encoded = [encode_case(source, case)[0] for case in cases if case["split"] == "train"]
    assert max(int(t["profile_count"]) for t in encoded) == 2
    assert max(int(t["loop_count"].max()) for t in encoded) == 3
    assert max(int(t["curve_count"].max()) for t in encoded) == 12
    assert {int(t["operation"]) for t in encoded} == {2, 3}
    assert {int(t["direction"]) for t in encoded} == {1, 2}
    for target in encoded:
        assert tuple(target["profile_values"].shape) == (2, 3, 16, 5)
        for pi in range(int(target["profile_count"])):
            assert target["loop_is_outer"][pi, 0] == 1
            assert not target["loop_is_outer"][pi, 1:].any()


@pytest.mark.parametrize("case_index", [2, 4, 5, 6, 7])
def test_general_gt_encode_compiles_complete_geometry_at_new_scale(source, case_index):
    from minimal_cad.cad_validation import compile_prediction
    from cad_vla_flow.profile_compiler import StrictProfileCompiler
    from cad_vla_flow.profile_schema import ProfileSchema

    record, spec, _, item, _ = source
    targets, descriptor = encode_case(source, panel_parameters()[case_index])
    compiled, _, _ = compile_prediction(record, targets, {"spec": spec})
    reference = StrictProfileCompiler().compile_profile_specs(
        ProfileSchema.from_dict(descriptor["profile_schema_json"]).canonicalize_shared_vertices())
    assert len(compiled.profile_specs) == len(reference)
    assert [[len(loop["profile_curves"]) for loop in p["loops"]] for p in compiled.profile_specs] == [
        [len(loop["profile_curves"]) for loop in p["loops"]] for p in reference]
    changed_item, changed_meta = copy.deepcopy(item), copy.deepcopy(record["metadata"])
    changed_item["normalization_scale"] *= 2
    changed_meta["scale_mm"] *= 2
    rescaled = encode_sketch_targets(changed_item, changed_meta, descriptor, spec)
    active = targets["profile_active_mask"]
    assert torch.equal(active, rescaled["profile_active_mask"])
    assert torch.allclose(targets["profile_values"][active], rescaled["profile_values"][active] * 2)
    assert float(rescaled["distance_mm"]) == float(targets["distance_mm"])
    changed_record = {"metadata": changed_meta}
    compiled_rescaled, _, _ = compile_prediction(changed_record, rescaled, {"spec": spec})
    assert compiled_rescaled.profile_specs == compiled.profile_specs


def test_source_cache_compatibility_and_new_capacity_identity(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save({"schema": LEGACY_SCHEMA, "train": [{}], "val": [{}]}, path)
    assert load_cache(path)["schema"] == LEGACY_SCHEMA
    new_path = tmp_path / "new.pt"
    payload = {"schema": SCHEMA, "train": [{}], "val": [{}],
               "spec": {"capacity": CAPACITY, "capacity_schema": CAPACITY_SCHEMA}}
    torch.save(payload, new_path)
    assert load_cache(new_path)["schema"] == SCHEMA
    payload["spec"]["capacity"] = dict(CAPACITY, max_profiles=1)
    torch.save(payload, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="capacity"):
        load_cache(tmp_path / "bad.pt")


def test_analytic_hole_oracle_rejects_adding_instead_of_subtracting_hole(source):
    import math

    case = panel_parameters()[4]
    schema = schema_for_case(source[2], case)
    area = math.pi * (2.2 ** 2 - .8 ** 2)
    edit = area * case["signed_distance_mm"]
    inspection = {"shapes": {"target": {"volume_mm3": 60 + edit}},
                  "comparisons": {"target__current": {"symmetric_difference_mm3": edit}}}
    assert analytic_edit_check(schema, 3.0, 60.0, inspection)["pass"]
    wrongly_added_hole = 2 * math.pi * .8 ** 2 * 3
    inspection["shapes"]["target"]["volume_mm3"] += wrongly_added_hole
    inspection["comparisons"]["target__current"]["symmetric_difference_mm3"] += wrongly_added_hole
    with pytest.raises(ValueError, match="Independent analytic edit check failed"):
        analytic_edit_check(schema, 3.0, 60.0, inspection)


def test_legacy_cache_entry_exits_before_touching_data_or_gpu():
    import subprocess
    import sys

    entry = Path(__file__).resolve().parents[1] / "tools" / "build_cache.py"
    result = subprocess.run([sys.executable, str(entry)], text=True, capture_output=True)
    assert result.returncode != 0
    assert "legacy cache entry is disabled" in result.stderr
    assert "tools/build_sketch_cache.py" in result.stderr


@pytest.mark.parametrize("corruption", ["observation_gt", "label", "split_size"])
def test_gpu_preflight_rechecks_saved_inputs_and_labels(corruption):
    from types import SimpleNamespace
    from tools.build_sketch_cache import validate_prepared

    run = Path("/home/amax/LFM/cad_vla_flow_runs/cad_sketch_smoke_20260914_v1")
    prepared_path = run / "cache" / "preflight.pt"
    if not prepared_path.is_file() or not SOURCE_CACHE.is_file():
        pytest.skip("completed bounded CPU preflight unavailable")
    prepared = torch.load(prepared_path, map_location="cpu", weights_only=False)
    source_cache = load_cache(SOURCE_CACHE)
    args = SimpleNamespace(source_index=27, panel_dir=run / "panel")
    if corruption == "observation_gt":
        prepared["observations"]["train"][0]["profile_gt"] = torch.ones(1)
        expected = "input-only contract"
    elif corruption == "label":
        prepared["train"][0]["targets"]["distance_mm"] += 1
        expected = "does not encode"
    else:
        prepared["val"].pop()
        expected = "exactly train8/val4"
    with pytest.raises(ValueError, match=expected):
        validate_prepared(prepared, source_cache, source_cache["train"][27], args)
