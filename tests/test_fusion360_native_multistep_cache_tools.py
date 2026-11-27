from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from minimal_cad.sharded_cache import SHARD_SCHEMA
from tools.audit_fusion360_native_multistep_tensorization import (
    QUARANTINE_SCHEMA,
    quarantine_record,
)
from tools.cache_fusion360_native_multistep_sharded import (
    contract_view,
    load_reusable_features,
    source_id,
    write_shard,
)
from tools.materialize_fusion360_rollout_templates import observation_template
from tools.align_multistep_cache_contract import aligned_row, geometry_contract


def spec() -> dict:
    return {
        "capacity": {"max_profiles": 2},
        "capacity_schema": "capacity.v1",
        "model_config": {"architecture_version": 3},
        "profile_contract": {"bins": 64},
        "distance_contract": {"bins": 64},
        "language_contract": {
            "schema": "cad_autonomous.language_condition.fixed_scale.v1"
        },
    }


def row(sample_id: str) -> dict:
    return {
        "features": {"memory": torch.tensor([1.0])},
        "targets": {"operation": torch.tensor(1)},
        "metadata": {"sample_id": sample_id, "source_sample_id": sample_id},
    }


def test_quarantine_record_preserves_source_row_and_error():
    source = {"sample_id": "sample", "design_id": "design", "step_index": 2}
    result = quarantine_record(7, source, ValueError("bad pointer"))
    assert result["schema"] == QUARANTINE_SCHEMA
    assert result["index"] == 7
    assert result["error_type"] == "ValueError"
    assert result["source_row"] == source


def test_source_id_prefers_unsuffixed_source_identity():
    assert source_id({
        "metadata": {"sample_id": "sample::probe", "source_sample_id": "source::copy"}
    }) == "source"


def test_contract_view_rejects_reuse_cache_with_different_model(tmp_path: Path):
    expected = spec()
    different = spec()
    different["model_config"] = {"architecture_version": 2}
    path = tmp_path / "cache.pt"
    torch.save({"spec": different, "train": [row("a")], "val": [row("b")]}, path)
    with pytest.raises(ValueError, match="contract differs"):
        load_reusable_features([path], expected)


def test_reusable_features_are_indexed_by_source_sample(tmp_path: Path):
    path = tmp_path / "cache.pt"
    torch.save({"spec": spec(), "train": [row("a")], "val": [row("b")]}, path)
    reusable = load_reusable_features([path], spec())
    assert set(reusable) == {"a", "b"}
    assert torch.equal(reusable["a"]["memory"], torch.tensor([1.0]))


def test_write_shard_emits_hash_bound_descriptor(tmp_path: Path):
    descriptor = write_shard(tmp_path, "train", 0, [row("a"), row("b")])
    path = tmp_path / descriptor["path"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["schema"] == SHARD_SCHEMA
    assert payload["split"] == "train"
    assert descriptor["rows"] == 2
    assert descriptor["first_sample_id"] == "a"
    assert descriptor["last_sample_id"] == "b"
    assert json.loads(json.dumps(descriptor))["size_bytes"] == path.stat().st_size


def test_contract_view_ignores_non_model_provenance():
    left = spec() | {"experiment_scope": "left"}
    right = spec() | {"experiment_scope": "right"}
    assert contract_view(left) == contract_view(right)


def test_rollout_template_keeps_observation_and_execution_contract_tensors():
    names = {
        "current_points", "current_normals", "goal_points", "goal_normals",
        "point_mask", "entity_features", "entity_mask", "pointer_mask",
        "pointercad_face_grids", "pointercad_face_mask", "pointercad_edge_grids",
        "pointercad_edge_faces", "pointercad_edge_mask",
        "pointercad_edge_reverse_index", "operation_executable_mask",
        "extent_executable_mask", "extent_direction_compatibility",
        "extent_distance_valid", "normalization_center", "normalization_scale",
    }
    item = {name: torch.tensor([1.0]) for name in names}

    result = observation_template(item)

    assert set(result) == names | {"schema"}
    assert result["schema"] == "minimal_cad.rollout_template_observation.v1"
    assert result["current_points"].data_ptr() != item["current_points"].data_ptr()


def test_geometry_contract_ignores_language_but_not_model_geometry():
    left = spec()
    right = spec()
    left["model_config"].update(language_vocab_size=18, use_language=True)
    right["model_config"].update(language_vocab_size=31, use_language=True)
    assert geometry_contract(left) == geometry_contract(right)
    right["model_config"]["hidden_dim"] = 256
    assert geometry_contract(left) != geometry_contract(right)


def test_aligned_row_reencodes_language_and_restores_step_index():
    value = row("sample")
    curve_count = torch.zeros(2, 3, dtype=torch.long)
    curve_count[0, 0] = 1
    curve_type = torch.zeros(2, 3, 16, dtype=torch.long)
    curve_type[0, 0, 0] = 1
    value["targets"].update({
        "profile_count": torch.tensor(1),
        "loop_count": torch.tensor([1, 0]),
        "curve_count": curve_count,
        "curve_type": curve_type,
    })
    # fixed_text_for_row needs only the topology tensors above and metadata.
    value["metadata"].update({"source_row": {"step_index": 7}})
    language = {
        "vocab": ["<pad>", "<unk>"], "max_tokens": 4,
        "schema": "cad_autonomous.language_condition.fixed_scale.v1",
    }

    result = aligned_row(value, language)

    assert result["features"]["language_token_ids"].shape == (4,)
    assert result["metadata"]["canonical_step_index"] == 7
