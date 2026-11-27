import json

import pytest
import torch

from minimal_cad.dagger import (SHARDED_CACHE_SCHEMA, DaggerShardWriter,
                                aggregate_cache, dagger_case_rejection,
                                discover_rollout_cases,
                                exact_pointer_frame_target, oracle_admitted,
                                pointercad_asset)
from minimal_cad.data import SCHEMA
from minimal_cad.sharded_cache import load_sharded_cache


def test_dagger_accepts_only_labeled_executed_noninitial_state():
    record = {
        "position": 1,
        "observation_source": "previous_autonomous_FreeCAD_STEP",
        "inference_completed": True,
        "metric_target_available": True,
        "gt": {"operation": 2},
        "split": "train",
    }
    assert dagger_case_rejection(record) is None
    assert dagger_case_rejection({**record, "position": 0}) == "initial_GT_state"
    assert dagger_case_rejection({**record, "gt": None}) == "support_remap_unavailable"


def test_dagger_accepts_strict_teacher_recovery_rollin_state():
    record = {
        "position": 2,
        "observation_source": "previous_teacher_recovery_FreeCAD_STEP",
        "inference_completed": True,
        "metric_target_available": True,
        "gt": {"operation": 3},
        "split": "train",
    }

    assert dagger_case_rejection(record) is None


def test_discover_rollout_cases_uses_summary_paths_for_native_names(tmp_path):
    step_dir = tmp_path / "train_00000" / "step_01_train_0001"
    step_dir.mkdir(parents=True)
    case_path = step_dir / "case.json"
    record = {
        "trajectory_number": 0, "position": 1, "row": 1, "split": "train",
        "observation_source": "previous_autonomous_FreeCAD_STEP",
        "inference_completed": True, "metric_target_available": True, "gt": {"x": 1},
    }
    case_path.write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "summary.json").write_text(json.dumps({
        "status": "COMPLETE", "steps": [{"case_path": str(case_path)}],
    }), encoding="utf-8")

    result = discover_rollout_cases(tmp_path)

    assert result == [(case_path, record)]


def test_oracle_admission_is_explicit():
    strict = {"success": True, "execution": {"executed": True, "solid_valid": True}}
    weak = {"success": False, "execution": {"executed": True, "solid_valid": True}}
    assert oracle_admitted(strict, "strict")
    assert not oracle_admitted(weak, "strict")
    assert oracle_admitted(weak, "executable")
    assert oracle_admitted({}, "remap-only")
    with pytest.raises(ValueError, match="unknown oracle"):
        oracle_admitted({}, "invalid")


def test_exact_pointer_frame_rejects_other_coplanar_origins():
    target = {"pointer": torch.tensor(3),
              "pointer_positive_mask": torch.tensor([False, False, False, True, True])}

    exact = exact_pointer_frame_target(target, 3)

    assert exact["pointer_positive_mask"].tolist() == [False, False, False, True, False]
    assert target["pointer_positive_mask"].tolist() == [False, False, False, True, True]
    with pytest.raises(ValueError, match="inconsistent"):
        exact_pointer_frame_target(target, 4)


def test_pointercad_asset_is_bound_to_rollout_directory(tmp_path):
    (tmp_path / "pointercad" / "assets").mkdir(parents=True)
    asset = tmp_path / "pointercad" / "assets" / "row.npz"
    asset.write_bytes(b"asset")
    (tmp_path / "pointercad_row.jsonl").write_text(
        json.dumps({"sample_id": "row"}) + "\n", encoding="utf-8")
    (tmp_path / "pointercad" / "pointercad_brep_index.json").write_text(json.dumps({
        "entries": {"row": {"path": "assets/row.npz"}},
    }), encoding="utf-8")

    assert pointercad_asset(tmp_path) == ("row", asset.resolve())


def _row(sample):
    return {
        "features": {"memory": torch.zeros(2, 3), "scale": torch.tensor(1.0)},
        "targets": {"operation": torch.tensor(2), "distance_mm": torch.tensor(3.0)},
        "metadata": {"sample_id": sample},
    }


def test_aggregate_cache_keeps_demonstrations_and_focuses_val_on_policy_states(tmp_path):
    source = {"schema": SCHEMA, "spec": {}, "initialization": {},
              "train": [_row("base")], "val": [_row("old_val")]}
    dagger = _row("dagger")

    result = aggregate_cache(source, [dagger], iteration=1,
                             rollout_dir=tmp_path, oracle_policy="strict")

    assert [row["metadata"]["sample_id"] for row in result["train"]] == ["base", "dagger"]
    assert [row["metadata"]["sample_id"] for row in result["val"]] == ["dagger"]
    assert result["dagger_provenance"]["optimization"].startswith("supervised")


def test_aggregate_cache_normalizes_sharded_source_schema(tmp_path):
    source = {"schema": SHARDED_CACHE_SCHEMA, "train": [_row("base")],
              "val": [_row("val")]}

    result = aggregate_cache(source, [_row("dagger")], iteration=1,
                             rollout_dir=tmp_path, oracle_policy="strict")

    assert result["schema"] == SCHEMA


def test_aggregate_cache_rejects_tensor_contract_drift(tmp_path):
    source = {"schema": SCHEMA, "spec": {}, "train": [_row("base")], "val": [_row("val")]}
    dagger = _row("dagger")
    dagger["features"]["memory"] = torch.zeros(3, 3)

    with pytest.raises(ValueError, match="tensor contract"):
        aggregate_cache(source, [dagger], iteration=1,
                        rollout_dir=tmp_path, oracle_policy="strict")


def test_new_row_shards_exclude_canonical_history_and_can_be_loaded(tmp_path):
    source = {"schema": SCHEMA, "spec": {}, "initialization": {},
              "train": [_row("canonical")], "val": [_row("canonical-val")]}
    writer = DaggerShardWriter(source, tmp_path, shard_size=2)
    for index in range(5):
        writer.append(_row(f"new-{index}"))
    index_path = writer.finish({"iteration": 2, "new_rows_only": True})
    result = load_sharded_cache(index_path)
    assert len(result["train"]) == len(result["val"]) == 5
    assert [row["metadata"]["sample_id"] for row in result["train"]] == [
        f"new-{index}" for index in range(5)]
    manifest = json.loads(index_path.read_text())
    assert [value["rows"] for value in manifest["splits"]["train"]["shards"]] == [2, 2, 1]
    assert manifest["dagger_provenance"]["new_rows_only"] is True


def test_empty_new_row_writer_cannot_publish_invalid_manifest(tmp_path):
    source = {"schema": SCHEMA, "train": [_row("base")], "val": [_row("val")]}
    writer = DaggerShardWriter(source, tmp_path, shard_size=2)
    with pytest.raises(ValueError, match="empty"):
        writer.finish({})
    assert not (tmp_path / "cache_index.json").exists()


def test_new_row_shards_reject_duplicate_sampling_id(tmp_path):
    source = {"schema": SCHEMA, "train": [_row("base")], "val": [_row("val")]}
    writer = DaggerShardWriter(source, tmp_path, shard_size=2)
    writer.append(_row("new"))
    with pytest.raises(ValueError, match="duplicate DAgger"):
        writer.append(_row("new"))


def test_discovery_preserves_five_distinct_views_and_stable_order(tmp_path):
    steps = []
    for view in reversed(range(5)):
        directory = tmp_path / "train_00000" / f"view_{view:02d}" / "step_01_train_0001"
        directory.mkdir(parents=True)
        path = directory / "case.json"
        path.write_text(json.dumps({
            "trajectory_number": 0, "trajectory_id": "train_00000", "view_id": view,
            "position": 1, "row": 1, "split": "train",
            "observation_source": "previous_autonomous_FreeCAD_STEP",
            "inference_completed": True, "metric_target_available": True, "gt": {"x": 1},
        }))
        steps.append({"case_path": str(path)})
    (tmp_path / "summary.json").write_text(json.dumps({"status": "COMPLETE", "steps": steps}))
    result = discover_rollout_cases(tmp_path)
    assert [case["view_id"] for _, case in result] == list(range(5))
