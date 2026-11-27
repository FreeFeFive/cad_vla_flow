import json

import pytest

from minimal_cad.io import atomic_json
from minimal_cad.multiview_pipeline import combine_cache_indexes, verify_sampling_and_rollouts
from minimal_cad.sharded_cache import INDEX_SCHEMA


def index(tmp_path, name, *, spec=None):
    root = tmp_path / name
    root.mkdir()
    shard = root / "part.pt"
    shard.write_bytes(b"fake-shard")
    value = {"schema": INDEX_SCHEMA, "status": "COMPLETE", "spec": spec or {"x": 1},
             "splits": {split: {"shards": [{"path": "part.pt", "rows": 2,
                        "size_bytes": 10, "sha256": "not-loaded-here"}]}
                        for split in ("train", "val")}}
    path = root / "index.json"
    atomic_json(path, value)
    return path


def test_append_only_merge_uses_absolute_references_and_current_validation(tmp_path):
    base, new = index(tmp_path, "base"), index(tmp_path, "new")
    output = tmp_path / "aggregate.json"
    value = combine_cache_indexes([base, new], output, iteration=1, validation_paths=[new])
    assert value["splits"]["train"]["count"] == 4
    assert value["splits"]["val"]["count"] == 2
    assert value["splits"]["val"]["shards"][0]["path"] == str((new.parent / "part.pt").resolve())
    assert json.loads(output.read_text())["status"] == "COMPLETE"
    with pytest.raises(FileExistsError):
        combine_cache_indexes([base, new], output)


def test_merge_rejects_duplicate_or_different_spec(tmp_path):
    base, new = index(tmp_path, "base"), index(tmp_path, "new", spec={"x": 2})
    with pytest.raises(ValueError, match="distinct"):
        combine_cache_indexes([base, base], tmp_path / "bad.json")
    with pytest.raises(ValueError, match="specifications"):
        combine_cache_indexes([base, new], tmp_path / "bad.json")


def sampling_run(tmp_path):
    for gpu in (0, 1):
        receipts, trajectories, steps = [], [], []
        for view in range(5):
            if view % 2 != gpu:
                continue
            receipt = {"current_indices_sha256": f"current-{view}",
                       "goal_indices_sha256": f"goal-{view}"}
            receipts.append({"transition_id": "transition", "trajectory_id": "trajectory",
                             "view_id": view, "sampling": receipt})
            trajectories.append({"trajectory_id": "trajectory", "view_id": view})
            steps.append({"trajectory_id": "trajectory", "view_id": view,
                          "inference_completed": True, "sampling_receipt": receipt,
                          "solid_valid": True, "strict_success": False})
        atomic_json(tmp_path / f"fiveview_cache_gpu{gpu}/sampling_receipts.json", {"rows": receipts})
        atomic_json(tmp_path / f"round01_collect_gpu{gpu}/summary.json", {
            "status": "COMPLETE", "trajectories": trajectories, "steps": steps})


def test_sampling_verification_separates_CAD_failure_from_sampling_failure(tmp_path):
    sampling_run(tmp_path)
    report = verify_sampling_and_rollouts(tmp_path, through_round=1)
    assert report["canonical_observations"] == 5
    assert report["rounds"][0]["strict"] == 0
    assert report["rounds"][0]["inference_completed"] == 5
    path = tmp_path / "round01_collect_gpu0/summary.json"
    value = json.loads(path.read_text())
    value["steps"][0]["inference_completed"] = False
    atomic_json(path, value)
    with pytest.raises(ValueError, match="observation/inference failed"):
        verify_sampling_and_rollouts(tmp_path, through_round=1)
    report = verify_sampling_and_rollouts(tmp_path, through_round=1, require_all_inference=False)
    assert report["rounds"][0]["unavailable_observations"] == 1


def test_sampling_verification_rejects_goal_drift_or_duplicate_view(tmp_path):
    sampling_run(tmp_path)
    path = tmp_path / "round01_collect_gpu0/summary.json"
    value = json.loads(path.read_text())
    value["steps"][0]["sampling_receipt"]["goal_indices_sha256"] = "changed"
    atomic_json(path, value)
    with pytest.raises(ValueError, match="goal sampling changed"):
        verify_sampling_and_rollouts(tmp_path, through_round=1)
