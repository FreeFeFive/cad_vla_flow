import pytest

from tools.build_oracle_strict_dataset import (
    filtered_cache_rows,
    selected_trajectories,
    strict_trajectory_ids,
)


def _record(trajectory_id, position, success):
    return {
        "trajectory_id": trajectory_id,
        "position": position,
        "strict_success": success,
    }


def _trajectory(trajectory_id, samples):
    return {
        "trajectory_id": trajectory_id,
        "length": len(samples),
        "rows": [
            {"position": position, "sample_id": sample_id}
            for position, sample_id in enumerate(samples)
        ],
    }


def test_strict_trajectory_ids_requires_every_step():
    summary = {"records": [
        _record("good", 0, True), _record("good", 1, True), _record("good", 2, True),
        _record("bad", 0, True), _record("bad", 1, False), _record("bad", 2, True),
    ]}

    assert strict_trajectory_ids(summary, 3) == ["good"]


def test_strict_trajectory_ids_rejects_incomplete_oracle_group():
    summary = {"records": [_record("short", 0, True), _record("short", 1, True)]}

    with pytest.raises(ValueError, match="Oracle positions"):
        strict_trajectory_ids(summary, 3)


def test_strict_trajectory_ids_accepts_mixed_complete_lengths():
    summary = {"records": [
        _record("two", 0, True), _record("two", 1, True),
        _record("three", 0, True), _record("three", 1, True),
        _record("three", 2, True),
    ]}

    assert strict_trajectory_ids(summary, 0) == ["three", "two"]


def test_selection_and_cache_rows_preserve_trajectory_order():
    selection = {"trajectories": [
        _trajectory("first", ["a", "b", "c"]),
        _trajectory("second", ["d", "e", "f"]),
    ]}
    trajectories = selected_trajectories(selection, ["second", "first"], 3)
    cache = {"train": [
        {"value": sample_id, "metadata": {
            "trajectory_id": trajectory_id,
            "trajectory_position": position,
            "source_sample_id": sample_id,
        }}
        for trajectory_id, samples in (("first", ["a", "b", "c"]),
                                       ("second", ["d", "e", "f"]))
        for position, sample_id in enumerate(samples)
    ]}

    rows = filtered_cache_rows(cache, trajectories)

    assert [row["value"] for row in rows] == ["d", "e", "f", "a", "b", "c"]
