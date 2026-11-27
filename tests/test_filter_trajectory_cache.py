import pytest

from tools.filter_trajectory_cache import row_trajectory_id, select_rows


def _base(sample_id, trajectory_id):
    return {"metadata": {"source_sample_id": sample_id, "trajectory_id": trajectory_id}}


def _dagger(sample_id, trajectory_id, position):
    return {"metadata": {"sample_id": sample_id, "dagger": {
        "oracle_audit": {"trajectory_id": trajectory_id, "position": position},
    }}}


def _selection():
    return {"status": "COMPLETE", "trajectories": [
        {"trajectory_id": "two", "length": 2,
         "rows": [{"sample_id": "a"}, {"sample_id": "b"}]},
        {"trajectory_id": "three", "length": 3,
         "rows": [{"sample_id": "c"}, {"sample_id": "d"}, {"sample_id": "e"}]},
    ]}


def test_select_rows_keeps_only_requested_trajectories_and_dagger_states():
    source = {"train": [
        _base("a", "two"), _base("b", "two"),
        _base("c", "three"), _base("d", "three"), _base("e", "three"),
        _dagger("policy", "three", 2),
    ]}

    rows, report = select_rows(source, _selection(), 3)

    assert [row_trajectory_id(row) for row in rows] == ["three"] * 4
    assert report == {
        "trajectory_length": 3,
        "trajectory_count": 1,
        "base_transition_count": 3,
        "dagger_state_count": 1,
        "dagger_state_count_by_step": {"3": 1},
        "train_count": 4,
        "val_count": 4,
        "validation_scope": "same_selected_rows_memorization_not_generalization",
    }


def test_select_rows_rejects_missing_base_transition():
    source = {"train": [_base("c", "three"), _base("d", "three")]}

    with pytest.raises(ValueError, match="do not exactly match"):
        select_rows(source, _selection(), 3)


def test_select_rows_can_cap_complete_trajectories_for_smoke():
    selection = _selection()
    selection["trajectories"].append({
        "trajectory_id": "three_b", "length": 3,
        "rows": [{"sample_id": "f"}, {"sample_id": "g"}, {"sample_id": "h"}],
    })
    source = {"train": [
        _base("c", "three"), _base("d", "three"), _base("e", "three"),
        _base("f", "three_b"), _base("g", "three_b"), _base("h", "three_b"),
    ]}

    rows, report = select_rows(source, selection, 3, max_trajectories=1)

    assert len(rows) == 3
    assert report["trajectory_count"] == 1
