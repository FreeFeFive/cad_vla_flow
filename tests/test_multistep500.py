import pytest

from tools.prepare_multistep500 import (
    choose_chunks,
    choose_fixed_chunks,
    continuous_runs,
    partition_run,
    source_matches,
)


def row(sample, step, current, next_step, *, design="part", source="source"):
    return {
        "source_dataset": source,
        "design_id": design,
        "sample_id": sample,
        "step_index": step,
        "current": {"step_path": current},
        "original_next": {"step_path": next_step},
        "goal": {"step_path": "goal.step"},
        "macro_action": {"operation": "JoinFeatureOperation"},
        "profile_target_statistics": {"curve_types": {"Line3D": 4}},
        "surrogate_supervision": {"execution": {"metrics": {
            "kernel_target_change_volume": 1.0,
        }}},
    }


def test_continuous_runs_require_state_identity_not_only_step_numbers():
    rows = [
        row("a", 0, "s0", "s1"),
        row("b", 1, "s1", "s2"),
        row("c", 2, "wrong", "s3"),
    ]
    assert [[value["sample_id"] for value in run] for run in continuous_runs(rows)] == [["a", "b"]]


def test_material_change_filter_breaks_a_continuous_run():
    rows = [
        row("a", 0, "s0", "s1"),
        row("b", 1, "s1", "s2"),
        row("c", 2, "s2", "s3"),
        row("d", 3, "s3", "s4"),
        row("e", 4, "s4", "s5"),
    ]
    rows[2]["surrogate_supervision"]["execution"]["metrics"][
        "kernel_target_change_volume"
    ] = 0.0

    runs = continuous_runs(rows, minimum=2, min_material_change_mm3=1.0)

    assert [[value["sample_id"] for value in run] for run in runs] == [
        ["a", "b"], ["d", "e"],
    ]


@pytest.mark.parametrize("length,expected", [
    (2, [2]), (3, [3]), (4, [2, 2]), (5, [3, 2]), (6, [3, 3]), (7, [3, 2, 2]),
])
def test_partition_run_never_emits_a_single_step(length, expected):
    rows = [row(str(index), index, f"s{index}", f"s{index + 1}") for index in range(length)]
    assert [len(chunk) for chunk in partition_run(rows)] == expected


def test_partition_run_fixed_three_discards_incomplete_tail():
    rows = [row(str(index), index, f"s{index}", f"s{index + 1}") for index in range(7)]

    chunks = partition_run(rows, exact_steps=3)

    assert [[item["sample_id"] for item in chunk] for chunk in chunks] == [
        ["0", "1", "2"], ["3", "4", "5"],
    ]


def test_choose_chunks_hits_exact_transition_budget():
    chunks = [
        [row("a", 0, "a0", "a1"), row("b", 1, "a1", "a2")],
        [row("c", 0, "c0", "c1"), row("d", 1, "c1", "c2")],
        [row("e", 0, "e0", "e1"), row("f", 1, "e1", "e2"),
         row("g", 2, "e2", "e3")],
    ]
    selected = choose_chunks(chunks, 4, {"a", "b", "c", "d"})
    assert sum(map(len, selected)) == 4


def test_choose_chunks_rejects_unrepresentable_budget():
    chunks = [[row("a", 0, "a0", "a1"), row("b", 1, "a1", "a2")]]
    with pytest.raises(ValueError, match="cannot compose"):
        choose_chunks(chunks, 3, set())


def test_choose_fixed_chunks_requires_explicit_capacity_fallback():
    chunks = [[row(str(index), index, f"s{index}", f"s{index + 1}")
               for index in range(3)]]
    with pytest.raises(ValueError, match="only 3 are available"):
        choose_fixed_chunks(chunks, 6, set(), trajectory_length=3)

    selected = choose_fixed_chunks(
        chunks, 6, set(), trajectory_length=3, use_all_available=True,
    )

    assert len(selected) == 1
    assert len(selected[0]) == 3


def test_source_matches_isolates_fusion360_rows():
    fusion = row("fusion", 0, "a", "b", source="fusion360_gallery")
    zero = row("zero", 0, "a", "b", source="zero_to_cad")

    assert source_matches(fusion, "fusion360_gallery")
    assert not source_matches(zero, "fusion360_gallery")
    assert source_matches(fusion, None)
    assert source_matches(zero, None)
