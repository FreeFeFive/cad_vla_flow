import copy
from collections import Counter

import pytest

from minimal_cad.threeway import practical_success, select_panel, summarize


def _metrics(*, frame=True, topology=True, profile=0.4, distance=0.8):
    return {
        "discrete": {"operation": True, "pointer": True, "extent": True,
                     "direction": True, "topology": topology},
        "physical": {"profile_final_max_error_mm": profile,
                     "distance_final_error_mm": distance},
        "tolerance": {"same_support_frame": frame},
    }


def _pair(trajectory, *, first_strict=True, second="strict"):
    first = {"trajectory_id": trajectory, "position": 0, "solid_valid": True,
             "strict_success": first_strict, "row": 10, "prediction": ["large"]}
    last = {"trajectory_id": trajectory, "position": 1, "row": 11,
            "strict_success": second == "strict", "metrics": _metrics(),
            "solid_valid": second in ("strict", "qualityfail"),
            "metric_target_available": second != "unmapped"}
    if second == "unmapped":
        last["metrics"] = None
    return [first, last]


def _summary():
    rows = []
    for first_strict in (True, False):
        for kind in ("strict", "qualityfail", "execfail", "unmapped"):
            for number in range(8):
                rows.extend(_pair(f"t_{first_strict}_{kind}_{number}",
                                  first_strict=first_strict, second=kind))
    for trajectory, first_strict, second in (
        ("train_00001", True, "execfail"), ("train_00006", True, "strict"),
        ("train_00000", False, "qualityfail"), ("train_00077", True, "unmapped"),
    ):
        rows.extend(_pair(trajectory, first_strict=first_strict, second=second))
    return {"steps": rows}


@pytest.mark.parametrize("limit", (0, 33, -1, 1.5, True, None))
def test_panel_rejects_invalid_limit(limit):
    with pytest.raises(ValueError, match="1 to 32"):
        select_panel(_summary(), limit)


def test_panel_anchors_then_balances_and_preserves_failures():
    summary = _summary()
    original = copy.deepcopy(summary)
    panel = select_panel(summary, 32)

    assert [row["trajectory_id"] for row in panel[:4]] == [
        "train_00001", "train_00006", "train_00000", "train_00077",
    ]
    assert len({row["trajectory_id"] for row in panel}) == 32
    assert set(Counter(row["stratum"] for row in panel).values()) == {4}
    assert panel[0]["second"]["solid_valid"] is False
    assert panel[3]["second"]["metrics"] is None
    assert "prediction" not in panel[0]["first"]
    assert summary == original
    panel[0]["second"]["metrics"]["discrete"]["operation"] = False
    assert summary == original


def test_panel_is_deterministic_under_reordered_json_and_respects_small_limits():
    summary = _summary()
    reversed_summary = {"steps": list(reversed(summary["steps"]))}
    assert select_panel(summary, 32) == select_panel(reversed_summary, 32)
    assert select_panel(summary, 1)[0]["trajectory_id"] == "train_00001"
    assert len(select_panel(summary, 4)) == 4


def test_panel_fills_after_exhausted_strata_and_skips_missing_c():
    rows = _pair("no_c")
    rows[0]["solid_valid"] = False
    for number in range(40):
        rows.extend(_pair(f"valid_{number}"))
    rows.append({"trajectory_id": "missing_second", "position": 0, "solid_valid": True})
    panel = select_panel({"steps": rows}, 32)
    assert len(panel) == 32
    assert all(row["trajectory_id"].startswith("valid_") for row in panel)
    assert select_panel({"steps": _pair("single")}, 32)[0]["trajectory_id"] == "single"
    assert select_panel({"steps": []}, 32) == []


def _successful_record(**updates):
    result = {
        "arm": "C", "trajectory_id": "case", "executed": True, "solid_valid": True,
        "strict_success": False, "operation_correct": True, "metrics": _metrics(),
        "cad": {"quality": {"checks": {
            "executed": True, "solid_valid": True, "point_chamfer_norm": True,
            "body_count_match": True, "kernel_metric_available": False,
            "kernel_symmetric_difference_rel_change": False,
        }}},
    }
    result.update(updates)
    return result


def test_practical_keeps_non_kernel_checks_and_requires_execution_and_evidence():
    record = _successful_record()
    assert practical_success(record)
    assert not practical_success(_successful_record(executed=False))
    assert not practical_success(_successful_record(solid_valid=False))
    record["cad"]["quality"]["checks"]["body_count_match"] = False
    assert not practical_success(record)
    assert not practical_success(_successful_record(cad={"quality": {"checks": {}}}))
    assert not practical_success(_successful_record(cad={"quality": {"checks": {
        "kernel_metric_available": False,
    }}}))
    assert not practical_success(_successful_record(cad={"quality": {"checks": {
        "point_chamfer_norm": None,
    }}}))


def test_summary_keeps_unmapped_strict_success_and_all_attempted_denominators():
    rows = [
        _successful_record(),
        _successful_record(trajectory_id="unmapped", metrics=None, strict_success=True),
        {"arm": "C", "trajectory_id": "failed", "metrics": None,
         "operation_correct": False, "executed": False, "solid_valid": False,
         "strict_success": False, "error": "compile_failed"},
        {"arm": "C", "trajectory_id": "unknown", "metrics": {"discrete": {"pointer": None}}},
    ]
    result = summarize(rows)["by_arm"]
    stats = result["C"]

    assert stats["attempted"] == 4
    assert stats["metrics_comparable"] == 2
    assert stats["metrics_unavailable"] == 2
    assert stats["executed"] == stats["solid_valid"] == 2
    assert stats["strict"] == 1
    assert stats["strict_rate"] == 0.25
    assert stats["practical"] == 2
    assert stats["discrete"]["operation"] == {
        "correct": 2, "denominator": 3, "accuracy": 2 / 3,
        "attempted": 4, "accuracy_over_attempted": 0.5,
    }
    assert stats["discrete"]["pointer"]["denominator"] == 1
    assert stats["discrete"]["pointer"]["accuracy_over_attempted"] == 0.25
    assert len(stats["incomparable"]) == 2
    assert stats["errors"] == [{"trajectory_id": "failed", "error": "compile_failed"}]
    assert result["A"]["attempted"] == 0
    assert result["A"]["discrete"]["pointer"]["accuracy"] is None


def test_parameters_require_matching_frame_and_structure_and_use_max_error():
    rows = [
        _successful_record(),
        _successful_record(metrics=_metrics(frame=False, profile=0, distance=0)),
        _successful_record(metrics=_metrics(topology=False, profile=0, distance=0)),
        _successful_record(metrics=_metrics(profile=float("nan"), distance=None)),
        _successful_record(metrics=None),
    ]
    stats = summarize(rows)["by_arm"]["C"]
    assert stats["same_support_frame"] == {"true": 3, "false": 1, "unavailable": 1}
    half = stats["parameters"]["0.5"]
    assert half["profile"]["denominator"] == 1
    assert half["profile"]["correct"] == 1
    assert half["profile"]["accuracy_over_attempted"] == 0.2
    assert half["distance"]["denominator"] == 2
    assert half["distance"]["correct"] == 1
    assert half["joint"]["denominator"] == 1
    assert half["joint"]["correct"] == 0
    for threshold in ("1.0", "2.0", "3.0"):
        assert stats["parameters"][threshold]["joint"]["correct"] == 1
        assert stats["parameters"][threshold]["joint"]["accuracy_over_attempted"] == 0.2


def test_task_metrics_alias_and_missing_booleans_are_not_true():
    metrics = _metrics()
    metrics["tolerance"]["action_parameters_within_tolerance"] = False
    result = summarize([{
        "arm": "A", "trajectory_id": "alias", "task_metrics": metrics,
        "operation_correct": None,
    }])["by_arm"]["A"]
    assert result["metrics_comparable"] == 1
    assert result["discrete"]["operation"]["correct"] == 1
    assert result["strict"] == result["practical"] == 0
    assert result["discrete"]["curve_type"]["denominator"] == 0
    assert result["tolerance"]["action_parameters_within_tolerance"]["correct"] == 0
    assert result["tolerance"]["action_parameters_within_tolerance"]["denominator"] == 1
    with pytest.raises(ValueError, match="arm A, B, or C"):
        summarize([{"arm": "D"}])


def test_cli_support_diagnostic_compares_planes_independent_of_pointer_and_orientation():
    pytest.importorskip("torch")
    from tools.run_threeway_observation_audit import support_diagnostic

    truth = {"profile_schema_json": {"profiles": [{"plane": {
        "origin": [0, 0, 3], "normal": [0, 0, 1],
    }}]}}
    metadata = {"candidate_planes": [None, {
        "origin": [27, -15, 3], "normal": [0, 0, -2],
    }]}
    original = copy.deepcopy(metadata)

    diagnostic = support_diagnostic(metadata, 1, truth)

    assert diagnostic["available"] is True
    assert diagnostic["same_infinite_plane_0_001mm"] is True
    assert diagnostic["normal_same_orientation"] is False
    assert diagnostic["plane_offset_mm"] == 0
    assert metadata == original
    metadata["candidate_planes"][1]["origin"][2] = 3.01
    assert support_diagnostic(metadata, 1, truth)["same_infinite_plane_0_001mm"] is False
    assert support_diagnostic(metadata, 0, truth)["available"] is False
    assert support_diagnostic(metadata, 2, truth)["available"] is False


def test_cli_feature_differences_preserves_shapes_boolean_changes_and_input_values():
    torch = pytest.importorskip("torch")
    from tools.run_threeway_observation_audit import differences

    left = {"float": torch.tensor([0.0, 2.0]), "mask": torch.tensor([True, False]),
            "shape": torch.zeros(2), "only_a": torch.ones(1)}
    right = {"float": torch.tensor([0.0, 3.0]), "mask": torch.tensor([False, False]),
             "shape": torch.zeros(3)}
    before = {name: value.clone() for name, value in left.items()}

    result = differences(left, right)

    assert result["float"]["equal"] is False
    assert result["float"]["max_abs"] == 1
    assert result["float"]["relative_l2"] == 0.5
    assert result["mask"]["changed"] == 1
    assert result["shape"] == {"shape_a": [2], "shape_b": [3], "equal": False}
    assert result["only_a"]["both_present"] is False
    assert all(torch.equal(left[name], value) for name, value in before.items())
