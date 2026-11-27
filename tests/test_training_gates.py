"""Prevent oracle averages from certifying inaccurate autonomous geometry."""
from copy import deepcopy

from tools.train import flow_gate, select_train_validation_rows, stage_gates_passed


def accurate_metrics():
    physical = {
        "profile_coarse_mae_mm": 0.25, "profile_final_mae_mm": 0.01,
        "distance_coarse_mae_mm": 0.2, "distance_final_mae_mm": 0.005,
        "profile_final_max_error_mm": 0.03, "distance_final_max_error_mm": 0.02,
    }
    return {"free": {"complete_discrete_exact": 1.0},
            "free_geometry": physical, "gt_code_flow_diagnostic": deepcopy(physical)}


def test_oracle_flow_accuracy_cannot_certify_wrong_free_conditioning():
    metrics = accurate_metrics()
    assert flow_gate(metrics)
    metrics["free_geometry"]["profile_final_mae_mm"] = 0.15
    assert not flow_gate(metrics)


def test_rare_large_coordinate_error_cannot_hide_in_average():
    metrics = accurate_metrics()
    metrics["free_geometry"]["profile_final_max_error_mm"] = 0.3
    assert not flow_gate(metrics)


def test_geometry_accuracy_cannot_certify_wrong_discrete_structure():
    metrics = accurate_metrics()
    metrics["free"]["complete_discrete_exact"] = 0.875
    assert not flow_gate(metrics)


def _stable_stages():
    return {stage: {"status": "COMPLETE", "steps": 5, "quality_gate": True,
                    "consecutive_gate_passes": 2, "stable_quality_gate": True}
            for stage in ("discrete", "flow")}


def test_missing_or_untrained_stage_cannot_declare_two_stage_success():
    completed = _stable_stages()
    assert stage_gates_passed(completed, {"discrete": 5, "flow": 5})
    assert not stage_gates_passed({"discrete": completed["discrete"]}, {"discrete": 5, "flow": 0})
    assert not stage_gates_passed(completed, {"discrete": 5, "flow": 0})
    completed["flow"]["status"] = "NOT_REQUESTED"
    assert not stage_gates_passed(completed, {"discrete": 5, "flow": 5})


def test_forced_diagnostic_and_single_good_eval_do_not_certify_quality():
    completed = _stable_stages()
    assert not stage_gates_passed(completed, {"discrete": 5, "flow": 5}, forced_stage2=True)
    completed["discrete"]["consecutive_gate_passes"] = 1
    assert not stage_gates_passed(completed, {"discrete": 5, "flow": 5})


def test_empty_stage_dictionary_is_not_vacuously_successful():
    assert not stage_gates_passed({}, {})


def test_train_validation_selection_is_deterministic_and_identity_bound():
    rows = [{"metadata": {"sample_id": f"sample-{index}"}} for index in range(12)]
    first, first_receipt = select_train_validation_rows(rows, 4, seed=73)
    second, second_receipt = select_train_validation_rows(rows, 4, seed=73)
    other, other_receipt = select_train_validation_rows(rows, 4, seed=74)

    assert first == second
    assert first_receipt == second_receipt
    assert first_receipt["scope"] == "same_training_rows_memorization_not_generalization"
    assert first_receipt["count"] == 4
    assert first_receipt["indices"] == sorted(first_receipt["indices"])
    assert other != first
    assert other_receipt["identity_sha256"] != first_receipt["identity_sha256"]
