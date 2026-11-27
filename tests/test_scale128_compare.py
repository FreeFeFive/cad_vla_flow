"""The comparison must select by identity and use correct scalar denominators."""
import pytest

from tools.scale128_compare import choose_indices, summarize


def test_selection_is_reproducible_design_disjoint_and_excludes_frontend_selection():
    manifests = {split: [{"source_dataset": "source", "design_id": f"{split}_{i}"}
                         for i in range(count)] for split, count in (("train", 900), ("val", 100))}
    selected = choose_indices(manifests)
    assert selected == choose_indices(manifests)
    assert len(selected["train"]) == len(set(selected["train"])) == 112
    assert len(selected["val"]) == len(set(selected["val"])) == 16
    assert min(selected["val"]) >= 32
    for index in range(32, 100):
        manifests["val"][index]["design_id"] = "val_0"
    with pytest.raises(ValueError, match="Insufficient distinct"):
        choose_indices(manifests)


def test_profile_aggregate_weights_scalar_counts_instead_of_averaging_case_means():
    flags = ("operation", "pointer", "topology", "profile_codes_with_topology", "distance_code",
        "whole_action_discrete", "profile_module_within_tolerance", "distance_module_within_tolerance",
        "action_parameters_within_tolerance", "compiled", "executed", "solid_valid", "success",
        "executable_within_parameter_tolerance", "gt_parent_profile_discrete")
    records = []
    for slots, error in ((1, 0.), (9, 10.)):
        record = {key: False for key in flags}
        record.update(profile_active_slots=slots, profile_coarse_mae_mm=error,
            profile_final_mae_mm=error, gt_code_profile_mae_mm=error,
            distance_coarse_error_mm=error, distance_final_error_mm=error,
            gt_code_distance_error_mm=error, profile_final_max_error_mm=error)
        records.append(record)
    result = summarize(records)
    assert result["errors"]["profile_final_mae_mm"] == 9.
    assert result["errors"]["distance_final_error_mm"] == 5.
