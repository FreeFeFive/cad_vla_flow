from __future__ import annotations

from cad_foundation.data.inverse_dynamics_dataset import (
    INFERENCE_SAFE_METADATA_KEYS,
    METADATA_KEYS,
    inverse_metadata_from_row,
)


def test_default_metadata_profile_masks_target_derived_fields() -> None:
    row = {
        "step_index": 3,
        "timeline_t": 4,
        "timeline_next": 5,
        "reference_counts": {"profiles": 7, "faces": 9},
        "profile_refs": ["p0", "p1"],
        "geometry": {
            "profile_count": 6,
            "profile_curve_count": 20,
            "profile_line_count": 10,
            "profile_circle_count": 5,
            "profile_arc_count": 5,
            "profile_outer_loop_count": 4,
            "profile_inner_loop_count": 2,
        },
        "geometry_mask": {
            "profile_count": True,
            "profile_curve_count": True,
            "profile_line_count": True,
            "profile_circle_count": True,
            "profile_arc_count": True,
            "profile_outer_loop_count": True,
            "profile_inner_loop_count": True,
        },
    }
    _, mask = inverse_metadata_from_row(row, profile="inference_safe")
    for key, is_available in zip(METADATA_KEYS, mask, strict=True):
        assert bool(is_available) == (key in INFERENCE_SAFE_METADATA_KEYS)


def test_none_metadata_profile_masks_everything() -> None:
    values, mask = inverse_metadata_from_row({"step_index": 1}, profile="none")
    assert values == [0.0] * len(METADATA_KEYS)
    assert mask == [False] * len(METADATA_KEYS)
