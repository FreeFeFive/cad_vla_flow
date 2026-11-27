import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from cad_vla_flow.profile_schema import SupportPlane
from minimal_cad.probe_physical_metrics import physical_circle_action_metrics


def fixture():
    planes = [
        SupportPlane.canonical(origin=(0, 0, 2), axis_u=(1, 0, 0), normal=(0, 0, 1)),
        SupportPlane.canonical(origin=(3, -4, 2), axis_u=(0, 1, 0), normal=(0, 0, -1)),
        SupportPlane.canonical(origin=(0, 0, 2.01), axis_u=(1, 0, 0), normal=(0, 0, 1)),
    ]
    values = torch.zeros((1, 1, 1, 8, 5), dtype=torch.float64)
    values[0, 0, 0, 0, 2:] = torch.tensor([.4, -.2, .15], dtype=torch.float64)
    kinds = torch.zeros((1, 1, 1, 8), dtype=torch.long)
    kinds[0, 0, 0, 0] = 2
    active = torch.zeros_like(values, dtype=torch.bool)
    active[0, 0, 0, 0, 2:] = True
    action = {"operation": torch.tensor([2]), "extent": torch.tensor([1]),
        "pointer": torch.tensor([0]), "direction": torch.tensor([1]),
        "distance_mm": torch.tensor([10.], dtype=torch.float64),
        "profile_count": torch.tensor([1]), "loop_count": torch.tensor([[1]]),
        "curve_count": torch.tensor([[[1]]]), "loop_is_outer": torch.tensor([[[1]]]),
        "curve_type": kinds, "curve_normal_sign": torch.ones_like(kinds),
        "profile_values": values, "profile_active_mask": active}
    metadata = {"scale_mm": 10., "candidate_planes": [p.to_dict() for p in planes]}
    return action, metadata


def test_identical_action_and_unbatched_saved_json_forms_match():
    target, metadata = fixture()
    result = physical_circle_action_metrics(target, target, metadata)
    assert result["physical_action_match"]
    unbatched = {name: value[0].tolist() for name, value in target.items()}
    result = physical_circle_action_metrics(unbatched, target, metadata)
    assert result["physical_action_match"]
    assert not result["cad_execution_included"]


def test_shifted_rotated_uv_frame_reversed_normal_and_winding_preserve_action():
    target, metadata = fixture()
    prediction = copy.deepcopy(target)
    prediction["pointer"][0] = 1
    # World centre (4,-2,2): frame1 origin(3,-4,2), U=(0,1,0), V=(1,0,0).
    prediction["profile_values"][0, 0, 0, 0, 2:4] = torch.tensor([.2, .1])
    prediction["curve_normal_sign"][0, 0, 0, 0] = -1
    prediction["distance_mm"][0] = -10
    prediction["direction"][0] = 2
    result = physical_circle_action_metrics(prediction, target, metadata)
    assert result["physical_action_match"]
    assert result["world_center_error_mm"] < 1e-6
    assert result["extrusion_vector_error_mm"] == 0


def test_coplanar_reversed_normal_without_distance_reversal_fails():
    target, metadata = fixture()
    prediction = copy.deepcopy(target)
    prediction["pointer"][0] = 1
    prediction["profile_values"][0, 0, 0, 0, 2:4] = torch.tensor([.2, .1])
    result = physical_circle_action_metrics(prediction, target, metadata)
    assert not result["physical_action_match"]
    assert result["physical_checks"]["equivalent_support_plane"]
    assert result["extrusion_vector_error_mm"] == pytest.approx(20)


@pytest.mark.parametrize("change", ["radius", "center_diagonal", "distance", "support", "operation", "extent", "topology", "loop_role", "mask", "invalid_sign", "nan"])
def test_rejects_physical_or_contract_errors(change):
    target, metadata = fixture()
    prediction = copy.deepcopy(target)
    if change == "radius":
        prediction["profile_values"][0, 0, 0, 0, 4] += .011
    elif change == "center_diagonal":
        prediction["profile_values"][0, 0, 0, 0, 2:4] += .008
    elif change == "distance":
        prediction["distance_mm"] += .11
    elif change == "support":
        prediction["pointer"][0] = 2
    elif change in ("operation", "extent"):
        prediction[change][0] += 1
    elif change == "topology":
        prediction["curve_count"][0, 0, 0] = 2
    elif change == "loop_role":
        prediction["loop_is_outer"][0, 0, 0] = 0
    elif change == "mask":
        prediction["profile_active_mask"][0, 0, 0, 1, 2] = True
    elif change == "invalid_sign":
        prediction["curve_normal_sign"][0, 0, 0, 0] = 0
    else:
        prediction["profile_values"][0, 0, 0, 0, 4] = float("nan")
    assert not physical_circle_action_metrics(prediction, target, metadata)["physical_action_match"]


def test_circle_winding_only_is_not_a_physical_error():
    target, metadata = fixture()
    prediction = copy.deepcopy(target)
    prediction["curve_normal_sign"][0, 0, 0, 0] = -1
    assert physical_circle_action_metrics(prediction, target, metadata)["physical_action_match"]


def test_accepts_errors_inside_predeclared_tolerance():
    target, metadata = fixture()
    prediction = copy.deepcopy(target)
    prediction["profile_values"][0, 0, 0, 0, 2] += .0099
    prediction["profile_values"][0, 0, 0, 0, 4] += .0099
    prediction["distance_mm"] += .099
    assert physical_circle_action_metrics(prediction, target, metadata)["physical_action_match"]


def test_rescore_cli_saved_predictions_keeps_canonical_and_requires_existing_cad(tmp_path):
    """Synthetic saved files verify CPU rescore plumbing, never model accuracy."""
    from minimal_cad.quantizer import Quantizers

    target, metadata = fixture()
    spec = {"profile_contract": {"schema": "cad_vla_flow.profile_geometry_fsq.v1",
        "slot_kinds": ["signed", "signed", "signed", "signed", "positive"],
        "bin_count": 64, "max_normalized_magnitude": 4.0,
        "latent_contraction": .999755859375},
        "distance_contract": {"schema": "cad_vla_flow.ordered_magnitude_fsq.v1",
            "bin_count": 64, "max_magnitude_ratio": 32., "latent_contraction": .999755859375}}
    quantizers = Quantizers(spec["profile_contract"], spec["distance_contract"])
    encoded = quantizers.profile.encode_torch(target["profile_values"],
        quantizers.profile.slot_kinds, target["profile_active_mask"])
    target.update(profile_codes=encoded.codes, profile_residual_latent=encoded.residual_latent)
    target["profile_values"] = quantizers.decode_profile(encoded.codes, encoded.residual_latent,
                                                       target["profile_active_mask"])
    magnitude = quantizers.distance.encode_magnitude(10., scale_mm=10.)
    target.update(distance_code=torch.tensor([magnitude.code]),
                  distance_residual_latent=torch.tensor([magnitude.atanh_latent]))
    predicted = copy.deepcopy(target)
    predicted["curve_normal_sign"][0, 0, 0, 0] = -1
    serialized = {name: value[0].tolist() for name, value in predicted.items()}
    cases, records = [], []
    for index, kind in enumerate(("baseline", "distance", "profile", "support")):
        record_metadata = {**metadata, "condition_id": kind,
            "current_step": "/synthetic/current.step", "target_step": f"/synthetic/{kind}.step"}
        cad = {"legacy_cad_success": index != 3}
        cases.append({"case_id": kind, "variation": {"kind": kind}, "prediction": serialized,
            "action": {"strict_action_match": False}, "strict_success": False, "cad": cad,
            "current_step": record_metadata["current_step"], "target_step": record_metadata["target_step"],
            "unchanged_baseline_control": {"action": {"strict_action_match": False},
                "strict_success": False, "cad": cad, "not_a_second_candidate_for_selection": True}})
        records.append({"features": {}, "targets": {name: value[0] for name, value in target.items()},
                        "metadata": record_metadata})
    inference, output = tmp_path / "inference", tmp_path / "physical"
    inference.mkdir()
    (inference / "summary.json").write_text(json.dumps({"status": "COMPLETE", "conditions": 4,
        "train_updates": 0, "cases": cases, "strict_success_count": 0, "legacy_success_count": 3}))
    torch.save({"schema": "minimal_cad.samepart_probe_cache.v1", "condition_count": 4,
                "train_count": 0, "records": records, "spec": spec}, inference / "probe_cache.pt")
    completed = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] /
        "tools/rescore_samepart_probe.py"), "--inference-dir", str(inference), "--output-dir", str(output)],
        capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((output / "summary.json").read_text())
    assert report["physical_strict_success_count"] == 3
    assert report["canonical_strict_success_count"] == 0
    assert not report["model_inference_rerun"] and not report["cad_execution_rerun"]
    assert report["inputs"] and report["sources"]
    for case in report["cases"]:
        assert "strict_success" not in case
        assert not case["canonical_action_match"]
        assert case["physical_action"]["physical_action_match"]
        assert case["unchanged_baseline_control"]["physical_action"]["physical_action_match"]
