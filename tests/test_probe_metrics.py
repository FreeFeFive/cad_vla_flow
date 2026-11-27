import copy
from pathlib import Path

import pytest
import torch

from minimal_cad.data import load_cache
from minimal_cad.probe_metrics import circle_action_metrics, reexpress_unchanged_action
from minimal_cad.quantizer import Quantizers


@pytest.fixture(scope="module")
def sample():
    cache = load_cache(Path("/data1/LFM_data/cad_vla_flow_runs/cad_minimal_cache_train32_20260914_100700/cache.pt"))
    record = cache["train"][27]
    target = {key: value.unsqueeze(0) for key, value in record["targets"].items()}
    return target, float(record["features"]["scale"]), Quantizers(
        cache["spec"]["profile_contract"], cache["spec"]["distance_contract"])


def test_unchanged_control_preserves_physical_action_across_normalization(sample):
    target, scale, quantizers = sample
    pred = reexpress_unchanged_action(target, scale, scale * 1.7, quantizers)
    torch.testing.assert_close(pred["profile_values"] * (scale * 1.7),
                               target["profile_values"] * scale, atol=0.001, rtol=1e-6)
    torch.testing.assert_close(pred["distance_mm"], target["distance_mm"], atol=0.001, rtol=1e-6)
    assert torch.equal(pred["pointer"], target["pointer"])
    assert torch.equal(pred["operation"], target["operation"])


def test_strict_metric_rejects_old_action_for_new_distance_even_when_bin_unchanged(sample):
    target, scale, _ = sample
    changed = copy.deepcopy(target)
    changed["distance_mm"] += 2
    result = circle_action_metrics(target, changed, scale)
    assert result["topology_exact"]
    assert result["distance_error_mm"] == pytest.approx(2)
    assert not result["strict_action_match"]
    assert not result["strict_checks"]["signed_distance"]


def test_strict_metric_requires_face_and_radius_and_center(sample):
    target, scale, _ = sample
    assert circle_action_metrics(target, target, scale)["strict_action_match"]
    for kind in ("radius", "center", "pointer"):
        predicted = copy.deepcopy(target)
        if kind == "radius":
            predicted["profile_values"][0, 0, 0, 0, 4] += 0.3 / scale
        elif kind == "center":
            predicted["profile_values"][0, 0, 0, 0, 2:4] += 0.08 / scale
        else:
            predicted["pointer"][0] = 7
        assert not circle_action_metrics(predicted, target, scale)["strict_action_match"]
