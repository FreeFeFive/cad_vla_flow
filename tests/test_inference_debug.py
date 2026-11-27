"""Protect GT separation, causal intervention semantics and physical bin bounds."""
import copy

import pytest
import torch

from test_model import model_batch
from infer import parse_args
from minimal_cad.debug_report import bin_bounds, counterfactuals, trace_shapes


def test_counterfactuals_match_existing_gt_oracle_and_do_not_mutate_free(model_batch):
    model, features, targets = model_batch
    model.eval()
    with torch.no_grad():
        free = model(features)
        original = copy.deepcopy(free["pred"])
        records = counterfactuals(model, features, targets, None)
        oracle = model.sample_flow(model(features, teacher=targets), codes_from=targets)
    for key, value in oracle.items():
        torch.testing.assert_close(torch.tensor(records[-1]["prediction"][key]), value.cpu())
    # All injected parents must be reported as injected; raw head guesses must
    # not masquerade as the counterfactual action used by downstream modules.
    for record in records:
        for key in record["gt_fields"]:
            assert record["prediction"][key] == targets[key].tolist()
    for key in original:
        torch.testing.assert_close(original[key], free["pred"][key], rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())


def test_selected_bin_error_floor_is_a_lower_bound_on_actual_flow_error(model_batch):
    model, features, target = model_batch
    model.eval()
    with torch.no_grad():
        output = model(features)
        final = model.sample_flow(output)
        bounds = bin_bounds(model, output["pred"], target, features["scale"])
    distance_error = (final["distance_mm"] - target["distance_mm"]).abs()
    assert torch.all(distance_error + 1e-5 >= bounds["distance"]["minimum_possible_error_mm"])
    mask = bounds["profile_shared_active_mask"]
    error = (final["profile_values"] - target["profile_values"]).abs() * features["scale"][:, None, None, None, None]
    assert torch.all(error[mask] + 1e-5 >= bounds["profile"]["minimum_possible_error_mm"][mask])
    # A wrong large distance cannot be reached by changing only a tiny bin's residual.
    value = copy.deepcopy(target)
    value["distance_code"].zero_()
    unreachable = bin_bounds(model, value, target, features["scale"])
    assert (unreachable["distance"]["minimum_possible_error_mm"] > .5).any()


def test_shape_trace_is_observational_and_always_removes_hooks(model_batch):
    model, features, _ = model_batch
    model.eval()
    with torch.no_grad():
        before = model(features)
        with trace_shapes(model) as trace:
            after = model(features)
    assert any(entry["module"] == "memory_projection" for entry in trace)
    for key in before["pred"]:
        torch.testing.assert_close(before["pred"][key], after["pred"][key], rtol=0, atol=0)
    assert all(not module._forward_hooks for module in model.modules())
    with pytest.raises(RuntimeError), trace_shapes(model):
        raise RuntimeError("simulated interrupted debugging")
    assert all(not module._forward_hooks for module in model.modules())


@pytest.mark.parametrize("args", [
    ["--rows", "0", "0"], ["--rows", "-1"],
    ["--rows", "0", "1", "2", "3", "4"],
    ["--split", "train", "--rows", *map(str, range(33))],
    ["--frontend", "recompute", "--device", "cpu"],
])
def test_inference_rejects_unbounded_or_invalid_selection(args):
    with pytest.raises(SystemExit):
        parse_args(args)


def test_existing_output_is_rejected_before_loading_any_weights(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(["--output-dir", str(tmp_path)])
