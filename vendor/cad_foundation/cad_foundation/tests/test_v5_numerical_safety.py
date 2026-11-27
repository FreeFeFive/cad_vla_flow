from __future__ import annotations

import copy

import pytest
import torch

from cad_foundation.models.numerics import bounded_tensor
from cad_foundation.training.collapse_monitor import CollapseMonitor
from cad_foundation.training.numerics import safe_optimizer_step


def _clone_optimizer_state(optimizer: torch.optim.Optimizer) -> dict:
    state = optimizer.state_dict()
    return {
        "param_groups": copy.deepcopy(state["param_groups"]),
        "state": {
            key: {
                name: value.detach().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
                for name, value in payload.items()
            }
            for key, payload in state["state"].items()
        },
    }


def _assert_optimizer_state_equal(left: dict, right: dict) -> None:
    assert left["param_groups"] == right["param_groups"]
    assert left["state"].keys() == right["state"].keys()
    for key in left["state"]:
        assert left["state"][key].keys() == right["state"][key].keys()
        for name in left["state"][key]:
            lhs = left["state"][key][name]
            rhs = right["state"][key][name]
            if isinstance(lhs, torch.Tensor):
                assert torch.equal(lhs, rhs)
            else:
                assert lhs == rhs


def test_bounded_tensor_clips_only_finite_values() -> None:
    value = torch.tensor([100.0, -100.0, float("nan"), float("inf"), float("-inf")])
    result = bounded_tensor(value, clip=10.0)
    assert result[0].item() == 10.0
    assert result[1].item() == -10.0
    assert torch.isnan(result[2])
    assert torch.isposinf(result[3])
    assert torch.isneginf(result[4])


def test_nan_gradient_never_reaches_optimizer_step(tmp_path) -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)

    # Build finite Adam moments first.
    input_value = torch.randn(4, 3)
    model(input_value).square().mean().backward()
    safe_optimizer_step(
        model=model,
        optimizer=optimizer,
        max_grad_norm=1.0,
        device=torch.device("cpu"),
        is_fsdp=False,
        context={"rank": 0, "global_step": 0},
        run_dir=tmp_path,
        check_optimizer_state=True,
    )

    before_parameters = [parameter.detach().clone() for parameter in model.parameters()]
    before_optimizer = _clone_optimizer_state(optimizer)

    model(input_value).square().mean().backward()
    first_parameter = next(model.parameters())
    assert first_parameter.grad is not None
    first_parameter.grad.view(-1)[0] = float("nan")

    with pytest.raises(FloatingPointError):
        safe_optimizer_step(
            model=model,
            optimizer=optimizer,
            max_grad_norm=1.0,
            device=torch.device("cpu"),
            is_fsdp=False,
            context={"rank": 0, "global_step": 1},
            run_dir=tmp_path,
            check_optimizer_state=True,
        )

    for before, after in zip(before_parameters, model.parameters(), strict=True):
        assert torch.equal(before, after.detach())
    _assert_optimizer_state_equal(before_optimizer, _clone_optimizer_state(optimizer))
    assert list((tmp_path / "failures").rglob("numerical_failure.json"))


def test_collapse_monitor_requires_patience() -> None:
    monitor = CollapseMonitor(
        {
            "enabled": True,
            "warmup_steps": 0,
            "patience": 2,
            "operation_max_share": 0.99,
            "operation_zero_logits_fraction": 0.9,
            "operation_logits_std_min": 1.0e-6,
            "vq_warmup_steps": 100,
            "router_groups": [],
        }
    )
    metrics = {
        "operation_pred_max_share": 1.0,
        "operation_zero_logits_row_fraction": 1.0,
        "operation_logits_std": 0.0,
        "fusion_memory_zero_fraction": 0.0,
        "fusion_memory_norm": 1.0,
        "curve_valid_target_positive_rate": 0.1,
        "curve_valid_pred_positive_rate": 0.1,
        "curve_valid_positive_recall": 1.0,
    }
    assert monitor.update(metrics, global_step=1) == []
    alerts = monitor.update(metrics, global_step=2)
    assert any(alert.name == "operation_default_index_collapse" for alert in alerts)


def test_classification_loss_does_not_hide_nan_logits() -> None:
    from cad_foundation.training.train_inverse_dynamics_head import classification_ce

    logits = torch.tensor([[float("nan"), 0.0], [0.0, 0.0]])
    target = torch.tensor([0, 1])
    loss = classification_ce(logits, target)
    assert torch.isnan(loss)


def test_masked_loss_selects_before_reduction() -> None:
    from cad_foundation.training.train_inverse_dynamics_head import masked_smooth_l1

    pred = torch.tensor([1.0, float("nan")])
    target = torch.tensor([0.0, 0.0])
    inactive_nan = masked_smooth_l1(pred, target, torch.tensor([True, False]))
    active_nan = masked_smooth_l1(pred, target, torch.tensor([False, True]))
    assert torch.isfinite(inactive_nan)
    assert torch.isnan(active_nan)


def test_zero_weight_loss_is_removed_from_autograd_graph() -> None:
    from cad_foundation.training.train_inverse_dynamics_head import sum_active_weighted_losses

    active = torch.tensor(2.0, requires_grad=True)
    unsafe_x = torch.tensor(0.0, requires_grad=True)
    unsafe_y = torch.tensor(0.0, requires_grad=True)
    undefined_backward = torch.atan2(unsafe_y, unsafe_x)
    total = sum_active_weighted_losses(
        [
            ("active", 1.0, active.square()),
            ("inactive_undefined", 0.0, undefined_backward),
        ],
        device=torch.device("cpu"),
    )
    total.backward()

    assert active.grad is not None and torch.isfinite(active.grad)
    assert unsafe_x.grad is None
    assert unsafe_y.grad is None


def test_degenerate_arc_sampling_has_finite_backward() -> None:
    from cad_foundation.training.train_inverse_dynamics_head import _sample_arc_points

    # start == center and end == center previously evaluated atan2(0, 0), whose
    # forward is finite but whose backward is NaN.
    params = torch.zeros(2, 3, 7, dtype=torch.float32, requires_grad=True)
    points = _sample_arc_points(params, torch.linspace(0.0, 1.0, 16))
    points.square().mean().backward()

    assert torch.isfinite(points).all()
    assert params.grad is not None
    assert torch.isfinite(params.grad).all()


def test_tensor_tree_reports_nonfinite_output_name() -> None:
    from cad_foundation.training.numerics import inspect_tensor_tree

    summary, details = inspect_tensor_tree(
        {"logits": {"operation": torch.tensor([[0.0, float("nan")]])}},
        "model_outputs",
    )
    assert summary.found
    assert summary.first_tensor_name == "model_outputs.logits.operation"
    assert summary.nan_count == 1
    assert details and details[0]["first_tensor_name"] == "model_outputs.logits.operation"


def test_zero_router_logits_are_observable_as_uniform_collapse() -> None:
    from cad_foundation.models.process_prior_mapper_moe import SoftMoE

    moe = SoftMoE(
        hidden_dim=4,
        num_experts=2,
        expert_ffn_dim=8,
        top_k=2,
        dropout=0.0,
        use_load_balance_loss=True,
    )
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.bias.zero_()
    _, debug = moe(torch.randn(3, 4))
    assert debug["router_exact_uniform_fraction"].item() == 1.0
    assert debug["router_zero_logits_fraction"].item() == 1.0
    assert debug["router_logits_std"].item() == 0.0
