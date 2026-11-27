from __future__ import annotations

import torch

from cad_foundation.training.train_inverse_dynamics_head import (
    active_curriculum_stage,
    build_train_optimizer,
    update_optimizer_learning_rates,
)


def test_step_curriculum_boundaries() -> None:
    cfg = {
        "enabled": True,
        "unit": "optimizer_step",
        "stages": [
            {"name": "a", "steps": [0, 10]},
            {"name": "b", "steps": [10, None]},
        ],
    }
    assert active_curriculum_stage(cfg, epoch=99, global_step=9)["name"] == "a"
    assert active_curriculum_stage(cfg, epoch=1, global_step=10)["name"] == "b"


def test_optimizer_keeps_frozen_parameters_registered() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4), torch.nn.Linear(4, 2))
    optimizer = build_train_optimizer(
        model,
        lr=1.0e-3,
        weight_decay=0.01,
        optimizer_cfg={
            "default_lr_scale": 0.25,
            "parameter_groups": [
                {"name": "norm", "patterns": ["1."], "lr_scale": 0.5, "weight_decay": 0.0}
            ],
        },
    )
    registered = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert registered == {id(parameter) for parameter in model.parameters()}

    # Stage switching changes requires_grad only; the optimizer object and its
    # parameter topology remain stable.
    for parameter in model[0].parameters():
        parameter.requires_grad = False
    assert registered == {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}

    multiplier = update_optimizer_learning_rates(
        optimizer,
        global_step=4,
        max_train_steps=100,
        scheduler_cfg={"name": "cosine", "warmup_steps": 10, "min_lr_ratio": 0.1},
        stage_multiplier=0.5,
    )
    assert 0.0 < multiplier < 0.5
