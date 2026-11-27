from __future__ import annotations

import torch
import torch.nn.functional as F

from cad_foundation.models.typed_fsq_geometry import (
    FiniteScalarQuantizer,
    TypedFSQCodePredictor,
    TypedFSQGeometryTokenizer,
    masked_fsq_cross_entropy,
)
from cad_foundation.training.train_inverse_dynamics_head import apply_strict_curriculum_stage_freezing
from cad_foundation.training.train_inverse_dynamics_head import build_model
from cad_foundation.training.train_typed_fsq_geometry_tokenizer import reconstruction_loss


def make_targets(batch: int = 3, slots: int = 4) -> dict[str, torch.Tensor]:
    bbox = torch.tensor([[-2.0, -1.0, 4.0, 5.0]]).repeat(batch, 1)
    curves = torch.zeros(batch, slots, 7)
    curves[..., 0:2] = torch.tensor([0.0, 0.0])
    curves[..., 2:4] = torch.tensor([2.0, 2.0])
    curves[..., 4:6] = torch.tensor([1.0, 1.0])
    curves[..., 6] = 0.75
    return {
        "theta": torch.randn(batch, 5),
        "theta_mask": torch.ones(batch, 5, dtype=torch.bool),
        "sketch": torch.randn(batch, 12),
        "sketch_mask": torch.ones(batch, 12, dtype=torch.bool),
        "bbox_local": bbox,
        "bbox_local_mask": torch.ones(batch, 4, dtype=torch.bool),
        "curve_params_local": curves,
        "curve_param_local_mask": torch.ones(batch, slots, 7, dtype=torch.bool),
        "curve_type_ids": torch.tensor([[2, 3, 4, 5]]).repeat(batch, 1),
        "curve_valid_mask": torch.ones(batch, slots, dtype=torch.bool),
    }


def test_fsq_mixed_radix_round_trip_covers_implicit_codebook() -> None:
    fsq = FiniteScalarQuantizer([8, 5, 5, 5])
    assert fsq.codebook_size == 1000
    indices = torch.arange(fsq.codebook_size)
    codes = fsq.indices_to_codes(indices)
    levels = fsq.levels_tensor.float()
    digits = ((codes + 1.0) * 0.5 * (levels - 1.0)).round().long()
    assert torch.equal(fsq.digits_to_indices(digits), indices)


def test_typed_fsq_tokenizer_uses_fixed_semantic_layout_and_backpropagates() -> None:
    tokenizer = TypedFSQGeometryTokenizer(
        curve_slots=4,
        hidden_dim=32,
        type_vocab_size=8,
        type_indices={"line": 2, "circle": 3, "arc": 4, "ellipse": 5},
        dropout=0.0,
    )
    targets = make_targets()
    outputs = tokenizer(**targets, quantize=True)
    assert outputs["token_indices"].shape == (3, 12)
    assert outputs["codes"].shape == (3, 12, 4)
    assert outputs["curve_params_local"].shape == (3, 4, 7)
    assert outputs["bbox_local"].shape == (3, 4)
    loss = (
        F.smooth_l1_loss(outputs["decoded_bbox_canonical"], outputs["target_bbox_canonical"])
        + F.smooth_l1_loss(outputs["curve_params_relative"], outputs["target_curve_relative"])
        + F.smooth_l1_loss(outputs["theta"], targets["theta"])
    )
    loss.backward()
    assert tokenizer.curve_encoder[-1].weight.grad is not None
    assert torch.isfinite(tokenizer.curve_encoder[-1].weight.grad).all()


def test_typed_fsq_predictor_and_masked_ce() -> None:
    tokenizer = TypedFSQGeometryTokenizer(curve_slots=4, hidden_dim=32, type_vocab_size=8, dropout=0.0)
    predictor = TypedFSQCodePredictor(
        hidden_dim=32,
        layout=tokenizer.layout,
        codebook_size=tokenizer.codebook_size,
        dropout=0.0,
    )
    logits = predictor(
        exec_hidden=torch.randn(2, 32),
        plane_hidden=torch.randn(2, 32),
        bbox_hidden=torch.randn(2, 32),
        curve_hidden=torch.randn(2, 4, 32),
    )
    assert logits.shape == (2, 12, 1000)
    target = torch.randint(0, 1000, (2, 12))
    mask = torch.ones(2, 12, dtype=torch.bool)
    loss, accuracy = masked_fsq_cross_entropy(logits, target, mask)
    assert loss.ndim == 0 and accuracy.ndim == 0
    loss.backward()
    assert predictor.curve_head[-1].weight.grad is not None


def test_tokenizer_core_reconstruction_loss_includes_sampled_geometry() -> None:
    tokenizer = TypedFSQGeometryTokenizer(
        curve_slots=4,
        hidden_dim=32,
        type_vocab_size=8,
        type_indices={"line": 2, "circle": 3, "arc": 4, "ellipse": 5},
        dropout=0.0,
    )
    targets = make_targets()
    outputs = tokenizer(**targets, quantize=True)
    outputs["target_curve_type_ids"] = targets["curve_type_ids"]
    batch = {
        "theta_mask": targets["theta_mask"],
        "geometry_mask": targets["sketch_mask"],
        "profile_bbox_local_mask": targets["bbox_local_mask"],
        "profile_curve_param_local_mask": targets["curve_param_local_mask"],
        "profile_curve_valid_mask": targets["curve_valid_mask"],
        "profile_curve_params_local": targets["curve_params_local"],
    }
    curve_vocab = {
        "type": {"<none>": 0, "<other>": 1, "Line3D": 2, "Circle3D": 3, "Arc3D": 4, "Ellipse3D": 5},
        "outer": {"<none>": 0},
    }
    loss, metrics = reconstruction_loss(outputs, batch, weights={}, curve_vocab=curve_vocab)
    assert loss.ndim == 0
    assert "loss_sampled_curve" in metrics
    loss.backward()
    assert tokenizer.execution_decoder[-1].weight.grad is not None


def test_strict_joint_stage_never_unfreezes_target_fsq_tokenizer() -> None:
    model = torch.nn.Module()
    model.typed_fsq_geometry_tokenizer = torch.nn.Linear(4, 4)
    model.mapper = torch.nn.Linear(4, 4)
    report = apply_strict_curriculum_stage_freezing(
        model,
        "joint",
        {
            "always_frozen": ["typed_fsq_geometry_tokenizer"],
            "stages": {"joint": {"trainable": ["*"]}},
        },
    )
    assert report["trainable_params"] > 0
    assert all(not parameter.requires_grad for parameter in model.typed_fsq_geometry_tokenizer.parameters())
    assert all(parameter.requires_grad for parameter in model.mapper.parameters())


def test_v6_mapper_uses_fsq_as_the_single_grammar_geometry_source() -> None:
    config = {
        "mode": "process_prior_mapper_feature_step_typed_fsq_v6",
        "latent_dim": 16,
        "hidden_dim": 32,
        "num_heads": 4,
        "ffn_dim": 64,
        "memory_adapter_layers": 1,
        "process_decoder_layers": 1,
        "curve_decoder_layers": 1,
        "geometry_dim": 19,
        "max_state_tokens": 8,
        "count_bins": 34,
        "loop_id_bins": 4,
        "max_loops": 4,
        "metadata_dim": 0,
        "profile_curve": {"slots": 4, "param_dim": 7, "local_param_dim": 7, "type_dim": 6, "outer_dim": 3},
        "dtype_moe": {"num_experts": 2, "top_k": 1, "expert_ffn_dim": 64, "dropout": 0.0},
        "typed_tokenizers": {
            "discrete": {"enabled": False},
            "topology": {"enabled": False},
            "continuous": {"enabled": False},
        },
        "typed_tokenized_v2": {"enabled": True, "loop_aux": {"enabled": True}},
        "typed_fsq_geometry": {
            "enabled": True,
            "freeze_tokenizer": True,
            "levels": [8, 5, 5, 5],
            "tokenizer_hidden_dim": 32,
            "type_embedding_dim": 8,
            "curve_tokens_per_slot": 2,
            "dropout": 0.0,
            "curve_type_indices": {"line": 2, "circle": 3, "arc": 4, "ellipse": 5},
        },
        "feature_step_grammar": {
            "enabled": True,
            "use_grammar_outputs": True,
            "use_codebook_geometry": False,
            "use_fsq_geometry": True,
            "predict_curve_params": False,
            "derive_bbox_from_curves": True,
            "curve_type_indices": {"line": 2, "circle": 3, "arc": 4, "ellipse": 5},
            "dropout": 0.0,
        },
    }
    class_keys = ["action_type", "operation", "extent_type", "start_extent_type", "extent_one_type", "extent_two_type"]
    vocab = {key: {"<none>": 0, "active": 1} for key in class_keys}
    model = build_model(config, vocab)
    model.train()
    assert not model.typed_fsq_geometry_tokenizer.training
    batch, tokens, slots = 2, 8, 4
    outputs = model(
        torch.randn(batch, tokens, 16),
        torch.randn(batch, tokens, 16),
        torch.randn(batch, tokens, 16),
        profile_bbox_local=torch.tensor([[-1.0, -1.0, 2.0, 2.0]]).repeat(batch, 1),
        profile_bbox_local_mask=torch.ones(batch, 4, dtype=torch.bool),
        profile_curve_params_local=torch.randn(batch, slots, 7),
        profile_curve_param_local_mask=torch.ones(batch, slots, 7, dtype=torch.bool),
        profile_curve_type_targets=torch.tensor([[2, 3, 4, 5]]).repeat(batch, 1),
        profile_curve_outer_targets=torch.zeros(batch, slots, dtype=torch.long),
        profile_curve_valid_mask=torch.ones(batch, slots, dtype=torch.bool),
        profile_curve_loop_id=torch.zeros(batch, slots, dtype=torch.long),
        profile_curve_loop_id_mask=torch.ones(batch, slots, dtype=torch.bool),
        count_classes=torch.ones(batch, 7, dtype=torch.long),
        count_mask=torch.ones(batch, 7, dtype=torch.bool),
        class_targets={key: torch.ones(batch, dtype=torch.long) for key in class_keys},
        theta=torch.randn(batch, 5),
        theta_mask=torch.ones(batch, 5, dtype=torch.bool),
        geometry=torch.randn(batch, 19),
        geometry_mask=torch.ones(batch, 19, dtype=torch.bool),
        feature_grammar_type_source="gt",
        feature_grammar_valid_source="gt",
    )
    assert outputs["typed_fsq_code_logits"].shape == (batch, 12, 1000)
    assert outputs["profile_curve_params_local"].shape == (batch, slots, 7)
    assert torch.equal(outputs["profile_curve_params_local"], outputs["feature_curve_params_local"])
    loss = outputs["typed_fsq_code_logits"].float().mean() + outputs["profile_curve_params_local"].float().mean()
    loss.backward()
    assert model.typed_fsq_code_predictor.curve_head[-1].weight.grad is not None
    assert all(not parameter.requires_grad for parameter in model.typed_fsq_geometry_tokenizer.parameters())
