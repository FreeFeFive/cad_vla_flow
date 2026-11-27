import pytest
import torch

from external_baselines.react import (
    DGCNNEncoder, ReACTConfig, ReACTModel, RewardConfig, geometric_reward,
    local_barrel_points, returns_to_go, robust_alignment, scaffold_before_actions,
)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_config(slots=16):
    return ReACTConfig.continuation(
        width=24, heads=4, edge_channels=(8, 12), point_neighbors=3,
        fusion_layers=2, cross_attention_from=2, trajectory_layers=2,
        scaffold_layers=2, max_sequence=12, dropout=0, parameter_slots=slots,
        point_count=8,
    )


def batch_inputs(slots=16):
    generator = torch.Generator().manual_seed(20261018)
    current = torch.randn(2, 8, 6, generator=generator)
    goal = torch.randn(2, 8, 6, generator=generator)
    commands = torch.tensor([[4, 0, 1, 5], [4, 2, 5, 3]])
    parameters = torch.randint(0, 256, (2, 4, slots), generator=generator)
    rtg = torch.tensor([[4., 3., 2., 1.], [3., 2., 1., 0.]])
    lbp = torch.zeros(2, 4, 8, dtype=torch.bool)
    lbp[:, 0, 0] = True
    lbp[:, 2, 1:3] = True
    return current, goal, commands, parameters, rtg, scaffold_before_actions(lbp)


def test_paper_dimensions_and_explicit_adapter():
    native = ReACTConfig()
    assert (native.width, native.point_count, native.point_neighbors) == (256, 4096, 60)
    assert (native.fusion_layers, native.cross_attention_from) == (8, 2)
    assert (native.scaffold_layers, native.trajectory_layers) == (2, 4)
    assert native.parameter_slots == 2 and not native.use_current_state
    adapter = ReACTConfig.continuation()
    assert adapter.parameter_slots == 16 and adapter.use_current_state
    assert adapter.parameter_bins == 256 and adapter.command_count == 6


def test_dynamic_point_encoder_equivariant_and_trainable():
    torch.manual_seed(2)
    config = small_config()
    model = DGCNNEncoder(config)
    points = torch.randn(1, 8, 6)
    permutation = torch.tensor([3, 1, 5, 7, 6, 0, 2, 4])
    encoded = model(points)
    torch.testing.assert_close(model(points[:, permutation]), encoded[:, permutation], atol=2e-5, rtol=2e-5)
    encoded.square().mean().backward()
    assert model.edges[0].mlp[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("slots", [2, 16])
def test_shapes_loss_and_cpu_backward(slots):
    model = ReACTModel(small_config(slots))
    inputs = batch_inputs(slots)
    output = model(*inputs)
    assert output["command_logits"].shape == (2, 4, 6)
    assert output["parameter_logits"].shape == (2, 4, slots, 256)
    loss = model.loss(output, inputs[2], inputs[3])
    assert torch.isfinite(loss["loss"])
    loss["loss"].backward()
    assert model.point_encoder.edges[0].mlp[0].weight.grad.abs().sum() > 0
    assert model.rtg_embedding.weight.grad.abs().sum() > 0
    assert model.scaffold_attention.attention[0].in_proj_weight.grad.abs().sum() > 0


def test_teacher_forcing_cannot_read_own_or_future_actions():
    torch.manual_seed(3)
    model = ReACTModel(small_config()).eval()
    inputs = list(batch_inputs())
    first = model(*inputs)["command_logits"]
    inputs[2] = inputs[2].clone()
    inputs[3] = inputs[3].clone()
    inputs[2][:, 2] = (inputs[2][:, 2] + 1) % 6
    inputs[3][:, 2] = (inputs[3][:, 2] + 89) % 256
    second = model(*inputs)["command_logits"]
    # State at t=2 comes before a_2. Changing a_2 may only affect t>=3.
    torch.testing.assert_close(first[:, :3], second[:, :3], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(first[:, 3], second[:, 3])


def test_rtg_scaffold_and_task_hint_reach_prediction():
    torch.manual_seed(4)
    model = ReACTModel(small_config()).eval()
    inputs = list(batch_inputs())
    first = model(*inputs)
    changed = inputs.copy()
    changed[4] = changed[4] + 7
    assert not torch.allclose(first["command_logits"], model(*changed)["command_logits"])
    changed = inputs.copy()
    changed[5] = torch.zeros_like(changed[5])
    assert not torch.allclose(first["command_logits"][:, 1:], model(*changed)["command_logits"][:, 1:])
    no_hint = model(*inputs, task_tokens=torch.zeros(2, 24, dtype=torch.long))
    torch.testing.assert_close(first["command_logits"], no_hint["command_logits"])
    hint = torch.zeros(2, 24, dtype=torch.long)
    hint[:, 0] = 7
    assert not torch.allclose(first["command_logits"], model(*inputs, task_tokens=hint)["command_logits"])
    assert torch.count_nonzero(first["scaffold_embedding"][:, 0]) == 0


def test_lbp_slab_projection_signed_extrusion_and_exclusive_union():
    points = torch.tensor([[[0., 0., .5], [.5, .5, .5], [0., 0., 1.2],
                            [1., 0., 0.], [0., 0., -.05]]])
    contour = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]])
    origin = torch.zeros(1, 3)
    axis = torch.tensor([[0., 0., 1.]])
    args = dict(sketch_epsilon=.01, height_epsilon=.01)
    lbp = local_barrel_points(points, contour, origin, axis, torch.ones(1), **args)
    assert lbp.tolist() == [[True, False, False, True, False]]
    reflected = points.clone()
    reflected[..., 2] *= -1
    torch.testing.assert_close(
        local_barrel_points(reflected, contour, origin, axis, -torch.ones(1), **args), lbp)
    masks = torch.tensor([[[True, False], [False, True], [False, False]]])
    assert scaffold_before_actions(masks).tolist() == [[[False, False], [True, False], [True, True]]]


def test_dense_reward_and_offline_rtg_use_current_lbp():
    points = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]])
    torch.testing.assert_close(robust_alignment(points, points, .1), torch.tensor([2.]))
    reward = geometric_reward(points, points, torch.tensor([[True, False]]), torch.tensor([True]),
                               RewardConfig(step_penalty=.1, terminal_bonus=.7))
    torch.testing.assert_close(reward["reward"], torch.tensor([3.1]))
    far = points + 10
    reward_far = geometric_reward(far, points, torch.zeros(1, 2, dtype=torch.bool), torch.tensor([True]),
                                   RewardConfig(step_penalty=.1, terminal_bonus=.7))
    torch.testing.assert_close(reward_far["reward"], torch.tensor([-.1]))
    rtg = returns_to_go(torch.tensor([[1., 2., 3., 999.]]), torch.tensor([[True, True, True, False]]))
    torch.testing.assert_close(rtg, torch.tensor([[6., 5., 3., 0.]]))


def test_parameter_and_padding_masks_exclude_loss_terms():
    model = ReACTModel(small_config()).eval()
    inputs = batch_inputs()
    output = model(*inputs)
    padding = torch.tensor([[False, False, False, True], [False, False, False, True]])
    active = torch.ones_like(inputs[3], dtype=torch.bool)
    active[..., 8:] = False
    before = model.loss(output, inputs[2], inputs[3], active, padding)["loss"]
    changed = {key: value.clone() for key, value in output.items()}
    changed["parameter_logits"][..., 8:, :] = torch.randn_like(changed["parameter_logits"][..., 8:, :]) * 100
    changed["parameter_logits"][:, 3] *= 100
    changed["command_logits"][:, 3] *= 100
    after = model.loss(changed, inputs[2], inputs[3], active, padding)["loss"]
    torch.testing.assert_close(before, after)


def test_free_decode_accumulates_feedback_without_teacher_actions():
    torch.manual_seed(5)
    model = ReACTModel(small_config()).eval()
    with torch.no_grad():
        model.command_head.weight.zero_()
        model.command_head.bias.fill_(-10)
        model.command_head.bias[0] = 10
    current, goal, *_ = batch_inputs()
    observed_prefix_lengths = []

    def feedback(commands, parameters):
        observed_prefix_lengths.append(commands.shape[1])
        assert (commands == 0).all()
        assert parameters.shape == (2, commands.shape[1], 16)
        lbp = torch.zeros(2, 8, dtype=torch.bool)
        lbp[:, commands.shape[1] - 1] = True
        return {"lbp_mask": lbp, "reward": torch.full((2,), .25)}

    parameter_mask = torch.zeros(6, 16, dtype=torch.bool)
    parameter_mask[0, :2] = True
    result = model.generate(current, goal, initial_return=torch.full((2,), 3.),
                            feedback_fn=feedback, max_new_tokens=3,
                            parameter_mask_by_command=parameter_mask)
    assert result["commands"].shape == (2, 3)
    assert result["parameters"].shape == (2, 3, 16)
    assert (result["parameters"][..., 2:] == -1).all()
    assert result["lengths"].tolist() == [3, 3]
    assert observed_prefix_lengths == [1, 2, 3]
    assert result["scaffold_mask"].sum(1).tolist() == [3, 3]
    torch.testing.assert_close(result["remaining_return"], torch.tensor([2.25, 2.25]))
    assert result["metadata"]["feedback_calls"] == 3
    assert result["condition_embedding"].shape == (2, 24)
    with pytest.raises(ValueError, match="feedback"):
        model.sample(current, goal, initial_return=torch.ones(2), max_new_tokens=1)


def test_free_decode_stops_on_predicted_ext_and_static_is_explicit():
    model = ReACTModel(small_config()).eval()
    with torch.no_grad():
        model.command_head.weight.zero_()
        model.command_head.bias.fill_(-10)
        model.command_head.bias[5] = 10
    current, goal, *_ = batch_inputs()
    result = model.sample(current, goal, initial_return=torch.ones(2), max_new_tokens=4,
                          stop_command_ids=(3, 5), diagnostic_static_scaffold=True)
    assert result["commands"].tolist() == [[5], [5]]
    assert result["lengths"].tolist() == [1, 1]
    assert result["metadata"]["diagnostic_static_scaffold"]
    assert result["metadata"]["feedback_calls"] == 0
