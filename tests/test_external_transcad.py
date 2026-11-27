"""TransCAD mechanisms and reduced CPU training/free-decoding checks."""

import copy
import inspect

import numpy as np
import pytest
import torch
from torch import nn

from external_baselines.transcad import EOS, EXTRUSION, LOOP, TransCAD, TransCADConfig
from external_baselines.transcad.codec import NativeSequence, from_deepcad, to_deepcad
from external_baselines.transcad.pointnet import (
    PointNetPlusPlus, farthest_point_sample, index_points, radius_group,
)


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def dc_row(command, **args):
    slots = dict(x=1, y=2, alpha=3, flag=4, r=5)
    row = np.full(17, -1.0)
    row[0] = command
    for key, value in args.items():
        row[slots[key]] = value
    return row


def sample_vector(alpha=128, flag=1):
    extension = dc_row(5)
    extension[6:] = [128, 128, 128, 128, 128, 128, 120, 10, 128, 1, 0]
    return np.stack((dc_row(4), dc_row(1, x=146, y=128, alpha=alpha, flag=flag),
                     dc_row(0, x=110, y=128), dc_row(4),
                     dc_row(2, x=128, y=128, r=8), extension, dc_row(3)))


def tiny_batch():
    torch.manual_seed(19)
    config = TransCADConfig.smoke()
    native = from_deepcad(sample_vector(), max_steps=config.max_steps,
                          max_primitives=config.max_primitives)
    targets = {key: value.unsqueeze(0) for key, value in native.targets().items()}
    current = torch.rand(1, 24, 3) * 0.5
    goal = torch.rand(1, 24, 3) * 0.5
    task = torch.tensor([[2, 5, 0, 0]])
    return TransCAD(config), current, goal, task, targets


@pytest.mark.parametrize("alpha,flag", [(64, 0), (64, 1), (128, 0), (128, 1), (192, 0), (192, 1)])
def test_native_roundtrip_circle_arc_multiple_loops_and_all_ext_slots(alpha, flag):
    source = sample_vector(alpha, flag)
    native = from_deepcad(source, max_steps=5, max_primitives=4)
    np.testing.assert_array_equal(native.types, [LOOP, LOOP, EXTRUSION, EOS, EOS])
    np.testing.assert_array_equal(native.loop_coords[1, 0], [120, 128, 136, 128, 120, 128])
    # Endpoints are shared cyclically; dummy line midpoints do not masquerade as arc points.
    np.testing.assert_array_equal(native.loop_coords[0, :2, :2],
                                  np.roll(native.loop_coords[0, :2, 4:], 1, axis=0))
    assert (native.loop_coords[0, 1, 2:4] == -1).all()
    np.testing.assert_allclose(to_deepcad(native), source, atol=1e-9)
    assert native.targets()["loop_coords"].shape == (5, 4, 6)


def test_codec_rejects_overflow_and_out_of_domain_without_clipping():
    with pytest.raises(ValueError, match="capacity"):
        from_deepcad(sample_vector(), max_steps=3)
    native = from_deepcad(sample_vector(), max_steps=5)
    native.loop_coords[1, 0, 0] = -2
    with pytest.raises(ValueError, match="outside"):
        native.targets()
    native = from_deepcad(sample_vector(), max_steps=5)
    native.types[:] = EXTRUSION
    with pytest.raises(ValueError, match="EOS"):
        to_deepcad(native)


@pytest.mark.parametrize("coordinate", range(6))
@pytest.mark.parametrize("explicit_kinds", [False, True])
def test_codec_rejects_dummy_coordinates_inside_a_circle(coordinate, explicit_kinds):
    native = from_deepcad(sample_vector(), max_steps=5)
    # A partly dummy midpoint used to be projected into a valid native circle,
    # which then passed the common executor's input validation.
    native.loop_coords[1, 0, coordinate] = -1
    if not explicit_kinds:
        native.primitive_kinds = None
    with pytest.raises(ValueError, match="dummy coordinate"):
        to_deepcad(native)


@pytest.mark.parametrize("coordinate", [0, 1, 2, 3, 4, 5])
def test_codec_rejects_dummy_coordinates_inside_an_arc(coordinate):
    native = from_deepcad(sample_vector(), max_steps=5)
    native.loop_coords[0, 0, coordinate] = -1
    with pytest.raises(ValueError, match="dummy coordinate"):
        to_deepcad(native)


def test_codec_rejects_line_midpoint_that_disagrees_with_inferred_kind():
    native = from_deepcad(sample_vector(), max_steps=5)
    native.loop_coords[0, 1, 2] = 128
    with pytest.raises(ValueError, match="line midpoint must be fully dummy"):
        to_deepcad(native)


def test_codec_allows_full_primitive_capacity_without_a_dummy_stop():
    native = from_deepcad(sample_vector(), max_steps=5, max_primitives=2)
    assert (native.primitive_kinds[0] >= 0).all()
    np.testing.assert_allclose(to_deepcad(native), sample_vector(), atol=1e-9)


def test_fps_and_ball_grouping_retain_actual_local_neighborhoods():
    xyz = torch.tensor([[[0.0, 0, 0], [0.05, 0, 0], [1.0, 0, 0], [2.0, 0, 0]]])
    indices = farthest_point_sample(xyz, 3)
    assert indices.tolist() == [[0, 3, 2]]
    assert farthest_point_sample(xyz, 10).tolist() == [[0, 1, 2, 3]]
    centers = index_points(xyz, indices)
    grouped = radius_group(xyz, centers, 0.1, 4)
    neighbors = index_points(xyz, grouped)
    assert ((neighbors - centers.unsqueeze(-2)).norm(dim=-1) <= 0.1).all()
    assert set(grouped[0, 0].tolist()) == {0, 1}
    assert grouped[0, 1].tolist() == [3, 3, 3, 3]


def test_paper_defaults_and_four_layer_refiner_are_preserved():
    config = TransCADConfig()
    assert (config.d_model, config.heads, config.decoder_layers, config.feedforward) == (256, 8, 4, 512)
    assert config.npoints == (512, 256, 128, 16)
    model, _, _, _, _ = tiny_batch()
    assert len(model.point_encoder.stages) == 4
    assert sum(isinstance(layer, nn.Linear) for layer in model.loop_refiner) == 4
    assert not any(isinstance(layer, nn.Tanh) for layer in model.loop_refiner)


def test_pointcloud_and_task_conditioning_are_trainable_and_independent():
    model, current, goal, task, _ = tiny_batch()
    model.eval()
    memory, embedding = model.encode_condition(current, goal, task)
    assert memory.shape == (1, 4, 32)
    assert embedding.shape == (1, 32)
    # Normals can be supplied explicitly; xyz-only has the PCA preprocessing path.
    explicit = torch.cat((current, torch.ones_like(current)), -1)
    assert model.point_encoder(explicit).shape == (1, 2, 32)
    assert not torch.allclose(embedding, model.encode_condition(current + 0.2, goal, task)[1])
    assert not torch.allclose(embedding, model.encode_condition(current, goal, torch.zeros_like(task))[1])
    assert not torch.allclose(memory, model.encode_condition(goal, current, task)[0])


def test_loop_queries_attend_jointly_to_routed_loop_features_and_refiner_gets_probabilities():
    model, current, goal, task, targets = tiny_batch()
    seen = {}
    def decoder_hook(_module, inputs):
        seen["queries"] = inputs[0].shape
        seen["memory"] = inputs[1].shape
    def refiner_hook(_module, inputs):
        seen["refiner"] = inputs[0].detach()
    handles = [model.loop_decoder.register_forward_pre_hook(decoder_hook),
               model.loop_refiner.register_forward_pre_hook(refiner_hook)]
    output = model(current, goal, task_tokens=task, target_types=targets["types"])
    for handle in handles:
        handle.remove()
    assert seen["queries"] == (1, 8, 32)
    assert seen["memory"] == (1, 2, 32)
    assert output["loop_logits"].shape == (1, 5, 4, 6, 257)
    assert output["extrusion_logits"].shape == (1, 5, 11, 256)
    probabilities = seen["refiner"][..., 32:].reshape(2, 4, 6, 257)
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(2, 4, 6))
    losses = model.loss(output, targets)
    losses["refiner_loss"].backward()
    assert model.loop_classifier.weight.grad.abs().sum() > 0
    assert next(model.point_encoder.parameters()).grad.abs().sum() > 0


def test_losses_mask_inactive_parameters_and_dummy_regression_and_handle_empty_branches():
    model, current, goal, task, targets = tiny_batch()
    output = model(current, goal, task_tokens=task, target_types=targets["types"])
    baseline = model.loss(output, targets)
    changed = copy.deepcopy(targets)
    changed["loop_coords"][:, 2:] = -999
    changed["loop_coords_float"][targets["loop_coords"] == -1] = 100000
    changed["extrusion_params"][:, :2] = -999
    changed["extrusion_params"][:, 3:] = -999
    for key, value in model.loss(output, changed).items():
        torch.testing.assert_close(value, baseline[key])
    empty = {key: value.clone() for key, value in targets.items()}
    empty["types"].fill_(EOS)
    output = model(current, goal, target_types=empty["types"])
    losses = model.loss(output, empty)
    assert torch.isfinite(losses["loss"])
    for key in ("loop_loss", "extrusion_loss", "refiner_loss"):
        assert losses[key].item() == 0


def test_cpu_training_update_and_free_sampling_do_not_accept_ground_truth():
    model, current, goal, task, targets = tiny_batch()
    before = model.loop_refiner[-1].weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    outputs = model(current, goal, task_tokens=task, target_types=targets["types"])
    losses = model.loss(outputs, targets)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    optimizer.step()
    assert not torch.equal(before, model.loop_refiner[-1].weight)
    assert "target_types" not in inspect.signature(model.sample).parameters
    assert "targets" not in inspect.signature(model.sample).parameters
    first = model.sample(current, goal, task_tokens=task)
    second = model.sample(current, goal, task_tokens=task)
    assert model.training
    for key in first:
        torch.testing.assert_close(first[key], second[key])
    assert first["types"].shape == (1, 5)
    assert first["loop_coords"].shape == (1, 5, 4, 6)


def test_refiner_uses_normalized_mse_and_unrestricted_offsets_in_bin_unit_output():
    model, current, goal, _, targets = tiny_batch()
    with torch.no_grad():
        model.loop_refiner[-1].weight.zero_()
        model.loop_refiner[-1].bias.fill_(2.0)
    output = model(current, goal, target_types=targets["types"])
    loop = targets["types"] == LOOP
    offsets = output["loop_offsets"][loop]
    torch.testing.assert_close(offsets, torch.full_like(offsets, 510.0))
    valid = targets["loop_coords"][loop] >= 0
    desired = (targets["loop_coords_float"][loop] - output["loop_coords_quantized"][loop]) / 255
    expected = ((2.0 - desired[valid]) ** 2).mean()
    torch.testing.assert_close(model.loss(output, targets)["refiner_loss"], expected)


def test_free_sampling_routes_from_predicted_high_level_types():
    model, current, goal, _, _ = tiny_batch()
    class FixedTypes(nn.Module):
        def forward(self, high):
            logits = high.new_full((*high.shape[:2], 3), -100.0)
            ids = torch.tensor([LOOP, EXTRUSION, EOS, LOOP, EXTRUSION], device=high.device)
            return logits.scatter(-1, ids[None, :, None].expand(high.shape[0], -1, 1), 100.0)
    model.type_head = FixedTypes()
    sampled = model.sample(current, goal)
    assert sampled["types"].tolist() == [[LOOP, EXTRUSION, EOS, EOS, EOS]]
    assert (sampled["extrusion_params"][:, [0, 2, 3, 4]] == -1).all()
    assert (sampled["loop_coords"][:, 1:] == -1).all()
    with pytest.raises(TypeError):
        model.sample(current, goal, target_types=torch.zeros(1, 5, dtype=torch.long))
