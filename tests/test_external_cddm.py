"""Check CDDM's Markov posterior, heterogeneous kernels and conditioning."""
import pytest
import torch
import ast
from pathlib import Path
import numpy as np

from external_baselines.cddm import CDDMConfig, CascadedDiscreteDiffusion
from external_baselines.cddm.diffusion import (DiscreteChain, base_kernel, late_schedule,
                                               layoutdiffusion_type_schedule, transition_matrix)
from external_baselines.cddm.model import (pack_parameters, unpack_parameters, local_attention_mask,
                                         ParameterCapacityError)
from external_baselines.native_codec import RepresentationError
import external_baselines.cddm.model as cddm_model


@pytest.fixture(autouse=True)
def bounded_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("kind", ["coordinate", "dimension", "boolean"])
def test_transition_stochastic_absorbing_and_terminal(kind):
    prior = [0.7, 0.3, 0, 0, 0, 0, 0, 0]
    base = base_kernel(kind, 8, prior=prior)
    valid = torch.arange(8) < 2 if kind == "boolean" else None
    alpha, gamma = late_schedule(7)
    chain = DiscreteChain(base, alpha, gamma, valid=valid)
    assert chain.transitions.min() >= 0
    torch.testing.assert_close(chain.transitions.sum(-1), torch.ones(7, 9))
    torch.testing.assert_close(chain.cumulative.sum(-1), torch.ones(8, 9))
    assert torch.equal(chain.transitions[:, 8, :8], torch.zeros(7, 8))
    assert (chain.transitions[:, 8, 8] == 1).all()
    assert (chain.cumulative[-1, :, 8] == 1).all()
    if kind == "boolean":
        assert (chain.transitions[:, :8, 2:8] == 0).all()
        step = transition_matrix(base, .8, .1, valid=valid)
        torch.testing.assert_close(step[5, :2], torch.tensor([.63, .27], dtype=torch.float64))


def test_kernel_geometry_and_scale_invariance():
    coordinate = base_kernel("coordinate", 64)
    assert coordinate[30, 31] > coordinate[30, 40]
    scale = base_kernel("dimension", 64)
    torch.testing.assert_close(scale[9, 19] / scale[9, 9], scale[19, 39] / scale[19, 19])
    assert not torch.allclose(coordinate, scale)


@pytest.mark.parametrize("steps", [100, 200])
def test_layoutdiffusion_schedule_matches_verified_official_function(steps):
    # Import only the pure schedule function from the preserved MIT source;
    # the external training code and its optional dependencies never execute.
    reference = Path(__file__).parents[1] / "external_baselines/cddm/reference/discrete_diffusion.py.txt"
    syntax = ast.parse(reference.read_text())
    function = next(node for node in syntax.body if isinstance(node, ast.FunctionDef)
                    and node.name == "alpha_schedule")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(reference), "exec"), namespace)
    original = namespace["alpha_schedule"](steps, matrix_policy=1, type_classes=6)
    alpha, gamma = layoutdiffusion_type_schedule(steps)
    torch.testing.assert_close(alpha, torch.from_numpy(original[1]), rtol=1e-10, atol=1e-14)
    torch.testing.assert_close(gamma, torch.from_numpy(original[5]), rtol=1e-10, atol=1e-14)
    torch.testing.assert_close(1 - (1 - gamma).prod(), torch.tensor(.9998, dtype=torch.float64))
    assert gamma[:steps * 4 // 5].max() < .00001


def test_exact_bayes_posterior_and_x0_mixture():
    chain = DiscreteChain(base_kernel("dimension", 4), [.7, .6, .5], [.1, .2, 1.])
    prior = torch.tensor([[.1, .2, .3, .4]])
    for t in (1, 2, 3):
        for observed in range(5):
            if (chain.cumulative[t, :4, observed] == 0).all():
                continue
            conditional = []
            for clean in range(4):
                unnormalized = chain.cumulative[t - 1, clean] * chain.transitions[t - 1, :, observed]
                conditional.append(unnormalized / unnormalized.sum())
            expected = (torch.stack(conditional) * prior.T).sum(0)
            actual = chain.reverse_probs(prior, torch.tensor([observed]), torch.tensor([t]))[0]
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    clean = torch.tensor([0, 1, 2, 3])
    posterior = chain.posterior(clean, torch.full_like(clean, 4), torch.full_like(clean, 3))
    torch.testing.assert_close(posterior.sum(-1), torch.ones(4))


def test_forward_sampler_matches_cumulative_probabilities():
    chain = DiscreteChain(base_kernel("coordinate", 4), [.7, .6], [.1, 1.])
    samples = chain.q_sample(torch.zeros(20000, dtype=torch.long),
                             torch.ones(20000, dtype=torch.long), generator=torch.Generator().manual_seed(123))
    empirical = torch.bincount(samples, minlength=5).float() / len(samples)
    torch.testing.assert_close(empirical, chain.cumulative[1, 0], atol=.012, rtol=0)


def native_batch():
    commands = torch.tensor([[4, 2, 5, 3], [4, 1, 5, 3]])
    parameters = torch.full((2, 4, 16), -1)
    parameters[0, 1, [0, 1, 4]] = torch.tensor([128, 128, 20])
    parameters[1, 1, :4] = torch.tensor([100, 120, 80, 1])
    parameters[:, 2, 5:] = torch.tensor([128, 128, 128, 128, 128, 128, 20, 50, 0, 2, 1])
    return commands, parameters


def test_native_mask_flatten_roundtrip_and_command_instance_locality():
    commands, parameters = native_batch()
    packed = pack_parameters(commands, parameters)
    assert packed.mask.sum(1).tolist() == [14, 15]
    assert packed.values[packed.mask].min() >= 0
    torch.testing.assert_close(unpack_parameters(packed, packed.values, 4), parameters)
    local = local_attention_mask(torch.tensor([[0, 0, 1, 1, 2]]))
    assert not local[0, 0, 1] and local[0, 0, 2]
    repeated = pack_parameters(torch.tensor([[0, 0]]))
    assert local_attention_mask(repeated.command_indices)[0, 0, 2]


@pytest.fixture
def small_model():
    torch.manual_seed(13)
    return CascadedDiscreteDiffusion(CDDMConfig(hidden_dim=32, heads=4,
        command_layers=1, parameter_layers=1, diffusion_steps=3,
        max_commands=8, max_parameters=88, dropout=0))


def test_loss_backward_reaches_both_conditions_and_both_stages(small_model):
    commands, parameters = native_batch()
    current = torch.randn(2, 16, 3, requires_grad=True)
    goal = torch.randn(2, 20, 3, requires_grad=True)
    result = small_model.loss(commands, parameters, current, goal, times=torch.tensor([1, 3]),
                              task_tokens=torch.tensor([[1, 2, 0], [2, 4, 0]]))
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert current.grad.abs().sum() > 0 and goal.grad.abs().sum() > 0
    assert small_model.command_head.weight.grad.abs().sum() > 0
    assert small_model.parameter_head.weight.grad.abs().sum() > 0
    assert small_model.task_embedding.weight.grad.abs().sum() > 0
    assert small_model.parameter_blocks[0].local_attention.in_proj_weight.grad.abs().sum() > 0


def test_inactive_parameters_cannot_enter_loss_and_active_invalid_rejected(small_model):
    commands, parameters = native_batch()
    current, goal = torch.randn(2, 12, 3), torch.randn(2, 12, 3)
    original = small_model.loss(commands, parameters, current, goal, times=torch.ones(2, dtype=torch.long),
                                generator=torch.Generator().manual_seed(19))
    changed = parameters.clone()
    changed[parameters == -1] = 9999
    modified = small_model.loss(commands, changed, current, goal, times=torch.ones(2, dtype=torch.long),
                                generator=torch.Generator().manual_seed(19))
    torch.testing.assert_close(original["loss"], modified["loss"], rtol=0, atol=0)
    changed[0, 2, 14] = 4
    with pytest.raises(ValueError, match="boolean"):
        small_model.loss(commands, changed, current, goal)


def test_pointnet_permutation_invariance_and_current_goal_effect(small_model):
    current, goal = torch.randn(2, 10, 3), torch.randn(2, 14, 3)
    tokens, embedding = small_model.encode_condition(current, goal)
    permuted = small_model.encode_condition(current.flip(1), goal.flip(1))
    torch.testing.assert_close(tokens, permuted[0])
    torch.testing.assert_close(embedding, permuted[1])
    assert not torch.allclose(tokens, small_model.encode_condition(current + 2, goal)[0])
    assert not torch.allclose(embedding, small_model.encode_condition(current, goal + 2)[1])
    commands = torch.tensor([[4, 0, 3], [4, 0, 3]])
    times = torch.ones(2, dtype=torch.long)
    logits = small_model.command_logits(commands, times, tokens)[0]
    assert not torch.allclose(logits, small_model.command_logits(commands, times, tokens + .5)[0])
    packed = pack_parameters(commands)
    noisy = torch.zeros_like(packed.values)
    parameter_logits = small_model.parameter_logits(noisy, times, commands, packed, embedding)
    assert not torch.allclose(parameter_logits,
                             small_model.parameter_logits(noisy, times, commands, packed, embedding + .5))
    blank = small_model.encode_condition(current, goal, torch.zeros(2, 3, dtype=torch.long))
    torch.testing.assert_close(blank[1], embedding)


def test_free_sample_native_ranges_boolean_validity_and_no_absorbing(small_model):
    small_model.eval()
    result = small_model.sample(torch.randn(2, 12, 3), torch.randn(2, 12, 3),
                                max_commands=4, generator=torch.Generator().manual_seed(21))
    assert result["commands"].shape == (2, 4)
    assert ((result["commands"] >= 0) & (result["commands"] <= 5)).all()
    packed = pack_parameters(result["commands"], result["parameters"])
    assert (packed.values[packed.mask] >= 0).all()
    assert (packed.values[packed.mask] < 256).all()
    for kind, size in ((2, 2), (3, 4), (4, 3)):
        assert (packed.values[packed.mask & (packed.kinds == kind)] < size).all()
    assert result["condition_embedding"].shape == (2, 32)


def test_train_prior_counts_and_no_implicit_boolean_smoothing():
    commands, parameters = native_batch()
    priors = CascadedDiscreteDiffusion.estimate_boolean_priors(commands, parameters)
    assert priors["2"] == [0., 1.]
    assert priors["3"] == [0., 0., 2., 0.]
    assert priors["4"] == [0., 2., 0.]


@pytest.mark.parametrize("with_eos", [False, True])
def test_sample_capacity_failure_keeps_raw_tokens_and_never_starts_parameter_stage(monkeypatch, with_eos):
    model = CascadedDiscreteDiffusion(CDDMConfig(hidden_dim=32, heads=4,
        command_layers=1, parameter_layers=1, diffusion_steps=2, dropout=0))
    raw = torch.full((1, 60), 5, dtype=torch.long)
    if with_eos:
        raw[0, 26] = 3  # 26 EXT = 286 active arguments; suffix remains raw EXT.
    expected_count = 286 if with_eos else 660
    monkeypatch.setattr(model.command_chain, "reverse_sample", lambda *args, **kwargs: raw.clone())
    monkeypatch.setattr(model, "parameter_logits", lambda *args, **kwargs:
                        pytest.fail("over-capacity commands must not start parameter diffusion"))
    with pytest.raises(RepresentationError) as caught:
        model.sample(torch.randn(1, 12, 3), torch.randn(1, 12, 3))
    assert type(caught.value).__name__ == "RepresentationError"
    assert isinstance(caught.value.__cause__, ParameterCapacityError)
    prediction = caught.value.raw_prediction
    torch.testing.assert_close(prediction["raw_commands"], raw)
    assert prediction["raw_commands"].data_ptr() != raw.data_ptr()
    processed = raw.clone()
    if with_eos:
        processed[0, 26:] = 3
    torch.testing.assert_close(prediction["commands"], processed)
    assert prediction["parameters"] is None
    assert prediction["parameter_phase_started"] is False
    assert prediction["effective_parameter_count"] == expected_count
    assert prediction["capacity"] == 280


def test_training_capacity_error_stays_typed_value_error(small_model):
    small_model.config.max_parameters = 87
    commands = torch.full((1, 8), 5, dtype=torch.long)
    parameters = torch.zeros(1, 8, 16, dtype=torch.long)
    with pytest.raises(ParameterCapacityError) as caught:
        small_model.loss(commands, parameters, torch.randn(1, 12, 3), torch.randn(1, 12, 3))
    assert isinstance(caught.value, ValueError)
    assert not isinstance(caught.value, RepresentationError)
    assert not hasattr(caught.value, "raw_prediction")
    assert caught.value.effective_parameter_count == 88
    assert caught.value.capacity == 87


@pytest.mark.parametrize("failure", [ValueError("invalid token shape"), torch.OutOfMemoryError("allocation failed")])
def test_sampling_does_not_reclassify_noncapacity_failures(small_model, monkeypatch, failure):
    def fail_pack(*args, **kwargs):
        raise failure
    monkeypatch.setattr(cddm_model, "pack_parameters", fail_pack)
    with pytest.raises(type(failure)) as caught:
        small_model.sample(torch.randn(1, 12, 3), torch.randn(1, 12, 3))
    assert caught.value is failure
    assert not hasattr(caught.value, "raw_prediction")
