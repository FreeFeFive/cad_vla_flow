"""Small contract tests for discrete Q post-training."""
import torch
import pytest

from minimal_cad.discrete_rl import (
    DISCRETE_FIELDS,
    DiscreteQCritic,
    candidate_log_probability,
    candidate_state,
    discrete_candidate_rewards,
    generate_discrete_candidates,
    generate_structured_candidates,
    structured_candidate_log_probability,
    q_losses,
    q_selection_metrics,
    select_q_indices,
)
from minimal_cad.model import MinimalCADModel, ModelConfig


def _fixture():
    profile = {"schema": "cad_vla_flow.profile_geometry_fsq.v1",
               "slot_kinds": ["signed"] * 4 + ["positive"], "bin_count": 64,
               "max_normalized_magnitude": 4., "latent_contraction": .999755859375}
    distance = {"schema": "cad_vla_flow.ordered_magnitude_fsq.v1", "bin_count": 64,
                "max_magnitude_ratio": 32., "latent_contraction": .999755859375}
    model = MinimalCADModel(ModelConfig(memory_dim=24, hidden_dim=24, num_heads=6,
                                       max_profiles=1, max_loops=1, max_curves=3),
                            profile, distance)
    features = {
        "memory": torch.randn(2, 9, 24),
        "memory_mask": torch.tensor([[True] * 7 + [False] * 2] * 2),
        "entities": torch.randn(2, 3, 24),
        "entity_mask": torch.tensor([[True, True, False]] * 2),
        "pointer_mask": torch.tensor([[True, True, False]] * 2),
        "scale": torch.tensor([10., 20.]),
    }
    return model, features


def test_candidate_contract_and_reward():
    torch.manual_seed(4)
    model, features = _fixture()
    output = model(features)
    actions = generate_discrete_candidates(output, candidates=8)
    assert actions["operation"].shape == (2, 8)
    assert actions["profile_codes"].shape[0:2] == (2, 8)
    target = {key: value.clone() for key, value in output["pred"].items()
              if key in set(DISCRETE_FIELDS) | {"profile_active_mask"}}
    reward = discrete_candidate_rewards(actions, target)
    assert reward["reward"].shape == (2, 8)
    assert reward["complete"][:, 0].all()
    assert torch.isfinite(reward["reward"]).all()


def test_q_and_actor_log_probability_are_finite():
    torch.manual_seed(5)
    model, features = _fixture()
    output = model(features)
    actions = generate_discrete_candidates(output, candidates=4)
    state = candidate_state(output, features)
    critic = DiscreteQCritic(48, 24, memory_entities=3, config=model.config)
    q = critic(state, actions)
    rewards = discrete_candidate_rewards(actions,
        {key: value.clone() for key, value in output["pred"].items()
         if key in set(DISCRETE_FIELDS) | {"profile_active_mask"}})["reward"]
    loss, _ = q_losses(q, rewards)
    assert q.shape == (2, 4)
    assert float(q.min()) >= 0.0 and float(q.max()) <= 1.0
    assert torch.isfinite(loss)
    assert torch.isfinite(candidate_log_probability(output, actions)).all()
    loss.backward()
    assert any(parameter.grad is not None for parameter in critic.parameters())


def test_structured_candidates_follow_operation_topk_and_score_finitely():
    torch.manual_seed(9)
    model, features = _fixture()
    output = model(features)
    actions = generate_structured_candidates(
        output, model, features, candidates=4, operation_topk=4)
    expected = output["logits"]["operation"].topk(4, dim=-1).indices
    assert torch.equal(actions["operation"], expected)
    logprob = structured_candidate_log_probability(model, features, actions)
    assert logprob.shape == (2, 4)
    assert torch.isfinite(logprob).all()


def test_q_selection_metrics_excludes_reward_ties_and_reports_regret():
    rewards = torch.tensor([[1.0, 0.5, 0.5], [0.2, 0.8, 0.4]])
    q_values = torch.tensor([[0.9, 0.2, 0.1], [0.1, 0.7, 0.3]])
    metrics = q_selection_metrics(q_values, rewards)
    assert metrics["q_selected_best_reward_rate"] == 1.0
    assert metrics["q_selection_regret_mean"] == 0.0
    assert metrics["q_selected_vs_baseline_reward_delta"] == pytest.approx(0.30)
    assert metrics["q_pairwise_accuracy"] == 1.0
    assert metrics["q_pairwise_comparable_pairs"] == 10


def test_q_selection_metrics_detects_wrong_selection():
    rewards = torch.tensor([[1.0, 0.0]])
    q_values = torch.tensor([[0.0, 1.0]])
    metrics = q_selection_metrics(q_values, rewards)
    assert metrics["q_selected_best_reward_rate"] == 0.0
    assert metrics["q_selection_regret_mean"] == 1.0
    assert metrics["q_pairwise_accuracy"] == 0.0


def test_q_selection_gate_falls_back_to_baseline_for_small_gain():
    q_values = torch.tensor([[0.60, 0.64, 0.62], [0.40, 0.52, 0.45]])
    assert torch.equal(select_q_indices(q_values, min_q_gain=0.05),
                       torch.tensor([0, 1]))
    metrics = q_selection_metrics(q_values, torch.tensor([[0.60, 0.82, 0.70],
                                                          [0.60, 0.55, 0.50]]),
                                  select_q_indices(q_values, min_q_gain=0.05))
    assert metrics["q_baseline_fallback_rate"] == 0.5


def test_q_selection_gate_supports_absolute_confidence_floor():
    q_values = torch.tensor([[0.60, 0.72, 0.71], [0.40, 0.52, 0.51]])
    assert torch.equal(select_q_indices(q_values, min_q_gain=0.05, min_q_value=0.70),
                       torch.tensor([1, 0]))
