"""Discrete-action post-training utilities for the autonomous v3 actor.

This module deliberately excludes continuous Profile/Distance Flow residuals.
The critic scores a complete discrete action assembled from the frozen actor's
candidate heads.  The actor update, when explicitly enabled, is a small
advantage-weighted behavior-cloning step with a supervised anchor.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F

from .metrics import prediction_validity, topology_matches
from .quantizer import topology_masks


DISCRETE_FIELDS = (
    "operation", "pointer", "extent", "direction", "distance_code",
    "profile_count", "loop_count", "loop_is_outer", "curve_count",
    "curve_type", "curve_normal_sign", "profile_codes",
)


def _topk(logits: torch.Tensor, k: int) -> torch.Tensor:
    return logits.topk(min(k, logits.shape[-1]), dim=-1).indices


def _copy_action(pred: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copy only discrete predictions and the masks needed by the critic."""
    required = set(DISCRETE_FIELDS) | {"profile_active_mask"}
    missing = required - pred.keys()
    if missing:
        raise ValueError(f"actor prediction is missing discrete fields: {sorted(missing)}")
    return {name: value.clone() for name, value in pred.items() if name in required}


def _replace(action: dict[str, torch.Tensor], name: str, value: torch.Tensor) -> None:
    action[name] = value.clone()


def _refresh_profile_mask(action: dict[str, torch.Tensor]) -> None:
    """Keep profile scalar activity consistent after a topology mutation."""
    topology = {name: action[name] for name in
                ("profile_count", "loop_count", "curve_count", "curve_type")}
    active = topology_masks(topology)["geometry"]
    action["profile_active_mask"] = active
    action["profile_codes"] = action["profile_codes"].masked_fill(~active, 0)


def _least_confident_slot(logits: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Return the active slot with the smallest top-1/top-2 logit margin."""
    flat_logits = logits.reshape(logits.shape[0], -1, logits.shape[-1])
    flat_active = active.reshape(active.shape[0], -1).bool()
    if flat_logits.shape[1] != flat_active.shape[1]:
        raise ValueError("candidate slot logits and activity mask have incompatible shapes")
    top2 = flat_logits.topk(min(2, flat_logits.shape[-1]), dim=-1).values
    if top2.shape[-1] == 1:
        uncertainty = torch.zeros_like(top2[..., 0])
    else:
        uncertainty = top2[..., 0] - top2[..., 1]
    uncertainty = uncertainty.masked_fill(~flat_active, float("inf"))
    # A missing active slot is represented by zero; its replacement is ignored
    # by the caller and the baseline action remains unchanged.
    slot = uncertainty.argmin(-1)
    return slot


def generate_discrete_candidates(output: dict, *, candidates: int = 8) -> dict[str, torch.Tensor]:
    """Generate bounded hard-negative candidates from actor logits.

    Candidate zero is the free actor prediction.  Remaining slots change one
    discrete field at a time, which makes the reward diagnostic and avoids a
    combinatorial product of independent Top-K heads.  Continuous Flow values
    are intentionally absent from the returned action.
    """
    if not 2 <= candidates <= 8:
        raise ValueError("candidates must be in [2, 8]")
    pred = output["pred"]
    logits = output["logits"]
    baseline = _copy_action(pred)
    batch = pred["operation"].shape[0]
    variants = [baseline]

    # These fields are the high-value cascade decisions.  Profile/Distance
    # Flow residuals are not represented here and cannot be optimized by RL.
    specs = (
        ("operation", "operation", 1),
        ("pointer", "pointer", 1),
        ("extent", "extent", 1),
        ("direction", "direction", 1),
        ("distance_code", "distance_code", 1),
        ("profile_codes", "profile_codes", 1),
        ("curve_type", "curve_type", 1),
    )
    for source, name, rank in specs[:candidates - 1]:
        if source not in logits:
            continue
        ranked = _topk(logits[source], max(2, rank + 1))
        if name == "profile_codes":
            active = pred["profile_active_mask"].bool()
            # Replace the least-confident active scalar slot.  Previously the
            # first slot was always changed, which made the candidate pool
            # blind to later Profile FSQ errors in multi-curve sketches.
            flat_active = active.reshape(batch, -1)
            selected_logits = logits[source].reshape(batch, -1, logits[source].shape[-1])
            slot = _least_confident_slot(selected_logits, active)
            values = pred["profile_codes"].clone().reshape(batch, -1)
            code = selected_logits[torch.arange(batch, device=values.device), slot]
            replacement = _topk(code, max(2, rank + 1))[:, rank]
            values[torch.arange(batch, device=values.device), slot] = torch.where(
                flat_active.gather(1, slot[:, None]).squeeze(1), replacement,
                values[torch.arange(batch, device=values.device), slot],
            )
            values = values.reshape_as(pred["profile_codes"])
        elif name == "curve_type":
            curve_active = topology_masks({field: pred[field] for field in
                                           ("profile_count", "loop_count", "curve_count", "curve_type")})["curve"]
            flat_active = curve_active.reshape(batch, -1)
            selected_logits = logits[source].reshape(batch, -1, logits[source].shape[-1])
            slot = _least_confident_slot(selected_logits, curve_active)
            values = pred["curve_type"].clone().reshape(batch, -1)
            replacement = _topk(
                selected_logits[torch.arange(batch, device=values.device), slot],
                max(2, rank + 1),
            )[:, rank]
            values[torch.arange(batch, device=values.device), slot] = torch.where(
                flat_active.gather(1, slot[:, None]).squeeze(1), replacement,
                values[torch.arange(batch, device=values.device), slot],
            )
            values = values.reshape_as(pred["curve_type"])
        else:
            values = ranked[:, rank]
        action = _copy_action(pred)
        _replace(action, name, values)
        if name == "curve_type":
            _refresh_profile_mask(action)
        variants.append(action)

    # Pad deterministically if a future actor omits a head.  Duplicate
    # candidates are harmless and preserve a fixed [B,K] critic contract.
    while len(variants) < candidates:
        variants.append(_copy_action(pred))
    result = {}
    for name in variants[0]:
        result[name] = torch.stack([item[name] for item in variants[:candidates]], dim=1)
    return result


def _stack_action_variants(variants: list[dict[str, torch.Tensor]], candidates: int):
    """Stack a fixed-size list of complete discrete actions along candidate K."""
    baseline = variants[0]
    while len(variants) < candidates:
        variants.append(_copy_action(baseline))
    return {name: torch.stack([item[name] for item in variants[:candidates]], dim=1)
            for name in baseline}


def _conditioned_action(branch: dict, teacher: dict[str, torch.Tensor]):
    """Extract a branch prediction while preserving hard parent choices."""
    action = _copy_action(branch["pred"])
    for name, value in teacher.items():
        if name in action:
            action[name] = value.clone()
    if any(name in teacher for name in ("profile_count", "loop_count", "curve_count", "curve_type")):
        _refresh_profile_mask(action)
    return action


def generate_structured_candidates(output: dict, model, features: dict[str, torch.Tensor], *,
                                  candidates: int = 8, operation_topk: int = 4) -> dict[str, torch.Tensor]:
    """Generate complete hierarchical candidates from Operation top-k branches.

    Candidate zero is the Actor argmax action.  The remaining primary
    candidates correspond to distinct Operation classes in the Actor's top-k
    logits.  Each non-baseline operation is fed back as a parent condition and
    the model re-decodes Pointer, Extent, Direction, topology and FSQ codes.
    This prevents Q from ranking isolated field mutations that are not a
    coherent hierarchical action.  If K exceeds the operation vocabulary, a
    second Pointer branch and then a Distance branch fill the remaining slots.

    The model is called under ``no_grad`` because candidate generation is
    treated as hard action proposal.  Actor gradients use
    :func:`structured_candidate_log_probability` after Q has been trained.
    """
    if not 2 <= candidates <= 8:
        raise ValueError("candidates must be in [2, 8]")
    if operation_topk < 1:
        raise ValueError("operation_topk must be positive")
    pred = output["pred"]
    logits = output["logits"]
    baseline = _copy_action(pred)
    variants = [baseline]
    branch_outputs = [output]
    operation_count = min(int(logits["operation"].shape[-1]), operation_topk, candidates)
    operation_indices = logits["operation"].topk(operation_count, dim=-1).indices

    # Rank 0 is the same argmax path as candidate zero.  Other operation
    # choices condition the complete downstream hierarchy before extraction.
    for rank in range(1, operation_count):
        with torch.no_grad():
            teacher = {"operation": operation_indices[:, rank]}
            branch = model(features, teacher=teacher)
        branch_outputs.append(branch)
        variants.append(_conditioned_action(branch, teacher))

    # With a larger K, explore a Pointer alternative conditioned on the
    # baseline Operation, then a Distance alternative.  These remain complete
    # hierarchical actions rather than independent scalar edits.
    if len(variants) < candidates:
        baseline_branch = branch_outputs[0]
        pointer_logits = baseline_branch["logits"].get("pointer")
        if pointer_logits is not None:
            pointer_topk = pointer_logits.topk(min(2, pointer_logits.shape[-1]), dim=-1).indices
            if pointer_topk.shape[-1] > 1:
                with torch.no_grad():
                    teacher = {
                        "operation": operation_indices[:, 0],
                        "pointer": pointer_topk[:, 1],
                    }
                    branch = model(features, teacher=teacher)
                variants.append(_conditioned_action(branch, teacher))
    if len(variants) < candidates:
        distance_logits = branch_outputs[0]["logits"].get("distance_code")
        if distance_logits is not None:
            distance_topk = distance_logits.topk(min(2, distance_logits.shape[-1]), dim=-1).indices
            if distance_topk.shape[-1] > 1:
                with torch.no_grad():
                    teacher = {
                        "operation": operation_indices[:, 0],
                        "distance_code": distance_topk[:, 1],
                    }
                    branch = model(features, teacher=teacher)
                variants.append(_conditioned_action(branch, teacher))
    return _stack_action_variants(variants, candidates)


def _flatten_candidates(actions: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]):
    batch, count = actions["operation"].shape[:2]
    flat_actions = {name: value.reshape(batch * count, *value.shape[2:])
                    for name, value in actions.items()}
    flat_targets = {name: value.unsqueeze(1).expand(batch, count, *value.shape[1:])
                    .reshape(batch * count, *value.shape[1:])
                    for name, value in targets.items() if isinstance(value, torch.Tensor)}
    return flat_actions, flat_targets, batch, count


def discrete_candidate_rewards(actions: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Compute dense module rewards for [B,K] discrete candidates.

    Rewards are label/geometry-module rewards, not a continuous Flow objective.
    The weights sum to one; a complete discrete action receives one before the
    optional terminal bonus used by downstream CAD evaluation.
    """
    flat_actions, flat_targets, batch, count = _flatten_candidates(actions, targets)
    device = flat_actions["operation"].device
    operation = flat_actions["operation"].eq(flat_targets["operation"])
    pointer_positive = flat_targets.get("pointer_positive_mask")
    if pointer_positive is None:
        pointer = flat_actions["pointer"].eq(flat_targets["pointer"])
    else:
        pointer = pointer_positive.gather(1, flat_actions["pointer"].clamp_min(0)[:, None]).squeeze(1).bool()
    extent = flat_actions["extent"].eq(flat_targets["extent"])
    direction = flat_actions["direction"].eq(flat_targets["direction"])
    topology = topology_matches(flat_actions, flat_targets)
    target_active = flat_targets["profile_active_mask"].bool()
    profile_equal = (flat_actions["profile_codes"].eq(flat_targets["profile_codes"]) |
                     ~target_active).reshape(flat_actions["operation"].shape[0], -1).all(-1)
    distance = flat_actions["distance_code"].eq(flat_targets["distance_code"])
    validity = prediction_validity(flat_actions)
    valid = torch.tensor([row["curve_composition_valid"] for row in validity["per_task"]],
                         device=device, dtype=torch.bool)
    complete = operation & pointer & extent & direction & topology & profile_equal & distance
    components = {
        "operation": operation, "pointer": pointer, "extent": extent,
        "direction": direction, "topology": topology,
        "profile_codes": profile_equal, "distance_code": distance,
        "valid": valid, "complete": complete,
    }
    reward = (.12 * operation.float() + .18 * pointer.float() +
              .10 * extent.float() + .10 * direction.float() +
              .15 * topology.float() + .18 * profile_equal.float() +
              .12 * distance.float() + .05 * valid.float()).reshape(batch, count)
    return {name: value.reshape(batch, count) for name, value in components.items()} | {
        "reward": reward,
    }


def candidate_state(output: dict, features: dict[str, torch.Tensor]) -> torch.Tensor:
    """Build the critic state without exposing GT labels or Flow residuals."""
    memory = features["memory"].float()
    mask = features["memory_mask"].bool()[..., None]
    pooled = (memory * mask).sum(1) / mask.sum(1).clamp_min(1)
    action_context = output["context"]["action"].detach()
    return torch.cat((pooled, action_context), dim=-1)


class StructuredActionEmbedding(nn.Module):
    """Embedding for a complete discrete action, including hierarchy/FSQ."""

    def __init__(self, width: int, *, memory_entities: int, config):
        super().__init__()
        self.width = int(width)
        self.operation = nn.Embedding(config.num_operations, width)
        self.pointer = nn.Embedding(max(1, memory_entities), width)
        self.extent = nn.Embedding(config.num_extents, width)
        self.direction = nn.Embedding(config.num_directions, width)
        self.distance_code = nn.Embedding(config.distance_bins, width)
        self.profile_count = nn.Embedding(config.max_profiles + 1, width)
        self.loop_count = nn.Embedding(config.max_loops + 1, width)
        self.loop_role = nn.Embedding(2, width)
        self.curve_count = nn.Embedding(config.max_curves + 1, width)
        self.curve_type = nn.Embedding(4, width)
        self.normal_sign = nn.Embedding(2, width)
        self.profile_code = nn.Embedding(config.profile_bins, width)
        self.projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                        nn.GELU(), nn.LayerNorm(width))

    def _mean(self, value: torch.Tensor, dim) -> torch.Tensor:
        return value.float().mean(dim=dim)

    def forward(self, action: dict[str, torch.Tensor]) -> torch.Tensor:
        out = (self.operation(action["operation"]) + self.pointer(action["pointer"]) +
               self.extent(action["extent"]) + self.direction(action["direction"]) +
               self.distance_code(action["distance_code"]) +
               self.profile_count(action["profile_count"]))
        out = out + self._mean(self.loop_count(action["loop_count"]), dim=-2)
        out = out + self._mean(self.loop_role((action["loop_is_outer"] < 0).long()), dim=(-3, -2))
        out = out + self._mean(self.curve_count(action["curve_count"]), dim=(-3, -2))
        out = out + self._mean(self.curve_type(action["curve_type"].clamp(0, 3)), dim=(-4, -3, -2))
        out = out + self._mean(self.normal_sign((action["curve_normal_sign"] < 0).long()), dim=(-4, -3, -2))
        codes = self.profile_code(action["profile_codes"].clamp(0, self.profile_code.num_embeddings - 1))
        active = action["profile_active_mask"].bool()[..., None]
        codes = (codes * active).sum(dim=(-5, -4, -3, -2)) / active.sum(dim=(-5, -4, -3, -2)).clamp_min(1)
        out = out + codes
        return self.projection(out)


class DiscreteQCritic(nn.Module):
    """Action-conditioned Q critic used for offline candidate ranking."""

    def __init__(self, state_dim: int, action_width: int, *, memory_entities: int, config):
        super().__init__()
        self.state = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, action_width),
                                   nn.GELU(), nn.LayerNorm(action_width))
        self.action = StructuredActionEmbedding(action_width, memory_entities=memory_entities,
                                                config=config)
        self.head = nn.Sequential(nn.Linear(2 * action_width, action_width), nn.GELU(),
                                  nn.Linear(action_width, 1), nn.Sigmoid())

    def forward(self, state: torch.Tensor, actions: dict[str, torch.Tensor]) -> torch.Tensor:
        state = self.state(state)[:, None, :]
        action = self.action(actions)
        return self.head(torch.cat((state.expand_as(action), action), dim=-1)).squeeze(-1)


def q_losses(q_values: torch.Tensor, rewards: torch.Tensor, margin: float = 0.05):
    """Smooth reward regression plus all non-tied pairwise ranking loss."""
    if q_values.shape != rewards.shape or q_values.ndim != 2:
        raise ValueError("q_values and rewards must have the same [B,K] shape")
    regression = F.smooth_l1_loss(q_values, rewards)
    reward_delta = rewards[:, :, None] - rewards[:, None, :]
    q_delta = q_values[:, :, None] - q_values[:, None, :]
    comparable = reward_delta.abs().gt(1e-8)
    comparable &= torch.triu(
        torch.ones(q_values.shape[1], q_values.shape[1], dtype=torch.bool,
                   device=q_values.device), diagonal=1
    )[None]
    pairwise_terms = F.relu(margin - reward_delta.sign() * q_delta)
    pairwise = pairwise_terms.masked_select(comparable).mean() if comparable.any() else q_values.sum() * 0
    return regression + pairwise, {"q_regression": regression.detach(), "q_rank": pairwise.detach()}


@torch.no_grad()
def q_selection_metrics(q_values: torch.Tensor, rewards: torch.Tensor,
                        selected_indices: torch.Tensor | None = None) -> dict[str, float | int]:
    """Report ranking quality without treating a candidate pool as CAD success.

    ``rewards`` are the labels available to the post-training experiment. The
    selected reward, oracle best-of-K reward, and pairwise ranking accuracy are
    reported separately so a large Q span or tied shaping rewards cannot be
    mistaken for evidence that the critic selected the right action.
    """
    if q_values.shape != rewards.shape or q_values.ndim != 2:
        raise ValueError("q_values and rewards must have the same [B,K] shape")
    raw_selected = q_values.argmax(-1)
    selected = raw_selected if selected_indices is None else selected_indices
    if selected.shape != raw_selected.shape:
        raise ValueError("selected_indices must have shape [B]")
    selected_reward = rewards.gather(1, selected[:, None]).squeeze(1)
    best_reward = rewards.max(-1).values
    baseline_reward = rewards[:, 0]
    pair_reward = rewards[:, :, None] - rewards[:, None, :]
    pair_q = q_values[:, :, None] - q_values[:, None, :]
    comparable = pair_reward.ne(0)
    comparable &= ~torch.eye(rewards.shape[1], dtype=torch.bool, device=rewards.device)[None]
    pair_correct = pair_q.sign().eq(pair_reward.sign()) & comparable
    comparable_count = int(comparable.sum())
    pairwise_accuracy = (float(pair_correct.sum()) / comparable_count
                         if comparable_count else 1.0)
    return {
        "q_selected_reward_mean": float(selected_reward.mean()),
        "q_best_reward_mean": float(best_reward.mean()),
        "q_selection_regret_mean": float((best_reward - selected_reward).mean()),
        "q_selected_vs_baseline_reward_delta": float((selected_reward - baseline_reward).mean()),
        "random_reward_mean": float(rewards.mean()),
        "q_selected_best_reward_rate": float(selected_reward.eq(best_reward).float().mean()),
        "q_raw_selected_best_reward_rate": float(
            rewards.gather(1, raw_selected[:, None]).squeeze(1).eq(best_reward).float().mean()
        ),
        "q_pairwise_accuracy": pairwise_accuracy,
        "q_pairwise_comparable_pairs": comparable_count,
        "q_baseline_fallback_rate": float(selected.eq(0).float().mean()),
    }


def select_q_indices(q_values: torch.Tensor, min_q_gain: float = 0.10,
                     min_q_value: float = 0.0) -> torch.Tensor:
    """Select a Q candidate only when it clears conservative safety gates.

    Candidate zero is the frozen supervised Actor.  Q is allowed to replace it
    only when the predicted gain is large enough and the selected score itself
    is not below ``min_q_value``.  The absolute gate is intentionally optional
    because older critics were trained with a different calibration, while the
    relative gain gate remains the primary backwards-compatible safeguard.
    """
    if min_q_gain < 0:
        raise ValueError("min_q_gain must be nonnegative")
    if not 0.0 <= min_q_value <= 1.0:
        raise ValueError("min_q_value must be in [0,1]")
    raw = q_values.argmax(-1)
    raw_value = q_values.gather(1, raw[:, None]).squeeze(1)
    baseline = q_values[:, 0]
    eligible = (raw_value - baseline >= min_q_gain) & (raw_value >= min_q_value)
    return torch.where(eligible, raw,
                       torch.zeros_like(raw))


def select_q_candidates(actions: dict[str, torch.Tensor], q_values: torch.Tensor,
                        min_q_gain: float = 0.10,
                        min_q_value: float = 0.0) -> dict[str, torch.Tensor]:
    index = select_q_indices(q_values, min_q_gain=min_q_gain, min_q_value=min_q_value)
    return {name: value[torch.arange(value.shape[0], device=value.device), index]
            for name, value in actions.items()}


def candidate_log_probability(output: dict, actions: dict[str, torch.Tensor]) -> torch.Tensor:
    """Log-probability of candidate actions under the actor's discrete heads."""
    logits = output["logits"]
    batch, count = actions["operation"].shape[:2]
    total = torch.zeros(batch, count, device=actions["operation"].device)

    def add(name: str, values: torch.Tensor, mask: torch.Tensor | None = None):
        nonlocal total
        logp = logits[name].log_softmax(-1)
        logp = logp.unsqueeze(1).expand(batch, count, *logp.shape[1:])
        value = values.long()
        gathered = logp.gather(-1, value.unsqueeze(-1)).squeeze(-1)
        if mask is not None:
            gathered = gathered * mask
        total = total + gathered.reshape(batch, count, -1).sum(-1)

    add("operation", actions["operation"])
    add("pointer", actions["pointer"])
    add("extent", actions["extent"])
    add("direction", actions["direction"])
    add("distance_code", actions["distance_code"])
    add("profile_count", actions["profile_count"])
    topo = {name: actions[name].reshape(batch * count, *actions[name].shape[2:])
            for name in ("profile_count", "loop_count", "loop_is_outer", "curve_count", "curve_type")}
    topo["curve_normal_sign"] = actions["curve_normal_sign"].reshape(batch * count, *actions["curve_normal_sign"].shape[2:])
    masks = topology_masks(topo)
    masks = {name: value.reshape(batch, count, *value.shape[1:]) for name, value in masks.items()}
    add("loop_count", actions["loop_count"], masks["profile"])
    add("loop_is_outer", (actions["loop_is_outer"] < 0).long(), masks["loop"])
    add("curve_count", actions["curve_count"], masks["loop"])
    add("curve_type", actions["curve_type"], masks["curve"])
    add("curve_normal_sign", (actions["curve_normal_sign"] < 0).long(),
        masks["curve"] & actions["curve_type"].ge(2))
    add("profile_codes", actions["profile_codes"], actions["profile_active_mask"])
    return total


def structured_candidate_log_probability(model, features: dict[str, torch.Tensor],
                                         actions: dict[str, torch.Tensor]) -> torch.Tensor:
    """Log-probability of complete candidates under parent-conditioned Actor paths.

    A structured candidate may use a non-argmax Operation.  Re-running the
    decoder with that Operation and the candidate's parent topology makes the
    child logits correspond to the same hierarchical path used during
    proposal.  Operation logits remain differentiable, while hard parent
    tokens are treated as the sampled action.  The returned tensor is [B,K].
    """
    batch, count = actions["operation"].shape[:2]
    parent_fields = (
        "operation", "pointer", "extent", "direction", "profile_count",
        "loop_count", "loop_is_outer", "curve_count", "curve_type",
        "curve_normal_sign",
    )
    values = []
    for index in range(count):
        single = {name: value[:, index]
                  for name, value in actions.items()}
        teacher = {name: single[name] for name in parent_fields if name in single}
        branch = model(features, teacher=teacher)
        single_batched = {name: value[:, None] for name, value in single.items()}
        values.append(candidate_log_probability(branch, single_batched)[:, 0])
    return torch.stack(values, dim=1)


def freeze_for_q(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def enable_discrete_actor(model: nn.Module) -> None:
    """Train the decoder decisions while keeping visual state and both Flows frozen."""
    freeze_for_q(model)
    trainable_prefixes = (
        "operation_head", "operation_embedding", "pointer_query", "pointer_context",
        "action_projection", "extent_embedding", "extent_head", "direction_embedding",
        "direction_head", "feature_projection", "distance_head", "profile_count_head",
        "loop_count_head", "loop_role_head", "curve_count_head", "curve_type_head",
        "normal_sign_head", "profile_count_embedding", "loop_count_embedding",
        "curve_count_embedding", "loop_role_embedding", "curve_type_embedding",
        "normal_sign_embedding", "parent_projections", "hierarchy_blocks", "geometry_head",
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(trainable_prefixes))


def actor_kl(new_output: dict, reference_output: dict) -> torch.Tensor:
    losses = []
    for name, new_logits in new_output["logits"].items():
        old_logits = reference_output["logits"].get(name)
        if old_logits is None:
            continue
        losses.append(F.kl_div(new_logits.log_softmax(-1), old_logits.softmax(-1), reduction="batchmean"))
    return torch.stack(losses).mean() if losses else new_output["logits"]["operation"].sum() * 0


@dataclass(frozen=True)
class PostTrainingConfig:
    candidates: int = 8
    q_steps: int = 50
    actor_steps: int = 0
    q_lr: float = 1e-3
    actor_lr: float = 1e-5
    supervised_weight: float = 1.0
    advantage_weight: float = 0.25
    kl_weight: float = 0.05
    temperature: float = 0.25
