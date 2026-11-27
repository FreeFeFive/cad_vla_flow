"""Differentiable actor regression using only freshly sampled action targets.

No GT action, GT Profile, next-state feature or offline action enters this
objective. Continuous heads use conditional Flow Matching, not fictitious
Gaussian likelihoods for the deterministic deployed ODE.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.nn import functional as F

from cad_vla_flow.profile_flow import ProfileFlowCondition, ProfileTopology
from cad_vla_flow.online_rl_core import detached_tree


OBSERVATION_KEYS = frozenset({
    "current_points", "current_normals", "current_point_mask", "point_mask",
    "goal_points", "goal_normals", "goal_point_mask", "entity_features", "entity_mask",
    "pointer_mask", "pointercad_face_grids", "pointercad_face_mask", "pointercad_edge_grids",
    "pointercad_edge_faces", "pointercad_edge_mask", "pointercad_edge_reverse_index",
    "operation_executable_mask", "extent_executable_mask", "extent_direction_compatibility", "extent_distance_valid",
})


def observation(batch):
    return {key: value for key, value in batch.items() if key in OBSERVATION_KEYS}


def configure_actor(model):
    model.requires_grad_(True)
    model.surface_encoder.backbone.requires_grad_(False)
    # These heads rank predicted effects but do not generate our sampled
    # actions. A separate value head is trained from actual kernel reward.
    for name in ("full_state_verifier", "full_delta_verifier", "branch_recovery_head", "parameter_encoder", "full_action_encoder"):
        getattr(model, name).requires_grad_(False)
    model.eval()  # Sampling defaults to eval; actor loss scopes GRU training below.
    return [p for p in model.parameters() if p.requires_grad]


@contextmanager
def recurrent_gradient_mode(model):
    """Build cuDNN RNN backward state without enabling unrelated dropout.

    The three Profile GRUs are single-layer with zero internal dropout. Their
    forward must use training=True for cuDNN to save backward reserve space.
    Flags can be restored after forward: backward uses that saved graph state.
    Other modules, including frozen Sonata and Transformer dropout, retain
    their incoming modes. The scope is also restored when forward fails.
    """
    modules = [(module, module.training) for module in model.modules()
        if isinstance(module, torch.nn.RNNBase) and any(p.requires_grad for p in module.parameters())]
    try:
        for module, _ in modules:
            module.train(True)
        yield
    finally:
        for module, training in modules:
            module.train(training)


def profile_condition(model, encoded, skeleton, state_steps):
    context = model.skeleton_condition(skeleton, encoded)
    current_logits, goal_logits, current_features, goal_features = model.skeleton_delta_prior.forward_with_features(
        encoded["current_features"], encoded["goal_features"], context)
    state = model._integrate_state_tokens(model.skeleton_state_prior, encoded, context, steps=state_steps)
    delta = torch.cat((current_features * (1+current_logits.sigmoid().unsqueeze(-1)),
                       goal_features * (1+goal_logits.sigmoid().unsqueeze(-1))), dim=1)
    return ProfileFlowCondition(
        geometry_memory=encoded["memory"], geometry_memory_mask=encoded["memory_mask"],
        action_embedding=context, pointer_embedding=model.pointer_condition(skeleton, encoded),
        state_tokens=state, delta_features=delta, delta_mask=model._profile_delta_mask(encoded))


def ce_or_zero(logits, target, active):
    if active.any():
        return F.cross_entropy(logits[active].float(), target[active].long())
    return logits[..., :1].sum() * 0


def actor_regression_loss(model, obs, sampled, settings):
    """One candidate, scalar loss. Caller supplies detached reward weight."""
    with recurrent_gradient_mode(model):
        return _actor_regression_loss(model, obs, sampled, settings)


def _actor_regression_loss(model, obs, sampled, settings):
    if set(obs) - OBSERVATION_KEYS:
        raise ValueError("actor received non-observation fields")
    device = next(model.parameters()).device
    target = detached_tree(sampled, device)
    encoded = model.encode_geometry(obs, include_next=False)
    skeleton = target["skeleton"].long()
    output = model._predict_skeleton_logits(encoded, obs["pointer_mask"].bool(), obs["operation_executable_mask"].bool())
    losses = {"skeleton": F.cross_entropy(output["operation_logits"].float(), skeleton[:, 0])
              + F.cross_entropy(output["pointer_logits"].float(), skeleton[:, 1])}
    # A failed generated prefix is still evidence about its sampled decisions.
    if "topology" not in target:
        return sum(losses.values()), losses
    condition = profile_condition(model, encoded, skeleton, settings.state_steps)
    flow = model.profile_flow
    topology = ProfileTopology.from_mapping(target["topology"])
    topology.validate(flow.capacity)
    memory, memory_mask = flow._fuse(condition)
    masks = topology.valid_masks(flow.capacity)
    tau = torch.rand(skeleton.shape[0], device=device).clamp(1e-4, 1-1e-4)
    noisy, masked = flow._corrupt(topology, tau)
    output = flow.topology_flow(noisy, tau, memory, memory_mask)
    valid = dict(profile_count=torch.ones_like(topology.profile_count, dtype=torch.bool),
        loop_count=masks["profile"], loop_role=masks["loop"], curve_count=masks["loop"],
        curve_type=masks["curve"], curve_order=masks["curve"], curve_normal_sign=masks["sign"],
        **{key:masks["nurbs"] for key in ("nurbs_degree", "nurbs_rational", "nurbs_periodic", "nurbs_control_count", "nurbs_knot_count")})
    topology_losses = []
    for name, truth in topology.tensors().items():
        if name == "curve_type":
            truth = flow.curve_type_global_to_local[truth]
        topology_losses.append(ce_or_zero(output[name+"_logits"], truth, masked[name] & valid[name]))
    losses["profile_topology"] = torch.stack(topology_losses).sum()
    geometry = target.get("geometry", {})
    if "geometry_codes" in geometry:
        codes, active = geometry["geometry_codes"].long(), geometry["geometry_active"].bool()
        clean = flow.topology_flow(topology.tensors(), torch.ones(skeleton.shape[0], device=device), memory, memory_mask)
        tau = torch.rand(skeleton.shape[0], device=device).clamp(1e-4, 1-1e-4)
        noisy_codes, code_mask = flow._corrupt_geometry_codes(codes, active, tau)
        prediction = flow.geometry_code_flow.predict(noisy_codes, tau, clean["curve_hidden"], active)
        indices = tuple(prediction.active_indices.unbind(1))
        losses["profile_fsq"] = ce_or_zero(prediction.logits, codes[indices], code_mask[indices])
        if "geometry_residual" in geometry and active.any():
            endpoint = geometry["geometry_residual"].float()
            maximum = float(flow.geometry_fsq.maximum_latent)
            noise = (2*torch.rand_like(endpoint)-1) * (maximum-1e-5) * active
            tau = torch.rand(skeleton.shape[0], device=device)
            expanded_tau = tau.reshape((-1,)+(1,)*(endpoint.ndim-1))
            state = (1-expanded_tau)*noise + expanded_tau*endpoint
            interval = flow.geometry_fsq.interval_features_torch(codes, flow.geometry_fsq.slot_kinds, active, dtype=memory.dtype)
            prediction = flow.geometry_flow.predict(state, tau, clean["curve_hidden"], active, codes, interval)
            losses["profile_residual"] = F.mse_loss(prediction.velocity[active].float(), (endpoint-noise)[active].float())
    if "parameter" in target:
        profile_context = model.encode_profile(target["profile_tensors"])
        parameter = target["parameter"].long()
        parameter_valid = target["parameter_valid"].bool()
        parameter_loss, _, _, _, _ = model._parameter_teacher_forcing_losses(
            parameter, parameter_valid, encoded, condition.action_embedding, profile_context,
            obs["extent_executable_mask"].bool(), obs["extent_direction_compatibility"].bool(),
            obs["extent_distance_valid"].bool())
        losses["parameter"] = parameter_loss
        if "distance" in target and parameter_valid[:, 2].any():
            endpoint = target["distance"]["residual_latent"].float()
            interval = model.fsq_interval_features(parameter)
            coarse = model.coarse_parameter_encoder(parameter, interval)
            maximum = float(model.ordered_magnitude_fsq.maximum_latent)
            noise = (2*torch.rand_like(endpoint)-1)*(maximum-1e-5)
            tau = torch.rand(skeleton.shape[0], device=device)
            state = (1-tau[:,None])*noise + tau[:,None]*endpoint
            velocity = model.distance_residual_flow(state, tau, encoded["memory"][:,0], condition.action_embedding,
                profile_context, coarse, interval)
            active = parameter_valid[:,2]
            losses["distance_residual"] = F.mse_loss(velocity[active].float(), (endpoint-noise)[active].float())
    total = torch.stack(tuple(losses.values())).sum()
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite online actor regression loss")
    return total, losses


def sample_action(model, obs, settings, seed, scale_mm, plane_builder, trace):
    """Fresh complete action from current weights; retain failed-prefix data.

    The caller establishes no_grad/autocast and handles candidate-domain
    failures. No oracle override, top-k pruning or geometric repair is used.
    """
    encoded = model.encode_geometry(obs, include_next=False)
    trace["state_feature"] = encoded["memory"][:,0].detach().float().cpu()
    skeleton, logp = model.sample_skeletons(encoded, obs["pointer_mask"],
        operation_executable_mask=obs["operation_executable_mask"][0], num_samples=1, steps=1,
        temperature=settings.temperature, seed=seed)
    trace["skeleton"] = skeleton.detach().cpu()
    condition = profile_condition(model, encoded, skeleton, settings.state_steps)
    flow = model.profile_flow
    topology, topology_logp = flow.sample_topology(condition, topology_steps=settings.topology_steps,
        temperature=settings.temperature, seed=seed+11)
    trace["topology"] = detached_tree(topology.tensors())
    trace["geometry"] = {}
    plane = plane_builder(skeleton)
    tensors, profile_logp, diagnostics = flow.sample_tensors(
        condition.geometry_memory, condition.geometry_memory_mask, condition.action_embedding,
        condition.pointer_embedding, condition.state_tokens, condition.delta_features, plane,
        condition.delta_mask, topology_steps=settings.topology_steps,
        geometry_fsq_steps=settings.code_steps, geometry_residual_steps=settings.residual_steps,
        geometry_attempts=1, temperature=settings.temperature, seed=seed+23,
        topology_override=topology, topology_log_probability_override=topology_logp,
        online_trace=trace["geometry"])
    trace["profile_tensors"] = detached_tree(tensors)
    profile_context = model.encode_profile(tensors)
    parameter, parameter_logp, valid = model.sample_parameter_plans(encoded, condition.action_embedding,
        profile_context, steps=settings.code_steps, temperature=settings.temperature, seed=seed+37,
        extent_executable_mask=obs["extent_executable_mask"][0],
        extent_direction_compatibility=obs["extent_direction_compatibility"][0],
        extent_distance_valid=obs["extent_distance_valid"][0])
    trace["parameter"], trace["parameter_valid"] = parameter.detach().cpu(), valid.detach().cpu()
    scale = torch.full((1,), float(scale_mm), device=skeleton.device)
    distance = model.sample_distance_residual(encoded, condition.action_embedding, profile_context,
        parameter, scale, valid[:,2], steps=settings.residual_steps, seed=seed+47)
    trace["distance"] = detached_tree(distance)
    return dict(skeleton=skeleton, profile_tensors=tensors, profile_diagnostics=diagnostics,
        profile_logp=profile_logp, parameter=parameter, distance=distance,
        discrete_logp=logp+profile_logp+parameter_logp)
