"""Online, one-CAD-edit actor/value learning contracts (no offline replay).

The actor update is advantage-weighted regression: categorical denoising and
conditional Flow Matching on actions sampled by the current actor. It is not
PPO, an exact likelihood ratio, or a multi-edit discounted-return algorithm.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

SCHEMA = "cad_vla_flow.online_edit_rl.r23.v1"
ALGORITHM = "online_action_conditioned_q_ranked_replay_guarded_regression_v4_structured_action_quality_mask"
# The compact structured action layout below uses exactly 115 semantic
# coordinates before zero-padding to the deployed 128-wide critic input.
STRUCTURED_ACTION_REQUIRED_WIDTH = 115


@dataclass(frozen=True)
class OnlineSettings:
    iterations: int = 4
    candidates: int = 8
    actor_lr: float = 1e-6
    value_lr: float = 1e-4
    q_lr: float = 1e-3
    q_rank_weight: float = 1.0
    min_q_span: float = 0.02
    q_action_width: int = 128
    q_replay_capacity: int = 512
    q_replay_weight: float = 0.5
    actor_warmup_iterations: int = 4
    advantage_temperature: float = 0.5
    max_weight: float = 10.0
    grad_clip: float = 1.0
    eval_every: int = 2
    eval_rows: int = 4
    seed: int = 20260910
    state_steps: int = 2
    topology_steps: int = 4
    code_steps: int = 4
    residual_steps: int = 4
    temperature: float = 1.0
    freecad_timeout: int = 120
    def validate(self):
        for name in ("iterations", "candidates", "eval_every", "eval_rows", "state_steps", "topology_steps", "code_steps", "residual_steps", "freecad_timeout", "q_replay_capacity", "actor_warmup_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"online_rl.{name} must be a positive integer")
        if self.candidates < 2:
            raise ValueError("online RL needs at least two candidates per state")
        for name in ("actor_lr", "value_lr", "q_lr", "q_rank_weight", "min_q_span", "q_replay_weight", "advantage_temperature", "max_weight", "grad_clip", "temperature"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"online_rl.{name} must be finite and positive")
        if self.max_weight < 1:
            raise ValueError("online_rl.max_weight must be at least 1")
        if isinstance(self.q_action_width, bool) or not isinstance(self.q_action_width, int) or self.q_action_width < STRUCTURED_ACTION_REQUIRED_WIDTH:
            raise ValueError(
                "online_rl.q_action_width must be an integer >= "
                f"{STRUCTURED_ACTION_REQUIRED_WIDTH}"
            )
        if self.q_replay_capacity < self.candidates:
            raise ValueError("online_rl.q_replay_capacity must hold at least one candidate group")
        return self

    def to_dict(self):
        return asdict(self.validate())


class OnlineValue(nn.Module):
    """V(current, goal): expected bounded reward for one complete CAD edit."""
    def __init__(self, width=1088):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, state):
        return torch.tanh(self.network(state.float()).squeeze(-1))


class OnlineQ(nn.Module):
    """Action-conditioned critic Q(s,a) for one complete CAD edit.

    The old V head saw only the observation, so all eight candidates received
    exactly the same value.  This head also consumes a compact signature of
    the sampled skeleton/profile/parameter action and can therefore rank the
    candidates before the next CAD execution.
    """
    def __init__(self, state_width=1088, action_width=128):
        super().__init__()
        self.state = nn.Sequential(nn.LayerNorm(state_width), nn.Linear(state_width, 256), nn.GELU())
        self.action = nn.Sequential(nn.LayerNorm(action_width), nn.Linear(action_width, 256), nn.GELU())
        self.head = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, state, action):
        if state.ndim == 1: state = state.unsqueeze(0)
        if action.ndim == 1: action = action.unsqueeze(0)
        return torch.tanh(self.head(torch.cat((self.state(state.float()), self.action(action.float())), dim=-1)).squeeze(-1))


def _summary_vector(value, *, width=8, clip=10.0):
    """Finite summary for one fixed action field.

    The field identity is supplied by ``structured_action_embedding``; this
    helper deliberately does not mix values from different action modules.
    """
    tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    if tensor.numel() == 0:
        return torch.zeros(width)
    finite_clip = float(clip)
    tensor = torch.nan_to_num(
        tensor, nan=0.0, posinf=finite_clip, neginf=-finite_clip
    ).clamp(-finite_clip, finite_clip)
    first, last = tensor[0], tensor[-1]
    active = (tensor.abs() > 1e-8).float().mean()
    values = torch.stack((
        tensor.mean(), tensor.std(unbiased=False), tensor.min(), tensor.max(),
        torch.tensor(min(float(tensor.numel()) / 1000.0, 10.0)),
        first, last, active,
    ))
    if width <= values.numel():
        return values[:width]
    return torch.nn.functional.pad(values, (0, width - values.numel()))


def _categorical_vector(value, *, per_value=8, scale=4096.0):
    """Encode integer-like action ids without saturating large face ids.

    A raw id is retained in a wide, bounded coordinate and accompanied by
    sinusoidal coordinates at several periods.  This is deliberately a fixed
    representation for the small critic; it avoids treating ``face:107`` as
    the same clipped value as every id above the old ``[-10, 10]`` limit.
    """
    tensor = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
    if tensor.numel() == 0:
        return torch.zeros(per_value)
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=scale, neginf=-scale)
    pieces = []
    frequencies = (1.0 / 8.0, 1.0 / 64.0, 1.0 / 512.0)
    for item in tensor:
        raw = item / float(scale)
        encoded = [raw, torch.tanh(item / 64.0)]
        for frequency in frequencies:
            encoded.extend((torch.sin(item * frequency), torch.cos(item * frequency)))
        pieces.append(torch.stack(encoded))
    result = torch.cat(pieces)
    if per_value == 8:
        return result
    if result.numel() < per_value:
        return torch.nn.functional.pad(result, (0, per_value - result.numel()))
    return result[:per_value]


def structured_action_embedding(trace, width=128, device=None):
    """Encode a complete action with stable, module-specific field slots.

    Unlike the former global summary, each slot has a fixed semantic name and
    mask.  Missing fields occupy their own zero slot, so later fields cannot
    shift position; FSQ codes, categorical skeleton values, topology and
    residual/distance fields are never summarized together.
    """
    pieces = []
    skeleton = trace.get("skeleton")
    parameter = trace.get("parameter")
    # 16 dims: operation and pointer each retain a non-saturating categorical
    # encoding, including face ids above 10.
    for index in range(2):
        pieces.append(_categorical_vector(
            torch.as_tensor(skeleton).reshape(-1)[index:index + 1]
            if skeleton is not None and torch.as_tensor(skeleton).numel() > index
            else torch.zeros(1)
        ))
    # 24 dims: extent, direction and distance FSQ code are distinct slots.
    for index in range(3):
        pieces.append(_categorical_vector(
            torch.as_tensor(parameter).reshape(-1)[index:index + 1]
            if parameter is not None and torch.as_tensor(parameter).numel() > index
            else torch.zeros(1)
        ))
    pieces.append(_summary_vector(trace.get("parameter_valid"), width=3) if trace.get("parameter_valid") is not None else torch.zeros(3))

    topology = trace.get("topology") or {}
    topology_names = ("profile_count", "loop_count", "loop_role", "curve_count",
                      "curve_type", "curve_order", "curve_normal_sign")
    for name in topology_names:
        pieces.append(_summary_vector(topology[name], width=4) if name in topology else torch.zeros(4))

    geometry = trace.get("geometry") or {}
    profile_tensors = trace.get("profile_tensors") or {}
    # Geometry is recorded by sample_tensors in ``geometry``.  The fallback
    # keeps the residual visible for traces that only retain profile_tensors.
    for name in ("geometry_codes", "geometry_active", "geometry_residual"):
        source = geometry.get(name, profile_tensors.get(name))
        pieces.append(_summary_vector(source, width=8) if source is not None else torch.zeros(8))

    distance = trace.get("distance") or {}
    # 20 dims: the FSQ interval, residual and direction/validity are kept in
    # the critic input; there is no later truncation.
    coarse = distance.get("coarse", distance.get("interval_features"))
    valid = distance.get("valid", trace.get("parameter_valid"))
    if valid is not None and torch.as_tensor(valid).numel() >= 3:
        valid = torch.as_tensor(valid).reshape(-1)[2:3]
    values_and_clips = (
        (coarse, 64.0),  # ordered FSQ ratios can reach the configured 32x scale
        (distance.get("residual_latent"), 10.0),
        (distance.get("residual_unit"), 2.0),
        (valid, 1.0),
    )
    for value, clip in values_and_clips:
        pieces.append(_summary_vector(value, width=4, clip=clip) if value is not None else torch.zeros(4))
    direction = distance.get("direction")
    if direction is None and parameter is not None and torch.as_tensor(parameter).numel() >= 2:
        direction = torch.as_tensor(parameter).reshape(-1)[1:2]
    if direction is not None:
        pieces.append(_categorical_vector(direction, per_value=4))
    else:
        pieces.append(torch.zeros(4))
    if not pieces:
        raise ValueError("sampled action trace has no fields for Q embedding")
    vector = torch.cat(pieces)
    if vector.numel() > width:
        raise ValueError(
            f"q_action_width={width} is too small for the structured action "
            f"embedding ({vector.numel()} dimensions); increase it or reduce "
            "the declared slots"
        )
    vector = torch.tanh(vector)
    if vector.numel() < width:
        vector = torch.nn.functional.pad(vector, (0, width-vector.numel()))
    return vector.to(device) if device is not None else vector


def action_signature(trace, width=128, device=None):
    """Compatibility alias for the structured action embedding."""
    return structured_action_embedding(trace, width=width, device=device)


def actor_weights(rewards, old_values, settings, action_values=None):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    values = torch.as_tensor(old_values, dtype=torch.float32)
    if rewards.ndim != 1 or rewards.shape != values.shape or rewards.numel() < 2:
        raise ValueError("reward/value vectors must match and contain multiple candidates")
    if not torch.isfinite(rewards).all() or not torch.isfinite(values).all():
        raise ValueError("nonfinite reward or value")
    if rewards.abs().gt(1).any() or values.abs().gt(1).any():
        raise ValueError("one-edit rewards and values must be in [-1,1]")
    if action_values is None:
        scores = rewards
    else:
        scores = torch.as_tensor(action_values, dtype=torch.float32)
        if scores.shape != rewards.shape or not torch.isfinite(scores).all():
            raise ValueError("Q scores must match finite reward vector")
        if scores.abs().gt(1).any():
            raise ValueError("Q scores must be in [-1,1]")
    advantages = (scores - values).detach()
    weights = torch.exp((advantages / settings.advantage_temperature).clamp(max=math.log(settings.max_weight))).detach()
    # Never pretend self-imitation on a uniformly failed batch is progress.
    informative = bool((rewards.max() - rewards.min()).gt(1e-6))
    return advantages, weights, informative


def execution_reward(record, thresholds):
    """Only actual execution metrics grant geometric reward; no neural score."""
    stage = record["stage"]
    if stage in ("sampling_failed", "compile_failed"):
        return (-1.0 if stage == "sampling_failed" else -0.8), False
    if stage != "executed":
        raise ValueError(f"unknown candidate stage: {stage}")
    result = record["execution"]
    if not result.get("executed") or not result.get("solid_valid") or not result.get("output_step"):
        return -0.6, False
    metrics = result.get("metrics") or {}
    if metrics.get("kernel_metric_available") is not True:
        raise RuntimeError("valid CAD output lacks real kernel metrics; fix evaluator before RL")
    pairs = (("point_chamfer_norm", "max_point_chamfer_norm"),
             ("volume_rel_error", "max_volume_rel_error"),
             ("area_rel_error", "max_area_rel_error"),
             ("kernel_symmetric_difference_rel_change", "max_kernel_symmetric_difference_rel_change"))
    terms = []
    passed = True
    for metric, bound in pairs:
        value, limit = float(metrics[metric]), float(thresholds[bound])
        if not math.isfinite(value) or value < 0 or not math.isfinite(limit) or limit <= 0:
            raise ValueError(f"invalid execution reward metric/threshold: {metric}")
        terms.append(math.exp(-value / limit))
        passed = passed and value <= limit
    fscore = float(metrics["point_fscore_2pct"])
    if not math.isfinite(fscore) or not 0 <= fscore <= 1:
        raise ValueError("invalid execution F-score")
    terms.append(fscore)
    passed = passed and fscore >= float(thresholds["min_point_fscore_2pct"])
    for key in ("extra_body_count", "missing_body_count"):
        value = float(metrics.get(key, 0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid execution body metric: {key}")
        passed = passed and value == 0
    reward = 1.0 if passed else -0.2 + 0.9 * sum(terms) / len(terms)
    return float(reward), bool(passed)


def module_credit_breakdown(record, task, trace=None):
    """Return auditable prefix credit without requiring compilation.

    The sampled skeleton is available even when profile compilation or
    execution fails.  Using it here prevents a downstream failure from
    erasing credit for an otherwise correct discrete prefix.  Labels are
    read from compact metadata placed in ``task`` by ``OnlineRuntime``;
    missing labels always produce a zero contribution.
    """
    trace = trace or {}
    breakdown = {}

    target_operation_id = task.get("gt_operation_id")
    predicted_operation_id = record.get("predicted_operation_id")
    if predicted_operation_id is None:
        skeleton = trace.get("skeleton")
        if skeleton is not None:
            try:
                predicted_operation_id = int(skeleton.reshape(-1, 2)[0, 0].item())
            except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
                predicted_operation_id = None
    if target_operation_id is not None and predicted_operation_id is not None:
        matched = int(target_operation_id) == int(predicted_operation_id)
        breakdown["operation"] = dict(available=True, matched=matched,
            credit=0.15 if matched else -0.15)
    else:
        # Preserve the old string-based path for callers that provide only a
        # compiled action and target_action metadata.
        target_name = ((task.get("target_action") or {}).get("cad_action") or {}).get("operation")
        predicted_name = ((record.get("compiled_action") or {}).get("cad_action") or {}).get("operation")
        if target_name and predicted_name:
            matched = str(target_name) == str(predicted_name)
            breakdown["operation"] = dict(available=True, matched=matched,
                credit=0.15 if matched else -0.15)
        else:
            breakdown["operation"] = dict(available=False, matched=None, credit=0.0)

    target_pointer_id = task.get("gt_pointer_id")
    predicted_pointer_id = record.get("predicted_pointer_id")
    if predicted_pointer_id is None:
        skeleton = trace.get("skeleton")
        if skeleton is not None:
            try:
                predicted_pointer_id = int(skeleton.reshape(-1, 2)[0, 1].item())
            except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
                predicted_pointer_id = None
    positive_mask = task.get("gt_pointer_positive_mask")
    pointer_available = target_pointer_id is not None and predicted_pointer_id is not None
    if pointer_available:
        if positive_mask is not None:
            try:
                matched = bool(positive_mask[int(predicted_pointer_id)])
            except (IndexError, TypeError, ValueError):
                matched = int(target_pointer_id) == int(predicted_pointer_id)
        else:
            matched = int(target_pointer_id) == int(predicted_pointer_id)
        breakdown["pointer"] = dict(available=True, matched=matched,
            credit=0.10 if matched else -0.10)
    else:
        breakdown["pointer"] = dict(available=False, matched=None, credit=0.0)

    # Continuous distance is credited only from the sampled flow result and
    # the manifest's scalar GT distance.  This is deliberately a small
    # shaping term: real CAD execution remains the authoritative target.
    target_distance = task.get("signed_distance_mm")
    predicted_distance = ((trace.get("distance") or {}).get("signed_distance_mm")
        if trace else None)
    if target_distance is not None and predicted_distance is not None:
        try:
            target_distance = float(torch.as_tensor(target_distance).reshape(-1)[0])
            predicted_distance = float(torch.as_tensor(predicted_distance).reshape(-1)[0])
            scale = max(abs(float(task.get("scale", 1.0))), 1.0)
            error = abs(predicted_distance - target_distance)
            tolerance = max(1.0, 0.10 * scale)
            matched = error <= tolerance
            breakdown["distance"] = dict(available=True, matched=matched,
                error_mm=error, tolerance_mm=tolerance,
                credit=0.05 if matched else -0.05)
        except (TypeError, ValueError, RuntimeError):
            breakdown["distance"] = dict(available=False, matched=None, credit=0.0)
    else:
        breakdown["distance"] = dict(available=False, matched=None, credit=0.0)

    # Profile topology gets a similarly bounded local signal when the raw
    # target action contains its loop/curve arrays.  Missing or malformed
    # profile labels never produce credit.
    topology = (trace or {}).get("topology") or {}
    target_action = task.get("target_action") or {}
    try:
        raw_loops = list(target_action["profile_curve_loop_id"])
        raw_types = list(target_action["profile_curve_types"])
        raw_valid = list(target_action.get("profile_curve_valid_mask", [True] * len(raw_types)))
        valid_loops = [int(value) for value, is_valid in zip(raw_loops, raw_valid)
            if bool(is_valid) and int(value) >= 0]
        valid_types = [value for value, is_valid in zip(raw_types, raw_valid)
            if bool(is_valid) and str(value).lower() not in ("<none>", "none", "")]
        predicted_loops = int(torch.as_tensor(topology["loop_count"]).reshape(-1)[0])
        predicted_curves = int(torch.as_tensor(topology["curve_count"]).reshape(-1)[0])
        target_loop_count = max(valid_loops) + 1 if valid_loops else 0
        target_curve_count = len(valid_types)
        matched = predicted_loops == target_loop_count and predicted_curves == target_curve_count
        breakdown["profile_topology"] = dict(available=True, matched=matched,
            predicted_loop_count=predicted_loops, target_loop_count=target_loop_count,
            predicted_curve_count=predicted_curves, target_curve_count=target_curve_count,
            credit=0.05 if matched else -0.05)
    except (KeyError, TypeError, ValueError, RuntimeError):
        breakdown["profile_topology"] = dict(available=False, matched=None, credit=0.0)

    total = sum(float(value["credit"]) for value in breakdown.values())
    return dict(total=total, **breakdown)


def module_credit(record, task, trace=None):
    """Backward-compatible scalar prefix credit."""
    return float(module_credit_breakdown(record, task, trace)["total"])


def summarize(records):
    if not records:
        raise ValueError("empty online candidate batch")
    rewards = [float(r["reward"]) for r in records]
    complete = [r for r in records if r.get("stage") == "executed"]
    result = dict(candidate_count=len(records), mean_reward=sum(rewards)/len(rewards),
        best_reward=max(rewards), reward_span=max(rewards)-min(rewards),
        mean_module_credit=sum(float(r.get("module_credit", 0.0)) for r in records)/len(records),
        mean_learning_reward=sum(float(r.get("learning_reward", r["reward"])) for r in records)/len(records),
        module_credit_available_count=sum(bool((r.get("module_credit_breakdown") or {}).get("operation", {}).get("available"))
            for r in records),
        operation_match_count=sum(bool((r.get("module_credit_breakdown") or {}).get("operation", {}).get("matched"))
            for r in records),
        pointer_match_count=sum(bool((r.get("module_credit_breakdown") or {}).get("pointer", {}).get("matched"))
            for r in records),
        compile_rate=len(complete)/len(records),
        executed_rate=sum(bool(r.get("execution", {}).get("executed")) for r in records)/len(records),
        valid_solid_rate=sum(bool(r.get("execution", {}).get("solid_valid")) for r in records)/len(records),
        candidate_success_rate=sum(bool(r["success"]) for r in records)/len(records),
        sample1_success=bool(records[0]["success"]),
        best_of_k_success=any(bool(r["success"]) for r in records),
        sampling_failed_count=sum(r["stage"]=="sampling_failed" for r in records),
        compile_failed_count=sum(r["stage"]=="compile_failed" for r in records),
        missing_kernel_metrics_count=sum(r.get("reward_quality") == "missing_kernel_metrics" for r in records))
    diagnostics = [r.get("fsq_flow_diagnostics") for r in records
        if isinstance(r.get("fsq_flow_diagnostics"), dict)]
    coarse_errors = [float(d["coarse_error_mm"]) for d in diagnostics
        if d.get("coarse_error_mm") is not None]
    final_errors = [float(d["final_error_mm"]) for d in diagnostics
        if d.get("final_error_mm") is not None]
    if diagnostics:
        result["fsq_flow_diagnostic_count"] = len(diagnostics)
        result["mean_coarse_error_mm"] = (sum(coarse_errors)/len(coarse_errors)
            if coarse_errors else None)
        result["mean_final_error_mm"] = (sum(final_errors)/len(final_errors)
            if final_errors else None)
    ranked = [r for r in records if isinstance(r.get("q_score_before"), (int, float)) and math.isfinite(r["q_score_before"])]
    if ranked:
        ranked = sorted(ranked, key=lambda r: r["q_score_before"], reverse=True)
        result.update(q_top1_score=ranked[0]["q_score_before"],
            q_top1_success=bool(ranked[0]["success"]),
            q_top2_success=any(bool(r["success"]) for r in ranked[:2]),
            q_topk_success=any(bool(r["success"]) for r in ranked))
    return result


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def assert_finite_json(value, path="$"):
    """Keep numerical failures fatal and identify their location in reports."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite float at {path}: {value!r}")
    if isinstance(value, dict):
        for key, child in value.items():
            assert_finite_json(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            assert_finite_json(child, f"{path}[{index}]")


def online_execution_report(execution):
    """Represent only the executor's *unscored* sentinel as JSON null.

    ExecutionResult.total_score defaults to -inf before candidate ranking.
    Online RL uses execution_reward instead of that ranking score. The same
    executor convention is documented in verify_profile_roundtrip.py.
    No geometry metric or computed score is repaired here.
    """
    payload = copy.deepcopy(execution)
    score, terms = payload.get("total_score"), payload.get("score_terms")
    if not isinstance(terms, dict):
        raise ValueError("execution.score_terms must be a mapping")
    if (score is None or (isinstance(score, float) and score == -math.inf)) and not terms:
        payload["total_score"] = None
        payload["total_score_status"] = "not_applicable_online_execution_reward"
    elif isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
        payload["total_score_status"] = "computed_not_used_for_online_reward"
    else:
        raise ValueError(f"invalid execution.total_score sentinel: {score!r}, score_terms={terms!r}")
    assert_finite_json(payload, "$.execution")
    return payload


def atomic_json(path, value):
    path = Path(path)
    assert_finite_json(value, str(path)+":$")
    temporary = path.with_name(path.name+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def detached_tree(value, device="cpu"):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device).clone()
    if isinstance(value, dict):
        return {k: detached_tree(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [detached_tree(v, device) for v in value]
    return value
