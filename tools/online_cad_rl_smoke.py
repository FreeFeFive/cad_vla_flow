#!/usr/bin/env python3
"""Train a discrete Q critic from real FreeCAD terminal feedback.

This is intentionally a bounded online experiment.  The frozen Actor emits
hard-negative discrete candidates, each candidate is compiled and executed by
FreeCAD, and the critic is regressed against a terminal reward derived only
from that execution.  Ground-truth action labels are retained in the records
for diagnostics but never select a candidate or create a Q target.

The default panel is the previously generated seen-part variation panel.  An
explicit ``--cache`` mode can instead use a bounded prefix of an admitted
autonomous cache (up to 128 train rows and 4 val rows) without recomputing the
frozen Sonata features.  Flow remains frozen; Actor updates are opt-in.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (
    ROOT,
    ROOT.parent,
    ROOT.parent / "CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from minimal_cad.cad_validation import DEFAULT_THRESHOLDS, execute_prediction
from minimal_cad.data import (DEFAULT_CHECKPOINT, DEFAULT_CONFIG, collate_rows,
                              configure_legacy, frozen_features, load_frozen_c,
                              load_source)
from minimal_cad.discrete_rl import (DiscreteQCritic, candidate_state,
                                     actor_kl, enable_discrete_actor, freeze_for_q,
                                     generate_structured_candidates, q_losses,
                                     q_selection_metrics, select_q_indices,
                                     structured_candidate_log_probability)
from minimal_cad.io import append_json, atomic_checkpoint, atomic_json, digest, source_hashes
from minimal_cad.model import MinimalCADModel, ModelConfig
from tools.infer_seen_variations_discrete_rl import (_build_record, _find_case)
from tools.prepare_autonomous_cache import REMOVED_FEATURES
from tools.run_seen_part_variations import _ProbeBase, unique_base_records


SCHEMA = "cad_autonomous.online_cad_rl_smoke.v1"
Q_SCHEMA = "cad_autonomous.online_terminal_q_critic.v1"
DEFAULT_BASE_CACHE = ROOT.parent / (
    "cad_vla_flow_runs/cad_samepart128_smoke_20260920_v13/cache/cache.pt")
DEFAULT_MODEL_CACHE = ROOT.parent / (
    "cad_vla_flow_runs/cad_autonomous_real512_20260920_v1/cache512/cache.pt")
DEFAULT_ACTOR = ROOT.parent / (
    "cad_vla_flow_runs/cad_autonomous_real512_20260920_v1/train_v1/final.pt")
DEFAULT_PANEL = ROOT.parent / (
    "cad_vla_flow_runs/cad_seen_variations_real512_20260920_v1")
DEFAULT_DISTANCE_PANEL = ROOT.parent / (
    "cad_vla_flow_runs/cad_seen_distance_only_real512_20260921_v2")
DEFAULT_TRAIN_CASES = (
    "profile_01_base01", "support_01_base03",
)
DEFAULT_VAL_CASES = (
    "profile_00_base00", "support_00_base01",
    "operation_00_base03", "distance_00_base00",
)


def _plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    return value


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _bounded_quality(value, bound):
    if not _finite(value) or not _finite(bound) or float(bound) <= 0:
        return None
    return max(0.0, min(1.0, 1.0 - float(value) / float(bound)))


def terminal_reward(result: dict) -> tuple[float, dict]:
    """Convert one real executor result into a bounded terminal reward.

    Compile/execution validity is rewarded, while the available geometric
    metrics provide a smooth signal.  Missing metrics are not silently treated
    as success.  Strict quality success is reserved for reward 1.0.
    """
    if result.get("success") is True:
        return 1.0, {"terminal": "strict_success", "components": {"strict": 1.0}}
    execution = result.get("execution") or {}
    if not execution:
        if result.get("stage") == "compiled":
            return 0.05, {"terminal": "compiled_only", "components": {"compiled": 1.0}}
        return 0.0, {"terminal": "compile_failed", "components": {}}
    if execution.get("executed") is not True:
        return 0.02, {"terminal": "execution_failed", "components": {"executed": 0.0}}
    if execution.get("solid_valid") is not True:
        return 0.08, {"terminal": "invalid_solid", "components": {"executed": 1.0}}

    thresholds = {**DEFAULT_THRESHOLDS,
                  **(result.get("quality") or {}).get("thresholds", {})}
    metrics = execution.get("metrics") or {}
    components = {"executed": 1.0, "solid_valid": 1.0}
    values = []
    for metric, threshold_key in (
        ("point_chamfer_norm", "max_point_chamfer_norm"),
        ("volume_rel_error", "max_volume_rel_error"),
        ("area_rel_error", "max_area_rel_error"),
        ("kernel_symmetric_difference_rel_change",
         "max_kernel_symmetric_difference_rel_change"),
    ):
        score = _bounded_quality(metrics.get(metric), thresholds.get(threshold_key))
        if score is not None:
            components[metric] = score
            values.append(score)
    fscore = metrics.get("point_fscore_2pct")
    if _finite(fscore):
        score = max(0.0, min(1.0, float(fscore)))
        components["point_fscore_2pct"] = score
        values.append(score)
    result_body = metrics.get("serialized_result_body_count", metrics.get("result_body_count"))
    target_body = metrics.get("serialized_target_body_count", metrics.get("target_body_count"))
    if result_body is not None and target_body is not None:
        score = 1.0 if result_body == target_body else 0.0
        components["body_count_match"] = score
        values.append(score)
    # A valid solid is useful even if a geometry worker failed to expose all
    # metrics, but the reward remains below strict success in that case.
    geometry = sum(values) / len(values) if values else 0.0
    reward = min(0.99, 0.25 + 0.75 * geometry)
    return float(reward), {"terminal": "valid_non_strict", "components": components}


def _load_records(args, spec, device):
    base_cache = torch.load(args.base_cache, map_location="cpu",
                            weights_only=False, mmap=True)
    bases = unique_base_records(base_cache)
    _, _, _, _, _, legacy = load_source(DEFAULT_CONFIG, train_limit=1, val_limit=1)
    dataset = _ProbeBase(bases, legacy["train"])
    cases = []
    for split, case_ids in (("train", args.train_case), ("val", args.val_case)):
        for case_id in case_ids:
            if any(existing["case_id"] == case_id for existing in cases):
                raise ValueError(f"case appears in both splits: {case_id}")
            run, entry = _find_case(case_id, args.panel, args.distance_panel)
            record = _build_record(entry, run, bases, dataset, spec)
            record["online_split"] = split
            record["case_id"] = case_id
            cases.append(record)

    source_config, source_receipt, source_vocab, _, _, _ = load_source(
        DEFAULT_CONFIG, train_limit=1, val_limit=1)
    frontend, _ = load_frozen_c(DEFAULT_CHECKPOINT, source_config, source_receipt,
                                 source_vocab, device)
    for record in cases:
        features = frozen_features(frontend, record["observation"], device)
        for key in REMOVED_FEATURES:
            features.pop(key, None)
        record["features"] = features
    del frontend
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cases


def _load_cache_records(args, spec):
    """Load complete frozen rows from an admitted cache without new frontend work."""
    cache = torch.load(args.cache, map_location="cpu", weights_only=False, mmap=True)
    if cache.get("spec") != spec:
        raise ValueError("cache and Actor specs differ")
    records = []
    for split, limit in (("train", args.train_limit), ("val", args.val_limit)):
        rows = cache.get(split, [])
        if len(rows) < limit:
            raise ValueError(f"cache {split} has {len(rows)} rows, requested {limit}")
        for index, row in enumerate(rows[:limit]):
            record = {
                "features": dict(row["features"]),
                "targets": dict(row["targets"]),
                "metadata": dict(row["metadata"]),
                "online_split": split,
                "case_id": f"{split}_{index:04d}_{row['metadata'].get('sample_id', index)}",
            }
            records.append(record)
    return records


def _load_actor(actor_path: Path, spec: dict, device: torch.device):
    payload = torch.load(actor_path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "cad_autonomous.checkpoint.v3":
        raise ValueError("actor checkpoint is not an autonomous v3 checkpoint")
    if payload.get("decode_policy") != "autonomous_v3_no_semantic_override":
        raise ValueError("actor checkpoint uses a non-autonomous decode policy")
    if payload.get("spec") != spec:
        raise ValueError("actor and model/cache specs differ")
    model = MinimalCADModel(ModelConfig(**payload["model_config"]),
                            spec["profile_contract"], spec["distance_contract"])
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    freeze_for_q(model)
    return model, payload


def _prediction_at(full_prediction, row_index):
    return {key: _plain(value[row_index]) if isinstance(value, torch.Tensor) else value
            for key, value in full_prediction.items()}


def _execute_candidates(records, model, batch, spec, args, run_dir, split, phase="pre_actor"):
    """Execute all candidates and return rewards, state, and replay rows."""
    model.eval()
    with torch.no_grad():
        output = model(batch["features"])
        actions = generate_structured_candidates(
            output, model, batch["features"], candidates=args.candidates,
            operation_topk=args.operation_topk)
        # Inference-mode tensors cannot be saved by autograd during the later
        # Q update.  Clone the frozen Actor outputs into ordinary leaf tensors.
        actions = {name: value.detach().clone() for name, value in actions.items()}
        states = candidate_state(output, batch["features"]).detach().clone()

    rewards = torch.zeros(len(records), args.candidates, device=states.device)
    replay_rows = []
    config = {"spec": spec, "cad_validation": {
        "freecad_cmd": args.freecad_cmd,
        "timeout": args.timeout,
        "point_sample_count": args.point_sample_count,
    }}
    for candidate_index in range(args.candidates):
        with torch.no_grad():
            candidate_codes = {name: value[:, candidate_index]
                               for name, value in actions.items()}
            full_prediction = model.sample_flow(output, codes_from=candidate_codes)
        for row_index, record in enumerate(records):
            case_id = record["case_id"]
            candidate_dir = (run_dir / "cad" / phase / split / case_id /
                             f"candidate_{candidate_index:02d}")
            prediction = _prediction_at(full_prediction, row_index)
            result = execute_prediction(record, prediction, candidate_dir, config)
            reward, reward_info = terminal_reward(result)
            rewards[row_index, candidate_index] = reward
            execution = result.get("execution") or {}
            metrics = execution.get("metrics") or {}
            replay = {
                "schema": "cad_autonomous.online_terminal_replay.v1",
                "split": split, "case_id": case_id,
                "candidate_index": candidate_index,
                "current_step": record["metadata"].get("current_step"),
                "target_step": record["metadata"].get("target_step"),
                "prediction_path": result.get("prediction_path"),
                "result_path": str(candidate_dir / "result.json"),
                "stage": result.get("stage"),
                "compiled": result.get("stage") in ("compiled", "executed"),
                "executed": execution.get("executed") is True,
                "solid_valid": execution.get("solid_valid") is True,
                "strict_success": result.get("success") is True,
                "quality_rejections": result.get("quality_rejections", []),
                "error": result.get("error") or execution.get("error"),
                "reward": reward, "reward_info": reward_info,
                "metrics": {key: metrics.get(key) for key in (
                    "point_chamfer_norm", "point_fscore_2pct", "volume_rel_error",
                    "area_rel_error", "kernel_symmetric_difference_rel_change",
                    "kernel_metric_available", "serialized_result_body_count",
                    "serialized_target_body_count")},
            }
            append_json(run_dir / "replay.jsonl", replay)
            replay_rows.append(replay)
            print(json.dumps({"stage": "cad", "split": split,
                              "case_id": case_id, "candidate": candidate_index,
                              "reward": reward, "executed": replay["executed"],
                              "strict_success": replay["strict_success"]},
                             ensure_ascii=False), flush=True)
    return output, actions, states, rewards, replay_rows


def _evaluate(critic, states, actions, rewards, replay_rows, split, case_order, margin):
    candidate_count = int(actions["operation"].shape[1])
    flags = {}
    for case_id in case_order:
        rows = [row for row in replay_rows
                if row["split"] == split and row["case_id"] == case_id]
        if len(rows) != candidate_count:
            raise ValueError(f"replay candidate count mismatch for {split}/{case_id}")
        flags[case_id] = rows
    executed = torch.tensor(
        [[row["executed"] for row in flags[case_id]] for case_id in case_order],
        device=rewards.device, dtype=torch.bool)
    strict_success = torch.tensor(
        [[row["strict_success"] for row in flags[case_id]] for case_id in case_order],
        device=rewards.device, dtype=torch.bool)
    values = critic(states, actions)
    selected = select_q_indices(values, min_q_gain=margin)
    ranking = q_selection_metrics(values, rewards, selected)
    ranking.update({
        "split": split,
        "baseline_executed_rate": float(executed[:, 0].float().mean()),
        "raw_selected_executed_rate": float(executed.gather(1, values.argmax(-1)[:, None]).float().mean()),
        "gated_selected_executed_rate": float(executed.gather(1, selected[:, None]).float().mean()),
        "baseline_strict_success_rate": float(strict_success[:, 0].float().mean()),
        "raw_selected_strict_success_rate": float(strict_success.gather(1, values.argmax(-1)[:, None]).float().mean()),
        "gated_selected_strict_success_rate": float(strict_success.gather(1, selected[:, None]).float().mean()),
        "reward_mean": float(rewards.mean()),
        "baseline_reward_mean": float(rewards[:, 0].mean()),
        "best_reward_mean": float(rewards.max(-1).values.mean()),
    })
    return values, selected, ranking


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-cache", type=Path, default=DEFAULT_BASE_CACHE)
    parser.add_argument("--cache", type=Path, default=None,
                        help="admitted autonomous cache; enables up to train=128, val=4")
    parser.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--distance-panel", type=Path, default=DEFAULT_DISTANCE_PANEL)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--train-case", nargs="+", default=list(DEFAULT_TRAIN_CASES))
    parser.add_argument("--val-case", nargs="+", default=list(DEFAULT_VAL_CASES))
    parser.add_argument("--train-limit", type=int, default=2)
    parser.add_argument("--val-limit", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--operation-topk", type=int, default=4)
    parser.add_argument("--q-steps", type=int, default=20)
    parser.add_argument("--q-lr", type=float, default=1e-3)
    parser.add_argument("--actor-steps", type=int, default=1)
    parser.add_argument("--actor-lr", type=float, default=1e-5)
    parser.add_argument("--advantage-weight", type=float, default=0.25)
    parser.add_argument("--supervised-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=0.05)
    parser.add_argument("--selection-margin", type=float, default=0.10)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--point-sample-count", type=int, default=4096)
    parser.add_argument("--freecad-cmd", default="/usr/lib/freecad/bin/freecadcmd-python3")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {args.run_dir}")
    if args.cache is None:
        if not 1 <= len(args.train_case) <= 32 or not 1 <= len(args.val_case) <= 4:
            raise ValueError("panel mode requires train<=32 and val<=4")
        if set(args.train_case) & set(args.val_case):
            raise ValueError("train and val cases must be disjoint")
    else:
        if not 1 <= args.train_limit <= 128 or not 1 <= args.val_limit <= 4:
            raise ValueError("cache mode requires train<=128 and val<=4")
    if not 2 <= args.candidates <= 8:
        raise ValueError("candidates must be in [2,8]")
    if not 1 <= args.operation_topk <= 5:
        raise ValueError("operation-topk must be in [1,5]")
    if args.operation_topk > args.candidates:
        raise ValueError("operation-topk cannot exceed candidates")
    if (args.q_steps < 1 or args.q_lr <= 0 or args.actor_steps < 0 or
            args.actor_lr <= 0 or args.advantage_weight < 0 or
            args.supervised_weight < 0 or args.kl_weight < 0 or
            args.selection_margin < 0):
        raise ValueError("invalid Q/Actor learning configuration")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable")
    if not Path(args.freecad_cmd).is_file():
        raise FileNotFoundError(f"FreeCAD command is unavailable: {args.freecad_cmd}")

    configure_legacy()
    started = time.monotonic()
    device = torch.device(args.device)
    actor_payload = torch.load(args.actor, map_location="cpu", weights_only=False)
    spec = actor_payload["spec"]
    records = (_load_cache_records(args, spec) if args.cache is not None
               else _load_records(args, spec, device))
    train_records = [row for row in records if row["online_split"] == "train"]
    val_records = [row for row in records if row["online_split"] == "val"]
    train_batch = collate_rows(train_records, device=device)
    val_batch = collate_rows(val_records, device=device)
    model, actor_payload = _load_actor(args.actor, spec, device)
    memory_entities = int(train_batch["features"]["entities"].shape[1])
    hidden = int(actor_payload["model_config"]["hidden_dim"])
    memory_dim = int(actor_payload["model_config"]["memory_dim"])
    critic = DiscreteQCritic(memory_dim + hidden, hidden,
                             memory_entities=memory_entities, config=model.config).to(device)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=args.q_lr, weight_decay=0.0)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run_dir / "config.json", {
        "schema": SCHEMA, "base_cache": str(args.base_cache.resolve()),
        "cache": str(args.cache.resolve()) if args.cache is not None else None,
        "base_cache_sha256": digest(args.base_cache), "actor": str(args.actor.resolve()),
        "actor_sha256": digest(args.actor), "panel": str(args.panel.resolve()),
        "train_count": len(train_records), "val_count": len(val_records),
        "train_limit": args.train_limit if args.cache is not None else None,
        "val_limit": args.val_limit if args.cache is not None else None,
        "train_cases": ([row["case_id"] for row in train_records]
                        if args.cache is not None else args.train_case),
        "val_cases": ([row["case_id"] for row in val_records]
                      if args.cache is not None else args.val_case),
        "candidates": args.candidates, "operation_topk": args.operation_topk,
        "q_steps": args.q_steps, "q_lr": args.q_lr,
        "actor_steps": args.actor_steps, "actor_lr": args.actor_lr,
        "advantage_weight": args.advantage_weight,
        "supervised_weight": args.supervised_weight, "kl_weight": args.kl_weight,
        "selection_margin": args.selection_margin, "device": args.device,
        "flow_updated": False, "actor_updated": args.actor_steps > 0,
        "labels_used_for_selection": False,
        "reward_source": "FreeCAD_compile_execution_geometry_terminal_feedback",
        "source_hashes": source_hashes(ROOT),
    })
    atomic_json(args.run_dir / "status.json", {"status": "CAD_COLLECTING", "step": 0})

    train_output, train_actions, train_states, train_rewards, replay = _execute_candidates(
        train_records, model, train_batch, spec, args, args.run_dir, "train", "pre_actor")
    val_output, val_actions, val_states, val_rewards, val_replay = _execute_candidates(
        val_records, model, val_batch, spec, args, args.run_dir, "val", "pre_actor")
    replay.extend(val_replay)
    # Candidate execution order is deterministic: each case has K rows.  The
    # evaluator reconstructs execution flags by case id, independently of Q.
    train_case_order = [row["case_id"] for row in train_records]
    val_case_order = [row["case_id"] for row in val_records]
    events = []
    best_state = None
    best_score = None
    for step in range(1, args.q_steps + 1):
        critic.train(); optimizer.zero_grad(set_to_none=True)
        train_values = critic(train_states, train_actions)
        loss, parts = q_losses(train_values, train_rewards)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite online Q loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        optimizer.step()
        event = {"event": "online_q_update", "step": step, "loss": float(loss.detach()),
                 **{key: float(value) for key, value in parts.items()},
                 "train_reward_mean": float(train_rewards.mean()),
                 "elapsed_seconds": time.monotonic() - started}
        if step == 1 or step == args.q_steps or step % max(1, args.q_steps // 5) == 0:
            critic.eval()
            train_values, train_selected, train_eval = _evaluate(
                critic, train_states, train_actions, train_rewards, replay, "train",
                train_case_order, args.selection_margin)
            val_values, val_selected, val_eval = _evaluate(
                critic, val_states, val_actions, val_rewards, replay, "val",
                val_case_order, args.selection_margin)
            event["train"] = train_eval; event["val"] = val_eval
            score = float(val_eval["q_selection_regret_mean"] +
                          2.0 * max(0.0, -val_eval["q_selected_vs_baseline_reward_delta"]))
            event["selection_score"] = score
            if best_score is None or score < best_score:
                best_score = score
                best_state = copy.deepcopy(critic.state_dict())
            atomic_json(args.run_dir / f"q_eval_{step:05d}.json", event)
            atomic_json(args.run_dir / "status.json", {"status": "Q_TRAINING", "step": step,
                                                         "train": train_eval, "val": val_eval})
            print(json.dumps({"stage": "q", "step": step, "loss": event["loss"],
                              "train_regret": train_eval["q_selection_regret_mean"],
                              "val_regret": val_eval["q_selection_regret_mean"],
                              "val_fallback": val_eval["q_baseline_fallback_rate"]},
                             ensure_ascii=False), flush=True)
        events.append(event)
    if best_state is None:
        raise RuntimeError("online Q training produced no checkpoint")
    critic.load_state_dict(best_state, strict=True)
    critic.eval()
    final_train_values, final_train_selected, final_train = _evaluate(
        critic, train_states, train_actions, train_rewards, replay, "train",
        train_case_order, args.selection_margin)
    final_val_values, final_val_selected, final_val = _evaluate(
        critic, val_states, val_actions, val_rewards, replay, "val",
        val_case_order, args.selection_margin)

    actor_events = []
    post_train = None
    post_val = None
    if args.actor_steps:
        # Only the discrete Actor is updated here.  The observation frontend
        # and both continuous Flow modules remain frozen.
        reference = copy.deepcopy(model).to(device).eval()
        freeze_for_q(reference)
        enable_discrete_actor(model)
        actor_optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=args.actor_lr, weight_decay=0.0)
        for actor_step in range(1, args.actor_steps + 1):
            model.train()
            actor_optimizer.zero_grad(set_to_none=True)
            actor_output = model(train_batch["features"])
            with torch.no_grad():
                q_values = critic(candidate_state(actor_output, train_batch["features"]),
                                  train_actions)
                advantages = q_values - q_values[:, :1]
                positive = advantages.clamp_min(0.0)
                weights = positive / positive.sum(-1, keepdim=True).clamp_min(1e-6)
                reference_output = reference(train_batch["features"])
            logprob = structured_candidate_log_probability(
                model, train_batch["features"], train_actions)
            advantage_loss = -(weights.detach() * logprob).sum(-1).mean()
            supervised_loss, _ = model.discrete_loss(actor_output, train_batch["targets"])
            kl = actor_kl(actor_output, reference_output)
            actor_loss = (args.supervised_weight * supervised_loss +
                          args.advantage_weight * advantage_loss +
                          args.kl_weight * kl)
            if not torch.isfinite(actor_loss):
                raise FloatingPointError("nonfinite online Actor loss")
            actor_loss.backward()
            trainable = [parameter for parameter in model.parameters()
                         if parameter.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            actor_optimizer.step()
            actor_event = {
                "event": "online_actor_update", "step": actor_step,
                "loss": float(actor_loss.detach()),
                "supervised_loss": float(supervised_loss.detach()),
                "advantage_loss": float(advantage_loss.detach()),
                "kl": float(kl.detach()),
                "positive_advantage_fraction": float(positive.gt(0).float().mean()),
                "elapsed_seconds": time.monotonic() - started,
            }
            actor_events.append(actor_event)
            atomic_json(args.run_dir / f"actor_update_{actor_step:05d}.json", actor_event)
            print(json.dumps({"stage": "actor", "step": actor_step,
                              "loss": actor_event["loss"],
                              "positive_advantage_fraction": actor_event["positive_advantage_fraction"]},
                             ensure_ascii=False), flush=True)

        freeze_for_q(model)
        model.eval()
        actor_payload_post = dict(actor_payload)
        actor_payload_post.update({
            "model": model.state_dict(),
            "online_actor_update": {
                "actor_steps": args.actor_steps,
                "reward_source": "FreeCAD_terminal_feedback",
                "structured_operation_topk": args.operation_topk,
                "flow_updated": False,
                "frontend_updated": False,
            },
        })
        atomic_checkpoint(args.run_dir / "actor_post.pt", actor_payload_post)

        _, post_train_actions, post_train_states, post_train_rewards, post_train_replay = _execute_candidates(
            train_records, model, train_batch, spec, args, args.run_dir, "train", "post_actor")
        _, post_val_actions, post_val_states, post_val_rewards, post_val_replay = _execute_candidates(
            val_records, model, val_batch, spec, args, args.run_dir, "val", "post_actor")
        post_replay = post_train_replay + post_val_replay
        _, post_train_selected, post_train = _evaluate(
            critic, post_train_states, post_train_actions, post_train_rewards,
            post_replay, "train", train_case_order, args.selection_margin)
        _, post_val_selected, post_val = _evaluate(
            critic, post_val_states, post_val_actions, post_val_rewards,
            post_replay, "val", val_case_order, args.selection_margin)
        post_train["selected_indices"] = post_train_selected.detach().cpu().tolist()
        post_val["selected_indices"] = post_val_selected.detach().cpu().tolist()

    q_payload = {
        "schema": Q_SCHEMA, "critic": critic.state_dict(), "spec": spec,
        "model_config": actor_payload["model_config"],
        "memory_entities": memory_entities, "selection_margin": args.selection_margin,
        "reward_source": "FreeCAD_terminal_feedback", "flow_updated": False,
        "actor_updated": bool(actor_events), "actor_updates": len(actor_events),
        "train_cases": train_case_order,
        "val_cases": val_case_order,
    }
    atomic_checkpoint(args.run_dir / "q_critic.pt", q_payload)
    final_metrics = {
        "status": "COMPLETE", "schema": SCHEMA, "train": final_train,
        "val": final_val, "train_rewards": train_rewards.detach().cpu().tolist(),
        "val_rewards": val_rewards.detach().cpu().tolist(),
        "train_q_values": final_train_values.detach().cpu().tolist(),
        "val_q_values": final_val_values.detach().cpu().tolist(),
        "train_selected_indices": final_train_selected.detach().cpu().tolist(),
        "val_selected_indices": final_val_selected.detach().cpu().tolist(),
        "q_updates": args.q_steps, "actor_updates": len(actor_events),
        "flow_updated": False, "actor_updated": bool(actor_events),
        "labels_used_for_selection": False,
        "elapsed_seconds": time.monotonic() - started,
    }
    if post_train is not None and post_val is not None:
        final_metrics.update({
            "post_actor_train": post_train,
            "post_actor_val": post_val,
            "post_actor_train_rewards": post_train_rewards.detach().cpu().tolist(),
            "post_actor_val_rewards": post_val_rewards.detach().cpu().tolist(),
        })
    atomic_json(args.run_dir / "final_metrics.json", final_metrics)
    atomic_json(args.run_dir / "metrics.json", {
        "events": events, "actor_events": actor_events,
        "post_actor": bool(actor_events),
    })
    atomic_json(args.run_dir / "status.json", {"status": "COMPLETE", "q_updates": args.q_steps,
                                                 "actor_updates": len(actor_events),
                                                 "flow_updated": False,
                                                 "actor_updated": bool(actor_events)})
    print("RUN_COMPLETE=" + str(args.run_dir), flush=True)


if __name__ == "__main__":
    main()
