#!/usr/bin/env python3
"""Post-train a discrete Q critic on top of an autonomous v3 checkpoint.

The default run trains Q only.  ``--actor-steps`` explicitly enables the
advantage-weighted discrete Actor update.  Both Profile/Distance Flow modules,
the visual state projection, and the frozen observation frontend remain fixed.
Only the bounded train/val prefixes requested on the command line are used.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src"))
sys.path.insert(0, str(ROOT.parent))

from minimal_cad.data import collate_rows
from minimal_cad.discrete_rl import (
    DiscreteQCritic,
    PostTrainingConfig,
    actor_kl,
    structured_candidate_log_probability,
    candidate_state,
    discrete_candidate_rewards,
    enable_discrete_actor,
    freeze_for_q,
    generate_structured_candidates,
    q_losses,
    q_selection_metrics,
    select_q_indices,
    select_q_candidates,
)
from minimal_cad.io import atomic_checkpoint, atomic_json, digest, source_hashes
from minimal_cad.metrics import discrete_metrics
from minimal_cad.model import MinimalCADModel, ModelConfig


SCHEMA = "cad_autonomous.discrete_post_training.v1"
CHECKPOINT_SCHEMA = "cad_autonomous.checkpoint.v3"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cache_digest(path: Path) -> str:
    return digest(path)


def load_bounded_cache(path: Path, train_limit: int, val_limit: int):
    if not 1 <= train_limit <= 32 or not 1 <= val_limit <= 4:
        raise ValueError("post-training requires train<=32 and val<=4")
    # mmap keeps the source cache read-only and avoids materializing rows that
    # are outside the explicitly requested bounded prefixes.
    cache = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if len(cache.get("train", [])) < train_limit or len(cache.get("val", [])) < val_limit:
        raise ValueError("cache does not contain the requested bounded prefixes")
    return cache, cache["train"][:train_limit], cache["val"][:val_limit]


def load_actor(checkpoint: Path, spec: dict, device: torch.device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint is not an autonomous v3 checkpoint")
    if payload.get("decode_policy") != "autonomous_v3_no_semantic_override":
        raise ValueError("checkpoint decode policy is not the autonomous policy")
    if payload.get("spec") != spec:
        raise ValueError("checkpoint/cache specs differ; use the matching frozen cache")
    model = MinimalCADModel(ModelConfig(**payload["model_config"]),
                            spec["profile_contract"], spec["distance_contract"])
    model.load_state_dict(payload["model"], strict=True)
    model.to(device)
    return model, payload


def _metrics_for_action(action, target):
    return discrete_metrics({"pred": action, "logits": {},
                              "decode_policy": "discrete_q_reranked"}, target)


@torch.no_grad()
def evaluate_split(model, critic, rows, device, candidates, operation_topk, selection_margin,
                   min_q_value=0.0):
    batch = collate_rows(rows, device=device)
    model.eval()
    output = model(batch["features"])
    actions = generate_structured_candidates(
        output, model, batch["features"], candidates=candidates,
        operation_topk=operation_topk)
    rewards = discrete_candidate_rewards(actions, batch["targets"])
    state = candidate_state(output, batch["features"])
    q_values = critic(state, actions)
    selected_indices = select_q_indices(q_values, min_q_gain=selection_margin,
                                        min_q_value=min_q_value)
    selected = select_q_candidates(actions, q_values, min_q_gain=selection_margin,
                                   min_q_value=min_q_value)
    raw_indices = q_values.argmax(-1)
    baseline = _metrics_for_action(output["pred"], batch["targets"])
    reranked = _metrics_for_action(selected, batch["targets"])
    return {
        "baseline": baseline,
        "q_reranked": reranked,
        "candidate_reward_mean": float(rewards["reward"].mean()),
        "candidate_best_reward_mean": float(rewards["reward"].max(-1).values.mean()),
        "baseline_reward_mean": float(rewards["reward"][:, 0].mean()),
        "correct_candidate_recall_at_k": float(rewards["complete"].any(-1).float().mean()),
        "q_top1_complete_rate": float(rewards["complete"].gather(1, selected_indices[:, None]).float().mean()),
        "q_raw_top1_complete_rate": float(rewards["complete"].gather(1, raw_indices[:, None]).float().mean()),
        "q_values_mean": float(q_values.mean()),
        "selection_margin": selection_margin,
        "min_q_value": min_q_value,
        **q_selection_metrics(q_values, rewards["reward"], selected_indices),
        "rows": len(rows),
    }


def _brief(metrics):
    return {key: value for key, value in metrics.items()
            if key in ("operation_accuracy", "pointer_accuracy", "topology_exact",
                       "profile_module_exact", "distance_fsq_accuracy",
                       "whole_action_discrete_exact", "complete_discrete_exact")}


def _critic_selection_score(metrics):
    """Score a critic for deployment without rewarding baseline regressions.

    The frozen supervised Actor is the reference policy.  A critic checkpoint
    is preferred when it has low candidate regret and no negative selected
    reward delta.  Ties keep the earliest checkpoint, which avoids selecting a
    later overfit state when the conservative gate falls back everywhere.
    """
    regret = float(metrics["q_selection_regret_mean"])
    delta = float(metrics["q_selected_vs_baseline_reward_delta"])
    return regret + 2.0 * max(0.0, -delta)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--val-limit", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--operation-topk", type=int, default=4,
                        help="number of Operation branches used for structured candidates")
    parser.add_argument("--q-steps", type=int, default=50)
    parser.add_argument("--actor-steps", type=int, default=0,
                        help="0 keeps the safer Q-only post-training path")
    parser.add_argument("--q-lr", type=float, default=1e-3)
    parser.add_argument("--actor-lr", type=float, default=1e-5)
    parser.add_argument("--supervised-weight", type=float, default=1.0)
    parser.add_argument("--advantage-weight", type=float, default=0.25)
    parser.add_argument("--kl-weight", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--selection-margin", type=float, default=0.10,
                        help="minimum predicted Q gain over baseline before replacing it")
    parser.add_argument("--min-q-value", type=float, default=0.0,
                        help="optional absolute Q threshold for replacement")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260921)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {args.run_dir}")
    if args.q_steps < 1 or args.actor_steps < 0 or args.eval_every < 1:
        raise ValueError("q-steps must be positive, actor-steps nonnegative, eval-every positive")
    if args.selection_margin < 0:
        raise ValueError("selection-margin must be nonnegative")
    if not 0.0 <= args.min_q_value <= 1.0:
        raise ValueError("min-q-value must be in [0,1]")
    if not 2 <= args.candidates <= 8:
        raise ValueError("candidates must be in [2, 8]")
    if not 1 <= args.operation_topk <= min(5, args.candidates):
        raise ValueError("operation-topk must be in [1,min(5,candidates)]")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable")
    seed_all(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    started = time.monotonic()
    cache, train_rows, val_rows = load_bounded_cache(args.cache, args.train_limit, args.val_limit)
    spec = cache["spec"]
    device = torch.device(args.device)
    model, source_payload = load_actor(args.checkpoint, spec, device)
    model.eval()
    freeze_for_q(model)
    train_batch = collate_rows(train_rows, device=device)
    memory_entities = int(train_batch["features"]["entities"].shape[1])
    hidden = int(source_payload["model_config"]["hidden_dim"])
    memory_dim = int(source_payload["model_config"]["memory_dim"])
    critic = DiscreteQCritic(memory_dim + hidden, hidden, memory_entities=memory_entities,
                             config=model.config).to(device)
    q_optimizer = torch.optim.AdamW(critic.parameters(), lr=args.q_lr, weight_decay=0.0)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "schema": SCHEMA,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "cache": str(args.cache.resolve()), "cache_sha256": cache_digest(args.cache),
        "train_count": len(train_rows), "val_count": len(val_rows),
        "candidates": args.candidates, "device": args.device,
        "operation_topk": args.operation_topk,
        "q_steps": args.q_steps, "actor_steps": args.actor_steps,
        "q_lr": args.q_lr, "actor_lr": args.actor_lr,
        "supervised_weight": args.supervised_weight,
        "advantage_weight": args.advantage_weight, "kl_weight": args.kl_weight,
        "temperature": args.temperature, "seed": args.seed,
        "selection_margin": args.selection_margin,
        "min_q_value": args.min_q_value,
        "q_selection_policy": "baseline_safe_relative_gain_v2",
        "flow_updated": False, "continuous_rl_enabled": False,
        "frontend_updated": False, "action_embedding": "structured_discrete_v1",
        "reward_scope": "module_labels_and_discrete_validity_no_continuous_flow_reward",
        "source_hashes": source_hashes(ROOT),
    }
    atomic_json(args.run_dir / "config.json", config)
    atomic_json(args.run_dir / "status.json", {"status": "Q_TRAINING", "step": 0})
    metrics = []
    best_critic_state = None
    best_selection_score = None
    best_q_step = None
    for step in range(1, args.q_steps + 1):
        model.eval(); critic.train(); q_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            output = model(train_batch["features"])
            actions = generate_structured_candidates(
                output, model, train_batch["features"], candidates=args.candidates,
                operation_topk=args.operation_topk)
            rewards = discrete_candidate_rewards(actions, train_batch["targets"])["reward"]
            state = candidate_state(output, train_batch["features"])
        q_values = critic(state, actions)
        loss, parts = q_losses(q_values, rewards)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite Q loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        q_optimizer.step()
        event = {"event": "q_update", "step": step, "loss": float(loss.detach()),
                 **{key: float(value) for key, value in parts.items()},
                 "reward_mean": float(rewards.mean()), "elapsed_seconds": time.monotonic() - started}
        metrics.append(event)
        if step == 1 or step % args.eval_every == 0 or step == args.q_steps:
            train_eval = evaluate_split(model, critic, train_rows, device, args.candidates,
                                        args.operation_topk,
                                        args.selection_margin, args.min_q_value)
            val_eval = evaluate_split(model, critic, val_rows, device, args.candidates,
                                      args.operation_topk,
                                      args.selection_margin, args.min_q_value)
            event.update({"train": train_eval, "val": val_eval})
            selection_score = _critic_selection_score(train_eval)
            event["selection_score"] = selection_score
            if best_selection_score is None or selection_score < best_selection_score:
                best_selection_score = selection_score
                best_q_step = step
                best_critic_state = copy.deepcopy(critic.state_dict())
            atomic_json(args.run_dir / f"q_eval_{step:05d}.json", event)
            atomic_json(args.run_dir / "status.json", {"status": "Q_TRAINING", "step": step,
                                                         "train_q": _brief(train_eval["q_reranked"]),
                                                         "val_q": _brief(val_eval["q_reranked"])})
            print(json.dumps({"stage": "q", "step": step, "loss": event["loss"],
                              "train_q": _brief(train_eval["q_reranked"]),
                              "val_q": _brief(val_eval["q_reranked"])}, ensure_ascii=False), flush=True)
    if best_critic_state is None:
        raise RuntimeError("Q training produced no evaluable critic checkpoint")
    critic.load_state_dict(best_critic_state, strict=True)
    config["q_best_step"] = best_q_step
    config["q_best_selection_score"] = best_selection_score
    atomic_json(args.run_dir / "config.json", config)
    atomic_checkpoint(args.run_dir / "q_critic.pt", {
        "schema": "cad_autonomous.discrete_q_critic.v1", "config": config,
        "model_config": source_payload["model_config"], "spec": spec,
        "memory_entities": memory_entities, "state_dim": memory_dim + hidden,
        "critic": critic.state_dict(), "optimizer": q_optimizer.state_dict(),
        "selection_margin": args.selection_margin, "min_q_value": args.min_q_value,
        "q_best_step": best_q_step,
    })

    actor_updates = 0
    if args.actor_steps:
        # Reference policy is the original post-SFT actor used by the KL anchor.
        reference = copy.deepcopy(model).to(device).eval()
        freeze_for_q(reference)
        enable_discrete_actor(model)
        actor_optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=args.actor_lr, weight_decay=0.0)
        for step in range(1, args.actor_steps + 1):
            model.train(); critic.eval(); actor_optimizer.zero_grad(set_to_none=True)
            output = model(train_batch["features"])
            with torch.no_grad():
                actions = generate_structured_candidates(
                    output, model, train_batch["features"], candidates=args.candidates,
                    operation_topk=args.operation_topk)
                q_values = critic(candidate_state(output, train_batch["features"]), actions)
                # The frozen Actor candidate is the reference action.  Weight
                # alternatives by their Q advantage over that candidate;
                # softmaxing absolute Q values can push the Actor toward a
                # uniformly bad candidate set even when every alternative is
                # worse than baseline.
                advantages = q_values - q_values[:, :1]
                weights = F.softmax(advantages / max(args.temperature, 1e-4), dim=-1)
                reference_output = reference(train_batch["features"])
            logprob = structured_candidate_log_probability(
                model, train_batch["features"], actions)
            advantage_loss = -(weights.detach() * logprob).sum(-1).mean()
            supervised_loss, _ = model.discrete_loss(output, train_batch["targets"])
            kl = actor_kl(output, reference_output)
            loss = (args.supervised_weight * supervised_loss +
                    args.advantage_weight * advantage_loss + args.kl_weight * kl)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite Actor post-training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([parameter for parameter in model.parameters()
                                            if parameter.requires_grad], 1.0)
            actor_optimizer.step()
            actor_updates += 1
            event = {"event": "actor_update", "step": step, "loss": float(loss.detach()),
                     "supervised_loss": float(supervised_loss.detach()),
                     "advantage_loss": float(advantage_loss.detach()), "kl": float(kl.detach()),
                     "elapsed_seconds": time.monotonic() - started}
            metrics.append(event)
            if step == 1 or step % args.eval_every == 0 or step == args.actor_steps:
                train_eval = evaluate_split(model, critic, train_rows, device, args.candidates,
                                            args.operation_topk,
                                            args.selection_margin, args.min_q_value)
                val_eval = evaluate_split(model, critic, val_rows, device, args.candidates,
                                          args.operation_topk,
                                          args.selection_margin, args.min_q_value)
                event.update({"train": train_eval, "val": val_eval})
                atomic_json(args.run_dir / f"actor_eval_{step:05d}.json", event)
                print(json.dumps({"stage": "actor", "step": step, "loss": event["loss"],
                                  "train_q": _brief(train_eval["q_reranked"]),
                                  "val_q": _brief(val_eval["q_reranked"])}, ensure_ascii=False), flush=True)
        reference = None

    final = {
        "status": "COMPLETE", "schema": SCHEMA, "config": config,
        "actor_updates": actor_updates, "q_updates": args.q_steps,
        "flow_updated": False, "continuous_rl_enabled": False,
        "frontend_updated": False,
        "train": evaluate_split(model, critic, train_rows, device, args.candidates,
                                args.operation_topk,
                                args.selection_margin, args.min_q_value),
        "val": evaluate_split(model, critic, val_rows, device, args.candidates,
                              args.operation_topk,
                              args.selection_margin, args.min_q_value),
        "quality_scope": "discrete_module_and_Q_ranking; CAD execution is a separate validation stage",
        "elapsed_seconds": time.monotonic() - started,
    }
    atomic_json(args.run_dir / "metrics.json", {"events": metrics})
    atomic_json(args.run_dir / "final_metrics.json", final)
    # Keep the v3 checkpoint contract so the resulting Actor can be consumed by
    # the normal loader; the separate q_critic.pt is required for reranking.
    actor_payload = dict(source_payload)
    actor_payload.update({"model": model.state_dict(), "rl_posttraining": config,
                          "rl_q_checkpoint": str((args.run_dir / "q_critic.pt").resolve())})
    atomic_checkpoint(args.run_dir / "final.pt", actor_payload)
    atomic_json(args.run_dir / "status.json", {"status": "COMPLETE", "q_updates": args.q_steps,
                                                 "actor_updates": actor_updates,
                                                 "flow_updated": False,
                                                 "continuous_rl_enabled": False,
                                                 "frontend_updated": False})
    print("RUN_COMPLETE=" + str(args.run_dir), flush=True)


if __name__ == "__main__":
    main()
