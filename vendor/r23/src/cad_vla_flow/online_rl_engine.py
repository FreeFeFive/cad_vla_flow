"""Collect -> execute -> reward -> update -> resample, with resumable state."""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from cad_vla_flow.online_rl_core import (SCHEMA, ALGORITHM, OnlineValue, OnlineQ, action_signature,
    actor_weights, summarize, atomic_json, atomic_torch, detached_tree, module_credit_breakdown)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def fixed_rng(seed):
    state = rng_state()
    seed_all(seed)
    try:
        yield
    finally:
        restore_rng(state)


class OnlineLoop:
    def __init__(self, runtime, settings, run, config_sha256, resume=None):
        self.runtime, self.settings, self.run = runtime, settings.validate(), Path(run)
        self.config_sha256 = config_sha256
        self.actor_optimizer = torch.optim.AdamW(runtime.actor_parameters, lr=settings.actor_lr, weight_decay=0)
        self.value = OnlineValue(runtime.model.hidden_dim).to(runtime.device)
        self.value_optimizer = torch.optim.AdamW(self.value.parameters(), lr=settings.value_lr, weight_decay=0)
        self.q = OnlineQ(runtime.model.hidden_dim, settings.q_action_width).to(runtime.device)
        self.q_optimizer = torch.optim.AdamW(self.q.parameters(), lr=settings.q_lr, weight_decay=0)
        self.q_replay = []
        self.iteration, self.actor_updates, self.value_updates = 0, 0, 0
        self.best_score, self.best_iteration = None, None
        self.validated_iteration = None
        if resume is not None:
            meta = resume.get("online_rl") or {}
            if (meta.get("schema") != SCHEMA or meta.get("algorithm") != ALGORITHM
                    or meta.get("config_sha256") != config_sha256):
                raise ValueError("online resume configuration/algorithm binding differs")
            self.iteration = int(meta["iteration"])
            self.actor_updates, self.value_updates = int(meta["actor_updates"]), int(meta["value_updates"])
            self.best_score, self.best_iteration = meta["best_score"], meta["best_iteration"]
            self.validated_iteration = meta.get("validated_iteration")
            self.actor_optimizer.load_state_dict(resume["online_actor_optimizer"])
            self.value.load_state_dict(resume["online_value"], strict=True)
            self.value_optimizer.load_state_dict(resume["online_value_optimizer"])
            self.q.load_state_dict(resume["online_q"], strict=True)
            self.q_optimizer.load_state_dict(resume["online_q_optimizer"])
            self.q_replay = list(resume.get("online_q_replay", []))
            restore_rng(resume["online_rng"])
        if self.iteration > settings.iterations:
            raise ValueError("checkpoint is beyond configured final iteration")

    def emit(self, event):
        event = {"time":dt.datetime.now(dt.timezone.utc).isoformat(), **event}
        text = json.dumps(event, ensure_ascii=False, allow_nan=False)
        with (self.run/"online_metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(text+"\n")
        print(text, flush=True)
        atomic_json(self.run/"online_progress.json", event)

    def checkpoint(self, name):
        payload = dict(self.runtime.template)
        payload.update(model=self.runtime.model.state_dict(), step=self.iteration,
            optimizer=None, online_actor_optimizer=self.actor_optimizer.state_dict(),
            online_value_optimizer=self.value_optimizer.state_dict(), online_value=self.value.state_dict(),
            online_q_optimizer=self.q_optimizer.state_dict(), online_q=self.q.state_dict(),
            online_q_replay=self.q_replay,
            online_rng=rng_state(), rl_trained=self.actor_updates>0,
            online_rl=dict(schema=SCHEMA, algorithm=ALGORITHM, config_sha256=self.config_sha256,
                iteration=self.iteration, actor_updates=self.actor_updates, value_updates=self.value_updates,
                best_score=self.best_score, best_iteration=self.best_iteration,
                validated_iteration=self.validated_iteration,
                offline_rl_samples=0, task_horizon="one_complete_CAD_edit", value_target="actual_one_edit_reward",
                q_target="actual_one_edit_reward", q_action_conditioned=True,
                exact_policy_gradient=False, generation_weights_updated=self.actor_updates>0))
        # Keep architecture geometry fields compatible, but truthfully record
        # whether this checkpoint actually contains online actor updates.
        payload["dense1088_architecture"] = {**payload["dense1088_architecture"], "rl_trained":self.actor_updates>0}
        atomic_torch(self.run/name, payload)

    def collect_group(self, split, row, iteration, output):
        task = self.runtime.load_task(split, row)
        traces, records = [], []
        feature = self.runtime.feature(task)
        with torch.no_grad():
            old_value = float(self.value(feature)[0])
        # Cache a single observation per group, not full manifests or datasets.
        atomic_torch(output/"observation.pt", detached_tree(task["observation"]))
        for candidate in range(self.settings.candidates):
            seed = self.settings.seed + (iteration*1_000_000 if split=="train" else 500_000_000) + row*10_000 + candidate*100
            self.emit(dict(event="collecting", iteration=iteration, policy_version=self.actor_updates,
                split=split, row=row, candidate=candidate+1, candidates=self.settings.candidates))
            with fixed_rng(seed):
                trace, record = self.runtime.collect(task, seed, output/f"candidate_{candidate:02d}")
            record.update(policy_version=self.actor_updates, iteration=iteration, value_before_update=old_value)
            credit = module_credit_breakdown(record, task, trace)
            record["module_credit"] = float(credit["total"])
            record["module_credit_breakdown"] = credit
            # Keep Q/V/advantage targets in the same [-1, 1] contract as the
            # real CAD reward while retaining the unscaled components below.
            record["learning_reward"] = max(-1.0, min(1.0,
                float(record["reward"]) + record["module_credit"]))
            with torch.no_grad():
                record["q_score_before"] = float(self.q(feature, action_signature(trace, self.settings.q_action_width, self.runtime.device))[0])
            if record.get("split") != split:
                raise ValueError("candidate dataset role changed")
            atomic_json(output/f"candidate_{candidate:02d}"/"result.json", record)
            atomic_torch(output/f"candidate_{candidate:02d}"/"sampled_action.pt", trace)
            traces.append(trace)
            records.append(record)
        atomic_json(output/"summary.json", {**summarize(records), "records":records})
        return task, feature, traces, records, old_value

    def evaluate(self, iteration):
        attempt = self.new_attempt("validation", iteration)
        groups = []
        # Validation does not alter train RNG, optimizers, value or actor.
        with fixed_rng(self.settings.seed+900_000_000):
            for row in range(min(self.settings.eval_rows, self.runtime.pool_size("val"))):
                output = attempt/f"row_{row:04d}"
                output.mkdir()
                _, _, _, records, _ = self.collect_group("val", row, iteration, output)
                groups.append(summarize(records))
        result = dict(event="validation", iteration=iteration, policy_version=self.actor_updates,
            task_count=len(groups), candidates_per_task=self.settings.candidates,
            mean_reward=sum(g["mean_reward"] for g in groups)/len(groups),
            sample1_success_rate=sum(g["sample1_success"] for g in groups)/len(groups),
            best_of_k_success_rate=sum(g["best_of_k_success"] for g in groups)/len(groups),
            candidate_success_rate=sum(g["candidate_success_rate"] for g in groups)/len(groups),
            compile_rate=sum(g["compile_rate"] for g in groups)/len(groups),
            metrics_scope="actual_one_edit_CAD_execution_not_module_code_accuracy")
        q_groups = [g for g in groups if "q_top1_success" in g]
        if q_groups:
            result.update(q_top1_success_rate=sum(g["q_top1_success"] for g in q_groups)/len(q_groups),
                q_top2_success_rate=sum(g["q_top2_success"] for g in q_groups)/len(q_groups),
                q_topk_success_rate=sum(g["q_topk_success"] for g in q_groups)/len(q_groups),
                selection_policy="Q(s,a) ranking over sampled candidates")
        self.emit(result)
        self.validated_iteration = iteration
        score = result["mean_reward"]
        if self.best_score is None or score > self.best_score:
            self.best_score, self.best_iteration = score, iteration
            self.checkpoint("best.pt")
            atomic_json(self.run/"best_validation.json", result)
        return result

    def new_attempt(self, split, iteration):
        path = self.run/"episodes"/f"{split}_{iteration:05d}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        path.mkdir(parents=True, exist_ok=False)
        return path

    def update(self, task, feature, traces, records, old_value):
        if task["split"] != "train" or any(r["split"] != "train" for r in records):
            raise ValueError("validation/test episodes cannot update policy or value")
        if any(r["policy_version"] != self.actor_updates for r in records):
            raise ValueError("stale actor rollout cannot enter the current online update")
        # A candidate with missing kernel metrics is an evaluator failure, not
        # a geometrical negative example.  Keep it in the audit summary but
        # exclude it from Q, value, replay and actor targets.
        valid = [index for index, record in enumerate(records)
            if record.get("learning_mask", record.get("reward_quality") != "missing_kernel_metrics")]
        if not valid:
            return dict(actor_loss=0.0, value_loss=0.0, q_loss=0.0, q_grad_norm=0.0,
                q_mse=0.0, q_rank_loss=0.0, q_replay_loss=0.0, q_replay_size=len(self.q_replay),
                q_before_mean=0.0, q_after_mean=0.0, q_after_span=0.0, actor_grad_norm=0.0,
                value_grad_norm=0.0, components={}, reward_signal_informative=False,
                actor_usable_candidates=0, actor_update_skipped=True,
                actor_skip_reason="no_quality_checked_candidates", mean_advantage=0.0,
                min_weight=1.0, max_weight=1.0, mean_real_reward=float(torch.tensor(
                    [float(r["reward"]) for r in records]).mean()),
                mean_module_credit=float(torch.tensor([float(r.get("module_credit", 0.0)) for r in records]).mean()),
                mean_learning_reward=float(torch.tensor([float(r.get("learning_reward", r["reward"]))
                    for r in records]).mean()), module_credit_available=0,
                quality_checked_candidates=0, quality_excluded_candidates=len(records),
                actor_updates=self.actor_updates, value_updates=self.value_updates)
        train_records = [records[index] for index in valid]
        train_traces = [traces[index] for index in valid]
        # Keep final CAD reward authoritative while giving the discrete prefix
        # a small local signal when its GT operation is available.
        rewards = torch.tensor([float(r.get("learning_reward", float(r["reward"]) + r.get("module_credit", 0.0)))
            for r in train_records], device=self.runtime.device)
        action_features = torch.stack([action_signature(trace, self.settings.q_action_width, self.runtime.device)
            for trace in train_traces])
        state_features = feature.detach().expand(len(train_records), -1)
        q_prediction = self.q(state_features, action_features)
        q_before = q_prediction.detach()
        for state, action, reward in zip(state_features.detach().cpu(), action_features.detach().cpu(), rewards.detach().cpu()):
            self.q_replay.append((state, action, reward))
        if len(self.q_replay) > self.settings.q_replay_capacity:
            self.q_replay = self.q_replay[-self.settings.q_replay_capacity:]
        q_mse = torch.nn.functional.mse_loss(q_prediction, rewards.detach())
        # MSE alone is weak when the critic starts at zero.  Pairwise ranking
        # directly teaches the ordering that is needed for candidate choice.
        rank_terms = []
        for i in range(len(train_records)):
            for j in range(i + 1, len(train_records)):
                delta = float(rewards[i] - rewards[j])
                if abs(delta) > 1e-6:
                    direction = 1.0 if delta > 0 else -1.0
                    rank_terms.append(torch.nn.functional.softplus(-direction * (q_prediction[i] - q_prediction[j])))
        rank_loss = torch.stack(rank_terms).mean() if rank_terms else q_prediction.sum() * 0.0
        replay_states = torch.stack([item[0] for item in self.q_replay]).to(self.runtime.device)
        replay_actions = torch.stack([item[1] for item in self.q_replay]).to(self.runtime.device)
        replay_rewards = torch.stack([item[2] for item in self.q_replay]).to(self.runtime.device)
        replay_loss = torch.nn.functional.mse_loss(self.q(replay_states, replay_actions), replay_rewards)
        q_loss = q_mse + self.settings.q_rank_weight * rank_loss + self.settings.q_replay_weight * replay_loss
        if not torch.isfinite(q_loss):
            raise FloatingPointError("nonfinite online Q loss")
        self.q_optimizer.zero_grad(set_to_none=True)
        q_loss.backward()
        q_norm = torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.settings.grad_clip)
        if not torch.isfinite(q_norm):
            raise FloatingPointError("nonfinite online Q gradient")
        self.q_optimizer.step()
        with torch.no_grad():
            q_after = self.q(state_features, action_features).detach()
        # Use Q(s,a) as the candidate-specific signal.  Mix in the real reward
        # for the first few sparse batches so an untrained critic cannot erase
        # the only useful ordering signal.
        guided_scores = 0.5 * rewards.detach() + 0.5 * q_after
        if len(train_records) >= 2:
            advantages, weights, informative = actor_weights(
                guided_scores.cpu(), [old_value]*len(train_records), self.settings)
        else:
            advantages = torch.zeros_like(guided_scores.cpu())
            weights = torch.ones_like(guided_scores.cpu())
            informative = False
        q_span = float(q_after.max() - q_after.min())
        has_positive_cad_signal = bool(rewards.max().item() > 0.0)
        q_ready = q_span >= self.settings.min_q_span
        warmup = self.iteration < self.settings.actor_warmup_iterations
        # During the first few train updates, real within-group reward
        # differences are sufficient to start the complete Actor. Q remains
        # in the guided score, and the normal span gate takes over afterward.
        actor_signal = informative and has_positive_cad_signal and (q_ready or warmup)
        # Record the policy snapshot's value before fitting it to this batch.
        value_prediction = self.value(feature.detach()).expand_as(rewards)
        value_loss = torch.nn.functional.mse_loss(value_prediction, rewards.detach())
        if not torch.isfinite(value_loss):
            raise FloatingPointError("nonfinite online value loss")
        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        value_norm = torch.nn.utils.clip_grad_norm_(self.value.parameters(), self.settings.grad_clip)
        if not torch.isfinite(value_norm):
            raise FloatingPointError("nonfinite value gradient")
        self.value_optimizer.step()
        self.value_updates += 1
        actor_loss, actor_norm, components = 0.0, 0.0, {}
        usable = [(trace, weight) for trace, weight in zip(train_traces, weights) if "skeleton" in trace]
        if actor_signal and usable:
            self.actor_optimizer.zero_grad(set_to_none=True)
            for trace, weight in usable:
                loss, parts = self.runtime.actor_loss(task, trace)
                weighted = loss * float(weight) / len(train_records)
                if not torch.isfinite(weighted):
                    raise FloatingPointError("nonfinite weighted actor loss")
                weighted.backward()
                actor_loss += float(weighted.detach())
                for key, part in parts.items():
                    components[key] = components.get(key, 0.0) + float(part.detach())/len(usable)
            norm = torch.nn.utils.clip_grad_norm_(self.runtime.actor_parameters, self.settings.grad_clip)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite online actor gradient")
            actor_norm = float(norm)
            if actor_norm > 0:
                self.actor_optimizer.step()
                self.actor_updates += 1
        self.actor_optimizer.zero_grad(set_to_none=True)
        return dict(actor_loss=actor_loss, value_loss=float(value_loss.detach()),
            q_loss=float(q_loss.detach()), q_grad_norm=float(q_norm),
            q_mse=float(q_mse.detach()), q_rank_loss=float(rank_loss.detach()),
            q_replay_loss=float(replay_loss.detach()), q_replay_size=len(self.q_replay),
            q_before_mean=float(q_before.mean()), q_after_mean=float(q_after.mean()),
            q_after_span=float(q_after.max()-q_after.min()),
            actor_grad_norm=actor_norm, value_grad_norm=float(value_norm), components=components,
            reward_signal_informative=informative, actor_usable_candidates=len(usable),
            actor_update_skipped=not(actor_signal and usable and actor_norm>0),
            actor_skip_reason=(None if actor_signal else ";".join(reason for reason, blocked in (
                ("no_reward_above_zero", not has_positive_cad_signal),
                ("q_span_below_threshold", not q_ready and not warmup),
                ("uniform_guided_signal", not informative)) if blocked) or None),
            mean_advantage=float(advantages.mean()), min_weight=float(weights.min()), max_weight=float(weights.max()),
            mean_real_reward=float(torch.tensor([float(r["reward"]) for r in train_records]).mean()),
            mean_module_credit=float(torch.tensor([float(r.get("module_credit", 0.0)) for r in train_records]).mean()),
            mean_learning_reward=float(rewards.mean()),
            module_credit_available=sum(bool((r.get("module_credit_breakdown") or {}).get("operation", {}).get("available"))
                for r in train_records), quality_checked_candidates=len(train_records),
            quality_excluded_candidates=len(records)-len(train_records),
            actor_updates=self.actor_updates, value_updates=self.value_updates)

    def run_training(self):
        if self.best_score is None:
            self.checkpoint("latest.pt")  # Can resume even if baseline evaluation fails.
            self.evaluate(self.iteration)
            self.checkpoint("latest.pt")
        for iteration in range(self.iteration+1, self.settings.iterations+1):
            attempt = self.new_attempt("train", iteration)
            row = (iteration-1) % self.runtime.pool_size("train")
            task, feature, traces, records, old_value = self.collect_group("train", row, iteration, attempt)
            self.emit(dict(event="updating", iteration=iteration, policy_version=self.actor_updates,
                candidates=len(records), phase="value_fit_and_actor_backward"))
            update = self.update(task, feature, traces, records, old_value)
            self.iteration = iteration
            self.emit({"event":"update", "iteration":iteration, **summarize(records), **update})
            # Persist actor + value + both optimizers before held-out evaluation.
            self.checkpoint("latest.pt")
            if iteration % self.settings.eval_every == 0 or iteration == self.settings.iterations:
                self.evaluate(iteration)
                self.checkpoint("latest.pt")
        # If the process stopped after the final update but before final eval,
        # a resume must still evaluate that actor, even when no update remains.
        # Use checkpoint state, not logs: a crash may happen after logging
        # validation but before its best-score metadata is checkpointed.
        if self.iteration == self.settings.iterations and self.validated_iteration != self.iteration:
            self.evaluate(self.iteration)
        self.checkpoint("latest.pt")
        self.checkpoint("final.pt")
        self.emit(dict(event="complete", iteration=self.iteration, actor_updates=self.actor_updates,
            value_updates=self.value_updates, rl_trained=self.actor_updates>0,
            best_validation_reward=self.best_score, best_iteration=self.best_iteration,
            quality_completion=None, note="Completion does not imply reward improvement; compare baseline and validation."))
