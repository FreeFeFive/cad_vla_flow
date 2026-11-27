#!/usr/bin/env python3
"""Run frozen Flow with Q-reranked discrete actions.

The script reports the original Actor and Q-selected action side by side.  It
never changes continuous Flow residuals and never uses the target to select an
action.  ``--execute-cad`` sends only the Q-selected autonomous prediction to
the existing FreeCAD executor.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src"))
sys.path.insert(0, str(ROOT.parent))

from minimal_cad.data import collate_rows
from minimal_cad.discrete_rl import (
    DiscreteQCritic,
    candidate_state,
    discrete_candidate_rewards,
    freeze_for_q,
    generate_structured_candidates,
    q_selection_metrics,
    select_q_indices,
    select_q_candidates,
)
from minimal_cad.io import atomic_json, digest
from minimal_cad.metrics import discrete_metrics, physical_metrics
from minimal_cad.model import MinimalCADModel, ModelConfig


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="post-trained Actor final.pt")
    p.add_argument("--q-checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--rows", type=int, nargs="+", required=True)
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--operation-topk", type=int, default=4,
                   help="number of Operation branches used for structured candidates")
    p.add_argument("--selection-margin", type=float, default=None,
                   help="minimum predicted Q gain; defaults to the Q checkpoint receipt")
    p.add_argument("--min-q-value", type=float, default=None,
                   help="optional absolute Q threshold; defaults to the checkpoint receipt")
    p.add_argument("--execute-cad", action="store_true")
    return p.parse_args()


def load_models(args, cache, device):
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("spec") != cache["spec"]:
        raise ValueError("Actor checkpoint and cache specs differ")
    model = MinimalCADModel(ModelConfig(**payload["model_config"]),
                            cache["spec"]["profile_contract"], cache["spec"]["distance_contract"])
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    freeze_for_q(model)
    q_payload = torch.load(args.q_checkpoint, map_location="cpu", weights_only=False)
    if q_payload.get("schema") not in {
            "cad_autonomous.discrete_q_critic.v1",
            "cad_autonomous.online_terminal_q_critic.v1",
    }:
        raise ValueError("q-checkpoint is not a supported discrete Q critic checkpoint")
    if q_payload.get("spec") != cache["spec"]:
        raise ValueError("Q checkpoint and cache specs differ")
    if q_payload.get("model_config") != payload["model_config"]:
        raise ValueError("Q checkpoint and Actor model configs differ")
    entities = int(cache[args.split][args.rows[0]]["features"]["entities"].shape[0])
    if int(q_payload.get("memory_entities", -1)) != entities:
        raise ValueError("Q checkpoint and cache entity capacities differ")
    # Entity tensors are [E,D] before collation.
    critic = DiscreteQCritic(int(payload["model_config"]["memory_dim"]) +
                             int(payload["model_config"]["hidden_dim"]),
                             int(payload["model_config"]["hidden_dim"]),
                             memory_entities=entities, config=model.config)
    critic.load_state_dict(q_payload["critic"], strict=True)
    critic.to(device).eval()
    return model, critic, q_payload


def main():
    global args_split
    args = parse_args()
    args_split = args.split
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output_dir}")
    budget = 32 if args.split == "train" else 4
    if not args.rows or len(args.rows) > budget or len(set(args.rows)) != len(args.rows):
        raise ValueError(f"rows must contain 1..{budget} unique indices")
    if min(args.rows) < 0 or max(args.rows) >= (32 if args.split == "train" else 4):
        raise ValueError("rows exceed the bounded train/val contract")
    if not 2 <= args.candidates <= 8:
        raise ValueError("candidates must be in [2,8]")
    if not 1 <= args.operation_topk <= min(5, args.candidates):
        raise ValueError("operation-topk must be in [1,min(5,candidates)]")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable")
    device = torch.device(args.device)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False, mmap=True)
    rows = [cache[args.split][index] for index in args.rows]
    model, critic, q_payload = load_models(args, cache, device)
    q_config = q_payload.get("config", {})
    if args.selection_margin is None:
        args.selection_margin = float(q_payload.get("selection_margin",
                                               q_config.get("selection_margin", 0.10)))
    if args.min_q_value is None:
        args.min_q_value = float(q_payload.get("min_q_value",
                                                q_config.get("min_q_value", 0.0)))
    if args.selection_margin < 0:
        raise ValueError("selection-margin must be nonnegative")
    if not 0.0 <= args.min_q_value <= 1.0:
        raise ValueError("min-q-value must be in [0,1]")
    batch = collate_rows(rows, device=device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    with torch.inference_mode():
        output = model(batch["features"])
        actions = generate_structured_candidates(
            output, model, batch["features"], candidates=args.candidates,
            operation_topk=args.operation_topk)
        state = candidate_state(output, batch["features"])
        q_values = critic(state, actions)
        selected_indices = select_q_indices(q_values, min_q_gain=args.selection_margin,
                                            min_q_value=args.min_q_value)
        selected = select_q_candidates(actions, q_values, min_q_gain=args.selection_margin,
                                       min_q_value=args.min_q_value)
        rewards = discrete_candidate_rewards(actions, batch["targets"])
        ranking = q_selection_metrics(q_values, rewards["reward"], selected_indices)
        baseline_final = model.sample_flow(output)
        # The selected discrete action is the only intervention. Flow remains
        # the same frozen decoder conditioned on the Q-selected bins.
        selected_final = model.sample_flow(output, codes_from=selected)
        selected_coarse = dict(selected)
        selected_coarse["profile_residual_latent"] = torch.zeros_like(
            selected["profile_codes"], dtype=torch.float32)
        selected_coarse["distance_residual_latent"] = torch.zeros_like(
            selected["distance_code"], dtype=torch.float32)
        selected_coarse = model.decode_prediction(selected_coarse, batch["features"]["scale"])
    baseline_metrics = discrete_metrics(output, batch["targets"])
    q_metrics = discrete_metrics({"pred": selected, "logits": {},
                                   "decode_policy": "discrete_q_reranked"}, batch["targets"])
    baseline_geometry = physical_metrics(output["pred"], baseline_final,
                                         batch["targets"], batch["features"]["scale"])
    q_geometry = physical_metrics(selected_coarse, selected_final, batch["targets"],
                                  batch["features"]["scale"])
    for local, row_index in enumerate(args.rows):
        entry = {
            "split": args.split, "row": row_index,
            "sample_id": rows[local]["metadata"]["sample_id"],
            "q_raw_candidate_index": int(q_values[local].argmax()),
            "q_candidate_index": int(selected_indices[local]),
            "q_baseline_fallback": bool(selected_indices[local].eq(0)),
            "selection_margin": args.selection_margin,
            "min_q_value": args.min_q_value,
            "q_values": q_values[local].detach().cpu().tolist(),
            "baseline_action": {key: value[local].detach().cpu().tolist() for key, value in output["pred"].items()},
            "q_action": {key: value[local].detach().cpu().tolist() for key, value in selected.items()},
            "baseline_metrics": {key: value for key, value in baseline_metrics.items()
                                  if key not in ("per_task", "prediction_validity", "raw_head_decisions")},
            "q_metrics": {key: value for key, value in q_metrics.items()
                          if key not in ("per_task", "prediction_validity", "raw_head_decisions")},
            "baseline_geometry": baseline_geometry["per_task"][local],
            "q_geometry": q_geometry["per_task"][local],
            "candidate_reward": rewards["reward"][local].detach().cpu().tolist(),
            "cad": {"status": "NOT_REQUESTED"},
        }
        if args.execute_cad:
            from minimal_cad.cad_validation import execute_prediction
            execution_row = {"metadata": rows[local]["metadata"],
                             "features": {"pointer_mask": rows[local]["features"]["pointer_mask"]}}
            entry["cad"] = execute_prediction(
                execution_row, {key: value[local].detach().cpu() for key, value in selected_final.items()},
                args.output_dir / f"{args.split}_{row_index:04d}_cad",
                {"spec": cache["spec"], "cad_validation": {"freecad_cmd": "/usr/lib/freecad/bin/freecadcmd-python3"}},
            )
        atomic_json(args.output_dir / f"{args.split}_{row_index:04d}.json", entry)
        records.append(entry)
        print(json.dumps({"split": args.split, "row": row_index,
                          "baseline_complete": bool(baseline_metrics["per_task"][local]["whole_action_discrete"]),
                          "q_complete": bool(q_metrics["per_task"][local]["whole_action_discrete"]),
                          "q_candidate": entry["q_candidate_index"]}, ensure_ascii=False), flush=True)
    atomic_json(args.output_dir / "summary.json", {
        "status": "COMPLETE", "schema": "cad_autonomous.discrete_q_inference.v1",
        "cache": str(args.cache.resolve()), "cache_sha256": digest(args.cache),
        "checkpoint": str(args.checkpoint.resolve()), "q_checkpoint": str(args.q_checkpoint.resolve()),
        "split": args.split, "rows": args.rows, "candidates": args.candidates,
        "operation_topk": args.operation_topk,
        "selection_margin": args.selection_margin,
        "min_q_value": args.min_q_value,
        "flow_updated": False, "continuous_rl_enabled": False,
        "q_ranking": ranking,
        "records": records,
    })
    print("RUN_COMPLETE=" + str(args.output_dir), flush=True)


if __name__ == "__main__":
    main()
