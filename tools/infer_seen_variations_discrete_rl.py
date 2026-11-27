#!/usr/bin/env python3
"""Evaluate the discrete Q gate on previously generated seen-part variations.

The variation panels were generated before Q post-training and contain valid
counterfactual targets, but they are not autonomous caches.  This adapter
rebuilds only their observation/features from the saved surface and STEP
assets, then runs the frozen Actor and Q critic.  Labels are used after
selection for reporting only.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT.parent,
             ROOT.parent / "CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from minimal_cad.data import (DEFAULT_CHECKPOINT, DEFAULT_CONFIG, collate_rows,
                              configure_legacy, frozen_features, load_frozen_c,
                              load_source)
from minimal_cad.discrete_rl import (DiscreteQCritic, candidate_state,
                                     discrete_candidate_rewards,
                                     freeze_for_q, generate_structured_candidates,
                                     q_selection_metrics, select_q_candidates,
                                     select_q_indices)
from minimal_cad.io import atomic_json, digest
from minimal_cad.metrics import discrete_metrics, physical_metrics
from minimal_cad.model import MinimalCADModel, ModelConfig
from minimal_cad.probe_inputs import encode_probe_targets, rebuild_probe_observation
from tools.prepare_autonomous_cache import REMOVED_FEATURES
from tools.run_seen_part_variations import _ProbeBase, unique_base_records


DEFAULT_MODEL_CACHE = ROOT.parent / (
    "cad_vla_flow_runs/cad_autonomous_real512_20260920_v1/cache512/cache.pt")
DEFAULT_BASE_CACHE = ROOT.parent / (
    "cad_vla_flow_runs/cad_samepart128_smoke_20260920_v13/cache/cache.pt")
DEFAULT_ACTOR = ROOT.parent / (
    "cad_vla_flow_runs/cad_autonomous_real512_20260920_v1/train_v1/final.pt")
DEFAULT_Q = ROOT.parent / (
    "cad_discrete_rl_posttrain_20260922_qonly32_v5_safe_candidate/q_critic.pt")
DEFAULT_PANEL = ROOT.parent / (
    "cad_vla_flow_runs/cad_seen_variations_real512_20260920_v1")
DEFAULT_DISTANCE_PANEL = ROOT.parent / (
    "cad_vla_flow_runs/cad_seen_distance_only_real512_20260921_v2")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_case(case_id: str, panel: Path, distance_panel: Path):
    for root in (panel, distance_panel):
        progress_path = root / "progress.json"
        if not progress_path.is_file():
            continue
        progress = _json(progress_path)
        for entry in progress.get("cases", []):
            if entry.get("case_id") == case_id:
                return root, entry
    raise FileNotFoundError(f"variation case not found: {case_id}")


def _build_record(entry: dict, run: Path, bases: list[dict], dataset, spec: dict):
    source_id = str(entry["source_sample_id"])
    matches = [row for row in bases
               if str(row["metadata"].get("source_sample_id")) == source_id]
    if len(matches) != 1:
        raise ValueError(f"expected one base for {source_id}, found {len(matches)}")
    base = matches[0]
    case_id = str(entry["case_id"])
    case_dir = run / "cases" / str(entry["kind"]) / case_id
    surface = case_dir / "oracle" / "surface_02.npz"
    target_step = Path(entry["target_step"])
    if not surface.is_file() or not target_step.is_file():
        raise FileNotFoundError(f"missing saved variation assets for {case_id}")

    source_index = int(entry["source_row_index"])
    observation, metadata = rebuild_probe_observation(
        dataset, source_index, surface, target_step,
        condition_id=case_id, source_row_limit=1000)
    # Preserve the exact current BRep support/entity contract from the seen
    # base.  Only the target point cloud and target descriptor vary here.
    metadata["entities"] = copy.deepcopy(base["metadata"]["entities"])
    metadata["candidate_planes"] = copy.deepcopy(base["metadata"]["candidate_planes"])
    metadata["profile_schema_json"] = copy.deepcopy(
        entry["descriptor"]["profile_schema_json"])
    targets = encode_probe_targets(observation, metadata, entry["descriptor"], spec)
    return {
        "features": {}, "targets": targets, "metadata": metadata,
        "observation": observation, "variation": {
            "case_id": case_id, "kind": entry["kind"],
            "source_sample_id": source_id, "descriptor": entry["descriptor"],
            "panel": str(run.resolve()),
        },
    }


def _load_models(actor_path: Path, q_path: Path, spec: dict, entities: int, device):
    actor_payload = torch.load(actor_path, map_location="cpu", weights_only=False)
    if actor_payload.get("spec") != spec:
        raise ValueError("Actor checkpoint and model cache specs differ")
    model = MinimalCADModel(ModelConfig(**actor_payload["model_config"]),
                            spec["profile_contract"], spec["distance_contract"])
    model.load_state_dict(actor_payload["model"], strict=True)
    model.to(device).eval()
    freeze_for_q(model)
    q_payload = torch.load(q_path, map_location="cpu", weights_only=False)
    if q_payload.get("schema") not in {
            "cad_autonomous.discrete_q_critic.v1",
            "cad_autonomous.online_terminal_q_critic.v1",
    }:
        raise ValueError("Q checkpoint is not a supported discrete Q critic checkpoint")
    if q_payload.get("spec") != spec:
        raise ValueError("Q checkpoint and model cache specs differ")
    if int(q_payload.get("memory_entities", -1)) != entities:
        raise ValueError("Q checkpoint and variation entity capacity differ")
    critic = DiscreteQCritic(
        int(actor_payload["model_config"]["memory_dim"]) +
        int(actor_payload["model_config"]["hidden_dim"]),
        int(actor_payload["model_config"]["hidden_dim"]),
        memory_entities=entities, config=model.config)
    critic.load_state_dict(q_payload["critic"], strict=True)
    critic.to(device).eval()
    return model, critic, q_payload


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    p.add_argument("--base-cache", type=Path, default=DEFAULT_BASE_CACHE)
    p.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    p.add_argument("--q-checkpoint", type=Path, default=DEFAULT_Q)
    p.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    p.add_argument("--distance-panel", type=Path, default=DEFAULT_DISTANCE_PANEL)
    p.add_argument("--case", nargs="+", default=[
        "profile_00_base00", "support_00_base01",
        "operation_00_base03", "distance_00_base00",
    ])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--operation-topk", type=int, default=4,
                   help="number of Operation branches used for structured candidates")
    p.add_argument("--selection-margin", type=float, default=None)
    p.add_argument("--min-q-value", type=float, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {args.output_dir}")
    if not 1 <= len(args.case) <= 4:
        raise ValueError("variation validation is bounded to 1..4 cases")
    if not 2 <= args.candidates <= 8:
        raise ValueError("candidates must be in [2,8]")
    if not 1 <= args.operation_topk <= min(5, args.candidates):
        raise ValueError("operation-topk must be in [1,min(5,candidates)]")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable")

    configure_legacy()
    model_cache = torch.load(args.model_cache, map_location="cpu",
                             weights_only=False, mmap=True)
    base_cache = torch.load(args.base_cache, map_location="cpu",
                            weights_only=False, mmap=True)
    spec = model_cache["spec"]
    bases = unique_base_records(base_cache)
    _, _, _, _, _, legacy = load_source(DEFAULT_CONFIG, train_limit=1, val_limit=1)
    dataset = _ProbeBase(bases, legacy["train"])
    entries = []
    for case_id in args.case:
        run, entry = _find_case(case_id, args.panel, args.distance_panel)
        entries.append((run, entry))
    records = [_build_record(entry, run, bases, dataset, spec)
               for run, entry in entries]

    device = torch.device(args.device)
    # Build the same frozen R20-C/Sonata features used by the autonomous cache.
    source_config, source_receipt, source_vocab, _, _, _ = load_source(
        DEFAULT_CONFIG, train_limit=1, val_limit=1)
    frontend, frontend_receipt = load_frozen_c(
        DEFAULT_CHECKPOINT, source_config, source_receipt, source_vocab, device)
    for record in records:
        features = frozen_features(frontend, record["observation"], device)
        for key in REMOVED_FEATURES:
            features.pop(key, None)
        record["features"] = features
    del frontend
    batch = collate_rows(records, device=device)
    entities = int(batch["features"]["entities"].shape[1])
    model, critic, q_payload = _load_models(args.actor, args.q_checkpoint,
                                             spec, entities, device)
    q_config = q_payload.get("config", {})
    margin = (float(args.selection_margin) if args.selection_margin is not None else
              float(q_payload.get("selection_margin",
                                 q_config.get("selection_margin", 0.10))))
    min_q_value = (float(args.min_q_value) if args.min_q_value is not None else
                   float(q_payload.get("min_q_value",
                                      q_config.get("min_q_value", 0.0))))
    if margin < 0 or not 0.0 <= min_q_value <= 1.0:
        raise ValueError("invalid Q selection gate")

    with torch.inference_mode():
        output = model(batch["features"])
        actions = generate_structured_candidates(
            output, model, batch["features"], candidates=args.candidates,
            operation_topk=args.operation_topk)
        q_values = critic(candidate_state(output, batch["features"]), actions)
        selected_indices = select_q_indices(q_values, min_q_gain=margin,
                                            min_q_value=min_q_value)
        selected = select_q_candidates(actions, q_values, min_q_gain=margin,
                                       min_q_value=min_q_value)
        rewards = discrete_candidate_rewards(actions, batch["targets"])
        baseline_final = model.sample_flow(output)
        selected_final = model.sample_flow(output, codes_from=selected)
        selected_coarse = dict(selected)
        selected_coarse["profile_residual_latent"] = torch.zeros_like(
            selected["profile_codes"], dtype=torch.float32)
        selected_coarse["distance_residual_latent"] = torch.zeros_like(
            selected["distance_code"], dtype=torch.float32)
        selected_coarse = model.decode_prediction(
            selected_coarse, batch["features"]["scale"])
    baseline_metrics = discrete_metrics(output, batch["targets"])
    q_metrics = discrete_metrics({"pred": selected, "logits": {},
                                  "decode_policy": "discrete_q_reranked"},
                                 batch["targets"])
    baseline_geometry = physical_metrics(output["pred"], baseline_final,
                                         batch["targets"], batch["features"]["scale"])
    q_geometry = physical_metrics(selected_coarse, selected_final,
                                  batch["targets"], batch["features"]["scale"])

    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, (run, entry) in enumerate(entries):
        row = {
            "case_id": entry["case_id"], "kind": entry["kind"],
            "panel": str(run.resolve()),
            "source_sample_id": entry["source_sample_id"],
            "current_step": entry["current_step"],
            "target_step": entry["target_step"],
            "q_raw_candidate_index": int(q_values[index].argmax()),
            "q_candidate_index": int(selected_indices[index]),
            "q_baseline_fallback": bool(selected_indices[index].eq(0)),
            "selection_margin": margin, "min_q_value": min_q_value,
            "q_values": q_values[index].detach().cpu().tolist(),
            "candidate_reward": rewards["reward"][index].detach().cpu().tolist(),
            "baseline_metrics": baseline_metrics["per_task"][index],
            "q_metrics": q_metrics["per_task"][index],
            "baseline_geometry": baseline_geometry["per_task"][index],
            "q_geometry": q_geometry["per_task"][index],
        }
        atomic_json(args.output_dir / f"{index:02d}_{entry['case_id']}.json", row)
        rows.append(row)
    ranking = q_selection_metrics(q_values, rewards["reward"], selected_indices)
    atomic_json(args.output_dir / "summary.json", {
        "status": "COMPLETE",
        "schema": "cad_autonomous.seen_variation_discrete_q_eval.v1",
        "model_cache": str(args.model_cache.resolve()),
        "model_cache_sha256": digest(args.model_cache),
        "actor": str(args.actor.resolve()), "q_checkpoint": str(args.q_checkpoint.resolve()),
        "train_count": 0, "val_count": len(rows), "training_updates": 0,
        "labels_used_for_selection": False, "flow_updated": False,
        "continuous_rl_enabled": False, "candidates": args.candidates,
        "operation_topk": args.operation_topk,
        "selection_margin": margin, "min_q_value": min_q_value,
        "q_ranking": ranking, "cases": rows,
    })
    print("RUN_COMPLETE=" + str(args.output_dir), flush=True)


if __name__ == "__main__":
    main()
