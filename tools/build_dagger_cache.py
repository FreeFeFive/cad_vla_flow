#!/usr/bin/env python3
"""Build one conservative DAgger cache from a completed closed-loop rollout."""
from __future__ import annotations

import argparse
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import configure_legacy

configure_legacy()

from minimal_cad.cad_validation import execute_prediction
from minimal_cad.dagger import (DAGGER_RECEIPT_SCHEMA, DaggerShardWriter, aggregate_cache,
                                discover_rollout_cases, oracle_admitted,
                                pointercad_asset)
from minimal_cad.data import frozen_features, load_cache, sample_encoded_indices
from minimal_cad.debug_report import json_value
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.probe_inputs import rebuild_rollout_observation
from minimal_cad.runtime import gpu_lock_path
from tools.prepare_autonomous_cache import REMOVED_FEATURES
from tools.run_multistep_closed_loop import (DEFAULT_FREECAD, load_frontend,
                                             prepared_row_path,
                                             remap_rollout_target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=1)
    parser.add_argument("--oracle-policy", choices=("strict", "executable", "remap-only"),
                        default="strict")
    parser.add_argument("--max-candidates", type=int, default=0,
                        help="0 processes every labelable noninitial rollout state")
    parser.add_argument("--candidate-selection", choices=("prefix", "diverse"), default="prefix",
                        help="diverse rotates trajectories and depths when max-candidates caps a smoke")
    parser.add_argument("--max-new-rows", type=int, default=0,
                        help="cap encoded rows after complete oracle audit; 0 keeps every admission")
    parser.add_argument("--base-train-limit", type=int, default=0,
                        help="smoke-only base-row cap; 0 aggregates every source train row")
    parser.add_argument("--freecad-cmd", default=DEFAULT_FREECAD)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1), default=0)
    parser.add_argument("--new-rows-only", action="store_true",
                        help="publish only this worker's admitted states as append-only shards")
    parser.add_argument("--shard-size", type=int, default=16)
    parser.add_argument("--source-train-limit", type=int, default=0,
                        help="optional canonical cache read cap for smoke testing")
    parser.add_argument("--source-val-limit", type=int, default=500)
    parser.add_argument("--reuse-oracle-audit", type=Path,
                        help="reuse a completed audit after validating every candidate path and policy")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    if (args.iteration < 1 or args.max_candidates < 0 or args.max_new_rows < 0
            or args.base_train_limit < 0):
        parser.error("iteration must be positive and candidate/base limits nonnegative")
    if args.shard_size < 1 or args.source_train_limit < 0 or args.source_val_limit < 1:
        parser.error("shard-size and source-val-limit must be positive; train limit nonnegative")
    if args.new_rows_only and args.base_train_limit:
        parser.error("base-train-limit is incompatible with new-rows-only")
    return args


def select_admitted_rows(admitted: list[dict], max_new_rows: int) -> list[dict]:
    """Cap encoding only after strict audit, preserving deterministic audit order."""
    if max_new_rows < 0:
        raise ValueError("max-new-rows must be nonnegative")
    return list(admitted[:max_new_rows] if max_new_rows else admitted)


def select_candidates(candidates: list[tuple[Path, dict]], max_candidates: int,
                      policy: str = "prefix") -> list[tuple[Path, dict]]:
    """Use bounded smoke audits across trajectories/depths without altering full audits."""
    if max_candidates < 0 or policy not in {"prefix", "diverse"}:
        raise ValueError("invalid candidate selection configuration")
    if not max_candidates or max_candidates >= len(candidates):
        return list(candidates)
    if policy == "prefix":
        return list(candidates[:max_candidates])
    grouped: dict[str, dict[int, deque]] = {}
    for value in candidates:
        case = value[1]
        grouped.setdefault(str(case["trajectory_id"]), {}).setdefault(
            int(case["position"]), deque()).append(value)
    queues = deque()
    for depths in grouped.values():
        queues.append(deque(depths[position] for position in sorted(depths)))
    selected = []
    while queues and len(selected) < max_candidates:
        depths = queues.popleft()
        states = depths.popleft()
        selected.append(states.popleft())
        if states:
            depths.append(states)
        if depths:
            queues.append(depths)
    return selected


def _rebuild(args: argparse.Namespace, source_row: dict, split: str, index: int,
             case_path: Path) -> tuple[dict, dict, dict]:
    step_dir = case_path.parent
    case = json.loads(case_path.read_text(encoding="utf-8"))
    if (case.get("source_sample_id") != source_row["metadata"]["source_sample_id"]
            or case.get("trajectory_id") != source_row["metadata"]["trajectory_id"]):
        raise ValueError("rollout case does not address its canonical source row")
    protocol = case.get("sampling_protocol")
    if protocol is not None and (
            protocol.get("trajectory_id") != case["trajectory_id"]
            or int(protocol.get("view_id", -1)) != int(case.get("view_id", -2))
            or int(protocol.get("position", -1)) != int(case["position"])):
        raise ValueError("rollout case and sampling protocol identities differ")
    template = torch.load(
        prepared_row_path(args.prepared_dir, split, index, source_row),
        map_location="cpu", weights_only=False,
    )
    sample_id, brep = pointercad_asset(step_dir)
    surface = step_dir / "current.surface.npz"
    current_step = Path(case["current_step"])
    cloud_options = {"full_cloud": True} if args.spec.get("post_sonata_sampling") is not None else {}
    observation, metadata = rebuild_rollout_observation(
        template["observation"], source_row["metadata"], surface,
        current_step, brep, rollout_sample_id=sample_id,
        sampling_protocol=case.get("sampling_protocol"),
        **cloud_options,
    )
    targets = remap_rollout_target(observation, metadata, source_row, args.spec)
    recomputed, sealed = json_value(targets), case["gt"]
    for key, value in recomputed.items():
        if key != "pointer_positive_mask" and value != sealed[key]:
            raise ValueError(f"recomputed DAgger target differs from sealed rollout target: {key}")
    exact = recomputed["pointer_positive_mask"]
    old = sealed["pointer_positive_mask"]
    if (sum(bool(value) for value in exact) != 1
            or any(bool(value) and not bool(old[index]) for index, value in enumerate(exact))):
        raise ValueError("exact Pointer-frame target is not a narrowing of the sealed target")
    return observation, metadata, targets


def _reuse_oracle_audit(args: argparse.Namespace,
                        candidates: list[tuple[Path, dict]]) -> tuple[list[dict], list[dict]]:
    payload = json.loads(args.reuse_oracle_audit.read_text(encoding="utf-8"))
    audits = payload.get("rows") or []
    if (payload.get("status") != "COMPLETE"
            or payload.get("oracle_policy") != args.oracle_policy
            or int(payload.get("candidate_count", -1)) != len(candidates)
            or len(audits) != len(candidates)):
        raise ValueError("reused oracle audit contract differs")
    admitted = []
    for (case_path, case), audit in zip(candidates, audits, strict=True):
        if (Path(audit["case_path"]).resolve() != case_path.resolve()
                or audit.get("oracle_policy") != args.oracle_policy
                or audit.get("target_remap") is not True
                or audit.get("case_sha256") != digest(case_path)):
            raise ValueError("reused oracle audit candidate order or identity differs")
        if audit.get("admitted") is True:
            admitted.append({"case_path": str(case_path.resolve()),
                             "split": str(case["split"]), "index": int(case["row"]),
                             "audit": audit})
    return admitted, audits


def _audit_oracle(args: argparse.Namespace, source: dict,
                  candidates: list[tuple[Path, dict]]) -> tuple[list[dict], list[dict]]:
    admitted, audits = [], []
    for ordinal, (case_path, case) in enumerate(candidates):
        split, index = str(case["split"]), int(case["row"])
        source_row = source[split][index]
        audit = {
            "ordinal": ordinal,
            "trajectory_id": case["trajectory_id"],
            "view_id": int(case.get("view_id", 0)),
            "sampling_protocol": case.get("sampling_protocol"),
            "position": int(case["position"]),
            "source_row": index,
            "state_source": case["observation_source"],
            "case_path": str(case_path.resolve()),
            "case_sha256": digest(case_path),
            "oracle_policy": args.oracle_policy,
        }
        try:
            observation, metadata, targets = _rebuild(args, source_row, split, index, case_path)
            prediction = json_value(targets)
            oracle_dir = args.output_dir / "oracle" / str(case["trajectory_id"])
            if case.get("sampling_protocol") is not None:
                oracle_dir = oracle_dir / f"view_{int(case.get('view_id', 0)):02d}"
            oracle_dir = oracle_dir / f"step_{int(case['position']):02d}"
            if args.oracle_policy == "remap-only":
                cad = {"success": None, "execution": None, "stage": "not_run"}
            else:
                cad = execute_prediction(
                    {"metadata": metadata,
                     "features": {"pointer_mask": observation["pointer_mask"]}},
                    prediction, oracle_dir,
                    {"spec": source["spec"], "cad_validation": {
                        "freecad_cmd": args.freecad_cmd, "oracle_contract": True,
                    }},
                )
            accepted = oracle_admitted(cad, args.oracle_policy)
            execution = cad.get("execution") or {}
            audit.update(
                target_remap=True,
                oracle_stage=cad.get("stage"),
                oracle_executed=execution.get("executed") is True,
                oracle_solid=execution.get("solid_valid") is True,
                oracle_strict=cad.get("success") is True,
                oracle_error=cad.get("error") or execution.get("error"),
                admitted=accepted,
            )
            if accepted:
                admitted.append({"case_path": str(case_path.resolve()), "split": split,
                                 "index": index, "audit": audit})
        except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError) as error:
            audit.update(target_remap=False, admitted=False,
                         error=f"{type(error).__name__}: {error}")
        audits.append(audit)
        atomic_json(args.output_dir / "status.json", {
            "status": "ORACLE_AUDIT", "processed": ordinal + 1,
            "candidates": len(candidates), "admitted": len(admitted),
        })
        print(json.dumps(audit, ensure_ascii=False), flush=True)
    return admitted, audits


def main() -> None:
    args = parse_args()
    configure_legacy()
    for path in (args.source_cache, args.prepared_dir, args.rollout_dir,
                 Path(args.freecad_cmd)):
        if not path.exists():
            raise FileNotFoundError(path)
    physical_gpu = str(args.physical_gpu)
    if args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu:
        raise RuntimeError(
            f"DAgger feature caching requires physical GPU{physical_gpu} via CUDA_VISIBLE_DEVICES"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("DAgger feature caching requires CUDA")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    atomic_json(args.output_dir / "status.json", {"status": "PREPARING", "pid": os.getpid()})
    try:
        source = load_cache(args.source_cache,
                            train_limit=args.source_train_limit or 10000,
                            val_limit=args.source_val_limit)
        args.spec = source["spec"]
        sampling = args.spec.get("post_sonata_sampling")
        candidates = select_candidates(discover_rollout_cases(args.rollout_dir),
                                       args.max_candidates, args.candidate_selection)
        if not candidates and not args.new_rows_only:
            raise ValueError("completed rollout contains no labelable noninitial states")
        if args.reuse_oracle_audit:
            if not args.reuse_oracle_audit.is_file():
                raise FileNotFoundError(args.reuse_oracle_audit)
            admitted, audits = _reuse_oracle_audit(args, candidates)
        else:
            admitted, audits = _audit_oracle(args, source, candidates)
        atomic_json(args.output_dir / "oracle_audit.json", {
            "schema": "cad_autonomous.dagger_oracle_audit.v1",
            "status": "COMPLETE", "oracle_policy": args.oracle_policy,
            "candidate_count": len(candidates), "admitted_count": len(admitted),
            "candidate_selection": args.candidate_selection,
            "rejected_count": len(candidates) - len(admitted), "rows": audits,
        })
        oracle_admitted_count = len(admitted)
        admitted = select_admitted_rows(admitted, args.max_new_rows)
        if not admitted:
            if args.new_rows_only:
                report = {
                    "schema": DAGGER_RECEIPT_SCHEMA, "status": "COMPLETE",
                    "empty": True, "cache": None, "admitted_count": 0,
                    "oracle_admitted_count": oracle_admitted_count,
                    "selected_admitted_count": 0, "max_new_rows": args.max_new_rows,
                    "excluded_by_budget_count": oracle_admitted_count,
                    "candidate_count": len(candidates), "rejected_count": len(candidates),
                    "iteration": args.iteration, "oracle_policy": args.oracle_policy,
                    "source_cache": str(args.source_cache.resolve()),
                    "rollout_dir": str(args.rollout_dir.resolve()),
                    "reason": "no_strict_admitted_executed_states",
                    "elapsed_seconds": time.monotonic() - started,
                }
                atomic_json(args.output_dir / "cache_report.json", report)
                atomic_json(args.output_dir / "status.json", report)
                print("DAGGER_CACHE_COMPLETE_EMPTY=" + str(args.output_dir), flush=True)
                return
            raise ValueError("oracle admission rejected every candidate; no DAgger cache created")

        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest" if sampling is not None else "high")
        device = torch.device(args.device)
        with gpu_lock_path(physical_gpu).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            frontend, frontend_receipt = load_frontend(device)
            dagger_rows = []
            shard_writer = (DaggerShardWriter(source, args.output_dir, shard_size=args.shard_size)
                            if args.new_rows_only else None)
            with torch.inference_mode():
                for ordinal, value in enumerate(admitted):
                    case_path = Path(value["case_path"])
                    case = json.loads(case_path.read_text(encoding="utf-8"))
                    source_row = source[value["split"]][value["index"]]
                    observation, metadata, targets = _rebuild(
                        args, source_row, value["split"], value["index"], case_path)
                    if sampling is None:
                        features = frozen_features(frontend, observation, device)
                    else:
                        receipt = case["sampling_receipt"]
                        if any(receipt.get(key) != value for key, value in sampling.items()):
                            raise ValueError("DAgger sampling contract differs from the rollout")
                        indices = sample_encoded_indices(
                            observation, sampling["count"], receipt["view_seed"], method=sampling["method"],
                        )
                        features = frozen_features(frontend, observation, device,
                                                   encoded_point_indices=indices)
                    for key in REMOVED_FEATURES:
                        features.pop(key, None)
                    features["language_token_ids"] = source_row["features"]["language_token_ids"].clone()
                    features["language_token_mask"] = source_row["features"]["language_token_mask"].clone()
                    metadata.update({
                        "sample_id": (f"dagger_i{args.iteration:02d}::{case['trajectory_id']}::"
                                      f"view_{int(case.get('view_id', 0)):02d}::"
                                      f"step_{int(case['position']):02d}"),
                        "state_id": (f"executed::{case['source_sample_id']}::"
                                     f"{digest(Path(case['current_step']))}"),
                        "trajectory_id": case["trajectory_id"],
                        "view_id": int(case.get("view_id", 0)),
                        "split": "train",
                        "row_index": len(source["train"]) + ordinal,
                        "dagger": {
                            "schema": DAGGER_RECEIPT_SCHEMA,
                            "iteration": args.iteration,
                            "state_source": case["observation_source"],
                            "teacher": "canonical_action_remapped_to_executed_BRep",
                            "oracle_policy": args.oracle_policy,
                            "oracle_audit": value["audit"],
                            "source_case": str(case_path.resolve()),
                        },
                    })
                    row = {"features": features, "targets": targets, "metadata": metadata}
                    if shard_writer is not None:
                        shard_writer.append(row)
                    else:
                        dagger_rows.append(row)
                    atomic_json(args.output_dir / "status.json", {
                        "status": "FEATURE_CACHING", "processed": ordinal + 1,
                        "admitted": len(admitted),
                        "oracle_admitted_count": oracle_admitted_count,
                        "selected_admitted_count": len(admitted),
                    })
                    print(json.dumps({"event": "dagger_features_cached",
                                      "row": ordinal + 1, "total": len(admitted)},
                                     ensure_ascii=False), flush=True)

        audit_path = args.output_dir / "oracle_audit.json"
        provenance = {
            "schema": DAGGER_RECEIPT_SCHEMA, "iteration": args.iteration,
            "rollout_dir": str(args.rollout_dir.resolve()),
            "oracle_policy": args.oracle_policy,
            "max_new_rows": args.max_new_rows,
            "candidate_selection": args.candidate_selection,
            "oracle_admitted_count": oracle_admitted_count,
            "selected_admitted_count": len(admitted),
            "excluded_by_budget_count": oracle_admitted_count - len(admitted),
            "source_cache": str(args.source_cache.resolve()),
            "source_cache_sha256": digest(args.source_cache),
            "rollout_summary_sha256": digest(args.rollout_dir / "summary.json"),
            "oracle_audit_sha256": digest(audit_path),
            "builder_sources": source_hashes(ROOT),
            "collection_policy": "current_actor_executed_state",
            "optimization": "supervised_backpropagation_not_reward_learning",
            "validation_scope": "same_aggregated_policy_states_not_generalization",
            "state_source_counts": {
                name: sum(value["audit"].get("state_source") == name for value in admitted)
                for name in ("previous_autonomous_FreeCAD_STEP",
                             "previous_teacher_recovery_FreeCAD_STEP")},
        }
        if shard_writer is not None:
            train_count = val_count = shard_writer.count
            provenance.update(new_rows_only=True, base_train_count=0,
                              aggregated_state_count=train_count,
                              train_count=train_count, val_count=val_count)
            destination = shard_writer.finish(provenance)
        else:
            aggregate_source = source
            if args.base_train_limit:
                if args.base_train_limit > len(source["train"]):
                    raise ValueError("base-train-limit exceeds the source cache")
                aggregate_source = {**source, "train": source["train"][:args.base_train_limit]}
            payload = aggregate_cache(
                aggregate_source, dagger_rows, iteration=args.iteration,
                rollout_dir=args.rollout_dir, oracle_policy=args.oracle_policy,
            )
            payload["dagger_provenance"].update(provenance)
            provenance = payload["dagger_provenance"]
            train_count, val_count = len(payload["train"]), len(payload["val"])
            destination = args.output_dir / "cache.pt"
            with destination.open("xb") as stream:
                torch.save(payload, stream)
        report = {
            **provenance,
            "status": "COMPLETE",
            "source_cache": str(args.source_cache.resolve()),
            "source_cache_sha256": digest(args.source_cache),
            "cache": str(destination.resolve()),
            "cache_sha256": digest(destination),
            "cache_bytes": destination.stat().st_size,
            "candidate_count": len(candidates),
            "admitted_count": len(admitted),
            "rejected_count": len(candidates) - oracle_admitted_count,
            "oracle_audit": str(audit_path.resolve()),
            "reused_oracle_audit": (str(args.reuse_oracle_audit.resolve())
                                      if args.reuse_oracle_audit else None),
            "frontend": frontend_receipt,
            "elapsed_seconds": time.monotonic() - started,
        }
        atomic_json(args.output_dir / "cache_report.json", report)
        atomic_json(args.output_dir / "status.json", {
            "status": "COMPLETE", "cache": str(destination.resolve()),
            "train_count": train_count, "val_count": val_count,
            "admitted_count": len(admitted),
            "oracle_admitted_count": oracle_admitted_count,
            "selected_admitted_count": len(admitted),
            "elapsed_seconds": time.monotonic() - started,
        })
        print("DAGGER_CACHE_COMPLETE=" + str(destination), flush=True)
    except BaseException as error:
        atomic_json(args.output_dir / "status.json", {
            "status": "FAILED", "error": repr(error), "pid": os.getpid(),
            "elapsed_seconds": time.monotonic() - started,
        })
        raise


if __name__ == "__main__":
    main()
