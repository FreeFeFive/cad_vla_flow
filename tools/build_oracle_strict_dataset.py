#!/usr/bin/env python3
"""Materialize only complete trajectories accepted by the exact-GT Oracle."""
from __future__ import annotations

import argparse
import copy
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.io import atomic_json, digest, source_hashes
from tools.audit_gt_oracle import aggregate, markdown
from tools.prepare_multistep500 import read_jsonl, write_jsonl


def strict_trajectory_ids(summary: dict, expected_steps: int) -> list[str]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in summary.get("records") or []:
        grouped[str(record["trajectory_id"])].append(record)
    if not grouped:
        raise ValueError("Oracle summary contains no transition records")

    accepted = []
    for trajectory_id, records in sorted(grouped.items()):
        records.sort(key=lambda row: int(row["position"]))
        positions = [int(row["position"]) for row in records]
        trajectory_steps = expected_steps or len(records)
        if (trajectory_steps < 2 or len(records) != trajectory_steps
                or positions != list(range(trajectory_steps))):
            raise ValueError(
                f"{trajectory_id}: Oracle positions must be 0..{trajectory_steps - 1}, "
                f"got {positions}"
            )
        if all(record.get("strict_success") is True for record in records):
            accepted.append(trajectory_id)
    return accepted


def selected_trajectories(selection: dict, accepted_ids: list[str],
                          expected_steps: int) -> list[dict]:
    by_id = {str(row["trajectory_id"]): row for row in selection.get("trajectories") or []}
    missing = set(accepted_ids) - set(by_id)
    if missing:
        raise ValueError(f"Oracle trajectories missing from selection: {sorted(missing)}")
    result = []
    for trajectory_id in accepted_ids:
        trajectory = copy.deepcopy(by_id[trajectory_id])
        rows = trajectory.get("rows") or []
        positions = [int(row["position"]) for row in rows]
        trajectory_steps = expected_steps or len(rows)
        if trajectory_steps < 2 or int(trajectory.get("length") or 0) != trajectory_steps:
            raise ValueError(
                f"{trajectory_id}: selection trajectory length is not {trajectory_steps}"
            )
        if positions != list(range(trajectory_steps)):
            raise ValueError(f"{trajectory_id}: selection positions are invalid: {positions}")
        result.append(trajectory)
    return result


def filtered_cache_rows(cache: dict, trajectories: list[dict]) -> list[dict]:
    expected = [
        (str(trajectory["trajectory_id"]), int(row["position"]), str(row["sample_id"]))
        for trajectory in trajectories
        for row in trajectory["rows"]
    ]
    by_key = {}
    for row in cache.get("train") or []:
        metadata = row.get("metadata") or {}
        if metadata.get("dagger"):
            continue
        key = (
            str(metadata.get("trajectory_id")),
            int(metadata.get("trajectory_position", -1)),
            str(metadata.get("source_sample_id")),
        )
        if key in by_key:
            raise ValueError(f"duplicate base cache row: {key}")
        by_key[key] = row
    missing = [key for key in expected if key not in by_key]
    if missing:
        raise ValueError(f"strict selection rows missing from source cache: {missing[:3]}")
    return [by_key[key] for key in expected]


def _filtered_manifest(rows: list[dict], trajectories: list[dict]) -> list[dict]:
    by_id = {str(row["sample_id"]): row for row in rows}
    expected = [str(row["sample_id"])
                for trajectory in trajectories for row in trajectory["rows"]]
    missing = [sample_id for sample_id in expected if sample_id not in by_id]
    if missing:
        raise ValueError(f"strict selection rows missing from source manifest: {missing[:3]}")
    return [by_id[sample_id] for sample_id in expected]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-selection-dir", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--oracle-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-steps", type=int, default=3)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    if args.expected_steps < 0 or args.expected_steps == 1:
        parser.error("expected-steps must be 0 (mixed) or at least 2")
    return args


def main() -> None:
    args = _parse_args()
    selection_path = args.source_selection_dir / "selection.json"
    manifest_path = args.source_selection_dir / "train.jsonl"
    config_path = args.source_selection_dir / "source_config.json"
    pointer_path = args.source_selection_dir / "pointercad_brep_index.json"
    for path in (selection_path, manifest_path, config_path, pointer_path,
                 args.source_cache, args.oracle_summary):
        if not path.is_file():
            raise FileNotFoundError(path)

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    oracle = json.loads(args.oracle_summary.read_text(encoding="utf-8"))
    if oracle.get("status") != "COMPLETE":
        raise ValueError("Oracle summary is not complete")
    if int(oracle.get("expected_steps") or 0) != args.expected_steps:
        raise ValueError("Oracle expected-steps contract differs")
    if digest(args.source_cache) != oracle.get("cache_sha256"):
        raise ValueError("source cache differs from the cache audited by the Oracle")

    accepted_ids = strict_trajectory_ids(oracle, args.expected_steps)
    if not accepted_ids:
        raise ValueError("Oracle accepted no complete strict trajectories")
    trajectories = selected_trajectories(selection, accepted_ids, args.expected_steps)
    cache = torch.load(args.source_cache, map_location="cpu", weights_only=False, mmap=True)
    cache_rows = filtered_cache_rows(cache, trajectories)
    manifest_rows = _filtered_manifest(read_jsonl(manifest_path), trajectories)

    selected_ids = {str(row["sample_id"]) for row in manifest_rows}
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer_entries = pointer.get("entries") or {}
    missing_pointer = selected_ids - set(pointer_entries)
    if missing_pointer:
        raise ValueError(f"strict rows missing BRep entries: {sorted(missing_pointer)[:3]}")
    pointer["entries"] = {
        sample_id: pointer_entries[sample_id] for sample_id in sorted(selected_ids)
    }
    pointer["row_count"] = len(selected_ids)

    selection_dir = args.output_dir / "selection"
    cache_dir = args.output_dir / "cache"
    oracle_dir = args.output_dir / "oracle"
    selection_dir.mkdir(parents=True, exist_ok=False)
    cache_dir.mkdir()
    oracle_dir.mkdir()
    write_jsonl(selection_dir / "train.jsonl", manifest_rows)
    write_jsonl(selection_dir / "val.jsonl", manifest_rows)
    atomic_json(selection_dir / "pointercad_brep_index.json", pointer)

    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    source_config["data"].update({
        "train_manifest": str((selection_dir / "train.jsonl").resolve()),
        "val_manifest": str((selection_dir / "val.jsonl").resolve()),
        "pointercad_brep_index": str(
            (selection_dir / "pointercad_brep_index.json").resolve()),
        "max_train_rows": len(manifest_rows),
        "max_val_rows": len(manifest_rows),
    })
    atomic_json(selection_dir / "source_config.json", source_config)
    atomic_json(selection_dir / "spec.json", cache["spec"])

    strict_records = [
        record for record in oracle["records"]
        if str(record["trajectory_id"]) in set(accepted_ids)
    ]
    strict_aggregate = aggregate(strict_records, args.expected_steps)
    if (strict_aggregate["strict_success"] != len(strict_records)
            or strict_aggregate["fully_strict_trajectories"] != len(trajectories)):
        raise AssertionError("strict Oracle filter admitted a non-strict transition")
    strict_oracle = {
        "schema": "cad_autonomous.exact_gt_oracle_strict_subset.v1",
        "status": "COMPLETE",
        "scope": "complete_trajectories_with_every_exact_GT_transition_strict_success",
        "checkpoint_used": False,
        "actor_inference_used": False,
        "flow_sampling_used": False,
        "expected_steps": args.expected_steps,
        "source_oracle_summary": str(args.oracle_summary.resolve()),
        "source_oracle_summary_sha256": digest(args.oracle_summary),
        "aggregate": strict_aggregate,
        "records": strict_records,
    }
    atomic_json(oracle_dir / "candidate_summary.json", oracle)
    atomic_json(oracle_dir / "strict_summary.json", strict_oracle)
    (oracle_dir / "REPORT_ZH.md").write_text(markdown(strict_oracle), encoding="utf-8")

    final_selection = copy.deepcopy(selection)
    final_selection.update({
        "schema": "cad_autonomous.oracle_strict_multistep_selection.v2",
        "status": "COMPLETE",
        "candidate_transition_count": int(selection["transition_count"]),
        "candidate_trajectory_count": int(selection["trajectory_count"]),
        "transition_count": len(manifest_rows),
        "trajectory_count": len(trajectories),
        "trajectory_length_histogram": {
            str(length): sum(int(row["length"]) == length for row in trajectories)
            for length in sorted({int(row["length"]) for row in trajectories})
        },
        "all_transitions_exact_gt_oracle_strict": True,
        "all_trajectories_complete_exact_gt_oracle_strict": True,
        "oracle_checkpoint_used": False,
        "oracle_actor_inference_used": False,
        "oracle_flow_sampling_used": False,
        "validation_replays_finetuning_rows": True,
        "validation_scope": "exact_strict_multistep_memorization_not_generalization",
        "trajectory_state_policy": "recorded_GT_current_states_with_exact_state_continuity",
        "closed_loop_policy": "not_applied_during_dataset_construction",
        "source_candidate_selection": str(args.source_selection_dir.resolve()),
        "source_candidate_selection_sha256": digest(selection_path),
        "source_candidate_cache": str(args.source_cache.resolve()),
        "source_candidate_cache_sha256": digest(args.source_cache),
        "source_oracle_summary": str(args.oracle_summary.resolve()),
        "source_oracle_summary_sha256": digest(args.oracle_summary),
        "trajectories": trajectories,
        "sources": source_hashes(ROOT),
    })
    atomic_json(selection_dir / "selection.json", final_selection)

    payload = copy.copy(cache)
    payload["train"] = cache_rows
    payload["val"] = list(cache_rows)
    payload["provenance"] = final_selection
    cache_path = cache_dir / "cache.pt"
    temporary = cache_dir / "cache.pt.tmp"
    torch.save(payload, temporary)
    os.replace(temporary, cache_path)
    cache_report = {
        "schema": "cad_autonomous.oracle_strict_multistep_cache.v2",
        "status": "COMPLETE",
        "train_count": len(cache_rows),
        "val_count": len(cache_rows),
        "trajectory_count": len(trajectories),
        "trajectory_length": args.expected_steps or "mixed_2_or_3",
        "all_transitions_exact_gt_oracle_strict": True,
        "validation_replays_finetuning_rows": True,
        "cache": str(cache_path.resolve()),
        "cache_sha256": digest(cache_path),
        "selection": str((selection_dir / "selection.json").resolve()),
        "selection_sha256": digest(selection_dir / "selection.json"),
        "strict_oracle_summary": str((oracle_dir / "strict_summary.json").resolve()),
        "strict_oracle_summary_sha256": digest(oracle_dir / "strict_summary.json"),
        "sources": source_hashes(ROOT),
    }
    atomic_json(cache_dir / "cache_report.json", cache_report)
    (args.output_dir / "DATASET_REPORT_ZH.md").write_text(
        "# 严格多步数据集\n\n"
        f"候选轨迹：{selection['trajectory_count']} 条；"
        f"Oracle 整条轨迹全严格通过：{len(trajectories)} 条。\n\n"
        f"最终 transition：{len(cache_rows)} 条。Train 与 val 使用相同数据，"
        "仅用于训练集记忆拟合，不代表泛化性能。样本状态来自连续的记录 GT 状态；"
        "微调后仍须单独运行 Actor 输出回灌的真实闭环评估。\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "COMPLETE",
        "candidate_trajectories": selection["trajectory_count"],
        "strict_trajectories": len(trajectories),
        "transitions": len(cache_rows),
        "output_dir": str(args.output_dir.resolve()),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
