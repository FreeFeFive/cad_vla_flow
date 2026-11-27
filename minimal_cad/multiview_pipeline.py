"""Append-only manifests and job accounting for multi-view DAgger."""
from __future__ import annotations

import json
from pathlib import Path

from .io import atomic_json, digest
from .sharded_cache import INDEX_SCHEMA


def combine_cache_indexes(paths, output, *, iteration=0, validation_paths=None):
    """Reference immutable shards without copying historical feature tensors."""
    paths = [Path(path).resolve() for path in paths]
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("cache inputs must be nonempty and distinct")
    payloads = []
    for path in paths:
        value = json.loads(path.read_text())
        if value.get("schema") != INDEX_SCHEMA or value.get("status") != "COMPLETE":
            raise ValueError(f"incomplete or unknown cache index: {path}")
        if payloads and value["spec"] != payloads[0][1]["spec"]:
            raise ValueError("cache specifications differ")
        payloads.append((path, value))

    def descriptors(selected, split):
        result, seen = [], set()
        for path, payload in selected:
            for source in payload["splits"][split]["shards"]:
                entry = dict(source)
                target = Path(entry["path"])
                if not target.is_absolute():
                    target = path.parent / target
                target = target.resolve()
                if target in seen:
                    raise ValueError(f"duplicate {split} feature shard: {target}")
                if not target.is_file() or target.stat().st_size != entry["size_bytes"]:
                    raise ValueError(f"feature shard missing or size changed: {target}")
                seen.add(target)
                entry["path"] = str(target)
                result.append(entry)
        if not result:
            raise ValueError(f"combined cache has no {split} observations")
        return {"count": sum(int(item["rows"]) for item in result), "shards": result}

    validation_set = ({Path(path).resolve() for path in validation_paths}
                      if validation_paths is not None else set(paths))
    if not validation_set or not validation_set.issubset(set(paths)):
        raise ValueError("validation must reference a nonempty subset of input caches")
    train = descriptors(payloads, "train")
    val = descriptors([pair for pair in payloads if pair[0] in validation_set], "val")
    result = {
        "schema": INDEX_SCHEMA, "status": "COMPLETE", "spec": payloads[0][1]["spec"],
        "splits": {"train": train, "val": val},
        "provenance": {
            "schema": "cad_autonomous.multiview_dagger_aggregate.v1",
            "iteration": iteration,
            "source_indexes": [{"path": str(path), "sha256": digest(path)} for path in paths],
            "validation_scope": "same_seen_training_observations_not_generalization",
            "history_storage": "immutable_shard_references_no_tensor_copy",
        },
    }
    atomic_json(output, result)
    return result


def progress_fraction(status):
    """Return an honest stage count; never equate process completion with CAD success."""
    complete = sum(item.get("status") == "COMPLETE" for item in status.get("stages", []))
    total = int(status.get("planned_stage_count", 0))
    return complete, total


def verify_sampling_and_rollouts(run, *, through_round=3, require_all_inference=True):
    """Reject duplicate views and observation failures before approving a full run."""
    run = Path(run)
    rows = []
    for gpu in (0, 1):
        rows += json.loads((run / f"fiveview_cache_gpu{gpu}/sampling_receipts.json").read_text())["rows"]
    grouped, goal_seeds = {}, {}
    for row in rows:
        key = row["transition_id"]
        views = grouped.setdefault(key, {})
        if row["view_id"] in views:
            raise ValueError("five-view workers duplicated a transition/view")
        views[row["view_id"]] = row["sampling"]["current_indices_sha256"]
        goal_key = (row["trajectory_id"], row["view_id"])
        goal_hash = row["sampling"]["goal_indices_sha256"]
        if goal_seeds.setdefault(goal_key, goal_hash) != goal_hash:
            raise ValueError("canonical goal sampling changed across transitions")
    for views in grouped.values():
        if set(views) != set(range(5)) or len(set(views.values())) != 5:
            raise ValueError("canonical observations do not contain five distinct views")
    report = {"canonical_unique_transitions": len(grouped), "canonical_observations": len(rows),
              "five_distinct_views_verified": True, "rounds": []}
    for iteration in range(1, through_round + 1):
        instance_keys, counts = set(), {"attempted": 0, "inference_completed": 0,
                                        "unavailable_observations": 0, "valid_solid": 0, "strict": 0}
        for gpu in (0, 1):
            path = run / f"round{iteration:02d}_collect_gpu{gpu}/summary.json"
            summary = json.loads(path.read_text())
            if summary.get("status") != "COMPLETE":
                raise ValueError("collection worker did not finish")
            for trajectory in summary["trajectories"]:
                key = (trajectory["trajectory_id"], int(trajectory["view_id"]))
                if key in instance_keys:
                    raise ValueError("rollout workers duplicated a trajectory/view")
                instance_keys.add(key)
            for step in summary["steps"]:
                counts["attempted"] += 1
                if not step.get("inference_completed"):
                    counts["unavailable_observations"] += 1
                    if require_all_inference:
                        raise ValueError(f"observation/inference failed: {step.get('case_path')}")
                    continue
                counts["inference_completed"] += 1
                receipt = step.get("sampling_receipt")
                if receipt is None:
                    raise ValueError("rollout did not retain its actual sampling receipt")
                key = (step["trajectory_id"], int(step["view_id"]))
                previous = goal_seeds.setdefault(key, receipt["goal_indices_sha256"])
                if previous != receipt["goal_indices_sha256"]:
                    raise ValueError("goal sampling changed within a trajectory/view")
                counts["valid_solid"] += int(step.get("solid_valid") is True)
                counts["strict"] += int(step.get("strict_success") is True)
        trajectories = {key[0] for key in instance_keys}
        if len(instance_keys) != len(trajectories) * 5:
            raise ValueError("not every collected trajectory has all five views")
        if not counts["inference_completed"]:
            raise ValueError("no usable model observations in this collection round")
        report["rounds"].append({"iteration": iteration, "trajectory_instances": len(instance_keys), **counts})
    destination = ("sampling_verification.json" if through_round == 3
                   else f"sampling_verification_round{through_round:02d}.json")
    atomic_json(run / destination, {"status": "PASS", **report})
    return report
