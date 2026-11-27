"""Deterministic, independently sampled current/goal observation views."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np

SAMPLING_SCHEMA = "minimal_cad.multiview_sampling.v1"


def normalize_sampling_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(protocol)
    if result.get("schema", SAMPLING_SCHEMA) != SAMPLING_SCHEMA:
        raise ValueError("unknown multiview sampling schema")
    result["schema"] = SAMPLING_SCHEMA
    for key in ("trajectory_id", "stage"):
        if not isinstance(result.get(key), str) or not result[key]:
            raise ValueError(f"sampling protocol requires {key}")
    for key in ("view_id", "round_id", "position"):
        if isinstance(result.get(key), bool) or not isinstance(result.get(key), int) or result[key] < 0:
            raise ValueError(f"sampling protocol requires nonnegative integer {key}")
    result["seed"] = int(result.get("seed", 20261015))
    result["raw_points"] = int(result.get("raw_points", 16384))
    if result["raw_points"] < 512:
        raise ValueError("multiview raw_points must be at least 512")
    return result


def _seed(parts: list[Any]) -> int:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def sampling_seeds(protocol: Mapping[str, Any]) -> dict[str, int]:
    value = normalize_sampling_protocol(protocol)
    identity = [SAMPLING_SCHEMA, value["seed"], value["trajectory_id"], value["view_id"]]
    return {
        "goal": _seed(identity + ["goal"]),
        "current": _seed(identity + ["current", value["stage"], value["round_id"], value["position"]]),
    }


def index_sha256(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def sample_multiview_indices(
    current_count: int, goal_count: int, point_count: int, protocol: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from cad_foundation.vla.point_delta_dataset import _sample_indices

    value = normalize_sampling_protocol(protocol)
    if point_count != 512:
        raise ValueError("multiview observation contract requires exactly 512 input points")
    if min(current_count, goal_count) != value["raw_points"] or max(current_count, goal_count) != value["raw_points"]:
        raise ValueError("multiview raw point populations differ from the declared contract")
    seeds = sampling_seeds(value)
    current = _sample_indices(current_count, point_count, rng=np.random.default_rng(seeds["current"]),
                              positive=None, positive_fraction=0.25)
    goal = _sample_indices(goal_count, point_count, rng=np.random.default_rng(seeds["goal"]),
                           positive=None, positive_fraction=0.25)
    proof = dict(value, seeds=seeds, input_points=point_count,
                 current_population=current_count, goal_population=goal_count,
                 current_indices_sha256=index_sha256(current), goal_indices_sha256=index_sha256(goal),
                 rng_policy="independent_current_goal",
                 normalization_policy="canonical_full_goal_template_frame")
    return current, goal, proof


def view_tasks(transition_count: int, views: int, shard_index: int, num_shards: int):
    """Disjoint complete partition of transition/view pairs across workers."""
    if min(transition_count, views, num_shards) < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid multiview task partition")
    for transition in range(transition_count):
        for view in range(views):
            ordinal = transition * views + view
            if ordinal % num_shards == shard_index:
                yield transition, view
