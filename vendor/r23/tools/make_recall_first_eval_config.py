#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a recall-first inference config from a trained GEALS run."
    )
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-skeleton-k", type=int, default=12)
    parser.add_argument("--neural-candidate-budget", type=int, default=36)
    parser.add_argument("--execute-budget", type=int, default=36)
    return parser.parse_args()


def build_config(
    source: dict[str, Any],
    *,
    minimum_skeleton_k: int,
    neural_candidate_budget: int,
    execute_budget: int,
) -> dict[str, Any]:
    if minimum_skeleton_k <= 0:
        raise ValueError("minimum_skeleton_k must be positive")
    if neural_candidate_budget < minimum_skeleton_k:
        raise ValueError("neural candidate budget must cover every Skeleton")
    if execute_budget < neural_candidate_budget:
        raise ValueError(
            "recall-first evaluation must execute the full neural candidate budget"
        )

    config = copy.deepcopy(source)
    inference = config.setdefault("inference", {})
    geals = inference.setdefault("geals", {})
    if geals.get("schema") != "cad_vla_flow.geals_search.v1":
        raise ValueError("source config does not contain the GEALS search contract")

    geals.update({
        "enabled": True,
        "recall_first": True,
        "hard_skeleton_effect_pruning": False,
        "hard_full_effect_pruning": False,
        "minimum_skeleton_k": int(minimum_skeleton_k),
        "skeleton_max_k": max(
            int(minimum_skeleton_k), int(geals.get("skeleton_max_k", 12))
        ),
        "global_neural_beam_width": int(neural_candidate_budget),
        "execute_budget": int(execute_budget),
        # Keep the old pruning thresholds for an apples-to-apples audit. They no
        # longer remove candidates when recall_first is enabled.
        "coverage_k_values": list(dict.fromkeys(
            [1, 4, 8, 12, 32, int(execute_budget)]
        )),
    })
    inference["candidate_count"] = int(neural_candidate_budget)
    inference["execute_top_k"] = int(execute_budget)

    evaluation = config.setdefault("evaluation", {})
    evaluation["recall_first"] = {
        "schema": "cad_vla_flow.recall_first_evaluation.v1",
        "coverage_k_values": list(dict.fromkeys(
            [1, 4, 8, 12, 32, int(execute_budget)]
        )),
        "distance_tolerance_mm": [0.5, 1.0, 2.0],
        "distance_fsq_bin_tolerance": [1, 2, 4],
        "body_count_is_hard_constraint": True,
        "learned_effect_pruning_allowed": False,
    }
    return config


def main() -> None:
    args = parse_args()
    source = json.loads(args.source_config.read_text(encoding="utf-8"))
    config = build_config(
        source,
        minimum_skeleton_k=args.minimum_skeleton_k,
        neural_candidate_budget=args.neural_candidate_budget,
        execute_budget=args.execute_budget,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "PASS",
        "schema": "cad_vla_flow.recall_first_eval_config.v1",
        "source_config": args.source_config.resolve().as_posix(),
        "output": args.output.resolve().as_posix(),
        "minimum_skeleton_k": args.minimum_skeleton_k,
        "neural_candidate_budget": args.neural_candidate_budget,
        "execute_budget": args.execute_budget,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
