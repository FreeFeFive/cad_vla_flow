#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

from cad_vla_flow.nested_module_search import NESTED_MODULE_TOPK_SCHEMA


MODULE_WIDTH_KEYS = (
    "skeleton_k",
    "profile_topology_k",
    "profile_fsq_k",
    "profile_residual_trajectories",
    "parameter_k",
    "distance_residual_trajectories",
)


def theoretical_cartesian_candidates(nested: dict[str, Any]) -> int:
    complete = 1
    for key in MODULE_WIDTH_KEYS:
        complete *= int(nested[key])
    return complete


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--search-semantics",
        choices=("conditional_cartesian_product", "serial_fixed_beam"),
        default="conditional_cartesian_product",
    )
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--skeleton-k", type=int, default=2)
    parser.add_argument("--profile-topology-k", type=int, default=2)
    parser.add_argument("--profile-fsq-k", type=int, default=2)
    parser.add_argument(
        "--profile-fsq-mean-abs-bin-tolerance", type=float, default=3.0
    )
    parser.add_argument("--profile-residual-trajectories", type=int, default=2)
    parser.add_argument("--parameter-k", type=int, default=2)
    parser.add_argument("--distance-residual-trajectories", type=int, default=2)
    parser.add_argument("--topology-oversample-factor", type=int, default=4)
    parser.add_argument("--maximum-complete-candidates", type=int, default=4096)
    return parser.parse_args()


def build_config(source: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    search_semantics = str(
        getattr(args, "search_semantics", "conditional_cartesian_product")
    )
    beam_width = int(getattr(args, "beam_width", 8))
    if search_semantics not in {
        "conditional_cartesian_product",
        "serial_fixed_beam",
    }:
        raise ValueError(f"unsupported search semantics: {search_semantics}")
    widths = (
        args.skeleton_k,
        args.profile_topology_k,
        args.profile_fsq_k,
        args.profile_residual_trajectories,
        args.parameter_k,
        args.distance_residual_trajectories,
    )
    if any(int(value) <= 0 for value in widths) or beam_width <= 0:
        raise ValueError("every nested module width must be positive")
    profile_fsq_tolerance = float(
        getattr(args, "profile_fsq_mean_abs_bin_tolerance", 3.0)
    )
    if not math.isfinite(profile_fsq_tolerance) or profile_fsq_tolerance < 0.0:
        raise ValueError(
            "profile FSQ mean absolute bin tolerance must be finite and nonnegative"
        )
    if search_semantics == "serial_fixed_beam" and any(
        int(value) != beam_width for value in widths
    ):
        raise ValueError(
            "serial fixed beam requires every module width to equal beam_width"
        )
    complete = 1
    for value in widths:
        complete *= int(value)
    peak = (
        beam_width * max(int(value) for value in widths[1:])
        if search_semantics == "serial_fixed_beam"
        else complete
    )
    if peak > args.maximum_complete_candidates:
        raise ValueError(
            f"peak candidate count {peak} exceeds explicit maximum "
            f"{args.maximum_complete_candidates}"
        )

    config = copy.deepcopy(source)
    inference = config.setdefault("inference", {})
    geals = inference.setdefault(
        "geals", {"schema": "cad_vla_flow.geals_search.v1"}
    )
    if geals.get("schema") != "cad_vla_flow.geals_search.v1":
        raise ValueError("source config has an incompatible GEALS contract")
    geals["enabled"] = False
    structured = inference.setdefault("structured_search", {})
    if not isinstance(structured, dict):
        raise ValueError("source structured_search must be a mapping")
    structured["enabled"] = False
    final_candidates = beam_width if (
        search_semantics == "serial_fixed_beam"
    ) else complete
    execute_top_k = (
        beam_width
        if search_semantics == "serial_fixed_beam"
        else complete
    )
    coverage = sorted({1, 4, 8, execute_top_k})
    inference["nested_module_topk"] = {
        "schema": NESTED_MODULE_TOPK_SCHEMA,
        "enabled": True,
        "search_semantics": search_semantics,
        "beam_width": beam_width,
        "skeleton_k": int(args.skeleton_k),
        "profile_topology_k": int(args.profile_topology_k),
        "profile_topology_oversample_factor": int(
            args.topology_oversample_factor
        ),
        "profile_fsq_k": int(args.profile_fsq_k),
        "profile_fsq_mean_abs_bin_tolerance": float(
            profile_fsq_tolerance
        ),
        "profile_residual_trajectories": int(
            args.profile_residual_trajectories
        ),
        "parameter_k": int(args.parameter_k),
        "distance_residual_trajectories": int(
            args.distance_residual_trajectories
        ),
        "maximum_complete_candidates": int(
            args.maximum_complete_candidates
        ),
        "coverage_k_values": coverage,
    }
    inference["candidate_count"] = final_candidates
    inference["execute_top_k"] = execute_top_k
    return config


def main() -> None:
    args = parse_args()
    source = json.loads(args.source_config.read_text(encoding="utf-8"))
    config = build_config(source, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    nested = config["inference"]["nested_module_topk"]
    theoretical_complete = theoretical_cartesian_candidates(nested)
    print(json.dumps({
        "status": "PASS",
        "schema": NESTED_MODULE_TOPK_SCHEMA,
        "output": args.output.resolve().as_posix(),
        "nested_module_topk": nested,
        "theoretical_cartesian_candidates_per_row": theoretical_complete,
        "materialized_final_expansion_per_row": config["inference"]["candidate_count"],
        "execute_top_k": config["inference"]["execute_top_k"],
        "all_compilable_candidates_will_execute": (
            nested["search_semantics"] == "conditional_cartesian_product"
        ),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
