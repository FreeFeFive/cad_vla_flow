#!/usr/bin/env python3
"""Fail-closed validation for a capacity by nested-data grid plan."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED_MODELS = {
    "small": (128, 4, 256, 4, 8, 1024),
    "base": (192, 6, 512, 6, 8, 2048),
    "large": (256, 8, 768, 8, 12, 3072),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"mapping expected in {path}")
    return value


def main() -> None:
    args = parse_args()
    plan = load(args.plan.resolve())
    if plan.get("schema") != "cad_vla_flow.capacity_data_grid_plan.v1":
        raise ValueError("grid plan schema differs")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("grid plan has no jobs")
    expected_count = len(plan["models"]) * len(plan["data_sizes"]) * int(plan["replicates"])
    if len(jobs) != expected_count:
        raise ValueError("grid cell count differs from the Cartesian product")

    prefixes: dict[tuple[int, int], list[int]] = {}
    cells: set[str] = set()
    for job in jobs:
        cell = str(job["cell"])
        if cell in cells:
            raise ValueError(f"duplicate grid cell: {cell}")
        cells.add(cell)
        config = load(Path(job["config"]))
        model = config["model"]
        skeleton = model["skeleton_flow"]
        actual = (
            int(model["hidden_dim"]), int(model["num_heads"]),
            int(skeleton["model_dim"]), int(skeleton["num_layers"]),
            int(skeleton["num_heads"]), int(skeleton["feedforward_dim"]),
        )
        if actual != EXPECTED_MODELS[job["model_scale"]]:
            raise ValueError(f"model dimensions differ in {cell}: {actual}")
        if int(model["profile_flow"]["geometry_fsq"]["bin_count"]) != 256:
            raise ValueError(f"Profile FSQ changed in {cell}")
        if int(model["ordered_magnitude_fsq"]["bin_count"]) != 256:
            raise ValueError(f"distance FSQ changed in {cell}")
        training = config["training"]
        for key in (
            "initial_checkpoint", "skeleton_pretrained_checkpoint",
            "model_warm_start_checkpoint",
        ):
            if training.get(key) is not None:
                raise ValueError(f"{cell} is not a from-scratch run: {key}")
        subset = training["capacity_data_subset"]
        indices = subset["indices"]
        if len(indices) != int(job["data_rows"]):
            raise ValueError(f"subset size differs in {cell}")
        digest = hashlib.sha256(
            json.dumps(indices, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        if digest != subset["indices_sha256"] or digest != job["subset_sha256"]:
            raise ValueError(f"subset digest differs in {cell}")
        key = (int(job["replicate"]), int(job["data_rows"]))
        if key in prefixes and prefixes[key] != indices:
            raise ValueError("model cells do not share the same data subset")
        prefixes[key] = indices
        if config["data"].get("max_train_rows") != 0:
            raise ValueError("grid must mask the authoritative full manifest")
        if config["data"].get("max_val_rows") != 0:
            raise ValueError("grid must use the complete validation split")
        for section in ("recall_set_training", "self_recovery", "geals_training"):
            if bool((config["loss"].get(section) or {}).get("enabled", False)):
                raise ValueError(f"capacity diagnostic must disable {section}")
        if bool((training.get("exposure_robustness") or {}).get("enabled", False)):
            raise ValueError("capacity diagnostic must disable exposure training")

    for replicate in range(1, int(plan["replicates"]) + 1):
        previous: list[int] = []
        for size in sorted(int(value) for value in plan["data_sizes"]):
            current = prefixes[(replicate, size)]
            if current[: len(previous)] != previous:
                raise ValueError("data-scale subsets are not nested prefixes")
            previous = current
    print(json.dumps({
        "status": "PASS",
        "schema": "cad_vla_flow.capacity_data_grid_preflight.v1",
        "jobs": len(jobs),
        "cells": sorted(cells),
        "nested_subsets": True,
        "from_scratch": True,
        "q256_unchanged": True,
        "full_validation_split": True,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
