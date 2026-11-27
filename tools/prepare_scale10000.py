#!/usr/bin/env python3
"""Build a large no-RL cache without changing the bounded scale1000 path.

The canonical train split contains multiple transitions for many designs. This
selector covers designs in deterministic rounds and allows a bounded number of
transitions per design, preventing the first manifest prefix from dominating
the large experiment.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.data import configure_legacy
from tools import prepare_scale1000 as base

PARENT = base.PARENT
BREP = base.BREP
TEMPLATE = base.TEMPLATE


def _read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _round_robin(groups: OrderedDict, count: int, max_per_design: int) -> list[dict]:
    selected = []
    for round_index in range(max_per_design):
        for candidates in groups.values():
            if round_index < len(candidates):
                selected.append(candidates[round_index])
                if len(selected) == count:
                    return selected
    return selected


def select(args):
    from cad_vla_flow import canonical_dataset as canonical
    from cad_vla_flow.smoke_subset import selected_index, validate_subset

    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = json.loads(base.DEFAULT_CONFIG.read_text())
    admission_path = PARENT / "canonical_dataset_admission.json"
    admission = json.loads(admission_path.read_text())
    receipt = dict(
        schema="cad_vla_flow.bounded_smoke_subset.v1",
        scope="selected_train_val_rows_only",
        full_dataset_revalidated=False,
        test_opened=False,
        parent_admission_path=str(admission_path),
        parent_admission_sha256=digest(admission_path),
        parent_manifest_claims=admission["manifests"],
        selected={},
        cache_indices={},
    )

    exclusions = []
    sample_ids = set()
    val_designs = set()
    selected_rows = {}
    scanned = {}

    val_parent = PARENT / "val.canonical.jsonl"
    val_rows = []
    with val_parent.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            scanned["val"] = index + 1
            if len(val_rows) >= args.val_count:
                break
            row = json.loads(line)
            reason = base.eligibility(row)
            identity = (row["source_dataset"], row["design_id"])
            if row["sample_id"] in sample_ids:
                reason = "duplicate_sample"
            if reason:
                exclusions.append(dict(split="val", sample_id=row["sample_id"], reason=reason))
                continue
            val_rows.append(row)
            val_designs.add(identity)
            sample_ids.add(row["sample_id"])
    if len(val_rows) != args.val_count:
        raise ValueError(f"val: only {len(val_rows)}/{args.val_count} eligible rows")
    selected_rows["val"] = val_rows

    train_parent = PARENT / "train.canonical.jsonl"
    groups: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()
    with train_parent.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            scanned["train"] = index + 1
            row = json.loads(line)
            identity = (row["source_dataset"], row["design_id"])
            reason = base.eligibility(row)
            if identity in val_designs:
                reason = "cross_split_design"
            if row["sample_id"] in sample_ids:
                reason = "duplicate_sample"
            if reason:
                exclusions.append(dict(split="train", sample_id=row["sample_id"], reason=reason))
                continue
            groups.setdefault(identity, []).append(row)

    train_rows = _round_robin(groups, args.train_count, args.max_transitions_per_design)
    if len(train_rows) != args.train_count:
        available = sum(min(len(rows), args.max_transitions_per_design) for rows in groups.values())
        raise ValueError(
            f"train: only {len(train_rows)}/{args.train_count} rows available under "
            f"max_transitions_per_design={args.max_transitions_per_design}; bounded={available}"
        )
    selected_ids = {row["sample_id"] for row in train_rows}
    for identity, candidates in groups.items():
        for row in candidates:
            if row["sample_id"] not in selected_ids:
                reason = (
                    "max_transitions_per_design"
                    if candidates.index(row) >= args.max_transitions_per_design
                    else "train_budget"
                )
                exclusions.append(dict(split="train", sample_id=row["sample_id"], reason=reason))
    selected_rows["train"] = train_rows
    sample_ids.update(selected_ids)

    selected = {
        split: [canonical._materialise_asset_paths(row, manifest_base=PARENT) for row in rows]
        for split, rows in selected_rows.items()
    }
    for split, rows in selected.items():
        path = args.output_dir / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        receipt["selected"][split] = dict(
            source_path=str(PARENT / f"{split}.canonical.jsonl"),
            path=str(path.resolve()),
            rows=len(rows),
            sha256=digest(path),
            sample_ids=[row["sample_id"] for row in rows],
        )
        config["data"][f"{split}_manifest"] = str(path.resolve())

    index, scanned_index = selected_index(BREP, sample_ids)
    index_path = args.output_dir / "pointercad_brep_index.json"
    atomic_json(index_path, index)
    receipt["cache_indices"]["pointercad_brep_index"] = dict(
        source_path=str(BREP),
        path=str(index_path.resolve()),
        rows=len(index["entries"]),
        metadata_entries_scanned=scanned_index,
        sha256=digest(index_path),
    )
    receipt_path = args.output_dir / "subset.json"
    atomic_json(receipt_path, receipt)
    config["data"].update(
        pointercad_brep_index=str(index_path.resolve()),
        smoke_subset_receipt=str(receipt_path.resolve()),
        profile_capacity=base.CAPACITY,
        max_train_rows=args.train_count,
        max_val_rows=args.val_count,
    )
    config["data"].pop("test_manifest", None)
    config["dense1088_run"].update(
        preset="smoke",
        data_scope=receipt["schema"],
    )
    atomic_json(args.output_dir / "source_config.json", config)
    proof = validate_subset(config)
    template = base.load_cache(TEMPLATE)
    spec = copy.deepcopy(template["spec"])
    spec["experiment_scope"] = "real_multiple_parts_one_edit_goal_next_state"
    report = dict(
        status="SELECTED",
        train_count=args.train_count,
        val_count=args.val_count,
        train_designs=len({r["design_id"] for r in selected["train"]}),
        val_designs=len({r["design_id"] for r in selected["val"]}),
        design_split_disjoint=True,
        selection="eligible_round_robin_multi_transition_per_design",
        max_transitions_per_design=args.max_transitions_per_design,
        source_metadata_rows_scanned=scanned,
        geometry_loaded_from_test=False,
        excluded=exclusions,
        canonical_validation=proof,
        goal_policy="input_goal_is_sealed_surrogate_next_geometry_for_one_edit_task",
        acceptance=dict(profile_max_error_mm=0.5, distance_error_mm=0.5),
        template_cache_sha256=digest(TEMPLATE),
        sources=source_hashes(ROOT),
    )
    atomic_json(args.output_dir / "spec.json", spec)
    atomic_json(args.output_dir / "selection.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("excluded", "canonical_validation", "sources")} ), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "prepare", "cache"))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=10000)
    parser.add_argument("--val-count", type=int, default=127)
    parser.add_argument("--max-transitions-per-design", type=int, default=3)
    parser.add_argument("--prepare-per-split", type=int, default=0)
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1, 3), default=3,
                        help="physical CUDA device used only by the cache phase")
    args = parser.parse_args()
    if not (1 <= args.train_count <= 10000 and 1 <= args.val_count <= 127):
        raise ValueError("Require train<=10000 and val<=127")
    if not 1 <= args.max_transitions_per_design <= 3:
        raise ValueError("max-transitions-per-design must be in [1, 3]")
    if args.prepare_per_split < 0:
        raise ValueError("prepare-per-split must be nonnegative")
    torch.set_num_threads(4)
    torch.manual_seed(20260922)
    configure_legacy()
    if args.phase == "select":
        select(args)
    elif args.phase == "prepare":
        base.prepare(args)
    else:
        base.cache(args)


if __name__ == "__main__":
    main()
