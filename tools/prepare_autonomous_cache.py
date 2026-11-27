#!/usr/bin/env python3
"""Reuse bounded observations/labels without decision priors or semantic masks."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minimal_cad.data import load_cache
from minimal_cad.io import atomic_json, digest, source_hashes

REMOVED_FEATURES = (
    "base_operation_logits", "base_pointer_logits", "operation_mask",
    "extent_mask", "direction_mask",
)
AUTONOMY_CONTRACT = {
    "schema": "cad_autonomous.decision_policy.v3",
    "decode_policy": "autonomous_v3_no_semantic_override",
    "learned_loop_roles": True,
    "curve_type_conditioned_mask": False,
    "post_argmax_type_repair": False,
    "frozen_decision_priors": False,
    "semantic_action_masks": False,
    "actor_action_domain": "all_known_vocabulary_classes",
    "unsupported_execution_policy": "reject_original_prediction_without_substitution",
    "retained_constraints": [
        "exclude_unknown_and_padding_classes", "valid_planar_support_entities",
        "positive_counts_on_active_branches_and_fixed_capacity",
        "shared_vertex_closed_loop_parameterization", "fixed_analytic_FSQ64",
        "bounded_Flow_residual_in_selected_bin", "fixed_zero_taper_and_plane_start",
        "single_coplanar_extrusion_and_executor_capabilities",
        "CAD_geometry_validation_and_0.001_mm_compilation",
    ],
    "frozen_observation_frontend": "R20-C_and_Sonata_retained",
    "rl_enabled": False,
}


def prepare_payload(source, train_limit=32, val_limit=4):
    if not 1 <= train_limit <= 32 or not 1 <= val_limit <= 4:
        raise ValueError("Require train<=32 and val<=4, both positive")
    if len(source["train"]) > 32 or len(source["val"]) > 4:
        raise ValueError("Source must already be bounded train<=32/val<=4")
    if len(source["train"]) < train_limit or len(source["val"]) < val_limit:
        raise ValueError("Source has fewer rows than requested")
    payload = {k: copy.deepcopy(v) for k, v in source.items() if k not in ("train", "val")}
    removed = {k: 0 for k in REMOVED_FEATURES}
    for split, limit in (("train", train_limit), ("val", val_limit)):
        payload[split] = copy.deepcopy(source[split][:limit])
        for original, row in zip(source[split], payload[split]):
            for key in REMOVED_FEATURES:
                removed[key] += int(row["features"].pop(key, None) is not None)
            for key, tensor in row["features"].items():
                if not torch.equal(tensor, original["features"][key]):
                    raise ValueError(f"Observation changed: {split}/{key}")
            for key, tensor in row["targets"].items():
                if not torch.equal(tensor, original["targets"][key]):
                    raise ValueError(f"Target changed: {split}/{key}")
            if row["metadata"] != original["metadata"]:
                raise ValueError("Sample metadata changed")
    spec = payload["spec"]
    spec["model_config"]["architecture_version"] = 3
    spec["autonomy_contract"] = copy.deepcopy(AUTONOMY_CONTRACT)
    if "sketch_contract" in spec:
        spec["sketch_contract"].pop("first_loop_outer_remaining_inner", None)
        spec["sketch_contract"]["loop_role_source"] = "learned_classifier"
        spec["sketch_contract"]["label_serialization"] = "inherited_outer_first_labels_only"
    # Preserve the original provenance, including frozen frontend identities.
    # The current implementation is separately bound in each training receipt.
    return payload, removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--val-limit", type=int, default=4)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    source = load_cache(args.source_cache)
    payload, removed = prepare_payload(source, args.train_limit, args.val_limit)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    destination = args.output_dir / "cache.pt"
    with destination.open("xb") as stream:
        torch.save(payload, stream)
    report = {
        "schema": "cad_autonomous.bounded_cache_receipt.v3", "status": "COMPLETE",
        "source_cache": str(args.source_cache.resolve()),
        "source_cache_sha256": digest(args.source_cache),
        "cache": str(destination.resolve()), "cache_sha256": digest(destination),
        "train_count": len(payload["train"]), "val_count": len(payload["val"]),
        "removed_feature_instances": removed,
        "retained_observations_bitwise_equal": True, "targets_bitwise_equal": True,
        "metadata_unchanged": True, "autonomy_contract": AUTONOMY_CONTRACT,
        "sources": source_hashes(ROOT),
        "validation_scope": "same_seen_part_and_support_previously_observed_val4",
    }
    atomic_json(args.output_dir / "cache_report.json", report)
    print(f"CACHE_COMPLETE={destination}")


if __name__ == "__main__":
    main()
