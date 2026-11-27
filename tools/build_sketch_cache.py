#!/usr/bin/env python3
"""Prepare train8/val4 real sketch goals, then optionally freeze-cache GPU3 features."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from minimal_cad.data import (
    SCHEMA, DEFAULT_CHECKPOINT, OBSERVATION_FIELDS, configure_legacy, frozen_features, load_cache,
    load_frozen_c, load_source, sha256,
)
from minimal_cad.io import atomic_json, source_hashes
from minimal_cad.probe_inputs import assert_baseline_observation_matches, rebuild_probe_observation
from minimal_cad.probe_targets import inspect_steps
from minimal_cad.sketch_targets import (
    PANEL_SCHEMA, SOURCE_DESIGN, encode_sketch_targets, generate_sketch_panel,
    panel_parameters, render_encoded_target, sketch_spec,
)

PREFLIGHT_SCHEMA = "cad_sketch.observation_preflight.v1"


def validate_panel(manifest, source, panel_dir):
    if (manifest.get("schema") != PANEL_SCHEMA or manifest.get("parameters") != panel_parameters()
            or manifest.get("source_row_index") != 27
            or manifest.get("source_design_id") != SOURCE_DESIGN):
        raise ValueError("Panel differs from its predeclared sketch contract")
    if manifest["source_current_sha256"] != sha256(source["metadata"]["current_step"]):
        raise ValueError("Panel current STEP differs from the source current")
    cases = manifest["cases"]
    if len(cases) != 12 or [case["case_id"] for case in cases] != [
            case["case_id"] for case in panel_parameters()]:
        raise ValueError("Expected exactly train8/val4 in declared order")
    hashes = set()
    for case in cases:
        if case["oracle_target_construction"] is not True or case["model_accuracy"] is not False:
            raise ValueError("Oracle target provenance missing")
        if (case.get("analytic_edit", {}).get("pass") is not True
                or case["inspection"]["shapes"]["target"]["solid_count"] != 1
                or not case["inspection"]["shapes"]["target"]["valid"]):
            raise ValueError("Real target validity/independent analytic evidence missing")
        for key, claim in (("target_step", "target_sha256"), ("goal_point_path", "surface_sha256")):
            path = Path(case[key]).resolve()
            if not path.is_relative_to(panel_dir.resolve()) or sha256(path) != case[claim]:
                raise ValueError("Panel target asset path/hash mismatch")
        if case["target_sha256"] in hashes:
            raise ValueError("Duplicate target asset in train/validation panel")
        hashes.add(case["target_sha256"])


def validate_prepared(preflight, source_cache, source_record, args):
    """Recheck saved CPU inputs and label binding before any frontend allocation."""
    expected_spec = sketch_spec(source_cache["spec"])
    for key in ("capacity", "capacity_schema", "model_config", "profile_contract", "distance_contract",
                "operations", "extent_types", "parameter_execution_contract", "sketch_contract"):
        if preflight["spec"].get(key) != expected_spec[key]:
            raise ValueError(f"Prepared sketch {key} differs from the source contract")
    if (args.source_index != 27 or source_record["metadata"]["design_id"] != SOURCE_DESIGN
            or preflight.get("observation_target_separation") is not True
            or preflight.get("trained_frontend") is not False
            or preflight["original_observation_parity"].get("bitwise_equal") is not True):
        raise ValueError("Prepared observation provenance is invalid")
    config_path = Path(source_cache["spec"]["source_config"])
    if sha256(config_path) != source_cache["spec"]["source_config_sha256"]:
        raise ValueError("Source config changed since the source cache")
    config = json.loads(config_path.read_text())
    if config != preflight["source_config"]:
        raise ValueError("Prepared source config differs from its immutable source")
    receipt = json.loads(Path(config["data"]["smoke_subset_receipt"]).read_text())
    if receipt != preflight["source_receipt"]:
        raise ValueError("Prepared bounded receipt differs from its source")
    for path, claim in source_cache["spec"].get("source_hashes", {}).items():
        # The new local decoder can evolve; the reused frozen frontend and
        # source geometry implementations must retain their source identities.
        if "/src/cad_vla_flow/" in path or path.endswith("cad_foundation/vla/point_delta_dataset.py"):
            if sha256(path) != claim:
                raise ValueError(f"Frozen frontend/source geometry implementation changed: {path}")
    manifest = json.loads((args.panel_dir / "targets.json").read_text())
    allowed = set(OBSERVATION_FIELDS) | {
        "schema", "normalization_center", "normalization_scale", "extent_executable_mask",
        "extent_direction_compatibility", "extent_distance_valid",
    }
    checked_assets = {}
    for split, count in (("train", 8), ("val", 4)):
        rows, observations = preflight[split], preflight["observations"][split]
        cases = [case for case in manifest["cases"] if case["split"] == split]
        if len(rows) != count or len(observations) != count or len(cases) != count:
            raise ValueError("Prepared panel must contain exactly train8/val4")
        for row, item, case in zip(rows, observations, cases, strict=True):
            meta = row["metadata"]
            if set(item) - allowed:
                raise ValueError("Prepared observation contains fields outside the input-only contract")
            if row["features"] or meta["condition_id"] != case["case_id"] or meta["split"] != split:
                raise ValueError("Prepared row split/identity/features differ")
            if (float(item["normalization_scale"]) != meta["scale_mm"]
                    or meta["goal_step"] != case["goal_step"]
                    or meta["goal_point_path"] != case["goal_point_path"]
                    or meta["current_step"] != source_record["metadata"]["current_step"]):
                raise ValueError("Prepared observation frame/assets disagree with its case")
            proof = meta["probe_observation_contract"]
            if (proof["ground_truth_conditioning"] is not False
                    or proof["source_sample_id"] != source_record["metadata"]["sample_id"]):
                raise ValueError("Prepared observation uses the wrong source or GT conditioning")
            for path, claim in proof["asset_sha256"].items():
                if path not in checked_assets:
                    checked_assets[path] = sha256(path)
                if checked_assets[path] != claim:
                    raise ValueError("Prepared observation geometry asset changed")
            for tensor in item.values():
                if isinstance(tensor, torch.Tensor) and tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    raise ValueError("Prepared observation contains nonfinite values")
            expected = encode_sketch_targets(item, meta, case, preflight["spec"])
            if set(expected) != set(row["targets"]):
                raise ValueError("Prepared target fields differ from the declared label contract")
            for key, tensor in expected.items():
                if not torch.equal(tensor, row["targets"][key]):
                    raise ValueError(f"Prepared target does not encode its declared physical case: {key}")


def prepare(args, source_cache, source_record, spec):
    if args.source_index != 27 or source_record["metadata"]["design_id"] != SOURCE_DESIGN:
        raise ValueError("Only the declared row 27 hexagonal current is in scope")
    config, receipt, vocab, _, _, datasets = load_source(
        source_cache["spec"]["source_config"], train_limit=28, val_limit=1)
    dataset = datasets["train"]
    original_item = dataset[args.source_index]
    if original_item["sample_id"] != source_record["metadata"]["sample_id"]:
        raise ValueError("Source dataset and source cache row disagree")
    parity_item, _ = rebuild_probe_observation(dataset, args.source_index,
        source_record["metadata"]["goal_point_path"], source_record["metadata"]["goal_step"],
        condition_id="original_adapter_parity")
    parity = assert_baseline_observation_matches(original_item, parity_item)
    manifest_path = args.panel_dir / "targets.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = generate_sketch_panel(source_record, spec, args.panel_dir)
    validate_panel(manifest, source_record, args.panel_dir)
    rows, observations, audits = {"train": [], "val": []}, {"train": [], "val": []}, []
    for case in manifest["cases"]:
        item, metadata = rebuild_probe_observation(dataset, args.source_index,
            case["goal_point_path"], case["goal_step"], condition_id=case["case_id"])
        targets = encode_sketch_targets(item, metadata, case, spec)
        metadata.update(split=case["split"], row_index=len(rows[case["split"]]),
            profile_schema_json=copy.deepcopy(case["profile_schema_json"]),
            sketch_family=case["family"], target_manifest=str(args.panel_dir / case["case_id"] / "target_manifest.json"))
        record = {"features": {}, "targets": targets, "metadata": metadata}
        roundtrip_root = args.panel_dir / case["case_id"] / "observation_scale_gt_roundtrip"
        roundtrip_receipt = args.panel_dir / case["case_id"] / "gt_roundtrip.json"
        if roundtrip_receipt.exists():
            previous = json.loads(roundtrip_receipt.read_text())
            if (previous["target_sha256"] != case["target_sha256"]
                    or previous["scale_mm"] != metadata["scale_mm"]
                    or sha256(previous["roundtrip_step"]) != previous["roundtrip_sha256"]):
                raise ValueError("Existing GT roundtrip evidence differs")
            proof = previous["inspection"]
        else:
            attempt = 1
            fresh_root = roundtrip_root
            while fresh_root.exists():
                attempt += 1
                fresh_root = roundtrip_root.with_name(roundtrip_root.name + f"_attempt_{attempt:02d}")
            roundtrip_step, _ = render_encoded_target(record, targets, spec, fresh_root)
            proof = inspect_steps({"target": case["target_step"], "roundtrip": roundtrip_step},
                comparisons=[("target", "roundtrip")])
        difference = proof["comparisons"]["target__roundtrip"]
        if difference["symmetric_difference_relative"] > 1e-7:
            raise ValueError(f"GT encode/decode changes real geometry: {case['case_id']}: {difference}")
        shape = proof["shapes"]["roundtrip"]
        if not shape["valid"] or shape["solid_count"] != 1:
            raise ValueError("GT tensor roundtrip does not yield one valid solid")
        if not roundtrip_receipt.exists():
            atomic_json(roundtrip_receipt, {"target_sha256": case["target_sha256"],
                "scale_mm": metadata["scale_mm"], "roundtrip_step": str(roundtrip_step),
                "roundtrip_sha256": sha256(roundtrip_step), "inspection": proof})
        rows[case["split"]].append(record)
        observations[case["split"]].append(item)
        audits.append({"case_id": case["case_id"], "scale_mm": metadata["scale_mm"],
                      "gt_roundtrip": difference, "valid_single_solid": True,
                      "profile_count": int(targets["profile_count"]),
                      "loop_count": targets["loop_count"].tolist(),
                      "curve_count": targets["curve_count"].tolist()})
        print(json.dumps({"event": "sketch_input_validated", **audits[-1]}), flush=True)
    spec["target_panel_sha256"] = sha256(manifest_path)
    spec["source_cache_sha256"] = sha256(args.source_cache)
    spec["source_hashes"] = {str(ROOT / name): claim for name, claim in source_hashes(ROOT).items()
                              if name.startswith("minimal_cad/")}
    preflight = {"schema": PREFLIGHT_SCHEMA, "spec": spec, **rows, "observations": observations,
        "source_cache": str(args.source_cache.resolve()), "source_index": args.source_index,
        "source_cache_sha256": spec["source_cache_sha256"],
        "panel_manifest": str(manifest_path.resolve()), "panel_sha256": spec["target_panel_sha256"],
        "source_config": config, "source_receipt": receipt,
        "original_observation_parity": parity, "audits": audits,
        "observation_target_separation": True, "trained_frontend": False}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "preflight.pt").open("xb") as stream:
        torch.save(preflight, stream)
    report = {key: preflight[key] for key in (
        "schema", "source_cache", "source_index", "source_cache_sha256", "panel_manifest",
        "panel_sha256", "original_observation_parity", "audits", "observation_target_separation")}
    report.update(status="PREFLIGHT_PASS", train_rows=8, val_rows=4,
                  gpu_loaded=False, model_trained=False, spec=spec)
    atomic_json(args.output_dir / "preflight.json", report)
    return preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--source-index", type=int, default=27)
    parser.add_argument("--panel-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--c-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20260914)
    configure_legacy()
    source = load_cache(args.source_cache)
    if args.source_index != 27 or args.source_index >= len(source["train"]):
        raise ValueError("Source must include declared train row 27")
    source_record = source["train"][args.source_index]
    spec = sketch_spec(source["spec"])
    prepared_path = args.output_dir / "preflight.pt"
    if prepared_path.exists():
        preflight = torch.load(prepared_path, map_location="cpu", weights_only=False)
        if (preflight.get("schema") != PREFLIGHT_SCHEMA
                or preflight["source_cache_sha256"] != sha256(args.source_cache)
                or preflight["source_index"] != args.source_index
                or preflight["panel_sha256"] != sha256(args.panel_dir / "targets.json")):
            raise ValueError("Cached preflight provenance differs")
        validate_panel(json.loads((args.panel_dir / "targets.json").read_text()), source_record, args.panel_dir)
    else:
        preflight = prepare(args, source, source_record, spec)
    validate_prepared(preflight, source, source_record, args)
    if args.preflight_only:
        print(json.dumps({"status": "PREFLIGHT_PASS", "train": 8, "val": 4,
                          "preflight": str(prepared_path), "gpu_loaded": False}), flush=True)
        return
    if args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") not in (
        "3", "GPU-9bcacdb0-d674-c6e1-1a75-c02ce4b674b0"):
        raise ValueError("Feature caching requires physical GPU3 via CUDA_VISIBLE_DEVICES")
    cache_path = args.output_dir / "cache.pt"
    if cache_path.exists():
        raise FileExistsError(f"Refusing to overwrite completed cache: {cache_path}")
    if sha256(args.c_checkpoint) != source["initialization"]["checkpoint_sha256"]:
        raise ValueError("Requested C checkpoint differs from source cache before GPU allocation")
    with Path("/tmp/cad_vla_minimal_gpu3.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

        started = time.monotonic()
        config, receipt = preflight["source_config"], preflight["source_receipt"]
        vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
        frontend, initialization = load_frozen_c(args.c_checkpoint, config, receipt, vocab, torch.device(args.device))
        for name in ("checkpoint_sha256", "sonata_checkpoint_sha256"):
            if initialization[name] != source["initialization"][name]:
                raise ValueError("Frozen frontend differs from source cache")
        for split in ("train", "val"):
            for row, observation in zip(preflight[split], preflight["observations"][split], strict=True):
                row["features"] = frozen_features(frontend, observation, torch.device(args.device))
                print(json.dumps({"event": "sketch_features_cached", "split": split,
                                  "row": row["metadata"]["row_index"]}), flush=True)
        payload = {"schema": SCHEMA, "spec": preflight["spec"],
                   "train": preflight["train"], "val": preflight["val"],
                   "initialization": initialization}
        with cache_path.open("xb") as stream:
            torch.save(payload, stream)
        report = {"schema": SCHEMA, "status": "COMPLETE", "cache_path": str(cache_path.resolve()),
                  "cache_sha256": sha256(cache_path), "cache_bytes": cache_path.stat().st_size,
                  "train_rows": 8, "val_rows": 4, "elapsed_seconds": time.monotonic()-started,
                  "observation_target_separation": True, "trained_frontend": False,
                  "preflight_sha256": sha256(prepared_path), "spec": preflight["spec"],
                  "initialization": initialization}
        atomic_json(args.output_dir / "cache_report.json", report)
        print(json.dumps({key: report[key] for key in (
            "status", "cache_path", "train_rows", "val_rows", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
