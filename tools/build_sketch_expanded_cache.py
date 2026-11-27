#!/usr/bin/env python3
"""Expand the fixed same-current panel to train32/val4 without changing the model."""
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
from minimal_cad.data import SCHEMA, DEFAULT_CHECKPOINT, configure_legacy, frozen_features, load_frozen_c
from minimal_cad.expanded_panel import (
    REFERENCE_RUN, SOURCE_CACHE, OUTPUT_ROOT, PREFLIGHT_SCHEMA, _save, _sha,
    assert_tensors_identical, prepare_expansion, validate_expansion, validate_reference,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, default=REFERENCE_RUN)
    parser.add_argument("--source-cache", type=Path, default=SOURCE_CACHE)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--c-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.output_root.resolve() != OUTPUT_ROOT:
        raise ValueError("Expanded run must use the declared fresh output root")
    torch.set_num_threads(4)
    torch.manual_seed(20260914)
    configure_legacy()
    reference = validate_reference(args.reference_run, args.source_cache)
    cache_dir = args.output_root / "cache"
    prepared_path = cache_dir / "preflight.pt"
    if prepared_path.exists():
        prepared = torch.load(prepared_path, map_location="cpu", weights_only=False)
    else:
        prepared = prepare_expansion(reference, args.output_root)
        validate_expansion(prepared, reference, args.output_root)
        cache_dir.mkdir(parents=True, exist_ok=True)
        with prepared_path.open("xb") as stream:
            torch.save(prepared, stream)
        report = {"schema": PREFLIGHT_SCHEMA, "status": "PREFLIGHT_PASS",
            "train_rows": 32, "val_rows": 4, "new_training_rows": 24,
            "reused_feature_and_target_rows": 12, "reused_rows_bitwise_equal": True,
            "preflight_sha256": _sha(prepared_path), "panel_sha256": prepared["panel_sha256"],
            "binding": prepared["binding"], "spec": prepared["spec"], "audits": prepared["audits"],
            "gpu_loaded": False, "frontend_trained": False, "observation_target_separation": True}
        _save(cache_dir / "preflight.json", report)
    report = json.loads((cache_dir / "preflight.json").read_text())
    if _sha(prepared_path) != report["preflight_sha256"]:
        raise ValueError("Expanded saved observation preflight hash differs")
    validate_expansion(prepared, reference, args.output_root)
    if args.preflight_only:
        print(json.dumps({"status": "PREFLIGHT_PASS", "train": 32, "val": 4,
            "reused_feature_rows": 12, "new_observations": 24, "gpu_loaded": False,
            "preflight": str(prepared_path)}), flush=True)
        return
    if args.device != "cuda:0" or os.environ.get("CUDA_VISIBLE_DEVICES") not in (
        "3", "GPU-9bcacdb0-d674-c6e1-1a75-c02ce4b674b0"):
        raise ValueError("Expanded cache requires physical GPU3 via CUDA_VISIBLE_DEVICES")
    cache_path = cache_dir / "cache.pt"
    if cache_path.exists():
        raise FileExistsError(f"Refusing to replace expanded cache: {cache_path}")
    if _sha(args.c_checkpoint) != reference["reference"]["initialization"]["checkpoint_sha256"]:
        raise ValueError("Frozen C checkpoint differs from original features")
    with Path("/tmp/cad_vla_minimal_gpu3.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

        started = time.monotonic()
        config, receipt = prepared["source_config"], prepared["source_receipt"]
        vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
        model, initialization = load_frozen_c(args.c_checkpoint, config, receipt, vocab, torch.device(args.device))
        for key in ("checkpoint_sha256", "sonata_checkpoint_sha256"):
            if initialization[key] != reference["reference"]["initialization"][key]:
                raise ValueError("Expanded frozen frontend differs from reused feature source")
        count = 0
        for row in prepared["train"][8:]:
            identity = row["metadata"]["condition_id"]
            row["features"] = frozen_features(model, prepared["observations"][identity], torch.device(args.device))
            count += 1
            print(json.dumps({"event": "expanded_features_cached", "case_id": identity}), flush=True)
        if count != 24:
            raise ValueError("Only the 24 new training rows may receive feature extraction")
        for split, limit in (("train", 8), ("val", 4)):
            for index in range(limit):
                for group in ("features", "targets"):
                    assert_tensors_identical(reference["reference"][split][index][group],
                        prepared[split][index][group], f"final reused {group}")
        payload = {"schema": SCHEMA, "spec": prepared["spec"], "train": prepared["train"],
                   "val": prepared["val"], "initialization": initialization}
        with cache_path.open("xb") as stream:
            torch.save(payload, stream)
        cache_report = {"schema": SCHEMA, "status": "COMPLETE", "cache_path": str(cache_path),
            "cache_sha256": _sha(cache_path), "cache_bytes": cache_path.stat().st_size,
            "preflight_sha256": _sha(prepared_path), "train_rows": 32, "val_rows": 4,
            "new_features_extracted": 24, "reused_features_and_targets": 12,
            "reused_rows_bitwise_equal": True, "elapsed_seconds": time.monotonic() - started,
            "observation_target_separation": True, "trained_frontend": False,
            "binding": prepared["binding"], "initialization": initialization, "spec": prepared["spec"]}
        _save(cache_dir / "cache_report.json", cache_report)
        print(json.dumps({key: cache_report[key] for key in
            ("status", "cache_path", "train_rows", "val_rows", "new_features_extracted", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
