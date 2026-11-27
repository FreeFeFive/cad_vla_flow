#!/usr/bin/env python3
"""Audit real-data GT adapter roundtrips, distinct from prediction accuracy."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from external_baselines.dataset import file_sha256
from external_baselines.execution import DEFAULT_FREECAD, NativeCADExecutor
from external_baselines.native_codec import decode_sequence, encode_schema
from external_baselines.runtime import validate_dataset


def signature(row):
    profiles = row["gt_schema"]["profiles"]
    kinds = tuple(sorted({curve["type"] for profile in profiles for loop in profile["loops"] for curve in loop["curves"]}))
    return (kinds, int(row["targets"]["operation"]), int(row["targets"]["direction"]),
            len(profiles), max(len(p["loops"]) for p in profiles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=12)
    parser.add_argument("--freecad-cmd", default=DEFAULT_FREECAD)
    args = parser.parse_args()
    data = validate_dataset(torch.load(args.dataset, map_location="cpu", weights_only=False))
    if args.rows < 1:
        parser.error("rows must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    selected, seen = [], set()
    # Deterministic diversity selection based on GT only for this adapter audit.
    # It is never used to select examples for the model benchmark.
    for row in data["train"]:
        key = signature(row)
        if key not in seen:
            selected.append(row)
            seen.add(key)
        if len(selected) >= args.rows:
            break
    if len(selected) < args.rows:
        chosen = {r["metadata"]["sample_id"] for r in selected}
        selected.extend(r for r in data["train"] if r["metadata"]["sample_id"] not in chosen)
        selected = selected[:args.rows]
    executor = NativeCADExecutor(args.output_dir / "execution", freecad_cmd=args.freecad_cmd)
    results = []
    for index, row in enumerate(selected):
        center, scale = row["normalization_center"].numpy(), float(row["normalization_scale"])
        for mode in ("direct", "float", "quantized"):
            try:
                if mode == "direct":
                    # Original multi-profile edit compiles jointly, while the
                    # native format executes sequential EXT. Audit the delta.
                    actions = [{"schema": row["gt_schema"],
                        "operation": data["spec"]["operations"][int(row["targets"]["operation"])],
                        "extent": data["spec"]["extent_types"][int(row["targets"]["extent"])],
                        "distance_mm": float(row["targets"]["distance_mm"])}]
                else:
                    if mode == "float":
                        # Training float32 coordinates are sufficient for an
                        # MLP but can move a touching CAD face by 1e-6 mm. Audit
                        # the actual float64 codec without that storage loss.
                        native = encode_schema(row["gt_schema"],
                            operation=data["spec"]["operations"][int(row["targets"]["operation"])],
                            extent=data["spec"]["extent_types"][int(row["targets"]["extent"])],
                            distance_mm=float(row["targets"]["distance_mm"]), center=center, scale=scale,
                            max_length=data["spec"]["max_length"], quantize=False)
                        commands, parameters = native.commands, native.parameters
                    else:
                        commands, parameters = row["commands"].numpy(), row["parameters"].numpy()
                    actions = decode_sequence(commands, parameters, center=center,
                                              scale=scale, quantized=mode == "quantized")
                result = executor.execute(actions, row["metadata"]["current_step"], f"row_{index:03d}_{mode}",
                                          target_step=row["metadata"]["target_step"])
            except (ValueError, KeyError, RuntimeError, OSError) as error:
                result = {"executed": False, "solid_valid": False, "error": f"{type(error).__name__}:{error}"}
            record = {"index": index, "sample_id": row["metadata"]["sample_id"],
                      "canonical_row": row["metadata"]["canonical_template_row"],
                      "signature": signature(row), "mode": mode, **result}
            results.append(record)
            print(json.dumps({"event": "real_gt_roundtrip", "index": index, "mode": mode,
                              "executed": result["executed"], "solid_valid": result["solid_valid"],
                              "error": result.get("error")}), flush=True)
            (args.output_dir / "records.json").write_text(json.dumps(results, indent=2) + "\n")
    counts = {mode: {"total": sum(r["mode"] == mode for r in results),
                     "executed_valid": sum(r["mode"] == mode and r["executed"] and r["solid_valid"] for r in results)}
              for mode in ("direct", "float", "quantized")}
    summary = {"schema": "external_baselines.real_data_gt_roundtrip_audit.v1", "status": "COMPLETE",
        "meaning": "diverse GT representation diagnostic, not model accuracy or full dataset coverage",
        "dataset": str(args.dataset.resolve()), "dataset_sha256": file_sha256(args.dataset),
        "float_precision": "fresh_float64_encode_decode_without_training_tensor_float32_storage",
        "strict_target_success_assessed": False,
        "selected_rows": len(selected), "selection": "first distinct geometry/operation/direction/multiprofile signatures",
        "counts": counts, "records": results}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"summary": str(args.output_dir / "summary.json"), "counts": counts}))


if __name__ == "__main__":
    main()
