"""Fail-fast health gate for a trained typed-FSQ geometry tokenizer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate typed-FSQ checkpoint health before caching CAD-VLA tokens.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--min-active-ratio", type=float, default=0.005)
    parser.add_argument("--min-perplexity", type=float, default=1.5)
    parser.add_argument("--max-code-share", type=float, default=0.95)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint.resolve(), map_location="cpu")
    state = payload.get("typed_fsq_geometry_tokenizer_state_dict", payload.get("model"))
    if not isinstance(state, dict) or not state:
        raise SystemExit("FSQ checkpoint has no tokenizer state_dict")
    nonfinite = [
        name for name, value in state.items()
        if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value.float()).all().item())
    ]
    if nonfinite:
        raise SystemExit(f"FSQ checkpoint contains non-finite tensors: {nonfinite[:10]}")
    metrics = payload.get("validation_metrics") or {}
    required = {
        "active_ratio": metrics.get("val/fsq_position_active_ratio_mean"),
        "perplexity": metrics.get("val/fsq_position_perplexity_mean"),
        "max_code_share": metrics.get("val/fsq_position_max_code_share_max"),
    }
    if any(value is None or not math.isfinite(float(value)) for value in required.values()):
        raise SystemExit(
            "FSQ checkpoint is missing health metrics. Retrain with the updated tokenizer trainer before caching tokens."
        )
    failures = []
    if float(required["active_ratio"]) < args.min_active_ratio:
        failures.append(f"active_ratio={required['active_ratio']} < {args.min_active_ratio}")
    if float(required["perplexity"]) < args.min_perplexity:
        failures.append(f"perplexity={required['perplexity']} < {args.min_perplexity}")
    if float(required["max_code_share"]) > args.max_code_share:
        failures.append(f"max_code_share={required['max_code_share']} > {args.max_code_share}")
    report = {
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "phase": payload.get("phase"),
        "step": payload.get("step"),
        **required,
        "healthy": not failures,
        "failures": failures,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        raise SystemExit("FSQ health gate failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
