"""Health gate for the shared joint typed-FSQ v7 checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cad_foundation.models.joint_typed_fsq import JOINT_FSQ_VERSION, JointTypedFSQTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate joint typed-FSQ v7 checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-normalized-mae", type=float, default=0.08)
    parser.add_argument("--max-source-group-mae", type=float, default=0.15)
    parser.add_argument("--max-code-share", type=float, default=0.98)
    parser.add_argument("--min-digit-entropy", type=float, default=0.05)
    parser.add_argument("--require-source", action="append", default=[])
    args = parser.parse_args()
    try:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(args.checkpoint, map_location="cpu")
    model = JointTypedFSQTokenizer.from_checkpoint_payload(payload)
    nonfinite = [name for name, value in model.state_dict().items() if not torch.isfinite(value).all()]
    health = dict(payload.get("health_metrics") or {})
    failures: list[str] = []
    if str(payload.get("schema")) != JOINT_FSQ_VERSION:
        failures.append(f"schema={payload.get('schema')!r}")
    if nonfinite:
        failures.append(f"nonfinite tensors={nonfinite[:10]}")
    if float(health.get("decoded/mae", float("inf"))) > args.max_normalized_mae:
        failures.append(f"decoded/mae={health.get('decoded/mae')}")
    source_group_mae = {
        key: float(value)
        for key, value in health.items()
        if key.startswith("decoded/") and key.endswith("/mae") and key != "decoded/mae"
    }
    excessive = {
        key: value for key, value in source_group_mae.items() if value > args.max_source_group_mae
    }
    if excessive:
        failures.append(f"source/group MAE over limit={dict(list(sorted(excessive.items()))[:20])}")
    observed_sources = {
        key.split("/", 2)[1]
        for key in source_group_mae
        if len(key.split("/", 2)) == 3
    }
    missing_sources = sorted(set(args.require_source) - observed_sources)
    if missing_sources:
        failures.append(f"missing validation sources={missing_sources}")
    if float(health.get("usage/max_code_share", 1.0)) > args.max_code_share:
        failures.append(f"usage/max_code_share={health.get('usage/max_code_share')}")
    if float(health.get("usage/min_digit_entropy", 0.0)) < args.min_digit_entropy:
        failures.append(f"usage/min_digit_entropy={health.get('usage/min_digit_entropy')}")
    if int(health.get("usage/eligible_groups", 0)) < 1:
        failures.append("usage/eligible_groups=0")
    report = {
        "ready": not failures,
        "schema": payload.get("schema"),
        "global_step": payload.get("global_step"),
        "groups": len(model.group_names),
        "codebook_size": model.codebook_size,
        "health": health,
        "observed_sources": sorted(observed_sources),
        "failures": failures,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if failures:
        raise SystemExit("Joint FSQ health gate failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
