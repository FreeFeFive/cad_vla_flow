"""Fail closed unless Q64 and Q128 use the same experimental controls."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q128-config", type=Path, required=True)
    parser.add_argument("--q64-config", type=Path, required=True)
    return parser.parse_args()


def normalized_config(value: dict[str, Any], *, bins: int) -> dict[str, Any]:
    result = copy.deepcopy(value)
    actual_bins = int(
        result["model"]["profile_flow"]["geometry_fsq"]["bin_count"]
    )
    if actual_bins != bins:
        raise ValueError(f"expected Profile Geometry FSQ Q{bins}, got Q{actual_bins}")
    if int(result["model"]["ordered_magnitude_fsq"]["bin_count"]) != 128:
        raise ValueError("Distance FSQ must remain Q128")
    result["model"]["profile_flow"]["geometry_fsq"]["bin_count"] = 128
    result.pop("project", None)
    result["paths"]["run_dir"] = "<CONTROLLED_RUN_DIR>"
    result["training"].pop("profile_fsq_quantizer_migration", None)
    return result


def digest(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    args = parse_args()
    q128 = json.loads(args.q128_config.resolve().read_text(encoding="utf-8"))
    q64 = json.loads(args.q64_config.resolve().read_text(encoding="utf-8"))
    normalized_q128 = normalized_config(q128, bins=128)
    normalized_q64 = normalized_config(q64, bins=64)
    if normalized_q128 != normalized_q64:
        raise ValueError(
            "Q64 differs from Q128 outside the allowed Profile bin count, "
            "run directory, project metadata, and migration contract"
        )
    print(
        json.dumps(
            {
                "status": "PASS",
                "schema": "cad_vla_flow.profile_fsq_q64_ablation_preflight.v1",
                "q128_config": args.q128_config.resolve().as_posix(),
                "q64_config": args.q64_config.resolve().as_posix(),
                "normalized_config_sha256": digest(normalized_q64),
                "profile_geometry_fsq": {"q128_bins": 128, "q64_bins": 64},
                "distance_fsq_bins": 128,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
