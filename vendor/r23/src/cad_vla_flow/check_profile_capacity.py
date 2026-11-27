"""Validate the lossless Profile target/model capacity contract before training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from cad_vla_flow.curve_contract import (
    configured_curve_replacement,
    configured_profile_curve_types,
    enforce_replacement_quality,
)


SCHEMA_KEYS = (
    "max_profiles",
    "max_loops",
    "max_curves",
    "max_control_points",
    "max_knots",
)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def validate_configured_capacity(config: Mapping[str, Any]) -> tuple[dict[str, int], int]:
    data_capacity = _mapping(
        _mapping(config.get("data"), "config.data").get("profile_capacity"),
        "config.data.profile_capacity",
    )
    model_profile = _mapping(
        _mapping(config.get("model"), "config.model").get("profile_flow"),
        "config.model.profile_flow",
    )
    if not bool(model_profile.get("enabled", False)):
        raise ValueError("formal profile smoke requires model.profile_flow.enabled=true")
    model_capacity = _mapping(
        model_profile.get("capacity"), "config.model.profile_flow.capacity"
    )

    configured: dict[str, int] = {}
    for key in SCHEMA_KEYS:
        if key not in data_capacity or key not in model_capacity:
            raise KeyError(f"profile capacity is missing {key!r}")
        data_value = int(data_capacity[key])
        model_value = int(model_capacity[key])
        if data_value != model_value:
            raise ValueError(
                f"data/model profile capacity mismatch for {key}: "
                f"data={data_value}, model={model_value}"
            )
        configured[key] = data_value
    configured_degree = int(model_capacity.get("max_nurbs_degree", 0))
    if configured_degree <= 0:
        raise ValueError("model Profile Flow max_nurbs_degree must be positive")
    return configured, configured_degree


def validate_capacity_contract(
    summary: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    required = _mapping(summary.get("required_capacity"), "required_capacity")
    configured, configured_degree = validate_configured_capacity(config)
    for key, configured_value in configured.items():
        needed = int(required[key.removeprefix("max_")])
        if needed > configured_value:
            raise ValueError(
                f"lossless Profile target exceeds {key}: required={needed}, "
                f"configured={configured_value}; increase capacity, never truncate the target"
            )
    required_degree = int(required.get("nurbs_degree", 0))
    if required_degree > configured_degree:
        raise ValueError(
            "lossless Profile target exceeds max_nurbs_degree: "
            f"required={required_degree}, configured={configured_degree}"
        )
    configured_curves = configured_profile_curve_types(config)
    summary_curves_raw = summary.get("allowed_profile_curve_types")
    if not isinstance(summary_curves_raw, list) or not summary_curves_raw:
        raise ValueError("profile target summary is missing allowed_profile_curve_types")
    summary_curves = frozenset(str(value) for value in summary_curves_raw)
    if summary_curves != configured_curves:
        raise ValueError(
            "profile target/model curve contracts differ: "
            f"target={sorted(summary_curves)}, model={sorted(configured_curves)}"
        )
    observed_raw = summary.get("observed_curve_types")
    if not isinstance(observed_raw, Mapping) or not observed_raw:
        raise ValueError("profile target summary is missing observed_curve_types")
    observed_curves = frozenset(str(value) for value in observed_raw)
    rejected_curves = observed_curves - configured_curves
    if rejected_curves:
        raise ValueError(
            "profile target contains disallowed curve types: "
            f"{sorted(rejected_curves)} after configured preprocessing"
        )
    configured_replacement = configured_curve_replacement(config)
    summary_replacement_raw = summary.get("profile_curve_replacement")
    if not isinstance(summary_replacement_raw, Mapping):
        raise ValueError("profile target summary is missing profile_curve_replacement")
    for key, expected in configured_replacement.to_dict().items():
        if summary_replacement_raw.get(key) != expected:
            raise ValueError(
                "profile target/config replacement contracts differ for "
                f"{key}: target={summary_replacement_raw.get(key)!r}, config={expected!r}"
            )
    original_curves_raw = summary.get("original_curve_types")
    if not isinstance(original_curves_raw, Mapping) or not original_curves_raw:
        raise ValueError("profile target summary is missing original_curve_types")
    original_nurbs = int(original_curves_raw.get("NurbsCurve3D", 0))
    replacement_count = int(summary_replacement_raw.get("replacement_count", 0))
    curve_drop_count = int(summary_replacement_raw.get("curve_drop_count", 0))
    sample_drop_count = int(summary.get("sample_drop_count", 0))
    if configured_replacement.enabled and replacement_count != original_nurbs:
        raise ValueError(
            "not every source NURBS was replaced: "
            f"source={original_nurbs}, replacements={replacement_count}"
        )
    if curve_drop_count or sample_drop_count:
        raise ValueError(
            "formal Profile target preparation dropped data: "
            f"curves={curve_drop_count}, samples={sample_drop_count}"
        )
    if replacement_count and not bool(summary.get("surrogate_supervision_required")):
        raise ValueError(
            "NURBS replacement must require surrogate next-state supervision"
        )
    quality_issues = enforce_replacement_quality(
        summary_replacement_raw,
        configured_replacement,
        context="profile target summary",
    )
    reported_quality_issues = tuple(
        str(value) for value in summary_replacement_raw.get("quality_issues", [])
    )
    if tuple(sorted(reported_quality_issues)) != tuple(sorted(quality_issues)):
        raise ValueError(
            "profile target summary replacement quality audit is inconsistent: "
            f"reported={reported_quality_issues}, computed={quality_issues}"
        )
    return {
        "status": "PASS",
        "required_capacity": dict(required),
        "configured_capacity": configured,
        "configured_max_nurbs_degree": configured_degree,
        "allowed_profile_curve_types": sorted(configured_curves),
        "observed_profile_curve_types": dict(observed_raw),
        "original_profile_curve_types": dict(original_curves_raw),
        "profile_curve_replacement": dict(summary_replacement_raw),
        "nurbs_replacement_count": replacement_count,
        "surrogate_supervision_required": bool(
            summary.get("surrogate_supervision_required")
        ),
        "replacement_quality_issues": list(quality_issues),
        "unbounded_replacement_error_explicitly_allowed": bool(
            quality_issues
            and configured_replacement.allow_unbounded_replacement_error
        ),
        "inference_curve_replacement_allowed": False,
        "truncation_allowed": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = validate_capacity_contract(
        _mapping(summary, "summary"), _mapping(config, "config")
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
