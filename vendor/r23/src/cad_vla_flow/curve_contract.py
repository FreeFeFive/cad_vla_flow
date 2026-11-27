"""Single source of truth for the executable Profile curve contract."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any


ALL_PROFILE_CURVE_TYPES = frozenset(
    {"Line3D", "Circle3D", "Arc3D", "NurbsCurve3D"}
)
CURRENT_SERVER_CURVE_TYPES = frozenset({"Line3D", "Circle3D", "Arc3D"})
NURBS_REPLACEMENT_POLICIES = frozenset({"reject", "adaptive_polyline"})


@dataclass(frozen=True)
class ProfileCurveReplacementConfig:
    """Dataset-side curve conversion contract, separate from CAD execution.

    The renderer and the learned Profile Flow remain limited to the explicit
    ``allowed_curve_types``.  ``adaptive_polyline`` is an audited target-data
    transformation performed before tensorisation; it is never an inference-
    time primitive fallback.
    """

    policy: str = "reject"
    chord_tolerance_mm: float = 0.1
    max_segments_per_nurbs: int = 32
    max_subdivision_depth: int = 32
    closure_tolerance_mm: float = 1.0e-7
    regenerate_surrogate_next_state: bool = False
    allow_sample_drop: bool = False
    allow_unbounded_replacement_error: bool = False

    def validate(self) -> None:
        if self.policy not in NURBS_REPLACEMENT_POLICIES:
            raise ValueError(
                "data.profile_curve_replacement.policy must be one of "
                f"{sorted(NURBS_REPLACEMENT_POLICIES)}, got {self.policy!r}"
            )
        for name, value in (
            ("chord_tolerance_mm", self.chord_tolerance_mm),
            ("closure_tolerance_mm", self.closure_tolerance_mm),
        ):
            numeric = float(value)
            if not math.isfinite(numeric) or numeric <= 0.0:
                raise ValueError(
                    f"data.profile_curve_replacement.{name} must be finite and positive"
                )
        if int(self.max_segments_per_nurbs) < 1:
            raise ValueError(
                "data.profile_curve_replacement.max_segments_per_nurbs must be positive"
            )
        if int(self.max_subdivision_depth) < 1:
            raise ValueError(
                "data.profile_curve_replacement.max_subdivision_depth must be positive"
            )
        if not isinstance(self.regenerate_surrogate_next_state, bool):
            raise TypeError("regenerate_surrogate_next_state must be boolean")
        if not isinstance(self.allow_sample_drop, bool):
            raise TypeError("allow_sample_drop must be boolean")
        if not isinstance(self.allow_unbounded_replacement_error, bool):
            raise TypeError("allow_unbounded_replacement_error must be boolean")
        if self.policy == "adaptive_polyline":
            if "Line3D" not in CURRENT_SERVER_CURVE_TYPES:
                raise ValueError("adaptive_polyline requires executable Line3D support")
            if not self.regenerate_surrogate_next_state:
                raise ValueError(
                    "adaptive_polyline requires regenerate_surrogate_next_state=true so "
                    "State Flow and Point Delta supervise the geometry actually executed"
                )
            if self.allow_sample_drop:
                raise ValueError(
                    "formal adaptive_polyline training requires allow_sample_drop=false"
                )

    @property
    def enabled(self) -> bool:
        return self.policy == "adaptive_polyline"

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def normalize_profile_curve_types(
    values: Iterable[object] | None,
) -> frozenset[str]:
    """Validate a non-empty executable subset without inventing conversions."""

    if values is None:
        return ALL_PROFILE_CURVE_TYPES
    normalized = frozenset(str(value) for value in values)
    if not normalized:
        raise ValueError("allowed_profile_curve_types cannot be empty")
    unknown = normalized - ALL_PROFILE_CURVE_TYPES
    if unknown:
        raise ValueError(f"unknown Profile curve types: {sorted(unknown)}")
    return normalized


def configured_profile_curve_types(config: Mapping[str, Any]) -> frozenset[str]:
    model = config.get("model") or {}
    profile = model.get("profile_flow") or {}
    if not isinstance(profile, Mapping):
        raise TypeError("model.profile_flow must be a mapping")
    return normalize_profile_curve_types(
        profile.get("allowed_curve_types", CURRENT_SERVER_CURVE_TYPES)
    )


def configured_curve_replacement(
    config: Mapping[str, Any],
) -> ProfileCurveReplacementConfig:
    """Read and strictly validate the target-data NURBS policy."""

    data = config.get("data") or {}
    if not isinstance(data, Mapping):
        raise TypeError("config.data must be a mapping")
    raw = data.get("profile_curve_replacement") or {}
    if not isinstance(raw, Mapping):
        raise TypeError("data.profile_curve_replacement must be a mapping")
    allowed_keys = {
        "policy",
        "chord_tolerance_mm",
        "max_segments_per_nurbs",
        "max_subdivision_depth",
        "closure_tolerance_mm",
        "regenerate_surrogate_next_state",
        "allow_sample_drop",
        "allow_unbounded_replacement_error",
    }
    unknown = set(raw) - allowed_keys
    if unknown:
        raise ValueError(
            "data.profile_curve_replacement has unknown fields: "
            f"{sorted(unknown)}"
        )

    def boolean(name: str, default: bool) -> bool:
        value = raw.get(name, default)
        if not isinstance(value, bool):
            raise TypeError(f"data.profile_curve_replacement.{name} must be boolean")
        return value

    value = ProfileCurveReplacementConfig(
        policy=str(raw.get("policy", "reject")),
        chord_tolerance_mm=float(raw.get("chord_tolerance_mm", 0.1)),
        max_segments_per_nurbs=int(raw.get("max_segments_per_nurbs", 32)),
        max_subdivision_depth=int(raw.get("max_subdivision_depth", 32)),
        closure_tolerance_mm=float(raw.get("closure_tolerance_mm", 1.0e-7)),
        regenerate_surrogate_next_state=boolean(
            "regenerate_surrogate_next_state", False
        ),
        allow_sample_drop=boolean("allow_sample_drop", False),
        allow_unbounded_replacement_error=boolean(
            "allow_unbounded_replacement_error", False
        ),
    )
    value.validate()
    return value


def replacement_quality_issues(
    report: Mapping[str, Any],
    config: ProfileCurveReplacementConfig,
) -> tuple[str, ...]:
    """Return every explicitly relaxed NURBS approximation condition.

    The adaptive estimator is sampled and therefore never advertised as a
    certified mathematical bound.  This gate instead distinguishes targets
    that met the requested sampled tolerance from control-polygon fallbacks or
    segment-budget-limited approximations whose error is unavailable/larger.
    """

    config.validate()

    def strict_count(name: str) -> int:
        value = report.get(name, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"replacement report {name} must be a non-negative integer")
        return value

    replacement_count = strict_count("replacement_count")
    fallback_count = strict_count("fallback_count")
    budget_relaxed_count = strict_count("budget_relaxed_count")
    complete = report.get("error_estimate_complete")
    if not isinstance(complete, bool):
        raise ValueError("replacement report error_estimate_complete must be boolean")
    maximum = report.get("maximum_available_estimated_error")
    if maximum is not None:
        maximum = float(maximum)
        if not math.isfinite(maximum) or maximum < 0.0:
            raise ValueError(
                "replacement report maximum_available_estimated_error must be "
                "finite and non-negative"
            )

    issues: list[str] = []
    if replacement_count:
        if report.get("error_bound_certified") is not True:
            issues.append("uncertified_adaptive_error")
        if fallback_count:
            issues.append("control_polygon_fallback")
        if not complete:
            issues.append("incomplete_error_estimate")
        if budget_relaxed_count:
            issues.append("segment_budget_relaxed")
        tolerance_epsilon = max(1.0e-12, config.chord_tolerance_mm * 1.0e-9)
        if maximum is not None and maximum > config.chord_tolerance_mm + tolerance_epsilon:
            issues.append("estimated_error_exceeds_tolerance")
    return tuple(issues)


def enforce_replacement_quality(
    report: Mapping[str, Any],
    config: ProfileCurveReplacementConfig,
    *,
    context: str,
) -> tuple[str, ...]:
    """Require an explicit opt-in before coarse/unbounded target replacement."""

    issues = replacement_quality_issues(report, config)
    if issues and not config.allow_unbounded_replacement_error:
        raise ValueError(
            f"{context}: NURBS replacement did not meet the bounded sampled-error "
            f"contract ({', '.join(issues)}); either increase curve capacity or set "
            "allow_unbounded_replacement_error=true explicitly"
        )
    return issues


def rejected_profile_curve_types(
    curve_types: Iterable[object],
    allowed: Iterable[object],
) -> frozenset[str]:
    return frozenset(str(value) for value in curve_types) - normalize_profile_curve_types(
        allowed
    )


__all__ = [
    "ALL_PROFILE_CURVE_TYPES",
    "CURRENT_SERVER_CURVE_TYPES",
    "NURBS_REPLACEMENT_POLICIES",
    "ProfileCurveReplacementConfig",
    "configured_curve_replacement",
    "configured_profile_curve_types",
    "enforce_replacement_quality",
    "normalize_profile_curve_types",
    "replacement_quality_issues",
    "rejected_profile_curve_types",
]
