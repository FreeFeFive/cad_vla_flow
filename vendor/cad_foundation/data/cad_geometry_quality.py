"""Numerical data-quality checks shared by CAD replay, manifests, and datasets.

The checks in this module reject invalid geometry instead of repairing it.  In
particular, OpenCascade can expose very large finite values (commonly around
1e100) for an open or otherwise unusable bounding box.  Such values are valid
Python ``float`` objects but overflow when the model input is converted to
float32.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable


FLOAT32_MAX = 3.4028234663852886e38
DEFAULT_MAX_ABS_COORDINATE = 1.0e12
DEFAULT_MAX_ENTITY_FEATURE_ABS = 1.0e12
DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO = 1.0e6
DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO = 1.0e9


@dataclass(frozen=True)
class DataQualityIssue:
    """One precise reason why a trace or training row is unsafe."""

    code: str
    location: str
    message: str
    value: Any | None = None
    limit: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "location": self.location,
            "message": self.message,
        }
        if self.value is not None:
            payload["value"] = self.value
        if self.limit is not None:
            payload["limit"] = self.limit
        return payload


class DataQualityError(ValueError):
    """Raised while creating data when geometry cannot be represented safely."""

    def __init__(self, issue: DataQualityIssue) -> None:
        self.issue = issue
        super().__init__(
            f"{issue.code} at {issue.location}: {issue.message}"
            + (f" value={issue.value!r}" if issue.value is not None else "")
            + (f" limit={issue.limit!r}" if issue.limit is not None else "")
        )


def inspect_number(
    value: Any,
    *,
    location: str,
    absolute_limit: float | None = None,
    require_float32: bool = True,
) -> DataQualityIssue | None:
    """Return an issue when ``value`` is not a safe finite model input."""

    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return DataQualityIssue(
            "not_numeric",
            location,
            "expected a numeric value",
            value=repr(value),
        )
    if not math.isfinite(numeric):
        return DataQualityIssue(
            "nonfinite",
            location,
            "NaN and Inf are not valid training data",
            value=repr(numeric),
        )
    if require_float32 and abs(numeric) > FLOAT32_MAX:
        return DataQualityIssue(
            "float32_overflow",
            location,
            "value is finite in float64 but overflows float32",
            value=numeric,
            limit=FLOAT32_MAX,
        )
    if absolute_limit is not None and abs(numeric) > float(absolute_limit):
        return DataQualityIssue(
            "absolute_limit",
            location,
            "value exceeds the configured CAD data-quality limit",
            value=numeric,
            limit=float(absolute_limit),
        )
    return None


def require_number(
    value: Any,
    *,
    location: str,
    absolute_limit: float | None = None,
    require_float32: bool = True,
) -> float:
    issue = inspect_number(
        value,
        location=location,
        absolute_limit=absolute_limit,
        require_float32=require_float32,
    )
    if issue is not None:
        raise DataQualityError(issue)
    return float(value)


def _numeric_list(
    value: Any,
    *,
    location: str,
    absolute_limit: float | None,
    expected_length: int | None = None,
) -> tuple[list[float] | None, DataQualityIssue | None]:
    if not isinstance(value, (list, tuple)):
        return None, DataQualityIssue(
            "invalid_vector",
            location,
            "expected a numeric list",
            value=repr(value),
        )
    if expected_length is not None and len(value) != expected_length:
        return None, DataQualityIssue(
            "invalid_vector_length",
            location,
            f"expected {expected_length} values",
            value=len(value),
        )
    values: list[float] = []
    for index, item in enumerate(value):
        issue = inspect_number(
            item,
            location=f"{location}[{index}]",
            absolute_limit=absolute_limit,
        )
        if issue is not None:
            return None, issue
        values.append(float(item))
    return values, None


def goal_scale_from_asset(asset: dict[str, Any] | None) -> tuple[float, DataQualityIssue | None]:
    summary = (asset or {}).get("summary") or {}
    sizes = summary.get("bbox_size")
    if sizes is None:
        return 1.0, None
    parsed, issue = _numeric_list(
        sizes,
        location="goal.summary.bbox_size",
        absolute_limit=DEFAULT_MAX_ABS_COORDINATE,
        expected_length=3,
    )
    if issue is not None:
        return 1.0, issue
    assert parsed is not None
    if any(value < 0.0 for value in parsed):
        return 1.0, DataQualityIssue(
            "negative_bbox_size",
            "goal.summary.bbox_size",
            "bounding-box sizes must be non-negative",
            value=parsed,
        )
    return max(max(parsed, default=1.0), 1.0e-3), None


def inspect_asset_summary(
    asset: dict[str, Any] | None,
    *,
    location: str,
    goal_scale: float | None,
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
    max_spatial_to_goal_ratio: float = DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    max_volume_to_goal_cube_ratio: float = DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
) -> DataQualityIssue | None:
    summary = (asset or {}).get("summary") or {}
    if not summary:
        return None

    vectors: dict[str, list[float]] = {}
    for name in ("bbox_min", "bbox_max", "bbox_size"):
        if name not in summary:
            continue
        values, issue = _numeric_list(
            summary[name],
            location=f"{location}.summary.{name}",
            absolute_limit=max_abs_coordinate,
            expected_length=3,
        )
        if issue is not None:
            return DataQualityIssue(
                f"asset_{issue.code}", issue.location, issue.message, issue.value, issue.limit
            )
        assert values is not None
        vectors[name] = values

    sizes = vectors.get("bbox_size")
    if sizes is not None:
        if any(value < 0.0 for value in sizes):
            return DataQualityIssue(
                "asset_negative_bbox_size",
                f"{location}.summary.bbox_size",
                "bounding-box sizes must be non-negative",
                value=sizes,
            )
        if goal_scale is not None:
            relative_limit = max(float(goal_scale), 1.0e-3) * float(max_spatial_to_goal_ratio)
            if max(sizes, default=0.0) > relative_limit:
                return DataQualityIssue(
                    "asset_spatial_scale_outlier",
                    f"{location}.summary.bbox_size",
                    "state bounding box is implausibly large relative to the goal",
                    value=max(sizes),
                    limit=relative_limit,
                )

    low = vectors.get("bbox_min")
    high = vectors.get("bbox_max")
    if low is not None and high is not None:
        for axis, (minimum, maximum) in enumerate(zip(low, high)):
            if minimum > maximum:
                return DataQualityIssue(
                    "asset_inverted_bbox",
                    f"{location}.summary.bbox[{axis}]",
                    "bounding-box minimum is greater than maximum",
                    value=[minimum, maximum],
                )

    if "volume" in summary:
        volume_issue = inspect_number(
            summary["volume"],
            location=f"{location}.summary.volume",
            absolute_limit=None,
            require_float32=False,
        )
        if volume_issue is not None:
            return DataQualityIssue(
                f"asset_{volume_issue.code}",
                volume_issue.location,
                volume_issue.message,
                volume_issue.value,
                volume_issue.limit,
            )
        volume = float(summary["volume"])
        if volume < 0.0:
            return DataQualityIssue(
                "asset_negative_volume",
                f"{location}.summary.volume",
                "solid volume must be non-negative",
                value=volume,
            )
        if goal_scale is not None:
            volume_limit = max(float(goal_scale), 1.0e-3) ** 3 * float(max_volume_to_goal_cube_ratio)
            if volume > volume_limit:
                return DataQualityIssue(
                    "asset_volume_scale_outlier",
                    f"{location}.summary.volume",
                    "state volume is implausibly large relative to the goal",
                    value=volume,
                    limit=volume_limit,
                )
    return None


def inspect_entity_table(
    entities: Iterable[dict[str, Any]],
    *,
    goal_scale: float,
    max_entity_feature_abs: float = DEFAULT_MAX_ENTITY_FEATURE_ABS,
    max_spatial_to_goal_ratio: float = DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    location: str = "entities",
) -> DataQualityIssue | None:
    for entity_index, entity in enumerate(entities):
        features = entity.get("numeric_features")
        if features is None or features == []:
            continue
        if not isinstance(features, (list, tuple)):
            return DataQualityIssue(
                "entity_invalid_feature_vector",
                f"{location}[{entity_index}].numeric_features",
                "entity features must be a numeric list",
                value=repr(features),
            )
        parsed: list[float] = []
        for feature_index, value in enumerate(features):
            issue = inspect_number(
                value,
                location=f"{location}[{entity_index}].numeric_features[{feature_index}]",
                absolute_limit=max_entity_feature_abs,
            )
            if issue is not None:
                return DataQualityIssue(
                    f"entity_feature_{issue.code}",
                    issue.location,
                    issue.message,
                    issue.value,
                    issue.limit,
                )
            parsed.append(float(value))

        source = str(entity.get("source", "")).lower()
        if source == "zero_to_cad_history" and len(parsed) >= 7:
            relative_limit = max(float(goal_scale), 1.0e-3) * float(max_spatial_to_goal_ratio)
            spatial_max = max(abs(value) for value in parsed[1:7])
            if spatial_max > relative_limit:
                return DataQualityIssue(
                    "entity_spatial_scale_outlier",
                    f"{location}[{entity_index}].numeric_features[1:7]",
                    "Zero-to-CAD entity bounds are implausibly large relative to the goal",
                    value=spatial_max,
                    limit=relative_limit,
                )
    return None


def inspect_nested_numerics(
    value: Any,
    *,
    location: str,
    absolute_limit: float = DEFAULT_MAX_ENTITY_FEATURE_ABS,
    depth: int = 0,
) -> DataQualityIssue | None:
    if depth > 24:
        return DataQualityIssue(
            "nested_value_too_deep",
            location,
            "nested numeric payload exceeds the supported depth",
            value=depth,
        )
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return None
    if isinstance(value, (int, float)):
        issue = inspect_number(value, location=location, absolute_limit=absolute_limit)
        if issue is None:
            return None
        return DataQualityIssue(
            f"numeric_payload_{issue.code}",
            issue.location,
            issue.message,
            issue.value,
            issue.limit,
        )
    if isinstance(value, dict):
        for key, child in value.items():
            issue = inspect_nested_numerics(
                child,
                location=f"{location}.{key}",
                absolute_limit=absolute_limit,
                depth=depth + 1,
            )
            if issue is not None:
                return issue
        return None
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            issue = inspect_nested_numerics(
                child,
                location=f"{location}[{index}]",
                absolute_limit=absolute_limit,
                depth=depth + 1,
            )
            if issue is not None:
                return issue
    return None


def inspect_cad_vla_row(
    row: dict[str, Any],
    *,
    max_entity_feature_abs: float = DEFAULT_MAX_ENTITY_FEATURE_ABS,
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
    max_spatial_to_goal_ratio: float = DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    max_volume_to_goal_cube_ratio: float = DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
) -> DataQualityIssue | None:
    goal = row.get("goal") or {}
    goal_scale, issue = goal_scale_from_asset(goal)
    if issue is not None:
        return issue
    for name in ("goal", "current", "next"):
        issue = inspect_asset_summary(
            row.get(name),
            location=name,
            goal_scale=goal_scale,
            max_abs_coordinate=max_abs_coordinate,
            max_spatial_to_goal_ratio=max_spatial_to_goal_ratio,
            max_volume_to_goal_cube_ratio=max_volume_to_goal_cube_ratio,
        )
        if issue is not None:
            return issue
    issue = inspect_entity_table(
        row.get("entities") or [],
        goal_scale=goal_scale,
        max_entity_feature_abs=max_entity_feature_abs,
        max_spatial_to_goal_ratio=max_spatial_to_goal_ratio,
    )
    if issue is not None:
        return issue
    for token_index, token in enumerate(row.get("target_sequence") or []):
        if str(token.get("kind", "")).lower() != "geometry":
            continue
        raw = token.get("raw")
        if raw is None:
            continue
        issue = inspect_nested_numerics(
            raw,
            location=f"target_sequence[{token_index}].raw",
            absolute_limit=max_entity_feature_abs,
        )
        if issue is not None:
            return issue
    for name in ("refinement_target", "effect_target", "executor_supervision"):
        if row.get(name) is None:
            continue
        issue = inspect_nested_numerics(
            row[name],
            location=name,
            absolute_limit=max_entity_feature_abs,
        )
        if issue is not None:
            return issue
    return None


def inspect_zero_to_cad_event(
    event: dict[str, Any],
    *,
    goal: dict[str, Any],
    max_entity_feature_abs: float = DEFAULT_MAX_ENTITY_FEATURE_ABS,
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
    max_spatial_to_goal_ratio: float = DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO,
    max_volume_to_goal_cube_ratio: float = DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
) -> DataQualityIssue | None:
    row = {
        "goal": goal,
        "current": event.get("current") or {},
        "next": event.get("next") or {},
        "entities": event.get("entities") or [],
        "target_sequence": [],
    }
    issue = inspect_cad_vla_row(
        row,
        max_entity_feature_abs=max_entity_feature_abs,
        max_abs_coordinate=max_abs_coordinate,
        max_spatial_to_goal_ratio=max_spatial_to_goal_ratio,
        max_volume_to_goal_cube_ratio=max_volume_to_goal_cube_ratio,
    )
    if issue is not None:
        return issue
    return inspect_nested_numerics(
        event.get("params") or {},
        location="event.params",
        absolute_limit=max_entity_feature_abs,
    )


def inspect_zero_to_cad_trace(
    trace: dict[str, Any],
    **quality_kwargs: Any,
) -> tuple[int | None, DataQualityIssue | None]:
    goal = trace.get("goal") or {}
    goal_scale, issue = goal_scale_from_asset(goal)
    if issue is not None:
        return None, issue
    issue = inspect_asset_summary(
        goal,
        location="goal",
        goal_scale=goal_scale,
        max_abs_coordinate=float(quality_kwargs.get("max_abs_coordinate", DEFAULT_MAX_ABS_COORDINATE)),
        max_spatial_to_goal_ratio=float(
            quality_kwargs.get("max_spatial_to_goal_ratio", DEFAULT_MAX_SPATIAL_TO_GOAL_RATIO)
        ),
        max_volume_to_goal_cube_ratio=float(
            quality_kwargs.get(
                "max_volume_to_goal_cube_ratio",
                DEFAULT_MAX_VOLUME_TO_GOAL_CUBE_RATIO,
            )
        ),
    )
    if issue is not None:
        return None, issue
    for index, event in enumerate(trace.get("events") or []):
        issue = inspect_zero_to_cad_event(event, goal=goal, **quality_kwargs)
        if issue is not None:
            return index, issue
    return None, None
