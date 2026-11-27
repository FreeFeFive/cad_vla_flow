"""Aggregate strict multi-part Profile Flow rollouts.

The single-sample reporter is intentionally exhaustive.  This module instead
provides a fail-closed, machine-readable pilot summary across many independent
designs.  A metric is never silently replaced by zero: every aggregate records
how many samples actually supplied the required fields and reports
``unavailable`` when none did.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import statistics
from typing import Any


PILOT_SUMMARY_SCHEMA = "cad_vla_flow.profile_pilot_summary.v1"


def _mapping(value: object) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _selected_candidate(report: Mapping[str, Any]) -> Mapping[str, Any] | None:
    selected_id = report.get("selected_candidate_id")
    candidates = report.get("candidates")
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        return None
    for candidate in candidates:
        item = _mapping(candidate)
        if item is not None and item.get("candidate_id") == selected_id:
            return item
    return None


def _selected_execution(
    report: Mapping[str, Any], candidate: Mapping[str, Any] | None
) -> Mapping[str, Any] | None:
    direct = _mapping(report.get("selected_execution"))
    if direct is not None:
        return direct
    return _mapping(candidate.get("execution")) if candidate is not None else None


def _component_equal(target: object, predicted: object) -> bool | None:
    if target is None or predicted is None:
        return None
    return target == predicted


def _distance_code(action: Mapping[str, Any] | None) -> object:
    if action is None:
        return None
    direct = action.get("ordered_fsq_code")
    if direct is not None:
        return direct
    parameters = _mapping(action.get("parameters"))
    ordered = _mapping(parameters.get("ordered_fsq")) if parameters else None
    return ordered.get("code") if ordered else None


def _action_comparison(
    report: Mapping[str, Any], candidate: Mapping[str, Any] | None
) -> dict[str, bool | None]:
    target = _mapping(report.get("target_action_schema"))
    predicted = _mapping(candidate.get("action_schema")) if candidate else None
    if target is None or predicted is None:
        return {
            name: None
            for name in (
                "operation",
                "pointer",
                "extent",
                "direction",
                "distance_fsq",
                "action_exact",
            )
        }
    parts: dict[str, bool | None] = {
        "operation": _component_equal(target.get("operation"), predicted.get("operation")),
        "pointer": _component_equal(target.get("pointer"), predicted.get("pointer")),
        "extent": _component_equal(target.get("extent_type"), predicted.get("extent_type")),
        "direction": _component_equal(target.get("direction"), predicted.get("direction")),
        "distance_fsq": _component_equal(
            _distance_code(target), _distance_code(predicted)
        ),
    }
    values = tuple(parts.values())
    parts["action_exact"] = all(values) if all(value is not None for value in values) else None
    return parts


def _profile_payload(report: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for name in (
        "target_profile_geometry_fsq",
        "target_profile_geometry_fsq_audit",
    ):
        value = _mapping(report.get(name))
        if value is not None:
            return value
    return None


def _indices_and_codes(
    payload: Mapping[str, Any] | None,
) -> tuple[list[tuple[int, int, int, int]], list[int]] | None:
    if payload is None:
        return None
    raw_indices = payload.get("active_indices")
    raw_codes = payload.get("codes")
    if (
        not isinstance(raw_indices, Sequence)
        or isinstance(raw_indices, (str, bytes))
        or not isinstance(raw_codes, Sequence)
        or isinstance(raw_codes, (str, bytes))
        or len(raw_indices) != len(raw_codes)
        or not raw_indices
    ):
        return None
    indices: list[tuple[int, int, int, int]] = []
    codes: list[int] = []
    for raw_index, raw_code in zip(raw_indices, raw_codes, strict=True):
        if (
            not isinstance(raw_index, Sequence)
            or isinstance(raw_index, (str, bytes))
            or len(raw_index) != 4
            or any(isinstance(value, bool) or not isinstance(value, int) for value in raw_index)
            or isinstance(raw_code, bool)
            or not isinstance(raw_code, int)
        ):
            return None
        indices.append(tuple(int(value) for value in raw_index))
        codes.append(int(raw_code))
    return indices, codes


def _target_profile_schema(
    report: Mapping[str, Any], candidate: Mapping[str, Any]
):
    """Load and canonicalize GT in the exact predicted pointer frame."""

    from cad_vla_flow.profile_schema import ProfileSchema

    predicted_payload = _mapping(candidate.get("profile_schema"))
    if predicted_payload is None:
        raise ValueError("selected candidate has no profile_schema")
    predicted = ProfileSchema.from_dict(predicted_payload).canonicalize_shared_vertices()

    direct = _mapping(report.get("target_profile_schema"))
    if direct is not None:
        target = ProfileSchema.from_dict(direct)
    else:
        surrogate = _mapping(report.get("surrogate_supervision")) or {}
        raw_path = surrogate.get("profile_target_path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError("rollout does not name a Profile target asset")
        target_path = Path(raw_path)
        if not target_path.is_file():
            raise FileNotFoundError(f"Profile target asset is unavailable: {target_path}")
        asset = json.loads(target_path.read_text(encoding="utf-8"))
        if not isinstance(asset, Mapping) or not isinstance(asset.get("profile_specs"), list):
            raise ValueError("Profile target asset has no profile_specs")
        target = ProfileSchema.from_profile_specs(
            asset["profile_specs"], source={"pilot_report": True}
        )
    if not predicted.profiles:
        raise ValueError("selected Profile schema is empty")
    target = target.reframe(predicted.profiles[0].plane).canonicalize_shared_vertices()
    return target, predicted


def _curve_slot_values(curve: object) -> dict[int, float]:
    from cad_vla_flow.profile_schema import (
        ArcCurveUV,
        CircleCurveUV,
        LineCurveUV,
        _arc_effective_mid,
    )

    if isinstance(curve, LineCurveUV):
        return {0: float(curve.start_uv[0]), 1: float(curve.start_uv[1])}
    if isinstance(curve, ArcCurveUV):
        midpoint = _arc_effective_mid(curve)
        return {
            0: float(curve.start_uv[0]),
            1: float(curve.start_uv[1]),
            2: float(midpoint[0]),
            3: float(midpoint[1]),
        }
    if isinstance(curve, CircleCurveUV):
        return {
            2: float(curve.center_uv[0]),
            3: float(curve.center_uv[1]),
            4: float(curve.radius),
        }
    raise ValueError(f"unsupported target curve for Profile FSQ audit: {type(curve).__name__}")


def _derive_target_codes(
    report: Mapping[str, Any],
    candidate: Mapping[str, Any],
    indices: Sequence[tuple[int, int, int, int]],
) -> list[int]:
    import torch

    from cad_vla_flow.profile_geometry_fsq import ProfileGeometryFSQ

    target, _ = _target_profile_schema(report, candidate)
    config = _mapping(report.get("profile_geometry_fsq_config")) or _mapping(
        report.get("profile_geometry_fsq_contract")
    )
    if config is None:
        raise ValueError("rollout has no Profile geometry FSQ contract")
    fsq = ProfileGeometryFSQ.from_dict(config)
    normalization = _mapping(report.get("profile_normalization_contract")) or {}
    scale = _finite(normalization.get("profile_scale"))
    if scale is None or scale <= 0.0:
        raise ValueError("rollout has no positive Profile normalization scale")

    shape = tuple(max(index[axis] for index in indices) + 1 for axis in range(3))
    values = torch.zeros((*shape, 5), dtype=torch.float64)
    active = torch.zeros_like(values, dtype=torch.bool)
    for profile_index, loop_index, curve_index, slot in indices:
        try:
            curve = target.profiles[profile_index].loops[loop_index].curves[curve_index]
        except IndexError as exc:
            raise ValueError("target topology does not match predicted FSQ indices") from exc
        available = _curve_slot_values(curve)
        if slot not in available:
            raise ValueError("target curve type does not activate the predicted FSQ slot")
        values[profile_index, loop_index, curve_index, slot] = available[slot] / scale
        active[profile_index, loop_index, curve_index, slot] = True
    encoded = fsq.encode_torch(values, fsq.slot_kinds, active)
    return [int(encoded.codes[index].item()) for index in indices]


def _profile_fsq_comparison(
    report: Mapping[str, Any], candidate: Mapping[str, Any] | None
) -> tuple[dict[str, Any] | None, str | None]:
    if candidate is None:
        return None, "no selected candidate"
    predicted = _indices_and_codes(
        _mapping(candidate.get("profile_geometry_fsq_audit"))
        or _mapping(candidate.get("profile_geometry_fsq"))
    )
    if predicted is None:
        return None, "selected candidate has no valid Profile geometry FSQ audit"
    indices, predicted_codes = predicted
    explicit = _indices_and_codes(_profile_payload(report))
    try:
        if explicit is not None:
            target_indices, target_codes = explicit
            if target_indices != indices:
                raise ValueError("target and predicted Profile FSQ active indices differ")
        else:
            target_codes = _derive_target_codes(report, candidate, indices)
    except (FileNotFoundError, ImportError, KeyError, TypeError, ValueError) as exc:
        return None, str(exc)
    correct = sum(left == right for left, right in zip(target_codes, predicted_codes, strict=True))
    total = len(target_codes)
    return {
        "correct_codes": correct,
        "total_codes": total,
        "accuracy": correct / total,
    }, None


def _profile_vertex_comparison(
    report: Mapping[str, Any], candidate: Mapping[str, Any] | None
) -> tuple[dict[str, float] | None, str | None]:
    if candidate is None:
        return None, "no selected candidate"
    try:
        target, predicted = _target_profile_schema(report, candidate)
        if len(target.profiles) != len(predicted.profiles):
            raise ValueError("target and predicted Profile counts differ")
        squared_coordinates: list[float] = []
        vertex_distances: list[float] = []
        for target_profile, predicted_profile in zip(
            target.profiles, predicted.profiles, strict=True
        ):
            if len(target_profile.loops) != len(predicted_profile.loops):
                raise ValueError("target and predicted loop counts differ")
            for target_loop, predicted_loop in zip(
                target_profile.loops, predicted_profile.loops, strict=True
            ):
                if len(target_loop.curves) != len(predicted_loop.curves):
                    raise ValueError("target and predicted curve counts differ")
                for target_curve, predicted_curve in zip(
                    target_loop.curves, predicted_loop.curves, strict=True
                ):
                    target_start = getattr(target_curve, "start_uv", None)
                    predicted_start = getattr(predicted_curve, "start_uv", None)
                    if target_start is None and predicted_start is None:
                        continue
                    if target_start is None or predicted_start is None:
                        raise ValueError("target and predicted shared-vertex topology differs")
                    du = float(predicted_start[0]) - float(target_start[0])
                    dv = float(predicted_start[1]) - float(target_start[1])
                    squared_coordinates.extend((du * du, dv * dv))
                    vertex_distances.append(math.hypot(du, dv))
        if not vertex_distances:
            raise ValueError("Profile contains no comparable shared vertices")
    except (FileNotFoundError, ImportError, KeyError, TypeError, ValueError) as exc:
        return None, str(exc)
    return {
        "vertex_count": float(len(vertex_distances)),
        "rmse_mm": math.sqrt(statistics.fmean(squared_coordinates)),
        "mean_l2_mm": statistics.fmean(vertex_distances),
        "max_l2_mm": max(vertex_distances),
    }, None


def _metric(execution: Mapping[str, Any] | None, name: str) -> float | None:
    metrics = _mapping(execution.get("metrics")) if execution else None
    return _finite(metrics.get(name)) if metrics else None


def _tiny_edges(
    execution: Mapping[str, Any] | None, threshold_mm: float
) -> tuple[int | None, int | None]:
    metrics = _mapping(execution.get("metrics")) if execution else None
    if metrics is None:
        return None, None
    lengths = metrics.get("serialized_result_edge_lengths")
    if not isinstance(lengths, Sequence) or isinstance(lengths, (str, bytes)):
        return None, None
    finite_lengths = [_finite(value) for value in lengths]
    if any(value is None or value < 0.0 for value in finite_lengths):
        return None, None
    tiny = sum(value < threshold_mm for value in finite_lengths if value is not None)
    return tiny, len(finite_lengths)


def _one_report(path: Path, *, tiny_edge_threshold_mm: float) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise ValueError(f"{path}: rollout report must be a JSON object")
    sample_id = report.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"{path}: rollout report has no sample_id")
    candidate = _selected_candidate(report)
    execution = _selected_execution(report, candidate)
    comparisons = _action_comparison(report, candidate)
    fsq, fsq_reason = _profile_fsq_comparison(report, candidate)
    vertices, vertex_reason = _profile_vertex_comparison(report, candidate)
    tiny_count, edge_count = _tiny_edges(execution, tiny_edge_threshold_mm)
    executed = execution.get("executed") if execution else None
    solid = execution.get("solid_valid") if execution else None
    # The formal rollout schema writes ``selected_execution: null`` when no
    # candidate reached a usable CAD result.  That is an observed failure,
    # not a missing legacy field, so it belongs in the rate denominator.
    if "selected_execution" in report and report.get("selected_execution") is None:
        executed = False
        solid = False
    if executed is not None and not isinstance(executed, bool):
        executed = None
    if solid is not None and not isinstance(solid, bool):
        solid = None
    metrics = _mapping(execution.get("metrics")) if execution else None
    tiny_bodies = _finite(metrics.get("serialized_result_tiny_body_count")) if metrics else None
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "report_path": path.resolve().as_posix(),
        "status": report.get("status"),
        "pass": report.get("status") == "PASS" if isinstance(report.get("status"), str) else None,
        "selected_candidate_id": report.get("selected_candidate_id"),
        "cad_executed": executed,
        "solid_valid": solid,
        **comparisons,
        "profile_geometry_fsq": fsq,
        "profile_geometry_fsq_unavailable_reason": fsq_reason,
        "profile_vertices": vertices,
        "profile_vertices_unavailable_reason": vertex_reason,
        "point_chamfer_norm": _metric(execution, "point_chamfer_norm"),
        "kernel_symmetric_difference_rel_change": _metric(
            execution, "kernel_symmetric_difference_rel_change"
        ),
        "kernel_symmetric_difference_rel_target": _metric(
            execution, "kernel_symmetric_difference_rel_target"
        ),
        "area_rel_error": _metric(execution, "area_rel_error"),
        "volume_rel_error": _metric(execution, "volume_rel_error"),
        "tiny_edge_count": tiny_count,
        "serialized_edge_count": edge_count,
        "tiny_body_count": int(tiny_bodies) if tiny_bodies is not None else None,
        "execution_error": execution.get("error") if execution else None,
    }
    return row


def _rate(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    values = [row.get(field) for row in rows if isinstance(row.get(field), bool)]
    correct = sum(bool(value) for value in values)
    return {
        "status": "available" if values else "unavailable",
        "available_samples": len(values),
        "unavailable_samples": len(rows) - len(values),
        "correct_samples": correct,
        "rate": correct / len(values) if values else None,
    }


def _stats(values: Sequence[object]) -> dict[str, Any]:
    finite = [value for raw in values if (value := _finite(raw)) is not None]
    if not finite:
        return {
            "status": "unavailable",
            "available_samples": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
        }
    return {
        "status": "available",
        "available_samples": len(finite),
        "mean": statistics.fmean(finite),
        "median": statistics.median(finite),
        "minimum": min(finite),
        "maximum": max(finite),
    }


def aggregate_rollouts(
    rollout_root: Path, *, tiny_edge_threshold_mm: float = 0.01
) -> dict[str, Any]:
    if not math.isfinite(tiny_edge_threshold_mm) or tiny_edge_threshold_mm <= 0.0:
        raise ValueError("tiny_edge_threshold_mm must be positive and finite")
    paths = sorted(rollout_root.rglob("profile_flow_rollout.json"))
    if not paths:
        raise FileNotFoundError(
            f"no profile_flow_rollout.json found under {rollout_root}"
        )
    rows = [_one_report(path, tiny_edge_threshold_mm=tiny_edge_threshold_mm) for path in paths]
    sample_ids = [row["sample_id"] for row in rows]
    duplicates = sorted({value for value in sample_ids if sample_ids.count(value) > 1})
    if duplicates:
        raise ValueError(f"duplicate rollout sample_id values: {duplicates}")

    rate_fields = (
        "pass",
        "cad_executed",
        "solid_valid",
        "action_exact",
        "operation",
        "pointer",
        "extent",
        "direction",
        "distance_fsq",
    )
    rates = {name: _rate(rows, name) for name in rate_fields}
    profile_fsq_rows = [
        row["profile_geometry_fsq"]
        for row in rows
        if isinstance(row.get("profile_geometry_fsq"), Mapping)
    ]
    total_codes = sum(int(row["total_codes"]) for row in profile_fsq_rows)
    correct_codes = sum(int(row["correct_codes"]) for row in profile_fsq_rows)
    profile_fsq_accuracy = {
        "status": "available" if total_codes else "unavailable",
        "available_samples": len(profile_fsq_rows),
        "unavailable_samples": len(rows) - len(profile_fsq_rows),
        "correct_codes": correct_codes,
        "total_codes": total_codes,
        "accuracy": correct_codes / total_codes if total_codes else None,
    }
    metric_fields = {
        "profile_vertex_rmse_mm": [
            (_mapping(row.get("profile_vertices")) or {}).get("rmse_mm") for row in rows
        ],
        "profile_vertex_mean_l2_mm": [
            (_mapping(row.get("profile_vertices")) or {}).get("mean_l2_mm") for row in rows
        ],
        "profile_vertex_max_l2_mm": [
            (_mapping(row.get("profile_vertices")) or {}).get("max_l2_mm") for row in rows
        ],
        "point_chamfer_norm": [row.get("point_chamfer_norm") for row in rows],
        "kernel_symmetric_difference_rel_change": [
            row.get("kernel_symmetric_difference_rel_change") for row in rows
        ],
        "kernel_symmetric_difference_rel_target": [
            row.get("kernel_symmetric_difference_rel_target") for row in rows
        ],
        "area_rel_error": [row.get("area_rel_error") for row in rows],
        "volume_rel_error": [row.get("volume_rel_error") for row in rows],
    }
    tiny_values = [row.get("tiny_edge_count") for row in rows]
    available_tiny = [int(value) for value in tiny_values if isinstance(value, int)]
    summary = {
        "schema": PILOT_SUMMARY_SCHEMA,
        "rollout_root": rollout_root.resolve().as_posix(),
        "sample_count": len(rows),
        "sample_ids": sample_ids,
        "rates": rates,
        "profile_geometry_fsq_accuracy": profile_fsq_accuracy,
        "metrics": {name: _stats(values) for name, values in metric_fields.items()},
        "tiny_edges": {
            "status": "available" if available_tiny else "unavailable",
            "threshold_mm": tiny_edge_threshold_mm,
            "available_samples": len(available_tiny),
            "unavailable_samples": len(rows) - len(available_tiny),
            "samples_with_tiny_edges": sum(value > 0 for value in available_tiny),
            "total_tiny_edges": sum(available_tiny),
            "mean_tiny_edges_per_available_sample": (
                statistics.fmean(available_tiny) if available_tiny else None
            ),
            "maximum_tiny_edges_in_one_sample": max(available_tiny) if available_tiny else None,
        },
        "samples": rows,
    }
    return summary


def _percent(payload: Mapping[str, Any]) -> str:
    value = _finite(payload.get("rate"))
    return "unavailable" if value is None else f"{100.0 * value:.2f}%"


def _number(value: object, digits: int = 6) -> str:
    number = _finite(value)
    return "unavailable" if number is None else f"{number:.{digits}g}"


def render_markdown(summary: Mapping[str, Any]) -> str:
    rates = _mapping(summary.get("rates")) or {}
    metrics = _mapping(summary.get("metrics")) or {}
    lines = [
        "# CAD-VLA-FLOW 多零件 Pilot 汇总",
        "",
        f"- 样本数：`{summary.get('sample_count')}`",
        f"- Rollout 根目录：`{summary.get('rollout_root')}`",
        "- `unavailable` 表示报告没有提供该监督字段；不会按 0 或失败伪造。",
        "",
        "## 离散动作与 CAD 成功率",
        "",
        "| 指标 | 准确率/成功率 | 可用样本 | 不可用样本 |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "pass": "完整 CAD 质量门 PASS",
        "cad_executed": "FreeCAD 执行成功",
        "solid_valid": "Solid 有效",
        "action_exact": "完整 Action exact",
        "operation": "Operation",
        "pointer": "Pointer",
        "extent": "Extent",
        "direction": "Direction",
        "distance_fsq": "Distance FSQ code",
    }
    for name, label in labels.items():
        payload = _mapping(rates.get(name)) or {}
        lines.append(
            f"| {label} | {_percent(payload)} | {payload.get('available_samples', 0)} | "
            f"{payload.get('unavailable_samples', 0)} |"
        )
    fsq = _mapping(summary.get("profile_geometry_fsq_accuracy")) or {}
    fsq_accuracy = _finite(fsq.get("accuracy"))
    lines.extend(
        [
            "",
            "## Profile 与几何",
            "",
            "| 指标 | 均值/准确率 | 中位数 | 可用样本 |",
            "|---|---:|---:|---:|",
            "| Profile geometry FSQ code | "
            + ("unavailable" if fsq_accuracy is None else f"{100.0 * fsq_accuracy:.2f}%")
            + f" | — | {fsq.get('available_samples', 0)} |",
        ]
    )
    metric_labels = {
        "profile_vertex_rmse_mm": "Profile vertex RMSE / mm",
        "profile_vertex_mean_l2_mm": "Profile vertex mean L2 / mm",
        "profile_vertex_max_l2_mm": "Profile vertex max L2 / mm",
        "point_chamfer_norm": "Point Chamfer norm",
        "kernel_symmetric_difference_rel_change": "Kernel SymDiff / change",
        "kernel_symmetric_difference_rel_target": "Kernel SymDiff / target",
        "area_rel_error": "Area relative error",
        "volume_rel_error": "Volume relative error",
    }
    for name, label in metric_labels.items():
        payload = _mapping(metrics.get(name)) or {}
        lines.append(
            f"| {label} | {_number(payload.get('mean'))} | "
            f"{_number(payload.get('median'))} | {payload.get('available_samples', 0)} |"
        )
    tiny = _mapping(summary.get("tiny_edges")) or {}
    lines.extend(
        [
            "",
            "## Tiny edges",
            "",
            f"- 阈值：`{_number(tiny.get('threshold_mm'))} mm`",
            f"- 有 tiny edge 的样本：`{tiny.get('samples_with_tiny_edges', 0)}`",
            f"- tiny edge 总数：`{tiny.get('total_tiny_edges', 0)}`",
            "",
            "## 逐样本",
            "",
            "| Sample | PASS | CAD | Solid | Action | Dist FSQ | Profile FSQ | "
            "Vertex RMSE/mm | Chamfer | SymDiff/change | Area err | Tiny edges |",
            "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for raw in summary.get("samples") or []:
        row = _mapping(raw) or {}
        profile_fsq = _mapping(row.get("profile_geometry_fsq")) or {}
        profile_vertices = _mapping(row.get("profile_vertices")) or {}

        def mark(value: object) -> str:
            return "Y" if value is True else "N" if value is False else "unavailable"

        fsq_value = _finite(profile_fsq.get("accuracy"))
        fsq_text = "unavailable" if fsq_value is None else f"{100.0 * fsq_value:.1f}%"
        sample_id_text = str(row.get("sample_id")).replace("|", "\\|")
        lines.append(
            f"| {sample_id_text} | {mark(row.get('pass'))} | "
            f"{mark(row.get('cad_executed'))} | {mark(row.get('solid_valid'))} | "
            f"{mark(row.get('action_exact'))} | {mark(row.get('distance_fsq'))} | "
            f"{fsq_text} | {_number(profile_vertices.get('rmse_mm'))} | "
            f"{_number(row.get('point_chamfer_norm'))} | "
            f"{_number(row.get('kernel_symmetric_difference_rel_change'))} | "
            f"{_number(row.get('area_rel_error'))} | "
            f"{row.get('tiny_edge_count') if row.get('tiny_edge_count') is not None else 'unavailable'} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_summary(
    summary: Mapping[str, Any], *, json_path: Path, markdown_path: Path
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(summary), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--summary-md", type=Path)
    parser.add_argument("--tiny-edge-threshold-mm", type=float, default=0.01)
    args = parser.parse_args()
    json_path = args.summary_json or args.rollout_root / "pilot_summary.json"
    markdown_path = args.summary_md or args.rollout_root / "pilot_summary.md"
    summary = aggregate_rollouts(
        args.rollout_root,
        tiny_edge_threshold_mm=args.tiny_edge_threshold_mm,
    )
    write_summary(summary, json_path=json_path, markdown_path=markdown_path)
    print(json.dumps({
        "status": "ok",
        "sample_count": summary["sample_count"],
        "summary_json": json_path.resolve().as_posix(),
        "summary_md": markdown_path.resolve().as_posix(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
