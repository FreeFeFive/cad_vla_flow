"""Visualize inverse-dynamics CAD action IR without FreeCAD.

This script renders predicted and ground-truth sketch/profile geometry in the
sketch local 2D coordinate frame. It only reads prediction JSONL and the inverse
dynamics manifest; it does not call FreeCAD or generate STEP files.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Rectangle

from cad_foundation.data.inverse_dynamics_dataset import (
    COUNT_KEYS,
    PROFILE_BBOX_LOCAL_KEYS,
    PROFILE_CURVE_PARAM_LOCAL_KEYS,
)


CURVE_COLORS = {
    "Line3D": "#4C78A8",
    "Circle3D": "#F58518",
    "Arc3D": "#B279A2",
    "<other>": "#9D755D",
    "<unknown>": "#9D755D",
}
GT_COLOR = "#54A24B"
PRED_COLOR = "#E45756"
PRIOR_COLOR = "#9D755D"
FINAL_COLOR = "#4C78A8"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def report_number(value: Any, field: str = "pred") -> float | None:
    if isinstance(value, dict):
        return finite_float(value.get(field))
    return finite_float(value)


def label_value(report: dict[str, Any], key: str, field: str) -> str | None:
    value = (report.get("labels") or {}).get(key) or {}
    if isinstance(value, dict) and value.get(field) is not None:
        return str(value.get(field))
    return None


def curve_label(curve: dict[str, Any], key: str, field: str) -> str:
    value = curve.get(key)
    if isinstance(value, dict):
        return str(value.get(field) or "<none>")
    if value is not None:
        return str(value)
    return "<none>"


def clean_curve_type(curve_type: str | None) -> str:
    if not curve_type or curve_type in {"None", "null"}:
        return "<none>"
    return curve_type


def bbox_from_report(report: dict[str, Any], group: str, field: str = "pred") -> dict[str, float | None]:
    prior = report.get("geometry_prior") or {}
    bbox_group = prior.get(group) or {}
    return {key: report_number(bbox_group.get(key), field) for key in PROFILE_BBOX_LOCAL_KEYS}


def bbox_from_manifest(row: dict[str, Any]) -> dict[str, float | None]:
    bbox = row.get("profile_bbox_local") or {}
    return {key: finite_float(bbox.get(key)) for key in PROFILE_BBOX_LOCAL_KEYS}


def bbox_valid(bbox: dict[str, float | None]) -> bool:
    return all(bbox.get(key) is not None for key in PROFILE_BBOX_LOCAL_KEYS)


def bbox_points(bbox: dict[str, float | None]) -> list[tuple[float, float]]:
    if not bbox_valid(bbox):
        return []
    u_min = float(bbox["u_min"])
    v_min = float(bbox["v_min"])
    u_max = float(bbox["u_max"])
    v_max = float(bbox["v_max"])
    return [(u_min, v_min), (u_max, v_min), (u_max, v_max), (u_min, v_max)]


def add_bbox(
    ax: Axes,
    bbox: dict[str, float | None],
    *,
    color: str,
    label: str,
    linestyle: str = "-",
    linewidth: float = 1.5,
) -> None:
    if not bbox_valid(bbox):
        return
    u_min = float(bbox["u_min"])
    v_min = float(bbox["v_min"])
    u_max = float(bbox["u_max"])
    v_max = float(bbox["v_max"])
    width = u_max - u_min
    height = v_max - v_min
    if width == 0.0 and height == 0.0:
        ax.scatter([u_min], [v_min], c=color, s=18, label=label)
        return
    rect = Rectangle(
        (u_min, v_min),
        width,
        height,
        fill=False,
        edgecolor=color,
        linestyle=linestyle,
        linewidth=linewidth,
        label=label,
    )
    ax.add_patch(rect)


def params_from_prediction_curve(curve: dict[str, Any], field: str = "pred") -> dict[str, float | None]:
    params = curve.get("params_local") or {}
    result: dict[str, float | None] = {}
    for key in PROFILE_CURVE_PARAM_LOCAL_KEYS:
        result[key] = report_number(params.get(key), field)
    return result


def params_from_manifest(
    row: dict[str, Any],
    slot: int,
    *,
    respect_mask: bool = True,
) -> dict[str, float | None]:
    params_rows = row.get("profile_curve_params_local") or []
    mask_rows = row.get("profile_curve_param_local_mask") or []
    params = params_rows[slot] if slot < len(params_rows) and isinstance(params_rows[slot], dict) else {}
    mask = mask_rows[slot] if slot < len(mask_rows) and isinstance(mask_rows[slot], dict) else {}
    result: dict[str, float | None] = {}
    for key in PROFILE_CURVE_PARAM_LOCAL_KEYS:
        if respect_mask and not bool(mask.get(key, False)):
            result[key] = None
        else:
            result[key] = finite_float(params.get(key))
    return result


def manifest_curve_type(row: dict[str, Any], slot: int) -> str:
    values = row.get("profile_curve_types") or []
    if slot < len(values):
        return clean_curve_type(str(values[slot]))
    return "<none>"


def manifest_curve_outer(row: dict[str, Any], slot: int) -> str:
    values = row.get("profile_curve_outer") or []
    if slot < len(values):
        return str(values[slot])
    return "<none>"


def manifest_curve_valid(row: dict[str, Any], slot: int) -> bool:
    values = row.get("profile_curve_valid_mask") or []
    return bool(values[slot]) if slot < len(values) else False


def local_points_from_curve(curve_type: str, params: dict[str, float | None]) -> list[tuple[float, float]]:
    curve_type = clean_curve_type(curve_type)
    points: list[tuple[float, float]] = []
    start = make_point(params.get("start_u"), params.get("start_v"))
    end = make_point(params.get("end_u"), params.get("end_v"))
    center = make_point(params.get("center_u"), params.get("center_v"))
    radius = params.get("radius")
    if start is not None:
        points.append(start)
    if end is not None:
        points.append(end)
    if center is not None:
        points.append(center)
        if radius is not None and radius >= 0:
            points.extend(
                [
                    (center[0] - radius, center[1] - radius),
                    (center[0] + radius, center[1] + radius),
                ]
            )
    elif curve_type == "Circle3D" and radius is not None:
        points.extend([(-radius, -radius), (radius, radius)])
    return points


def make_point(u: float | None, v: float | None) -> tuple[float, float] | None:
    if u is None or v is None:
        return None
    return (float(u), float(v))


def linestyle_for_outer(outer: str) -> str:
    if outer == "inner":
        return "--"
    if outer == "outer":
        return "-"
    return ":"


def draw_curve(
    ax: Axes,
    *,
    curve_type: str,
    outer: str,
    params: dict[str, float | None],
    color: str,
    label: str | None = None,
    alpha: float = 0.9,
    linewidth: float = 1.8,
) -> None:
    curve_type = clean_curve_type(curve_type)
    if curve_type in {"<none>", "None"}:
        return
    start = make_point(params.get("start_u"), params.get("start_v"))
    end = make_point(params.get("end_u"), params.get("end_v"))
    center = make_point(params.get("center_u"), params.get("center_v"))
    radius = params.get("radius")
    linestyle = linestyle_for_outer(outer)
    label_value_for_artist = label

    if curve_type == "Line3D" and start is not None and end is not None:
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
            label=label_value_for_artist,
        )
        return

    if curve_type == "Circle3D" and center is not None and radius is not None and radius >= 0:
        circle = Circle(
            center,
            radius,
            fill=False,
            edgecolor=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
            label=label_value_for_artist,
        )
        ax.add_patch(circle)
        return

    if curve_type == "Arc3D":
        if center is not None and start is not None and end is not None:
            draw_arc(
                ax,
                center=center,
                start=start,
                end=end,
                radius=radius,
                color=color,
                linestyle=linestyle,
                label=label_value_for_artist,
                alpha=alpha,
                linewidth=linewidth,
            )
            return
        if start is not None and end is not None:
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                color=color,
                linestyle=":",
                linewidth=linewidth,
                alpha=alpha,
                label=label_value_for_artist,
            )
            ax.scatter([start[0], end[0]], [start[1], end[1]], c=color, s=12, alpha=alpha)
            return

    points = [point for point in (start, end, center) if point is not None]
    if points:
        ax.scatter(
            [point[0] for point in points],
            [point[1] for point in points],
            c=color,
            s=14,
            alpha=alpha,
            label=label_value_for_artist,
        )


def draw_arc(
    ax: Axes,
    *,
    center: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
    radius: float | None,
    color: str,
    linestyle: str,
    label: str | None,
    alpha: float,
    linewidth: float,
) -> None:
    start_angle = math.atan2(start[1] - center[1], start[0] - center[0])
    end_angle = math.atan2(end[1] - center[1], end[0] - center[0])
    delta = (end_angle - start_angle + math.pi) % (2.0 * math.pi) - math.pi
    if abs(delta) < 1.0e-6:
        delta = 2.0 * math.pi
    radius_value = radius
    if radius_value is None or radius_value < 0:
        radius_value = max(
            math.dist(center, start),
            math.dist(center, end),
            1.0e-6,
        )
    steps = max(12, int(abs(delta) / (2.0 * math.pi) * 64))
    angles = [start_angle + delta * idx / steps for idx in range(steps + 1)]
    xs = [center[0] + radius_value * math.cos(angle) for angle in angles]
    ys = [center[1] + radius_value * math.sin(angle) for angle in angles]
    ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, label=label)


def collect_plot_points(
    row: dict[str, Any],
    prediction: dict[str, Any],
    *,
    max_curves: int,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for bbox in (
        bbox_from_report(prediction, "profile_bbox_prior"),
        bbox_from_report(prediction, "profile_bbox_final"),
        bbox_from_manifest(row),
    ):
        points.extend(bbox_points(bbox))
    curves = prediction.get("profile_curves") or []
    for slot, curve in enumerate(curves[:max_curves]):
        valid_report = curve.get("valid") or {}
        if valid_report and valid_report.get("pred") is False:
            continue
        pred_type = curve_label(curve, "type", "pred")
        points.extend(local_points_from_curve(pred_type, params_from_prediction_curve(curve)))
        if manifest_curve_valid(row, slot):
            gt_type = manifest_curve_type(row, slot)
            points.extend(local_points_from_curve(gt_type, params_from_manifest(row, slot)))
    return points


def set_2d_limits(ax: Axes, points: list[tuple[float, float]]) -> None:
    if not points:
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        return
    xs = [point[0] for point in points if math.isfinite(point[0])]
    ys = [point[1] for point in points if math.isfinite(point[1])]
    if not xs or not ys:
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        return
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    center_x = 0.5 * (min_x + max_x)
    center_y = 0.5 * (min_y + max_y)
    span = max(max_x - min_x, max_y - min_y, 1.0e-3)
    half = span * 0.6
    ax.set_xlim(center_x - half, center_x + half)
    ax.set_ylim(center_y - half, center_y + half)
    ax.set_aspect("equal", adjustable="box")


def setup_profile_axis(ax: Axes, title: str, points: list[tuple[float, float]]) -> None:
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("u")
    ax.set_ylabel("v")
    ax.grid(True, linewidth=0.4, alpha=0.35)
    set_2d_limits(ax, points)


def draw_predicted_profile(
    ax: Axes,
    prediction: dict[str, Any],
    *,
    max_curves: int,
    include_bbox: bool = True,
) -> None:
    if include_bbox:
        add_bbox(
            ax,
            bbox_from_report(prediction, "profile_bbox_prior"),
            color=PRIOR_COLOR,
            label="pred bbox prior",
            linestyle="--",
            linewidth=1.2,
        )
        add_bbox(
            ax,
            bbox_from_report(prediction, "profile_bbox_final"),
            color=FINAL_COLOR,
            label="pred bbox final",
            linestyle="-",
            linewidth=1.8,
        )
    used_labels: set[str] = set()
    for curve in (prediction.get("profile_curves") or [])[:max_curves]:
        valid_report = curve.get("valid") or {}
        if valid_report and valid_report.get("pred") is False:
            continue
        curve_type = curve_label(curve, "type", "pred")
        if curve_type in {"<none>", "None"}:
            continue
        outer = curve_label(curve, "outer", "pred")
        color = CURVE_COLORS.get(curve_type, CURVE_COLORS["<other>"])
        label = f"pred {curve_type}" if curve_type not in used_labels else None
        used_labels.add(curve_type)
        draw_curve(
            ax,
            curve_type=curve_type,
            outer=outer,
            params=params_from_prediction_curve(curve),
            color=color,
            label=label,
        )


def draw_gt_profile(
    ax: Axes,
    row: dict[str, Any],
    *,
    max_curves: int,
    include_bbox: bool = True,
) -> None:
    if include_bbox:
        add_bbox(
            ax,
            bbox_from_manifest(row),
            color=GT_COLOR,
            label="gt bbox",
            linestyle="-",
            linewidth=1.8,
        )
    used_labels: set[str] = set()
    for slot in range(max_curves):
        if not manifest_curve_valid(row, slot):
            continue
        curve_type = manifest_curve_type(row, slot)
        if curve_type in {"<none>", "None"}:
            continue
        outer = manifest_curve_outer(row, slot)
        label = f"gt {curve_type}" if curve_type not in used_labels else None
        used_labels.add(curve_type)
        draw_curve(
            ax,
            curve_type=curve_type,
            outer=outer,
            params=params_from_manifest(row, slot),
            color=GT_COLOR,
            label=label,
            alpha=0.9,
        )


def add_legend(ax: Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    seen: set[str] = set()
    unique_handles = []
    unique_labels = []
    for handle, label in zip(handles, labels):
        if label in seen:
            continue
        seen.add(label)
        unique_handles.append(handle)
        unique_labels.append(label)
    ax.legend(unique_handles, unique_labels, fontsize=7, loc="best")


def bbox_mae(prediction: dict[str, Any], group: str = "profile_bbox_final") -> float | None:
    bbox = ((prediction.get("geometry_prior") or {}).get(group) or {})
    errors = [
        float(item["abs_error"])
        for item in bbox.values()
        if isinstance(item, dict) and item.get("valid_gt") and item.get("abs_error") is not None
    ]
    return sum(errors) / len(errors) if errors else None


def curve_local_param_mae(prediction: dict[str, Any]) -> float | None:
    errors: list[float] = []
    for curve in prediction.get("profile_curves") or []:
        params = curve.get("params_local") or {}
        for item in params.values():
            if isinstance(item, dict) and item.get("valid_gt") and item.get("abs_error") is not None:
                errors.append(float(item["abs_error"]))
    return sum(errors) / len(errors) if errors else None


def curve_type_accuracy(prediction: dict[str, Any]) -> tuple[int, int]:
    correct = 0
    total = 0
    for curve in prediction.get("profile_curves") or []:
        if not curve.get("valid_gt"):
            continue
        report = curve.get("type") or {}
        if not isinstance(report, dict) or report.get("correct") is None:
            continue
        correct += int(bool(report.get("correct")))
        total += 1
    return correct, total


def count_line(prediction: dict[str, Any], key: str) -> str:
    report = (prediction.get("counts") or {}).get(key) or {}
    if not report:
        return f"{key}: n/a"
    correct = report.get("correct")
    mark = "ok" if correct is True else "bad" if correct is False else "n/a"
    return (
        f"{key}: pred={report.get('pred_count')} gt={report.get('gt_count')} "
        f"bin={report.get('pred_bin')}/{report.get('gt_bin')} {mark}"
    )


def diagnostic_lines(row: dict[str, Any], prediction: dict[str, Any]) -> list[str]:
    op = (prediction.get("labels") or {}).get("operation") or {}
    extent = (prediction.get("labels") or {}).get("extent_type") or {}
    action_type = (prediction.get("labels") or {}).get("action_type") or {}
    curve_correct, curve_total = curve_type_accuracy(prediction)
    bbox_final_mae = bbox_mae(prediction, "profile_bbox_final")
    bbox_prior_mae = bbox_mae(prediction, "profile_bbox_prior")
    curve_param_mae = curve_local_param_mae(prediction)
    lines = [
        f"transition_id: {prediction.get('transition_id') or row.get('transition_id')}",
        f"design_id: {row.get('design_id')}  step: {row.get('step_index')}",
        "",
        f"action_type: pred={action_type.get('pred')} gt={action_type.get('gt')} correct={action_type.get('correct')}",
        f"operation: pred={op.get('pred')} gt={op.get('gt')} correct={op.get('correct')} conf={format_number(op.get('confidence'))}",
        f"extent_type: pred={extent.get('pred')} gt={extent.get('gt')} correct={extent.get('correct')} conf={format_number(extent.get('confidence'))}",
        "",
        count_line(prediction, "profile_curve_count"),
        count_line(prediction, "profile_line_count"),
        count_line(prediction, "profile_circle_count"),
        count_line(prediction, "profile_arc_count"),
        count_line(prediction, "profile_outer_loop_count"),
        count_line(prediction, "profile_inner_loop_count"),
        count_line(prediction, "profile_count"),
        "",
        f"curve type accuracy: {curve_correct}/{curve_total} ({safe_ratio(curve_correct, curve_total)})",
        f"bbox local MAE prior: {format_number(bbox_prior_mae)}",
        f"bbox local MAE final: {format_number(bbox_final_mae)}",
        f"curve local param MAE: {format_number(curve_param_mae)}",
    ]
    return lines


def safe_ratio(numerator: int, denominator: int) -> str:
    if denominator <= 0:
        return "n/a"
    return f"{numerator / denominator:.3f}"


def format_number(value: Any) -> str:
    number = finite_float(value)
    if number is None:
        return "n/a"
    return f"{number:.4g}"


def render_row(
    *,
    row: dict[str, Any],
    prediction: dict[str, Any],
    out_dir: Path,
    max_curves: int,
) -> dict[str, Any]:
    transition_id = prediction.get("transition_id") or row["transition_id"]
    points = collect_plot_points(row, prediction, max_curves=max_curves)

    fig = plt.figure(figsize=(16, 11), dpi=150)
    title = (
        f"{transition_id} | op {label_value(prediction, 'operation', 'pred')} "
        f"/ gt {label_value(prediction, 'operation', 'gt')}"
    )
    fig.suptitle(title, fontsize=11)

    ax_pred = fig.add_subplot(2, 2, 1)
    setup_profile_axis(ax_pred, "Predicted local profile", points)
    draw_predicted_profile(ax_pred, prediction, max_curves=max_curves)
    add_legend(ax_pred)

    ax_gt = fig.add_subplot(2, 2, 2)
    setup_profile_axis(ax_gt, "Ground truth local profile", points)
    draw_gt_profile(ax_gt, row, max_curves=max_curves)
    add_legend(ax_gt)

    ax_overlay = fig.add_subplot(2, 2, 3)
    setup_profile_axis(ax_overlay, "Overlay: predicted vs GT", points)
    add_bbox(
        ax_overlay,
        bbox_from_report(prediction, "profile_bbox_final"),
        color=PRED_COLOR,
        label="pred bbox final",
        linestyle="-",
        linewidth=1.5,
    )
    add_bbox(
        ax_overlay,
        bbox_from_manifest(row),
        color=GT_COLOR,
        label="gt bbox",
        linestyle="-",
        linewidth=1.5,
    )
    draw_predicted_profile(ax_overlay, prediction, max_curves=max_curves, include_bbox=False)
    draw_gt_profile(ax_overlay, row, max_curves=max_curves, include_bbox=False)
    add_legend(ax_overlay)

    ax_text = fig.add_subplot(2, 2, 4)
    ax_text.axis("off")
    ax_text.text(
        0.0,
        1.0,
        "\n".join(diagnostic_lines(row, prediction)),
        ha="left",
        va="top",
        family="monospace",
        fontsize=8,
    )

    out_path = out_dir / f"{transition_id}.png"
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(out_path)
    plt.close(fig)

    curve_correct, curve_total = curve_type_accuracy(prediction)
    return {
        "transition_id": transition_id,
        "design_id": row.get("design_id"),
        "step_index": row.get("step_index"),
        "output_png": out_path.as_posix(),
        "operation": (prediction.get("labels") or {}).get("operation") or {},
        "extent_type": (prediction.get("labels") or {}).get("extent_type") or {},
        "profile_curve_count": (prediction.get("counts") or {}).get("profile_curve_count") or {},
        "curve_type_accuracy": {
            "correct": curve_correct,
            "count": curve_total,
            "accuracy": curve_correct / curve_total if curve_total else None,
        },
        "bbox_local_mae_prior": bbox_mae(prediction, "profile_bbox_prior"),
        "bbox_local_mae_final": bbox_mae(prediction, "profile_bbox_final"),
        "curve_local_param_mae": curve_local_param_mae(prediction),
    }


def pick_rows(
    *,
    manifest_rows: list[dict[str, Any]],
    prediction_map: dict[str, dict[str, Any]],
    transition_ids: list[str],
    limit: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    by_id = {str(row["transition_id"]): row for row in manifest_rows}
    if transition_ids:
        missing = [transition_id for transition_id in transition_ids if transition_id not in by_id]
        missing_predictions = [
            transition_id for transition_id in transition_ids if transition_id not in prediction_map
        ]
        if missing or missing_predictions:
            messages = []
            if missing:
                messages.append(f"missing manifest rows: {missing}")
            if missing_predictions:
                messages.append(f"missing predictions: {missing_predictions}")
            raise ValueError("; ".join(messages))
        return [by_id[transition_id] for transition_id in transition_ids]

    usable = [row for row in manifest_rows if str(row["transition_id"]) in prediction_map]
    if limit is not None and limit > 0 and len(usable) > limit:
        rng = random.Random(seed)
        return rng.sample(usable, limit)
    return usable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--transition-id",
        action="append",
        default=[],
        help="Specific transition id to render. Can be provided multiple times.",
    )
    parser.add_argument("--limit", type=int, default=20, help="Random sample size when no transition id is given.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-curves", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = load_jsonl(args.manifest)
    prediction_rows = load_jsonl(args.predictions_jsonl)
    prediction_map = {str(row["transition_id"]): row for row in prediction_rows}
    selected_rows = pick_rows(
        manifest_rows=manifest_rows,
        prediction_map=prediction_map,
        transition_ids=list(args.transition_id or []),
        limit=args.limit,
        seed=args.seed,
    )

    entries = []
    for row in selected_rows:
        transition_id = str(row["transition_id"])
        entries.append(
            render_row(
                row=row,
                prediction=prediction_map[transition_id],
                out_dir=args.out_dir,
                max_curves=max(1, int(args.max_curves)),
            )
        )

    summary = {
        "predictions_jsonl": args.predictions_jsonl.as_posix(),
        "manifest": args.manifest.as_posix(),
        "out_dir": args.out_dir.as_posix(),
        "num_rendered": len(entries),
        "entries": entries,
    }
    write_json(args.out_dir / "index.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
