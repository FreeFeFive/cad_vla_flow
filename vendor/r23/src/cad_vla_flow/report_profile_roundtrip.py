"""Print a compact, stage-by-stage GT Profile round-trip audit table."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROUNDTRIP_SCHEMA = "cad_vla_flow.profile_gt_roundtrip.v7"

STAGE_ORDER = (
    "native_asset_exact_distance",
    "pointer_reframe_exact_distance",
    "tensor_roundtrip_exact_distance",
    "tensor_roundtrip_model_float32_distance",
    "profile_fsq_roundtrip_model_float32_distance",
    "tensor_roundtrip_legacy_python_promoted_distance",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--require-pass", action="store_true")
    return parser.parse_args()


def _text(value: Any, *, width: int | None = None) -> str:
    if value is None:
        result = "-"
    elif isinstance(value, bool):
        result = "Y" if value else "N"
    else:
        result = str(value)
    return result if width is None else result[:width]


def _number(value: Any, *, percent: bool = False) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    if percent:
        return f"{100.0 * number:.6f}%"
    return f"{number:.9g}"


def render_report(report: dict[str, Any]) -> str:
    schema = report.get("schema")
    lines = [
        f"STATUS        : {_text(report.get('status'))}",
        f"SCHEMA        : {_text(schema)}",
        f"TRANSITION_ID : {_text(report.get('transition_id'))}",
    ]
    normalization = report.get("profile_normalization_contract") or {}
    tick_contract = report.get("canonical_tick_contract") or {}
    quantization = tick_contract.get("contract") or {}
    tick_resolution = quantization.get("tick") or {}
    tick_rounding = quantization.get("rounding") or {}
    tick_stages = tick_contract.get("stages") or {}
    lines.extend([
        "PROFILE SCALE : "
        f"point={_number(normalization.get('point_scale'))}, "
        f"profile={_number(normalization.get('profile_scale'))}, "
        f"shared={_text(normalization.get('shared_scale'))}, "
        f"policy={_text(normalization.get('policy'))}",
        "CAD TICKS     : "
        f"contract={_text(quantization.get('contract_id'))}, "
        f"ticks_per_mm={_text(tick_resolution.get('ticks_per_mm'))}, "
        f"rounding={_text(tick_rounding.get('mode'))}, "
        f"formal={_text(tick_contract.get('formal_stage'))}",
        "",
        (
            "STAGE                                      RUN VALID "
            "TICK AREA_ERR    VOL_ERR     KERNEL_REL   BODY      FACE      EDGE      ERROR"
        ),
        "-" * 136,
    ])
    stages = report.get("diagnostic_stages") or {}
    ordered_names = [name for name in STAGE_ORDER if name in stages]
    ordered_names.extend(sorted(set(stages) - set(ordered_names)))
    for name in ordered_names:
        stage = stages.get(name) or {}
        metrics = stage.get("metrics") or {}
        body = (
            f"{_text(metrics.get('serialized_result_body_count'))}/"
            f"{_text(metrics.get('serialized_target_body_count'))}"
        )
        face = (
            f"{_text(metrics.get('serialized_result_face_count'))}/"
            f"{_text(metrics.get('serialized_target_face_count'))}"
        )
        edge = (
            f"{_text(metrics.get('serialized_result_edge_count'))}/"
            f"{_text(metrics.get('serialized_target_edge_count'))}"
        )
        error = stage.get("error") or metrics.get("kernel_metric_error") or "-"
        if name == tick_contract.get("reference_stage"):
            tick = "REF"
        elif name in tick_stages:
            tick_stage = tick_stages.get(name) or {}
            tick = _text(
                tick_stage.get("matches_reference_payload") is True
                and tick_stage.get("matches_reference_sha256") is True
            )
        else:
            tick = "-"
        lines.append(
            f"{name:42} "
            f"{_text(stage.get('executed')):>3} "
            f"{_text(stage.get('solid_valid')):>5} "
            f"{tick:>4} "
            f"{_number(metrics.get('area_rel_error'), percent=True):>11} "
            f"{_number(metrics.get('volume_rel_error'), percent=True):>11} "
            f"{_number(metrics.get('kernel_symmetric_difference_rel_change')):>12} "
            f"{body:>9} {face:>9} {edge:>9} "
            f"{_text(error, width=80)}"
        )
    topology = report.get("serialized_topology_contract") or {}
    distance = report.get("distance_contract") or {}
    geometry_fsq = report.get("profile_geometry_fsq") or {}
    lines.extend([
        "",
        "FORMAL TOPOLOGY: "
        f"match={_text(topology.get('match'))}, "
        f"body={_text(topology.get('result_body_count'))}/"
        f"{_text(topology.get('target_body_count'))}, "
        f"face={_text(topology.get('result_face_count'))}/"
        f"{_text(topology.get('target_face_count'))}, "
        f"edge={_text(topology.get('result_edge_count'))}/"
        f"{_text(topology.get('target_edge_count'))}",
        "FORMAL TICKS   : "
        f"match={_text(tick_contract.get('match'))}, "
        f"reference={_text(tick_contract.get('reference_stage'))}, "
        f"sha256={_text(tick_contract.get('reference_sha256'))}",
        "PROFILE FSQ    : "
        f"codes={_text(geometry_fsq.get('active_code_count'))}, "
        f"reencode={_text(geometry_fsq.get('reencode_codes_match'))}, "
        "max_norm_error="
        f"{_number(geometry_fsq.get('max_abs_normalized_reconstruction_error'))}, "
        f"fallback={_text(geometry_fsq.get('raw_absolute_geometry_fallback_used'))}, "
        f"sha256={_text(geometry_fsq.get('contract_sha256'))}",
        "DISTANCE: "
        f"exact={_number(distance.get('exact_cad_signed_distance_mm'))} mm, "
        f"tensor={_number(distance.get('model_reconstructed_distance_mm'))} mm, "
        "legacy_python="
        f"{_number(distance.get('legacy_python_promoted_distance_mm'))} mm",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    report = json.loads(args.report.resolve().read_text(encoding="utf-8"))
    if report.get("schema") != ROUNDTRIP_SCHEMA:
        raise SystemExit(
            f"unsupported round-trip report schema {report.get('schema')!r}; "
            f"expected {ROUNDTRIP_SCHEMA!r}"
        )
    print(render_report(report))
    if args.require_pass and report.get("status") != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
