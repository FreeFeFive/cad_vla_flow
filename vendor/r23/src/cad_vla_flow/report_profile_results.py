"""Render a strict causal Profile Flow rollout as readable Chinese Markdown."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import struct
from typing import Any

from cad_vla_flow.profile_geometry_contract import (
    PROFILE_ROLLOUT_SCHEMA,
    assert_runtime_profile_geometry_fsq_contract,
)
from cad_vla_flow.profile_geometry_fsq import ProfileGeometryFSQ


EXPECTED_ROLLOUT_SCHEMA = PROFILE_ROLLOUT_SCHEMA
EXPECTED_FSQ_AUDIT_SCHEMA = "cad_vla_flow.profile_geometry_fsq_sparse_audit.v1"
EXPECTED_FSQ_PROVENANCE_SCHEMA = "cad_vla_flow.profile_geometry_fsq_provenance.v1"
PROFILE_GEOMETRY_SLOT_NAMES = (
    "shared_vertex_u",
    "shared_vertex_v",
    "typed_auxiliary_u",
    "typed_auxiliary_v",
    "positive_circle_radius",
)
FLOAT32_EPSILON = 2.0**-23


def _float32(value: float) -> float:
    """Round a finite Python float exactly as rollout JSON's float32 tensor."""

    return struct.unpack("<f", struct.pack("<f", value))[0]


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _metric(record: Mapping[str, Any], key: str) -> Any:
    return ((record.get("execution") or {}).get("metrics") or {}).get(key)


def _mapping(value: object, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be an object")
    return value


def _finite(value: object, *, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path} must be a finite number")
    return result


def _positive_integer(value: object, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{path} must be a positive integer")
    return int(value)


def _sha256(value: object, *, path: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{path} must be a lowercase SHA-256")
    return value


def _parallel_sequence(
    payload: Mapping[str, Any],
    name: str,
    *,
    count: int,
    path: str,
) -> Sequence[Any]:
    value = payload.get(name)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != count
    ):
        raise ValueError(f"{path}.{name} must have exactly {count} entries")
    return value


def _decode_profile_scalar(
    fsq: ProfileGeometryFSQ,
    *,
    code: int,
    residual_unit: float,
    slot: int,
) -> float:
    local = (residual_unit + 1.0) * 0.5
    unit = (float(code) + local) / float(fsq.bin_count)
    argument = unit
    if fsq.slot_kinds[slot] == "signed":
        argument = 2.0 * unit - 1.0
    return math.sinh(argument * fsq.asinh_max)


def _fsq_cell(
    fsq: ProfileGeometryFSQ,
    *,
    code: int,
    slot: int,
) -> tuple[float, float, float]:
    values = []
    for offset in (0.0, 0.5, 1.0):
        unit = (float(code) + offset) / float(fsq.bin_count)
        argument = unit
        if fsq.slot_kinds[slot] == "signed":
            argument = 2.0 * unit - 1.0
        values.append(math.sinh(argument * fsq.asinh_max))
    return values[0], values[1], values[2]


def _provenance(candidate: Mapping[str, Any], *, path: str) -> Mapping[str, Any]:
    direct = candidate.get("profile_geometry_fsq_provenance")
    compiled = candidate.get("compiled_action")
    compiled_provenance: object = None
    if isinstance(compiled, Mapping):
        diagnostics = compiled.get("diagnostics")
        if isinstance(diagnostics, Mapping):
            compiled_provenance = diagnostics.get("profile_geometry_fsq_provenance")
    if direct is not None and compiled_provenance is not None:
        if direct != compiled_provenance:
            raise ValueError(
                f"{path} direct and compiler Profile FSQ provenance differ"
            )
    value = direct if direct is not None else compiled_provenance
    result = _mapping(value, path=f"{path}.profile_geometry_fsq_provenance")
    if result.get("schema") != EXPECTED_FSQ_PROVENANCE_SCHEMA:
        raise ValueError(f"{path} has an unsupported Profile FSQ provenance")
    if result.get("reencode_codes_match") is not True:
        raise ValueError(f"{path} Profile geometry does not re-encode to its codes")
    if result.get("raw_absolute_geometry_fallback_used") is not False:
        raise ValueError(f"{path} used forbidden raw absolute Profile geometry")
    if result.get("verified") is not True:
        raise ValueError(f"{path} Profile FSQ compiler binding is not verified")
    return result


def _sparse_rows(
    payload: Mapping[str, Any],
    *,
    count: int,
    path: str,
) -> list[dict[str, Any]]:
    compact = payload.get("sparse_active_payload")
    if compact is not None:
        if (
            not isinstance(compact, Sequence)
            or isinstance(compact, (str, bytes, bytearray))
            or len(compact) != count
        ):
            raise ValueError(f"{path}.sparse_active_payload must have {count} entries")
        rows: list[dict[str, Any]] = []
        for index, raw_row in enumerate(compact):
            row = _mapping(raw_row, path=f"{path}.sparse_active_payload[{index}]")
            interval = row.get("interval", row.get("cell"))
            rows.append(
                {
                    "index": row.get("path", row.get("index")),
                    "code": row.get("code"),
                    "residual_latent": row.get("residual_latent"),
                    "residual_unit": row.get("residual_unit", row.get("residual")),
                    "interval": interval,
                }
            )
        return rows

    indices = _parallel_sequence(payload, "active_indices", count=count, path=path)
    codes = _parallel_sequence(payload, "codes", count=count, path=path)
    residual_latent = _parallel_sequence(
        payload, "residual_latent", count=count, path=path
    )
    residual_unit = _parallel_sequence(payload, "residual_unit", count=count, path=path)
    intervals = _parallel_sequence(payload, "intervals", count=count, path=path)
    return [
        {
            "index": indices[index],
            "code": codes[index],
            "residual_latent": residual_latent[index],
            "residual_unit": residual_unit[index],
            "interval": intervals[index],
        }
        for index in range(count)
    ]


def _profile_geometry_fsq(
    report: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    fsq: ProfileGeometryFSQ,
    contract_sha256: str,
    profile_scale: float,
) -> dict[str, Any]:
    candidate_id = _fmt(candidate.get("candidate_id"))
    path = f"candidates[{candidate_id}]"
    direct = candidate.get("profile_geometry_fsq")
    audit = candidate.get("profile_geometry_fsq_audit")
    if direct is not None and audit is not None and direct != audit:
        raise ValueError(f"{path} has conflicting Profile geometry FSQ payloads")
    payload = _mapping(
        direct if direct is not None else audit,
        path=f"{path}.profile_geometry_fsq",
    )
    if payload.get("schema") != EXPECTED_FSQ_AUDIT_SCHEMA:
        raise ValueError(f"{path} has an unsupported Profile geometry FSQ audit")
    if payload.get("contract_sha256") != contract_sha256:
        raise ValueError(f"{path} Profile geometry FSQ digest differs")
    if payload.get("raw_absolute_geometry_fallback_used") is not False:
        raise ValueError(f"{path} used forbidden raw absolute Profile geometry")

    topology_logp = _finite(
        payload.get(
            "topology_log_probability",
            candidate.get("profile_topology_log_probability"),
        ),
        path=f"{path}.topology_log_probability",
    )
    code_logp = _finite(
        payload.get(
            "code_log_probability",
            candidate.get("profile_geometry_fsq_log_probability"),
        ),
        path=f"{path}.code_log_probability",
    )
    total_logp = _finite(
        payload.get(
            "total_profile_log_probability",
            candidate.get("profile_log_probability"),
        ),
        path=f"{path}.total_profile_log_probability",
    )
    if not math.isclose(
        total_logp, topology_logp + code_logp, rel_tol=1.0e-6, abs_tol=1.0e-5
    ):
        raise ValueError(
            f"{path} total Profile log probability must count topology and "
            "geometry FSQ exactly once"
        )

    count = _positive_integer(
        payload.get("active_code_count", payload.get("active_scalar_count")),
        path=f"{path}.active_code_count",
    )
    provenance = _provenance(candidate, path=path)
    if provenance.get("contract_sha256") != contract_sha256:
        raise ValueError(f"{path} compiler provenance uses another FSQ contract")
    if provenance.get("active_code_count") != count:
        raise ValueError(f"{path} audit and compiler active-code counts differ")
    binding = _sha256(
        candidate.get("profile_geometry_fsq_binding_sha256"),
        path=f"{path}.profile_geometry_fsq_binding_sha256",
    )
    if provenance.get("binding_sha256") != binding:
        raise ValueError(f"{path} compiler binding digest differs")

    rows = _sparse_rows(payload, count=count, path=path)
    seen_paths: set[tuple[int, int, int, int]] = set()
    validated_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        row_path = f"{path}.sparse_active_payload[{row_index}]"
        raw_index = row["index"]
        if (
            not isinstance(raw_index, Sequence)
            or isinstance(raw_index, (str, bytes, bytearray))
            or len(raw_index) != 4
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in raw_index
            )
        ):
            raise ValueError(f"{row_path}.path must be four nonnegative integers")
        index_tuple = tuple(int(value) for value in raw_index)
        if index_tuple in seen_paths:
            raise ValueError(f"{row_path}.path duplicates another active scalar")
        seen_paths.add(index_tuple)
        slot = index_tuple[3]
        if slot >= len(PROFILE_GEOMETRY_SLOT_NAMES):
            raise ValueError(f"{row_path}.path has an unknown Profile slot")

        code = row["code"]
        if (
            isinstance(code, bool)
            or not isinstance(code, int)
            or not 0 <= code < fsq.bin_count
        ):
            raise ValueError(f"{row_path}.code lies outside the FSQ codebook")
        residual_unit = _finite(row["residual_unit"], path=f"{row_path}.residual_unit")
        residual_latent = _finite(
            row["residual_latent"], path=f"{row_path}.residual_latent"
        )
        if abs(residual_unit) > 1.0:
            raise ValueError(f"{row_path}.residual_unit lies outside [-1, 1]")
        maximum_latent_float32 = _float32(fsq.maximum_latent)
        if abs(residual_latent) > maximum_latent_float32:
            raise ValueError(f"{row_path}.residual_latent exceeds its contract")
        # Rollout serializes both tensors as float32.  Inverting residual_unit
        # with atanh is ill-conditioned near |unit|=1, where one float32 ULP
        # can become a much larger latent error.  Validate the formal forward
        # relation instead.  Eight float32 ULPs cover CPU/CUDA tanh rounding
        # while remaining strict enough to reject a material payload change.
        decoded_contracted = math.tanh(residual_latent)
        recorded_contracted = fsq.latent_contraction * residual_unit
        consistency_tolerance = 8.0 * FLOAT32_EPSILON * max(
            1.0,
            abs(decoded_contracted),
            abs(recorded_contracted),
        )
        if abs(decoded_contracted - recorded_contracted) > consistency_tolerance:
            raise ValueError(
                f"{row_path}.residual_latent does not decode to residual_unit"
            )
        if code < fsq.bin_count - 1 and residual_unit >= 1.0:
            raise ValueError(
                f"{row_path} non-final upper boundary belongs to the next code"
            )

        interval = row["interval"]
        if (
            not isinstance(interval, Sequence)
            or isinstance(interval, (str, bytes, bytearray))
            or len(interval) != 3
        ):
            raise ValueError(f"{row_path}.interval must be [lower, center, upper]")
        actual_cell = tuple(
            _finite(value, path=f"{row_path}.interval[{position}]")
            for position, value in enumerate(interval)
        )
        expected_cell = _fsq_cell(fsq, code=code, slot=slot)
        for actual, expected in zip(actual_cell, expected_cell, strict=True):
            if not math.isclose(actual, expected, rel_tol=2.0e-6, abs_tol=2.0e-6):
                raise ValueError(f"{row_path}.interval differs from its FSQ code")
        decoded = _decode_profile_scalar(
            fsq, code=code, residual_unit=residual_unit, slot=slot
        )
        if not (actual_cell[0] - 2.0e-6 <= decoded <= actual_cell[2] + 2.0e-6):
            raise ValueError(f"{row_path} decoded scalar lies outside its cell")
        validated_rows.append(
            {
                "path": index_tuple,
                "slot_name": PROFILE_GEOMETRY_SLOT_NAMES[slot],
                "code": code,
                "interval": actual_cell,
                "residual_unit": residual_unit,
                "residual_latent": residual_latent,
                "decoded_normalized": decoded,
                "decoded_mm": decoded * profile_scale,
            }
        )

    return {
        "candidate_id": candidate_id,
        "topology_logp": topology_logp,
        "code_logp": code_logp,
        "total_logp": total_logp,
        "active_code_count": count,
        "contract_sha256": contract_sha256,
        "binding_sha256": binding,
        "reencode_codes_match": True,
        "raw_absolute_geometry_fallback_used": False,
        "rows": validated_rows,
    }


def render_report(report: dict[str, Any]) -> str:
    if report.get("schema") != EXPECTED_ROLLOUT_SCHEMA:
        raise ValueError(
            "Profile result reporter requires the causal rollout schema "
            f"{EXPECTED_ROLLOUT_SCHEMA!r}, got {report.get('schema')!r}"
        )
    contract = report.get("profile_geometry_fsq_contract")
    contract_sha256 = report.get("profile_geometry_fsq_contract_sha256")
    assert_runtime_profile_geometry_fsq_contract(
        contract,
        contract_sha256,
        label="rollout report",
    )
    fsq = ProfileGeometryFSQ.from_dict(
        _mapping(contract, path="profile_geometry_fsq_contract")
    )
    if report.get("raw_absolute_profile_geometry_fallback_used") is not False:
        raise ValueError(
            "rollout report must prove raw absolute Profile geometry fallback=false"
        )
    contract_digest = _sha256(
        contract_sha256, path="profile_geometry_fsq_contract_sha256"
    )
    normalization = _mapping(
        report.get("profile_normalization_contract"),
        path="profile_normalization_contract",
    )
    profile_scale = _finite(
        normalization.get("profile_scale"),
        path="profile_normalization_contract.profile_scale",
    )
    if profile_scale <= 0.0:
        raise ValueError(
            "profile_normalization_contract.profile_scale must be positive"
        )

    candidates_value = report.get("candidates")
    if not isinstance(candidates_value, list) or not candidates_value:
        raise ValueError("rollout report must contain at least one candidate")
    candidates = [
        _mapping(candidate, path=f"candidates[{index}]")
        for index, candidate in enumerate(candidates_value)
    ]
    geometry_fsq = [
        _profile_geometry_fsq(
            report,
            candidate,
            fsq=fsq,
            contract_sha256=contract_digest,
            profile_scale=profile_scale,
        )
        for candidate in candidates
    ]

    target = report.get("target_action_schema") or {}
    replacement = report.get("training_target_curve_replacement") or {}
    internal_order = report.get("profile_internal_causal_order")
    if not isinstance(internal_order, list) or not internal_order:
        raise ValueError("rollout report omits profile_internal_causal_order")
    lines = [
        "# CAD Causal Profile Flow 单步结果",
        "",
        f"- 状态：`{_fmt(report.get('status'))}`",
        f"- 样本：`{_fmt(report.get('sample_id'))}`",
        f"- 比较对象：`{_fmt(report.get('comparison_target'))}`",
        f"- 总体推理顺序：`{' → '.join(report.get('causal_order') or [])}`",
        f"- Profile 内部顺序：`{' → '.join(internal_order)}`",
        f"- 选中候选：`{_fmt(report.get('selected_candidate_id'))}`",
        f"- Profile geometry FSQ：`{fsq.bin_count} bins / 5 typed slots`",
        f"- Profile FSQ contract：`{contract_digest}`",
        "- Skeleton prior 用于最终排序：`否`",
        "- 完整动作 verifier 用于预执行排序：`是`",
        "- 推理时原始绝对 Profile 几何 fallback：`否`",
        "- 训练目标 NURBS 显式替换数：`{}`".format(
            _fmt(replacement.get("replacement_count", 0))
        ),
        "",
        "## 动作、距离 FSQ 与精确参数",
        "",
        "| 候选 | Operation | Pointer | Extent | Direction | FSQ code | 区间/mm | residual | 精确距离/mm | 与 GT 差/mm | 预测 Goal-progress MSE |",
        "|---|---|---|---|---|---:|---|---:|---:|---:|---:|",
        (
            "| GT | {operation} | {pointer} | {extent} | {direction} | "
            "{code} | — | — | {distance} | 0 | — |"
        ).format(
            operation=_fmt(target.get("operation")),
            pointer=_fmt(target.get("pointer")),
            extent=_fmt(target.get("extent_type")),
            direction=_fmt(target.get("direction")),
            code=_fmt(target.get("ordered_fsq_code")),
            distance=_fmt(target.get("signed_distance_mm")),
        ),
    ]
    gt_distance = target.get("signed_distance_mm")
    for candidate in candidates:
        action = candidate.get("action_schema") or {}
        parameters = action.get("parameters") or {}
        distance_fsq = parameters.get("ordered_fsq") or {}
        interval = distance_fsq.get("interval_mm_magnitude") or {}
        distance = parameters.get("signed_distance_mm")
        difference = (
            float(distance) - float(gt_distance)
            if distance is not None and gt_distance is not None
            else None
        )
        interval_text = (
            "[{lower}, {upper}{close}".format(
                lower=_fmt(interval.get("lower_inclusive")),
                upper=_fmt(interval.get("upper")),
                close="]"
                if (distance_fsq.get("interval_ratio") or {}).get("upper_inclusive")
                else ")",
            )
            if interval
            else "—"
        )
        lines.append(
            "| {candidate} | {operation} | {pointer} | {extent} | "
            "{direction} | {code} | {interval} | {residual} | {distance} | "
            "{difference} | {state} |".format(
                candidate=_fmt(candidate.get("candidate_id")),
                operation=_fmt(action.get("operation")),
                pointer=_fmt(action.get("pointer")),
                extent=_fmt(action.get("extent_type")),
                direction=_fmt(action.get("direction")),
                code=_fmt(distance_fsq.get("code")),
                interval=interval_text,
                residual=_fmt(parameters.get("within_bin_residual_unit")),
                distance=_fmt(distance),
                difference=_fmt(difference),
                state=_fmt(candidate.get("full_state_goal_mse")),
            )
        )

    lines.extend(
        [
            "",
            "## Profile Geometry FSQ",
            "",
            "> 这里的 code 只选中一个粗粒度几何 cell；continuous residual 决定 cell 内的位置；最终解码值才是送入 Profile/CAD 编译器的连续几何。下表只列有效标量，不输出任何 padded tensor。",
            "",
            "| 候选 | Topology logP | Geometry-code logP | Profile total logP | 有效 code 数 | 重编码一致 | 原始几何 fallback | 编译器绑定 |",
            "|---|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for item in geometry_fsq:
        lines.append(
            "| {candidate} | {topology} | {code} | {total} | {count} | "
            "{reencode} | {fallback} | `{binding}` |".format(
                candidate=_fmt(item["candidate_id"]),
                topology=_fmt(item["topology_logp"]),
                code=_fmt(item["code_logp"]),
                total=_fmt(item["total_logp"]),
                count=_fmt(item["active_code_count"]),
                reencode=_fmt(item["reencode_codes_match"]),
                fallback=_fmt(item["raw_absolute_geometry_fallback_used"]),
                binding=str(item["binding_sha256"])[:12] + "…",
            )
        )
    for item in geometry_fsq:
        lines.extend(
            [
                "",
                f"### {_fmt(item['candidate_id'])}：有效 Profile 几何标量",
                "",
                "| 路径 [P/L/C/S] | 槽语义 | FSQ code | 粗格 [lower, center, upper]（归一化） | cell 内 residual | residual atanh | 最终解码（归一化） | 最终解码/mm |",
                "|---|---|---:|---|---:|---:|---:|---:|",
            ]
        )
        for row in item["rows"]:
            lower, center, upper = row["interval"]
            closing = "]" if row["code"] == fsq.bin_count - 1 else ")"
            cell = f"[{_fmt(lower)}, {_fmt(center)}, {_fmt(upper)}{closing}"
            lines.append(
                "| {path} | {slot} | {code} | {cell} | {unit} | {latent} | "
                "{decoded} | {decoded_mm} |".format(
                    path="/".join(str(value) for value in row["path"]),
                    slot=_fmt(row["slot_name"]),
                    code=_fmt(row["code"]),
                    cell=cell,
                    unit=_fmt(row["residual_unit"]),
                    latent=_fmt(row["residual_latent"]),
                    decoded=_fmt(row["decoded_normalized"]),
                    decoded_mm=_fmt(row["decoded_mm"]),
                )
            )

    lines.extend(
        [
            "",
            "## Profile 与真实下一步几何",
            "",
            "| 候选 | Profiles | Loops | Curves | 编译 | FreeCAD | Solid valid | Chamfer norm ↓ | F-score@2% ↑ | Volume error ↓ | Area error ↓ | SymDiff/change ↓ | 失败原因 |",
            "|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for candidate in candidates:
        diagnostics = candidate.get("profile_diagnostics") or {}
        execution = candidate.get("execution") or {}
        error = (
            candidate.get("error")
            or execution.get("error")
            or ",".join(candidate.get("next_step_quality_failures") or [])
        )
        lines.append(
            "| {candidate} | {profiles} | {loops} | {curves} | {compiled} | "
            "{executed} | {valid} | {chamfer} | {fscore} | {volume} | {area} | "
            "{symmetric} | {error} |".format(
                candidate=_fmt(candidate.get("candidate_id")),
                profiles=_fmt(diagnostics.get("profile_count")),
                loops=_fmt(diagnostics.get("loop_count")),
                curves=_fmt(diagnostics.get("curve_count")),
                compiled=_fmt(bool(candidate.get("compiled_action"))),
                executed=_fmt(bool(execution.get("executed"))),
                valid=_fmt(bool(execution.get("solid_valid"))),
                chamfer=_fmt(_metric(candidate, "point_chamfer_norm")),
                fscore=_fmt(_metric(candidate, "point_fscore_2pct")),
                volume=_fmt(_metric(candidate, "volume_rel_error")),
                area=_fmt(_metric(candidate, "area_rel_error")),
                symmetric=_fmt(
                    _metric(candidate, "kernel_symmetric_difference_rel_change")
                ),
                error=_fmt(error),
            )
        )
    lines.extend(
        [
            "",
            "> CAD 几何指标与最终质量门均以真实单步 `surrogate_next.step` 为目标；Goal-progress MSE 只用于完整动作生成后的预执行排序。最终 goal 同时参与条件编码，但 Profile、FSQ 或 CAD 执行失败时不会使用 GT、primitive 或原始绝对几何回退。",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    markdown = render_report(report)
    output = args.output or args.report.with_suffix(".md")
    output.write_text(markdown + "\n", encoding="utf-8")
    print(markdown)
    print(f"\nMARKDOWN={output.resolve().as_posix()}")


if __name__ == "__main__":
    main()
