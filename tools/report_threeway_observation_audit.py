#!/usr/bin/env python3
"""Report a completed three-way audit using its saved JSON evidence only."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import statistics


ARMS = ("A", "B", "C")
DISCRETE_FIELDS = (
    "operation", "pointer", "extent", "direction", "profile_count", "loop_count",
    "curve_count", "curve_type", "loop_is_outer", "curve_normal_sign",
    "profile_codes", "distance_code", "profile_active_mask",
)
MODULES = (
    "operation", "pointer", "extent", "direction", "feature_skeleton", "skeleton", "topology",
    "profile_codes_with_topology", "distance_code", "whole_action_discrete",
)
CONTINUOUS_FIELDS = (
    "profile_values", "distance_mm", "profile_residual_latent", "distance_residual_latent",
)
ERROR_FIELDS = (
    "profile_final_mae_mm", "profile_final_max_error_mm", "distance_final_error_mm",
)
CONTROL_NAMES = ("B_original_goal_sample", "B_original_both_point_samples")
KERNEL_CHECKS = {"kernel_metric_available", "kernel_symmetric_difference_rel_change"}


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def finite(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def rate(values: list, total: int) -> dict:
    known = [value for value in values if isinstance(value, bool)]
    correct = sum(value is True for value in known)
    return {"correct": correct, "denominator": len(known), "unavailable": total - len(known),
            "rate": correct / len(known) if known else None,
            "all_attempted_denominator": total,
            "rate_over_all_attempted": correct / total if total else None}


def numeric_summary(values: list) -> dict:
    numbers = [value for value in values if finite(value)]
    return {"denominator": len(numbers), "mean": statistics.mean(numbers) if numbers else None,
            "median": statistics.median(numbers) if numbers else None,
            "min": min(numbers) if numbers else None, "max": max(numbers) if numbers else None}


def metrics(row: dict) -> dict:
    return row.get("metrics") or row.get("task_metrics") or {}


def discrete(row: dict) -> dict:
    result = dict(metrics(row).get("discrete") or {})
    if isinstance(row.get("operation_correct"), bool):
        result["operation"] = row["operation_correct"]
    return result


def exact_discrete(row: dict) -> dict:
    """Use one UV frame for the paired action view, preserving raw evidence."""
    result = discrete(row)
    if row.get("arm") not in ARMS:
        return result  # Saved controls already use the remapped exact-frame target.
    predicted = (row.get("prediction") or {}).get("pointer")
    target = (row.get("gt") or {}).get("pointer")
    exact = (predicted == target if isinstance(predicted, int) and not isinstance(predicted, bool)
             and isinstance(target, int) and not isinstance(target, bool) else None)
    result["pointer"] = exact
    for key in ("feature_skeleton", "skeleton", "whole_action_discrete"):
        original = result.get(key)
        result[key] = original and exact if isinstance(original, bool) and isinstance(exact, bool) else None
    return result


def practical(row: dict) -> bool:
    checks = ((row.get("cad") or {}).get("quality") or {}).get("checks") or {}
    retained = [value for key, value in checks.items() if key not in KERNEL_CHECKS]
    return (row.get("executed") is True and row.get("solid_valid") is True
            and bool(retained) and all(value is True for value in retained))


def flatten(value):
    if isinstance(value, list):
        for item in value:
            yield from flatten(item)
    else:
        yield value


def max_delta(left, right) -> float | None:
    """Compare saved numeric arrays without conflating missing or shaped values."""
    if isinstance(left, list) or isinstance(right, list):
        if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
            return None
        values = [max_delta(a, b) for a, b in zip(left, right)]
        return max(values, default=0.0) if all(value is not None for value in values) else None
    return abs(left - right) if finite(left) and finite(right) else None


def predictions(left: dict | None, right: dict | None) -> dict:
    left, right = left or {}, right or {}
    matches = {key: left[key] == right[key] if key in left and key in right else None
               for key in DISCRETE_FIELDS}
    complete = (all(value is True for value in matches.values())
                if all(isinstance(value, bool) for value in matches.values()) else None)
    return {"complete_discrete_equal": complete, "discrete": matches,
            "continuous_max_abs_delta": {
                key: max_delta(left.get(key), right.get(key)) for key in CONTINUOUS_FIELDS}}


def prediction_summary(rows: list[dict], total: int) -> dict:
    return {
        "complete_discrete_equal": rate([row["complete_discrete_equal"] for row in rows], total),
        "discrete_fields": {key: rate([row["discrete"][key] for row in rows], total)
                            for key in DISCRETE_FIELDS},
        "continuous_max_abs_delta": {
            key: numeric_summary([row["continuous_max_abs_delta"][key] for row in rows])
            for key in CONTINUOUS_FIELDS},
    }


def parameter_summary(rows: list[dict]) -> dict:
    eligible = [row for row in rows
                if (metrics(row).get("tolerance") or {}).get("same_support_frame") is True
                and discrete(row).get("topology") is True]
    result = {"gate": "same_support_frame == true and topology == true",
              "eligible": len(eligible), "all_attempted": len(rows),
              "interpretation": "conditional numeric errors; not autonomous action or CAD success"}
    for key in ERROR_FIELDS:
        values = [(metrics(row).get("physical") or {}).get(key) for row in eligible]
        valid = [value for value in values if finite(value) and value >= 0]
        result[key] = {**numeric_summary(valid),
                       "unavailable_within_gate": len(eligible) - len(valid)}
    result["thresholds_mm"] = {}
    for threshold in (0.5, 1.0, 2.0, 3.0):
        profile, distance, joint = [], [], []
        for row in eligible:
            physical = metrics(row).get("physical") or {}
            p, d = physical.get(ERROR_FIELDS[1]), physical.get(ERROR_FIELDS[2])
            p_valid, d_valid = finite(p) and p >= 0, finite(d) and d >= 0
            profile.append(p <= threshold if p_valid else None)
            distance.append(d <= threshold if d_valid else None)
            joint.append(p <= threshold and d <= threshold if p_valid and d_valid else None)
        result["thresholds_mm"][str(threshold)] = {
            name: rate(values, len(rows)) for name, values in
            (("profile_max", profile), ("signed_distance", distance), ("joint_numeric", joint))}
    return result


def arm_summary(rows: list[dict]) -> dict:
    total = len(rows)
    supports = [row.get("support") or {} for row in rows]
    plane_values = [support.get("same_infinite_plane_0_001mm")
                    if support.get("available") is True else None for support in supports]
    frame = [(metrics(row).get("tolerance") or {}).get("same_support_frame") for row in rows]
    tolerance_names = sorted({key for row in rows for key in (metrics(row).get("tolerance") or {})
                              if key != "same_support_frame"})
    masks = [(row.get("gt") or {}).get("pointer_positive_mask") for row in rows]
    positive_counts = [sum(value is True for value in flatten(mask))
                       for mask in masks if isinstance(mask, list)]
    return {
        "attempted": total, "metrics_comparable": sum(bool(metrics(row)) for row in rows),
        "executed": rate([row.get("executed") for row in rows], total),
        "solid_valid": rate([row.get("solid_valid") for row in rows], total),
        "strict": rate([row.get("strict_success") for row in rows], total),
        "practical": rate([practical(row) for row in rows], total),
        "physical_support_plane": rate(plane_values, total),
        "physical_support_definition": "offset <= 0.001 mm and 1 - abs(normal cosine) <= 1e-6; infinite plane only",
        "modules": {name: rate([exact_discrete(row).get(name) for row in rows], total) for name in MODULES},
        "modules_raw": {name: rate([discrete(row).get(name) for row in rows], total) for name in MODULES},
        "module_comparison_policy": "exact pointer UV frame; raw feature_skeleton/skeleton/whole_action gated by predicted pointer == encoded GT pointer",
        "same_support_frame": {"true": sum(value is True for value in frame),
                               "false": sum(value is False for value in frame),
                               "unavailable": sum(not isinstance(value, bool) for value in frame)},
        "original_compare_tolerance": {
            name: rate([(metrics(row).get("tolerance") or {}).get(name) for row in rows], total)
            for name in tolerance_names},
        "pointer_positive_counts": {"available": len(positive_counts),
            "histogram": dict(sorted(Counter(map(str, positive_counts)).items())),
            "multi_positive_case_ids": [row["trajectory_id"] for row, mask in zip(rows, masks)
                                        if isinstance(mask, list)
                                        and sum(value is True for value in flatten(mask)) > 1]},
        "parameters_mm": parameter_summary(rows),
        "errors": [{"trajectory_id": row["trajectory_id"], "error": row["error"]}
                   for row in rows if row.get("error")],
    }


def paired_strict(indexed: dict) -> dict:
    result = {}
    for left, right in combinations(ARMS, 2):
        groups = {key: [] for key in ("both_pass", "left_only", "right_only", "both_fail", "unavailable")}
        for trajectory, arms in indexed.items():
            a, b = arms[left].get("strict_success"), arms[right].get("strict_success")
            name = ("unavailable" if not isinstance(a, bool) or not isinstance(b, bool) else
                    "both_pass" if a and b else "left_only" if a else "right_only" if b else "both_fail")
            groups[name].append(trajectory)
        result[f"{left}_vs_{right}"] = {"left": left, "right": right,
            "counts": {key: len(value) for key, value in groups.items()}, "case_ids": groups}
    return result


def common_bc_modules(indexed: dict) -> dict:
    subset = {trajectory: arms for trajectory, arms in indexed.items()
              if metrics(arms["B"]) and metrics(arms["C"])}
    result = {"selection": "B.metrics and C.metrics both available",
              "paired_cases": len(subset), "case_ids": list(subset), "modules": {}}
    for key in MODULES:
        groups = {name: [] for name in ("both_correct", "B_only_correct", "C_only_correct",
                                       "both_wrong", "unavailable")}
        left, right = [], []
        for trajectory, arms in subset.items():
            a, b = exact_discrete(arms["B"]).get(key), exact_discrete(arms["C"]).get(key)
            left.append(a)
            right.append(b)
            name = ("unavailable" if not isinstance(a, bool) or not isinstance(b, bool) else
                    "both_correct" if a and b else "B_only_correct" if a else
                    "C_only_correct" if b else "both_wrong")
            groups[name].append(trajectory)
        result["modules"][key] = {
            "B": rate(left, len(subset)), "C": rate(right, len(subset)),
            "counts": {name: len(values) for name, values in groups.items()}, "case_ids": groups}
    return result


def build_diagnostics(summary: dict, cases: list[dict], historical: dict,
                      historical_cases: dict[str, dict]) -> dict:
    if summary.get("status") != "COMPLETE":
        raise ValueError("audit is not COMPLETE; report publication refused")
    if historical.get("status") != "COMPLETE":
        raise ValueError("historical audit is not COMPLETE")
    indexed = {}
    for row in summary["records"]:
        trajectory, arm = row["trajectory_id"], row["arm"]
        if arm not in ARMS or arm in indexed.setdefault(trajectory, {}):
            raise ValueError("invalid or duplicate trajectory/arm record")
        indexed[trajectory][arm] = row
    if (len(indexed) != summary.get("completed_cases")
            or len(indexed) != summary.get("train_budget")
            or any(set(arms) != set(ARMS) for arms in indexed.values())):
        raise ValueError("COMPLETE audit must retain all three arms for every budgeted case")
    case_map = {case["trajectory_id"]: case for case in cases}
    if len(case_map) != len(cases) or set(case_map) != set(indexed):
        raise ValueError("case files and summary trajectories differ")
    for trajectory, arms in indexed.items():
        case_rows = case_map[trajectory]["arms"]
        if len(case_rows) != 3 or {row["arm"]: row for row in case_rows} != arms:
            raise ValueError(f"case and summary arm evidence differ: {trajectory}")
    total = len(indexed)
    by_arm = {arm: arm_summary([arms[arm] for arms in indexed.values()]) for arm in ARMS}
    target_keys = ("pointer", "pointer_positive_mask", "profile_codes", "profile_values",
                   "distance_mm", "direction", "profile_count", "loop_count", "curve_count", "curve_type")
    target_comparison = {}
    for key in target_keys:
        available = [(trajectory, arms["A"]["gt"][key] == arms["B"]["gt"][key])
                     for trajectory, arms in indexed.items()
                     if key in (arms["A"].get("gt") or {}) and key in (arms["B"].get("gt") or {})]
        target_comparison[key] = {**rate([value for _, value in available], total),
                                  "different_case_ids": [name for name, value in available if not value]}
    parity_rows, parity_details, noise = [], [], {}
    for trajectory, case in case_map.items():
        parity = case.get("frontend_parity") or {}
        comparison = predictions(indexed[trajectory]["A"].get("prediction"), parity.get("prediction"))
        parity_rows.append(comparison)
        parity_details.append({"trajectory_id": trajectory, **comparison})
    for mode, field in (("cached_vs_recomputed", "feature_differences"), ("recomputed_vs_repeat", "repeat_differences")):
        noise[mode] = {}
        for tensor in ("memory", "entities", "pointer_keys"):
            values = [(case.get("frontend_parity") or {}).get(field, {}).get(tensor, {}) for case in cases]
            noise[mode][tensor] = {
                "equal": rate([value.get("equal") for value in values], total),
                **{key: numeric_summary([value.get(key) for value in values])
                   for key in ("max_abs", "mean_abs", "relative_l2")}}
    controls = {}
    for name in CONTROL_NAMES:
        values = [(case.get("sampling_controls") or {}).get(name) or {} for case in cases]
        a_values = [indexed[case["trajectory_id"]]["A"] for case in cases]
        names = sorted(set(MODULES).union(*(discrete(value).keys() for value in values),
                                         *(discrete(value).keys() for value in a_values)))
        correctness = {}
        for key in names:
            left = [exact_discrete(value).get(key) for value in a_values]
            right = [discrete(value).get(key) for value in values]
            comparable = [(a, b) for a, b in zip(left, right)
                          if isinstance(a, bool) and isinstance(b, bool)]
            correctness[key] = {
                "A": rate(left, total), "control": rate(right, total),
                "correctness_boolean_equal": rate([a == b for a, b in comparable], total),
                "both_correct": sum(a and b for a, b in comparable),
                "A_correct_control_wrong": sum(a and not b for a, b in comparable),
                "A_wrong_control_correct": sum(not a and b for a, b in comparable),
                "both_wrong": sum(not a and not b for a, b in comparable),
                "interpretation": "agreement of correctness flags, not equality of predicted tokens",
            }
        controls[name] = {"diagnostic_only": True, "cad_executed": False,
            "whole_action_discrete": rate([
                (value.get("metrics") or {}).get("discrete", {}).get("whole_action_discrete")
                for value in values], total),
            "A_whole_action_discrete": rate([
                exact_discrete(value).get("whole_action_discrete") for value in a_values], total),
            "A_raw_whole_action_discrete": rate([
                discrete(value).get("whole_action_discrete") for value in a_values], total),
            "comparison_to_A_correctness": correctness,
            "physical_error_absolute_difference_from_A": {
                key: numeric_summary([
                    max_delta((metrics(a).get("physical") or {}).get(key),
                              (metrics(b).get("physical") or {}).get(key))
                    for a, b in zip(a_values, values)
                    if all((metrics(value).get("tolerance") or {}).get("same_support_frame") is True
                           and discrete(value).get("topology") is True for value in (a, b))])
                for key in ERROR_FIELDS},
            "raw_control_predictions_saved": False,
            "interpretation": "saved input intervention; no CAD success credited"}
    historical_steps = {row["trajectory_id"]: row for row in historical["steps"] if row["position"] == 1}
    status_fields = ("inference_completed", "executed", "solid_valid", "strict_success", "metric_target_available")
    history_details, history_predictions = [], []
    for trajectory, arms in indexed.items():
        old, old_case = historical_steps.get(trajectory), historical_cases.get(trajectory)
        if old is None or old_case is None:
            raise ValueError(f"missing historical second-step evidence: {trajectory}")
        current = arms["C"]
        comparison = predictions(current.get("prediction"), old_case.get("prediction"))
        history_predictions.append(comparison)
        history_details.append({"trajectory_id": trajectory,
            "same_input_step": current.get("current_step") == old.get("current_step")
                if current.get("current_step") is not None else None,
            "status_equal": {key: current[key] == old[key] if key in current and key in old else None
                             for key in status_fields}, **comparison})
    source = summary.get("historical_census") or {}
    strata = Counter(case.get("stratum", "unspecified") for case in cases)
    a_overcredit = []
    for trajectory, arms in indexed.items():
        row = arms["A"]
        raw, exact = discrete(row), exact_discrete(row)
        if raw.get("pointer") is True and exact.get("pointer") is False:
            a_overcredit.append({"trajectory_id": trajectory,
                "predicted_pointer": row["prediction"]["pointer"], "gt_pointer": row["gt"]["pointer"],
                "positive_count": sum(value is True for value in flatten(row["gt"]["pointer_positive_mask"])),
                "raw": {key: raw.get(key) for key in ("pointer", "feature_skeleton", "skeleton", "whole_action_discrete")},
                "exact_frame": {key: exact.get(key) for key in ("pointer", "feature_skeleton", "skeleton", "whole_action_discrete")}})
    return {
        "schema": "cad_autonomous.threeway_observation_diagnostics.v1", "status": "COMPLETE",
        "paired_cases": total, "strata": dict(sorted(strata.items())), "historical_census": source,
        "scope": "stratified diagnostic panel, not a population success estimate",
        "by_arm": by_arm, "paired_strict": paired_strict(indexed),
        "B_C_common_metrics_subset": common_bc_modules(indexed),
        "A_exact_frame_audit": {"overcredit_case_count": len(a_overcredit),
            "overcredit_cases": a_overcredit,
            "raw_whole_action_discrete": by_arm["A"]["modules_raw"]["whole_action_discrete"],
            "exact_frame_whole_action_discrete": by_arm["A"]["modules"]["whole_action_discrete"],
            "original_summary_modified": False},
        "A_B_target_representation_equal": target_comparison,
        "frontend_parity": {**prediction_summary(parity_rows, total), "noise": noise,
            "case_details": parity_details, "logits_saved": False,
            "interpretation": "predictions compared; raw logits were not saved"},
        "sampling_controls": controls,
        "C_vs_historical": {
            "checkpoint_sha256_equal": summary.get("checkpoint_sha256") == historical.get("checkpoint_sha256"),
            "same_input_step": rate([row["same_input_step"] for row in history_details], total),
            "status_equal": {key: rate([row["status_equal"][key] for row in history_details], total)
                             for key in status_fields},
            **prediction_summary(history_predictions, total), "case_details": history_details},
    }


def fraction(value: dict) -> str:
    return f"{value['correct']}/{value['denominator']}"


def number(value) -> str:
    return f"{value:.6g}" if finite(value) else "不可用"


def markdown(result: dict) -> str:
    arms, total = result["by_arm"], result["paired_cases"]
    lines = ["# 三路观测诊断复核", "",
        f"已复核 {total} 个分层案例，每例包含 A=原 GT 缓存、B=同 GT STEP 重建观测、C=历史第一步预测 STEP 重建观测。",
        "该面板按历史成功/失败类型选取，不代表全量轨迹成功率。分母为实际保存的对应案例；不可比值不计作正确，原始失败仍保留在全部尝试分母。", "",
        "|指标|A|B|C|", "|---|---:|---:|---:|"]
    for key, label in (("solid_valid", "有效实体"), ("strict", "严格 CAD 通过"),
                       ("practical", "除两项 kernel 检查外通过"), ("physical_support_plane", "物理支持平面正确/可比较")):
        lines.append("|" + label + "|" + "|".join(fraction(arms[arm][key]) for arm in ARMS) + "|")
    lines += ["", "物理支持面按 0.001 mm 平面偏移及绝对法线余弦判断；它只比较无限平面，不要求局部实体编号或 UV 原点一致。",
              "物理支持面在全部尝试中的正确数分别为 " + "、".join(
                  f"{arm}: {arms[arm]['physical_support_plane']['correct']}/{total}" for arm in ARMS) + "。", "",
              "|局部动作模块：统一 exact frame，正确/可比较|A|B|C|", "|---|---:|---:|---:|"]
    for name in MODULES:
        lines.append("|" + name + "|" + "|".join(fraction(arms[arm]["modules"][name]) for arm in ARMS) + "|")
    common = result["B_C_common_metrics_subset"]
    lines += ["", f"为比较相同案例，以下仅纳入 B/C 动作 GT 均可比较的共同子集（{common['paired_cases']} 条）；胜负按同一个模块的对错配对。", "",
              "|共同子集模块|B 正确|C 正确|均对|仅 B 对|仅 C 对|均错|", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, value in common["modules"].items():
        lines.append(f"|{name}|{fraction(value['B'])}|{fraction(value['C'])}|" + "|".join(
            str(value["counts"][key]) for key in ("both_correct", "B_only_correct", "C_only_correct", "both_wrong")) + "|")
    lines += ["", "Pointer、Profile FSQ 和完整离散动作是局部标签指标。换实体编号或 UV 坐标系时，不能仅凭这些指标判定物理动作错误；应结合支持平面及独立 CAD 验收。", "",
              "|严格 CAD 配对|均通过|仅左通过|仅右通过|均失败|不可用|", "|---|---:|---:|---:|---:|---:|"]
    for name, value in result["paired_strict"].items():
        lines.append("|" + name + "|" + "|".join(str(value["counts"][key]) for key in
                     ("both_pass", "left_only", "right_only", "both_fail", "unavailable")) + "|")
    parity = result["frontend_parity"]
    lines += ["", f"缓存特征与原模板重新计算特征所产生的完整离散预测一致：{fraction(parity['complete_discrete_equal'])}。原始 logits 未保存，无法比较 logits。", "",
              "|frontend memory 数值差异|有效案例|最大 max_abs|平均 relative_L2|", "|---|---:|---:|---:|"]
    for mode, value in parity["noise"].items():
        memory = value["memory"]
        lines.append(f"|{mode}|{memory['max_abs']['denominator']}|{number(memory['max_abs']['max'])}|{number(memory['relative_l2']['mean'])}|")
    lines += ["", "重复重算基线只覆盖保存了 repeat 的案例，不能当成每个案例的严格误差上限。", "",
              "|输入采样干预控制|A 原始完整动作正确|A exact-frame 正确|控制完整动作正确|完整动作对错与 A exact-frame 一致|", "|---|---:|---:|---:|---:|"]
    for name, value in result["sampling_controls"].items():
        agreement = value["comparison_to_A_correctness"]["whole_action_discrete"]["correctness_boolean_equal"]
        lines.append(f"|{name}|{fraction(value['A_raw_whole_action_discrete'])}|{fraction(value['A_whole_action_discrete'])}|{fraction(value['whole_action_discrete'])}|{fraction(agreement)}|")
    lines += ["", "两个控制只替换指定输入点采样，不执行 CAD，也不计入 A/B/C 主结果；这些观察本身不建立单一因素的因果结论。", "",
              "控制未保存原始 prediction。与 A 的比较只表示各离散模块对错布尔值及物理误差的比较；双方都错不证明预测相同，不能声称预测位级恢复一致。逐模块交叉计数见 diagnostics.json。", "",
              "参数误差仅在 same_support_frame=true 且 topology=true 时统计，以下为均值（mm）及各自有效分母。结构不符、frame 不同及缺失数值均不混入条件均值。", "",
              "|arm|满足 frame+topology|profile MAE|profile 最大误差|signed distance 误差|", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        value = arms[arm]["parameters_mm"]
        cells = [f"{number(value[key]['mean'])} (n={value[key]['denominator']})" for key in ERROR_FIELDS]
        lines.append(f"|{arm}|{value['eligible']}/{total}|" + "|".join(cells) + "|")
    lines += ["", "0.5/1/2/3 mm 数值阈值的条件分母、全部尝试分母和原 compare 容差结果均保存在 diagnostics.json；数值阈值不替代动作或 CAD 成功判定。", "",
              "A/B GT 表示一致数：" + "；".join(f"{key} {fraction(value)}" for key, value in result["A_B_target_representation_equal"].items()) + "。",
              "A/B/C 支持面正例 mask 数量分布：" + "；".join(
                  f"{arm} {json.dumps(arms[arm]['pointer_positive_counts']['histogram'], ensure_ascii=False)}"
                  for arm in ARMS) + "。", ""]
    exact = result["A_exact_frame_audit"]
    lines += [f"A 原始多正例评分中有 {exact['overcredit_case_count']} 条 pointer 被记对，但预测 pointer 不等于编码 profile UV 所用的 GT pointer。"
              + "案例：" + ("、".join(row["trajectory_id"] for row in exact["overcredit_cases"]) or "无") + "。",
              "主表统一按 exact-frame 计 pointer，并以原布尔值 AND exact-frame 校正 feature_skeleton、skeleton、whole_action_discrete；profile codes 和 topology 保持原值。",
              f"A 原始完整离散动作 {fraction(exact['raw_whole_action_discrete'])}，exact-frame 视图 {fraction(exact['exact_frame_whole_action_discrete'])}。原 summary 未修改，原始模块计数保存在 diagnostics.json 的 modules_raw。", ""]
    history = result["C_vs_historical"]
    lines += [f"C 与历史第二步完整离散预测一致：{fraction(history['complete_discrete_equal'])}；输入 STEP 路径一致：{fraction(history['same_input_step'])}。",
              "C 与历史状态一致数：" + "；".join(f"{key} {fraction(value)}" for key, value in history["status_equal"].items()) + "。",
              "连续预测差值、不同案例明细、失败原因及原始分层均见 diagnostics.json。", ""]
    if result["historical_census"]:
        lines += ["历史第一步覆盖情况：" + json.dumps(result["historical_census"], ensure_ascii=False) + "。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--historical-summary", type=Path)
    parser.add_argument("--suffix", default="", help="optional new output suffix, e.g. _v2")
    args = parser.parse_args()
    if args.suffix and (not args.suffix.startswith("_") or not args.suffix[1:].isalnum()):
        parser.error("suffix must be an underscore followed by letters or digits")
    run_dir = args.run_dir.resolve()
    outputs = (run_dir / f"diagnostics{args.suffix}.json", run_dir / f"DIAGNOSIS_ZH{args.suffix}.md")
    if any(path.exists() for path in outputs):
        parser.error("a diagnostics output already exists; refusing overwrite")
    summary_path = run_dir / "summary.json"
    summary = read_json(summary_path)
    if summary.get("status") != "COMPLETE":
        parser.error("audit is not COMPLETE; no diagnostics published")
    cases = [read_json(Path(row["case_path"])) for row in summary["cases"]]
    historical_path = args.historical_summary or Path(summary["historical_summary"])
    historical = read_json(historical_path)
    selected = {case["trajectory_id"] for case in cases}
    historical_cases = {row["trajectory_id"]: read_json(Path(row["case_path"]))
                        for row in historical["steps"]
                        if row["position"] == 1 and row["trajectory_id"] in selected}
    result = build_diagnostics(summary, cases, historical, historical_cases)
    result["run_dir"] = str(run_dir)
    result["summary_path"] = str(summary_path)
    result["historical_summary_path"] = str(historical_path.resolve())
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    report = markdown(result)
    # Exclusive creation prevents a late concurrent report from being overwritten.
    with outputs[0].open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    with outputs[1].open("x", encoding="utf-8") as stream:
        stream.write(report)
    print(json.dumps({"status": "COMPLETE", "paired_cases": result["paired_cases"],
                      "outputs": [str(path) for path in outputs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
