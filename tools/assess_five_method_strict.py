#!/usr/bin/env python3
"""Reassess five saved closed-loop runs using one serialized-STEP metric contract.

This is an offline measurement tool: no model inference, CAD edit, geometry
repair, checkpoint selection, or original result rewrite is performed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.strict_assessment import aggregate_method
from external_baselines.unified_strict import (
    classify_unified, load_reports, run_measurement, verify_step,
)
from minimal_cad.cad_validation import DEFAULT_THRESHOLDS

METHODS = ("ours", "deepcad", "transcad", "react", "cddm")
NAMES = {"ours": "Ours+DAgger", "deepcad": "DeepCAD", "transcad": "TransCAD",
         "react": "ReACT", "cddm": "CDDM-PC"}
CONFIG_SCHEMA = "external_baselines.five_method_unified_strict_config.v1"
POINT_SAMPLE_COUNT = 16384
TESSELLATION_TOLERANCE = 0.2


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _binding_paths(value):
    """Find input report paths without assuming one report per method."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "path" and isinstance(child, str):
                yield Path(child).resolve()
            else:
                yield from _binding_paths(child)
    elif isinstance(value, list):
        for child in value:
            yield from _binding_paths(child)


def _verify_configuration_files(config):
    """A concurrent source or original-report change invalidates the run."""
    for path, expected in config["source_sha256"].items():
        if sha256(path) != expected:
            raise ValueError("assessment_source_changed:" + path)
    if sha256(config["freecad_cmd"]) != config["freecad_binary_sha256"]:
        raise ValueError("assessment_FreeCAD_binary_changed")

    def visit(value):
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                if sha256(value["path"]) != value["sha256"]:
                    raise ValueError("original_input_report_changed:" + value["path"])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(config["reports"])


def validate_output_directory(output, ours_root, external_root, reports, *, resume=False, bindings=None):
    """Only a new or owned assessment directory may receive output.

    Resolve symlinks before comparing paths. In particular an assessment must
    never be placed inside the existing rollout, training, historical strict,
    or original Ours result trees, even when a forged config is present.
    """
    output, ours_root, external_root = map(lambda p: Path(p).resolve(),
                                           (output, ours_root, external_root))
    protected = [ours_root, external_root / "four_closedloop_summary_full_v1",
                 external_root / "strict_assessment_v1"]
    for method, report in reports.items():
        if method != "ours":
            protected.append(external_root / (method + "_closedloop_full_v1"))
        checkpoint = report.get("checkpoint")
        if checkpoint:
            protected.append(Path(checkpoint).resolve().parent)
    # All pre-existing input reports are immutable. Ours often has two shards.
    protected.extend(path.parent for path in _binding_paths(bindings or {}))
    if output == external_root or any(output == p or p in output.parents for p in protected):
        raise ValueError("refusing_to_write_inside_original_results:" + str(output))
    config_path = output / "config.json"
    if resume:
        if not config_path.is_file() or read_json(config_path).get("schema") != CONFIG_SCHEMA:
            raise ValueError("resume_requires_existing_unified_strict_config")
    elif output.exists():
        raise FileExistsError("new_assessment_output_must_not_exist:" + str(output))


def _assessment_directory(output, method, trajectory, step):
    trajectory_id = str(trajectory["trajectory_id"])
    if trajectory_id in ("", ".", "..") or Path(trajectory_id).name != trajectory_id:
        raise ValueError("unsafe_trajectory_identifier")
    if method not in METHODS:
        raise ValueError("unsupported_method:" + str(method))
    view, position = int(trajectory["view_id"]), int(step["position"])
    if view < 0 or position < 0:
        raise ValueError("negative_view_or_position")
    output = Path(output).resolve()
    directory = output / method / trajectory_id / f"view_{view:02d}" / f"step_{position:03d}"
    if output not in directory.resolve().parents:
        raise ValueError("assessment_directory_outside_output")
    return directory


def _identity(method, trajectory, step):
    return dict(method=method, trajectory_id=trajectory["trajectory_id"],
                view_id=trajectory["view_id"], position=step["position"],
                sample_id=step["sample_id"])


def _verify_cached_measurement(result, directory, provenance):
    attempt_dir = Path(result["measurement_directory"]).resolve()
    if directory.resolve() not in attempt_dir.parents:
        raise ValueError("resume_measurement_directory_outside_assessment")
    receipt = read_json(attempt_dir / "worker_receipt.json")
    if receipt != result["worker_receipt"]:
        raise ValueError("resume_worker_receipt_changed")
    for name, key in (("measure.py", "worker_sha256"), ("request.json", "request_sha256"),
                      ("metrics.json", "metrics_sha256")):
        if sha256(attempt_dir / name) != receipt.get(key):
            raise ValueError("resume_measurement_file_hash_changed:" + name)
    request = read_json(attempt_dir / "request.json")
    if any(request.get(key) != provenance[key] for key in ("result", "target", "current")):
        raise ValueError("resume_measurement_inputs_changed")
    if request.get("thresholds") != DEFAULT_THRESHOLDS:
        raise ValueError("resume_measurement_thresholds_changed")
    if (request.get("point_sample_count") != POINT_SAMPLE_COUNT
            or request.get("tessellation_tolerance") != TESSELLATION_TOLERANCE):
        raise ValueError("resume_measurement_sampling_changed")
    if result["measured"] != read_json(attempt_dir / "metrics.json"):
        raise ValueError("resume_measurement_values_changed")


def assess_one(method, trajectory, step, args):
    directory = _assessment_directory(args.output_dir, method, trajectory, step)
    result_path = directory / "assessment.json"
    provenance = verify_step(step)
    identity = _identity(method, trajectory, step)
    if args.resume and result_path.is_file():
        result = read_json(result_path)
        # Check identities and provenance even for unknowns that will be retried.
        if any(result.get(key) != value for key, value in identity.items()):
            raise ValueError("resume_assessment_identity_changed")
        if result.get("provenance") != provenance:
            raise ValueError("resume_saved_STEP_provenance_changed")
        if "measured" in result:
            _verify_cached_measurement(result, directory, provenance)
        classified = classify_unified(step, measured=result.get("measured"))
        if any(result.get(key) != value for key, value in classified.items()):
            raise ValueError("resume_cached_verdict_changed")
        if result.get("strict_success") is not None:
            return result
    result = classify_unified(step)
    directory.mkdir(parents=True, exist_ok=True)
    if result["requires_measurement"]:
        attempt = 1
        while (directory / f"attempt_{attempt:03d}").exists():
            attempt += 1
        attempt_dir = directory / f"attempt_{attempt:03d}"
        measured, receipt = run_measurement(provenance, attempt_dir,
                                           freecad_cmd=args.freecad_cmd, timeout=args.timeout)
        # A worker's write path cannot replace provenance or an assessment.
        if directory.resolve() not in attempt_dir.resolve().parents:
            raise ValueError("measurement_directory_outside_assessment")
        result = classify_unified(step, measured=measured)
        result.update(measured=measured, worker_receipt=receipt,
                      measurement_directory=str(attempt_dir))
    result.update(**identity, provenance=provenance)
    atomic_json(result_path, result)
    return result


def markdown(summary):
    lines = ["# 五方法统一口径严格闭环评估", "",
        "严格轨迹要求全部计划步骤执行完成，且每一步均通过与记录的对应 GT 中间 STEP 的严格几何检查。",
        "这不是固定最终任务目标达成率，也不要求模型参数序列与 GT 完全一致。", "",
        "| 方法 | 闭环执行完成 | 确认严格成功 | 无法判定轨迹 | 严格成功率范围 | 严格通过步骤 |",
        "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        row = summary["methods"][method]
        trajectories, steps = row["planned_trajectory_instances"], row["planned_steps"]
        lower, upper = row["strict_trajectory_rate_lower_bound"], row["strict_trajectory_rate_upper_bound"]
        rate = f"{lower*100:.2f}%" if lower == upper else f"{lower*100:.2f}%–{upper*100:.2f}%"
        lines.append(f"| {NAMES[method]} | {row['execution_completed_trajectories']}/{trajectories} | "
            f"{row['strict_completed_trajectories']}/{trajectories} | {row['unknown_trajectories']} | "
            f"{rate} | {row['strict_steps']}/{steps} |")
    lines += ["", "五个方法均从保存的 STEP 重新导入，使用相同点指标算法、tessellation tolerance=0.2 和最多16384个确定性 tessellation 顶点。体积、面积、实体数、有效性与安全布尔对称差同样从保存的 STEP 测量，不使用历史内存 Boolean 的点指标。点指标不是模型输入的512点观察距离。", "",
        "阈值沿用 DEFAULT_THRESHOLDS：归一化 Chamfer≤0.05，GT包围盒对角线2%半径下F-score≥0.75，体积/面积相对误差各≤0.25，安全kernel对称差/GT相对当前输入的绝对体积变化≤0.35；输出有效且实体数一致。kernel参考为实际预测的外层前序 STEP，多EXT步骤测量最终外层输出。", "",
        "每个方法均保留720条轨迹和1877个计划步骤，执行失败及未访问后缀均不能严格成功。任何已知必要条件不通过即可判定失败；缺测或安全布尔数值不可验证则保留为未知，不算确认几何失败。成功率范围由未知结果形成，不是统计置信区间。", "",
        "统一的是离线严格几何评价口径。原始闭环、观察采样、训练设置及预测保持原样；Ours+DAgger使用额外DAgger训练，外部方法为任务适配复现。数据是已有训练设计域，不能作为未见设计泛化结论。TransCAD本轮存在后期EOS训练退化，零分不能代表原论文方法能力。", "",
        "本目录为独立补评产物；既有模型、训练、闭环报告、STEP、四方法旧严格评估均未被覆盖。"]
    return "\n".join(lines) + "\n"


def _validate_reports(reports):
    if set(reports) != set(METHODS):
        raise ValueError("five_method_reports_required")
    reference_plan = None
    for method in METHODS:
        report = reports[method]
        if (report.get("method") != method or len(report["trajectories"]) != 720
                or len(report["plan"]) != 720
                or sum(int(t["planned_steps"]) for t in report["plan"]) != 1877):
            raise ValueError("incomplete_or_wrong_evaluation:" + method)
        # Validate identities, declared lengths, and positions before a worker starts.
        aggregate_method(report, {})
        # Only task identity and length are shared; Ours and adapters have
        # different source-specific metadata in their normalized plans.
        plan = sorted((str(t["trajectory_id"]), int(t.get("view_id", 0)),
                       int(t["planned_steps"])) for t in report["plan"])
        if reference_plan is None:
            reference_plan = plan
        elif plan != reference_plan:
            raise ValueError("five_method_plans_differ")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-root", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freecad-cmd", type=Path, default=Path("/usr/lib/freecad/bin/freecadcmd-python3"))
    parser.add_argument("--timeout", type=float, default=180.)
    parser.add_argument("--max-valid-steps", type=int, default=0, help="Reduced smoke only; never a formal score")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.ours_root, args.external_root, args.output_dir, args.freecad_cmd = (
        p.resolve() for p in (args.ours_root, args.external_root, args.output_dir, args.freecad_cmd))
    if args.workers < 1 or args.timeout <= 0 or args.max_valid_steps < 0:
        parser.error("invalid worker/sample/timeout settings")
    if not args.freecad_cmd.is_file():
        parser.error("FreeCAD executable does not exist")
    reports, bindings = load_reports(args.ours_root, args.external_root)
    _validate_reports(reports)
    validate_output_directory(args.output_dir, args.ours_root, args.external_root,
                              reports, resume=args.resume, bindings=bindings)
    sources = [Path(__file__).resolve(), ROOT / "tools/assess_external_strict.py", ROOT / "external_baselines/unified_strict.py",
               ROOT / "external_baselines/strict_assessment.py", ROOT / "minimal_cad/cad_validation.py",
               ROOT / "minimal_cad/sketch_kernel_metrics.py"]
    config = dict(schema=CONFIG_SCHEMA, reports=bindings,
        ours_root=str(args.ours_root), external_root=str(args.external_root),
        thresholds=DEFAULT_THRESHOLDS, source_sha256={str(p): sha256(p) for p in sources},
        max_valid_steps=args.max_valid_steps, timeout=args.timeout,
        freecad_cmd=str(args.freecad_cmd), freecad_binary_sha256=sha256(args.freecad_cmd),
        point_metric_world_state="serialized_STEP_reimport_for_all_five_methods",
        point_metric_algorithm="deterministic_tessellation_vertices_GT_bbox_diagonal_exact_cKDTree_eps0",
        point_metric_sampling=dict(tessellation_tolerance=TESSELLATION_TOLERANCE,
            point_sample_count=POINT_SAMPLE_COUNT, identical_five_method_sampling=True),
        scalar_and_kernel_world_state="serialized_STEP_reimport",
        comparison_target="corresponding_recorded_outer_GT_STEP",
        kernel_change_reference="actual_predicted_outer_input_STEP",
        fixed_final_goal_success_assessed=False, gpu_used=False,
        model_predictions_or_original_geometry_modified=False)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    config_path = args.output_dir / "config.json"
    if config_path.is_file():
        if read_json(config_path) != config:
            raise ValueError("resume_configuration_or_input_changed")
    else:
        atomic_json(config_path, config)
    jobs = []
    selected_valid = {m: 0 for m in METHODS}
    for method in METHODS:
        for trajectory in reports[method]["trajectories"]:
            for step in trajectory["steps"]:
                valid = step.get("executed") is True and step.get("solid_valid") is True
                if valid and args.max_valid_steps and selected_valid[method] >= args.max_valid_steps:
                    continue
                if valid:
                    selected_valid[method] += 1
                jobs.append((method, trajectory, step))
    started = time.time()
    status = dict(schema="external_baselines.five_method_unified_strict_status.v1", status="PREPARED",
        total_steps=len(jobs), selected_valid_steps=selected_valid, completed_steps=0,
        errors=[], started_at=started, scores_not_formal=bool(args.max_valid_steps))
    atomic_json(args.output_dir / "status.json", status)
    print(json.dumps(status), flush=True)
    if args.prepare_only:
        return
    assessments = {method: {} for method in METHODS}
    try:
        status["status"] = "RUNNING"
        atomic_json(args.output_dir / "status.json", status)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(assess_one, method, trajectory, step, args): method
                       for method, trajectory, step in jobs}
            for future in as_completed(futures):
                method = futures[future]
                result = future.result()
                key = (result["trajectory_id"], result["view_id"], result["position"])
                if key in assessments[method]:
                    raise ValueError("duplicate_assessment_identity")
                assessments[method][key] = result
                status["completed_steps"] += 1
                if status["completed_steps"] % 25 == 0 or status["completed_steps"] == len(jobs):
                    status.update(updated_at=time.time(), elapsed_seconds=time.time()-started,
                        strict_steps=sum(x["strict_success"] is True for a in assessments.values() for x in a.values()),
                        unavailable_steps=sum(x["strict_success"] is None for a in assessments.values() for x in a.values()))
                    atomic_json(args.output_dir / "status.json", status)
                    print(json.dumps(status), flush=True)
        _verify_configuration_files(config)
        if args.max_valid_steps:
            summary = dict(schema="external_baselines.five_method_unified_strict_smoke.v1",
                status="COMPLETE_SMOKE_ONLY", scores_not_formal=True,
                selected_valid_steps=selected_valid, assessed_steps={m: len(a) for m, a in assessments.items()},
                strict_steps={m: sum(x["strict_success"] is True for x in a.values()) for m, a in assessments.items()},
                unknown_steps={m: sum(x["strict_success"] is None for x in a.values()) for m, a in assessments.items()})
        else:
            summary = dict(schema="external_baselines.five_method_unified_strict_summary.v1",
                status="COMPLETE", config=config,
                methods={m: aggregate_method(reports[m], assessments[m]) for m in METHODS})
            (args.output_dir / "REPORT_ZH.md").write_text(markdown(summary))
        atomic_json(args.output_dir / "summary.json", summary)
        status.update(status=summary["status"], finished_at=time.time(), elapsed_seconds=time.time()-started)
    except BaseException as error:
        status.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                      errors=[type(error).__name__ + ":" + str(error)], finished_at=time.time())
        raise
    finally:
        atomic_json(args.output_dir / "status.json", status)


if __name__ == "__main__":
    main()
