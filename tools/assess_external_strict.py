#!/usr/bin/env python3
"""Assess saved external rollouts against the existing strict quality rules.

Read-only with respect to model runs: retain the historical transient point
metrics, re-read exported STEP scalars, and measure the existing isolated
Boolean metric using the OUTER predicted predecessor. Never execute an edit.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.strict_assessment import classify_step, aggregate_method
from minimal_cad.cad_validation import DEFAULT_THRESHOLDS

METHODS = ("deepcad", "transcad", "react", "cddm")
NAMES = {"deepcad": "DeepCAD", "transcad": "TransCAD", "react": "ReACT", "cddm": "CDDM-PC"}
POINT_KEYS = ("point_metric_available", "point_chamfer_norm", "point_fscore_2pct",
              "point_count_pred", "point_count_gt")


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


def validate_output_directory(output, run_root, reports, *, resume=False):
    """Never adopt a historical result directory as a resumable assessment."""
    output, run_root = Path(output).resolve(), Path(run_root).resolve()
    protected = [run_root / "four_closedloop_summary_full_v1"]
    for report in reports.values():
        protected.extend((Path(report["checkpoint"]).resolve().parent,
                          run_root / (report["method"] + "_closedloop_full_v1")))
    if output == run_root or any(output == p or p in output.parents for p in protected):
        raise ValueError("refusing_to_write_inside_original_results:" + str(output))
    config_path = output / "config.json"
    if resume:
        if not config_path.is_file() or read_json(config_path).get("schema") != "external_baselines.offline_strict_config.v1":
            raise ValueError("resume_requires_existing_strict_assessment_config")
    elif output.exists():
        raise FileExistsError("new_assessment_output_must_not_exist:" + str(output))


def worker_payload(script):
    tree = ast.parse(Path(script).read_text())
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "PAYLOAD" for t in node.targets)]
    if len(assignments) != 1:
        raise ValueError("missing_unique_original_worker_payload")
    value = assignments[0].value
    if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name) and value.func.value.id == "json"
            and value.func.attr == "loads" and len(value.args) == 1):
        raise ValueError("unexpected_original_worker_payload")
    return json.loads(ast.literal_eval(value.args[0]))


def verify_saved_step(step):
    """Bind retained point measurements to this exact final outer prediction."""
    if not (step.get("executed") and step.get("solid_valid")):
        return {}
    execution = step["execution"]
    last = execution["internal_steps"][-1]
    output = Path(step["output_step"]).resolve()
    current = Path(step["input_step"]).resolve()
    target = Path(step["target_step_measurement_only"]).resolve()
    for path in (output, current, target):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha256(output) != step["output_step_sha256"] or sha256(current) != step["input_step_sha256"]:
        raise ValueError("saved_STEP_hash_mismatch")
    if Path(last["output_step"]).resolve() != output or last["metrics"] != execution["metrics"]:
        raise ValueError("final_EXT_does_not_match_outer_prediction")
    script = output.parent / "execute.py"
    if sha256(script) != last["worker_sha256"]:
        raise ValueError("original_worker_hash_mismatch")
    payload = worker_payload(script)
    if Path(payload["output_step"]).resolve() != output or Path(payload["target_step"]).resolve() != target:
        raise ValueError("original_measurement_target_or_output_mismatch")
    metrics_path = output.parent / "metrics.json"
    disk_metrics = read_json(metrics_path)
    for key in POINT_KEYS:
        if disk_metrics.get(key) != execution["metrics"].get(key):
            raise ValueError("saved_point_metric_changed:" + key)
    return {"result": str(output), "target": str(target), "current": str(current),
            "result_sha256": sha256(output), "target_sha256": sha256(target),
            "current_sha256": sha256(current), "original_worker_sha256": sha256(script),
            "original_metrics_sha256": sha256(metrics_path),
            "current_is_outer_predecessor": True,
            "point_metric_world_state": "transient_in_memory_boolean_vs_GT_STEP",
            "point_metric_contract": "existing_renderer_deterministic_tessellation_vertices_GT_bbox_diagonal",
            "point_sample_count_limit": payload["point_sample_count"],
            "tessellation_tolerance": payload["tessellation_tolerance"]}


WORKER_FOOTER = r'''

from pathlib import Path
import Part

request = json.loads(Path(REQUEST_PATH_LITERAL).read_text())

def read_shape(path):
    shape = Part.Shape()
    shape.read(path)
    return shape

def serialized_summary(shape):
    solids = list(shape.Solids)
    if not solids and str(getattr(shape, "ShapeType", "")).lower() == "solid":
        solids = [shape]
    return dict(valid=bool(shape.isValid()) and bool(solids)
                    and all(s.isValid() and abs(float(s.Volume)) > 1e-12 for s in solids),
                container_valid=bool(shape.isValid()), volume=abs(float(shape.Volume)),
                area=abs(float(shape.Area)), body_count=len(solids))

out = {"serialized_result_metric_available": False, "kernel_metric_available": False}
try:
    pred = serialized_summary(read_shape(request["result"]))
    goal = serialized_summary(read_shape(request["target"]))
    base = serialized_summary(read_shape(request["current"]))
    out.update(serialized_result_metric_available=True,
        serialized_result_valid=pred["valid"], serialized_result_container_valid=pred["container_valid"],
        serialized_result_body_count=pred["body_count"], serialized_target_body_count=goal["body_count"],
        serialized_result_volume=pred["volume"], serialized_target_volume=goal["volume"],
        serialized_current_volume=base["volume"],
        serialized_result_area=pred["area"], serialized_target_area=goal["area"],
        serialized_target_valid=goal["valid"],
        serialized_volume_rel_error=abs(pred["volume"]-goal["volume"])/max(goal["volume"],1e-9),
        serialized_area_rel_error=abs(pred["area"]-goal["area"])/max(goal["area"],1e-9))
    bounds = request["thresholds"]
    cheap_pass = (pred["valid"] and goal["valid"]
        and pred["body_count"] == goal["body_count"]
        and out["serialized_volume_rel_error"] <= bounds["max_volume_rel_error"]
        and out["serialized_area_rel_error"] <= bounds["max_area_rel_error"])
    if cheap_pass or request.get("force_kernel", False):
        out.update(measure_isolated_booleans(
            lambda:read_shape(request["result"]), lambda:read_shape(request["target"]),
            lambda:read_shape(request["current"])))
        out["kernel_evaluation_status"] = "measured" if out["kernel_metric_available"] else "unavailable"
    else:
        out["kernel_evaluation_status"] = "not_required_known_serialized_quality_failure"
except Exception as error:
    out["measurement_error"] = type(error).__name__ + ":" + str(error)
Path(request["output"]).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
'''


def run_worker(paths, directory, *, freecad_cmd, timeout, force_kernel=False):
    directory.mkdir(parents=True, exist_ok=False)
    kernel_source = (ROOT / "minimal_cad/sketch_kernel_metrics.py").read_text()
    script = directory / "measure.py"
    script.write_text(kernel_source + WORKER_FOOTER.replace("REQUEST_PATH_LITERAL", repr(str(directory / "request.json"))))
    request = {key: paths[key] for key in ("result", "target", "current")}
    request.update(output=str(directory / "metrics.json"), thresholds=DEFAULT_THRESHOLDS,
                   force_kernel=force_kernel)
    atomic_json(directory / "request.json", request)
    start = time.time()
    receipt = dict(worker_sha256=sha256(script), request_sha256=sha256(directory / "request.json"),
                   started_at=start, geometry_files_modified=False)
    try:
        completed = subprocess.run([str(freecad_cmd), "--user-cfg", str(directory / "user.cfg"),
            "--system-cfg", str(directory / "system.cfg"), str(script)],
            capture_output=True, text=True, check=False, timeout=timeout,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        receipt.update(returncode=completed.returncode, stdout_tail=completed.stdout[-2500:],
                       stderr_tail=completed.stderr[-2500:])
        if completed.returncode != 0 or not (directory / "metrics.json").is_file():
            raise RuntimeError("strict_measurement_worker_failed:" + str(completed.returncode))
        measured = read_json(directory / "metrics.json")
        receipt["metrics_sha256"] = sha256(directory / "metrics.json")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        measured = dict(kernel_metric_available=False, measurement_error=type(error).__name__ + ":" + str(error))
        receipt["error"] = measured["measurement_error"]
    receipt["elapsed_seconds"] = time.time() - start
    atomic_json(directory / "worker_receipt.json", receipt)
    return measured, receipt


def assess_one(method, trajectory, step, args):
    directory = args.output_dir / method / trajectory["trajectory_id"] / f"view_{trajectory['view_id']:02d}" / f"step_{step['position']:03d}"
    result_path = directory / "assessment.json"
    provenance = verify_saved_step(step)
    if args.resume and result_path.is_file():
        result = read_json(result_path)
        if result.get("strict_success") is not None:
            identity = dict(method=method, trajectory_id=trajectory["trajectory_id"],
                            view_id=trajectory["view_id"], position=step["position"],
                            sample_id=step["sample_id"])
            if any(result.get(key) != value for key, value in identity.items()):
                raise ValueError("resume_assessment_identity_changed")
            if result.get("provenance") != provenance:
                raise ValueError("resume_saved_STEP_or_point_provenance_changed")
            if "measured" in result:
                attempt_dir = Path(result["measurement_directory"]).resolve()
                if directory.resolve() not in attempt_dir.parents:
                    raise ValueError("resume_measurement_directory_outside_assessment")
                receipt = read_json(attempt_dir / "worker_receipt.json")
                if receipt != result["worker_receipt"]:
                    raise ValueError("resume_worker_receipt_changed")
                for name, key in (("measure.py", "worker_sha256"), ("request.json", "request_sha256"),
                                  ("metrics.json", "metrics_sha256")):
                    if sha256(attempt_dir / name) != receipt[key]:
                        raise ValueError("resume_measurement_file_hash_changed:" + name)
                request = read_json(attempt_dir / "request.json")
                if any(request.get(key) != provenance[key] for key in ("result", "target", "current")):
                    raise ValueError("resume_measurement_inputs_changed")
                if request["thresholds"] != DEFAULT_THRESHOLDS or result["measured"] != read_json(attempt_dir / "metrics.json"):
                    raise ValueError("resume_measurement_values_changed")
            classified = classify_step(step, measured=result.get("measured"))
            if any(result.get(key) != value for key, value in classified.items()):
                raise ValueError("resume_cached_verdict_changed")
            return result
    result = classify_step(step)
    directory.mkdir(parents=True, exist_ok=True)
    if result["requires_measurement"]:
        attempt = 1
        while (directory / f"attempt_{attempt:03d}").exists():
            attempt += 1
        attempt_dir = directory / f"attempt_{attempt:03d}"
        measured, receipt = run_worker(provenance, attempt_dir,
                                      freecad_cmd=args.freecad_cmd, timeout=args.timeout)
        result = classify_step(step, measured=measured)
        result.update(measured=measured, worker_receipt=receipt, measurement_directory=str(attempt_dir))
    result.update(method=method, trajectory_id=trajectory["trajectory_id"], view_id=trajectory["view_id"],
                  position=step["position"], sample_id=step["sample_id"], provenance=provenance)
    atomic_json(result_path, result)
    return result


def markdown(summary):
    lines = ["# 四方法严格闭环成功补评", "",
        "严格轨迹要求全部计划步骤完成，且每步对其记录的对应 GT 中间 STEP 通过既有严格质量规则。",
        "这不等于比较最终预测与固定最终任务目标，也不要求参数序列与 GT 完全相同。", "",
        "| 方法 | 闭环执行完成 | 严格轨迹通过 | 严格成功率 | 无法定论轨迹 | 严格通过步骤/计划步骤 |",
        "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        row = summary["methods"][method]
        rate = row.get("strict_trajectory_rate")
        rate_text = (f"{rate*100:.2f}%" if rate is not None else
                     f"{row['strict_trajectory_rate_lower_bound']*100:.2f}%–{row['strict_trajectory_rate_upper_bound']*100:.2f}%（存在缺测）")
        lines.append(f"| {NAMES[method]} | {row['execution_completed_trajectories']}/720 | {row['strict_completed_trajectories']}/720 | {rate_text} | {row['unknown_trajectories']} | {row['strict_steps']}/1877 |")
    lines += ["", "阈值沿用 minimal_cad.cad_validation.DEFAULT_THRESHOLDS：归一化 Chamfer≤0.05、2%尺度 F-score≥0.75、体积/面积相对误差各≤0.25、kernel 对称差/目标相对当前的体积变化≤0.35；实体数必须一致，输出必须为有效实体。", "",
        "点指标沿用已保存的内存 Boolean vs GT STEP 测量；体积、面积、实体数和布尔差异重读序列化 STEP。这与历史 Ours 的混合测量方式一致，阈值相同，但外部方法保存点指标的上限为16384个tessellation顶点，历史Ours上限为4096，因此不是完全相同的采样配置。四个外部方法之间采样配置相同。该点指标不是模型输入512点的距离。点指标已违反必要条件时不再计算布尔差异；其余已知几何条件失败也可确定严格不通过。缺少测量、worker失败或无法验证布尔数值则独立记为 unknown，不作为模型错误或实测0。", "",
        "全部720轨迹/1877步骤保留在分母中，执行失败及未访问后缀均不能严格成功。严格失败不改变或截断已有闭环；所有保存的有效步骤都参与补评。", "",
        "这是已有训练设计域上的任务适配结果。TransCAD本轮后期EOS训练退化，0分不能作为原论文方法能力。原闭环报告、STEP及权重保持不变；原报告的not_assessed描述其生成时状态，最新严格判断见本补评。"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--freecad-cmd", type=Path, default=Path("/usr/lib/freecad/bin/freecadcmd-python3"))
    parser.add_argument("--timeout", type=float, default=180.)
    parser.add_argument("--max-valid-steps", type=int, default=0, help="Reduced smoke only; never a full score")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.run_root, args.output_dir = args.run_root.resolve(), args.output_dir.resolve()
    args.freecad_cmd = args.freecad_cmd.resolve()
    if args.workers < 1 or args.timeout <= 0 or args.max_valid_steps < 0:
        parser.error("invalid worker/sample/timeout settings")
    if not args.freecad_cmd.is_file():
        parser.error("FreeCAD executable does not exist")
    reports, bindings = {}, {}
    for method in METHODS:
        path = args.run_root / (method + "_closedloop_full_v1/report.json")
        report = read_json(path)
        if (report["status"] != "COMPLETE_EVALUATION" or report["method"] != method
                or len(report["trajectories"]) != 720 or len(report["plan"]) != 720
                or sum(t["planned_steps"] for t in report["plan"]) != 1877):
            raise ValueError("incomplete_or_wrong_evaluation:" + method)
        if method != METHODS[0] and report["plan"] != reports[METHODS[0]]["plan"]:
            raise ValueError("four_method_plans_differ")
        reports[method] = report
        bindings[method] = dict(path=str(path), sha256=sha256(path))
    validate_output_directory(args.output_dir, args.run_root, reports, resume=args.resume)
    sources = [Path(__file__), ROOT / "external_baselines/strict_assessment.py",
               ROOT / "minimal_cad/cad_validation.py", ROOT / "minimal_cad/sketch_kernel_metrics.py"]
    config = dict(schema="external_baselines.offline_strict_config.v1", reports=bindings,
                  thresholds=DEFAULT_THRESHOLDS, source_sha256={str(p): sha256(p) for p in sources},
                  max_valid_steps=args.max_valid_steps, timeout=args.timeout,
                  freecad_cmd=str(args.freecad_cmd), freecad_binary_sha256=sha256(args.freecad_cmd),
                  point_metric_world_state="historical_transient_in_memory_boolean_vs_GT_STEP",
                  point_metric_sampling=dict(tessellation_tolerance=.2, external_point_limit=16384,
                                             historical_ours_point_limit=4096,
                                             identical_external_sampling=True, identical_ours_sampling=False),
                  scalar_and_kernel_world_state="serialized_STEP_reimport",
                  comparison_target="corresponding_recorded_outer_GT_STEP",
                  kernel_change_reference="actual_predicted_outer_input_STEP",
                  fixed_final_goal_success_assessed=False, gpu_used=False)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    config_path = args.output_dir / "config.json"
    if config_path.is_file():
        if read_json(config_path) != config:
            raise ValueError("resume_configuration_or_input_changed")
    else:
        atomic_json(config_path, config)
    jobs = []
    selected_valid = {m: 0 for m in METHODS}
    for method, report in reports.items():
        for trajectory in report["trajectories"]:
            for step in trajectory["steps"]:
                valid = step.get("executed") and step.get("solid_valid")
                if valid and args.max_valid_steps and selected_valid[method] >= args.max_valid_steps:
                    continue
                if valid:
                    selected_valid[method] += 1
                jobs.append((method, trajectory, step))
    started = time.time()
    status = dict(schema="external_baselines.offline_strict_status.v1", status="PREPARED", total_steps=len(jobs),
                  selected_valid_steps=selected_valid, completed_steps=0, errors=[], started_at=started)
    atomic_json(args.output_dir / "status.json", status)
    print(json.dumps(status), flush=True)
    if args.prepare_only:
        return
    assessments = {method: {} for method in METHODS}
    try:
        status["status"] = "RUNNING"
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(assess_one, method, trajectory, step, args): method
                       for method, trajectory, step in jobs}
            for future in as_completed(futures):
                method = futures[future]
                result = future.result()
                assessments[method][(result["trajectory_id"], result["view_id"], result["position"])] = result
                status["completed_steps"] += 1
                if status["completed_steps"] % 25 == 0 or status["completed_steps"] == len(jobs):
                    status.update(updated_at=time.time(), elapsed_seconds=time.time()-started,
                        strict_steps=sum(x["strict_success"] is True for a in assessments.values() for x in a.values()),
                        unavailable_steps=sum(x["strict_success"] is None for a in assessments.values() for x in a.values()))
                    atomic_json(args.output_dir / "status.json", status)
                    print(json.dumps(status), flush=True)
        if args.max_valid_steps:
            summary = dict(schema="external_baselines.offline_strict_smoke.v1", status="COMPLETE_SMOKE_ONLY",
                           scores_not_formal=True, selected_valid_steps=selected_valid,
                           assessed_steps={m:len(a) for m,a in assessments.items()},
                           strict_steps={m:sum(x['strict_success'] is True for x in a.values()) for m,a in assessments.items()},
                           unknown_steps={m:sum(x['strict_success'] is None for x in a.values()) for m,a in assessments.items()})
        else:
            summary = dict(schema="external_baselines.offline_strict_summary.v1", status="COMPLETE",
                           config=config, methods={m:aggregate_method(reports[m], assessments[m]) for m in METHODS})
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
