"""One offline, serialized-STEP quality protocol for all five saved actors.

No actor is called and no CAD edit is replayed. Historical point measurements
are deliberately ignored: every valid saved output uses the same measurement
protocol, with necessary-condition short circuits before expensive checks.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import time

from external_baselines.strict_assessment import classify_step
from minimal_cad.cad_validation import DEFAULT_THRESHOLDS
from tools.assess_external_strict import atomic_json, read_json, worker_payload

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ours", "deepcad", "transcad", "react", "cddm")
NAMES = {"ours": "Ours+DAgger", "deepcad": "DeepCAD", "transcad": "TransCAD",
         "react": "ReACT", "cddm": "CDDM-PC"}
POINT_LIMIT = 16384
TESSELLATION_TOLERANCE = 0.2


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def deterministic_points(shape, limit=POINT_LIMIT, tolerance=TESSELLATION_TOLERANCE):
    """Legacy renderer's ordered tessellation vertices and deterministic stride."""
    points = []
    try:
        vertices, _ = shape.tessellate(tolerance)
        points = [(float(v.x), float(v.y), float(v.z)) for v in vertices]
    except Exception:
        pass
    if not points:
        box = shape.BoundBox
        points = [(float(x), float(y), float(z))
                  for x in (box.XMin, box.XMax) for y in (box.YMin, box.YMax)
                  for z in (box.ZMin, box.ZMax)]
    if len(points) > limit:
        stride = max(1, int(math.ceil(len(points) / float(limit))))
        points = points[::stride][:limit]
    if not all(math.isfinite(v) for point in points for v in point):
        raise ValueError("nonfinite_tessellation_points")
    return points


def point_metrics(prediction_shape, target_shape, limit=POINT_LIMIT,
                  tolerance=TESSELLATION_TOLERANCE):
    """Exact Euclidean nearest neighbors; no approximate KD-tree search."""
    import numpy as np
    from scipy.spatial import cKDTree

    pred = deterministic_points(prediction_shape, limit, tolerance)
    goal = deterministic_points(target_shape, limit, tolerance)
    a = cKDTree(goal).query(pred, k=1, eps=0, p=2, workers=1)[0]
    b = cKDTree(pred).query(goal, k=1, eps=0, p=2, workers=1)[0]
    box = target_shape.BoundBox
    diagonal = max(math.sqrt(box.XLength**2 + box.YLength**2 + box.ZLength**2), 1e-8)
    threshold = 0.02 * diagonal
    precision, recall = float(np.mean(a <= threshold)), float(np.mean(b <= threshold))
    # Python sum preserves the historical renderer's ordered reduction.
    chamfer = 0.5 * (sum(float(v) for v in a) / len(a) + sum(float(v) for v in b) / len(b))
    return dict(point_metric_available=True, point_count_pred=len(pred), point_count_gt=len(goal),
                point_chamfer=chamfer, point_chamfer_norm=chamfer / diagonal,
                point_fscore_2pct=2 * precision * recall / max(precision + recall, 1e-12),
                point_threshold_2pct=threshold, point_target_bbox_diagonal=diagonal,
                point_nearest_neighbor_algorithm="scipy.cKDTree_exact_eps0_p2")


def classify_unified(step, measured=None):
    """Read quality ONLY from this common protocol, never historical flags."""
    quality = dict(measured or {})
    if quality.get("point_metric_available") is not True:
        for key in ("point_chamfer_norm", "point_fscore_2pct"):
            quality.pop(key, None)
    replacement = dict(step)
    replacement["execution"] = {"metrics": quality}
    replacement["metrics"] = quality
    result = classify_step(replacement, measured=quality if measured is not None else None)
    valid = (step.get("executed") is True and step.get("solid_valid") is True
             and bool(step.get("output_step")))
    result["requires_measurement"] = bool(valid and measured is None)
    if result["requires_measurement"]:
        result["status"] = "needs_measurement"
    result["point_metric_scope"] = "common_serialized_STEP_reimport"
    return result


def validate_normalized_report(report):
    """Check the full declared plan and the actual autonomous predecessor chain."""
    plans = {}
    for p in report["plan"]:
        key = str(p["trajectory_id"]), int(p.get("view_id", 0))
        if Path(key[0]).name != key[0] or key[0] in ("", ".", ".."):
            raise ValueError("unsafe_trajectory_id")
        if key in plans or int(p["planned_steps"]) <= 0:
            raise ValueError("duplicate_or_empty_plan")
        if int(p.get("declared_steps", p["planned_steps"])) != int(p["planned_steps"]):
            raise ValueError("truncated_plan")
        plans[key] = int(p["planned_steps"])
    seen = set()
    for trajectory in report["trajectories"]:
        key = str(trajectory["trajectory_id"]), int(trajectory.get("view_id", 0))
        if key not in plans or key in seen:
            raise ValueError("duplicate_or_unplanned_trajectory")
        seen.add(key)
        steps = trajectory["steps"]
        if [s["position"] for s in steps] != list(range(len(steps))) or len(steps) > plans[key]:
            raise ValueError("noncontiguous_or_out_of_plan_steps")
        previous = None
        for step in steps:
            if previous is not None:
                if not (previous.get("executed") is True and previous.get("solid_valid") is True):
                    raise ValueError("steps_after_execution_failure")
                if Path(step["input_step"]).resolve() != Path(previous["output_step"]).resolve():
                    raise ValueError("outer_predecessor_mismatch")
            previous = step
    if seen != set(plans):
        raise ValueError("missing_trajectory_receipt")


def _normalize_external(report):
    result = {"method": report["method"], "plan": report["plan"],
              "checkpoint": report["checkpoint"], "trajectories": []}
    for trajectory in report["trajectories"]:
        normalized = {k: trajectory[k] for k in ("trajectory_id", "view_id", "planned_steps")}
        normalized["steps"] = []
        for step in trajectory["steps"]:
            row = {k: step.get(k) for k in ("position", "sample_id", "executed", "solid_valid",
                "input_step", "input_step_sha256", "output_step", "output_step_sha256",
                "target_step_measurement_only")}
            row["source_kind"] = "external"
            if step.get("executed") is True and step.get("solid_valid") is True:
                last = step["execution"]["internal_steps"][-1]
                if Path(last["output_step"]).resolve() != Path(row["output_step"]).resolve():
                    raise ValueError("outer_output_not_final_EXT")
                row.update(worker_script=str(Path(row["output_step"]).parent / "execute.py"),
                           worker_sha256=last["worker_sha256"],
                           target_step_sha256=sha256(row["target_step_measurement_only"]))
            normalized["steps"].append(row)
        result["trajectories"].append(normalized)
    return result


def _normalize_ours(summaries):
    result = {"method": "ours", "plan": [], "trajectories": [],
              "checkpoint": summaries[0]["checkpoint"]}
    if len({s["checkpoint_sha256"] for s in summaries}) != 1:
        raise ValueError("ours_shard_checkpoints_differ")
    for summary in summaries:
        if (summary["status"] != "COMPLETE" or summary.get("rollin_policy") != "autonomous_actor"
                or summary.get("gt_state_feedback_used") is not False):
            raise ValueError("ours_not_complete_autonomous_evaluation")
        index = {}
        for step in summary["steps"]:
            key = step["trajectory_id"], int(step.get("view_id", 0))
            index.setdefault(key, []).append(step)
        for trajectory in summary["trajectories"]:
            key = trajectory["trajectory_id"], int(trajectory.get("view_id", 0))
            planned = int(trajectory["planned_steps"])
            result["plan"].append(dict(trajectory_id=key[0], view_id=key[1],
                                       planned_steps=planned, declared_steps=planned))
            normalized = dict(trajectory_id=key[0], view_id=key[1], planned_steps=planned, steps=[])
            for step in index.pop(key, []):
                row = {k: step.get(k) for k in ("position", "sample_id", "executed", "solid_valid")}
                row.update(input_step=step["current_step"],
                           target_step_measurement_only=step.get("target_step"),
                           output_step=None, source_kind="ours")
                if step.get("executed") is True and step.get("solid_valid") is True:
                    case_path = Path(step["case_path"])
                    case = read_json(case_path)
                    for k in ("trajectory_id", "position", "sample_id", "executed", "solid_valid",
                              "current_step", "target_step"):
                        if case.get(k) != step.get(k):
                            raise ValueError("ours_case_identity_mismatch:" + k)
                    execution = case["cad"]["execution"]
                    if execution["executed"] is not True or execution["solid_valid"] is not True:
                        raise ValueError("ours_case_execution_flags_mismatch")
                    output = execution["output_step"]
                    row.update(output_step=output, output_step_sha256=sha256(output),
                        input_step_sha256=sha256(row["input_step"]),
                        target_step_sha256=sha256(row["target_step_measurement_only"]),
                        source_case=str(case_path), source_case_sha256=sha256(case_path),
                        worker_script=str(Path(output).parent / "execute.py"),
                        worker_sha256=execution["metrics"]["worker_sha256"])
                normalized["steps"].append(row)
            result["trajectories"].append(normalized)
        if index:
            raise ValueError("unplanned_ours_steps")
    return result


def load_reports(ours_root, external_root):
    """Bind immutable historical receipts; never alter their score fields."""
    ours_root, external_root = Path(ours_root), Path(external_root)
    bindings, summaries = {}, []
    for i in range(2):
        path = ours_root / f"round03_autonomous_gpu{i}" / "summary.json"
        summaries.append(read_json(path))
        bindings[f"ours_gpu{i}"] = dict(path=str(path.resolve()), sha256=sha256(path))
    reports = {"ours": _normalize_ours(summaries)}
    for method in METHODS[1:]:
        path = external_root / f"{method}_closedloop_full_v1" / "report.json"
        report = read_json(path)
        if report["status"] != "COMPLETE_EVALUATION" or report["method"] != method:
            raise ValueError("incomplete_external_evaluation:" + method)
        reports[method] = _normalize_external(report)
        bindings[method] = dict(path=str(path.resolve()), sha256=sha256(path))
    expected = None
    common_steps = {}
    for method, report in reports.items():
        validate_normalized_report(report)
        plan = {(p["trajectory_id"], p.get("view_id", 0)): p["planned_steps"] for p in report["plan"]}
        if len(plan) != 720 or sum(plan.values()) != 1877:
            raise ValueError("wrong_720_1877_full_denominators:" + method)
        if expected is not None and plan != expected:
            raise ValueError("five_method_plans_differ")
        expected = plan
        for trajectory in report["trajectories"]:
            for step in trajectory["steps"]:
                key = trajectory["trajectory_id"], trajectory["view_id"], step["position"]
                identity = step["sample_id"], str(Path(step["target_step_measurement_only"]).resolve())
                if key in common_steps and common_steps[key] != identity:
                    raise ValueError("five_method_recorded_GT_or_sample_differs")
                common_steps[key] = identity
    return reports, bindings


def verify_step(step):
    if not (step.get("executed") is True and step.get("solid_valid") is True):
        return {}
    paths = {"result": step["output_step"], "current": step["input_step"],
             "target": step["target_step_measurement_only"]}
    provenance = {}
    for key, original in (("result", "output_step_sha256"), ("current", "input_step_sha256"),
                          ("target", "target_step_sha256")):
        path = Path(paths[key]).resolve()
        digest = sha256(path)
        if digest != step[original]:
            raise ValueError("saved_STEP_hash_mismatch:" + key)
        provenance[key], provenance[key + "_sha256"] = str(path), digest
    script = Path(step["worker_script"])
    if sha256(script) != step["worker_sha256"]:
        raise ValueError("original_worker_hash_mismatch")
    payload = worker_payload(script)
    if (Path(payload["output_step"]).resolve() != Path(provenance["result"])
            or Path(payload["target_step"]).resolve() != Path(provenance["target"])):
        raise ValueError("original_worker_target_or_output_mismatch")
    if step["source_kind"] == "ours":
        if Path(payload["current_step"]).resolve() != Path(provenance["current"]):
            raise ValueError("ours_worker_outer_predecessor_mismatch")
        if sha256(step["source_case"]) != step["source_case_sha256"]:
            raise ValueError("ours_case_hash_changed")
        provenance.update(source_case=step["source_case"], source_case_sha256=step["source_case_sha256"])
    provenance.update(original_worker_sha256=step["worker_sha256"],
        current_is_outer_predecessor=True, point_metric_world_state="serialized_STEP_reimport",
        point_sample_count_limit=POINT_LIMIT, tessellation_tolerance=TESSELLATION_TOLERANCE)
    return provenance


WORKER_FOOTER = r'''
from pathlib import Path
import Part
request = json.loads(Path(REQUEST_PATH_LITERAL).read_text())

def read_shape(path):
    result = Part.Shape()
    result.read(path)
    return result

def serialized_summary(shape):
    solids = list(shape.Solids)
    return dict(valid=bool(shape.isValid()) and bool(solids)
                and all(s.isValid() and abs(float(s.Volume)) > 1e-12 for s in solids),
                container_valid=bool(shape.isValid()), volume=abs(float(shape.Volume)),
                area=abs(float(shape.Area)), body_count=len(solids))

out = dict(serialized_result_metric_available=False, point_metric_available=False,
           kernel_metric_available=False, point_metric_world_state="serialized_STEP_reimport")
try:
    pred_shape, goal_shape = read_shape(request["result"]), read_shape(request["target"])
    pred, goal = serialized_summary(pred_shape), serialized_summary(goal_shape)
    base = serialized_summary(read_shape(request["current"]))
    out.update(serialized_result_metric_available=True,
        serialized_result_valid=pred["valid"], serialized_result_container_valid=pred["container_valid"],
        serialized_result_body_count=pred["body_count"], serialized_target_body_count=goal["body_count"],
        serialized_result_volume=pred["volume"], serialized_target_volume=goal["volume"],
        serialized_current_volume=base["volume"], serialized_result_area=pred["area"],
        serialized_target_area=goal["area"], serialized_target_valid=goal["valid"],
        serialized_volume_rel_error=abs(pred["volume"]-goal["volume"])/max(goal["volume"],1e-9),
        serialized_area_rel_error=abs(pred["area"]-goal["area"])/max(goal["area"],1e-9))
    bounds = request["thresholds"]
    cheap_pass = (pred["valid"] and goal["valid"] and pred["body_count"] == goal["body_count"]
        and out["serialized_volume_rel_error"] <= bounds["max_volume_rel_error"]
        and out["serialized_area_rel_error"] <= bounds["max_area_rel_error"])
    if cheap_pass:
        out.update(point_metrics(pred_shape, goal_shape, request["point_sample_count"],
                                 request["tessellation_tolerance"]))
        point_pass = (out["point_chamfer_norm"] <= bounds["max_point_chamfer_norm"]
                      and out["point_fscore_2pct"] >= bounds["min_point_fscore_2pct"])
        if point_pass:
            out.update(measure_isolated_booleans(lambda:read_shape(request["result"]),
                lambda:read_shape(request["target"]), lambda:read_shape(request["current"])))
            out["kernel_evaluation_status"] = "measured" if out["kernel_metric_available"] else "unavailable"
        else:
            out["kernel_evaluation_status"] = "not_required_known_point_failure"
    else:
        out["kernel_evaluation_status"] = "not_required_known_serialized_quality_failure"
except Exception as error:
    out["measurement_error"] = type(error).__name__ + ":" + str(error)
Path(request["output"]).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
'''


def run_measurement(paths, directory, *, freecad_cmd, timeout):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    kernel = (ROOT / "minimal_cad/sketch_kernel_metrics.py").read_text()
    script = directory / "measure.py"
    functions = inspect.getsource(deterministic_points) + "\n\n" + inspect.getsource(point_metrics)
    source = (kernel + f"\nPOINT_LIMIT={POINT_LIMIT}\nTESSELLATION_TOLERANCE={TESSELLATION_TOLERANCE}\n"
              + functions + "\n" + WORKER_FOOTER.replace("REQUEST_PATH_LITERAL", repr(str(directory / "request.json"))))
    script.write_text(source)
    request = {key: paths[key] for key in ("result", "target", "current")}
    request.update(output=str(directory / "metrics.json"), thresholds=DEFAULT_THRESHOLDS,
                   point_sample_count=POINT_LIMIT, tessellation_tolerance=TESSELLATION_TOLERANCE)
    atomic_json(directory / "request.json", request)
    start = time.time()
    receipt = dict(worker_sha256=sha256(script), request_sha256=sha256(directory / "request.json"),
                   started_at=start, geometry_files_modified=False)
    try:
        completed = subprocess.run([str(freecad_cmd), "--user-cfg", str(directory / "user.cfg"),
            "--system-cfg", str(directory / "system.cfg"), str(script)],
            capture_output=True, text=True, check=False, timeout=timeout,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        receipt.update(returncode=completed.returncode, stdout_tail=completed.stdout[-2000:],
                       stderr_tail=completed.stderr[-2000:])
        if completed.returncode != 0 or not (directory / "metrics.json").is_file():
            raise RuntimeError("unified_measurement_worker_failed:" + str(completed.returncode))
        measured = read_json(directory / "metrics.json")
        receipt["metrics_sha256"] = sha256(directory / "metrics.json")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        measured = dict(kernel_metric_available=False, measurement_error=type(error).__name__ + ":" + str(error))
        receipt["error"] = measured["measurement_error"]
        atomic_json(directory / "metrics.json", measured)
        receipt["metrics_sha256"] = sha256(directory / "metrics.json")
    receipt["elapsed_seconds"] = time.time() - start
    atomic_json(directory / "worker_receipt.json", receipt)
    return measured, receipt
