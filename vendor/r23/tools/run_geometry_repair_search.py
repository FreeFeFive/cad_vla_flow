#!/usr/bin/env python3
"""Paired, serial geometry-repair experiments on the fixed R13 smoke checkpoint.

The launcher never reads a latest-training pointer. GT quality is recorded for
audit only; it never terminates a row or decides which queued branch to visit.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter

PACKAGE_ROOT = Path(__file__).resolve().parents[1]

TRAIN_RUN = Path("/data1/LFM_data/cad_vla_flow_runs/cad_flow_pointercad_all_q64_r13_full_20260827_192841")
SOURCE_RUN = TRAIN_RUN / "search_boundary_phase1_full32_serial_top8_20260906_214937"
DATASET_ROOT = Path("/data1/LFM_data/cad_vla_flow_runs/cad_flow_canonical_fusion_zero2cad_full_20260810_155949/dataset")
STAGES = ("skeleton", "profile_topology", "profile_geometry_fsq", "profile_geometry_residual", "parameter", "distance_residual")
SCHEMA = "cad_vla_flow.geometry_repair_search_r18.v1"


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_text(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(str(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_snapshot(path):
    """Cheap file identity check; hashes remain a one-time launch cost."""
    stat = Path(path).stat()
    return {"device": stat.st_dev, "inode": stat.st_ino, "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def check_checkpoint_snapshot(request):
    expected = request.get("checkpoint_file_snapshot")
    if expected is None:
        return  # Only legacy/mocked requests lack this; launch always records it.
    actual = file_snapshot(request["checkpoint"])
    if actual != expected:
        raise RuntimeError("Fixed checkpoint file changed during the experiment: "
                           + request["checkpoint"] + "; expected=" + json.dumps(expected)
                           + "; actual=" + json.dumps(actual))


def hash_stable_file(path):
    before = file_snapshot(path)
    digest = file_hash(path)
    after = file_snapshot(path)
    if before != after:
        raise RuntimeError("Checkpoint file changed while computing SHA256: " + str(path))
    return digest, after


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def validate_training(summary, config, allow_mismatch=False):
    actual = {"effective_train_rows": summary.get("effective_train_rows"),
              "steps": summary.get("steps"), "best_joint_step": summary.get("best_joint_step")}
    expected = {"effective_train_rows": 128, "steps": 320, "best_joint_step": 288}
    mismatch = {key: {"expected": value, "actual": actual[key]}
                for key, value in expected.items() if actual[key] != value}
    if summary.get("status") != "PASS":
        mismatch["status"] = {"expected": "PASS", "actual": summary.get("status")}
    training = config.get("training") or {}
    if training.get("max_train_steps") != 320:
        mismatch["config.training.max_train_steps"] = {"expected": 320, "actual": training.get("max_train_steps")}
    if mismatch and not allow_mismatch:
        raise ValueError("Refusing a different/incomplete training run: " + json.dumps(mismatch) +
                         ". Use --allow-checkpoint-mismatch only for an explicitly chosen new comparison.")
    return {"expected": expected, "actual": actual, "mismatch": mismatch,
            "explicit_mismatch_override": bool(allow_mismatch)}


def select_panel(panel, size):
    rows = panel.get("selected_rows")
    if not isinstance(rows, list) or len(rows) != 32:
        raise ValueError("The source panel must contain exactly 32 selected_rows")
    ids = [(row.get("split"), row.get("row_index")) for row in rows]
    if len(set(ids)) != 32 or Counter(split for split, _ in ids) != {"val": 16, "test": 16}:
        raise ValueError("The source panel must have 16 unique val and 16 unique test rows")
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for _, index in ids):
        raise ValueError("Invalid panel row index")
    wanted = {("val", 7), ("val", 111), ("test", 17), ("test", 108)}
    selected = rows if size == "full32" else [row for row in rows if (row["split"], row["row_index"]) in wanted]
    if len(selected) != (32 if size == "full32" else 4):
        raise ValueError("The fixed four smoke rows are missing from the source panel")
    return copy.deepcopy(selected)


def source_seeds(source_run, rows):
    with (source_run / "rollout_status.tsv").open(encoding="utf-8") as stream:
        values = list(csv.DictReader(stream, delimiter="\t"))
    seeds = {}
    for record in values:
        key = (record["split"], int(record["row_index"]))
        if key in seeds:
            raise ValueError("Duplicate source seed row: " + str(key))
        seeds[key] = int(record["seed"])
    for row in rows:
        key = (row["split"], row["row_index"])
        if key not in seeds:
            raise ValueError("Source seed missing: " + str(key))
        row["seed"] = seeds[key]


def make_config(source, mode, choices, repair_budget, max_seeds):
    # Fixed subset of make_nested_module_eval_config's contract. Keep this
    # launcher stdlib-only: importing cad_vla_flow/__init__ loads torch/sonata.
    config = copy.deepcopy(source)
    inference = config.setdefault("inference", {})
    geals = inference.setdefault("geals", {"schema": "cad_vla_flow.geals_search.v1"})
    if geals.get("schema") != "cad_vla_flow.geals_search.v1":
        raise ValueError("Source config has an incompatible GEALS contract")
    geals["enabled"] = False
    inference.setdefault("structured_search", {})["enabled"] = False
    inference["nested_module_topk"] = {
        "schema": "cad_vla_flow.nested_module_topk.v1", "enabled": True,
        "search_semantics": "serial_fixed_beam", "beam_width": 8,
        "skeleton_k": 8, "profile_topology_k": 8, "profile_topology_oversample_factor": 4,
        "profile_fsq_k": 8, "profile_fsq_mean_abs_bin_tolerance": 3.0,
        "profile_residual_trajectories": 8, "parameter_k": 8,
        "distance_residual_trajectories": 8, "maximum_complete_candidates": 64,
        "coverage_k_values": [1, 4, 8],
    }
    inference["candidate_count"] = 8
    inference["execute_top_k"] = 8
    config["inference"]["r18_search"] = {
        "selector": "gt_oracle" if mode == "diagnostic" else "model",
        "choices": list(choices), "max_stage_pages": 8,
    }
    config["inference"]["geometry_repair"] = {
        "enabled": True, "mode": mode, "repair_budget": repair_budget,
        "max_seeds": max_seeds, "initial_step_bins": 1.0,
        "min_step_bins": 0.125, "fscore_weight": 0.05,
        "diagnostic_only_gt_parents": mode == "diagnostic",
    }
    return config


def normalize_choices(choices):
    if not isinstance(choices, list) or not 1 <= len(choices) <= len(STAGES):
        raise ValueError("Search choices must be a prefix of one to six integers")
    if any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 8 for value in choices):
        raise ValueError("Search page choices must be integers in [0, 7]")
    return tuple(choices + [0] * (len(STAGES) - len(choices)))


def add_alternatives(frontier, alternatives, seen):
    queued = {tuple(item["choices"]) for item in frontier}
    for alternative in alternatives:
        key = normalize_choices(alternative.get("choices"))
        if key in seen or key in queued:
            continue
        stage = alternative.get("stage")
        if stage not in STAGES:
            raise ValueError("Unknown backtracking stage: " + str(stage))
        priority = finite(alternative.get("priority"))
        if priority is None:
            raise ValueError("Backtracking priority must be finite and model-derived")
        frontier.append({"choices": list(key), "stage": stage, "priority": priority})
        queued.add(key)


def pop_alternative(frontier, stage_visits):
    if not frontier:
        return None
    # Reserve retries for different stages instead of spending all retries on
    # almost identical final residual samples. No ground-truth field is used.
    frontier.sort(key=lambda item: (stage_visits.get(item["stage"], 0),
                                   -item["priority"], STAGES.index(item["stage"]), item["choices"]))
    chosen = frontier.pop(0)
    stage_visits[chosen["stage"]] = stage_visits.get(chosen["stage"], 0) + 1
    return chosen


def strict_pass(candidate):
    execution = candidate.get("execution") or {}
    metrics = execution.get("metrics") or {}
    result, target = finite(metrics.get("result_body_count")), finite(metrics.get("target_body_count"))
    return bool(candidate.get("next_step_quality_pass") is True and result is not None
                and target is not None and int(result) == int(target))


def candidate_counts(candidates):
    compiled_keys = set()
    no_hash = 0
    for candidate in candidates:
        if "compiled_action" not in candidate:
            continue
        geometry = candidate.get("compiled_action")
        if not isinstance(geometry, dict) or "profile_specs" not in geometry or "cad_action" not in geometry:
            no_hash += 1
            continue
        # Omit compiler diagnostics/provenance and model probabilities, which
        # can differ for an identical executable action. These are exactly the
        # fields handed to the executor, not a geometric-equivalence test.
        payload = {key: geometry.get(key) for key in
                   ("action", "cad_action", "profile_specs", "referenced_entities")}
        compiled_keys.add(hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
    return {
        "candidate_records": len(candidates),
        "compiled_records": sum("compiled_action" in item for item in candidates),
        "execution_attempt_records": sum(isinstance(item.get("execution"), dict) for item in candidates),
        "executed_records": sum((item.get("execution") or {}).get("executed") is True for item in candidates),
        "solid_valid_records": sum((item.get("execution") or {}).get("solid_valid") is True for item in candidates),
        "quality_pass_records": sum(item.get("next_step_quality_pass") is True for item in candidates),
        "strict_pass_records": sum(strict_pass(item) for item in candidates),
        "unique_compiled_payload_hashes": len(compiled_keys),
        "compiled_records_without_hashable_payload": no_hash,
        "hash_scope": "compiled action/cad_action/profile_specs/referenced_entities only; not geometric equivalence",
        "cross_pass_execution_deduplicated": False,
    }


def preselected(report):
    candidates = report.get("candidates") or []
    # Legacy selected_candidate_id is GT-quality prefiltered: never use it here.
    return next((item for item in candidates if item.get("pre_execution_rank") == 1), None)


def summarize_pass(report, report_path):
    search = report.get("r18_search")
    repair = report.get("geometry_repair")
    if not isinstance(search, dict) or not isinstance(repair, dict):
        raise ValueError("R18 rollout audit is missing; check the uploaded package and PYTHONPATH")
    baseline = report.get("candidates") or []
    attempts = repair.get("candidates") or []
    if not isinstance(attempts, list):
        raise ValueError("geometry_repair.candidates must be a list")
    return {"report": str(report_path), "search": search, "repair": repair,
            "baseline": baseline, "repair_attempts": attempts,
            "baseline_preselected_strict_pass": strict_pass(preselected(report) or {}),
            "baseline_oracle_strict_pass": any(strict_pass(item) for item in baseline),
            "repair_oracle_strict_pass": any(strict_pass(item) for item in baseline + attempts)}


def objective_selected(pass_results, include_repair):
    options = []
    for pass_index, result in enumerate(pass_results):
        repair = result["repair"]
        item = repair.get("selected" if include_repair else "baseline_selected")
        value = finite(repair.get("best_objective" if include_repair else "initial_objective"))
        if isinstance(item, dict) and value is not None:
            options.append((value, pass_index, str(item.get("candidate_id")), item))
    if not options:
        return {"available": False, "strict_pass": False, "candidate_id": None, "objective": None}
    best = min(options, key=lambda item: item[:3])
    return {"available": True, "strict_pass": strict_pass(best[3]),
            "candidate_id": best[2], "pass_index": best[1], "objective": best[0]}


def summarize_row(mode, row, results, queue_size, stop_reason):
    all_base = [item for result in results for item in result["baseline"]]
    all_repair = [item for result in results for item in result["repair_attempts"]]
    first = results[:1]
    eligible = any(bool(result["repair"].get("seeds_used", 0)) for result in results)
    conditional_after = mode == "diagnostic" and eligible and (
        any(result["repair"].get("eligible_baseline_strict_oracle") is True for result in results)
        or any(strict_pass(item) for item in all_repair))
    return {"mode": mode, "split": row["split"], "row_index": row["row_index"], "seed": row["seed"],
            "completed_passes": len(results), "remaining_frontier": queue_size, "stop_reason": stop_reason,
            "baseline_top1_strict_pass": bool(results and results[0]["baseline_preselected_strict_pass"]),
            "baseline8_oracle_strict_pass": bool(results and results[0]["baseline_oracle_strict_pass"]),
            "repair_only_oracle_strict_pass": bool(results and results[0]["repair_oracle_strict_pass"]),
            "search_without_repair_oracle_strict_pass": any(strict_pass(item) for item in all_base),
            "search_with_repair_oracle_strict_pass": any(strict_pass(item) for item in all_base + all_repair),
            "baseline8_metric_selected": objective_selected(first, False),
            "repair_only_selected": objective_selected(first, True),
            "search_without_repair_selected": objective_selected(results, False),
            "search_with_repair_selected": objective_selected(results, True),
            "baseline_counts": candidate_counts(all_base), "repair_counts": candidate_counts(all_repair),
            "all_counts": candidate_counts(all_base + all_repair),
            "diagnostic_eligible": bool(mode == "diagnostic" and eligible),
            "repair_seeds_available": eligible,
            "diagnostic_eligible_after_strict_pass": bool(conditional_after),
            "repair_rescued_row": bool(results and not results[0]["baseline_oracle_strict_pass"] and results[0]["repair_oracle_strict_pass"]),
            "search_and_repair_rescued_row": bool(results and not results[0]["baseline_oracle_strict_pass"] and any(strict_pass(item) for item in all_base + all_repair)),
            "repair_proposals_attempted": sum(int(result["repair"].get("attempt_count", 0)) for result in results),
            "repair_compile_failures": sum(int(result["repair"].get("compile_failures", 0)) for result in results),
            "reports": [result["report"] for result in results]}


def summarize_run(request, rows, completed, error=None):
    modes = {}
    keys = ("baseline_top1_strict_pass", "baseline8_oracle_strict_pass", "repair_only_oracle_strict_pass",
            "search_without_repair_oracle_strict_pass", "search_with_repair_oracle_strict_pass")
    for mode in request["modes"]:
        values = [row for row in rows if row["mode"] == mode]
        modes[mode] = {"rows_observed": len(values), "rows_completed": sum((mode, row["split"], row["row_index"]) in completed for row in values),
                      "rows_expected": len(request["rows"]),
                      "diagnostic_eligible_rows": sum(row["diagnostic_eligible"] for row in values),
                      "diagnostic_conditional_strict": {"count": sum(row["diagnostic_eligible_after_strict_pass"] for row in values),
                          "total": sum(row["diagnostic_eligible"] for row in values)},
                      "repair_rescued_rows": sum(row["repair_rescued_row"] for row in values),
                      "search_and_repair_rescued_rows": sum(row["search_and_repair_rescued_row"] for row in values),
                      "metrics": {key: {"count": sum(row[key] for row in values), "total": len(values)} for key in keys},
                      "selected_metrics": {key: {"count": sum(row[key]["strict_pass"] for row in values),
                          "available": sum(row[key]["available"] for row in values), "total": len(values)}
                          for key in ("baseline8_metric_selected", "repair_only_selected", "search_without_repair_selected", "search_with_repair_selected")},
                      "baseline_execution_records": sum(row["baseline_counts"]["executed_records"] for row in values),
                      "repair_execution_records": sum(row["repair_counts"]["executed_records"] for row in values),
                      "baseline_executor_attempts": sum(row["baseline_counts"]["execution_attempt_records"] for row in values),
                      "repair_executor_attempts": sum(row["repair_counts"]["execution_attempt_records"] for row in values),
                      "repair_execution_observed": any(row["repair_counts"]["executed_records"] > 0 for row in values),
                      "search_retry_observed": any(row["completed_passes"] > 1 for row in values),
                      "repair_proposals_attempted": sum(row["repair_proposals_attempted"] for row in values)}
    return {"schema": SCHEMA, "status": "FAIL" if error else ("PASS" if len(completed) == len(request["rows"]) * len(request["modes"]) else "RUNNING"),
            "technical_completion": not error and len(completed) == len(request["rows"]) * len(request["modes"]),
            "error": error, "modes": modes, "rows": rows,
            "interpretation": {"diagnostic": "GT selects stage prefixes and eligible repair seeds; not autonomous accuracy",
                "full_search": "model/diversity stage choices plus supplied single-step next_surface point-cloud repair objective; kernel/GT-action quality only audited",
                "observation_scope": "repair adds access to the desired single-step next_surface point cloud; this is not final-goal-only multi-step autonomous reconstruction",
                "oracle": "any evaluated candidate passes; not a deployable selector",
                "comparison": "same source panel, checkpoint and per-row seed; four ablations from recorded paired passes",
                "budgets": "bounded branch replay, not exhaustive tree search; per-pass 8 base candidates plus repair proposal budget; retries can repeat actions",
                "not_rl": "no model or value-function training; deterministic branch scheduling and geometric search"}}


def markdown_summary(summary):
    lines = ["# R18 几何修复与串行回退搜索", "", "技术状态: " + summary["status"], "",
             "diagnostic 使用真值筛选上游条件；full_search 按模型与指定单步目标点云选择。Oracle 是候选覆盖率，Selected 是实际评分选出的结果。", "",
             "修复额外使用 next_surface 单步目标点云反馈；这些结果不代表仅给最终目标点云的多步自主逆向能力。搜索只遍历预算内的备选分支。", ""]
    for mode, values in summary["modes"].items():
        lines.extend(["## " + mode, "", f"完成 {values['rows_completed']}/{values['rows_expected']}；已观察 {values['rows_observed']} 条；诊断可修复 {values['diagnostic_eligible_rows']} 条。", "",
                      "| 指标 | Strict通过/已观察 |", "| --- | ---: |"])
        for key, metric in values["metrics"].items():
            lines.append(f"| {key} | {metric['count']}/{metric['total']} |")
        for key, metric in values["selected_metrics"].items():
            lines.append(f"| {key} | {metric['count']}/{metric['total']} (评分可用 {metric['available']}) |")
        lines.extend(["", f"原始候选执行记录: {values['baseline_execution_records']}；修复执行记录: {values['repair_execution_records']}。", ""])
        lines.extend([f"repair_execution_observed={str(values['repair_execution_observed']).lower()}；search_retry_observed={str(values['search_retry_observed']).lower()}。", ""])
        lines.extend([f"相对本模式首轮原始8候选：仅修复新增成功 {values['repair_rescued_rows']} 条；搜索+修复新增成功 {values['search_and_repair_rescued_rows']} 条。", ""])
        if mode == "diagnostic":
            conditional = values["diagnostic_conditional_strict"]
            lines.extend([f"硬约束合格种子条件下 strict: {conditional['count']}/{conditional['total']}（分母为本轮实际可修复样本，不能预设为18）。", ""])
    if summary.get("error"):
        lines.extend(["错误：", "```", summary["error"], "```"])
    return "\n".join(lines) + "\n"


def process_starttime(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        return text[text.rfind(")") + 2:].split()[19]
    except (OSError, IndexError):
        return None


def launch(args):
    source_run, train_run = args.source_run.resolve(), args.train_run.resolve()
    config_path, checkpoint = train_run / "config_pointercad_all_q64.json", train_run / "best.pt"
    required = [config_path, checkpoint, train_run / "training_summary.json", source_run / "panel_rows.json",
                source_run / "rollout_status.tsv", args.dataset_root / "val.canonical.jsonl", args.dataset_root / "test.canonical.jsonl", Path(args.freecad_cmd)]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError("Required input missing/empty: " + str(path))
    panel, source = read_json(source_run / "panel_rows.json"), read_json(config_path)
    validation = validate_training(read_json(train_run / "training_summary.json"), source, args.allow_checkpoint_mismatch)
    rows = select_panel(panel, args.rows)
    source_seeds(source_run, rows)
    for row in rows:
        old_report = source_run / "rollouts" / row["split"] / f"row_{row['row_index']:06d}" / "profile_flow_rollout.json"
        previous_checkpoint = read_json(old_report).get("checkpoint")
        if previous_checkpoint != str(checkpoint) and not args.allow_checkpoint_mismatch:
            raise ValueError("Source rollout checkpoint differs from fixed checkpoint: " + str(previous_checkpoint))
    print("R18_PREFLIGHT " + json.dumps({"training_metadata": validation["actual"], "rows": len(rows),
                                       "checkpoint": str(checkpoint), "next": "hash checkpoint and launch"}), flush=True)
    checkpoint_hash, checkpoint_snapshot = hash_stable_file(checkpoint)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out_root or (train_run / f"geometry_repair_search_r18_{args.rows}_{stamp}")
    out = out.resolve()
    # Exclusive directory creation prevents mixing runs or overwriting evidence.
    out.mkdir(parents=False, exist_ok=False)
    modes = ["diagnostic", "full_search"] if args.modes == "both" else [args.modes]
    request = {"schema": SCHEMA, "package_root": str(PACKAGE_ROOT), "out_root": str(out),
               "source_run": str(source_run), "train_run": str(train_run), "source_config": str(config_path),
               "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
               "checkpoint_file_snapshot": checkpoint_snapshot,
               "source_config_sha256": file_hash(config_path), "source_panel_sha256": file_hash(source_run / "panel_rows.json"),
               "training_validation": validation, "dataset_root": str(args.dataset_root.resolve()),
               "python_bin": sys.executable, "freecad_cmd": args.freecad_cmd, "cuda_device": args.cuda_device,
               "rows": rows, "modes": modes, "max_passes": args.max_passes,
               "repair_budget": args.repair_budget, "max_seeds": args.max_seeds, "pass_timeout": args.pass_timeout,
               "created_at": dt.datetime.now().astimezone().isoformat()}
    atomic_json(out / "request.json", request)
    atomic_json(out / "source_config.json", source)
    atomic_json(out / "source_panel.json", panel)
    atomic_json(out / "panel_rows.json", {**panel, "selected_rows": rows, "r18_selection": args.rows})
    atomic_text(out / ".phase", "launching")
    log_path = out / "orchestrator.log"
    environment = os.environ.copy()
    environment.update({"CUDA_VISIBLE_DEVICES": args.cuda_device, "PYTHONUNBUFFERED": "1", "PYTHONNOUSERSITE": "1", "TOKENIZERS_PARALLELISM": "false"})
    environment.setdefault("CAD_VLA_BASE_ROOT", "/home/amax/LFM/CAD-VLA-POINTER")
    environment.setdefault("CAD_VLA_DATA_ROOT", "/data1/LFM_data/cad_vla_data_v1")
    environment.setdefault("SONATA_MODEL_PATH", "/data1/models-sht/models/sonata")
    environment.setdefault("SONATA_SOURCE", "/data1/models-sht/models/repos/sonata")
    environment["PYTHONPATH"] = ":".join([str(PACKAGE_ROOT / "src"), environment["CAD_VLA_BASE_ROOT"] + "/src", environment["SONATA_SOURCE"]])
    with log_path.open("w", encoding="utf-8") as stream:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(out)],
                                 stdout=stream, stderr=subprocess.STDOUT, cwd=str(PACKAGE_ROOT), env=environment, start_new_session=True)
    atomic_json(out / "process_identity.json", {"pid": child.pid, "starttime": process_starttime(child.pid)})
    atomic_text(out / ".pid", child.pid)
    print("R18_LAUNCH=PASS")
    print("PID=" + str(child.pid))
    print("OUT_ROOT=" + str(out))
    print("LOG=" + str(log_path))
    import shlex
    print("MONITOR=watch -n 10 " + shlex.join([sys.executable, str(PACKAGE_ROOT / "tools/monitor_geometry_repair_search.py"), "--run-dir", str(out)]))
    print("SUMMARY=" + str(out / "geometry_repair_search_summary.md"))
    print("SUMMARY_CMD=" + shlex.join(["cat", str(out / "geometry_repair_search_summary.md")]))


def run_pass(request, config_path, pass_dir, row):
    check_checkpoint_snapshot(request)
    command = [request["python_bin"], "-m", "cad_vla_flow.rollout_profile", "--config", str(config_path),
        "--checkpoint", request["checkpoint"], "--manifest", str(Path(request["dataset_root"]) / (row["split"] + ".canonical.jsonl")),
        "--dataset-split", row["split"], "--row-index", str(row["row_index"]), "--output-dir", str(pass_dir),
        "--device", "cuda", "--execute-top-k", "8", "--freecad-cmd", request["freecad_cmd"], "--seed", str(row["seed"])]
    atomic_json(pass_dir / "command.json", command)
    with (pass_dir / "rollout.log").open("w", encoding="utf-8") as log:
        # Child group is isolated: timeout kills only this pass and its FreeCAD children.
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=request["pass_timeout"])
        except BaseException as exc:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
            raise exc
    check_checkpoint_snapshot(request)
    if code:
        raise RuntimeError(f"Rollout process exit={code}: {pass_dir / 'rollout.log'}")
    report_path = pass_dir / "profile_flow_rollout.json"
    report = read_json(report_path)
    if report.get("checkpoint") != request["checkpoint"]:
        raise ValueError("Rollout checkpoint identity changed")
    return summarize_pass(report, report_path)


def worker(out):
    request = read_json(out / "request.json")
    source = read_json(out / "source_config.json")
    row_summaries, completed = {}, set()
    error, code = None, 0
    lock_stream = (out / ".worker.lock").open("a")
    fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "FINAL_STATUS.json").exists():
        raise RuntimeError("This run already has a final status; refusing to overwrite it")
    def interrupt(signum, frame):
        raise InterruptedError(f"Orchestrator interrupted by signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    def save_summary():
        summary = summarize_run(request, list(row_summaries.values()), completed, error)
        atomic_json(out / "geometry_repair_search_summary.json", summary)
        atomic_text(out / "geometry_repair_search_summary.md", markdown_summary(summary).rstrip())
        return summary
    try:
        atomic_text(out / ".phase", "running")
        status_path = out / "rollout_status.tsv"
        with status_path.open("x", encoding="utf-8") as status:
            status.write("mode\tsplit\trow_index\tpass_index\tseed\tprocess_exit\treport_status\telapsed_seconds\treport\n")
        save_summary()
        for row in request["rows"]:
            for mode in request["modes"]:
                key = (mode, row["split"], row["row_index"])
                row_dir = out / mode / "rollouts" / row["split"] / f"row_{row['row_index']:06d}"
                row_dir.mkdir(parents=True, exist_ok=False)
                frontier, seen, stage_visits, results = [], set(), {}, []
                choices, maximum = (0,) * 6, (1 if mode == "diagnostic" else request["max_passes"])
                stop_reason = "pass_budget_exhausted"
                for pass_index in range(maximum):
                    seen.add(choices)
                    pass_dir = row_dir / f"pass_{pass_index:03d}"
                    pass_dir.mkdir()
                    config_path = pass_dir / "config.json"
                    atomic_json(config_path, make_config(source, mode, choices, request["repair_budget"], request["max_seeds"]))
                    atomic_json(out / "progress.json", {"mode": mode, "split": row["split"], "row_index": row["row_index"],
                        "pass_index": pass_index, "choices": choices, "pass_dir": str(pass_dir), "completed_rows": len(completed),
                        "expected_rows": len(request["rows"]) * len(request["modes"]), "started_unix": time.time()})
                    started = time.monotonic()
                    print(f"RUN {mode} {row['split']}:{row['row_index']} pass={pass_index} choices={choices}", flush=True)
                    try:
                        result = run_pass(request, config_path, pass_dir, row)
                    except BaseException:
                        with status_path.open("a", encoding="utf-8") as status:
                            status.write(f"{mode}\t{row['split']}\t{row['row_index']}\t{pass_index}\t{row['seed']}\tERROR\tTECHNICAL_FAIL\t{int(time.monotonic()-started)}\t{pass_dir / 'rollout.log'}\n")
                        raise
                    expected_selector = "gt_oracle" if mode == "diagnostic" else "model"
                    if result["search"].get("selector") != expected_selector:
                        raise ValueError("R18 selector mismatch; refusing an invalid paired comparison")
                    results.append(result)
                    if mode == "full_search":
                        add_alternatives(frontier, result["search"].get("alternatives") or [], seen)
                    atomic_json(row_dir / "frontier.json", {"pending": frontier, "visited_choices": [list(item) for item in sorted(seen)],
                        "stage_visits": stage_visits, "selection_rule": "least-visited stage, then model priority; no quality-GT feedback"})
                    row_summaries[key] = summarize_row(mode, row, results, len(frontier), "in_progress")
                    atomic_json(row_dir / "row_summary.json", row_summaries[key])
                    with status_path.open("a", encoding="utf-8") as status:
                        status.write(f"{mode}\t{row['split']}\t{row['row_index']}\t{pass_index}\t{row['seed']}\t0\t{'PASS' if result['repair_oracle_strict_pass'] else 'FAIL'}\t{int(time.monotonic()-started)}\t{result['report']}\n")
                    save_summary()
                    if pass_index + 1 < maximum:
                        alternative = pop_alternative(frontier, stage_visits)
                        if alternative is None:
                            stop_reason = "frontier_exhausted"
                            break
                        choices = tuple(alternative["choices"])
                row_summaries[key] = summarize_row(mode, row, results, len(frontier), stop_reason)
                completed.add(key)
                atomic_json(row_dir / "row_summary.json", row_summaries[key])
                save_summary()
    except BaseException as exc:
        code = 30
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        summary = save_summary()
        final = {"schema": SCHEMA, "status": "PASS" if summary["technical_completion"] else "FAIL",
                 "technical_completion": summary["technical_completion"], "exit_code": code,
                 "completed_mode_rows": len(completed), "expected_mode_rows": len(request["rows"]) * len(request["modes"]),
                 "error": error, "geometry_success_is_separate": True, "modes": summary["modes"]}
        atomic_json(out / "FINAL_STATUS.json", final)
        atomic_text(out / ".evaluation_exit_code", code)
        atomic_text(out / ".phase", "complete" if summary["technical_completion"] else "failed")
        lock_stream.close()
        print(json.dumps(final, ensure_ascii=False), flush=True)
    return code


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--rows", choices=("smoke4", "full32"), default="smoke4")
    parser.add_argument("--modes", choices=("both", "diagnostic", "full_search"), default="both")
    parser.add_argument("--train-run", type=Path, default=TRAIN_RUN)
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--freecad-cmd", default=os.environ.get("FREECAD_CMD", "/usr/lib/freecad/bin/freecadcmd-python3"))
    parser.add_argument("--cuda-device", default=os.environ.get("CUDA_DEVICE", "3"))
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--repair-budget", type=int, default=32)
    parser.add_argument("--max-seeds", type=int, default=2)
    parser.add_argument("--pass-timeout", type=int, default=3600)
    parser.add_argument("--allow-checkpoint-mismatch", action="store_true")
    args = parser.parse_args()
    if min(args.max_passes, args.repair_budget, args.max_seeds, args.pass_timeout) <= 0:
        parser.error("all budgets must be positive")
    return args


def main():
    args = parse_args()
    if args.worker:
        return worker(args.worker.resolve())
    launch(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
