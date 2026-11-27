"""Plan and arithmetic for independent GT-state teacher-forced CAD evaluation.

GT state feedback is explicit here. No predicted state is ever a later input;
an all-steps pass is consequently not an autonomous closed-loop success.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sampling_for_step(trajectory_id, position):
    # Match the existing round03 autonomous run; changing the stage changes RNG.
    return dict(schema="minimal_cad.multiview_sampling.v1", trajectory_id=trajectory_id,
                view_id=0, round_id=0, position=int(position), stage="autonomous_eval",
                seed=20261016, raw_points=16384)


def build_plan(selection, summaries):
    trajectories = selection["trajectories"]
    plan, cursor = [], 0
    for number, trajectory in enumerate(trajectories):
        rows = trajectory.get("transitions") or trajectory.get("rows")
        if not isinstance(rows, list) or len(rows) != int(trajectory["length"]):
            raise ValueError("trajectory_length_mismatch")
        tid = str(trajectory["trajectory_id"])
        output = dict(trajectory_id=tid, trajectory_number=number, view_id=0,
                      planned_steps=len(rows), rows=[])
        for position, row in enumerate(rows):
            if int(row.get("position", position)) != position:
                raise ValueError("nonconsecutive_declared_positions")
            output["rows"].append(dict(
                trajectory_id=tid, position=position, row_index=cursor,
                sample_id=str(row["sample_id"]), canonical_step_index=int(row["step_index"]),
                current_step=str(row.get("current_step_path") or row.get("current_step")),
                target_step=str(row.get("next_step_path") or row.get("original_next_step")),
                goal_step=str(trajectory["goal_step_path"])))
            cursor += 1
        plan.append(output)
    validate_plan(plan, expected_trajectories=None, expected_steps=None)
    indexed = {t["trajectory_id"]: t for t in plan}
    declared = set()
    for summary in summaries:
        for trajectory in summary.get("trajectories", []):
            tid = trajectory["trajectory_id"]
            if tid not in indexed or tid in declared or int(trajectory.get("view_id", 0)) != 0:
                raise ValueError("historical_trajectory_identity_mismatch")
            if int(trajectory["planned_steps"]) != indexed[tid]["planned_steps"]:
                raise ValueError("historical_trajectory_length_mismatch")
            declared.add(tid)
        for step in summary.get("steps", []):
            tid, position = step["trajectory_id"], int(step["position"])
            if tid not in indexed or not 0 <= position < indexed[tid]["planned_steps"]:
                raise ValueError("historical_step_outside_plan")
            row = indexed[tid]["rows"][position]
            if (int(step["row"]) != row["row_index"]
                    or (step.get("source_sample_id") or step.get("sample_id")) != row["sample_id"]
                    or str(step["target_step"]) != row["target_step"]):
                raise ValueError("historical_step_identity_mismatch")
    if summaries and declared != set(indexed):
        raise ValueError("historical_plan_incomplete")
    return plan


def validate_plan(plan, expected_trajectories=720, expected_steps=1877):
    seen, samples, indices = set(), set(), set()
    for trajectory in plan:
        tid = trajectory["trajectory_id"]
        if tid in seen or Path(tid).name != tid or tid in ("", ".", ".."):
            raise ValueError("duplicate_or_unsafe_trajectory_id")
        seen.add(tid)
        rows = trajectory["rows"]
        if not rows or int(trajectory["planned_steps"]) != len(rows):
            raise ValueError("empty_or_truncated_trajectory")
        for position, row in enumerate(rows):
            if (int(row["position"]) != position or row["trajectory_id"] != tid
                    or row["sample_id"] in samples or int(row["row_index"]) in indices):
                raise ValueError("duplicate_or_invalid_step_identity")
            samples.add(row["sample_id"])
            indices.add(int(row["row_index"]))
            if any(row[k] in (None, "None", "") for k in ("current_step", "target_step", "goal_step")):
                raise ValueError("missing_declared_GT_state")
            if position and rows[position-1]["target_step"] != row["current_step"]:
                raise ValueError("discontinuous_GT_states")
        steps = [int(r["canonical_step_index"]) for r in rows]
        if any(b != a + 1 for a, b in zip(steps, steps[1:])):
            raise ValueError("nonconsecutive_canonical_steps")
    if expected_trajectories is not None and len(plan) != expected_trajectories:
        raise ValueError("unexpected_trajectory_count")
    if expected_steps is not None and len(samples) != expected_steps:
        raise ValueError("unexpected_step_count")
    return True


def select_plan(plan, start=0, end=None, limit_trajectories=0):
    end = len(plan) if end is None else end
    if (start < 0 or end > len(plan) or start >= end or limit_trajectories < 0):
        raise ValueError("invalid_trajectory_slice")
    selected = plan[start:end]
    return selected[:limit_trajectories] if limit_trajectories else selected


def validate_teacher_forced_step(step, declaration):
    for key in ("trajectory_id", "position", "sample_id", "current_step", "target_step"):
        if step.get(key) != declaration[key]:
            raise ValueError("teacher_forced_step_identity_mismatch:" + key)
    if step.get("observation_source") != "GT_current_STEP_teacher_forcing":
        raise ValueError("teacher_forced_input_source_mismatch")
    return True


def validate_resume(manifest, expected):
    if manifest != expected:
        raise ValueError("resume_manifest_mismatch")
    return True


def aggregate_teacher_forced(plan, records):
    """Fixed denominator; incomplete work remains pending, distinct from unknown."""
    validate_plan(plan, expected_trajectories=None, expected_steps=None)
    declarations = {(t["trajectory_id"], r["position"]): r for t in plan for r in t["rows"]}
    indexed = {}
    for record in records:
        key = record["trajectory_id"], int(record["position"])
        if key not in declarations or key in indexed:
            raise ValueError("duplicate_or_unplanned_record")
        validate_teacher_forced_step(record, declarations[key])
        if record.get("strict_success") is not True and record.get("strict_success") is not False and record.get("strict_success") is not None:
            raise ValueError("strict_verdict_must_be_tristate")
        indexed[key] = record
    totals, trajectories, failures = Counter(), [], Counter()
    by_position = {}
    for trajectory in plan:
        counts, verdicts = Counter(), []
        local = []
        for position in range(trajectory["planned_steps"]):
            record = indexed.get((trajectory["trajectory_id"], position))
            if record is None:
                verdict, status = None, "pending"
            else:
                local.append(record)
                verdict = record.get("strict_success")
                if record.get("pipeline_error"):
                    verdict = None
                elif record.get("executed") is not True or record.get("solid_valid") is not True:
                    verdict = False
                status = "pass" if verdict is True else "fail" if verdict is False else "unknown"
                failures.update(record.get("failure_checks", []))
                counts["executed"] += int(record.get("executed") is True)
                counts["solid_valid"] += int(record.get("solid_valid") is True)
                counts["inferred"] += int(record.get("inference_completed") is True)
            counts[status] += 1
            bucket = by_position.setdefault(str(position + 1), Counter())
            bucket["planned"] += 1
            bucket[status] += 1
            verdicts.append(verdict)
        execution_completed = len(local) == trajectory["planned_steps"] and all(r.get("executed") is True and r.get("solid_valid") is True for r in local)
        strict = False if any(v is False for v in verdicts) else True if all(v is True for v in verdicts) else None
        tstatus = ("pending" if counts["pending"] and strict is not False else
                   "pass" if strict is True else "fail" if strict is False else "unknown")
        totals.update(counts)
        totals["trajectory_" + tstatus] += 1
        totals["execution_completed_trajectories"] += int(execution_completed)
        trajectories.append(dict(trajectory_id=trajectory["trajectory_id"], planned_steps=trajectory["planned_steps"],
            attempted_steps=len(local), execution_completed=execution_completed,
            strict_completed=strict, status=tstatus, strict_steps=counts["pass"],
            failed_steps=counts["fail"], unknown_steps=counts["unknown"], pending_steps=counts["pending"]))
    n, m = len(plan), len(declarations)
    tp, tu, tpend = (totals["trajectory_" + k] for k in ("pass", "unknown", "pending"))
    return dict(planned_trajectories=n, planned_steps=m, attempted_steps=len(records),
        inferred_steps=totals["inferred"], executed_steps=totals["executed"], solid_valid_steps=totals["solid_valid"],
        strict_steps=totals["pass"], failed_steps=totals["fail"], unknown_steps=totals["unknown"], pending_steps=totals["pending"],
        strict_step_rate_lower_bound=totals["pass"]/m if m else 0,
        strict_step_rate_upper_bound=(totals["pass"]+totals["unknown"]+totals["pending"])/m if m else 0,
        strict_trajectories=tp, failed_trajectories=totals["trajectory_fail"], unknown_trajectories=tu, pending_trajectories=tpend,
        strict_trajectory_rate_lower_bound=tp/n if n else 0,
        strict_trajectory_rate_upper_bound=(tp+tu+tpend)/n if n else 0,
        execution_completed_trajectories=totals["execution_completed_trajectories"],
        pipeline_error_steps=sum(bool(r.get("pipeline_error")) for r in records),
        failure_checks=dict(failures), by_step_position={k:dict(v) for k,v in by_position.items()},
        trajectories=trajectories)
