#!/usr/bin/env python3
"""ReACT GT-state teacher forcing with its own predicted token history.

Only the current CAD state is reset to GT at each native edit. Earlier model
tokens, observed rewards and exclusive scaffolds remain autonomous. The actual
512-point XYZ/normal observations are reused from the completed Ours GT-state
experiment; no Ours features, action labels or predictions enter ReACT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.dataset import DEFAULT_SOURCE, SCHEMA as DATASET_SCHEMA, file_sha256
from external_baselines.failures import is_infrastructure_oom
from external_baselines.native_codec import RepresentationError
from tools.run_external_baseline_closed_loop import (
    _initial_return, _template_task, atomic_json, canonical_trajectories,
    sample_native_actions,
)

SCHEMA = "external_baselines.react_gt_state_teacher_forced.v1"
HISTORY_POLICY = "previous_predicted_tokens_actual_rewards_exclusive_scaffolds_no_GT_actions_no_reset_no_truncation"
POINT_KEYS = ("current_points", "current_normals", "goal_points", "goal_normals")
FRAME_KEYS = ("normalization_center", "normalization_scale")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--gt-state-reference-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--max-trajectories", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--freecad-cmd", default="/usr/lib/freecad/bin/freecadcmd-python3")
    p.add_argument("--react-initial-return", type=float)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args(argv)
    if a.output_dir.exists():
        p.error("output-dir exists; refusing to overwrite")
    if a.start < 0 or (a.end is not None and a.end <= a.start) or a.max_trajectories < 0 or a.cpu_threads < 1:
        p.error("invalid trajectory range, limit or thread count")
    if len(a.checkpoint_sha256) != 64 or any(x not in "0123456789abcdef" for x in a.checkpoint_sha256):
        p.error("checkpoint-sha256 must be a lowercase SHA256 digest")
    # These fields are consumed by the unchanged shared native sampler.
    a.raw_points = 16384
    return a


def tensor_sha(value):
    v = value.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(v.dtype).encode())
    h.update(str(tuple(v.shape)).encode())
    h.update(v.numpy().tobytes())
    return h.hexdigest()


def reference_case(root, trajectory_id, position):
    """Use only final shard records, excluding smoke and preflight artifacts."""
    matches = [p / trajectory_id / f"step_{position:03d}" / "case.json"
               for p in sorted(root.glob("shard_gpu*")) if p.is_dir()]
    matches = [p for p in matches if p.is_file()]
    if len(matches) != 1:
        raise ValueError(f"expected one reference case for {trajectory_id}:{position}, found {len(matches)}")
    return matches[0]


def load_reference(path, row, trajectory_id, position, *, expected=None):
    """Read the reference's observation fields; never read its predicted action."""
    case = json.loads(path.read_text())
    identity = (case.get("trajectory_id"), case.get("position"), case.get("sample_id"), case.get("view_id"))
    if identity != (trajectory_id, position, row["sample_id"], 0):
        raise ValueError("GT reference identity mismatch")
    if case.get("observation_source") != "GT_current_STEP_teacher_forcing" or not case.get("inference_completed"):
        raise ValueError("GT reference is not a completed GT-state observation")
    for key, target in (("current_step", row["current_step"]), ("target_step", row["target_step"])):
        if Path(case[key]).resolve() != Path(target).resolve():
            raise ValueError(f"GT reference {key} mismatch")
    points_path = Path(case["work_directory"]) / "actor_point_inputs.pt"
    if not points_path.resolve().is_relative_to(path.parent.resolve()):
        raise ValueError("GT reference point asset escaped its case directory")
    points_hash = file_sha256(points_path)
    if case.get("artifact_sha256", {}).get(str(points_path)) != points_hash:
        raise ValueError("GT reference point asset hash mismatch")
    values = torch.load(points_path, map_location="cpu", weights_only=True)
    if set(values) != set(POINT_KEYS + FRAME_KEYS):
        raise ValueError("GT reference point asset contains unexpected fields")
    for key in POINT_KEYS:
        x = values[key]
        if not isinstance(x, torch.Tensor) or x.shape != (512, 3) or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"invalid GT reference tensor: {key}")
    if values["normalization_center"].shape != (3,) or values["normalization_scale"].numel() != 1:
        raise ValueError("invalid GT reference frame shapes")
    if not all(torch.isfinite(values[k]).all() for k in FRAME_KEYS) or float(values["normalization_scale"]) <= 0:
        raise ValueError("invalid GT reference frame")
    receipt = case["sampling_receipt"]
    for key, value in dict(trajectory_id=trajectory_id, position=position, view_id=0, round_id=0,
                           stage="autonomous_eval", seed=20261016, raw_points=16384, input_points=512).items():
        if receipt.get(key) != value:
            raise ValueError(f"GT reference sampling mismatch: {key}")
    declaration = dict(case_path=str(path.resolve()), case_sha256=file_sha256(path),
                       point_inputs_path=str(points_path.resolve()), point_inputs_sha256=points_hash,
                       tensor_sha256={k: tensor_sha(values[k]) for k in POINT_KEYS + FRAME_KEYS},
                       sampling_receipt=receipt)
    if expected is not None and declaration != expected:
        raise ValueError("GT reference changed after preflight")
    return values, declaration


def point_inputs(values, device):
    # Stored XYZ are already in the canonical normalized frame.
    current = torch.cat((values["current_points"], values["current_normals"]), -1).unsqueeze(0).to(device)
    goal = torch.cat((values["goal_points"], values["goal_normals"]), -1).unsqueeze(0).to(device)
    return current, goal


def verify_fixed_goal(values, fixed):
    for key in ("goal_points", "goal_normals") + FRAME_KEYS:
        if not torch.equal(values[key], fixed[key]):
            raise ValueError(f"GT reference changes fixed goal population/order or frame: {key}")


def validate_history(history, previous, goal_count=512):
    keys = {"commands", "parameters", "returns", "scaffolds", "remaining_return", "scaffold_mask"}
    if set(history) != keys:
        raise ValueError("invalid saved ReACT history fields")
    commands = history["commands"]
    if (commands.ndim != 2 or commands.shape[0] != 1 or commands.shape[1] < 1
            or commands.dtype != torch.long or torch.any((commands < 0) | (commands > 5))):
        raise ValueError("invalid saved ReACT command history")
    n = commands.shape[1]
    shapes = dict(parameters=(1, n, 16), returns=(1, n), scaffolds=(1, n, goal_count),
                  remaining_return=(1,), scaffold_mask=(1, goal_count))
    for key, shape in shapes.items():
        if tuple(history[key].shape) != shape or not torch.isfinite(history[key]).all():
            raise ValueError(f"invalid saved ReACT history tensor: {key}")
    if history["parameters"].dtype != torch.long or torch.any((history["parameters"] < -1) | (history["parameters"] > 255)):
        raise ValueError("invalid saved ReACT parameter history")
    if any(history[k].dtype != torch.bool for k in ("scaffolds", "scaffold_mask")):
        raise ValueError("invalid saved ReACT scaffold history")
    if previous is not None:
        old_n = previous["commands"].shape[1]
        if n <= old_n:
            raise ValueError("ReACT history did not advance")
        for key in ("commands", "parameters", "returns", "scaffolds"):
            if not torch.equal(history[key][:, :old_n].cpu(), previous[key].cpu()):
                raise ValueError(f"ReACT history rewrote its prefix: {key}")
    return history


def recover_history(step_dir, previous, device):
    path = step_dir / "predicted_react_history.pt"
    if not path.exists():
        return previous
    history = torch.load(path, map_location="cpu", weights_only=True)
    validate_history(history, previous)
    return {k: v.to(device) for k, v in history.items()}


def aggregate(trajectories, planned_tasks, planned_steps):
    steps = [r for t in trajectories for r in t["steps"]]
    return dict(planned_trajectory_instances=planned_tasks, planned_steps=planned_steps,
                completed_trajectory_records=len(trajectories), completed_step_records=len(steps),
                inferred_steps=sum(bool(s["inference_completed"]) for s in steps),
                decoded_steps=sum(bool(s.get("decoded_prediction_available")) for s in steps),
                executed_steps=sum(bool(s["executed"]) for s in steps),
                solid_valid_steps=sum(bool(s["solid_valid"]) for s in steps),
                history_blocked_steps=sum(bool(s.get("history_blocked")) for s in steps),
                pipeline_error_steps=sum(bool(s.get("pipeline_error")) for s in steps),
                execution_completed_trajectory_instances=sum(bool(t["execution_completed"]) for t in trajectories),
                strict_success_assessed=False)


def run_trajectory(args, instance, declarations, language, model, device, initial_return):
    from external_baselines.execution import NativeCADExecutor
    tid = instance["trajectory_id"]
    directory = args.output_dir / tid / "view_00"
    directory.mkdir(parents=True, exist_ok=False)
    result = dict(trajectory_id=tid, view_id=0, planned_steps=len(instance["rows"]), steps=[],
                  execution_completed=False, react_history_policy=HISTORY_POLICY)
    history, history_error = None, None
    for position, row in enumerate(instance["rows"]):
        step_dir = directory / f"step_{position:03d}"
        step_dir.mkdir()
        record = dict(position=position, sample_id=row["sample_id"], canonical_step_index=row["canonical_step_index"],
                      input_step=row["current_step"], input_step_sha256=file_sha256(Path(row["current_step"])),
                      target_step_measurement_only=row["target_step"], observation_source="GT_current_STEP_teacher_forcing",
                      inference_completed=False, executed=False, solid_valid=False, output_step=None, error=None,
                      reference_observation=declarations[position], react_history_tokens_before=0 if history is None
                      else history["commands"].shape[1], react_history_policy=HISTORY_POLICY)
        try:
            values, _ = load_reference(Path(declarations[position]["case_path"]), row, tid, position,
                                        expected=declarations[position])
            task = _template_task(row, language)
            if not np.array_equal(task["center"], values["normalization_center"].numpy()) or task["scale"] != float(values["normalization_scale"]):
                raise ValueError("reference and canonical task normalization disagree")
            current, goal = point_inputs(values, device)
            tokens = torch.tensor([task["ids"]], dtype=torch.long, device=device)
            record.update(language_text=task["text"], sampling_receipt=declarations[position]["sampling_receipt"],
                          task_goal_input_sha256=hashlib.sha256(goal.cpu().numpy().tobytes()).hexdigest())
            torch.save({k: v.cpu() for k, v in dict(current=current, goal=goal, task_tokens=tokens).items()},
                       step_dir / "input_points.pt")
            if history_error:
                record.update(history_blocked=True, error=history_error)
            elif history is not None and history["commands"].shape[1] >= model.config.max_sequence:
                record.update(history_blocked=True, error="react_context_capacity_exhausted_no_reset_or_truncation")
            else:
                executor = NativeCADExecutor(step_dir / "execution", freecad_cmd=args.freecad_cmd,
                                             point_sample_count=args.raw_points)
                started = time.monotonic()
                try:
                    _, execution, next_history = sample_native_actions(
                        model, "react", current, goal, tokens, executor=executor,
                        current_step=Path(row["current_step"]), row=row, work_dir=step_dir,
                        center=task["center"], scale=task["scale"], args=args,
                        initial_return=initial_return, terminal_edit=position == len(instance["rows"])-1,
                        react_history=history)
                    validate_history(next_history, history)
                    history = next_history
                    record.update(executed=bool(execution.get("executed")),
                                  solid_valid=bool(execution.get("solid_valid")), execution=execution,
                                  output_step=execution.get("output_step"),
                                  output_step_sha256=execution.get("output_step_sha256"), error=execution.get("error"))
                    if execution.get("reward_available") is False:
                        history_error = "react_history_reward_unavailable_no_invented_RTG"
                except Exception as error:
                    if is_infrastructure_oom(error):
                        raise
                    # The unchanged sampler saves its native history before
                    # final decoding. Invalid CAD never erases predicted tokens.
                    history = recover_history(step_dir, history, device)
                    record["error"] = f"{type(error).__name__}:{error}"
                    if not (step_dir / "prediction.json").exists() or not isinstance(error, (RepresentationError, ValueError)):
                        record["pipeline_error"] = record["error"]
                        history_error = "react_history_inference_error_no_invented_prefix"
                record["inference_elapsed_seconds"] = time.monotonic()-started
            record["inference_completed"] = (step_dir / "prediction.json").is_file()
            record["decoded_prediction_available"] = (step_dir / "native_prediction.json").is_file()
            record["react_history_tokens_after"] = 0 if history is None else history["commands"].shape[1]
            record["artifact_sha256"] = {str(p): file_sha256(p) for p in step_dir.iterdir() if p.is_file()}
        except Exception as error:
            record.update(error=f"{type(error).__name__}:{error}", pipeline_error=f"{type(error).__name__}:{error}")
            atomic_json(step_dir / "record.json", record)
            result["steps"].append(record)
            atomic_json(directory / "trajectory.json", result)
            raise
        result["steps"].append(record)
        atomic_json(step_dir / "record.json", record)
        atomic_json(directory / "trajectory.json", result)
        print(json.dumps({k: record.get(k) for k in ("sample_id", "position", "inference_completed", "executed", "solid_valid", "error")}), flush=True)
    result["execution_completed"] = all(s["executed"] and s["solid_valid"] for s in result["steps"])
    atomic_json(directory / "trajectory.json", result)
    return result


def prepare(args):
    if file_sha256(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("checkpoint SHA256 mismatch")
    ckpt = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if ckpt.get("schema") != "external_baselines.checkpoint.v1" or ckpt.get("method") != "react":
        raise ValueError("expected a ReACT external-baseline checkpoint")
    dataset_path = args.dataset or Path(ckpt["dataset_path"])
    dataset = torch.load(dataset_path, map_location="cpu", mmap=True, weights_only=False)
    if dataset.get("schema") != DATASET_SCHEMA or dataset.get("status") != "COMPLETE":
        raise ValueError("invalid ReACT dataset")
    language = dataset["spec"]["language_contract"]
    if len(language["vocab"]) != 31 or language["max_tokens"] != 24:
        raise ValueError("language contract differs from common 31-word/24-slot input")
    instances, catalog = canonical_trajectories(args.source_dir)
    selected = instances[args.start:args.end]
    if args.max_trajectories:
        selected = selected[:args.max_trajectories]
    if not selected:
        raise ValueError("empty selected trajectory range")
    plans, references = [], {}
    for instance in selected:
        tid, fixed = instance["trajectory_id"], None
        refs = []
        for position, row in enumerate(instance["rows"]):
            path = reference_case(args.gt_state_reference_dir, tid, position)
            values, declaration = load_reference(path, row, tid, position)
            if fixed is None:
                fixed = values
            else:
                verify_fixed_goal(values, fixed)
            refs.append(declaration)
        plans.append(dict(trajectory_id=tid, planned_steps=len(instance["rows"]),
                          sample_ids=[r["sample_id"] for r in instance["rows"]]))
        references[tid] = refs
    report = dict(schema=SCHEMA, status="PREPARED", checkpoint=str(args.checkpoint.resolve()),
                  checkpoint_sha256=args.checkpoint_sha256, dataset=str(dataset_path.resolve()),
                  dataset_sha256=file_sha256(dataset_path), canonical_catalog=catalog, config=vars(args),
                  validation_scope="seen_training_designs_no_heldout_claim", method="react",
                  target_conditioned_language=True, language_policy="shared_original_task_text_31_words_24_slots",
                  observation_source="GT_current_STEP_teacher_forcing", react_history_policy=HISTORY_POLICY,
                  gt_current_action_input_used=False, gt_action_history_used=False, future_GT_reward_used=False,
                  frozen_ours_features_used=False, reference_point_inputs_reused=True,
                  fixed_goal_population_and_order_verified=True, strict_success_assessed=False,
                  react_initial_return=_initial_return(args, ckpt, dataset), plan=plans,
                  references=references, trajectories=[], started_at=time.time(),
                  source_sha256={str(p.relative_to(ROOT)): file_sha256(p) for p in
                                 [Path(__file__), ROOT / "tools/run_external_baseline_closed_loop.py",
                                  *sorted((ROOT / "external_baselines").rglob("*.py"))]})
    report["aggregate"] = aggregate([], len(selected), sum(len(i["rows"]) for i in selected))
    return report, selected, language


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(20261016)
    report, selected, language = prepare(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output_dir / "report.json", report)
    from external_baselines.runtime import load_checkpoint
    try:
        model, _ = load_checkpoint(args.checkpoint, "cpu" if args.prepare_only else args.device)
        model.eval().requires_grad_(False)
        report["preflight"] = dict(checkpoint_state_loaded=True, device="cpu" if args.prepare_only else args.device,
                                   parameters=sum(p.numel() for p in model.parameters()),
                                   model_forward_run=False, cad_execution_run=False)
        if not args.prepare_only:
            report["status"] = "RUNNING"
            atomic_json(args.output_dir / "report.json", report)
            with torch.inference_mode():
                for instance in selected:
                    result = run_trajectory(args, instance, report["references"][instance["trajectory_id"]],
                                            language, model, torch.device(args.device), report["react_initial_return"])
                    report["trajectories"].append(result)
                    report["aggregate"] = aggregate(report["trajectories"], len(selected), report["aggregate"]["planned_steps"])
                    atomic_json(args.output_dir / "report.json", report)
            if file_sha256(args.checkpoint) != report["checkpoint_sha256"]:
                raise ValueError("checkpoint changed during evaluation")
            for relative, sha in report["source_sha256"].items():
                if file_sha256(ROOT / relative) != sha:
                    raise ValueError(f"evaluation source changed during run: {relative}")
            report["status"] = "COMPLETE_EVALUATION"
    except BaseException as error:
        report.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                      error=f"{type(error).__name__}:{error}")
        raise
    finally:
        report["finished_at"] = time.time()
        report["elapsed_seconds"] = report["finished_at"] - report["started_at"]
        atomic_json(args.output_dir / "report.json", report)
    print(json.dumps(dict(status=report["status"], method="react", **report["aggregate"])), flush=True)


if __name__ == "__main__":
    main()
