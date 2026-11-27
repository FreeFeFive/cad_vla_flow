#!/usr/bin/env python3
"""Run native external baselines with real CAD execution and surface feedback.

Canonical trajectory membership is read independently of training compatibility
filters. Only the initial state comes from GT; later inputs use the last valid
predicted STEP. Known final-goal geometry and the existing task words are the
only task conditions. Recorded next STEP files are measurement targets only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.dataset import DEFAULT_SOURCE, SCHEMA as DATASET_SCHEMA, file_sha256
from external_baselines.failures import is_infrastructure_oom
from external_baselines.native_codec import ARGUMENT_MASK, RepresentationError, decode_sequence
from minimal_cad.language import encode_fixed_scale_text, fixed_text_for_row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="defaults to checkpoint dataset_path")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freecad-cmd", default="/usr/lib/freecad/bin/freecadcmd-python3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--max-trajectories", type=int, default=0, help="0 keeps every canonical trajectory")
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--min-steps", type=int, default=1)
    parser.add_argument("--sampling-views", type=int, default=1)
    parser.add_argument("--sampling-round", type=int, default=0)
    parser.add_argument("--sampling-stage", default="autonomous_eval")
    parser.add_argument("--sampling-seed", type=int, default=20261016)
    parser.add_argument("--raw-points", type=int, default=16384)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--react-initial-return", type=float,
                        help="explicit RTG or training feedback audit inference_initial_return")
    parser.add_argument("--prepare-only", action="store_true",
                        help="validate checkpoint/dataset/catalog and write the exact rollout plan")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    if min(args.cpu_threads, args.max_steps, args.min_steps, args.sampling_views, args.num_shards) < 1:
        parser.error("thread/step/view/shard counts must be positive")
    if args.max_trajectories < 0 or args.sampling_round < 0 or args.raw_points < 512:
        parser.error("trajectory limit/round must be nonnegative and raw-points >=512")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("invalid shard index")
    if args.min_steps > args.max_steps:
        parser.error("min-steps cannot exceed max-steps")
    return args


def _json(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def atomic_json(path: Path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, default=_json, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def canonical_trajectories(source_dir: Path):
    """Validate the original hash-bound catalog; never select via train rows."""
    report_path = source_dir / "rollout_templates_full_v1/templates_report.json"
    report = json.loads(report_path.read_text())
    if (report.get("status") != "COMPLETE" or not report.get("native_next_preserved")
            or report.get("surrogate_substitution_used")):
        raise ValueError("canonical templates are incomplete or have substituted next states")
    selection_path = Path(report["selection"])
    if file_sha256(selection_path) != report["selection_sha256"]:
        raise ValueError("canonical selection hash mismatch")
    selection = json.loads(selection_path.read_text())
    if selection.get("status") not in ("COMPLETE", "COMPLETE_PREPARED_SELECTION"):
        raise ValueError("canonical selection is incomplete")
    trajectory_path = Path(selection["outputs"]["trajectories"])
    if trajectory_path.resolve() != (selection_path.parent / "trajectories.jsonl").resolve():
        raise ValueError("canonical manifest is not locally bound to the selection")
    actual_hash = file_sha256(trajectory_path)
    if actual_hash != selection["outputs"]["trajectories_sha256"] or actual_hash != report["trajectories_sha256"]:
        raise ValueError("canonical trajectory manifest hash mismatch")
    templates = {}
    for item in report["rows"]:
        identity = item["sample_id"]
        if identity in templates:
            raise ValueError("duplicate canonical template sample")
        templates[identity] = item
    trajectories, used = [], set()
    for line in trajectory_path.read_text().splitlines():
        if not line.strip():
            continue
        trajectory = json.loads(line)
        identity = str(trajectory["trajectory_id"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", identity) or ".." in identity:
            raise ValueError("unsafe canonical trajectory identifier")
        rows = trajectory.get("transitions") or trajectory.get("rows")
        if not isinstance(rows, list) or not rows or len(rows) != int(trajectory["length"]):
            raise ValueError("canonical trajectory length mismatch")
        resolved = []
        previous_target, previous_index = None, None
        for position, row in enumerate(rows):
            sample = row["sample_id"]
            item = templates.get(sample)
            if item is None or sample in used:
                raise ValueError("missing or duplicate canonical transition")
            current = row.get("current_step_path") or row.get("current_step")
            target = row.get("next_step_path") or row.get("original_next_step")
            index = int(row["step_index"])
            if (item["trajectory_id"] != identity or int(item["trajectory_position"]) != position
                    or item["current_step"] != current or item["target_step"] != target):
                raise ValueError("template receipt differs from canonical transition")
            if position and (previous_target != current or index != previous_index + 1):
                raise ValueError("canonical trajectory is not consecutive and continuous")
            template_path = source_dir / "rollout_templates_full_v1/rows" / f"{int(item['row']):04d}.pt"
            if not template_path.is_file():
                raise FileNotFoundError(template_path)
            used.add(sample)
            resolved.append({**item, "canonical_step_index": index, "template_path": template_path})
            previous_target, previous_index = target, index
        trajectories.append({"trajectory_id": identity, "rows": resolved})
    if (len(trajectories) != int(selection["train_trajectory_count"])
            or len(used) != int(selection["train_transition_count"])
            or len(used) != int(report["train_count"])):
        raise ValueError("canonical trajectory/transition denominator mismatch")
    return trajectories, dict(selection_path=str(selection_path), selection_sha256=report["selection_sha256"],
                              trajectory_manifest=str(trajectory_path), trajectories_sha256=actual_hash,
                              template_report=str(report_path), canonical_trajectories=len(trajectories),
                              canonical_transitions=len(used))


def rollout_instances(trajectories, args):
    # Reuse the existing runner's view/shard convention, without loading Ours weights.
    from tools.run_multistep_closed_loop import sampling_instances
    eligible = [value for value in trajectories if len(value["rows"]) >= args.min_steps]
    if args.max_trajectories:
        eligible = eligible[:args.max_trajectories]
    return sampling_instances(eligible, views=args.sampling_views,
                             shard_index=args.shard_index, num_shards=args.num_shards)


def _surface(path):
    from cad_foundation.vla.point_delta import load_surface_points
    value = load_surface_points(Path(path))
    return {key: value[key] for key in ("points", "normals")}


def _render(step, output, sample_id, work_dir, args):
    from tools.run_multistep_closed_loop import render_surface
    receipt = render_surface(Path(step), output, sample_id, work_dir,
                             freecad_cmd=args.freecad_cmd, raw_points=args.raw_points)
    return _surface(output), receipt


def observation_points(current_surface, goal_surface, center, scale, protocol, device):
    from minimal_cad.multiview import sample_multiview_indices
    current_indices, goal_indices, receipt = sample_multiview_indices(
        len(current_surface["points"]), len(goal_surface["points"]), 512, protocol)
    def points(surface, indices):
        xyz = (surface["points"][indices] - center) / scale
        return torch.as_tensor(np.concatenate((xyz, surface["normals"][indices]), -1),
                               dtype=torch.float32, device=device).unsqueeze(0)
    return points(current_surface, current_indices), points(goal_surface, goal_indices), receipt


def _sampling_protocol(args, trajectory_id, view, position):
    from tools.run_multistep_closed_loop import sampling_protocol
    value = sampling_protocol(args, trajectory_id, view, position)
    # External baselines always use the independent current/goal view sampler.
    return value or dict(schema="minimal_cad.multiview_sampling.v1", trajectory_id=trajectory_id,
                         view_id=view, round_id=args.sampling_round, position=position,
                         stage=args.sampling_stage, seed=args.sampling_seed, raw_points=args.raw_points)


def _template_task(row, language_contract):
    template = torch.load(row["template_path"], map_location="cpu", mmap=True, weights_only=False)
    metadata = template["metadata"]
    if metadata["sample_id"] != row["sample_id"]:
        raise ValueError("loaded template identity differs from catalog")
    text = fixed_text_for_row({"metadata": metadata, "targets": template["targets"]})
    ids, _ = encode_fixed_scale_text(text, language_contract["vocab"], int(language_contract["max_tokens"]))
    observation = template["observation"]
    center = observation["normalization_center"].detach().cpu().numpy().copy()
    scale = float(observation["normalization_scale"])
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid canonical normalization frame")
    return dict(text=text, ids=ids, center=center, scale=scale,
                goal_point_path=metadata.get("goal_point_path"), goal_step=metadata["goal_step"])


def _initial_return(args, checkpoint, dataset):
    if args.react_initial_return is not None:
        value = args.react_initial_return
    else:
        value = None
        for source in (checkpoint, checkpoint.get("training", {}), checkpoint.get("feedback_audit", {}),
                       dataset.get("feedback_audit", {}), dataset.get("audit", {})):
            if source.get("inference_initial_return") is not None:
                value = source["inference_initial_return"]
                break
        if value is None:
            raise ValueError("ReACT needs --react-initial-return or a training audit inference_initial_return")
    if not np.isfinite(value):
        raise ValueError("ReACT initial return must be finite")
    return float(value)


def _sample_with_raw_failure(model, current, goal, *, work_dir, method, **kwargs):
    """Persist a capacity-rejected prediction without inventing its parameters."""
    try:
        return model.sample(current, goal, **kwargs)
    except RepresentationError as error:
        raw_prediction = getattr(error, "raw_prediction", None)
        if raw_prediction is not None:
            atomic_json(work_dir / "prediction.json", raw_prediction)
            atomic_json(work_dir / "sampling_failure.json", dict(
                schema="external_baselines.sampling_failure.v1", method=method,
                failure_kind="model_prediction_capacity", error_type=type(error).__name__,
                error=str(error), raw_prediction="prediction.json"))
        raise


@torch.no_grad()
def sample_native_actions(model, method, current, goal, task_tokens, *, executor,
                          current_step, row, work_dir, center, scale, args,
                          initial_return=None, terminal_edit=False, react_history=None):
    """Per-method native sample bridge; no GT command/parameter inputs exist."""
    feedback = None
    next_history = None
    if method == "react":
        from external_baselines.react.feedback import NativeReACTFeedback
        history_length = 0 if react_history is None else react_history["commands"].shape[1]
        feedback = NativeReACTFeedback(
            executor, current_step, goal[0, :, :3], center, scale, work_dir / "feedback",
            terminal_edit=terminal_edit, measurement_target_step=Path(row["target_step"]),
            history_length=history_length, sample_id=f"external_{row['sample_id']}")
        remaining = (current.new_tensor([initial_return]) if react_history is None
                     else react_history["remaining_return"].clone())
        scaffold = (torch.zeros(goal.shape[:2], dtype=torch.bool, device=current.device)
                    if react_history is None else react_history["scaffold_mask"].clone())
        observed_returns, exclusive_scaffolds = [], []
        def tracked_feedback(commands, parameters):
            nonlocal remaining, scaffold
            observed_returns.append(remaining.clone())
            exclusive_scaffolds.append(scaffold.clone())
            result = feedback(commands, parameters)
            remaining = remaining - result["reward"]
            scaffold = scaffold | result["lbp_mask"].bool()
            return result
        history_kwargs = {} if react_history is None else dict(
            history_commands=react_history["commands"], history_parameters=react_history["parameters"],
            history_returns=react_history["returns"], history_scaffolds=react_history["scaffolds"])
        budget = min(60, model.config.max_sequence - history_length)
        if budget < 1:
            raise ValueError("ReACT predicted history exhausted the native context capacity")
        sample = _sample_with_raw_failure(model, current, goal, work_dir=work_dir, method=method, task_tokens=task_tokens,
            initial_return=remaining.clone(), initial_scaffold=scaffold.clone(),
            max_new_tokens=budget, stop_command_ids=(3,),
            parameter_mask_by_command=torch.as_tensor(ARGUMENT_MASK, dtype=torch.bool, device=current.device),
            feedback_fn=tracked_feedback, **history_kwargs)
        def append_history(key, value):
            return value if react_history is None else torch.cat((react_history[key], value), dim=1)
        next_history = dict(commands=append_history("commands", sample["commands"]),
                            parameters=append_history("parameters", sample["parameters"]),
                            returns=append_history("returns", torch.stack(observed_returns, dim=1)),
                            scaffolds=append_history("scaffolds", torch.stack(exclusive_scaffolds, dim=1)),
                            remaining_return=remaining, scaffold_mask=scaffold)
        torch.save({key: value.detach().cpu() for key, value in next_history.items()},
                   work_dir / "predicted_react_history.pt")
    else:
        sample = _sample_with_raw_failure(model, current, goal, work_dir=work_dir, method=method,
                                          task_tokens=task_tokens)
    atomic_json(work_dir / "prediction.json", sample)
    if method == "transcad":
        from external_baselines.transcad.codec import sampled_sequence, to_deepcad
        vector = to_deepcad(sampled_sequence(sample))
        commands, parameters = vector[:, 0], vector[:, 1:]
        quantized = False
    else:
        commands = sample["commands"][0].detach().cpu().numpy()
        parameters = sample["parameters"][0].detach().cpu().numpy()
        quantized = True
    actions = decode_sequence(commands, parameters, center=center, scale=scale, quantized=quantized)
    atomic_json(work_dir / "native_prediction.json", dict(commands=commands, parameters=parameters,
                                                         quantized=quantized, actions=actions))
    if feedback is None:
        execution = executor.execute(actions, current_step, "predicted_edit", target_step=row["target_step"])
    else:
        execution = feedback.last_execution
        if execution is None:
            raise ValueError("ReACT produced no executable EXT")
    return sample, execution, next_history


def cloud_metrics(current, goal, scale):
    distance = torch.cdist(current[0, :, :3].detach().cpu().float(), goal[0, :, :3].detach().cpu().float())
    chamfer = float((distance.min(0).values.mean() + distance.min(1).values.mean()) * 0.5)
    return dict(task_goal_chamfer_l2_normalized=chamfer,
                task_goal_chamfer_l2_mm=chamfer * scale)


def aggregate(records, *, planned_instances, planned_steps):
    # Failed/unvisited suffixes remain in both denominators.
    missing_strict = sum(step.get("executed") and step.get("solid_valid")
                         and not step.get("strict_available", False)
                         for value in records for step in value["steps"])
    strict_assessed = sum(bool(step.get("strict_available", False))
                          for value in records for step in value["steps"])
    return dict(planned_trajectory_instances=planned_instances, planned_steps=planned_steps,
                attempted_trajectory_instances=len(records),
                completed_trajectory_instances=sum(bool(value["execution_completed"]) for value in records),
                strict_trajectory_instances=sum(bool(value["strict_completed"]) for value in records),
                strict_trajectory_instances_unassessed=sum(value["strict_completed"] is None for value in records),
                attempted_steps=sum(len(value["steps"]) for value in records),
                executed_steps=sum(bool(step.get("executed")) for value in records for step in value["steps"]),
                solid_valid_steps=sum(bool(step.get("solid_valid")) for value in records for step in value["steps"]),
                strict_steps=sum(bool(step.get("strict_success")) for value in records for step in value["steps"]),
                strict_valid_steps_unassessed=missing_strict,
                strict_assessed_steps=strict_assessed,
                strict_geometry_status=("not_assessed" if not strict_assessed else
                                        "partially_assessed" if missing_strict else "assessed"),
                trajectory_execution_rate=(sum(bool(value["execution_completed"]) for value in records)
                                           / planned_instances if planned_instances else 0.0),
                step_execution_rate=(sum(bool(step.get("executed")) for value in records for step in value["steps"])
                                     / planned_steps if planned_steps else 0.0),
                solid_valid_step_rate=(sum(bool(step.get("solid_valid")) for value in records for step in value["steps"])
                                       / planned_steps if planned_steps else 0.0),
                strict_step_rate=(None if missing_strict or not strict_assessed else
                    sum(bool(step.get("strict_success")) for value in records for step in value["steps"])
                    / planned_steps if planned_steps else 0.0))


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.sampling_seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if checkpoint.get("schema") != "external_baselines.checkpoint.v1":
        raise ValueError("unsupported external baseline checkpoint schema")
    method = checkpoint.get("method")
    if method not in ("deepcad", "transcad", "react", "cddm"):
        raise ValueError("unsupported baseline method")
    dataset_path = args.dataset or Path(checkpoint["dataset_path"])
    dataset = torch.load(dataset_path, map_location="cpu", mmap=True, weights_only=False)
    if dataset.get("schema") != DATASET_SCHEMA or dataset.get("status") != "COMPLETE":
        raise ValueError("incomplete or unsupported compact native dataset")
    language = dataset["spec"]["language_contract"]
    if len(language["vocab"]) != 31 or int(language["max_tokens"]) != 24:
        raise ValueError("task language contract differs from the common 31-word/24-slot input")
    trajectories, provenance = canonical_trajectories(args.source_dir)
    instances = rollout_instances(trajectories, args)
    if not instances:
        raise ValueError("no canonical trajectory/view instances selected")
    planned_steps = sum(min(len(value["rows"]), args.max_steps) for value in instances)
    initial_return = _initial_return(args, checkpoint, dataset) if method == "react" else None
    plan = [{key: value[key] for key in ("trajectory_id", "trajectory_number", "view_id", "instance_number")}
            | dict(declared_steps=len(value["rows"]), planned_steps=min(len(value["rows"]), args.max_steps))
            for value in instances]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = dict(schema="external_baselines.closed_loop.v1", status="PREPARED" if args.prepare_only else "RUNNING",
                  method=method, checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=file_sha256(args.checkpoint),
                  dataset=str(dataset_path.resolve()), dataset_sha256=file_sha256(dataset_path),
                  canonical_catalog=provenance, plan=plan, config=vars(args), trajectories=[],
                  validation_scope="seen_train_domain_diagnostic", target_conditioned_language=True,
                  input_points=512, input_channels=6, independently_trained_point_encoder=True,
                  frozen_ours_features_used=False, teacher_recovery_used=False,
                  gt_next_action_input_used=False, geometry_repair_used=False,
                  training_compatibility_filter_changes_denominator=False,
                  frame_policy="canonical_full_goal_template_frame",
                  next_step_policy="previous_valid_predicted_STEP_only",
                  goal_policy="fixed_original_final_design_goal",
                  react_initial_return=initial_return, started_at=time.time())
    report["reference_sampling_protocol_matched"] = (
        args.sampling_views == 1 and args.sampling_round == 0 and args.sampling_stage == "autonomous_eval"
        and args.sampling_seed == 20261016 and args.raw_points == 16384)
    report["evaluation_checkpoint_epoch"] = checkpoint.get("epoch")
    report["checkpoint_was_smoke"] = checkpoint.get("training", {}).get("smoke", False)
    source_paths = [Path(__file__), ROOT / "minimal_cad/multiview.py", ROOT / "tools/run_multistep_closed_loop.py"]
    source_paths.extend(sorted((ROOT / "external_baselines").rglob("*.py")))
    report["source_sha256"] = {str(path.relative_to(ROOT)): file_sha256(path) for path in source_paths}
    if method == "react":
        report["react_history_policy"] = "previous_predicted_tokens_actual_rewards_exclusive_scaffolds_no_truncation"
    report["aggregate"] = aggregate([], planned_instances=len(instances), planned_steps=planned_steps)
    atomic_json(args.output_dir / "report.json", report)
    if args.prepare_only:
        try:
            from external_baselines.runtime import load_checkpoint
            preflight_model, _ = load_checkpoint(args.checkpoint, "cpu")
            report["preflight"] = dict(checkpoint_state_loaded=True, device="cpu",
                parameters=sum(parameter.numel() for parameter in preflight_model.parameters()),
                source_catalog_hashes_verified=True, model_forward_run=False,
                cad_execution_run=False)
            del preflight_model
        except Exception as error:
            report.update(status="FAILED", error=f"{type(error).__name__}:{error}")
            atomic_json(args.output_dir / "report.json", report)
            raise
        atomic_json(args.output_dir / "report.json", report)
        print(json.dumps(dict(status="PREPARED", method=method, **report["aggregate"])), flush=True)
        return
    from external_baselines.execution import NativeCADExecutor
    from external_baselines.runtime import load_checkpoint
    try:
        model, _ = load_checkpoint(args.checkpoint, args.device)
        model.eval().requires_grad_(False)
        device = torch.device(args.device)
        for instance in instances:
            trajectory_id, view = instance["trajectory_id"], instance["view_id"]
            directory = args.output_dir / trajectory_id / f"view_{view:02d}"
            directory.mkdir(parents=True, exist_ok=False)
            local = dict(trajectory_id=trajectory_id, view_id=view,
                         instance_number=instance["instance_number"],
                         declared_steps=len(instance["rows"]),
                         planned_steps=min(len(instance["rows"]), args.max_steps), steps=[],
                         execution_completed=False, strict_completed=False, error=None)
            try:
                task = _template_task(instance["rows"][0], language)
                center, scale = task["center"], task["scale"]
                current_step = Path(instance["rows"][0]["current_step"])
                initial_id = (f"closed_loop_{args.sampling_stage}_r{args.sampling_round:02d}_"
                              f"{trajectory_id}_v{view:02d}_step_00")
                current_surface, initial_receipt = _render(current_step, directory / "initial.surface.npz",
                    initial_id, directory / "initial_surface_worker", args)
                goal_path = Path(task["goal_point_path"]) if task["goal_point_path"] else None
                goal_surface = _surface(goal_path) if goal_path and goal_path.is_file() else None
                if goal_surface is None or len(goal_surface["points"]) != args.raw_points:
                    goal_surface, _ = _render(task["goal_step"], directory / "goal.surface.npz",
                        f"external_fixed_goal_{trajectory_id}_v{view:02d}", directory / "goal_surface_worker", args)
                local.update(initial_step=str(current_step), initial_step_sha256=file_sha256(current_step),
                             fixed_goal_step=task["goal_step"], fixed_goal_points=task["goal_point_path"],
                             normalization_center=center, normalization_scale=scale,
                             initial_sampling_receipt=initial_receipt)
                react_history = None
                for position, row in enumerate(instance["rows"][:args.max_steps]):
                    step_dir = directory / f"step_{position:03d}"
                    step_dir.mkdir()
                    record = dict(position=position, sample_id=row["sample_id"],
                                  canonical_step_index=row["canonical_step_index"],
                                  input_step=str(current_step), input_step_sha256=file_sha256(current_step),
                                  observation_source="resampled_GT_initial_STEP" if position == 0
                                  else "resampled_previous_predicted_STEP",
                                  target_step_measurement_only=row["target_step"], inference_completed=False,
                                  executed=False, solid_valid=False, strict_success=False,
                                  strict_available=False, error=None)
                    try:
                        protocol = _sampling_protocol(args, trajectory_id, view, position)
                        current, goal, sampling_receipt = observation_points(
                            current_surface, goal_surface, center, scale, protocol, device)
                        row_task = _template_task(row, language)
                        if not np.array_equal(row_task["center"], center) or row_task["scale"] != scale:
                            raise ValueError("canonical trajectory changes its fixed goal normalization frame")
                        tokens = torch.tensor([row_task["ids"]], dtype=torch.long, device=device)
                        record.update(sampling_receipt=sampling_receipt, language_text=row_task["text"],
                                      task_goal_input_sha256=hashlib.sha256(goal.detach().cpu().numpy().tobytes()).hexdigest())
                        executor = NativeCADExecutor(step_dir / "execution", freecad_cmd=args.freecad_cmd,
                                                     point_sample_count=args.raw_points)
                        _, execution, react_history = sample_native_actions(model, method, current, goal, tokens,
                            executor=executor, current_step=current_step, row=row, work_dir=step_dir,
                            center=center, scale=scale, args=args, initial_return=initial_return,
                            terminal_edit=position == len(instance["rows"]) - 1,
                            react_history=react_history)
                        record["inference_completed"] = True
                        record.update(executed=bool(execution.get("executed")),
                                      solid_valid=bool(execution.get("solid_valid")),
                                      strict_success=(bool(execution["metrics"]["success"])
                                          if "success" in execution.get("metrics", {}) else None),
                                      strict_available="success" in execution.get("metrics", {}),
                                      output_step=execution.get("output_step"),
                                      output_step_sha256=execution.get("output_step_sha256"),
                                      error=execution.get("error"), execution=execution)
                        if is_infrastructure_oom(record["error"]):
                            # A legacy executor may already have rendered the
                            # exception as text. Preserve that receipt and stop.
                            raise RuntimeError(record["error"])
                        if not record["executed"] or not record["solid_valid"]:
                            raise ValueError(record["error"] or "invalid predicted CAD execution")
                        current_step = Path(execution["output_step"])
                        output_id = (f"closed_loop_{args.sampling_stage}_r{args.sampling_round:02d}_"
                                     f"{trajectory_id}_v{view:02d}_step_{position + 1:02d}")
                        current_surface, render_receipt = _render(current_step, step_dir / "predicted.surface.npz",
                            output_id, step_dir / "predicted_surface_worker", args)
                        observed, fixed_goal, _ = observation_points(
                            current_surface, goal_surface, center, scale,
                            _sampling_protocol(args, trajectory_id, view, position + 1), device)
                        record.update(predicted_surface_receipt=render_receipt,
                                      **cloud_metrics(observed, fixed_goal, scale))
                    except Exception as error:
                        record["error"] = f"{type(error).__name__}:{error}"
                        if is_infrastructure_oom(error):
                            record["failure_kind"] = "infrastructure_oom"
                            local["steps"].append(record)
                            atomic_json(step_dir / "record.json", record)
                            raise
                    local["steps"].append(record)
                    atomic_json(step_dir / "record.json", record)
                    print(json.dumps({key: record.get(key) for key in (
                        "sample_id", "position", "inference_completed", "executed", "solid_valid", "strict_success", "error")}),
                          flush=True)
                    if record["error"] is not None:
                        local["error"] = record["error"]
                        break
                full = len(local["steps"]) == local["declared_steps"]
                # Match the reference execution metric. A later surface/reward
                # diagnostic cannot invalidate an already serialized valid STEP;
                # when more edits are needed, the missing suffix still fails.
                local["execution_completed"] = full and all(value["executed"] and value["solid_valid"]
                                                            for value in local["steps"])
                local["strict_completed"] = (None if local["execution_completed"] and any(
                    not value["strict_available"] for value in local["steps"]) else
                    local["execution_completed"] and all(value["strict_success"] for value in local["steps"]))
            except Exception as error:
                local["error"] = f"{type(error).__name__}:{error}"
                if is_infrastructure_oom(error):
                    local["failure_kind"] = "infrastructure_oom"
                    atomic_json(directory / "trajectory.json", local)
                    report["trajectories"].append(local)
                    report["aggregate"] = aggregate(report["trajectories"], planned_instances=len(instances),
                                                     planned_steps=planned_steps)
                    raise
            atomic_json(directory / "trajectory.json", local)
            report["trajectories"].append(local)
            report["aggregate"] = aggregate(report["trajectories"], planned_instances=len(instances), planned_steps=planned_steps)
            atomic_json(args.output_dir / "report.json", report)
        report["status"] = "COMPLETE_EVALUATION"
    except BaseException as error:
        report.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                      error=f"{type(error).__name__}:{error}")
        if is_infrastructure_oom(error):
            report["failure_kind"] = "infrastructure_oom"
        raise
    finally:
        report["finished_at"] = time.time()
        report["elapsed_seconds"] = report["finished_at"] - report["started_at"]
        atomic_json(args.output_dir / "report.json", report)
    print(json.dumps(dict(status=report["status"], method=method, **report["aggregate"])), flush=True)


if __name__ == "__main__":
    main()
