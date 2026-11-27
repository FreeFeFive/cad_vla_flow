"""Native-edit ReACT feedback with actual demonstration history.

Task adaptation: every EXT earns its own sidewall coverage and changes the
scaffold. Alignment is measured only at native-edit EOS, because the recorded
demonstrations provide native-edit states, not per-profile intermediate states.
At inference each predicted EXT is nevertheless executed in the CAD kernel.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import copy
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from external_baselines.dataset import collate_rows, file_sha256
from external_baselines.failures import is_infrastructure_oom
from external_baselines.native_codec import (ARGUMENT_MASK, EOS, EXT, RepresentationError,
                                             _arc, decode_sequence, encode_schema)
from .geometry import RewardConfig, local_barrel_points, returns_to_go, robust_alignment, scaffold_before_actions


FEEDBACK_CONTRACT = "external_baselines.react.native_edit_feedback.v1"


def _xyz(value):
    value = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
    if value.ndim != 2 or value.shape[1] not in (3, 6) or not value.shape[0]:
        raise ValueError("expected nonempty [N,3 or 6] points")
    if not torch.isfinite(value).all():
        raise ValueError("nonfinite points")
    return value[:, :3].contiguous()


def load_normalized_surface(path, center, scale, point_count=512):
    """Deterministic subset of an existing area-sampled world-mm surface."""
    with np.load(path, allow_pickle=False) as archive:
        points = np.asarray(archive["points"], dtype=np.float32)
    if len(points) < point_count:
        raise ValueError(f"surface has fewer than {point_count} points: {path}")
    points = points[np.linspace(0, len(points) - 1, point_count, dtype=np.int64)]
    return (_xyz(points) - torch.as_tensor(center).reshape(3)) / float(scale)


def profile_lbp(profile, distance_mm, goal_points, center, scale,
                config=RewardConfig(), samples_per_curve=256):
    """Dense analytic Line/Circle/Arc contours; all loops union on fixed goal."""
    goal = _xyz(goal_points)
    center = torch.as_tensor(center, dtype=torch.float32).reshape(3)
    plane = profile["plane"]
    origin = (torch.tensor(plane["origin"], dtype=torch.float32) - center) / float(scale)
    axis = torch.tensor(plane["normal"], dtype=torch.float32)
    u, v = (np.asarray(plane[key], dtype=float) for key in ("axis_u", "axis_v"))
    contour = []
    for loop in profile["loops"]:
        for curve in loop["curves"]:
            kind = curve["type"]
            if kind == "Line3D":
                start, end = np.asarray(curve["start_uv"]), np.asarray(curve["end_uv"])
                uv = np.linspace(start, end, samples_per_curve)
            elif kind == "Circle3D":
                angle = np.linspace(0, math.tau, samples_per_curve, endpoint=False)
                uv = np.asarray(curve["center_uv"]) + float(curve["radius"]) * np.stack((np.cos(angle), np.sin(angle)), -1)
            elif kind == "Arc3D":
                start, _, arc_center, radius, sweep, ccw = _arc(curve)
                begin = math.atan2(*(start - arc_center)[::-1])
                angle = begin + (1 if ccw else -1) * np.linspace(0, sweep, samples_per_curve)
                uv = arc_center + radius * np.stack((np.cos(angle), np.sin(angle)), -1)
            else:
                raise RepresentationError(f"unsupported_lbp_curve:{kind}")
            world = np.asarray(plane["origin"]) + uv[:, :1] * u + uv[:, 1:] * v
            contour.append((torch.from_numpy(world).float() - center) / float(scale))
    if not contour:
        raise RepresentationError("empty_lbp_contour")
    return local_barrel_points(goal[None], torch.cat(contour)[None], origin[None], axis[None],
                               torch.tensor([float(distance_mm) / float(scale)]),
                               sketch_epsilon=config.sketch_epsilon,
                               height_epsilon=config.height_epsilon)[0]


def _edit_in_frame(row, center, scale, spec):
    return encode_schema(row["gt_schema"], operation=spec["operations"][int(row["targets"]["operation"])],
                         extent=spec["extent_types"][int(row["targets"]["extent"])],
                         distance_mm=float(row["targets"]["distance_mm"]), center=np.asarray(center),
                         scale=float(scale), max_length=int(spec["max_length"]), quantize=True)


def prepare_react_row(anchor, trajectory, spec, *, max_sequence=256, config=RewardConfig()):
    """Recompute full-history masks/RTG in this anchor's point population/frame.

    Future demonstration rewards affect desired RTG only. Future commands,
    geometry, schemas and actual next-state points never enter model inputs.
    Earlier EOS boundaries are retained; supervision applies only to this edit.
    """
    position = int(anchor["metadata"]["trajectory_position"])
    positions = [int(row["metadata"]["trajectory_position"]) for row in trajectory]
    if positions != list(range(len(trajectory))):
        raise RepresentationError(f"incomplete_trajectory_history:{positions}")
    if trajectory[position]["metadata"]["sample_id"] != anchor["metadata"]["sample_id"]:
        raise ValueError("anchor identity disagrees with trajectory position")
    for before, after in zip(trajectory, trajectory[1:]):
        if Path(before["metadata"]["target_step"]) != Path(after["metadata"]["current_step"]):
            raise RepresentationError("noncontiguous_native_transition_history")
    center, scale = anchor["normalization_center"], float(anchor["normalization_scale"])
    goal = _xyz(anchor["goal_points"])
    commands, parameters, masks, rewards, boundaries = [], [], [], [], []
    for edit_index, edit in enumerate(trajectory):
        if edit["metadata"]["goal_step"] != anchor["metadata"]["goal_step"]:
            raise ValueError("trajectory changes its fixed goal STEP")
        sequence = _edit_in_frame(edit, center, scale, spec)
        command = torch.from_numpy(sequence.commands[:sequence.length].copy()).long()
        parameter = torch.from_numpy(sequence.parameters[:sequence.length].copy()).long()
        lbp = torch.zeros(len(command), len(goal), dtype=torch.bool)
        reward = torch.full((len(command),), -config.step_penalty)
        ext_positions = (command == EXT).nonzero().flatten().tolist()
        profiles = edit["gt_schema"]["profiles"]
        if len(ext_positions) != len(profiles) or int(command[-1]) != EOS:
            raise ValueError("native EXT/profile or EOS boundaries disagree")
        for ext_position, profile in zip(ext_positions, profiles):
            lbp[ext_position] = profile_lbp(profile, edit["targets"]["distance_mm"], goal, center, scale, config)
            reward[ext_position] += lbp[ext_position].float().mean()
        # Only a recorded native-edit result is used, at its actual EOS.
        observed = load_normalized_surface(edit["metadata"]["target_point_path"], center, scale, len(goal))
        alignment = robust_alignment(observed[None], goal[None], config.alignment_epsilon)[0]
        reward[-1] += alignment
        if edit_index == len(trajectory) - 1 and alignment >= config.terminal_alignment_threshold:
            reward[-1] += config.terminal_bonus
        boundaries.append((sum(len(x) for x in commands), len(command)))
        commands.append(command); parameters.append(parameter); masks.append(lbp); rewards.append(reward)
    all_commands, all_parameters = torch.cat(commands), torch.cat(parameters)
    all_lbp, all_rewards = torch.cat(masks), torch.cat(rewards)
    history_length, edit_length = boundaries[position]
    end = history_length + edit_length
    if end > max_sequence:
        raise RepresentationError(f"react_context_capacity:{end}>{max_sequence}")
    rtg = returns_to_go(all_rewards[None])[0]
    result = dict(anchor)
    result.update(react_commands=all_commands[:end], react_parameters=all_parameters[:end],
                  react_parameter_mask=torch.from_numpy(ARGUMENT_MASK[all_commands[:end].numpy()].copy()),
                  react_returns_to_go=rtg[:end],
                  react_scaffold_masks=scaffold_before_actions(all_lbp[None])[0, :end],
                  react_rewards=all_rewards[:end], react_history_length=history_length,
                  react_sequence_length=end)
    result["metadata"] = dict(anchor["metadata"], react_feedback_contract=FEEDBACK_CONTRACT,
                              react_history_sample_ids=[x["metadata"]["sample_id"] for x in trajectory[:position]],
                              react_trajectory_edits=len(trajectory), react_terminal_edit=position == len(trajectory)-1)
    return result


def collate_react_rows(rows: Sequence[Mapping], device=None):
    """Keep history visible to attention and mask it only out of supervision."""
    batch = collate_rows(rows, device=device)
    if not all("react_returns_to_go" in row for row in rows):
        raise ValueError("ReACT training requires a prepared real-history feedback dataset")
    maximum = max(int(row["react_sequence_length"]) for row in rows)
    size, points = len(rows), rows[0]["goal_points"].shape[0]
    batch.update(commands=torch.full((size, maximum), EOS, dtype=torch.long, device=device),
                 parameters=torch.full((size, maximum, 16), -1, dtype=torch.long, device=device),
                 parameter_mask=torch.zeros(size, maximum, 16, dtype=torch.bool, device=device),
                 padding_mask=torch.ones(size, maximum, dtype=torch.bool, device=device),
                 loss_padding_mask=torch.ones(size, maximum, dtype=torch.bool, device=device),
                 react_returns_to_go=torch.zeros(size, maximum, device=device),
                 react_scaffold_masks=torch.zeros(size, maximum, points, dtype=torch.bool, device=device))
    for i, row in enumerate(rows):
        end, history = int(row["react_sequence_length"]), int(row["react_history_length"])
        for dest, source in (("commands", "react_commands"), ("parameters", "react_parameters"),
                             ("parameter_mask", "react_parameter_mask"),
                             ("react_returns_to_go", "react_returns_to_go"),
                             ("react_scaffold_masks", "react_scaffold_masks")):
            batch[dest][i, :end] = row[source].to(device=device)
        batch["padding_mask"][i, :end] = False
        batch["loss_padding_mask"][i, history:end] = False
    batch["react_history_lengths"] = torch.tensor([r["react_history_length"] for r in rows], device=device)
    return batch


def prepare_react_dataset(input_path, output_dir, *, train_limit=None, val_limit=4,
                          max_sequence=256, config=RewardConfig()):
    """A new feedback artifact; incomplete filtered trajectories are excluded."""
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    payload = torch.load(input_path, map_location="cpu", weights_only=False)
    if payload.get("status") != "COMPLETE":
        raise ValueError("compact source is incomplete")
    groups = defaultdict(list)
    for row in payload["train"]:
        groups[row["metadata"]["trajectory_id"]].append(row)
    for group in groups.values():
        group.sort(key=lambda r: int(r["metadata"]["trajectory_position"]))
    excluded_ids = {item["trajectory_id"] for item in payload["audit"].get("exclusions", [])}
    selected = payload["train"] if train_limit is None else payload["train"][:train_limit]
    rows, exclusions, point_sources = [], [], {}
    for index, row in enumerate(selected):
        identity = row["metadata"]["sample_id"]
        trajectory_id = row["metadata"]["trajectory_id"]
        try:
            if trajectory_id in excluded_ids:
                raise RepresentationError("trajectory_contains_unrepresentable_edit")
            prepared = prepare_react_row(row, groups[trajectory_id], payload["spec"],
                                         max_sequence=max_sequence, config=config)
        except RepresentationError as error:
            exclusions.append({"sample_id": identity, "trajectory_id": trajectory_id, "reason": str(error)})
        else:
            rows.append(prepared)
            for edit in groups[trajectory_id]:
                surface = edit["metadata"]["target_point_path"]
                if surface not in point_sources:
                    point_sources[surface] = file_sha256(Path(surface))
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(selected):
            print(json.dumps({"event": "react_feedback_row", "processed": index+1,
                              "candidates": len(selected), "retained": len(rows), "excluded": len(exclusions)}), flush=True)
    if not rows:
        raise ValueError(f"no complete compatible ReACT trajectories: {exclusions[:5]}")
    initial = torch.tensor([float(r["react_returns_to_go"][r["react_history_length"]]) for r in rows])
    audit = {"schema": FEEDBACK_CONTRACT + ".audit", "status": "COMPLETE", "input": str(input_path),
             "input_sha256": file_sha256(input_path), "candidate_rows": len(selected),
             "retained_rows": len(rows), "excluded_rows": len(exclusions), "exclusions": exclusions,
             "exclusion_counts": dict(Counter(x["reason"].split(":")[0] for x in exclusions)),
             "reward_config": asdict(config), "max_sequence": max_sequence,
             "maximum_observed_context": max(r["react_sequence_length"] for r in rows),
             "rows_with_nonempty_history": sum(r["react_history_length"] > 0 for r in rows),
             "inference_initial_return": float(torch.quantile(initial, .9)),
             "inference_initial_return_protocol": "training_current_edit_initial_RTG_90th_percentile_fixed_before_evaluation",
             "reward_timing": "all_tokens_time; EXT_current_profile_LBP; native_edit_EOS_recorded_next_alignment; final_planned_edit_EOS_conditional_terminal_bonus",
             "history": "all preceding native edits with EOS retained, reencoded in anchor frame, exclusive LBP recomputed against anchor fixed goal samples; no truncation",
             "demonstration_geometry": "recorded native next surface; not quantized-label kernel roundtrip",
             "future_inputs": "only offline desired return uses future rewards; no future commands/states enter model inputs",
             "validation_scope": "overlapping_train_domain_only", "point_source_sha256": point_sources,
             "source_sha256": {str(path): file_sha256(path) for path in
                               (Path(__file__), Path(__file__).with_name("geometry.py"),
                                Path(__file__).parents[1] / "native_codec.py")}}
    spec = dict(payload["spec"], react_feedback_contract=FEEDBACK_CONTRACT,
                react_max_sequence=max_sequence, react_inference_initial_return=audit["inference_initial_return"])
    result = dict(payload, train=rows, val=rows[:min(val_limit,len(rows))], spec=spec, audit=audit)
    output_dir.mkdir(parents=True)
    output = output_dir / "dataset.pt"
    torch.save(result, output)
    audit["output_sha256"] = file_sha256(output)
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True)+"\n")
    print(json.dumps({"event": "react_feedback_complete", "output": str(output),
                      "retained": len(rows), "excluded": len(exclusions),
                      "initial_return": audit["inference_initial_return"],
                      "output_sha256": audit["output_sha256"]}), flush=True)
    return audit


class NativeReACTFeedback:
    """Single-trajectory incremental callback; prediction alone drives CAD.

    Measurement target is passed exclusively to the executor's evaluator.
    Reward/scaffold use predicted geometry and fixed task-goal points only.
    Failures are sticky and never replaced with a GT action, state or surface.
    """
    def __init__(self, executor, current_step, goal_points, center, scale, work_dir, *,
                 terminal_edit=False, measurement_target_step=None, history_length=0,
                 config=RewardConfig(), sample_id="react", surface_sampler=None):
        self.executor, self.current_step = executor, Path(current_step)
        self.goal_points, self.center, self.scale = _xyz(goal_points), torch.as_tensor(center).reshape(3), float(scale)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.terminal_edit, self.measurement_target_step = bool(terminal_edit), measurement_target_step
        self.history_length, self.config, self.sample_id = int(history_length), config, sample_id
        self.surface_sampler = surface_sampler
        self.scaffold_mask = torch.zeros(len(self.goal_points), dtype=torch.bool)
        self.execution_results, self.last_execution, self.last_error = [], None, None
        self._processed, self._actions, self._stopped = 0, 0, False
        self.cumulative_reward = 0.

    def _surface(self, step, index):
        if self.surface_sampler is not None:
            return _xyz(self.surface_sampler(step))
        from tools.run_multistep_closed_loop import render_surface
        output = self.work_dir / f"predicted_surface_{index:03d}.npz"
        render_surface(Path(step), output, f"{self.sample_id}_{index}", self.work_dir / f"surface_worker_{index:03d}",
                       freecad_cmd=self.executor.freecad_cmd, raw_points=max(4096,len(self.goal_points)))
        return load_normalized_surface(output, self.center, self.scale, len(self.goal_points))

    def _aggregate(self, result):
        self.execution_results.append(result)
        self.last_execution = dict(result)
        self.last_execution["executed"] = all(x.get("executed") is True for x in self.execution_results)
        self.last_execution["solid_valid"] = all(x.get("solid_valid") is True for x in self.execution_results)
        self.last_execution["internal_steps"] = [s for x in self.execution_results for s in x.get("internal_steps", [])]

    def __call__(self, commands, parameters):
        if commands.ndim != 2 or commands.shape[0] != 1 or parameters.shape[:2] != commands.shape:
            raise ValueError("NativeReACTFeedback requires a single [1,T] trajectory")
        device = commands.device
        prefix = commands[0, self.history_length:].detach().cpu()
        args = parameters[0, self.history_length:].detach().cpu()
        lbp, reward = torch.zeros_like(self.scaffold_mask), 0.
        if len(prefix) < self._processed:
            raise ValueError("feedback prefix shrank")
        if len(prefix) == self._processed or self._stopped:
            return {"reward": torch.tensor([0.],device=device), "lbp_mask": lbp[None].to(device)}
        # Sequential callbacks may include more than one new token. Decode the
        # prefix at each completed EXT, never repeatedly replay the whole edit.
        for end in range(self._processed+1, len(prefix)+1):
            command = int(prefix[end-1])
            reward -= self.config.step_penalty
            try:
                if command == EXT:
                    actions = decode_sequence(prefix[:end].numpy(), args[:end].numpy(),
                                              center=self.center.numpy(), scale=self.scale, require_eos=False)
                    if len(actions) != self._actions + 1:
                        raise ValueError("incremental EXT count is inconsistent")
                    action = actions[-1]
                    result = self.executor.execute([action], self.current_step,
                        f"{self.sample_id}_ext_{self._actions:03d}", target_step=self.measurement_target_step)
                    self._aggregate(result)
                    if not result.get("executed") or not result.get("solid_valid"):
                        raise RuntimeError(result.get("error") or "predicted_native_CAD_failed")
                    self.current_step = Path(result["output_step"])
                    self._actions += 1
                    local = profile_lbp(action["schema"]["profiles"][0], action["distance_mm"],
                                        self.goal_points, self.center, self.scale, self.config)
                    lbp |= local
                    self.scaffold_mask |= local
                    reward += float(local.float().mean())
                elif command == EOS:
                    decode_sequence(prefix[:end].numpy(), args[:end].numpy(),
                                    center=self.center.numpy(), scale=self.scale, require_eos=True)
                    if not self.execution_results:
                        raise ValueError("EOS without an executed EXT")
                    try:
                        own_surface = self._surface(self.current_step, self._actions)
                        alignment = float(robust_alignment(own_surface[None], self.goal_points[None],
                                                           self.config.alignment_epsilon)[0])
                        if not math.isfinite(alignment):
                            raise ValueError("nonfinite_predicted_alignment_reward")
                    except Exception as error:
                        if is_infrastructure_oom(error):
                            raise
                        # The native edit and EOS have already passed. Surface
                        # diagnostics cannot undo its valid serialized STEP.
                        # Stop here so unavailable reward never advances RTG
                        # into another generated edit.
                        self.last_error = f"post_execution_reward_diagnostic:{type(error).__name__}:{error}"
                        self.last_execution.update(error=self.last_error, reward_available=False)
                        self._stopped = True
                        break
                    reward += alignment
                    if self.terminal_edit and alignment >= self.config.terminal_alignment_threshold:
                        reward += self.config.terminal_bonus
                    self.last_execution["reward_available"] = True
                    self._stopped = True
            except (ValueError, RuntimeError, OSError) as error:
                if is_infrastructure_oom(error):
                    raise
                self.last_error, self._stopped = str(error), True
                if self.last_execution is None:
                    self.last_execution = {"executed": False, "solid_valid": False,
                                           "output_step": None, "error": self.last_error, "internal_steps": []}
                else:
                    self.last_execution.update(executed=False, solid_valid=False, error=self.last_error)
                break
            if self._stopped:
                break
        self._processed = len(prefix)
        self.cumulative_reward += reward
        return {"reward": torch.tensor([reward], device=device), "lbp_mask": lbp[None].to(device)}
