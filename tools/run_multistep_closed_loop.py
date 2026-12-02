#!/usr/bin/env python3
"""Run seen-design trajectories with real executed-state feedback."""
from __future__ import annotations

import argparse
from functools import partial
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimal_cad.data import (DEFAULT_CHECKPOINT, DEFAULT_CONFIG, configure_legacy,
                              frozen_features, load_cache, load_frozen_c, sample_encoded_indices)

# The installed compatibility package is incomplete. Resolve the provenance-
# bound local frontend before importing modules that transitively load it.
configure_legacy()

from minimal_cad.debug_report import compare, json_value
from minimal_cad.io import atomic_json, digest, source_hashes
from minimal_cad.model import MinimalCADModel, ModelConfig
from minimal_cad.probe_inputs import rebuild_rollout_observation
from tools.prepare_autonomous_cache import REMOVED_FEATURES


from minimal_cad.runtime import FRONTEND_ASSETS, freecad_command, freecad_environment, gpu_lock_path
DEFAULT_FREECAD = str(freecad_command())
DEFAULT_BUILDER = ROOT / "vendor/r23/tools/build_pointercad_brep_cache.py"
MAX_ROLLOUT_STEPS = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--freecad-cmd", default=DEFAULT_FREECAD)
    parser.add_argument("--pointercad-builder", type=Path, default=DEFAULT_BUILDER)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--min-steps", type=int, default=1,
                        help="run only trajectories with at least this many declared steps")
    parser.add_argument("--max-trajectories", type=int, default=0,
                        help="0 runs every declared trajectory")
    parser.add_argument("--physical-gpu", type=int, choices=(0, 1), default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--sampling-views", type=int, default=1)
    parser.add_argument("--sampling-round", type=int, default=0)
    parser.add_argument("--sampling-stage", default="legacy")
    parser.add_argument("--sampling-seed", type=int, default=20261015)
    parser.add_argument("--raw-points", type=int, default=4096)
    parser.add_argument("--cache-train-limit", type=int, default=0,
                        help="optional smoke cap on canonical cache reads")
    parser.add_argument("--cache-val-limit", type=int, default=4)
    parser.add_argument(
        "--teacher-recovery", action="store_true",
        help=("DAgger collection only: after an autonomous execution failure, execute the "
              "strict remapped teacher action once so later states can still be visited"),
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; refusing to overwrite")
    if not 1 <= args.max_steps <= MAX_ROLLOUT_STEPS:
        parser.error(f"max-steps must be in [1, {MAX_ROLLOUT_STEPS}]")
    if not 1 <= args.min_steps <= MAX_ROLLOUT_STEPS:
        parser.error(f"min-steps must be in [1, {MAX_ROLLOUT_STEPS}]")
    if args.min_steps > args.max_steps:
        parser.error("min-steps cannot exceed max-steps")
    if args.max_trajectories < 0:
        parser.error("max-trajectories must be nonnegative")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")
    if args.sampling_views < 1 or args.sampling_round < 0 or args.raw_points < 512:
        parser.error("sampling-views must be positive, round nonnegative and raw-points >= 512")
    if args.cache_train_limit < 0 or args.cache_val_limit < 1:
        parser.error("cache limits must be nonnegative for train and positive for val")
    return args


def load_actor(path: Path, spec: dict, device: torch.device):
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if (payload.get("schema") != "cad_autonomous.checkpoint.v3"
            or payload.get("decode_policy") != "autonomous_v3_no_semantic_override"):
        raise ValueError("closed loop requires an autonomous v3 checkpoint")
    config = ModelConfig(**payload["model_config"])
    if payload["spec"] != spec or asdict(config) != payload["model_config"]:
        raise ValueError("checkpoint and rollout cache contracts differ")
    model = MinimalCADModel(config, spec["profile_contract"], spec["distance_contract"])
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, payload


def load_frontend(device: torch.device):
    from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary

    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    receipt = json.loads((FRONTEND_ASSETS / "subset.json").read_text(encoding="utf-8"))
    receipt["cache_indices"]["pointercad_brep_index"]["source_path"] = str(
        FRONTEND_ASSETS / "parent_pointercad_brep_index.json"
    )
    config["paths"]["vocab"] = str(FRONTEND_ASSETS / "vocab.json")
    config["data"]["canonical_dataset_admission"] = str(FRONTEND_ASSETS / "admission.json")
    vocab = FusionPointDeltaVocabulary.load(Path(config["paths"]["vocab"]))
    return load_frozen_c(DEFAULT_CHECKPOINT, config, receipt, vocab, device)


def strict_rows(cache: dict, selection: dict) -> list[tuple[str, int, dict]]:
    design = selection["strict_trajectory_design"]
    declared = selection["trajectory_rows"][design]
    expected = (list(selection["strict_trajectory_train_steps"])
                + ([] if selection.get("selection_policy") == "seen4_memorization"
                   else list(selection["strict_trajectory_val_steps"])))
    declared_steps = [int(row["step_index"]) for row in declared]
    if (len(declared) != len(expected) or declared_steps != expected
            or any(right != left + 1 for left, right in zip(declared_steps, declared_steps[1:]))):
        raise ValueError("selection is not an audited strict consecutive trajectory")
    indexed = {}
    for split in ("train", "val"):
        for index, row in enumerate(cache[split]):
            indexed[(str(row["metadata"]["source_sample_id"]), split)] = (split, index, row)
    result = []
    for position, declaration in enumerate(declared):
        split, index, row = indexed[(str(declaration["sample_id"]), declaration["split"])]
        if split != declaration["split"] or int(row["metadata"]["trajectory_position"]) != position:
            raise ValueError("cache and strict trajectory declaration differ")
        result.append((split, index, row))
    return result


def load_external_trajectories(selection: dict, selection_path: Path) -> dict:
    """Load the scalable native trajectory manifest without weakening its hash binding."""
    if "trajectories" in selection:
        return selection
    if selection.get("schema") != "cad_autonomous.fusion360_native_multistep_selection.v1":
        return selection
    outputs = selection.get("outputs") or {}
    declared_path = Path(outputs.get("trajectories") or "").resolve()
    expected_path = (selection_path.parent / "trajectories.jsonl").resolve()
    if declared_path != expected_path or not declared_path.is_file():
        raise ValueError("native selection trajectory manifest path is not locally bound")
    if digest(declared_path) != outputs.get("trajectories_sha256"):
        raise ValueError("native selection trajectory manifest hash differs")
    trajectories = []
    with declared_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                trajectories.append(json.loads(line))
    expected_count = int(selection.get("train_trajectory_count") or 0)
    transition_count = int(selection.get("train_transition_count") or 0)
    if len(trajectories) != expected_count:
        raise ValueError("native trajectory manifest count differs from selection")
    if sum(int(value["length"]) for value in trajectories) != transition_count:
        raise ValueError("native trajectory transition count differs from selection")
    return {
        **selection,
        "trajectories": trajectories,
        "transition_count": transition_count,
    }


def selected_trajectories(cache: dict, selection: dict) -> list[dict]:
    """Resolve either the historical single trajectory or the 500-row panel."""
    if "trajectories" not in selection:
        return [{"trajectory_id": "strict_trajectory", "rows": strict_rows(cache, selection)}]
    if selection.get("status") not in {"COMPLETE", "COMPLETE_PREPARED_SELECTION"}:
        raise ValueError("multi-trajectory selection is not complete")
    declared = selection["trajectories"]
    expected_count = int(selection["transition_count"])
    if sum(int(value["length"]) for value in declared) != expected_count:
        raise ValueError("selection trajectory lengths do not match transition_count")
    indexed = {}
    for index, row in enumerate(cache["train"]):
        sample_id = str(row["metadata"]["source_sample_id"])
        if sample_id in indexed:
            raise ValueError("rollout requires the canonical catalog, not duplicated sampling views")
        indexed[sample_id] = ("train", index, row)
    result = []
    used = set()
    for trajectory in declared:
        trajectory_id = str(trajectory["trajectory_id"])
        rows = trajectory.get("rows") or trajectory.get("transitions")
        if not isinstance(rows, list):
            raise ValueError(f"trajectory has no transition rows: {trajectory_id}")
        if int(trajectory["length"]) != len(rows) or len(rows) < 2:
            raise ValueError(f"invalid declared trajectory length: {trajectory_id}")
        steps = [int(value["step_index"]) for value in rows]
        if any(right != left + 1 for left, right in zip(steps, steps[1:])):
            raise ValueError(f"nonconsecutive trajectory steps: {trajectory_id}")
        next_steps = [value.get("original_next_step") or value.get("next_step_path")
                      for value in rows]
        current_steps = [value.get("current_step") or value.get("current_step_path")
                         for value in rows]
        if any(next_steps[position - 1] != current_steps[position]
               for position in range(1, len(rows))):
            raise ValueError(f"trajectory states are not continuous: {trajectory_id}")
        resolved = []
        for position, declaration in enumerate(rows):
            sample_id = str(declaration["sample_id"])
            if sample_id in used or sample_id not in indexed:
                raise ValueError(f"missing or duplicate selected sample: {sample_id}")
            used.add(sample_id)
            split, index, row = indexed[sample_id]
            metadata = row["metadata"]
            if (metadata.get("trajectory_id") != trajectory_id
                    or int(metadata.get("trajectory_position", -1)) != position):
                raise ValueError("cache and multi-trajectory declaration differ")
            resolved.append((split, index, row))
        result.append({"trajectory_id": trajectory_id, "rows": resolved})
    if len(used) != expected_count:
        raise ValueError("resolved trajectory count differs from selection")
    return result


def limit_selection(selection: dict, *, min_steps: int, max_trajectories: int) -> dict:
    """Restrict declarations before reading cache rows, including reduced smoke runs."""
    if "trajectories" not in selection:
        return selection
    declared = [value for value in selection["trajectories"]
                if int(value["length"]) >= min_steps]
    if max_trajectories:
        declared = declared[:max_trajectories]
    return {**selection, "trajectories": declared,
            "transition_count": sum(int(value["length"]) for value in declared)}


def sampling_instances(trajectories: list[dict], *, views: int = 1,
                       shard_index: int = 0, num_shards: int = 1) -> list[dict]:
    """Partition trajectory/view pairs once, without duplicating canonical row indices."""
    if views < 1 or num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid trajectory/view shard configuration")
    result = []
    for trajectory_number, trajectory in enumerate(trajectories):
        for view_id in range(views):
            instance_number = trajectory_number * views + view_id
            if instance_number % num_shards == shard_index:
                result.append({**trajectory, "trajectory_number": trajectory_number,
                               "view_id": view_id, "instance_number": instance_number})
    return result


def sampling_protocol(args: argparse.Namespace, trajectory_id: str,
                      view_id: int, position: int) -> dict | None:
    if (args.sampling_views == 1 and args.sampling_round == 0
            and args.sampling_stage == "legacy"):
        return None
    return {"schema": "minimal_cad.multiview_sampling.v1",
            "trajectory_id": trajectory_id, "view_id": view_id,
            "round_id": args.sampling_round, "position": position,
            "stage": args.sampling_stage, "seed": args.sampling_seed,
            "raw_points": args.raw_points}


def build_pointercad_asset(args: argparse.Namespace, step: Path, directory: Path,
                           sample_id: str, admission: Path) -> Path:
    manifest = directory / "pointercad_row.jsonl"
    manifest.write_text(json.dumps({
        "sample_id": sample_id, "current": {"step_path": str(step.resolve())}
    }, separators=(",", ":")) + "\n", encoding="utf-8")
    output = directory / "pointercad"
    env = {
        **freecad_environment(),
        "CAD_VLA_FLOW_POINTERCAD_RUN": "1",
        "CAD_VLA_FLOW_POINTERCAD_MANIFESTS": str(manifest),
        "CAD_VLA_FLOW_POINTERCAD_ADMISSION": str(admission),
        "CAD_VLA_FLOW_POINTERCAD_OUTPUT_ROOT": str(output),
        "CAD_VLA_FLOW_POINTERCAD_LIMIT": "1",
        "CAD_VLA_FLOW_POINTERCAD_MAX_ROWS_PER_MANIFEST": "1",
    }
    completed = subprocess.run(
        [args.freecad_cmd, str(args.pointercad_builder)], env=env,
        capture_output=True, text=True, timeout=180,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Pointer-CAD rebuild failed ({completed.returncode}): "
            f"{completed.stdout[-1500:]} {completed.stderr[-1500:]}"
        )
    index = json.loads((output / "pointercad_brep_index.json").read_text(encoding="utf-8"))
    relative = Path(index["entries"][sample_id]["path"])
    asset = (output / relative).resolve()
    if not asset.is_file():
        raise FileNotFoundError(asset)
    return asset


def render_surface(step: Path, output: Path, sample_id: str, work_dir: Path,
                   *, freecad_cmd: str = DEFAULT_FREECAD, raw_points: int = 4096) -> dict:
    from cad_vla_flow.surrogate_supervision import FreeCADSurfaceRenderer, SurfaceSamplingConfig

    renderer = FreeCADSurfaceRenderer(
        freecad_cmd=freecad_cmd,
        config=SurfaceSamplingConfig(num_points=raw_points, seed=20260924),
        runner=partial(subprocess.run, env=freecad_environment()),
    )
    return renderer.render(step, output, sample_id=sample_id, work_dir=work_dir)


def batch_features(values: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.unsqueeze(0).to(device) for key, value in values.items()}


def batch_targets(values: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.unsqueeze(0).to(device) for key, value in values.items()}


def prepared_row_path(directory: Path, split: str, index: int, row: dict) -> Path:
    modern = directory / "rows" / f"{int(row['metadata']['row_index']):04d}.pt"
    historical = directory / split / f"{index:04d}.pt"
    path = modern if modern.is_file() else historical
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def remap_rollout_target(observation: dict, metadata: dict, row: dict, spec: dict) -> dict:
    """Re-encode GT in the executed state's entity table and fixed goal frame.

    Face indices are observation-local. Comparing a rebuilt observation with
    the historical pointer index would silently report false pointer errors.
    This remap is evaluation-only and occurs after the actor forward inputs
    have already been constructed.
    """
    import numpy as np
    from cad_vla_flow.dataset import equivalent_support_pointer_mask
    from cad_vla_flow.profile_schema import ProfileSchema
    from minimal_cad.probe_inputs import encode_probe_targets

    schema = ProfileSchema.from_dict(row["metadata"]["profile_schema_json"])
    plane = schema.profiles[0].plane
    positive = equivalent_support_pointer_mask(
        metadata["entities"], origin_mm=np.asarray(plane.origin, dtype=np.float64),
        axis=np.asarray(plane.normal, dtype=np.float64), max_plane_offset_mm=0.001,
        max_normal_error=1.0e-6,
    )
    pointer_mask = observation["pointer_mask"].detach().cpu().numpy().astype(bool)
    candidates = [index for index, is_positive in enumerate(positive)
                  if is_positive and index < len(pointer_mask) and pointer_mask[index]]
    if not candidates:
        raise ValueError("executed state has no entity equivalent to the GT support plane")
    original = row["targets"]
    from minimal_cad.dagger import exact_pointer_frame_target

    target = encode_probe_targets(observation, metadata, {
        "profile_schema_json": row["metadata"]["profile_schema_json"],
        "pointer": candidates[0],
        "operation": int(original["operation"]),
        "extent": int(original["extent"]),
        "signed_distance_mm": float(original["distance_mm"]),
    }, spec)
    # Profile UV values were reframed to candidates[0]. Other coplanar faces
    # may use a different in-plane origin and therefore are not interchangeable
    # training labels even though they describe the same infinite plane.
    return exact_pointer_frame_target(target, candidates[0])


def task_metrics(measured: dict) -> dict:
    discrete = measured["discrete"]
    result = {
        "discrete": discrete["per_task"][0],
        "profile_bin_mae": discrete["profile_bin_mae"],
        "distance_bin_mae": discrete["distance_bin_mae"],
        "profile_codes_scalar_top8": discrete.get("profile_codes_scalar_top8"),
        "distance_code_scalar_top8": discrete.get("distance_code_scalar_top8"),
        "physical": measured["physical"]["per_task"][0],
        "tolerance": measured["tolerance"]["per_task"][0],
    }
    return json_value(result)


def compact_record(record: dict) -> dict:
    result = {key: record.get(key) for key in (
        "trajectory_id", "trajectory_number", "view_id", "instance_number",
        "sampling_protocol", "sampling_receipt", "position", "split", "row",
        "canonical_step_index", "sample_id", "source_sample_id", "observation_source",
        "current_step", "target_step", "metric_target_available", "metric_target_error",
        "metrics", "predicted_operation", "gt_operation", "operation_correct",
        "inference_completed", "compiled", "executed", "solid_valid", "strict_success",
        "error", "case_path", "teacher_recovery",
    )}
    cad = record.get("cad") or {}
    result["cad"] = {key: cad.get(key) for key in (
        "stage", "failure_stage", "quality_rejections",
    )}
    result["cad"]["quality"] = cad.get("quality")
    return result


def _rate(records: list[dict], key: str) -> float | None:
    values = [bool(row["metrics"]["discrete"][key]) for row in records
              if row.get("metrics") is not None]
    return sum(values) / len(values) if values else None


def aggregate(records: list[dict], trajectories: list[dict], planned: int) -> dict:
    inferred = [row for row in records if row.get("inference_completed")]
    comparable = [row for row in inferred if row.get("metrics") is not None]
    physical = [row["metrics"]["physical"] for row in comparable]
    result = {
        "planned_transitions": planned,
        "attempted_transitions": len(records),
        "inference_completed": len(inferred),
        "metric_comparable_transitions": len(comparable),
        "support_remap_unavailable": len(inferred) - len(comparable),
        "compiled": sum(bool(row.get("compiled")) for row in records),
        "executed": sum(bool(row.get("executed")) for row in records),
        "solid_valid": sum(bool(row.get("solid_valid")) for row in records),
        "strict_success": sum(bool(row.get("strict_success")) for row in records),
        "teacher_recovery_attempted": sum(
            bool((row.get("teacher_recovery") or {}).get("attempted")) for row in records),
        "teacher_recovery_succeeded": sum(
            bool((row.get("teacher_recovery") or {}).get("succeeded")) for row in records),
        "operation_accuracy": (sum(bool(row["operation_correct"]) for row in inferred) / len(inferred)
                               if inferred else None),
        "pointer_accuracy": _rate(comparable, "pointer"),
        "feature_skeleton_exact": _rate(comparable, "feature_skeleton"),
        "topology_exact": _rate(comparable, "topology"),
        "profile_module_exact": _rate(comparable, "profile_codes_with_topology"),
        "distance_module_exact": _rate(comparable, "distance_code"),
        "whole_action_discrete_exact": _rate(comparable, "whole_action_discrete"),
        "profile_final_mean_task_mae_mm": (
            sum(row["profile_final_mae_mm"] for row in physical) / len(physical) if physical else None),
        "distance_final_mae_mm": (
            sum(row["distance_final_error_mm"] for row in physical) / len(physical) if physical else None),
    }
    for threshold in (0.5, 1.0, 2.0, 3.0):
        label = str(threshold).replace(".", "p") + "mm"
        if physical:
            profile_ok = [row["profile_final_max_error_mm"] <= threshold for row in physical]
            distance_ok = [row["distance_final_error_mm"] <= threshold for row in physical]
            result[f"profile_within_{label}"] = sum(profile_ok) / len(physical)
            result[f"distance_within_{label}"] = sum(distance_ok) / len(physical)
            result[f"joint_parameters_within_{label}"] = sum(
                p and d for p, d in zip(profile_ok, distance_ok)) / len(physical)
    positions = {}
    maximum = max((int(row["position"]) for row in records), default=-1)
    for position in range(maximum + 1):
        subset = [row for row in records if int(row["position"]) == position]
        positions[str(position + 1)] = {
            "attempted": len(subset),
            "inferred": sum(bool(row.get("inference_completed")) for row in subset),
            "executed": sum(bool(row.get("executed")) for row in subset),
            "solid_valid": sum(bool(row.get("solid_valid")) for row in subset),
            "strict_success": sum(bool(row.get("strict_success")) for row in subset),
        }
    result["by_step_position"] = positions
    result["trajectory_count"] = len(trajectories)
    result["execution_completed_trajectories"] = sum(row["execution_completed"] for row in trajectories)
    result["strict_completed_trajectories"] = sum(row["strict_completed"] for row in trajectories)
    result["rollin_completed_trajectories"] = sum(
        bool(row.get("rollin_completed")) for row in trajectories)
    return result


def markdown(summary: dict) -> str:
    if "aggregate" in summary:
        value = summary["aggregate"]
        if summary.get("gt_state_feedback_used"):
            provenance = (
                "This is a DAgger collection rollout. Failed autonomous actions may be replaced "
                "by a strictly validated teacher recovery solely to reach later states. Recovery "
                "counts are separate and are never credited as autonomous success."
            )
        else:
            provenance = (
                "Each trajectory starts at its cached GT initial state. Later observations are "
                "rebuilt only from the previous autonomous FreeCAD output. No candidate "
                "reranking or RL is used."
            )
        lines = [
            "# Seen-design multi-step closed loop", "",
            provenance, "",
            f"Planned transitions: {value['planned_transitions']}; attempted: {value['attempted_transitions']}; ",
            f"executed: {value['executed']}; solid: {value['solid_valid']}; strict: {value['strict_success']}.", "",
            "| Step | Attempted | Inferred | Executed | Solid | Strict |", "|---:|---:|---:|---:|---:|---:|",
        ]
        for position, row in value["by_step_position"].items():
            lines.append(f"| {position} | {row['attempted']} | {row['inferred']} | "
                         f"{row['executed']} | {row['solid_valid']} | {row['strict_success']} |")
        return "\n".join(lines) + "\n"
    lines = [
        "# Seen-design strict multi-step closed loop", "",
        "Each next observation is rebuilt from the previous autonomous FreeCAD output. ",
        "No GT state, candidate reranking, or RL is used.", "",
        "| Position | Split | Source | Operation | Executed | Solid | Strict | Stop error |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for row in summary["steps"]:
        lines.append(
            f"| {row['position']} | {row['split']} | {row['observation_source']} | "
            f"{row['predicted_operation']} | {int(row['executed'])} | "
            f"{int(row['solid_valid'])} | {int(row['strict_success'])} | "
            f"{row.get('error') or ''} |"
        )
    lines += ["", f"Attempted: {summary['attempted_steps']}/{summary['fixed_horizon']}; "
                   f"executed: {summary['executed_steps']}; "
                   f"strict: {summary['strict_successes']}; "
                   f"trajectory completed: {summary['trajectory_completed']}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    configure_legacy()
    physical_gpu = str(args.physical_gpu)
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != physical_gpu
            or not torch.cuda.is_available()):
        raise RuntimeError(f"closed-loop frontend requires CUDA_VISIBLE_DEVICES={physical_gpu}")
    for path in (args.checkpoint, args.cache, args.prepared_dir, args.selection,
                 args.pointercad_builder, Path(args.freecad_cmd)):
        if not path.exists():
            raise FileNotFoundError(path)
    device = torch.device("cuda:0")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    with ExitStack() as stack:
        lock = stack.enter_context(gpu_lock_path(physical_gpu).open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection = load_external_trajectories(
            json.loads(args.selection.read_text(encoding="utf-8")), args.selection,
        )
        selection = limit_selection(selection, min_steps=args.min_steps,
                                    max_trajectories=args.max_trajectories)
        if "trajectories" in selection:
            budget = int(selection["transition_count"])
            if not budget:
                raise ValueError("no declared trajectory satisfies min-steps")
            cache = load_cache(args.cache,
                               train_limit=args.cache_train_limit or budget,
                               val_limit=args.cache_val_limit)
        else:
            cache = load_cache(args.cache, train_limit=32, val_limit=4)
        trajectories = selected_trajectories(cache, selection)
        trajectories = [value for value in trajectories
                        if len(value["rows"]) >= args.min_steps]
        if not trajectories:
            raise ValueError("no declared trajectory satisfies min-steps")
        if args.max_trajectories:
            trajectories = trajectories[:args.max_trajectories]
        trajectories = [{**value, "rows": value["rows"][:args.max_steps]}
                        for value in trajectories]
        canonical_trajectory_count = len(trajectories)
        trajectories = sampling_instances(trajectories, views=args.sampling_views,
                                          shard_index=args.shard_index,
                                          num_shards=args.num_shards)
        planned = sum(len(value["rows"]) for value in trajectories)
        model, checkpoint = load_actor(args.checkpoint, cache["spec"], device)
        post_sonata = cache["spec"].get("post_sonata_sampling")
        if post_sonata is not None:
            from cad_foundation.vla.point_delta_dataset import _stable_seed

            torch.set_float32_matmul_precision("highest")
        frontend, frontend_receipt = load_frontend(device)
        config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        admission = Path(config["data"]["canonical_dataset_admission"]).resolve()

        records = []
        trajectory_records = []
        with torch.inference_mode():
            for trajectory in trajectories:
                trajectory_number = trajectory["trajectory_number"]
                trajectory_id = trajectory["trajectory_id"]
                view_id = trajectory["view_id"]
                trajectory_dir = args.output_dir / trajectory_id
                if sampling_protocol(args, trajectory_id, view_id, 0) is not None:
                    trajectory_dir = trajectory_dir / f"view_{view_id:02d}"
                trajectory_dir.mkdir(parents=True)
                current_step: Path | None = None
                current_state_source: str | None = None
                local = []
                for position, (split, index, row) in enumerate(trajectory["rows"]):
                    step_dir = trajectory_dir / f"step_{position:02d}_{split}_{index:04d}"
                    step_dir.mkdir()
                    source_row = row["metadata"].get("source_row") or {}
                    canonical_step_index = row["metadata"].get(
                        "canonical_step_index", source_row.get("step_index")
                    )
                    if canonical_step_index is None:
                        raise ValueError("cached row has no canonical step index provenance")
                    base = {
                        "trajectory_id": trajectory_id, "trajectory_number": trajectory_number,
                        "view_id": view_id, "instance_number": trajectory["instance_number"],
                        "sampling_protocol": sampling_protocol(args, trajectory_id, view_id, position),
                        "position": position, "split": split, "row": index,
                        "canonical_step_index": int(canonical_step_index),
                        "sample_id": row["metadata"]["sample_id"],
                        "source_sample_id": row["metadata"]["source_sample_id"],
                        "language_text": row["metadata"]["language_text"],
                        "target_step": row["metadata"]["target_step"],
                    }
                    metric_target = None
                    metadata = None
                    unbatched = None
                    try:
                        template = torch.load(
                            prepared_row_path(args.prepared_dir, split, index, row),
                            map_location="cpu", weights_only=False,
                        )
                        metric_target = row["targets"]
                        metric_target_error = None
                        if position == 0 and base["sampling_protocol"] is None:
                            unbatched = {key: value.clone() for key, value in row["features"].items()}
                            metadata = dict(row["metadata"])
                            current_step = Path(metadata["current_step"])
                            observation_source = "cached_GT_initial_state"
                        else:
                            if position == 0:
                                current_step = Path(row["metadata"]["current_step"])
                                current_state_source = "resampled_GT_initial_state"
                            if current_step is None:
                                raise AssertionError("rollout state was lost")
                            if current_state_source is None:
                                raise AssertionError("rollout state provenance was lost")
                            sample_id = f"closed_loop_{trajectory_id}_step_{position:02d}"
                            if base["sampling_protocol"] is not None:
                                sample_id = (f"closed_loop_{args.sampling_stage}_r{args.sampling_round:02d}_"
                                             f"{trajectory_id}_v{view_id:02d}_step_{position:02d}")
                            rendered_surface = step_dir / "current.surface.npz"
                            render_surface(current_step, rendered_surface, sample_id,
                                           step_dir / "surface_worker",
                                           freecad_cmd=args.freecad_cmd,
                                           raw_points=args.raw_points)
                            brep = build_pointercad_asset(
                                args, current_step, step_dir, sample_id, admission,
                            )
                            observation, metadata = rebuild_rollout_observation(
                                template["observation"], row["metadata"], rendered_surface,
                                current_step, brep, rollout_sample_id=sample_id,
                                sampling_protocol=base["sampling_protocol"],
                                full_cloud=post_sonata is not None,
                            )
                            indices = None
                            if post_sonata is not None:
                                seed = _stable_seed(f"{trajectory_id}:{view_id}", post_sonata["seed"], 0)
                                indices = sample_encoded_indices(
                                    observation, post_sonata["count"], seed, method=post_sonata["method"],
                                )
                                metadata["post_sonata_sampling"] = dict(post_sonata, view_seed=seed)
                            unbatched = frozen_features(frontend, observation, device,
                                                       encoded_point_indices=indices)
                            for key in REMOVED_FEATURES:
                                unbatched.pop(key, None)
                            unbatched["language_token_ids"] = row["features"]["language_token_ids"].clone()
                            unbatched["language_token_mask"] = row["features"]["language_token_mask"].clone()
                            observation_source = current_state_source
                            try:
                                metric_target = remap_rollout_target(
                                    observation, metadata, row, cache["spec"])
                            except (ValueError, IndexError, KeyError) as error:
                                metric_target = None
                                metric_target_error = f"{type(error).__name__}: {error}"

                        features = batch_features(unbatched, device)
                        free = model(features)
                        final = model.sample_flow(free)
                        prediction = {key: json_value(value[0]) for key, value in final.items()}
                        gt_operation = int(row["targets"]["operation"])
                        metrics = None
                        gt = None
                        if metric_target is not None:
                            targets = batch_targets(metric_target, device)
                            metrics = task_metrics(compare(
                                free, final, targets, features["scale"], cache["spec"],
                            ))
                            gt = {key: json_value(value) for key, value in metric_target.items()}
                        from minimal_cad.cad_validation import execute_prediction
                        execution_row = {
                            "metadata": metadata,
                            "features": {"pointer_mask": unbatched["pointer_mask"]},
                        }
                        cad = execute_prediction(
                            execution_row, prediction, step_dir / "cad",
                            {"spec": cache["spec"], "cad_validation": {
                                "freecad_cmd": args.freecad_cmd,
                            }},
                        )
                        execution = cad.get("execution") or {}
                        output_step = execution.get("output_step")
                        record = {
                            **base, "observation_source": observation_source,
                            "sampling_receipt": metadata.get("post_sonata_sampling",
                                                             metadata.get("multiview_sampling")),
                            "current_step": str(current_step), "prediction": prediction,
                            "gt": gt, "metric_target_available": metric_target is not None,
                            "metric_target_error": metric_target_error, "metrics": metrics,
                            "predicted_operation": int(prediction["operation"]),
                            "gt_operation": gt_operation,
                            "operation_correct": int(prediction["operation"]) == gt_operation,
                            "inference_completed": True,
                            "compiled": cad.get("stage") in ("compiled", "executed"),
                            "executed": bool(execution.get("executed")),
                            "solid_valid": bool(execution.get("solid_valid")),
                            "strict_success": bool(cad.get("success")),
                            "error": cad.get("error") or execution.get("error"),
                            "cad": cad,
                        }
                    except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError,
                            subprocess.SubprocessError) as error:
                        output_step = None
                        record = {
                            **base, "observation_source": (
                                ("resampled_GT_initial_state" if base["sampling_protocol"]
                                 else "cached_GT_initial_state") if position == 0
                                else current_state_source),
                            "current_step": str(current_step) if current_step else None,
                            "prediction": None, "gt": None, "metrics": None,
                            "metric_target_available": False,
                            "metric_target_error": None, "inference_completed": False,
                            "compiled": False, "executed": False, "solid_valid": False,
                            "strict_success": False,
                            "error": f"{type(error).__name__}: {error}", "cad": None,
                        }

                    predicted_continuation = (
                        bool(record["executed"]) and bool(record["solid_valid"])
                        and output_step is not None and Path(output_step).is_file()
                    )
                    recovery_step = None
                    recovery = {"attempted": False, "succeeded": False}
                    if (args.teacher_recovery and not predicted_continuation
                            and metric_target is not None and metadata is not None
                            and unbatched is not None):
                        recovery["attempted"] = True
                        try:
                            from minimal_cad.cad_validation import execute_prediction
                            teacher_cad = execute_prediction(
                                {"metadata": metadata,
                                 "features": {"pointer_mask": unbatched["pointer_mask"]}},
                                {key: json_value(value) for key, value in metric_target.items()},
                                step_dir / "teacher_recovery_cad",
                                {"spec": cache["spec"], "cad_validation": {
                                    "freecad_cmd": args.freecad_cmd,
                                    "oracle_contract": True,
                                }},
                            )
                            teacher_execution = teacher_cad.get("execution") or {}
                            candidate = teacher_execution.get("output_step")
                            recovered = (
                                teacher_cad.get("success") is True
                                and teacher_execution.get("executed") is True
                                and teacher_execution.get("solid_valid") is True
                                and candidate is not None and Path(candidate).is_file()
                            )
                            recovery.update({
                                "succeeded": bool(recovered),
                                "stage": teacher_cad.get("stage"),
                                "executed": teacher_execution.get("executed") is True,
                                "solid_valid": teacher_execution.get("solid_valid") is True,
                                "strict_success": teacher_cad.get("success") is True,
                                "error": teacher_cad.get("error") or teacher_execution.get("error"),
                                "output_step": str(candidate) if candidate else None,
                            })
                            if recovered:
                                recovery_step = Path(candidate)
                        except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError,
                                subprocess.SubprocessError) as error:
                            recovery["error"] = f"{type(error).__name__}: {error}"
                    record["teacher_recovery"] = recovery
                    records.append(record)
                    local.append(record)
                    record["case_path"] = str((step_dir / "case.json").resolve())
                    atomic_json(step_dir / "case.json", record)
                    atomic_json(args.output_dir / "progress.json", {
                        "status": "RUNNING", "planned_transitions": planned,
                        "attempted_transitions": len(records),
                        "completed_trajectories": len(trajectory_records),
                        "current_trajectory": trajectory_id,
                        "view_id": view_id, "physical_gpu": args.physical_gpu,
                        "last": {key: record.get(key) for key in (
                            "trajectory_id", "position", "row", "inference_completed",
                            "executed", "solid_valid", "strict_success", "error")},
                        "teacher_recovery": recovery,
                    })
                    print(json.dumps({key: record.get(key) for key in (
                        "trajectory_id", "position", "row", "inference_completed", "executed",
                        "solid_valid", "strict_success", "error")}, ensure_ascii=False), flush=True)
                    if predicted_continuation:
                        current_step = Path(output_step)
                        current_state_source = "previous_autonomous_FreeCAD_STEP"
                    elif recovery_step is not None:
                        current_step = recovery_step
                        current_state_source = "previous_teacher_recovery_FreeCAD_STEP"
                    else:
                        break
                trajectory_record = {
                    "trajectory_id": trajectory_id,
                    "view_id": view_id, "instance_number": trajectory["instance_number"],
                    "planned_steps": len(trajectory["rows"]),
                    "attempted_steps": len(local),
                    "execution_completed": (len(local) == len(trajectory["rows"])
                                             and all(row["executed"] and row["solid_valid"]
                                                     for row in local)),
                    "strict_completed": (len(local) == len(trajectory["rows"])
                                          and all(row["strict_success"] for row in local)),
                    "rollin_completed": len(local) == len(trajectory["rows"]),
                }
                trajectory_records.append(trajectory_record)
                atomic_json(trajectory_dir / "trajectory.json", {
                    **trajectory_record, "steps": [compact_record(row) for row in local],
                })

        summary = {
            "schema": "cad_autonomous.seen_multistep_closed_loop.v2",
            "status": "COMPLETE",
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": digest(args.checkpoint),
            "cache": str(args.cache.resolve()),
            "selection": str(args.selection.resolve()),
            "selection_scope": selection.get(
                "validation_scope", "historical_strict_seen_design_trajectory"),
            "train_budget": len(cache["train"]), "val_budget": len(cache["val"]),
            "fixed_horizon": planned,
            "physical_gpu": args.physical_gpu,
            "shard_index": args.shard_index, "num_shards": args.num_shards,
            "sampling_views": args.sampling_views, "sampling_round": args.sampling_round,
            "sampling_stage": args.sampling_stage, "raw_points": args.raw_points,
            "canonical_trajectory_count": canonical_trajectory_count,
            "planned_instance_ids": [value["instance_number"] for value in trajectories],
            "target_conditioned_fixed_language": True,
            "rl_used": False,
            "gt_state_feedback_used": bool(args.teacher_recovery),
            "rollin_policy": ("actor_with_strict_teacher_recovery"
                              if args.teacher_recovery else "autonomous_actor"),
            "target_reranking_used": False,
            "attempted_steps": len(records),
            "executed_steps": sum(row["executed"] for row in records),
            "strict_successes": sum(row["strict_success"] for row in records),
            "trajectory_completed": (len(trajectory_records) == 1
                                     and trajectory_records[0]["execution_completed"]),
            "trajectory_total": len(trajectory_records),
            "trajectories": trajectory_records,
            "aggregate": aggregate(records, trajectory_records, planned),
            "frontend_receipt": frontend_receipt,
            "steps": [compact_record(row) for row in records],
            "sources": source_hashes(ROOT),
        }
        atomic_json(args.output_dir / "summary.json", summary)
        (args.output_dir / "REPORT_ZH.md").write_text(markdown(summary), encoding="utf-8")
        print(f"RUN_COMPLETE={args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
