"""Closed-loop CAD-VLA inference with K proposals and kernel reranking."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import torch

from cad_foundation.models.joint_typed_fsq import JointTypedFSQValueDecoder
from cad_foundation.training.train_cad_vla import load_config, move_to_device, resolve_path
from cad_foundation.vla.action_ir import TypedFSQDecoder
from cad_foundation.vla.candidates import generate_action_candidates
from cad_foundation.vla.compiler import CADActionCompiler
from cad_foundation.vla.dataset import CADVLADataset, cad_vla_collate
from cad_foundation.vla.executor import (
    CandidateScoreWeights,
    ExecutionContext,
    FreeCADExecutor,
    commit_execution,
    length_unit_scale_for_dataset,
    rank_execution_results,
    score_execution_result,
)
from cad_foundation.vla.io import iter_jsonl, resolve_path as resolve_asset, write_jsonl
from cad_foundation.vla.model import build_cad_vla_model
from cad_foundation.vla.native_ir import NativeEntityRegistry
from cad_foundation.vla.schema import BOS_TOKEN, EOS_TOKEN, static
from cad_foundation.vla.vocab import CADVLAVocabulary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run complete closed-loop CAD-VLA inference")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--current-points", type=Path)
    parser.add_argument("--goal-points", type=Path)
    parser.add_argument("--current-step", type=Path)
    parser.add_argument("--goal-step", type=Path)
    parser.add_argument("--design-json", type=Path)
    parser.add_argument("--fusion-root", type=Path)
    parser.add_argument("--instruction", default="Reconstruct the target CAD model.")
    parser.add_argument("--entities-json", type=Path)
    parser.add_argument("--fsq-config", type=Path)
    parser.add_argument("--fsq-checkpoint", type=Path)
    parser.add_argument("--joint-fsq-checkpoint", type=Path)
    parser.add_argument("--geometry-scale", type=float)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--max-action-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--flow-steps", type=int, default=24)
    parser.add_argument("--goal-distance-threshold", type=float, default=0.01)
    parser.add_argument("--goal-fscore-threshold", type=float, default=0.98)
    parser.add_argument("--freecad-cmd", default=None)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument(
        "--force-first-action",
        default=None,
        help="Constrain the first generated action family, for example EXTRUDE.",
    )
    parser.add_argument(
        "--require-output-step",
        action="store_true",
        help="Only select candidates that produced a new STEP file.",
    )
    return parser.parse_args()


def _load_checkpoint(model: torch.nn.Module, path: Path) -> None:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state, strict=True)


def geometry_scale_for_row(row: dict[str, Any], override: float | None = None) -> float:
    """Recover the normalization scale used when geometry targets were cached."""

    if override is not None:
        value = abs(float(override))
        if not math.isfinite(value) or value < 1.0e-8:
            raise ValueError(f"geometry-scale must be finite and positive, got {override}")
        return value
    if str(row.get("dataset", "")).lower() == "fusion360":
        return 10.0
    sizes = ((row.get("goal") or {}).get("summary") or {}).get("bbox_size") or []
    finite = [
        abs(float(value))
        for value in sizes
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    ]
    return max(max(finite, default=1.0), 1.0e-3)


def _source_row(args: argparse.Namespace, roots: list[Path]) -> dict[str, Any]:
    if args.manifest is not None:
        if args.row_index < 0:
            raise IndexError(f"row-index must be non-negative, got {args.row_index}")
        selected = None
        row_count = 0
        for row_count, candidate in enumerate(iter_jsonl(args.manifest), start=1):
            if row_count - 1 == args.row_index:
                selected = candidate
                break
        if selected is None:
            raise IndexError(
                f"row-index {args.row_index} outside manifest with fewer than "
                f"{max(row_count, 0)} rows"
            )
        row = dict(selected)
        row["current"] = dict(row.get("current") or {})
        row["goal"] = dict(row.get("goal") or {})
        for key in ("point_path", "step_path"):
            path = resolve_asset(row["current"].get(key), roots)
            row["current"][key] = path.as_posix() if path is not None else None
            path = resolve_asset(row["goal"].get(key), roots)
            row["goal"][key] = path.as_posix() if path is not None else None
        return row
    if args.current_points is None or args.goal_points is None:
        raise ValueError("Provide --manifest or both --current-points and --goal-points")
    entities = []
    if args.entities_json is not None:
        payload = json.loads(args.entities_json.read_text(encoding="utf-8"))
        entities = payload.get("entities", payload) if isinstance(payload, dict) else payload
    return {
        "schema": "cad_vla.rollout_seed.v1",
        "dataset": "inference",
        "sample_id": "rollout_seed",
        "episode_id": "rollout",
        "instruction": args.instruction,
        "current": {
            "point_path": args.current_points.resolve().as_posix(),
            "step_path": args.current_step.resolve().as_posix() if args.current_step else None,
        },
        "goal": {
            "point_path": args.goal_points.resolve().as_posix(),
            "step_path": args.goal_step.resolve().as_posix() if args.goal_step else None,
        },
        "entities": entities,
        "history_static_tokens": [],
    }


def _rollout_batch(
    *,
    context: ExecutionContext,
    source: dict[str, Any],
    output_dir: Path,
    step_index: int,
    vocab: CADVLAVocabulary,
    data_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    roots: list[Path],
) -> tuple[dict[str, Any], dict[str, Any]]:
    backbone_cfg = model_cfg.get("backbone") or {}
    text_cfg = backbone_cfg.get("text_tokenizer") or {}
    qwen_text = str(backbone_cfg.get("type", "custom")).lower() in {"qwen", "qwen3"}
    row = {
        "schema": "cad_vla.step.v1",
        "dataset": str(source.get("dataset", "inference")),
        "sample_id": f"rollout::{step_index:04d}",
        "episode_id": str(source.get("episode_id", "rollout")),
        "instruction": str(source.get("instruction") or "Reconstruct the target CAD model."),
        "current": {
            "point_path": context.current_point_path.as_posix() if context.current_point_path else None,
            "step_path": context.current_step.as_posix() if context.current_step else None,
        },
        "goal": {
            "point_path": context.goal_point_path.as_posix() if context.goal_point_path else None,
            "step_path": context.goal_step.as_posix() if context.goal_step else None,
        },
        "next": {},
        "history_static_tokens": list(context.history_static_tokens),
        "entities": list(context.entities),
        "target_sequence": [static(BOS_TOKEN).to_json(), static(EOS_TOKEN).to_json()],
        "target_ir": {"action": "rollout_placeholder"},
    }
    manifest = output_dir / "contexts" / f"step_{step_index:04d}.jsonl"
    write_jsonl(manifest, [row])
    dataset = CADVLADataset(
        manifest,
        vocab,
        roots=roots,
        num_points=int(data_cfg.get("num_points", 2048)),
        max_text_tokens=int(data_cfg.get("max_text_tokens", 128)),
        text_hash_buckets=int((model_cfg.get("text_encoder") or {}).get("hash_buckets", 32768)),
        max_history_tokens=int(data_cfg.get("max_history_tokens", 128)),
        max_action_tokens=int(data_cfg.get("max_action_tokens", 384)),
        max_entities=int(data_cfg.get("max_entities", 256)),
        load_brep=False,
        require_goal_points=True,
        max_refinement_values=int(data_cfg.get("max_refinement_values", 240)),
        max_positive_sequences=1,
        max_preference_candidates=1,
        hf_tokenizer_path=(
            Path(os.path.expanduser(os.path.expandvars(str(backbone_cfg["model_path"])))).resolve()
            if qwen_text
            else None
        ),
        hf_tokenizer_local_files_only=bool(backbone_cfg.get("local_files_only", True)),
        hf_tokenizer_trust_remote_code=bool(backbone_cfg.get("trust_remote_code", False)),
        hf_tokenizer_use_fast=bool(text_cfg.get("use_fast", True)),
        text_apply_chat_template=bool(text_cfg.get("apply_chat_template", False)),
        text_system_prompt=str(text_cfg.get("system_prompt", "")),
        text_prompt_template=str(text_cfg.get("prompt_template", "{instruction}")),
    )
    item = dataset[0]
    return cad_vla_collate([item]), item


def _history_from_candidate(tokens: list[Any]) -> list[str]:
    return [
        str(token.value)
        for token in tokens
        if token.kind.value == 0 and (
            str(token.value).startswith("<ACTION:")
            or str(token.value).startswith("<ENUM:OPERATION=")
            or str(token.value) == "<END_ACTION>"
        )
    ]


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    config_path = args.config.resolve()
    config = load_config(config_path)
    data_cfg = config["data"]
    roots = [resolve_path(path, config_path) for path in data_cfg.get("roots", [])]
    roots = [config_path.parent.parent, Path.cwd(), *roots]
    source = _source_row(args, roots)
    vocab = CADVLAVocabulary.load(resolve_path(config["paths"]["vocab"], config_path))
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    model = build_cad_vla_model(config["model"], vocab)
    _load_checkpoint(model, args.checkpoint.resolve())
    model.to(device).eval()

    fsq_config = args.fsq_config
    fsq_checkpoint = args.fsq_checkpoint
    if fsq_config is None and (config.get("paths") or {}).get("fsq_config"):
        fsq_config = resolve_path(config["paths"]["fsq_config"], config_path)
    if fsq_checkpoint is None and (config.get("paths") or {}).get("fsq_checkpoint"):
        fsq_checkpoint = resolve_path(config["paths"]["fsq_checkpoint"], config_path)
    fsq_decoder = None
    if fsq_config is not None and fsq_checkpoint is not None:
        fsq_decoder = TypedFSQDecoder.load(
            config_path=fsq_config.resolve(),
            checkpoint_path=fsq_checkpoint.resolve(),
            device=device,
        )
    joint_fsq_checkpoint = args.joint_fsq_checkpoint
    if joint_fsq_checkpoint is None and (config.get("paths") or {}).get("joint_fsq_checkpoint"):
        joint_fsq_checkpoint = resolve_path(config["paths"]["joint_fsq_checkpoint"], config_path)
    joint_fsq_decoder = (
        JointTypedFSQValueDecoder.load(joint_fsq_checkpoint.resolve(), device=device)
        if joint_fsq_checkpoint is not None
        else None
    )
    compiler = CADActionCompiler(fsq_decoder, joint_fsq_decoder)
    executor = FreeCADExecutor(freecad_cmd=args.freecad_cmd, timeout=args.timeout)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    current = source.get("current") or {}
    goal = source.get("goal") or {}
    design_json = args.design_json
    if design_json is None and args.fusion_root is not None and str(source.get("dataset")) == "fusion360":
        candidate = args.fusion_root / "reconstruction" / f"{source.get('episode_id')}.json"
        design_json = candidate if candidate.exists() else None
    context = ExecutionContext(
        current_step=Path(current["step_path"]) if current.get("step_path") else args.current_step,
        goal_step=Path(goal["step_path"]) if goal.get("step_path") else args.goal_step,
        current_point_path=Path(current["point_path"]) if current.get("point_path") else args.current_points,
        goal_point_path=Path(goal["point_path"]) if goal.get("point_path") else args.goal_points,
        output_root=args.output_dir / "executor",
        design_json=design_json,
        entities=list(source.get("entities") or []),
        entity_registry=NativeEntityRegistry.from_json(source.get("entity_registry")),
        history_static_tokens=list(source.get("history_static_tokens") or []),
        length_unit_scale=length_unit_scale_for_dataset(source.get("dataset")),
    )
    trace: list[dict[str, Any]] = []
    precision = str((config.get("training") or {}).get("precision", "bf16")).lower()
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    weights = CandidateScoreWeights(**((config.get("candidate_scoring") or {}).get("weights") or {}))
    geometry_scale = geometry_scale_for_row(source, args.geometry_scale)

    for step_index in range(max(args.max_steps, 1)):
        raw_batch, item = _rollout_batch(
            context=context,
            source=source,
            output_dir=args.output_dir,
            step_index=step_index,
            vocab=vocab,
            data_cfg=data_cfg,
            model_cfg=config["model"],
            roots=roots,
        )
        batch = move_to_device(raw_batch, device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
            candidates = generate_action_candidates(
                model,
                batch,
                vocab,
                num_candidates=args.num_candidates,
                max_tokens=args.max_action_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                entities=[item["entities"]],
                flow_steps=args.flow_steps,
                flow_seed=args.seed + step_index,
                forced_action=args.force_first_action if step_index == 0 else None,
            )[0]
        evaluated = []
        records = []
        for candidate in candidates:
            compiled = compiler.compile(
                candidate.action_ir,
                structured_refinement=candidate.structured_refinement,
                structured_mask=candidate.structured_mask,
                structured_source="conditional_flow",
                geometry_scale=geometry_scale,
            )
            result = executor.execute(
                compiled,
                candidate.action_ir,
                context,
                candidate_id=candidate.candidate_id,
            )
            score_execution_result(
                result,
                candidate.action_ir,
                weights=weights,
                program_tokens=len(candidate.generated.tokens),
            )
            evaluated.append(result)
            records.append({
                "candidate": candidate.to_json(),
                "compiled": compiled.to_json(),
                "execution": result.to_json(),
            })
        eligible = [
            result
            for result in evaluated
            if not args.require_output_step or result.output_step is not None
        ]
        ranked = rank_execution_results(eligible)
        if not ranked or not ranked[0].executed:
            trace.append({
                "step": step_index,
                "candidates": records,
                "selected": None,
                "stop": (
                    "no_candidate_produced_output_step"
                    if args.require_output_step and evaluated
                    else "no_executable_candidate"
                ),
            })
            break
        selected = ranked[0]
        selected_candidate = next(item for item in candidates if item.candidate_id == selected.candidate_id)
        context = commit_execution(context, selected)
        context.history_static_tokens.extend(_history_from_candidate(selected_candidate.generated.tokens))
        trace.append({
            "step": step_index,
            "candidates": records,
            "selected": selected.candidate_id,
            "selected_score": selected.total_score,
        })
        distance = float(selected.metrics.get("point_chamfer_norm", 1.0))
        fscore = float(selected.metrics.get("point_fscore_2pct", 0.0))
        if distance <= args.goal_distance_threshold or fscore >= args.goal_fscore_threshold:
            trace[-1]["stop"] = "goal_reached"
            break

    output = {
        "schema": "cad_vla.closed_loop_rollout.v1",
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "config": config_path.as_posix(),
        "forced_first_action": args.force_first_action,
        "require_output_step": bool(args.require_output_step),
        "steps": trace,
        "completed_steps": len(trace),
        "final_step": context.current_step.as_posix() if context.current_step else None,
        "final_points": context.current_point_path.as_posix() if context.current_point_path else None,
        "final_document": context.metadata.get("current_fcstd"),
        "final_entity_registry": context.entity_registry.to_json(),
    }
    output_path = args.output_dir / "rollout.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": output_path.as_posix(), **{key: output[key] for key in ("completed_steps", "final_step", "final_points")}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
