"""Generate, execute, and attach ranked CAD-VLA candidates to training rows."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from cad_foundation.inference.rollout_cad_vla_closed_loop import _load_checkpoint, geometry_scale_for_row
from cad_foundation.models.joint_typed_fsq import JointTypedFSQValueDecoder
from cad_foundation.training.train_cad_vla import load_config, move_to_device, resolve_path
from cad_foundation.vla.action_ir import TypedFSQDecoder, parse_action_tokens
from cad_foundation.vla.candidates import generate_action_candidates
from cad_foundation.vla.compiler import CADActionCompiler
from cad_foundation.vla.dataset import CADVLADataset, cad_vla_collate
from cad_foundation.vla.executor import (
    CandidateScoreWeights,
    ExecutionContext,
    FreeCADExecutor,
    NextStateOracleThresholds,
    length_unit_scale_for_dataset,
    next_state_equivalent,
    next_state_oracle_quality,
    score_execution_result,
)
from cad_foundation.vla.io import iter_jsonl, resolve_path as resolve_asset
from cad_foundation.vla.model import build_cad_vla_model
from cad_foundation.vla.quantization import TypedScalarQuantizer
from cad_foundation.vla.schema import deserialize_tokens
from cad_foundation.vla.vocab import CADVLAVocabulary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build executor preference/multi-positive CAD-VLA manifest")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path)
    parser.add_argument("--fsq-config", type=Path)
    parser.add_argument("--fsq-checkpoint", type=Path)
    parser.add_argument("--joint-fsq-checkpoint", type=Path)
    parser.add_argument("--geometry-scale", type=float)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--max-action-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--flow-steps", type=int, default=24)
    parser.add_argument("--positive-score-margin", type=float, default=0.05)
    parser.add_argument("--positive-next-chamfer-margin", type=float, default=0.01)
    parser.add_argument("--positive-next-fscore-margin", type=float, default=0.05)
    parser.add_argument("--oracle-max-next-chamfer", type=float, default=0.02)
    parser.add_argument("--oracle-min-next-fscore", type=float, default=0.80)
    parser.add_argument("--oracle-max-next-volume-error", type=float, default=0.10)
    parser.add_argument("--oracle-max-next-area-error", type=float, default=0.10)
    parser.add_argument("--oracle-max-next-bbox-error-norm", type=float, default=0.05)
    parser.add_argument(
        "--oracle-require-body-match",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--oracle-require-tiny-body-match",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--freecad-cmd", default=None)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20260716)
    return parser.parse_args()


def _path(asset: dict[str, Any], key: str, roots: list[Path]) -> Path | None:
    return resolve_asset(asset.get(key), roots)


def _json_vector(values: list[float] | None) -> list[float | None] | None:
    if values is None:
        return None
    result: list[float | None] = []
    for value in values:
        numeric = float(value)
        result.append(numeric if math.isfinite(numeric) else None)
    return result


def _refinement_diagnostics(
    predicted: list[float] | None,
    predicted_mask: list[bool] | None,
    target: list[float],
    target_mask: list[bool],
) -> dict[str, float]:
    if predicted is None:
        return {"overlap_values": 0.0}
    count = min(len(predicted), len(target), len(target_mask))
    mask = list(predicted_mask or [True] * len(predicted))
    mask.extend([False] * max(0, count - len(mask)))
    errors = [
        abs(float(predicted[index]) - float(target[index]))
        for index in range(count)
        if bool(mask[index])
        and bool(target_mask[index])
        and math.isfinite(float(predicted[index]))
        and math.isfinite(float(target[index]))
    ]
    if not errors:
        return {"overlap_values": 0.0}
    return {
        "overlap_values": float(len(errors)),
        "normalized_mae": float(sum(errors) / len(errors)),
        "normalized_rmse": float(math.sqrt(sum(value * value for value in errors) / len(errors))),
        "normalized_max_abs_error": float(max(errors)),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    config_path = args.config.resolve()
    config = load_config(config_path)
    data_cfg = config["data"]
    model_cfg = config.get("model") or {}
    backbone_cfg = model_cfg.get("backbone") or {}
    text_cfg = backbone_cfg.get("text_tokenizer") or {}
    qwen_text = str(backbone_cfg.get("type", "custom")).lower() in {"qwen", "qwen3"}
    roots = [args.manifest.parent, Path.cwd(), *[resolve_path(path, config_path) for path in data_cfg.get("roots", [])]]
    vocab = CADVLAVocabulary.load(resolve_path(config["paths"]["vocab"], config_path))
    dataset = CADVLADataset(
        args.manifest.resolve(),
        vocab,
        roots=roots,
        num_points=int(data_cfg.get("num_points", 2048)),
        max_text_tokens=int(data_cfg.get("max_text_tokens", 128)),
        text_hash_buckets=int((model_cfg.get("text_encoder") or {}).get("hash_buckets", 32768)),
        max_history_tokens=int(data_cfg.get("max_history_tokens", 128)),
        max_action_tokens=int(data_cfg.get("max_action_tokens", 384)),
        max_entities=int(data_cfg.get("max_entities", 256)),
        load_brep=bool(data_cfg.get("load_brep", False)),
        require_goal_points=True,
        max_refinement_values=int(data_cfg.get("max_refinement_values", 240)),
        max_positive_sequences=1,
        max_preference_candidates=1,
        hf_tokenizer_path=(resolve_path(backbone_cfg["model_path"], config_path) if qwen_text else None),
        hf_tokenizer_local_files_only=bool(backbone_cfg.get("local_files_only", True)),
        hf_tokenizer_trust_remote_code=bool(backbone_cfg.get("trust_remote_code", False)),
        hf_tokenizer_use_fast=bool(text_cfg.get("use_fast", True)),
        text_apply_chat_template=bool(text_cfg.get("apply_chat_template", False)),
        text_system_prompt=str(text_cfg.get("system_prompt", "")),
        text_prompt_template=str(text_cfg.get("prompt_template", "{instruction}")),
    )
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
    quantizer = TypedScalarQuantizer(vocab.geometry_specs)
    executor = FreeCADExecutor(freecad_cmd=args.freecad_cmd, timeout=args.timeout)
    weights = CandidateScoreWeights(**((config.get("candidate_scoring") or {}).get("weights") or {}))
    oracle_thresholds = NextStateOracleThresholds(
        max_chamfer_norm=float(args.oracle_max_next_chamfer),
        min_fscore_2pct=float(args.oracle_min_next_fscore),
        max_volume_rel_error=float(args.oracle_max_next_volume_error),
        max_area_rel_error=float(args.oracle_max_next_area_error),
        max_bbox_error_norm=float(args.oracle_max_next_bbox_error_norm),
        require_body_match=bool(args.oracle_require_body_match),
        require_tiny_body_match=bool(args.oracle_require_tiny_body_match),
    )
    precision = str((config.get("training") or {}).get("precision", "bf16")).lower()
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    shard_count = max(int(args.num_shards), 1)
    shard_index = int(args.shard_index)
    if not 0 <= shard_index < shard_count:
        raise ValueError(f"shard-index must be in [0, {shard_count}), got {shard_index}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    completed_ids: set[str] = set()
    if args.resume and args.out.exists():
        completed_ids = {str(row.get("sample_id")) for row in iter_jsonl(args.out)}
    target_path = args.out if args.resume else args.out.with_suffix(args.out.suffix + ".tmp")
    mode = "a" if args.resume and args.out.exists() else "w"
    processed = 0
    preference_rows_count = 0
    alternative_count = 0
    oracle_eligible_rows = 0
    oracle_eligible_policy_candidates = 0
    eligible = [index for index in range(len(dataset)) if index % shard_count == shard_index]
    if args.max_rows > 0:
        eligible = eligible[: int(args.max_rows)]
    with target_path.open(mode, encoding="utf-8") as output_handle:
      for index in eligible:
        item = dataset[index]
        row = dict(dataset.rows[index])
        if str(row.get("sample_id")) in completed_ids:
            continue
        raw_batch = cad_vla_collate([item])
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
                flow_seed=args.seed + index,
            )[0]
        current = row.get("current") or {}
        next_state = row.get("next") or {}
        goal = row.get("goal") or {}
        design_json = None
        if args.fusion_root is not None and str(row.get("dataset")) == "fusion360":
            candidate = args.fusion_root / "reconstruction" / f"{row.get('episode_id')}.json"
            design_json = candidate if candidate.exists() else None
        context = ExecutionContext(
            current_step=_path(current, "step_path", roots),
            goal_step=_path(goal, "step_path", roots),
            next_step=_path(next_state, "step_path", roots),
            current_point_path=_path(current, "point_path", roots),
            goal_point_path=_path(goal, "point_path", roots),
            design_json=design_json,
            output_root=args.execution_dir / str(row.get("sample_id")).replace("/", "_"),
            entities=item["entities"],
            history_static_tokens=list(row.get("history_static_tokens") or []),
            length_unit_scale=length_unit_scale_for_dataset(row.get("dataset")),
        )
        geometry_scale = geometry_scale_for_row(row, args.geometry_scale)
        preference_rows: list[dict[str, Any]] = []
        refinement_target = item["refinement_target"].tolist()
        refinement_target_mask = item["refinement_mask"].bool().tolist()
        demonstration_tokens = deserialize_tokens(row["target_sequence"])
        demonstration_ir = parse_action_tokens(
            demonstration_tokens,
            entities=item["entities"],
            quantizer=quantizer,
        )
        demonstration_compiled = compiler.compile(
            demonstration_ir,
            structured_refinement=refinement_target,
            structured_mask=refinement_target_mask,
            structured_source="ground_truth_refinement",
            geometry_scale=geometry_scale,
        )
        demonstration_result = executor.execute(
            demonstration_compiled,
            demonstration_ir,
            context,
            candidate_id="demonstration",
        )
        score_execution_result(
            demonstration_result,
            demonstration_ir,
            weights=weights,
            program_tokens=len(demonstration_tokens),
        )
        demonstration_oracle = next_state_oracle_quality(
            demonstration_result.metrics,
            executed=demonstration_result.executed,
            solid_valid=demonstration_result.solid_valid,
            thresholds=oracle_thresholds,
        )
        preference_rows.append({
            "source": "demonstration_executor",
            "sequence": row["target_sequence"],
            "score": demonstration_result.total_score,
            "executed": demonstration_result.executed,
            "solid_valid": demonstration_result.solid_valid,
            "action_ir": demonstration_ir.to_json(),
            "compiled_action": demonstration_compiled.to_json(),
            "geometry_source": demonstration_compiled.diagnostics.get("geometry_source"),
            "structured_refinement": _json_vector(refinement_target),
            "structured_mask": refinement_target_mask,
            "next_state_equivalent": bool(demonstration_oracle["passed"]),
            "oracle_quality": demonstration_oracle,
            "refinement_vs_gt": _refinement_diagnostics(
                refinement_target,
                refinement_target_mask,
                refinement_target,
                refinement_target_mask,
            ),
            "execution": demonstration_result.to_json(),
        })
        for candidate in candidates:
            compiled = compiler.compile(
                candidate.action_ir,
                structured_refinement=candidate.structured_refinement,
                structured_mask=candidate.structured_mask,
                structured_source="conditional_flow",
                geometry_scale=geometry_scale,
            )
            result = executor.execute(compiled, candidate.action_ir, context, candidate_id=candidate.candidate_id)
            score_execution_result(
                result,
                candidate.action_ir,
                weights=weights,
                program_tokens=len(candidate.generated.tokens),
            )
            candidate_metrics = result.metrics or {}
            candidate_oracle = next_state_oracle_quality(
                candidate_metrics,
                executed=result.executed,
                solid_valid=result.solid_valid,
                thresholds=oracle_thresholds,
            )
            equivalent_to_next = bool(
                demonstration_oracle["passed"]
                and candidate_oracle["passed"]
                and next_state_equivalent(
                    candidate_metrics,
                    demonstration_result.metrics,
                    chamfer_margin=args.positive_next_chamfer_margin,
                    fscore_margin=args.positive_next_fscore_margin,
                )
            )
            preference_rows.append({
                "source": "policy_executor",
                "sequence": [token.to_json() for token in candidate.generated.tokens],
                "score": result.total_score,
                "executed": result.executed,
                "solid_valid": result.solid_valid,
                "action_ir": candidate.action_ir.to_json(),
                "compiled_action": compiled.to_json(),
                "geometry_source": compiled.diagnostics.get("geometry_source"),
                "structured_refinement": _json_vector(candidate.structured_refinement),
                "structured_mask": candidate.structured_mask,
                "next_state_equivalent": equivalent_to_next,
                "oracle_quality": candidate_oracle,
                "refinement_vs_gt": _refinement_diagnostics(
                    candidate.structured_refinement,
                    candidate.structured_mask,
                    refinement_target,
                    refinement_target_mask,
                ),
                "candidate": candidate.to_json(),
                "execution": result.to_json(),
            })
        preference_rows.sort(key=lambda value: float(value["score"]), reverse=True)
        row["candidate_preferences"] = preference_rows
        row["executor_oracle"] = {
            "eligible": bool(demonstration_oracle["passed"]),
            "demonstration": demonstration_oracle,
            "eligible_policy_candidates": sum(
                bool(candidate.get("oracle_quality", {}).get("passed"))
                for candidate in preference_rows
                if candidate.get("source") == "policy_executor"
            ),
        }
        best_score = float(preference_rows[0]["score"])
        existing = {json.dumps(row["target_sequence"], sort_keys=True)}
        valid_alternatives = []
        for candidate in preference_rows:
            if not candidate.get("executed") or not candidate.get("solid_valid"):
                continue
            if float(candidate["score"]) < best_score - float(args.positive_score_margin):
                continue
            if not bool(candidate.get("next_state_equivalent", True)):
                continue
            key = json.dumps(candidate["sequence"], sort_keys=True)
            if key in existing:
                continue
            existing.add(key)
            valid_alternatives.append({
                "target_sequence": candidate["sequence"],
                "score": candidate["score"],
                "source": candidate["source"],
            })
        row["valid_target_sequences"] = valid_alternatives
        output_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        output_handle.flush()
        processed += 1
        preference_rows_count += int(len(preference_rows) >= 2)
        alternative_count += len(valid_alternatives)
        oracle_eligible_rows += int(bool(demonstration_oracle["passed"]))
        oracle_eligible_policy_candidates += int(row["executor_oracle"]["eligible_policy_candidates"])
        if processed % 10 == 0:
            print(json.dumps({
                "processed": processed,
                "eligible": len(eligible),
                "sample_id": row.get("sample_id"),
                "shard": f"{shard_index}/{shard_count}",
            }, ensure_ascii=False))
    if target_path != args.out:
        target_path.replace(args.out)
    print(json.dumps({
        "output": args.out.resolve().as_posix(),
        "rows_written_this_run": processed,
        "rows_previously_present": len(completed_ids),
        "rows_with_preferences_this_run": preference_rows_count,
        "alternative_positive_sequences_this_run": alternative_count,
        "oracle_eligible_rows_this_run": oracle_eligible_rows,
        "oracle_eligible_policy_candidates_this_run": oracle_eligible_policy_candidates,
        "oracle_thresholds": oracle_thresholds.__dict__,
        "shard_index": shard_index,
        "num_shards": shard_count,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
