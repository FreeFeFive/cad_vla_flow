"""One-step and closed-loop inference for the point-only Fusion CAD-VLA."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
from typing import Any

import numpy as np
import torch

from cad_foundation.training.train_cad_vla import load_config, resolve_path
from cad_foundation.vla.action_ir import CanonicalActionIR
from cad_foundation.vla.compiler import CompiledCADAction
from cad_foundation.vla.executor import (
    CandidateScoreWeights,
    ExecutionContext,
    FreeCADExecutor,
    length_unit_scale_for_dataset,
    rank_execution_results,
    score_execution_result,
)
from cad_foundation.vla.io import iter_jsonl
from cad_foundation.vla.point_delta import (
    load_surface_points,
    point_cloud_scale,
    solve_predicted_extrusion,
)
from cad_foundation.vla.point_delta_dataset import FusionPointDeltaVocabulary
from cad_foundation.vla.point_delta_model import QwenSonataPointDeltaPolicy
from cad_foundation.vla.qwen_model import _load_qwen_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Roll out point-only Fusion CAD-VLA")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--max-rollout-steps", type=int, default=1)
    parser.add_argument("--candidate-count", type=int)
    parser.add_argument("--num-points", type=int)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--freecad-cmd", default=os.environ.get("FREECAD_CMD", "freecadcmd"))
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def _stable_seed(value: str, seed: int) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") + int(seed)) % (2**32 - 1)


def _sample_surface(
    surface: dict[str, np.ndarray],
    *,
    count: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    total = int(surface["points"].shape[0])
    if total <= 0:
        raise ValueError("Cannot sample an empty CAD surface")
    index = rng.choice(np.arange(total), size=count, replace=total < count)
    return {
        "points": surface["points"][index].astype(np.float32, copy=False),
        "normals": surface["normals"][index].astype(np.float32, copy=False),
        "surface_type_ids": surface["surface_type_ids"][index].astype(np.int64, copy=False),
    }


def _tokenize_prompt(tokenizer: Any, prompt: str, maximum: int) -> tuple[torch.Tensor, torch.Tensor]:
    if tokenizer is None:
        values = [
            1 + int.from_bytes(
                hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(),
                "little",
            ) % 8191
            for token in prompt.split()
        ][:maximum]
        encoded = {"input_ids": values or [1]}
    else:
        encoded = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=maximum,
            return_attention_mask=True,
        )
    ids = torch.zeros((1, maximum), dtype=torch.long)
    mask = torch.zeros((1, maximum), dtype=torch.bool)
    values = list(encoded["input_ids"])[:maximum]
    ids[0, : len(values)] = torch.as_tensor(values, dtype=torch.long)
    mask[0, : len(values)] = True
    return ids, mask


def _build_batch(
    *,
    current: dict[str, np.ndarray],
    goal: dict[str, np.ndarray],
    instruction: str,
    history: list[str],
    tokenizer: Any,
    num_points: int,
    max_text_tokens: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, float]:
    rng = np.random.default_rng(seed)
    sampled_current = _sample_surface(current, count=num_points, rng=rng)
    sampled_goal = _sample_surface(goal, count=num_points, rng=rng)
    goal_min = goal["points"].min(axis=0)
    goal_max = goal["points"].max(axis=0)
    center = 0.5 * (goal_min + goal_max)
    scale = point_cloud_scale(goal["points"])
    prompt = (
        f"Design instruction: {instruction}\n"
        f"Previous operations: {', '.join(history) if history else 'none'}\n"
        "Predict the next sketch-extrude operation."
    )
    text_ids, text_mask = _tokenize_prompt(tokenizer, prompt, max_text_tokens)
    batch = {
        "current_points": torch.from_numpy(
            ((sampled_current["points"] - center[None, :]) / scale).astype(np.float32)
        ).unsqueeze(0),
        "current_normals": torch.from_numpy(sampled_current["normals"]).unsqueeze(0),
        "current_surface_type_ids": torch.from_numpy(
            sampled_current["surface_type_ids"]
        ).unsqueeze(0),
        "goal_points": torch.from_numpy(
            ((sampled_goal["points"] - center[None, :]) / scale).astype(np.float32)
        ).unsqueeze(0),
        "goal_normals": torch.from_numpy(sampled_goal["normals"]).unsqueeze(0),
        "goal_surface_type_ids": torch.from_numpy(
            sampled_goal["surface_type_ids"]
        ).unsqueeze(0),
        "point_mask": torch.ones((1, num_points), dtype=torch.bool),
        "text_ids": text_ids,
        "text_mask": text_mask,
    }
    return (
        {key: value.to(device) for key, value in batch.items()},
        sampled_current,
        sampled_goal,
        center.astype(np.float32),
        float(scale),
    )


def _load_model(
    *,
    config: dict[str, Any],
    checkpoint_payload: dict[str, Any],
    vocab: FusionPointDeltaVocabulary,
    device: torch.device,
) -> QwenSonataPointDeltaPolicy:
    model = QwenSonataPointDeltaPolicy(config["model"], vocab)
    state = checkpoint_payload.get("model", checkpoint_payload)
    model.load_state_dict(state, strict=True)
    dtype_name = str((config.get("inference") or {}).get("model_dtype", "bfloat16"))
    dtype = (
        torch.bfloat16
        if dtype_name.lower() in {"bf16", "bfloat16"}
        else torch.float16
        if dtype_name.lower() in {"fp16", "float16"}
        else torch.float32
    )
    if device.type == "cuda":
        model.to(device=device, dtype=dtype)
    else:
        model.to(device=device)
    model.eval()
    return model


def _candidate_settings(cfg: dict[str, Any], maximum: int) -> list[tuple[float, float]]:
    thresholds = [float(value) for value in cfg.get("thresholds", [0.35, 0.50, 0.65])]
    distance_factors = [float(value) for value in cfg.get("distance_factors", [1.0, 0.8, 1.2])]
    values = [(threshold, factor) for threshold in thresholds for factor in distance_factors]
    return values[: max(int(maximum), 1)]


def _resample_executed_step(
    *,
    freecad_cmd: str,
    step_path: Path,
    output_path: Path,
    work_dir: Path,
    num_points: int,
    seed: int,
    deflection: float,
    min_points_per_face: int,
    timeout: int,
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    payload_path = work_dir / "surface_payload.json"
    summary_path = work_dir / "surface_summary.json"
    launcher_path = work_dir / "sample_surface.py"
    payload_path.write_text(json.dumps({
        "jobs": [{
            "sample_id": step_path.stem,
            "step_path": step_path.as_posix(),
            "output_path": output_path.as_posix(),
            "seed": int(seed),
        }],
        "num_points": int(num_points),
        "deflection": float(deflection),
        "min_points_per_face": int(min_points_per_face),
        "overwrite": True,
        "summary_path": summary_path.as_posix(),
    }), encoding="utf-8")
    source_root = Path(__file__).resolve().parents[2]
    launcher_path.write_text(
        "import sys\n"
        f"sys.path.insert(0, {source_root.as_posix()!r})\n"
        "from cad_foundation.data.fusion_surface_worker import run_payload\n"
        f"raise SystemExit(run_payload({payload_path.as_posix()!r}))\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [freecad_cmd, launcher_path.as_posix()],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if completed.returncode != 0 or not output_path.exists():
        raise RuntimeError(
            "FreeCAD surface resampling failed: "
            f"returncode={completed.returncode}, stderr={completed.stderr[-2000:]}"
        )
    return output_path


@torch.no_grad()
def _generate_candidates(
    *,
    model: QwenSonataPointDeltaPolicy,
    batch: dict[str, torch.Tensor],
    sampled_current: dict[str, np.ndarray],
    sampled_goal: dict[str, np.ndarray],
    center: np.ndarray,
    scale: float,
    vocab: FusionPointDeltaVocabulary,
    config: dict[str, Any],
    maximum: int,
) -> list[dict[str, Any]]:
    inference_cfg = config.get("inference") or {}
    device = batch["current_points"].device
    dtype = model.qwen.get_input_embeddings().weight.dtype

    def precision_context():
        return (
            torch.autocast(device_type="cuda", dtype=dtype)
            if device.type == "cuda" and dtype in {torch.bfloat16, torch.float16}
            else nullcontext()
        )

    with precision_context():
        encoded = model.encode_planner(batch)
    operation_log_probability = torch.log_softmax(
        encoded["operation_logits"].float(),
        dim=-1,
    )[0]
    operation_count = min(
        int(inference_cfg.get("operation_top_k", 2)),
        operation_log_probability.shape[0],
    )
    operation_candidates = torch.topk(operation_log_probability, operation_count).indices
    settings = _candidate_settings(inference_cfg, maximum)
    output: list[dict[str, Any]] = []
    for operation_id_tensor in operation_candidates:
        operation_id = int(operation_id_tensor.item())
        operation = vocab.operations[operation_id]
        if operation.startswith("<UNKNOWN"):
            continue
        operation_target = torch.tensor(
            [operation_id],
            dtype=torch.long,
            device=operation_id_tensor.device,
        )
        with precision_context():
            operation_decoded = model.decode_from_planner(
                encoded,
                operation_targets=operation_target,
                teacher_forcing_probability=1.0,
                hard_conditioning=True,
            )
        extent_log_probability = torch.log_softmax(
            operation_decoded["extent_logits"].float(),
            dim=-1,
        )[0]
        extent_count = min(
            int(inference_cfg.get("extent_top_k", 1)),
            extent_log_probability.shape[0],
        )
        extent_candidates = torch.topk(extent_log_probability, extent_count).indices
        for extent_id_tensor in extent_candidates:
            extent_id = int(extent_id_tensor.item())
            extent_type = vocab.extent_types[extent_id]
            extent_target = torch.tensor(
                [extent_id],
                dtype=torch.long,
                device=extent_id_tensor.device,
            )
            with precision_context():
                decoded = model.decode_from_planner(
                    encoded,
                    operation_targets=operation_target,
                    extent_targets=extent_target,
                    teacher_forcing_probability=1.0,
                    hard_conditioning=True,
                )
            current_scores = torch.sigmoid(
                decoded["current_change_logits"][0].float()
            ).cpu().numpy()
            goal_scores = torch.sigmoid(
                decoded["goal_change_logits"][0].float()
            ).cpu().numpy()
            axis_hint = decoded["axis"][0].float().cpu().numpy()
            origin_hint = (
                decoded["origin"][0].float().cpu().numpy() * scale + center
            )
            distance_hint = float(decoded["distance"][0].float().cpu().item()) * scale
            taper_hint = float(decoded["taper"][0].float().cpu().item())
            log_probability = float(
                operation_log_probability[operation_id].item()
                + extent_log_probability[extent_id].item()
            )
            for threshold, distance_factor in settings:
                candidate_id = f"op{operation_id}_ext{extent_id}_t{threshold:.2f}_d{distance_factor:.2f}"
                try:
                    primitive = solve_predicted_extrusion(
                        sampled_current,
                        sampled_goal,
                        current_scores=current_scores,
                        goal_scores=goal_scores,
                        operation=operation,
                        threshold=threshold,
                        minimum_points=int(inference_cfg.get("minimum_region_points", 48)),
                        maximum_fraction=float(inference_cfg.get("maximum_region_fraction", 0.40)),
                        max_profile_vertices=int(inference_cfg.get("max_profile_vertices", 48)),
                        axis_hint=axis_hint,
                        origin_hint=origin_hint,
                        distance_hint=distance_hint * distance_factor,
                        hint_blend=float(inference_cfg.get("learned_hint_blend", 0.50)),
                    )
                    cad_action = primitive.cad_action(operation, extent_type)
                    taper = (cad_action.get("extent_one") or {}).get("taper_angle")
                    if isinstance(taper, dict):
                        taper["value"] = taper_hint
                    output.append({
                        "candidate_id": candidate_id,
                        "operation": operation,
                        "extent_type": extent_type,
                        "policy_log_probability": log_probability,
                        "primitive": primitive,
                        "cad_action": cad_action,
                        "error": None,
                    })
                except Exception as exc:
                    output.append({
                        "candidate_id": candidate_id,
                        "operation": operation,
                        "extent_type": extent_type,
                        "policy_log_probability": log_probability,
                        "error": f"{type(exc).__name__}:{exc}",
                    })
                if len(output) >= maximum:
                    return output
    return output


def _execute_candidates(
    *,
    candidates: list[dict[str, Any]],
    executor: FreeCADExecutor,
    context: ExecutionContext,
    score_weights: CandidateScoreWeights,
    execute: bool,
) -> tuple[list[dict[str, Any]], Any | None]:
    records: list[dict[str, Any]] = []
    results = []
    for candidate in candidates:
        record = {
            key: value
            for key, value in candidate.items()
            if key not in {"primitive"}
        }
        primitive = candidate.get("primitive")
        if primitive is not None:
            record["primitive"] = primitive.primitive
            record["solver_diagnostics"] = primitive.diagnostics
            record["profile_specs"] = primitive.profile_specs
        if candidate.get("error") or primitive is None or not execute:
            records.append(record)
            continue
        action_ir = CanonicalActionIR(
            action="extrude",
            dataset="fusion360",
            task="point_delta_rollout",
            enums={
                "operation": candidate["operation"],
                "extent_type": candidate["extent_type"],
            },
            policy_log_probability=float(candidate["policy_log_probability"]),
        )
        compiled = CompiledCADAction(
            action="extrude",
            cad_action=candidate["cad_action"],
            profile_specs=primitive.profile_specs,
            diagnostics={"source": "point_delta_policy", **primitive.diagnostics},
        )
        result = executor.execute(
            compiled,
            action_ir,
            context,
            candidate_id=str(candidate["candidate_id"]),
        )
        score_execution_result(result, action_ir, weights=score_weights)
        results.append(result)
        record["execution"] = result.to_json()
        records.append(record)
    ranked = rank_execution_results(results)
    return records, ranked[0] if ranked else None


def _score_weights(cfg: dict[str, Any]) -> CandidateScoreWeights:
    weights = (cfg.get("inference") or {}).get("score_weights") or {}
    return CandidateScoreWeights(
        policy=float(weights.get("policy", 0.10)),
        learned_value=0.0,
        execution=float(weights.get("execution", 1.0)),
        solid_validity=float(weights.get("solid_validity", 1.0)),
        goal_distance=float(weights.get("goal_distance", 4.0)),
        goal_fscore=float(weights.get("goal_fscore", 1.0)),
        constraints=float(weights.get("constraints", 0.5)),
        program_cost=float(weights.get("program_cost", 0.05)),
    )


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    checkpoint_path = args.checkpoint.resolve()
    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    vocab_value = checkpoint_payload.get("vocab_path") or config["paths"].get("vocab")
    if not vocab_value:
        raise ValueError("Checkpoint/config does not identify the point-delta vocabulary")
    vocab_path = resolve_path(vocab_value, config_path)
    vocab = FusionPointDeltaVocabulary.load(vocab_path)
    tokenizer = (
        None
        if str(config["model"]["backbone"].get("type", "qwen")).lower() == "tiny"
        else _load_qwen_tokenizer(config["model"]["backbone"])
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = _load_model(
        config=config,
        checkpoint_payload=checkpoint_payload,
        vocab=vocab,
        device=device,
    )
    del checkpoint_payload

    manifest = (
        args.manifest.resolve()
        if args.manifest is not None
        else resolve_path(config["data"]["val_manifest"], config_path)
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    inference_cfg = config.get("inference") or {}
    candidate_count = int(args.candidate_count or inference_cfg.get("candidate_count", 8))
    num_points = int(args.num_points or config["data"].get("num_points", 4096))
    max_text_tokens = int(config["data"].get("max_text_tokens", 160))
    executor = FreeCADExecutor(
        freecad_cmd=args.freecad_cmd,
        timeout=int(inference_cfg.get("freecad_timeout", 240)),
        tessellation_tolerance=float(inference_cfg.get("tessellation_tolerance", 0.2)),
        point_sample_count=int(inference_cfg.get("executor_point_sample_count", 4096)),
    )
    score_weights = _score_weights(config)
    results_path = output_dir / "rollout_results.jsonl"
    counters: Counter[str] = Counter()
    rows = []
    for row in iter_jsonl(manifest):
        rows.append(row)
        if args.max_samples > 0 and len(rows) >= args.max_samples:
            break

    with results_path.open("w", encoding="utf-8") as stream:
        for row_index, row in enumerate(rows):
            sample_id = str(row.get("sample_id") or row_index)
            sample_root = output_dir / sample_id
            current_step = Path(row["current"]["step_path"])
            current_surface_path = Path(row["current"]["surface_point_path"])
            goal_step = Path(row["goal"]["step_path"])
            goal_surface_path = Path(row["goal"]["surface_point_path"])
            goal_surface = load_surface_points(goal_surface_path)
            history: list[str] = []
            rollout_steps = []
            status = "max_steps"
            for rollout_step in range(max(int(args.max_rollout_steps), 1)):
                current_surface = load_surface_points(current_surface_path)
                batch, sampled_current, sampled_goal, center, scale = _build_batch(
                    current=current_surface,
                    goal=goal_surface,
                    instruction=str(
                        row.get("instruction") or "Reconstruct the target CAD model."
                    ),
                    history=history,
                    tokenizer=tokenizer,
                    num_points=num_points,
                    max_text_tokens=max_text_tokens,
                    seed=_stable_seed(f"{sample_id}:{rollout_step}", args.seed),
                    device=device,
                )
                candidates = _generate_candidates(
                    model=model,
                    batch=batch,
                    sampled_current=sampled_current,
                    sampled_goal=sampled_goal,
                    center=center,
                    scale=scale,
                    vocab=vocab,
                    config=config,
                    maximum=candidate_count,
                )
                context = ExecutionContext(
                    current_step=current_step,
                    goal_step=goal_step,
                    output_root=sample_root,
                    current_point_path=current_surface_path,
                    goal_point_path=goal_surface_path,
                    length_unit_scale=length_unit_scale_for_dataset("fusion360"),
                    step_index=rollout_step,
                )
                candidate_records, selected = _execute_candidates(
                    candidates=candidates,
                    executor=executor,
                    context=context,
                    score_weights=score_weights,
                    execute=bool(args.execute),
                )
                step_record: dict[str, Any] = {
                    "step_index": rollout_step,
                    "current_step": current_step.as_posix(),
                    "current_surface": current_surface_path.as_posix(),
                    "candidates": candidate_records,
                    "selected_candidate_id": (
                        selected.candidate_id if selected is not None else None
                    ),
                }
                rollout_steps.append(step_record)
                if not args.execute:
                    status = "generated_only"
                    break
                if selected is None or not selected.executed or selected.output_step is None:
                    status = "execution_failed"
                    break
                selected_record = next(
                    item for item in candidates
                    if item["candidate_id"] == selected.candidate_id
                )
                history.append(str(selected_record["operation"]))
                current_step = selected.output_step
                next_surface = (
                    sample_root
                    / f"step_{rollout_step:04d}"
                    / selected.candidate_id
                    / "surface_points.npz"
                )
                _resample_executed_step(
                    freecad_cmd=args.freecad_cmd,
                    step_path=current_step,
                    output_path=next_surface,
                    work_dir=next_surface.parent / "surface_work",
                    num_points=int(inference_cfg.get("rollout_surface_points", 16384)),
                    seed=_stable_seed(
                        f"{sample_id}:{rollout_step}:surface",
                        args.seed,
                    ),
                    deflection=float(inference_cfg.get("surface_deflection", 0.1)),
                    min_points_per_face=int(
                        inference_cfg.get("surface_min_points_per_face", 24)
                    ),
                    timeout=int(inference_cfg.get("freecad_timeout", 240)),
                )
                current_surface_path = next_surface
                chamfer = selected.metrics.get("point_chamfer_norm")
                if (
                    chamfer is not None
                    and math.isfinite(float(chamfer))
                    and float(chamfer)
                    <= float(inference_cfg.get("goal_chamfer_tolerance", 0.005))
                ):
                    status = "goal_reached"
                    break
            counters[status] += 1
            payload = {
                "schema": "cad_vla.fusion_point_delta_rollout.v1",
                "sample_id": sample_id,
                "design_id": row.get("design_id"),
                "status": status,
                "steps": rollout_steps,
                "final_step": current_step.as_posix(),
                "final_surface": current_surface_path.as_posix(),
            }
            stream.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()

    summary = {
        "schema": "cad_vla.fusion_point_delta_rollout_summary.v1",
        "manifest": manifest.as_posix(),
        "checkpoint": checkpoint_path.as_posix(),
        "rows": len(rows),
        "execute": bool(args.execute),
        "max_rollout_steps": int(args.max_rollout_steps),
        "candidate_count": candidate_count,
        "status": dict(counters),
        "results": results_path.as_posix(),
    }
    (output_dir / "rollout_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    random.seed(20260726)
    main()
