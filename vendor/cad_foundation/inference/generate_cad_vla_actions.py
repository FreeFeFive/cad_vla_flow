"""Generate complete one-step CAD-VLA action token streams from a checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from cad_foundation.training.train_cad_vla import load_config, move_to_device, resolve_path
from cad_foundation.vla.dataset import CADVLADataset, balanced_source_indices, cad_vla_collate
from cad_foundation.vla.generation import (
    finalize_generation_metrics,
    generate_action_sequences,
    generation_metric_sums,
    reference_sequences_from_batch,
)
from cad_foundation.vla.model import build_cad_vla_model
from cad_foundation.vla.vocab import CADVLAVocabulary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one-step CAD-VLA action sequences")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--summary",
        type=Path,
        help="Summary JSON path; defaults to <output>.summary.json.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Dataset source to include; repeat for multiple sources.",
    )
    parser.add_argument(
        "--samples-per-source",
        type=int,
        default=0,
        help="Select an equal deterministic sample count from every requested source.",
    )
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--strategy", choices=["greedy", "sample"], default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--disable-static-successors", action="store_true")
    parser.add_argument("--allow-pointer-repeats", action="store_true")
    parser.add_argument("--disable-structure-counts", action="store_true")
    parser.add_argument("--seed", type=int, default=20260715)
    return parser.parse_args()


def append_sums(total: dict[str, float], values: dict[str, float]) -> None:
    for key, value in values.items():
        total[key] = total.get(key, 0.0) + float(value)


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
    vocab_path = resolve_path(config["paths"]["vocab"], config_path)
    vocab = CADVLAVocabulary.load(vocab_path)
    manifest = args.manifest.resolve() if args.manifest else resolve_path(data_cfg["val_manifest"], config_path)
    roots = [resolve_path(path, config_path) for path in data_cfg.get("roots", [])]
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
        max_refinement_values=int(data_cfg.get("max_refinement_values", 240)),
        max_positive_sequences=int(data_cfg.get("max_positive_sequences", 4)),
        max_preference_candidates=int(data_cfg.get("max_preference_candidates", 8)),
        load_brep=bool(data_cfg.get("load_brep", True)),
        require_goal_points=bool(data_cfg.get("require_goal_points", True)),
        hf_tokenizer_path=(resolve_path(backbone_cfg["model_path"], config_path) if qwen_text else None),
        hf_tokenizer_local_files_only=bool(backbone_cfg.get("local_files_only", True)),
        hf_tokenizer_trust_remote_code=bool(backbone_cfg.get("trust_remote_code", False)),
        hf_tokenizer_use_fast=bool(text_cfg.get("use_fast", True)),
        text_apply_chat_template=bool(text_cfg.get("apply_chat_template", False)),
        text_system_prompt=str(text_cfg.get("system_prompt", "")),
        text_prompt_template=str(text_cfg.get("prompt_template", "{instruction}")),
    )
    dataset_view: Any = dataset
    if args.samples_per_source > 0 or args.source:
        requested_sources = [str(source).lower() for source in args.source] or sorted(dataset.source_indices)
        selected_indices = balanced_source_indices(
            dataset,
            sources=requested_sources,
            samples_per_source=max(int(args.samples_per_source), 0),
            seed=args.seed,
            shuffle=True,
        )
        dataset_view = Subset(dataset, selected_indices)
    loader = DataLoader(
        dataset_view,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=max(0, args.num_workers),
        pin_memory=str(args.device).startswith("cuda"),
        collate_fn=cad_vla_collate,
    )
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    model = build_cad_vla_model(config["model"], vocab)
    try:
        payload = torch.load(args.checkpoint.resolve(), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(args.checkpoint.resolve(), map_location="cpu")
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    precision = str((config.get("training") or {}).get("precision", "bf16")).lower()
    autocast_enabled = device.type == "cuda" and precision in {"bf16", "fp16"}
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    max_tokens = int(args.max_tokens or data_cfg.get("max_action_tokens", model.max_action_tokens))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metric_totals: dict[str, float] = {}
    source_metric_totals: dict[str, dict[str, float]] = {}
    written = 0
    target_samples = len(dataset_view)
    if args.max_samples > 0:
        target_samples = min(target_samples, args.max_samples)
    with args.output.open("w", encoding="utf-8") as handle:
        for raw_batch in tqdm(
            loader,
            total=math.ceil(target_samples / max(args.batch_size, 1)),
            desc="generate_cad_vla",
            dynamic_ncols=True,
        ):
            batch = move_to_device(raw_batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_enabled,
            ):
                generated = generate_action_sequences(
                    model,
                    batch,
                    vocab,
                    max_tokens=max_tokens,
                    strategy=args.strategy,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    use_static_successors=not args.disable_static_successors,
                    prevent_pointer_repeats=not args.allow_pointer_repeats,
                    enforce_structure_counts=not args.disable_structure_counts,
                )
            references = reference_sequences_from_batch(batch, vocab)
            if args.max_samples > 0:
                remaining = max(args.max_samples - written, 0)
                generated = generated[:remaining]
                references = references[:remaining]
            append_sums(metric_totals, generation_metric_sums(generated, references, vocab))
            for index, source in enumerate(raw_batch["dataset"][: len(generated)]):
                source = str(source).lower()
                source_totals = source_metric_totals.setdefault(source, {})
                append_sums(
                    source_totals,
                    generation_metric_sums([generated[index]], [references[index]], vocab),
                )
            for index, result in enumerate(generated):
                row: dict[str, Any] = {
                    "schema": "cad_vla.generation.v1",
                    "sample_id": raw_batch["sample_id"][index],
                    "dataset": raw_batch["dataset"][index],
                    "episode_id": raw_batch["episode_id"][index],
                    "prediction": result.to_json(),
                    "reference_tokens": [token.to_json() for token in references[index]],
                    "target_ir": raw_batch["target_ir"][index],
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                if args.max_samples > 0 and written >= args.max_samples:
                    break
            if args.max_samples > 0 and written >= args.max_samples:
                break
    summary = {
        "output": args.output.resolve().as_posix(),
        "checkpoint": args.checkpoint.resolve().as_posix(),
        "manifest": manifest.as_posix(),
        "samples": written,
        "source_samples": {
            source: int(values.get("generation_samples", 0.0))
            for source, values in source_metric_totals.items()
        },
        "per_source": {
            source: finalize_generation_metrics(values, f"generation/{source}", vocab)
            for source, values in source_metric_totals.items()
        },
        **finalize_generation_metrics(metric_totals, "generation", vocab),
    }
    summary_path = args.summary.resolve() if args.summary else args.output.resolve().with_suffix(
        ".summary.json"
    )
    summary["summary"] = summary_path.as_posix()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
