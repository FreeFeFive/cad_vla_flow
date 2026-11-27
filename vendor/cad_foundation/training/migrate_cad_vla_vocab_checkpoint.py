"""Migrate a CAD-VLA checkpoint to an append-only or rebuilt vocabulary.

The migration is symbol based: learned rows are copied by token/role/group/type
name instead of assuming that the integer ids still mean the same thing.
Optimizer and scheduler state are intentionally removed because their tensor
rows cannot be remapped reliably after vocabulary growth.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch

from cad_foundation.vla.vocab import CADVLAVocabulary


def _validate_mapping(name: str, mapping: dict[str, int]) -> None:
    ids = sorted(mapping.values())
    if ids != list(range(len(mapping))):
        raise ValueError(f"{name} ids must be unique and contiguous, got {ids[:20]}")


def _fresh_rows(
    source: torch.Tensor,
    rows: int,
    *,
    seed: int,
) -> torch.Tensor:
    shape = (int(rows), *source.shape[1:])
    if not source.is_floating_point():
        return torch.zeros(shape, dtype=source.dtype, device=source.device)
    finite = source.detach().float()
    finite = finite[torch.isfinite(finite)]
    mean = float(finite.mean().item()) if finite.numel() else 0.0
    std = float(finite.std().item()) if finite.numel() > 1 else 0.02
    if not 0.0 < std < 10.0:
        std = 0.02
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    initialized = torch.randn(shape, generator=generator, dtype=torch.float32)
    initialized = initialized.mul_(std).add_(mean)
    return initialized.to(dtype=source.dtype, device=source.device)


def remap_named_rows(
    source: torch.Tensor,
    old_mapping: dict[str, int],
    new_mapping: dict[str, int],
    *,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if source.ndim < 1:
        raise ValueError("A vocabulary-indexed tensor must have at least one dimension")
    if source.shape[0] != len(old_mapping):
        raise ValueError(
            f"Tensor row count {source.shape[0]} does not match old vocabulary size "
            f"{len(old_mapping)}"
        )
    result = _fresh_rows(source, len(new_mapping), seed=seed)
    shared = sorted(set(old_mapping).intersection(new_mapping))
    for symbol in shared:
        result[new_mapping[symbol]].copy_(source[old_mapping[symbol]])
    return result, {
        "old_rows": len(old_mapping),
        "new_rows": len(new_mapping),
        "copied_rows": len(shared),
        "new_symbols": sorted(set(new_mapping).difference(old_mapping)),
        "removed_symbols": sorted(set(old_mapping).difference(new_mapping)),
    }


def _resize_code_rows(
    source: torch.Tensor,
    rows: int,
    *,
    seed: int,
) -> torch.Tensor:
    result = _fresh_rows(source, rows, seed=seed)
    copied = min(int(source.shape[0]), int(rows))
    result[:copied].copy_(source[:copied])
    return result


def _role_type_mask(vocab: CADVLAVocabulary) -> torch.Tensor:
    mask = torch.ones(
        len(vocab.pointer_role_to_id),
        len(vocab.entity_type_to_id),
        dtype=torch.bool,
    )
    for role, role_id in vocab.pointer_role_to_id.items():
        allowed = vocab.pointer_role_allowed_entity_types.get(role)
        if not allowed:
            continue
        mask[role_id].fill_(False)
        for entity_type in allowed:
            type_id = vocab.entity_type_to_id.get(entity_type)
            if type_id is not None:
                mask[role_id, type_id] = True
    return mask


def _group_code_mask(vocab: CADVLAVocabulary) -> torch.Tensor:
    mask = torch.zeros(
        len(vocab.geometry_group_to_id),
        vocab.max_geometry_codebook_size,
        dtype=torch.bool,
    )
    for group, group_id in vocab.geometry_group_to_id.items():
        mask[group_id, : vocab.geometry_specs[group].codebook_size] = True
    return mask


def _matching_keys(state: dict[str, torch.Tensor], suffixes: tuple[str, ...]) -> list[str]:
    return [key for key in state if key.endswith(suffixes)]


def migrate_state_dict(
    state: dict[str, torch.Tensor],
    old_vocab: CADVLAVocabulary,
    new_vocab: CADVLAVocabulary,
    *,
    seed: int = 20260803,
    tie_static_embeddings: bool = True,
) -> dict[str, Any]:
    for name, mapping in (
        ("old static vocabulary", old_vocab.static_to_id),
        ("new static vocabulary", new_vocab.static_to_id),
        ("old pointer roles", old_vocab.pointer_role_to_id),
        ("new pointer roles", new_vocab.pointer_role_to_id),
        ("old geometry groups", old_vocab.geometry_group_to_id),
        ("new geometry groups", new_vocab.geometry_group_to_id),
        ("old entity types", old_vocab.entity_type_to_id),
        ("new entity types", new_vocab.entity_type_to_id),
    ):
        _validate_mapping(name, mapping)

    plans = (
        (
            "static",
            ("static_embedding.weight", "static_head.weight"),
            old_vocab.static_to_id,
            new_vocab.static_to_id,
        ),
        (
            "pointer_role",
            ("pointer_role_embedding.weight",),
            old_vocab.pointer_role_to_id,
            new_vocab.pointer_role_to_id,
        ),
        (
            "geometry_group",
            (
                "geometry_group_embedding.weight",
                "geometry_head.group_scale.weight",
                "geometry_head.group_shift.weight",
            ),
            old_vocab.geometry_group_to_id,
            new_vocab.geometry_group_to_id,
        ),
        (
            "entity_type",
            ("entity_encoder.type_embed.weight",),
            old_vocab.entity_type_to_id,
            new_vocab.entity_type_to_id,
        ),
    )

    report: dict[str, Any] = {"tensors": {}, "categories": {}}
    category_seed = int(seed)
    for category, suffixes, old_mapping, new_mapping in plans:
        category_report: dict[str, Any] | None = None
        for key in _matching_keys(state, suffixes):
            migrated, row_report = remap_named_rows(
                state[key],
                old_mapping,
                new_mapping,
                seed=category_seed,
            )
            state[key] = migrated
            report["tensors"][key] = list(migrated.shape)
            category_report = row_report
            category_seed += 1
        if category_report is not None:
            report["categories"][category] = category_report

    old_codes = old_vocab.max_geometry_codebook_size
    new_codes = new_vocab.max_geometry_codebook_size
    if old_codes != new_codes:
        code_suffixes = (
            "geometry_code_embedding.weight",
            "geometry_head.weight",
            "geometry_head.bias",
            "geometry_head.output.weight",
            "geometry_head.output.bias",
        )
        for key in _matching_keys(state, code_suffixes):
            if state[key].shape[0] != old_codes:
                continue
            state[key] = _resize_code_rows(state[key], new_codes, seed=category_seed)
            report["tensors"][key] = list(state[key].shape)
            category_seed += 1
        report["geometry_code_rows"] = {"old": old_codes, "new": new_codes}

    role_mask = _role_type_mask(new_vocab)
    group_mask = _group_code_mask(new_vocab)
    for key in _matching_keys(state, ("role_type_mask",)):
        state[key] = role_mask.to(device=state[key].device)
        report["tensors"][key] = list(state[key].shape)
    for key in _matching_keys(state, ("group_code_mask",)):
        state[key] = group_mask.to(device=state[key].device)
        report["tensors"][key] = list(state[key].shape)

    if tie_static_embeddings:
        embeddings = _matching_keys(state, ("static_embedding.weight",))
        heads = _matching_keys(state, ("static_head.weight",))
        if len(embeddings) == 1 and len(heads) == 1:
            state[heads[0]] = state[embeddings[0]].clone()
            report["tied_static_weights"] = True
    return report


def _nested_model_config(payload: dict[str, Any]) -> dict[str, Any]:
    config = payload.get("config")
    if not isinstance(config, dict):
        return {}
    model = config.get("model")
    return model if isinstance(model, dict) else {}


def migrate_checkpoint(
    checkpoint_path: Path,
    old_vocab_path: Path | None,
    new_vocab_path: Path,
    output_path: Path,
    *,
    seed: int = 20260803,
    preserve_global_step: bool = False,
) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload.get("model")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing a model state dictionary")
    if old_vocab_path is None:
        stored_vocab = payload.get("vocab_path")
        if not stored_vocab:
            raise ValueError("--old-vocab is required when checkpoint.vocab_path is unavailable")
        old_vocab_path = Path(str(stored_vocab)).expanduser().resolve()
    old_vocab = CADVLAVocabulary.load(old_vocab_path)
    new_vocab = CADVLAVocabulary.load(new_vocab_path)
    model_cfg = _nested_model_config(payload)
    tie_static = bool(model_cfg.get("tie_static_embeddings", True))
    report = migrate_state_dict(
        state,
        old_vocab,
        new_vocab,
        seed=seed,
        tie_static_embeddings=tie_static,
    )

    old_step = int(payload.get("global_step", 0))
    payload["schema"] = "cad_vla.checkpoint.v2.vocab_migrated"
    payload["global_step"] = old_step if preserve_global_step else 0
    payload["optimizer"] = None
    payload["scheduler"] = None
    payload["rng"] = None
    payload["vocab_path"] = new_vocab_path.resolve().as_posix()
    config = payload.get("config")
    if isinstance(config, dict):
        paths = config.setdefault("paths", {})
        if isinstance(paths, dict):
            paths["vocab"] = new_vocab_path.resolve().as_posix()
    report.update({
        "source_checkpoint": checkpoint_path.resolve().as_posix(),
        "old_vocab": old_vocab_path.resolve().as_posix(),
        "new_vocab": new_vocab_path.resolve().as_posix(),
        "old_global_step": old_step,
        "new_global_step": int(payload["global_step"]),
        "optimizer_state_removed": True,
        "scheduler_state_removed": True,
    })
    payload["vocab_migration"] = report

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, output_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--old-vocab", type=Path)
    parser.add_argument("--new-vocab", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--preserve-global-step", action="store_true")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    report = migrate_checkpoint(
        checkpoint_path,
        args.old_vocab.expanduser().resolve() if args.old_vocab else None,
        args.new_vocab.expanduser().resolve(),
        args.output.expanduser().resolve(),
        seed=args.seed,
        preserve_global_step=args.preserve_global_step,
    )
    report_path = args.report.expanduser().resolve() if args.report else args.output.with_suffix(".migration.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": args.output.expanduser().resolve().as_posix(),
        "report": report_path.as_posix(),
        "categories": report.get("categories", {}),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
