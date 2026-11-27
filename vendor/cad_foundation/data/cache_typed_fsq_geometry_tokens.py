from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from cad_foundation.data.inverse_dynamics_dataset import (
    Fusion360InverseDynamicsDataset,
    geometry_tokenizer_collate,
)
from cad_foundation.training.train_typed_fsq_geometry_tokenizer import (
    build_tokenizer,
    curve_type_ids,
    move_batch,
)
from cad_foundation.training.train_inverse_dynamics_head import load_config, load_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache fixed target FSQ tokens into augmented manifests.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def cache_name(transition_id: str) -> str:
    digest = hashlib.sha1(transition_id.encode("utf-8")).hexdigest()[:16]
    return f"{digest}.pt"


@torch.no_grad()
def process_manifest(
    *,
    manifest: Path,
    out_dir: Path,
    model: torch.nn.Module,
    curve_vocab: dict[str, dict[str, int]],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    overwrite: bool,
) -> Path:
    rows = load_jsonl(manifest)
    dataset = Fusion360InverseDynamicsDataset(
        manifest,
        Path.cwd(),
        load_latents=False,
        metadata_profile="none",
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=geometry_tokenizer_collate,
    )
    cache_root = out_dir / "tokens" / manifest.stem
    row_by_transition = {str(row["transition_id"]): row for row in rows}
    model.eval()
    for raw_batch in tqdm(loader, desc=f"cache_fsq:{manifest.stem}"):
        batch = move_batch(raw_batch, device)
        type_ids = curve_type_ids(batch["profile_curve_types"], curve_vocab, device)
        encoded = model.encode(
            theta=batch["theta"],
            theta_mask=batch["theta_mask"],
            sketch=batch["geometry"][..., : model.sketch_dim],
            sketch_mask=batch["geometry_mask"][..., : model.sketch_dim],
            bbox_local=batch["profile_bbox_local"],
            bbox_local_mask=batch["profile_bbox_local_mask"],
            curve_params_local=batch["profile_curve_params_local"],
            curve_param_local_mask=batch["profile_curve_param_local_mask"],
            curve_type_ids=type_ids,
            curve_valid_mask=batch["profile_curve_valid_mask"],
            quantize=True,
        )
        for item_index, transition_id in enumerate(raw_batch["transition_id"]):
            target = cache_root / cache_name(str(transition_id))
            if overwrite or not target.exists():
                atomic_torch_save(
                    {
                        "checkpoint_format_version": 6,
                        "transition_id": str(transition_id),
                        "token_indices": encoded["token_indices"][item_index].detach().cpu().long(),
                        "token_mask": encoded["token_mask"][item_index].detach().cpu().bool(),
                        "curve_type_ids": type_ids[item_index].detach().cpu().long(),
                        "codebook_size": int(model.codebook_size),
                        "levels": list(model.fsq.levels),
                    },
                    target,
                )
            row_by_transition[str(transition_id)]["typed_fsq_token_path"] = str(target.resolve())
    output_manifest = out_dir / "manifests" / f"{manifest.stem}_typed_fsq_v6.jsonl"
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_manifest.with_suffix(output_manifest.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            if not row.get("typed_fsq_token_path"):
                raise RuntimeError(f"Missing cached token path for {row.get('transition_id')}")
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, output_manifest)
    return output_manifest


def main() -> None:
    args = parse_args()
    config = load_config(args.config.resolve())
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    curve_vocab = checkpoint.get("curve_vocab")
    if not isinstance(curve_vocab, dict):
        raise ValueError("Tokenizer checkpoint is missing curve_vocab")
    model = build_tokenizer(config, curve_vocab)
    state = checkpoint.get("typed_fsq_geometry_tokenizer_state_dict", checkpoint.get("model"))
    if not isinstance(state, dict):
        raise ValueError("Tokenizer checkpoint is missing typed_fsq_geometry_tokenizer_state_dict")
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device)
    outputs = []
    for manifest in args.manifest:
        outputs.append(
            process_manifest(
                manifest=manifest.resolve(),
                out_dir=args.out_dir.resolve(),
                model=model,
                curve_vocab=curve_vocab,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                overwrite=args.overwrite,
            )
        )
    for output in outputs:
        print(f"saved_manifest={output}")


if __name__ == "__main__":
    main()
