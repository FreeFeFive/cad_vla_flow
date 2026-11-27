"""Export geometry state tokenizer latents R_t for each CAD state sample."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from cad_foundation.data.state_dataset import Fusion360PointStateDataset, state_collate
from cad_foundation.models.state_tokenizer import GeometryStateTokenizer
from cad_foundation.training.train_state_tokenizer import build_model, resolve_path


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(checkpoint_path: Path, config: dict[str, Any], device: torch.device) -> GeometryStateTokenizer:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = checkpoint.get("config", config).get("model", config.get("model", {}))
    model = build_model(model_cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


def make_loader(
    manifest_path: Path,
    workspace_root: Path,
    point_cloud_dir: Path,
    num_points: int,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    dataset = Fusion360PointStateDataset(
        manifest_path=manifest_path,
        workspace_root=workspace_root,
        point_cloud_dir=point_cloud_dir,
        num_points=num_points,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=state_collate,
    )


@torch.no_grad()
def export_split(
    model: GeometryStateTokenizer,
    loader: DataLoader,
    latent_dir: Path,
    split: str,
    device: torch.device,
    dtype: torch.dtype,
    skip_existing: bool,
) -> int:
    latent_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for batch in tqdm(loader, desc=f"export_{split}", dynamic_ncols=True):
        points = batch["points"].to(device, non_blocking=True)
        tokens = model.encode(points).detach().cpu().to(dtype=dtype)
        for index, sample_id in enumerate(batch["sample_id"]):
            out_path = latent_dir / f"{sample_id}.pt"
            if skip_existing and out_path.exists():
                count += 1
                continue
            tmp_path = latent_dir / f"{sample_id}.pt.tmp"
            try:
                torch.save(
                    {
                        "sample_id": sample_id,
                        "design_id": batch["design_id"][index],
                        "timeline": batch["timeline"][index],
                        "operation": batch["operation"][index],
                        "split": split,
                        "tokens": tokens[index],
                    },
                    tmp_path,
                )
                os.replace(tmp_path, out_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/state_tokenizer.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/state_tokenizer/latest.pt"))
    parser.add_argument("--latent-dir", type=Path, default=None)
    parser.add_argument("--splits", type=str, default="train,test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float16")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})

    checkpoint_path = resolve_path(args.checkpoint, config_path, must_exist=True)
    point_cloud_dir = resolve_path(paths_cfg["point_cloud_dir"], config_path, must_exist=True)
    workspace_root = resolve_path(paths_cfg.get("workspace_root", "."), config_path)
    latent_dir = (
        args.latent_dir
        if args.latent_dir is not None
        else resolve_path(paths_cfg.get("latent_dir", "data/state_latents"), config_path)
    )
    num_points = int(data_cfg.get("num_points", 2048))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    model = load_model(checkpoint_path, config, device)
    manifest_by_split = {
        "train": resolve_path(paths_cfg["manifest_train"], config_path, must_exist=True),
        "test": resolve_path(paths_cfg["manifest_test"], config_path, must_exist=True),
    }

    summary: dict[str, int] = {}
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        loader = make_loader(
            manifest_by_split[split],
            workspace_root,
            point_cloud_dir,
            num_points,
            args.batch_size,
            args.num_workers,
        )
        summary[split] = export_split(model, loader, latent_dir, split, device, dtype, args.skip_existing)

    print(json.dumps({"latent_dir": str(latent_dir), "dtype": args.dtype, "exported": summary}, indent=2))


if __name__ == "__main__":
    main()
