from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cad_foundation.data.inverse_dynamics_dataset import (
    Fusion360InverseDynamicsDataset,
    geometry_tokenizer_collate,
)
from cad_foundation.data.cache_typed_fsq_geometry_tokens import process_manifest
from cad_foundation.models.typed_fsq_geometry import TypedFSQGeometryTokenizer


def write_manifest(path: Path) -> None:
    row = {
        "transition_id": "d:0:1",
        "design_id": "d",
        "state_t_sample_id": "s0",
        "state_next_sample_id": "s1",
        "goal_sample_id": "s1",
        "condition_text": "extrude",
        "action_type": "ExtrudeFeature",
        "operation": "NewBodyFeatureOperation",
        "extent_type": "OneSideFeatureExtentType",
        "r_t_path": "missing_t.pt",
        "r_next_path": "missing_next.pt",
        "r_goal_path": "missing_goal.pt",
        "theta": {},
        "theta_mask": {},
        "geometry": {},
        "geometry_mask": {},
        "profile_bbox_local": {},
        "profile_bbox_local_mask": {},
        "profile_curve_params_local": [],
        "profile_curve_param_local_mask": [],
        "profile_curve_types": [],
        "profile_curve_valid_mask": [],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_geometry_only_dataset_does_not_touch_missing_latents(tmp_path: Path) -> None:
    manifest = tmp_path / "geometry.jsonl"
    write_manifest(manifest)
    dataset = Fusion360InverseDynamicsDataset(
        manifest,
        tmp_path,
        load_latents=False,
        metadata_profile="none",
    )
    batch = next(
        iter(
            DataLoader(
                dataset,
                batch_size=1,
                collate_fn=geometry_tokenizer_collate,
            )
        )
    )
    assert batch["transition_id"] == ["d:0:1"]
    assert batch["profile_curve_params_local"].shape == (1, 32, 7)


def test_cache_pipeline_writes_fixed_target_tokens_and_augmented_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "geometry.jsonl"
    write_manifest(manifest)
    tokenizer = TypedFSQGeometryTokenizer(
        curve_slots=32,
        hidden_dim=16,
        type_vocab_size=6,
        dropout=0.0,
    )
    curve_vocab = {
        "type": {"<none>": 0, "<other>": 1, "Line3D": 2, "Circle3D": 3, "Arc3D": 4, "Ellipse3D": 5},
        "outer": {"<none>": 0},
    }
    output = process_manifest(
        manifest=manifest,
        out_dir=tmp_path / "cache",
        model=tokenizer,
        curve_vocab=curve_vocab,
        device=torch.device("cpu"),
        batch_size=1,
        num_workers=0,
        overwrite=True,
    )
    row = json.loads(output.read_text(encoding="utf-8").strip())
    payload = torch.load(row["typed_fsq_token_path"], map_location="cpu", weights_only=True)
    assert payload["token_indices"].shape == (68,)
    assert payload["token_mask"].shape == (68,)
