"""Round-trip identity checks for observations sealed by a collection worker."""
import json
from argparse import Namespace

import pytest
import torch

from tools import build_dagger_cache as builder


def test_rebuild_reuses_exact_sealed_sampling_protocol(tmp_path, monkeypatch):
    protocol = {"schema": "minimal_cad.multiview_sampling.v1", "trajectory_id": "part",
                "view_id": 4, "position": 1, "round_id": 2, "stage": "rollout",
                "seed": 17, "raw_points": 16384}
    targets = {"operation": torch.tensor(2), "pointer": torch.tensor(1),
               "pointer_positive_mask": torch.tensor([False, True])}
    case = {"trajectory_id": "part", "source_sample_id": "sample", "view_id": 4,
            "position": 1, "sampling_protocol": protocol, "current_step": "executed.step",
            "gt": {"operation": 2, "pointer": 1, "pointer_positive_mask": [False, True]}}
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case))
    row = {"metadata": {"trajectory_id": "part", "source_sample_id": "sample"}}
    monkeypatch.setattr(builder, "prepared_row_path", lambda *args: tmp_path / "template.pt")
    monkeypatch.setattr(builder.torch, "load", lambda *args, **kwargs: {"observation": "template"})
    monkeypatch.setattr(builder, "pointercad_asset", lambda *args: ("rollout-sample", tmp_path / "brep"))
    observed = {}

    def rebuild(*args, **kwargs):
        observed.update(kwargs)
        return {"observation": True}, {"metadata": True}

    monkeypatch.setattr(builder, "rebuild_rollout_observation", rebuild)
    monkeypatch.setattr(builder, "remap_rollout_target", lambda *args: targets)
    builder._rebuild(Namespace(prepared_dir=tmp_path, spec={}), row, "train", 3, case_path)
    assert observed == {"rollout_sample_id": "rollout-sample", "sampling_protocol": protocol}


def test_rebuild_rejects_cross_view_protocol_before_loading_template(tmp_path):
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps({
        "trajectory_id": "part", "source_sample_id": "sample", "view_id": 4, "position": 1,
        "sampling_protocol": {"trajectory_id": "part", "view_id": 0, "position": 1},
    }))
    row = {"metadata": {"trajectory_id": "part", "source_sample_id": "sample"}}
    with pytest.raises(ValueError, match="sampling protocol identities"):
        builder._rebuild(Namespace(), row, "train", 0, case_path)
