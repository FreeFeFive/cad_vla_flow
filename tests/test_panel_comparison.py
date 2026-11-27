"""Refuse apparent improvements caused by changed inputs or training rules."""
import copy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tools.compare_sketch_panels import CAD_SOURCES, CORE_SOURCES, SAME_ARGUMENTS, validate_comparison


@pytest.fixture
def runs(tmp_path):
    asset = tmp_path / "immutable_asset"
    asset.write_bytes(b"same observation source")
    def row(split, i):
        return {"features": {"memory": torch.tensor([float(i)])},
                "targets": {"code": torch.tensor(i)},
                "metadata": {"sample_id": f"{split}_{i}", "current_step": str(asset),
                             "target_step": str(asset), "goal_point_path": str(asset)}}
    reference = {"config": {"model_config": {"width": 192},
                            "arguments": {key: None for key in SAME_ARGUMENTS},
                            "sources": {key: "same" for key in CORE_SOURCES}},
                 "launch": {"sources": {key: "same" for key in CAD_SOURCES}},
                 "cache": {"spec": {"profile_contract": {}, "distance_contract": {}, "capacity": {}},
                           "initialization": {"checkpoint_sha256": "C", "sonata_checkpoint_sha256": "S"},
                           "train": [row("train", i) for i in range(8)],
                           "val": [row("val", i) for i in range(4)]}}
    expanded = copy.deepcopy(reference)
    expanded["cache"]["train"].extend(row("train", i) for i in range(8, 32))
    return reference, expanded


def test_retained_inputs_and_matching_training_rules_allow_comparison(runs):
    assert len(validate_comparison(*runs)) == 12


@pytest.mark.parametrize("group", ["features", "targets"])
def test_changed_validation_observation_or_label_is_not_a_fixed_comparison(runs, group):
    reference, expanded = runs
    tensor = next(iter(expanded["cache"]["val"][0][group].values()))
    tensor.add_(1)
    with pytest.raises(ValueError, match="Retained val row 0"):
        validate_comparison(reference, expanded)


def test_changed_training_rule_is_not_attributed_only_to_larger_panel(runs):
    reference, expanded = runs
    expanded["config"]["arguments"]["seed"] = 42
    with pytest.raises(ValueError, match="Training rule changed: seed"):
        validate_comparison(reference, expanded)


def test_measured_trainer_refuses_existing_run_without_modifying_it(tmp_path):
    run = tmp_path / "existing"
    run.mkdir()
    sentinel = run / "status.json"
    sentinel.write_bytes(b"existing evidence")
    entry = Path(__file__).resolve().parents[1] / "tools" / "run_measured_train.py"
    result = subprocess.run([sys.executable, str(entry), "--run-dir", str(run)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "Refusing to measure or modify an existing run" in result.stderr
    assert sentinel.read_bytes() == b"existing evidence"
    assert list(run.iterdir()) == [sentinel]


def test_concurrent_run_creation_is_not_claimed_by_resource_wrapper(tmp_path, monkeypatch):
    import json
    import os
    from tools import run_measured_train

    run = tmp_path / "concurrent"
    monkeypatch.setattr(sys, "argv", ["run_measured_train.py", "--run-dir", str(run)])
    def concurrent_start(*args, **kwargs):
        run.mkdir()
        (run / "status.json").write_text(json.dumps({"pid": os.getpid() + 1}))
        raise FileExistsError("another run won the directory creation")
    monkeypatch.setattr(run_measured_train.runpy, "run_path", concurrent_start)
    with pytest.raises(FileExistsError, match="another run"):
        run_measured_train.main()
    assert sorted(path.name for path in run.iterdir()) == ["status.json"]
