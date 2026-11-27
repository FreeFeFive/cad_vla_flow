import pytest
import torch

from tools import prepare_zero2cad_full
from tools.audit_zero2cad_full_tensorization import quarantine_record
from tools.prepare_zero2cad_full import round_robin_all


def test_round_robin_retains_all_transitions_without_design_prefix_bias():
    rows = [
        {"design_id": "a", "sample_id": "a0"},
        {"design_id": "a", "sample_id": "a1"},
        {"design_id": "a", "sample_id": "a2"},
        {"design_id": "b", "sample_id": "b0"},
        {"design_id": "c", "sample_id": "c0"},
        {"design_id": "c", "sample_id": "c1"},
    ]
    actual = round_robin_all(rows)
    assert [row["sample_id"] for row in actual] == ["a0", "b0", "c0", "a1", "c1", "a2"]
    assert {row["sample_id"] for row in actual} == {row["sample_id"] for row in rows}


def test_missing_frontend_preflight_builds_only_requested_missing_rows(monkeypatch):
    selected = {
        "train": [{"sample_id": value} for value in ("a", "b", "c")],
        "val": [{"sample_id": "v"}],
    }
    missing = {"train": [1, 2], "val": [0]}
    calls = []

    def fake_build(dataset, index, spec, model, device):
        sample_id = dataset[index]["sample_id"]
        calls.append((dataset is selected["train"], index))
        return {
            "features": {"memory": torch.ones(2, 3)},
            "targets": {"operation": torch.tensor(2)},
            "metadata": {"sample_id": sample_id + "::one_edit", "source_sample_id": sample_id},
        }

    monkeypatch.setattr(prepare_zero2cad_full, "_build_row", fake_build)
    report = prepare_zero2cad_full._preflight_missing_rows(
        selected, missing, selected, {}, object(), torch.device("cpu"), None, 2
    )

    assert report["status"] == "PASS"
    assert report["evaluated_rows"] == 2
    assert [sample["sample_id"] for sample in report["samples"]] == ["b", "c"]
    assert calls == [(True, 1), (True, 2)]


def test_missing_frontend_preflight_rejects_identity_changes(monkeypatch):
    selected = {"train": [{"sample_id": "expected"}], "val": []}

    def fake_build(*args, **kwargs):
        return {
            "features": {"memory": torch.ones(2, 3)},
            "targets": {"operation": torch.tensor(2)},
            "metadata": {"source_sample_id": "wrong"},
        }

    monkeypatch.setattr(prepare_zero2cad_full, "_build_row", fake_build)
    with pytest.raises(ValueError, match="identity changed"):
        prepare_zero2cad_full._preflight_missing_rows(
            selected, {"train": [0], "val": []}, selected, {}, object(),
            torch.device("cpu"), None, 1,
        )


def test_zero2cad_tensorization_quarantine_preserves_source_row():
    source = {"sample_id": "sample", "design_id": "design", "payload": {"x": 1}}

    result = quarantine_record(11, source, ValueError("invalid support"))

    assert result["index"] == 11
    assert result["sample_id"] == "sample"
    assert result["error_type"] == "ValueError"
    assert result["source_row"] == source
