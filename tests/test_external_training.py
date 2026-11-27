"""Training integrity: native defaults, frozen phases, finite checks, resumable Adam."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from tools import train_external_baseline as training


@dataclass
class TinyConfig:
    width: int = 2
    point_encoder_variant: str = "legacy_transcad"


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = TinyConfig()
        self.autoencoder = nn.Linear(1, 1)
        self.point = nn.Linear(1, 1)
        self.phase = "train"

    def set_phase(self, phase):
        self.phase = phase
        for parameter in self.autoencoder.parameters():
            parameter.requires_grad_(phase == "autoencoder")
        for parameter in self.point.parameters():
            parameter.requires_grad_(phase == "point_regression")


@pytest.fixture
def synthetic_runtime(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.pt"
    rows = [{"x": torch.tensor([float(i + 1)]), "y": torch.tensor([float(i + 1) * 2])} for i in range(6)]
    torch.save({"train": rows, "val": rows[:2], "spec": {
        "validation_scope": "overlapping_train_domain_only"}}, dataset)
    models = []

    def build(*args, **kwargs):
        model = TinyModel()
        model.config = TinyConfig(**args[1])
        models.append(model)
        return model

    def collate(method, selected, device):
        return {key: torch.stack([row[key] for row in selected]).to(device) for key in ("x", "y")}

    def loss(method, model, batch):
        layer = model.autoencoder if model.phase == "autoencoder" else model.point
        # Exercise stochastic training AND validation: a mid-epoch checkpoint
        # must preserve the next training RNG sample despite extra validation.
        prediction = layer(batch["x"]) + .02 * torch.rand_like(batch["x"])
        return {"loss": (prediction - batch["y"]).square().mean()}

    monkeypatch.setattr(training, "validate_dataset", lambda x: x)
    monkeypatch.setattr(training, "build_model", build)
    monkeypatch.setattr(training, "prepare_rows", lambda method, rows, config: (rows, []))
    monkeypatch.setattr(training, "collate_method_rows", collate)
    monkeypatch.setattr(training, "batch_loss", loss)
    monkeypatch.setattr(training, "model_config", lambda model: asdict(model.config))
    return dataset, models


def arguments(dataset, run_dir, *extra, method="cddm"):
    return training.parse_args(["--dataset", str(dataset), "--method", method,
        "--run-dir", str(run_dir), "--batch-size", "2", "--point-batch-size", "2",
        "--epochs", "3", "--point-epochs", "3", "--lr", ".01", "--point-lr", ".01",
        "--seed", "24", *extra])


@pytest.mark.parametrize("method,epochs,batch_size,lr,warmup", [
    ("deepcad", 1000, 128, .001, 2000), ("transcad", 100, 72, .001, 2000),
    ("react", 100, 4, .0001, 0), ("cddm", 100, 16, .00004, 0)])
def test_paper_and_disclosed_adaptation_defaults(method, epochs, batch_size, lr, warmup, tmp_path):
    args = training.parse_args(["--dataset", "x.pt", "--method", method, "--run-dir", str(tmp_path / "r"), "--smoke"])
    assert (args.epochs, args.batch_size, args.lr, args.warmup_steps) == (epochs, batch_size, lr, warmup)
    assert args.model_config is None  # --smoke must not shrink native networks.
    assert args.ae_latent_checkpoint_policy == "final"


def test_adam_resume_matches_uninterrupted_training(synthetic_runtime, tmp_path):
    dataset, models = synthetic_runtime
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    training.train(arguments(dataset, full, "--max-steps", "5"))
    training.train(arguments(dataset, resumed, "--max-steps", "2"))
    training.train(arguments(dataset, resumed, "--max-steps", "5", "--resume"))
    first = torch.load(full / "last.pt", weights_only=False)
    second = torch.load(resumed / "last.pt", weights_only=False)
    assert first["global_step"] == second["global_step"] == 5
    for key in first["state_dict"]:
        torch.testing.assert_close(first["state_dict"][key], second["state_dict"][key], rtol=0, atol=0)
    assert "optimizer" in second
    assert "optimizer" not in torch.load(resumed / "best.pt", weights_only=False)
    assert second["training"]["batch_offset"] == 4


def test_deepcad_phases_use_frozen_final_autoencoder(synthetic_runtime, tmp_path):
    dataset, models = synthetic_runtime
    run_dir = tmp_path / "two_phases"
    result = training.train(arguments(dataset, run_dir, "--max-steps", "2", method="deepcad"))
    assert [phase["phase"] for phase in result["phases"]] == ["autoencoder", "point_regression"]
    autoencoder = torch.load(run_dir / "autoencoder_final.pt", weights_only=False)
    point = torch.load(run_dir / "point_regression_final.pt", weights_only=False)
    for key in autoencoder["state_dict"]:
        if key.startswith("autoencoder."):
            torch.testing.assert_close(autoencoder["state_dict"][key], point["state_dict"][key], rtol=0, atol=0)
    assert all(not parameter.requires_grad for parameter in models[-1].autoencoder.parameters())
    assert result["global_step"] == 4
    assert not result["full_training_completed"]


@pytest.mark.parametrize("policy", ["final", "best"])
def test_deepcad_latent_selection_is_explicit_when_final_differs_from_best(
        synthetic_runtime, tmp_path, monkeypatch, policy):
    dataset, _ = synthetic_runtime
    calls = iter(range(10))
    # Force validation to prefer epoch one while the AE continues training.
    monkeypatch.setattr(training, "_validate_loss", lambda *args, **kwargs: {"loss": 10. + next(calls)})
    run = tmp_path / policy
    training.train(arguments(dataset, run, "--epochs", "2", "--point-epochs", "1",
        "--batch-size", "6", "--point-batch-size", "6", "--warmup-steps", "0",
        "--ae-latent-checkpoint-policy", policy, method="deepcad"))
    best = torch.load(run / "autoencoder_best.pt", weights_only=False)
    final = torch.load(run / "autoencoder_final.pt", weights_only=False)
    point = torch.load(run / "last.pt", weights_only=False)
    assert not torch.equal(best["state_dict"]["autoencoder.weight"], final["state_dict"]["autoencoder.weight"])
    selected = final if policy == "final" else best
    for key in selected["state_dict"]:
        if key.startswith("autoencoder."):
            torch.testing.assert_close(selected["state_dict"][key], point["state_dict"][key], rtol=0, atol=0)
    assert point["ae_latent_checkpoint_policy"] == policy


def test_point_resume_keeps_ae_history_and_sample_order(synthetic_runtime, tmp_path):
    dataset, _ = synthetic_runtime
    automatic, point_only = tmp_path / "automatic", tmp_path / "point_only"
    for run in (automatic, point_only):
        training.train(arguments(dataset, run, "--max-steps", "2", method="deepcad"))
    original = torch.load(automatic / "last.pt", weights_only=False)
    for run, phase in ((automatic, "auto"), (point_only, "point_regression")):
        status = training.train(arguments(dataset, run, "--resume", "--max-steps", "5",
            "--phase", phase, method="deepcad"))
        assert [item["phase"] for item in status["phases"]] == ["autoencoder", "point_regression"]
        assert status["phase_budgets"]["autoencoder"] == original["phase_budgets"]["autoencoder"]
        assert status["phases"][0] == original["phase_history"][0]
        assert not status["full_training_completed"]
    first = torch.load(automatic / "last.pt", weights_only=False)
    second = torch.load(point_only / "last.pt", weights_only=False)
    for key in first["state_dict"]:
        torch.testing.assert_close(first["state_dict"][key], second["state_dict"][key], rtol=0, atol=0)


def completed_autoencoder(dataset, run):
    training.train(arguments(dataset, run, "--phase", "autoencoder", method="deepcad"))
    return run / "autoencoder_final.pt"


def test_independent_point_imports_only_completed_ae_and_keeps_true_lineage(
        synthetic_runtime, tmp_path):
    dataset, models = synthetic_runtime
    source = completed_autoencoder(dataset, tmp_path / "original")
    original = torch.load(source, weights_only=False)
    # These tensors and training states are deliberately incompatible with the
    # new point model. None of them belongs to the reusable CAD autoencoder.
    original["state_dict"]["point.weight"] = torch.full((7, 7), 123.)
    original["state_dict"]["old_point_only.weight"] = torch.ones(3)
    original["optimizer"] = {"must_not_be_resumed": True}
    original["rng_state"] = {"must_not_be_restored": True}
    torch.save(original, source)
    overrides = tmp_path / "official_point.json"
    overrides.write_text(json.dumps({"point_encoder_variant": "official_pc2cad"}))
    target = tmp_path / "new_point"
    status = training.train(arguments(dataset, target, "--phase", "point_regression",
        "--ae-checkpoint", str(source), "--model-config", str(overrides), method="deepcad"))
    last = torch.load(target / "last.pt", weights_only=False)
    assert status["full_training_completed"]
    assert status["global_step"] == 18
    assert last["training"]["phase_step"] == 9
    assert status["phases"][0] == original["phase_history"][0]
    assert status["phase_budgets"]["autoencoder"] == original["phase_budgets"]["autoencoder"]
    assert last["config"]["point_encoder_variant"] == "official_pc2cad"
    assert last["optimizer"]["state"]
    assert all(value["step"] == 9 for value in last["optimizer"]["state"].values())
    for key, value in original["state_dict"].items():
        if key.startswith("autoencoder."):
            torch.testing.assert_close(value, last["state_dict"][key], rtol=0, atol=0)
    assert all(not parameter.requires_grad for parameter in models[-1].autoencoder.parameters())
    lineage = last["autoencoder_lineage"]
    assert lineage == status["autoencoder_lineage"]
    record = json.loads((target / "config.json").read_text())
    assert record["autoencoder_lineage"] == lineage
    assert lineage["checkpoint_sha256"] == training.file_hash(source)
    assert lineage["original_config_sha256"] == training.file_hash(source.parent / "config.json")
    assert lineage["original_config"] == json.loads((source.parent / "config.json").read_text())
    assert lineage["original_source_sha256"] == lineage["original_config"]["source_sha256"]
    assert lineage["inherited_global_step"] == 9
    assert not any(lineage[key] for key in ("point_weights_imported", "optimizer_imported",
        "rng_state_imported", "autoencoder_retrained_in_this_run"))
    events = [json.loads(line) for line in (target / "metrics.jsonl").read_text().splitlines()]
    assert all(event["phase"] == "point_regression" for event in events)
    assert next(event for event in events if event["event"] == "train")["global_step"] == 10
    assert not (target / "autoencoder_final.pt").exists()


def test_independent_point_resume_preserves_import_lineage_and_fresh_adam_order(
        synthetic_runtime, tmp_path):
    dataset, _ = synthetic_runtime
    source = completed_autoencoder(dataset, tmp_path / "original")
    full, resumed = tmp_path / "full_import", tmp_path / "resumed_import"
    for run, limit in ((full, 5), (resumed, 2)):
        training.train(arguments(dataset, run, "--phase", "point_regression",
            "--ae-checkpoint", str(source), "--max-steps", str(limit), method="deepcad"))
    training.train(arguments(dataset, resumed, "--phase", "point_regression",
        "--max-steps", "5", "--resume", method="deepcad"))
    first, second = (torch.load(run / "last.pt", weights_only=False) for run in (full, resumed))
    assert first["global_step"] == second["global_step"] == 14
    assert first["autoencoder_lineage"] == second["autoencoder_lineage"]
    assert first["phase_history"] == second["phase_history"]
    for key in first["state_dict"]:
        torch.testing.assert_close(first["state_dict"][key], second["state_dict"][key], rtol=0, atol=0)


@pytest.mark.parametrize("change,error", [
    (lambda checkpoint: checkpoint.update(schema="unknown"), "checkpoint_schema"),
    (lambda checkpoint: checkpoint.update(method="transcad"), "checkpoint_schema"),
    (lambda checkpoint: checkpoint.update(phase="point_regression"), "checkpoint_schema"),
    (lambda checkpoint: checkpoint.update(checkpoint_kind="best"), "full_budget_final"),
    (lambda checkpoint: checkpoint["training"].update(smoke=True), "full_budget_final"),
    (lambda checkpoint: checkpoint["training"].update(selection_source="overlapping_train_domain_validation_loss"), "full_budget_final"),
    (lambda checkpoint: checkpoint.update(dataset_sha256="different"), "dataset_sha256"),
    (lambda checkpoint: checkpoint["config"].update(width=3), "configuration_mismatch"),
    (lambda checkpoint: checkpoint["phase_budgets"]["autoencoder"].update(actual_steps=8), "budget_history"),
    (lambda checkpoint: checkpoint["phase_budgets"]["autoencoder"].update(step_limit=9), "budget_history"),
    (lambda checkpoint: checkpoint["phase_history"][0].update(full_budget_completed=False), "budget_history"),
    (lambda checkpoint: checkpoint.update(global_step=10), "budget_history"),
    (lambda checkpoint: checkpoint["training"].update(epoch_complete=False), "budget_history"),
])
def test_independent_point_rejects_unverified_ae_sources(synthetic_runtime, tmp_path, change, error):
    dataset, _ = synthetic_runtime
    source = completed_autoencoder(dataset, tmp_path / "original")
    checkpoint = torch.load(source, weights_only=False)
    change(checkpoint)
    torch.save(checkpoint, source)
    target = tmp_path / "rejected"
    with pytest.raises(ValueError, match=error):
        training.train(arguments(dataset, target, "--phase", "point_regression",
            "--ae-checkpoint", str(source), method="deepcad"))
    assert not (target / "last.pt").exists()
    assert json.loads((target / "status.json").read_text())["status"] == "FAILED"


@pytest.mark.parametrize("change", [
    lambda config: config.update(dataset_sha256="different"),
    lambda config: config.update(model_config={"width": 99}),
    lambda config: config.update(source_sha256={}),
])
def test_independent_point_requires_original_training_config(synthetic_runtime, tmp_path, change):
    dataset, _ = synthetic_runtime
    source = completed_autoencoder(dataset, tmp_path / "original")
    config_path = source.parent / "config.json"
    config = json.loads(config_path.read_text()); change(config)
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="original_training_config_provenance"):
        training.train(arguments(dataset, tmp_path / "rejected", "--phase", "point_regression",
            "--ae-checkpoint", str(source), method="deepcad"))


def test_independent_point_strictly_requires_all_ae_tensors(synthetic_runtime, tmp_path):
    dataset, _ = synthetic_runtime
    source = completed_autoencoder(dataset, tmp_path / "original")
    checkpoint = torch.load(source, weights_only=False)
    del checkpoint["state_dict"]["autoencoder.weight"]
    torch.save(checkpoint, source)
    with pytest.raises(RuntimeError, match="Missing key"):
        training.train(arguments(dataset, tmp_path / "rejected", "--phase", "point_regression",
            "--ae-checkpoint", str(source), method="deepcad"))


def test_independent_point_smoke_is_never_formal_completion(synthetic_runtime, tmp_path):
    dataset, _ = synthetic_runtime
    source = completed_autoencoder(dataset, tmp_path / "original")
    status = training.train(arguments(dataset, tmp_path / "smoke_import", "--phase", "point_regression",
        "--ae-checkpoint", str(source), "--smoke", method="deepcad"))
    assert status["result_kind"] == "integrity_smoke_only"
    assert not status["full_training_completed"]
    assert status["autoencoder_lineage"]["inherited_global_step"] == 9


@pytest.mark.parametrize("extra", [
    ["--phase", "auto"], ["--phase", "point_regression", "--resume"],
    ["--phase", "point_regression", "--ae-latent-checkpoint-policy", "best"],
])
def test_ae_import_cli_is_new_final_point_initialization_only(tmp_path, extra):
    with pytest.raises(SystemExit):
        arguments(tmp_path / "dataset.pt", tmp_path / "run", "--ae-checkpoint", "original.pt",
            *extra, method="deepcad")


def test_final_checkpoint_records_declared_budget_and_best_is_diagnostic(synthetic_runtime, tmp_path):
    dataset, _ = synthetic_runtime
    run = tmp_path / "complete_declared_budget"
    status = training.train(arguments(dataset, run))
    last = torch.load(run / "last.pt", weights_only=False)
    final = torch.load(run / "train_final.pt", weights_only=False)
    best = torch.load(run / "best.pt", weights_only=False)
    assert status["full_training_completed"]
    assert last["training"]["selection_source"] == "fixed_declared_budget_final"
    assert final["training"]["selection_source"] == "fixed_declared_budget_final"
    assert best["training"]["selection_source"] == "overlapping_train_domain_validation_loss"
    assert last["phase_budgets"]["train"]["actual_steps"] == 9
    assert last["phase_history"] == status["phases"]
    assert status["formal_evaluation_checkpoint"] == str(run / "last.pt")


def test_nonfinite_loss_fails_without_optimizer_step(synthetic_runtime, tmp_path, monkeypatch):
    dataset, models = synthetic_runtime
    monkeypatch.setattr(training, "batch_loss", lambda *args: {"loss": torch.tensor(float("nan"), requires_grad=True)})
    run_dir = tmp_path / "nonfinite"
    with pytest.raises(FloatingPointError):
        training.train(arguments(dataset, run_dir, "--smoke"))
    status = json.loads((run_dir / "status.json").read_text())
    assert status["status"] == "FAILED"
    assert not (run_dir / "last.pt").exists()


def test_resume_dataset_provenance_and_smoke_label_are_enforced(synthetic_runtime, tmp_path):
    dataset, models = synthetic_runtime
    run_dir = tmp_path / "smoke"
    result = training.train(arguments(dataset, run_dir, "--smoke", "--max-steps", "1"))
    assert result["result_kind"] == "integrity_smoke_only"
    assert not result["full_training_completed"] and not result["heldout_generalization_claimed"]
    with pytest.raises(ValueError, match="smoke checkpoint"):
        training.train(arguments(dataset, run_dir, "--resume", "--max-steps", "2"))
    other = tmp_path / "changed.pt"
    other.write_bytes(dataset.read_bytes())
    with pytest.raises(ValueError, match="provenance mismatch"):
        training.train(arguments(other, run_dir, "--resume", "--smoke", "--max-steps", "2"))


def test_resume_rejects_silent_training_schedule_changes(synthetic_runtime, tmp_path):
    dataset, _ = synthetic_runtime
    run_dir = tmp_path / "schedule"
    training.train(arguments(dataset, run_dir, "--max-steps", "1"))
    with pytest.raises(ValueError, match="configuration_changed:seed"):
        training.train(arguments(dataset, run_dir, "--resume", "--max-steps", "2", "--seed", "25"))


def test_existing_run_requires_explicit_resume_and_gpu_lock_mapping(synthetic_runtime, tmp_path, monkeypatch):
    dataset, _ = synthetic_runtime
    existing = tmp_path / "existing"; existing.mkdir()
    with pytest.raises(FileExistsError):
        training.train(arguments(dataset, existing))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert training.physical_gpu_id("cuda:0") == "2"
    assert training.physical_gpu_id("cuda:1") == "3"
    assert training.physical_gpu_id("cpu") is None
    with training.exclusive_lock(tmp_path / "locked"):
        with pytest.raises(RuntimeError, match="already_locked"):
            with training.exclusive_lock(tmp_path / "locked"):
                pass
