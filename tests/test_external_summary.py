"""Formal comparison requires real budget receipts and the identical full task."""
import copy
import json
from pathlib import Path

import pytest
import torch

from tools.summarize_external_four import (METHODS, NATIVE_CORE, DEEPCAD_AE_CONFIG,
    _official_ae_tensor_specs, file_hash, summarize, training_evidence, verify_autoencoder_lineage)
from external_baselines.failures import is_infrastructure_oom
from external_baselines.native_codec import RepresentationError


def write_json(path, value):
    Path(path).write_text(json.dumps(value) + "\n")


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def four_reports(tmp_path):
    dataset = tmp_path / "dataset.pt"
    torch.save({"schema": "external_baselines.compact_native_dataset.v1", "status": "COMPLETE",
        "train": [{}] * 8, "spec": {"validation_scope": "overlapping_train_domain_only"},
        "audit": {"full_requested": True, "candidate_rows": 1877,
                  "retained_train_rows": 8, "excluded_rows": 1869}}, dataset)
    trajectories = [{"trajectory_id": f"trajectory_{i:04d}", "length": 3 if i < 437 else 2} for i in range(720)]
    manifest = tmp_path / "trajectories.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in trajectories))
    reports = []
    for method in METHODS:
        run = tmp_path / method
        run.mkdir()
        phases = ["autoencoder", "point_regression"] if method == "deepcad" else ["train"]
        phase_status, phase_budgets, events, global_step = [], {}, [], 0
        for phase in phases:
            epochs = 1000 if phase == "autoencoder" else 100
            phase_status.append({"phase": phase, "step_limit": 0, "phase_steps": epochs,
                                 "expected_full_steps": epochs, "full_budget_completed": True})
            phase_budgets[phase] = {"epochs": epochs, "batch_size": 8, "training_rows": 8,
                "expected_full_steps": epochs, "actual_steps": epochs, "step_limit": 0,
                "full_budget_completed": True}
            for _ in range(epochs):
                global_step += 1
                events.append({"event": "train", "phase": phase, "global_step": global_step})
        (run / "metrics.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        write_json(run / "config.json", {"smoke": False, "train_rows": 8, "val_rows": 4,
            "scope": "seen_training_domain_diagnostic_no_heldout_claim", "dataset_sha256": file_hash(dataset),
            "arguments": {"max_steps": 0, "smoke": False, "batch_size": 8, "point_batch_size": 8,
                          "epochs": 1000 if method == "deepcad" else 100, "point_epochs": 100,
                          "ae_latent_checkpoint_policy": "final"}})
        write_json(run / "status.json", {"status": "COMPLETE", "full_training_completed": True,
            "smoke": False, "phases": phase_status, "phase_budgets": phase_budgets,
            "ae_latent_checkpoint_policy": "final", "global_step": global_step,
            "formal_evaluation_checkpoint": str(run / "last.pt")})
        checkpoint = run / "last.pt"
        torch.save({"schema": "external_baselines.checkpoint.v1", "method": method,
            "config": NATIVE_CORE[method], "phase": phases[-1], "global_step": global_step,
            "dataset_path": str(dataset), "dataset_sha256": file_hash(dataset),
            "phase_history": phase_status, "phase_budgets": phase_budgets,
            "ae_latent_checkpoint_policy": "final",
            "training": {"smoke": False, "selection_source": "fixed_declared_budget_final"},
            "state_dict": {"synthetic_unit_test_only": torch.zeros(1)}}, checkpoint)
        report = {"schema": "external_baselines.closed_loop.v1", "status": "COMPLETE_EVALUATION",
            "method": method, "checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint),
            "teacher_recovery_used": False, "gt_next_action_input_used": False,
            "geometry_repair_used": False, "training_compatibility_filter_changes_denominator": False,
            "frozen_ours_features_used": False, "input_points": 512, "input_channels": 6,
            "frame_policy": "canonical_full_goal_template_frame", "next_step_policy": "previous_valid_predicted_STEP_only",
            "goal_policy": "fixed_original_final_design_goal", "target_conditioned_language": True,
            "independently_trained_point_encoder": True,
            "canonical_catalog": {"trajectory_manifest": str(manifest), "trajectories_sha256": file_hash(manifest),
                                  "selection_sha256": "a" * 64},
            "config": {"sampling_views": 1, "sampling_round": 0, "sampling_stage": "shared",
                       "sampling_seed": 4, "raw_points": 4096},
            "plan": [{"trajectory_id": item["trajectory_id"], "view_id": 0,
                      "declared_steps": item["length"], "planned_steps": item["length"]} for item in trajectories],
            "trajectories": [{"trajectory_id": item["trajectory_id"], "view_id": 0,
                "execution_completed": False, "steps": [{"position": 0, "executed": False,
                "solid_valid": False, "error": "invalid_prediction", "task_goal_input_sha256": "goal_receipt",
                "sampling_receipt": {"seed": 4}}]} for item in trajectories],
            "aggregate": {"completed_trajectory_instances": 0}}
        path = run / "report.json"
        write_json(path, report)
        reports.append(path)
    return reports


def mutate_report(path, function):
    report = json.loads(path.read_text()); function(report); write_json(path, report)


def test_formal_same720_summary_does_not_claim_target_success(four_reports, tmp_path):
    result = summarize(four_reports, tmp_path / "result")
    assert result["formal_comparison_eligible"]
    assert not result["target_reconstruction_success_claimed"]
    assert not result["heldout_generalization_claimed"]
    assert result["strict_geometry_status"] == "not_assessed"
    assert result["strict_geometry_rate"] is None
    assert all(row["strict_geometry_rate"] is None for row in result["rows"])
    assert all(row["trajectory_denominator"] == 720 for row in result["rows"])
    assert all(row["planned_steps"] == 1877 for row in result["rows"])
    assert all(row["closed_loop_execution_rate"] == 0 for row in result["rows"])
    assert "不表示最终形状达到目标" in (tmp_path / "result/REPORT_ZH.md").read_text()
    assert "Strict：未评估" in (tmp_path / "result/REPORT_ZH.md").read_text()


@pytest.mark.parametrize("error", ["OutOfMemoryError:CUDA out of memory", "MemoryError:CPU allocation failed",
    "RuntimeError:CUDA error: out of memory", "ValueError:native_ext_000:OutOfMemoryError:allocation failed"])
def test_historical_oom_report_is_rejected_formally_and_remains_diagnostic(four_reports, tmp_path, error):
    mutate_report(four_reports[0], lambda row: row["trajectories"][0]["steps"][0].update(error=error))
    with pytest.raises(ValueError, match="infrastructure OOM"):
        summarize(four_reports, tmp_path / "formal")
    result = summarize(four_reports, tmp_path / "diagnostic", allow_diagnostic=True)
    assert not result["formal_comparison_eligible"]
    row = result["rows"][0]
    assert not row["formal_eligible"] and row["infrastructure_oom_failures"]
    assert row["trajectory_denominator"] == 720 and row["planned_steps"] == 1877


def test_nested_executor_oom_cannot_hide_behind_outer_geometry_error(four_reports, tmp_path):
    def modify(report):
        report["trajectories"][0]["steps"][0].update(error="ValueError:invalid predicted CAD execution",
            execution={"internal_steps": [{"error": "MemoryError:allocation failed"}]})
    mutate_report(four_reports[0], modify)
    with pytest.raises(ValueError, match="infrastructure OOM"):
        summarize(four_reports, tmp_path / "formal")


@pytest.mark.parametrize("error", [RepresentationError("native_parameter_capacity:286>280"),
    RepresentationError("CUDA out of memory is a literal prediction label"),
    ValueError("invalid geometry"), RuntimeError("effective parameter count 286 exceeds 280")])
def test_prediction_capacity_and_geometry_errors_are_not_memory_infrastructure(error):
    assert not is_infrastructure_oom(error)


@pytest.mark.parametrize("error", ["RepresentationError:native_parameter_capacity:286>280",
    "ValueError:invalid predicted geometry", "RuntimeError:effective parameter count 286 exceeds 280"])
def test_normal_prediction_failure_reports_are_still_formally_scored(four_reports, tmp_path, error):
    mutate_report(four_reports[0], lambda row: row["trajectories"][0]["steps"][0].update(error=error))
    result = summarize(four_reports, tmp_path / "formal")
    assert result["formal_comparison_eligible"]
    assert result["rows"][0]["infrastructure_oom_failures"] == []


def test_smoke_is_rejected_formally_and_explicitly_labeled_diagnostic(four_reports, tmp_path):
    status_path = four_reports[0].parent / "status.json"
    status = json.loads(status_path.read_text()); status["smoke"] = True; write_json(status_path, status)
    with pytest.raises(ValueError, match="smoke"):
        summarize(four_reports, tmp_path / "formal")
    result = summarize(four_reports, tmp_path / "diagnostic", allow_diagnostic=True)
    assert result["result_kind"] == "diagnostic_only" and not result["formal_comparison_eligible"]
    assert not result["rows"][0]["formal_eligible"]


@pytest.mark.parametrize("field", ["sampling_seed", "raw_points", "sampling_stage"])
def test_mismatched_sampling_is_never_a_comparable_table(four_reports, tmp_path, field):
    mutate_report(four_reports[1], lambda row: row["config"].update({field: "different"}))
    with pytest.raises(ValueError, match="incomparable.*sampling"):
        summarize(four_reports, tmp_path / "bad", allow_diagnostic=True)


def test_different_manifest_receipts_rejected(four_reports, tmp_path):
    mutate_report(four_reports[1], lambda row: row["canonical_catalog"].update({"trajectories_sha256": "b" * 64}))
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        summarize(four_reports, tmp_path / "bad")


def test_training_complete_flag_cannot_replace_actual_budget(four_reports, tmp_path):
    log = four_reports[2].parent / "metrics.jsonl"
    log.write_text("\n".join(log.read_text().splitlines()[:5]) + "\n")
    with pytest.raises(ValueError, match="训练步数不完整"):
        summarize(four_reports, tmp_path / "bad")


def test_validation_selected_best_is_diagnostic_even_after_full_budget(four_reports, tmp_path):
    run = four_reports[0].parent
    checkpoint = torch.load(run / "last.pt", weights_only=False)
    checkpoint["training"]["selection_source"] = "overlapping_train_domain_validation_loss"
    torch.save(checkpoint, run / "best.pt")
    mutate_report(four_reports[0], lambda row: row.update(
        checkpoint=str(run / "best.pt"), checkpoint_sha256=file_hash(run / "best.pt")))
    with pytest.raises(ValueError, match="last.pt"):
        summarize(four_reports, tmp_path / "formal")
    result = summarize(four_reports, tmp_path / "diagnostic", allow_diagnostic=True)
    assert not result["formal_comparison_eligible"]
    assert result["rows"][0]["training"]["checkpoint_filename"] == "best.pt"


def test_last_filename_cannot_hide_validation_selection(four_reports, tmp_path):
    path = four_reports[0].parent / "last.pt"
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["training"]["selection_source"] = "overlapping_train_domain_validation_loss"
    torch.save(checkpoint, path)
    mutate_report(four_reports[0], lambda row: row.update(checkpoint_sha256=file_hash(path)))
    with pytest.raises(ValueError, match="最终权重"):
        summarize(four_reports, tmp_path / "bad")


def test_deepcad_best_ae_latents_cannot_be_reported_under_final_protocol(four_reports, tmp_path):
    path = four_reports[0].parent / "last.pt"
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["ae_latent_checkpoint_policy"] = "best"
    torch.save(checkpoint, path)
    mutate_report(four_reports[0], lambda row: row.update(checkpoint_sha256=file_hash(path)))
    with pytest.raises(ValueError, match="最终AE"):
        summarize(four_reports, tmp_path / "bad")


def test_lost_ae_phase_history_cannot_be_replaced_by_completion_flag(four_reports, tmp_path):
    path = four_reports[0].parent / "last.pt"
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["phase_history"] = checkpoint["phase_history"][1:]
    torch.save(checkpoint, path)
    mutate_report(four_reports[0], lambda row: row.update(checkpoint_sha256=file_hash(path)))
    with pytest.raises(ValueError, match="检查点阶段历史不完整"):
        summarize(four_reports, tmp_path / "bad")


def test_smaller_native_core_cannot_be_reported_as_formal(four_reports, tmp_path):
    path = four_reports[3].parent / "last.pt"
    checkpoint = torch.load(path, weights_only=False); checkpoint["config"]["hidden_dim"] = 32; torch.save(checkpoint, path)
    mutate_report(four_reports[3], lambda row: row.update(checkpoint_sha256=file_hash(path)))
    with pytest.raises(ValueError, match="核心配置非论文规模"):
        summarize(four_reports, tmp_path / "bad")


def test_missing_method_and_truncated_plan_are_diagnostic_only(four_reports, tmp_path):
    with pytest.raises(ValueError, match="missing external methods"):
        summarize(four_reports[:3], tmp_path / "missing")
    mutate_report(four_reports[0], lambda row: row["plan"][0].update(planned_steps=1))
    with pytest.raises(ValueError, match="截短"):
        summarize(four_reports, tmp_path / "capped")


def test_goal_receipt_disagreement_cannot_hide_behind_matching_seed(four_reports, tmp_path):
    mutate_report(four_reports[1], lambda row: row["trajectories"][0]["steps"][0].update(task_goal_input_sha256="changed"))
    with pytest.raises(ValueError, match="inconsistent goal"):
        summarize(four_reports, tmp_path / "bad")


def test_success_count_requires_every_step_and_real_serialized_output(four_reports, tmp_path):
    mutate_report(four_reports[0], lambda row: row["trajectories"][0].update(execution_completed=True))
    with pytest.raises(ValueError, match="not derived from all required steps"):
        summarize(four_reports, tmp_path / "bad")


def test_successful_cad_without_hash_and_internal_audit_is_rejected(four_reports, tmp_path):
    def modify(row):
        trajectory = row["trajectories"][0]
        trajectory["steps"] = [{"position": index, "executed": True, "solid_valid": True, "error": None}
                               for index in range(3)]
        trajectory["execution_completed"] = True
        row["aggregate"]["completed_trajectory_instances"] = 1
    mutate_report(four_reports[0], modify)
    with pytest.raises(ValueError, match="serialized validity evidence"):
        summarize(four_reports, tmp_path / "bad")


def test_final_valid_step_remains_executed_when_surface_diagnostic_fails(four_reports, tmp_path):
    output = tmp_path / "synthetic_unit_test_output.step"
    output.write_text("synthetic test receipt only; no benchmark geometry\n")

    def modify(row):
        trajectory = row["trajectories"][0]
        trajectory["steps"] = [{"position": index, "executed": True, "solid_valid": True,
            "error": "surface_sampling_failed:diagnostic" if index == 2 else None,
            "output_step": str(output), "output_step_sha256": file_hash(output),
            "execution": {"internal_steps": [{"executed": True, "solid_valid": True,
                "metrics": {"serialized_solid_valid": True}}]}}
            for index in range(3)]
        trajectory["execution_completed"] = True
        row["aggregate"]["completed_trajectory_instances"] = 1

    mutate_report(four_reports[0], modify)
    result = summarize(four_reports, tmp_path / "valid_with_diagnostic")
    assert result["formal_comparison_eligible"]
    first = result["rows"][0]
    assert first["completed_trajectories"] == 1
    assert first["valid_executed_steps"] == 3
    assert first["closed_loop_execution_rate"] == pytest.approx(1 / 720)
    assert first["strict_geometry_rate"] is None


@pytest.fixture
def imported_ae_run(tmp_path):
    """Synthetic receipts only: real native tensor shapes, no benchmark scores."""
    source, run = tmp_path / "interrupted_legacy_point_run", tmp_path / "new_official_point_run"
    source.mkdir(); run.mkdir()
    dataset = tmp_path / "synthetic_unit_test_dataset.pt"
    torch.save({"schema": "external_baselines.compact_native_dataset.v1", "status": "COMPLETE",
        "train": [{}] * 1843, "spec": {"validation_scope": "overlapping_train_domain_only"},
        "audit": {"full_requested": True, "candidate_rows": 1877,
                  "retained_train_rows": 1843, "excluded_rows": 34}}, dataset)
    dataset_sha = file_hash(dataset)
    ae_budget = {"epochs": 1000, "batch_size": 128, "training_rows": 1843,
        "expected_full_steps": 15000, "actual_steps": 15000, "step_limit": 0, "full_budget_completed": True}
    ae_phase = {"phase": "autoencoder", "start_step": 0, "end_step": 15000,
        "phase_steps": 15000, "expected_full_steps": 15000, "full_budget_completed": True,
        "step_limit": 0, "epochs_requested": 1000, "batch_size": 128}
    source_model = dict(DEEPCAD_AE_CONFIG, task_vocab_size=31)
    source_config = {"schema": "external_baselines.training_config.v1", "method": "deepcad",
        "smoke": False, "train_rows": 1843, "val_rows": 4,
        "dataset_path": str(dataset), "dataset_sha256": dataset_sha, "model_config": source_model,
        "source_sha256": {"synthetic_original_launch_source.py": "a" * 64},
        "arguments": {"epochs": 1000, "batch_size": 128, "point_epochs": 100,
                      "point_batch_size": 16, "max_steps": 0, "smoke": False, "phase": "auto"}}
    write_json(source / "config.json", source_config)
    scalars = {dtype: torch.zeros(1, dtype=dtype) for _, dtype in _official_ae_tensor_specs().values()}
    # Expanded shared zeros avoid writing many megabytes for each tamper case.
    # Every key, shape and dtype is taken from the real official AE constructor.
    state = {key: scalars[dtype].expand(shape) for key, (shape, dtype) in _official_ae_tensor_specs().items()}
    source_checkpoint = {"schema": "external_baselines.checkpoint.v1", "method": "deepcad",
        "phase": "autoencoder", "checkpoint_kind": "phase_final", "config": source_model,
        "global_step": 15000, "dataset_path": str(dataset), "dataset_sha256": dataset_sha,
        "phase_history": [ae_phase], "phase_budgets": {"autoencoder": ae_budget},
        "state_dict": dict(state, **{"point_encoder.synthetic_legacy_weight": torch.zeros(1)}),
        "training": {"selection_source": "fixed_declared_budget_final", "smoke": False,
            "phase_step": 15000, "epoch": 1000, "batch_size": 128,
            "phase_limit": 0, "batch_offset": 0, "epoch_complete": True}}
    source_path = source / "autoencoder_final.pt"
    torch.save(source_checkpoint, source_path)
    source_events = [{"event": "train", "phase": "autoencoder", "global_step": step}
                     for step in range(1, 15001)]
    # The old run really proceeded into a different point architecture. These
    # events must be ignored rather than credited to either imported AE or new PC.
    source_events += [{"event": "train", "phase": "point_regression", "global_step": step}
                      for step in range(15001, 15006)]
    (source / "metrics.jsonl").write_text("".join(json.dumps(item) + "\n" for item in source_events))
    write_json(source / "status.json", {"status": "INTERRUPTED", "global_step": 15005})
    lineage = {"schema": "external_baselines.deepcad_autoencoder_import.v1",
        "initialization_mode": "frozen_autoencoder_only_new_point_optimizer",
        "checkpoint_path": str(source_path), "checkpoint_sha256": file_hash(source_path),
        "checkpoint_schema": "external_baselines.checkpoint.v1",
        "original_config_path": str(source / "config.json"),
        "original_config_sha256": file_hash(source / "config.json"), "original_config": source_config,
        "original_source_sha256": source_config["source_sha256"],
        "original_source_provenance": "hashes_recorded_by_original_training_config_not_revalidated_as_current_sources",
        "autoencoder_config": dict(DEEPCAD_AE_CONFIG), "imported_state_prefix": "autoencoder.",
        "inherited_global_step": 15000, "point_weights_imported": False,
        "optimizer_imported": False, "rng_state_imported": False,
        "autoencoder_retrained_in_this_run": False}
    point_budget = {"epochs": 100, "batch_size": 16, "training_rows": 1843,
        "expected_full_steps": 11600, "actual_steps": 11600, "step_limit": 0, "full_budget_completed": True}
    point_phase = {"phase": "point_regression", "start_step": 15000, "end_step": 26600,
        "phase_steps": 11600, "expected_full_steps": 11600, "full_budget_completed": True,
        "step_limit": 0, "epochs_requested": 100, "batch_size": 16}
    model_config = dict(source_model, point_encoder_variant="official_pc2cad")
    config = {"schema": "external_baselines.training_config.v1", "method": "deepcad",
        "smoke": False, "train_rows": 1843, "val_rows": 4, "scope": "synthetic_unit_test_only",
        "dataset_path": str(dataset), "dataset_sha256": dataset_sha, "model_config": model_config,
        "autoencoder_lineage": lineage,
        "arguments": {"epochs": 1000, "batch_size": 128, "point_epochs": 100,
            "point_batch_size": 16, "max_steps": 0, "smoke": False,
            "phase": "point_regression", "ae_checkpoint": str(source_path), "ae_latent_checkpoint_policy": "final"}}
    write_json(run / "config.json", config)
    checkpoint = {"schema": "external_baselines.checkpoint.v1", "method": "deepcad",
        "phase": "point_regression", "config": model_config, "global_step": 26600,
        "dataset_path": str(dataset), "dataset_sha256": dataset_sha,
        "ae_latent_checkpoint_policy": "final", "autoencoder_lineage": lineage,
        "phase_history": [ae_phase, point_phase],
        "phase_budgets": {"autoencoder": ae_budget, "point_regression": point_budget},
        "state_dict": dict(state, **{"point_encoder.synthetic_new_weight": torch.ones(1)}),
        "training": {"smoke": False, "selection_source": "fixed_declared_budget_final"}}
    torch.save(checkpoint, run / "last.pt")
    status = {"status": "COMPLETE", "full_training_completed": True, "smoke": False,
        "global_step": 26600, "autoencoder_lineage": lineage, "phases": checkpoint["phase_history"],
        "phase_budgets": checkpoint["phase_budgets"], "ae_latent_checkpoint_policy": "final",
        "formal_evaluation_checkpoint": str(run / "last.pt")}
    write_json(run / "status.json", status)
    (run / "metrics.jsonl").write_text("".join(json.dumps({"event": "train", "phase": "point_regression",
        "global_step": step}) + "\n" for step in range(15001, 26601)))
    return {"run": run, "source": source, "checkpoint": checkpoint, "config": config,
        "status": status, "report": {"method": "deepcad", "checkpoint": str(run / "last.pt"),
                                     "checkpoint_sha256": file_hash(run / "last.pt")}}


def refresh_imported_fixture(fixture):
    run = fixture["run"]
    write_json(run / "config.json", fixture["config"])
    write_json(run / "status.json", fixture["status"])
    torch.save(fixture["checkpoint"], run / "last.pt")
    fixture["report"]["checkpoint_sha256"] = file_hash(run / "last.pt")


def test_verified_full_ae_import_has_separate_real_ae_and_new_point_logs(imported_ae_run):
    f = imported_ae_run
    evidence = training_evidence(f["report"])
    assert evidence["formal_training_complete"], evidence["ineligibility_reasons"]
    assert evidence["checkpoint_global_step"] == 26600
    assert [(item["phase"], item["logged_unique_steps"]) for item in evidence["budgets"]] == [
        ("autoencoder", 15000), ("point_regression", 11600)]
    receipt = evidence["autoencoder_lineage_verification"]
    assert receipt["autoencoder_tensor_count"] == 123
    assert receipt["autoencoder_tensors_bitwise_identical"]
    assert evidence["budgets"][0]["log_source"] == str(f["source"] / "metrics.jsonl")
    assert evidence["budgets"][1]["log_source"] == str(f["run"] / "metrics.jsonl")


def test_lineage_helper_allows_partial_point_and_interrupted_old_point_status(imported_ae_run):
    f = imported_ae_run
    f["checkpoint"]["global_step"] = 15001
    f["checkpoint"]["phase_history"] = f["checkpoint"]["phase_history"][:1]
    for status in (None, {"status": "RUNNING"}, {"status": "INTERRUPTED"}):
        assert verify_autoencoder_lineage(f["checkpoint"], f["config"], status)["verified"]


@pytest.mark.parametrize("destination", ["config", "checkpoint", "status"])
def test_import_lineage_must_match_in_all_final_records(imported_ae_run, destination):
    f = imported_ae_run
    f[destination] = copy.deepcopy(f[destination])
    f[destination]["autoencoder_lineage"]["inherited_global_step"] = 14999
    with pytest.raises(ValueError, match="ae_lineage_.*mismatch"):
        verify_autoencoder_lineage(f["checkpoint"], f["config"], f["status"])


@pytest.mark.parametrize("field,value", [("phase", "auto"), ("ae_checkpoint", "/incorrect/autoencoder_final.pt"),
    ("ae_latent_checkpoint_policy", "best")])
def test_lineage_cannot_override_destination_import_arguments(imported_ae_run, field, value):
    f = imported_ae_run
    f["config"]["arguments"][field] = value
    with pytest.raises(ValueError, match="ae_lineage_"):
        verify_autoencoder_lineage(f["checkpoint"], f["config"])


def test_source_ae_file_and_original_config_hashes_are_checked(imported_ae_run):
    f = imported_ae_run
    path = f["source"] / "config.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="original_config_hash"):
        verify_autoencoder_lineage(f["checkpoint"], f["config"])


def test_source_checkpoint_file_cannot_be_replaced_without_receipt(imported_ae_run):
    f = imported_ae_run
    with (f["source"] / "autoencoder_final.pt").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="checkpoint_hash"):
        verify_autoencoder_lineage(f["checkpoint"], f["config"])


def test_original_launch_source_hashes_are_preserved_as_recorded(imported_ae_run):
    f = imported_ae_run
    for record in (f["config"], f["checkpoint"], f["status"]):
        record["autoencoder_lineage"]["original_source_sha256"] = {"fake.py": "b" * 64}
    with pytest.raises(ValueError, match="original_source_hashes"):
        verify_autoencoder_lineage(f["checkpoint"], f["config"])


@pytest.mark.parametrize("change", ["weight", "signed_zero", "shape", "missing_key"])
def test_new_point_checkpoint_must_retain_literal_official_ae_tensors(imported_ae_run, change):
    f = imported_ae_run
    state = f["checkpoint"]["state_dict"]
    key = next(iter(_official_ae_tensor_specs()))
    if change == "missing_key":
        del state[key]
    elif change == "shape":
        state[key] = torch.zeros(1)
    else:
        state[key] = state[key].clone()
        state[key].flatten()[0] = -0.0 if change == "signed_zero" else 1.0
    with pytest.raises(ValueError, match="autoencoder_tensor_"):
        verify_autoencoder_lineage(f["checkpoint"], f["config"])


def test_old_point_events_cannot_fill_missing_source_ae_budget(imported_ae_run):
    f = imported_ae_run
    log = f["source"] / "metrics.jsonl"
    lines = log.read_text().splitlines()
    log.write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(ValueError, match="source_autoencoder_log_budget"):
        verify_autoencoder_lineage(f["checkpoint"], f["config"])


def test_old_point_events_cannot_replace_new_point_training(imported_ae_run):
    f = imported_ae_run
    log = f["run"] / "metrics.jsonl"
    log.write_text("\n".join(log.read_text().splitlines()[:5]) + "\n")
    evidence = training_evidence(f["report"])
    assert not evidence["formal_training_complete"]
    assert any("point_regression训练步数不完整:5/11600" in reason for reason in evidence["ineligibility_reasons"])


def test_imported_point_global_step_must_be_contiguous_after_ae(imported_ae_run):
    f = imported_ae_run
    log = f["run"] / "metrics.jsonl"
    lines = log.read_text().splitlines()
    first = json.loads(lines[0]); first["global_step"] = 26601
    lines[0] = json.dumps(first)
    log.write_text("\n".join(lines) + "\n")
    evidence = training_evidence(f["report"])
    assert not evidence["formal_training_complete"]
    assert any("区间不连续" in reason for reason in evidence["ineligibility_reasons"])


def test_legacy_deepcad_point_variant_remains_diagnostic_only(four_reports, tmp_path):
    path = four_reports[0].parent / "last.pt"
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["config"]["point_encoder_variant"] = "legacy_multiscale"
    torch.save(checkpoint, path)
    mutate_report(four_reports[0], lambda row: row.update(checkpoint_sha256=file_hash(path)))
    with pytest.raises(ValueError, match="point_encoder_variant"):
        summarize(four_reports, tmp_path / "formal")
    result = summarize(four_reports, tmp_path / "diagnostic", allow_diagnostic=True)
    assert not result["rows"][0]["formal_eligible"]
    assert all(row["formal_eligible"] for row in result["rows"][1:])
