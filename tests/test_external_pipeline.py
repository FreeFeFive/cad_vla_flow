"""The driver must resume real budgets and preserve every earlier artifact."""
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import sys

import pytest
import torch

from tools import run_external_four_pipeline as pipeline


def write_json(path, value):
    Path(path).write_text(json.dumps(value) + "\n")


@pytest.fixture
def formal_run(tmp_path):
    dataset = tmp_path / "dataset.pt"
    torch.save({"schema": "external_baselines.compact_native_dataset.v1", "status": "COMPLETE",
        "train": [{}] * 8, "spec": {"validation_scope": "overlapping_train_domain_only"},
        "audit": {"full_requested": True, "candidate_rows": 1877, "retained_train_rows": 8,
                  "excluded_rows": 1869}}, dataset)
    receipt = dict(path=str(dataset), sha256=pipeline.file_hash(dataset))
    inputs = dict(datasets=dict(dataset=receipt, feedback=receipt),
                  canonical_catalog=dict(trajectories_sha256="a" * 64, selection_sha256="b" * 64))

    def make(method="deepcad"):
        run = tmp_path / f"{method}_train_full_v1"
        run.mkdir()
        args = dict(pipeline.RECIPES[method], max_steps=0, smoke=False, seed=20261018,
                    model_config=None, ae_checkpoint=None, ae_latent_checkpoint_policy="final")
        model_config = pipeline.default_model_config(method)
        if method == "cddm":
            model_config["boolean_priors"] = {"9": [.5, .5], "10": [.5, .5]}
        phases = ["autoencoder", "point_regression"] if method == "deepcad" else ["train"]
        history, budgets, events, global_step = [], {}, [], 0
        for phase in phases:
            point = phase == "point_regression"
            batch = args["point_batch_size" if point else "batch_size"]
            epochs = args["point_epochs" if point else "epochs"]
            required = math.ceil(8 / batch) * epochs
            history.append(dict(phase=phase, phase_steps=required, expected_full_steps=required,
                                full_budget_completed=True, step_limit=0))
            budgets[phase] = dict(epochs=epochs, batch_size=batch, training_rows=8,
                expected_full_steps=required, actual_steps=required, step_limit=0, full_budget_completed=True)
            for _ in range(required):
                global_step += 1
                events.append(dict(event="train", phase=phase, global_step=global_step))
        checkpoint = dict(schema="external_baselines.checkpoint.v1", method=method, config=model_config,
            phase=phases[-1], global_step=global_step, dataset_path=str(dataset), dataset_sha256=receipt["sha256"],
            phase_history=history, phase_budgets=budgets, ae_latent_checkpoint_policy="final",
            training=dict(smoke=False, selection_source="fixed_declared_budget_final"),
            optimizer=dict(state={}, param_groups=[{}]), rng_state=dict(torch=torch.zeros(2)),
            state_dict=dict(synthetic_test=torch.zeros(1)))
        torch.save(checkpoint, run / "last.pt")
        write_json(run / "config.json", dict(method=method, arguments=args, smoke=False,
            train_rows=8, val_rows=4, dataset_path=str(dataset), dataset_sha256=receipt["sha256"],
            model_config=model_config, scope="unit_test_only"))
        write_json(run / "status.json", dict(status="COMPLETE", full_training_completed=True,
            formal_evaluation_checkpoint=str(run / "last.pt"), smoke=False,
            phases=history, phase_budgets=budgets, ae_latent_checkpoint_policy="final"))
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
        return run, checkpoint
    return tmp_path, inputs, make


def args(root, *extra):
    return pipeline.parse_args(["--run-root", str(root), "--device", "cpu", *extra])


def test_exact_formal_recipes_order_and_no_budget_caps(tmp_path):
    arguments = args(tmp_path, "--methods", "react,cddm", "deepcad", "transcad")
    assert arguments.methods == list(pipeline.METHODS)
    for method in pipeline.METHODS:
        command = pipeline.train_command(arguments, method, tmp_path / "train")
        assert "--smoke" not in command and "--max-steps" not in command and "--model-config" not in command
        for key, value in pipeline.RECIPES[method].items():
            assert command[command.index("--" + key.replace("_", "-")) + 1] == str(value)
        assert command[command.index("--ae-latent-checkpoint-policy") + 1] == "final"
        if method == "react":
            assert command[command.index("--feedback-dataset") + 1].endswith("react_feedback_full1843_v1/dataset.pt")
    full = pipeline.evaluation_command(arguments, tmp_path / "last.pt", tmp_path / "eval")
    assert full[full.index("--max-trajectories") + 1] == "0"
    assert full[full.index("--raw-points") + 1] == "16384"
    assert full[full.index("--sampling-views") + 1] == "1"


@pytest.mark.parametrize("method", pipeline.METHODS)
def test_completed_budget_is_verified_then_skipped(formal_run, method, monkeypatch):
    root, inputs, make = formal_run
    run, _ = make(method)
    driver = pipeline.Pipeline(args(root), inputs)
    monkeypatch.setattr(driver, "run_process", lambda *a, **kw: pytest.fail("completed trainer relaunched"))
    checkpoint, evidence = driver.train(method)
    assert checkpoint == run / "last.pt"
    assert evidence["formal_training_complete"]


def test_complete_flag_cannot_hide_missing_steps(formal_run):
    _, inputs, make = formal_run
    run, _ = make("cddm")
    (run / "metrics.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="training_not_full_budget"):
        pipeline.verify_training(run, "cddm", inputs)


def test_imported_AE_requires_verified_provenance_before_point_resume(formal_run, monkeypatch):
    _, inputs, make = formal_run
    run, checkpoint = make()
    source = run.parent / "original_ae_final.pt"
    config = pipeline.read_json(run / "config.json")
    config["arguments"].update(ae_checkpoint=str(source), phase="point_regression")
    config["autoencoder_lineage"] = checkpoint["autoencoder_lineage"] = {"checkpoint_path": str(source)}
    write_json(run / "config.json", config)
    torch.save(checkpoint, run / "last.pt")
    calls = []
    def reject(saved, recorded):
        calls.append((saved["autoencoder_lineage"], recorded["autoencoder_lineage"]))
        raise ValueError("unverified_original_autoencoder")
    monkeypatch.setattr(pipeline, "verify_autoencoder_lineage", reject)
    with pytest.raises(ValueError, match="unverified_original_autoencoder"):
        pipeline.validate_training_origin(run, "deepcad", inputs, resume=True)
    assert len(calls) == 1
    monkeypatch.setattr(pipeline, "verify_autoencoder_lineage", lambda *a: {"checkpoint_path": str(source)})
    assert pipeline.validate_training_origin(run, "deepcad", inputs, resume=True)["phase"] == "point_regression"
    monkeypatch.setattr(pipeline, "verify_autoencoder_lineage", lambda *a: {"checkpoint_path": str(source) + ".other"})
    with pytest.raises(ValueError, match="AE_import_path_mismatch"):
        pipeline.validate_training_origin(run, "deepcad", inputs)


@pytest.mark.parametrize("mutation,error", [
    (lambda p: p.update(phase="autoencoder"), "training_not_full_budget"),
    (lambda p: p["training"].update(smoke=True), "checkpoint_provenance"),
    (lambda p: p.update(dataset_sha256="wrong"), "checkpoint_provenance"),
    (lambda p: p.update(ae_latent_checkpoint_policy="best"), "latent_policy"),
    (lambda p: p["config"].update(width=32), "nondefault_native_model"),
    (lambda p: p["phase_budgets"]["autoencoder"].update(actual_steps=1), "incomplete_AE"),
])
def test_checkpoint_phase_smoke_provenance_and_size_failures(formal_run, mutation, error):
    _, inputs, make = formal_run
    run, checkpoint = make()
    mutation(checkpoint)
    torch.save(checkpoint, run / "last.pt")
    with pytest.raises(ValueError, match=error):
        pipeline.verify_training(run, "deepcad", inputs)


def test_partial_training_uses_resume_but_original_capped_config_is_rejected(formal_run, monkeypatch):
    root, inputs, make = formal_run
    run, _ = make("cddm")
    write_json(run / "status.json", {"status": "INTERRUPTED"})
    driver = pipeline.Pipeline(args(root), inputs)
    captured = []
    monkeypatch.setattr(driver, "run_process", lambda *a, **kw: captured.append(a[2]))
    monkeypatch.setattr(pipeline, "verify_training", lambda *a: (_ for _ in ()).throw(ValueError("partial")))
    with pytest.raises(ValueError, match="partial"):
        driver.train("cddm")
    assert len(captured) == 1 and captured[0][-1] == "--resume"
    config = pipeline.read_json(run / "config.json")
    config["arguments"]["max_steps"] = 10
    write_json(run / "config.json", config)
    with pytest.raises(ValueError, match="capped_run"):
        driver.train("cddm")
    assert len(captured) == 1


def test_unresumable_checkpoint_fails_without_launch(formal_run, monkeypatch):
    root, inputs, make = formal_run
    run, checkpoint = make("cddm")
    checkpoint.pop("optimizer")
    torch.save(checkpoint, run / "last.pt")
    write_json(run / "status.json", {"status": "FAILED"})
    driver = pipeline.Pipeline(args(root), inputs)
    monkeypatch.setattr(driver, "run_process", lambda *a, **kw: pytest.fail("bad checkpoint resumed"))
    with pytest.raises(ValueError, match="without_Adam_and_RNG"):
        driver.train("cddm")


def test_live_external_trainer_reports_busy_without_duplicate(formal_run, monkeypatch):
    root, inputs, make = formal_run
    run, _ = make()
    driver = pipeline.Pipeline(args(root, "--methods", "deepcad"), inputs)
    monkeypatch.setattr(driver, "run_process", lambda *a, **kw: pytest.fail("duplicate trainer launched"))
    with (run / ".run.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(pipeline.PipelineBusy, match="training_busy"):
            driver.run()
    assert pipeline.read_json(driver.path)["status"] == "BUSY"


def test_wait_running_tracks_existing_progress_then_skips_verified_training(formal_run, monkeypatch):
    root, inputs, make = formal_run
    run, _ = make()
    driver = pipeline.Pipeline(args(root, "--wait-running", "--heartbeat-seconds", "90"), inputs)
    checks = iter([False, False, True])
    sleeps = []
    def check(_):
        if not next(checks):
            raise pipeline.PipelineBusy("existing trainer")
    def sleep(seconds):
        snapshot = pipeline.read_json(driver.path)
        assert snapshot["status"] == "WAITING_EXISTING_TRAINER"
        active = snapshot["active"]
        assert active["progress"]["status"]["status"] == "COMPLETE"
        assert active["progress"]["latest_metric"]["global_step"] > 0
        sleeps.append(seconds)
    monkeypatch.setattr(pipeline, "check_training_idle", check)
    monkeypatch.setattr(pipeline.time, "sleep", sleep)
    monkeypatch.setattr(driver, "run_process", lambda *a, **kw: pytest.fail("duplicate trainer started"))
    checkpoint, evidence = driver.train("deepcad")
    assert checkpoint == run / "last.pt" and evidence["formal_training_complete"]
    assert sleeps == [15., 15.]
    assert driver.state["active"] is None
    assert driver.state["stages"][-1]["status"] == "TRAINER_LOCK_RELEASED"


def smoke_report(root, inputs, checkpoint, *, error="RepresentationError:empty_action"):
    output = root / "cddm_closedloop_full_smoke1_v1"
    output.mkdir()
    report = dict(status="COMPLETE_EVALUATION", method="cddm", checkpoint=str(checkpoint),
        checkpoint_sha256=pipeline.file_hash(checkpoint), checkpoint_was_smoke=False,
        dataset_sha256=inputs["datasets"]["dataset"]["sha256"], canonical_catalog=inputs["canonical_catalog"],
        config=dict(pipeline.SAMPLING, prepare_only=False, max_trajectories=1),
        plan=[dict(trajectory_id="train_00000", view_id=0, declared_steps=3, planned_steps=3)],
        trajectories=[dict(trajectory_id="train_00000", view_id=0, execution_completed=False,
            steps=[dict(position=0, inference_completed=False, sampling_receipt={"seed": 20261016},
                        task_goal_input_sha256="receipt", error=error)])])
    write_json(output / "report.json", report)
    return output, report


def test_real_smoke_accepts_invalid_prediction_but_rejects_inference_failure(formal_run):
    root, inputs, make = formal_run
    run, _ = make("cddm")
    output, report = smoke_report(root, inputs, run / "last.pt")
    evidence = pipeline.verify_evaluation(output, "cddm", run / "last.pt", inputs, smoke=True)
    assert evidence["real_smoke_completed"] and not evidence["execution_success"]
    report["trajectories"][0]["steps"][0]["error"] = "OutOfMemoryError:CUDA out of memory"
    write_json(output / "report.json", report)
    with pytest.raises(ValueError, match="smoke_inference_failed"):
        pipeline.verify_evaluation(output, "cddm", run / "last.pt", inputs, smoke=True)


def test_full_evaluation_cannot_pass_with_smoke_denominator(formal_run):
    root, inputs, make = formal_run
    run, _ = make("cddm")
    output, report = smoke_report(root, inputs, run / "last.pt")
    report["config"]["max_trajectories"] = 0
    write_json(output / "report.json", report)
    with pytest.raises(ValueError, match="full_denominator"):
        pipeline.verify_evaluation(output, "cddm", run / "last.pt", inputs)


def test_partial_eval_preserves_old_directory_and_records_new_suffix(formal_run, monkeypatch):
    root, inputs, make = formal_run
    run, _ = make("cddm")
    old = root / "cddm_closedloop_full_v1"
    old.mkdir(); (old / "sentinel").write_text("old result")
    driver = pipeline.Pipeline(args(root), inputs)
    commands = []
    monkeypatch.setattr(driver, "run_process", lambda *a, **kw: commands.append((a[2], kw)))
    monkeypatch.setattr(pipeline, "verify_evaluation", lambda *a, **kw: {} if a[0] != old else (_ for _ in ()).throw(ValueError("partial")))
    report, _ = driver.evaluate("cddm", run / "last.pt")
    assert report.parent.name == "cddm_closedloop_full_v1_retry02"
    assert (old / "sentinel").read_text() == "old result"
    assert commands[0][1]["evaluation"] is True
    assert driver.state["methods"]["cddm"]["eval"] == str(report.parent)


def test_process_failure_has_log_returncode_pid_and_elapsed(tmp_path):
    driver = pipeline.Pipeline(args(tmp_path, "--heartbeat-seconds", ".01"), {})
    with pytest.raises(RuntimeError, match="returncode=7"):
        driver.run_process("cddm", "train", [sys.executable, "-c", "print('failure evidence');raise SystemExit(7)"])
    entry = pipeline.read_json(driver.path)["stages"][-1]
    assert entry["status"] == "FAILED" and entry["returncode"] == 7 and entry["pid"] > 0
    assert entry["elapsed_seconds"] > 0 and "failure evidence" in Path(entry["stdout_log"]).read_text()
    assert driver.state["active"] is None


def test_evaluator_holds_shared_gpu_lock_while_trainer_owns_its_lock(tmp_path, monkeypatch):
    events = []
    @contextmanager
    def lock(device):
        events.append("locked")
        yield
        events.append("released")
    monkeypatch.setattr(pipeline, "gpu_lock", lock)
    driver = pipeline.Pipeline(args(tmp_path), {})
    driver.run_process("cddm", "eval", [sys.executable, "-c", "pass"], evaluation=True)
    assert events == ["locked", "released"]
    driver.run_process("cddm", "train", [sys.executable, "-c", "pass"])
    assert events == ["locked", "released"]


def test_changed_input_receipt_cannot_reuse_pipeline_state(tmp_path):
    pipeline.Pipeline(args(tmp_path), {"sha256": "original"})
    with pytest.raises(ValueError, match="input_receipts_changed"):
        pipeline.Pipeline(args(tmp_path), {"sha256": "changed"})
