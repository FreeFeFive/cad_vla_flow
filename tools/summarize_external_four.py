#!/usr/bin/env python3
"""Audit and summarize four native CAD baselines without promoting smoke scores."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.failures import infrastructure_oom_receipts

METHODS = ("deepcad", "transcad", "react", "cddm")
NAMES = {"deepcad": "DeepCAD", "transcad": "TransCAD", "react": "ReACT", "cddm": "CDDM-PC"}
NATIVE_CORE = {
    "deepcad": {"width": 256, "latent_width": 256, "encoder_layers": 4,
                "decoder_layers": 4, "max_length": 60,
                "point_encoder_variant": "official_pc2cad"},
    "transcad": {"d_model": 256, "decoder_layers": 4, "max_steps": 16, "max_primitives": 16},
    "react": {"width": 256, "point_neighbors": 60, "fusion_layers": 8,
              "scaffold_layers": 2, "trajectory_layers": 4, "parameter_bins": 256,
              "parameter_slots": 16},
    "cddm": {"hidden_dim": 256, "command_layers": 8, "parameter_layers": 4,
             "diffusion_steps": 100, "bins": 256},
}
SAMPLING_KEYS = ("sampling_views", "sampling_round", "sampling_stage", "sampling_seed", "raw_points")
DEEPCAD_AE_CONFIG = {"width": 256, "latent_width": 256, "encoder_layers": 4,
    "decoder_layers": 4, "heads": 8, "feedforward": 512, "dropout": .1,
    "max_length": 60, "max_groups": 30, "command_weight": 1., "parameter_weight": 2.}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _load_pt(path):
    return torch.load(Path(path), map_location="cpu", mmap=True, weights_only=False)


def dataset_lineage(path):
    """Follow ReACT feedback input receipts back to the common native dataset."""
    lineage, seen = [], set()
    while True:
        path = Path(path).resolve()
        if path in seen:
            raise ValueError("cyclic dataset lineage")
        seen.add(path)
        payload = _load_pt(path)
        if payload.get("schema") != "external_baselines.compact_native_dataset.v1" or payload.get("status") != "COMPLETE":
            raise ValueError("incomplete/unknown native dataset lineage")
        audit = payload.get("audit", {})
        lineage.append({"path": str(path), "sha256": file_hash(path), "train_rows": len(payload["train"]),
                        "audit_schema": audit.get("schema"), "excluded_rows": audit.get("excluded_rows")})
        if "full_requested" in audit:
            return {"lineage": lineage, "base_sha256": lineage[-1]["sha256"],
                    "base_full_requested": audit["full_requested"],
                    "base_candidate_rows": audit.get("candidate_rows"),
                    "base_retained_rows": audit.get("retained_train_rows"),
                    "base_excluded_rows": audit.get("excluded_rows"),
                    "validation_scope": payload["spec"].get("validation_scope")}
        if "input" not in audit or file_hash(audit["input"]) != audit.get("input_sha256"):
            raise ValueError("unverified feedback-to-native dataset lineage")
        path = Path(audit["input"])


def _train_steps(path, phases):
    result = {phase: set() for phase in phases}
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            item = json.loads(line)
            if item.get("event") == "train" and item.get("phase") in result:
                step = item.get("global_step")
                if type(step) is not int or step < 1:
                    raise ValueError("invalid recorded training global_step")
                result[item["phase"]].add(step)
    return result


@lru_cache(maxsize=1)
def _official_ae_tensor_specs():
    """Obtain actual official AE state shapes without allocating its weights."""
    from external_baselines.deepcad.model import _official_transformer
    transformer, _, _ = _official_transformer()
    cfg = SimpleNamespace(args_dim=256, n_args=16, n_commands=6, n_layers=4,
        n_layers_decode=4, n_heads=8, dim_feedforward=512, d_model=256,
        dropout=.1, dim_z=256, use_group_emb=True, max_num_groups=30, max_total_len=60)
    with torch.device("meta"):
        model = transformer(cfg)
    return {"autoencoder." + key: (tuple(value.shape), value.dtype)
            for key, value in model.state_dict().items()}


def verify_autoencoder_lineage(checkpoint, config, status=None):
    """Verify a frozen full-budget AE import, including during a partial point run.

    config and checkpoint must contain identical receipts. A COMPLETE status
    must repeat that receipt; interim statuses may omit it. Only the imported
    AE is required to have finished here. Point-run completion is checked by
    training_evidence, so this helper can audit a safe partial-run resume.
    Original launch hashes are preserved, not compared to today's source code.
    """
    lineage = checkpoint.get("autoencoder_lineage")
    def require(condition, label):
        if not condition:
            raise ValueError("ae_lineage_" + label)
    require(isinstance(lineage, dict) and bool(lineage), "missing")
    require(config.get("autoencoder_lineage") == lineage, "config_checkpoint_mismatch")
    if status is not None:
        if status.get("status") == "COMPLETE" or "autoencoder_lineage" in status:
            require(status.get("autoencoder_lineage") == lineage, "status_mismatch")
    require(lineage.get("schema") == "external_baselines.deepcad_autoencoder_import.v1"
        and lineage.get("initialization_mode") == "frozen_autoencoder_only_new_point_optimizer", "schema")
    require(checkpoint.get("schema") == "external_baselines.checkpoint.v1"
        and checkpoint.get("method") == config.get("method") == "deepcad"
        and checkpoint.get("phase") == "point_regression", "destination_method_or_phase")
    arguments = config.get("arguments", {})
    require(arguments.get("phase") == "point_regression" and arguments.get("ae_checkpoint"), "destination_arguments")
    for policy in (arguments.get("ae_latent_checkpoint_policy"), checkpoint.get("ae_latent_checkpoint_policy")):
        require(policy == "final", "final_policy")
    if status is not None and status.get("status") == "COMPLETE":
        require(status.get("ae_latent_checkpoint_policy") == "final", "status_final_policy")
    source_path = Path(lineage.get("checkpoint_path", "")).resolve()
    require(Path(arguments["ae_checkpoint"]).resolve() == source_path, "checkpoint_argument_mismatch")
    require(source_path.is_file() and file_hash(source_path) == lineage.get("checkpoint_sha256"), "checkpoint_hash")
    initial = _load_pt(source_path)
    require(initial.get("schema") == lineage.get("checkpoint_schema") == "external_baselines.checkpoint.v1"
        and initial.get("method") == "deepcad" and initial.get("phase") == "autoencoder", "source_schema_or_phase")
    training = initial.get("training", {})
    require(initial.get("checkpoint_kind") == "phase_final"
        and training.get("selection_source") == "fixed_declared_budget_final"
        and training.get("smoke") is False, "source_not_full_final")
    source_config_path = Path(lineage.get("original_config_path", "")).resolve()
    require(source_config_path == source_path.parent / "config.json"
        and source_config_path.is_file()
        and file_hash(source_config_path) == lineage.get("original_config_sha256"), "original_config_hash")
    original = read_json(source_config_path)
    require(original == lineage.get("original_config"), "original_config_record")
    require(original.get("schema") == "external_baselines.training_config.v1"
        and original.get("method") == "deepcad" and original.get("smoke") is False, "original_config_schema")
    source_hashes = original.get("source_sha256", {})
    require(isinstance(source_hashes, dict) and bool(source_hashes)
        and all(isinstance(key, str) and isinstance(value, str) and len(value) == 64
                and all(letter in "0123456789abcdef" for letter in value)
                for key, value in source_hashes.items())
        and lineage.get("original_source_sha256") == source_hashes
        and lineage.get("original_source_provenance") ==
            "hashes_recorded_by_original_training_config_not_revalidated_as_current_sources", "original_source_hashes")
    dataset_sha = checkpoint.get("dataset_sha256")
    require(dataset_sha == config.get("dataset_sha256") == initial.get("dataset_sha256")
        == original.get("dataset_sha256"), "dataset_receipts")
    for dataset_path in (initial.get("dataset_path"), checkpoint.get("dataset_path")):
        require(bool(dataset_path) and Path(dataset_path).is_file()
                and file_hash(dataset_path) == dataset_sha, "dataset_hash")
    # JSON serialisation makes tuple/list configuration fields comparable.
    normalize = lambda value: json.loads(json.dumps(value))
    require(normalize(original.get("model_config")) == normalize(initial.get("config")), "source_model_config")
    require(normalize(config.get("model_config")) == normalize(checkpoint.get("config")), "destination_model_config")
    require(checkpoint.get("config", {}).get("point_encoder_variant") == "official_pc2cad", "point_encoder_variant")
    for model_config in (initial.get("config", {}), checkpoint.get("config", {})):
        require({key: model_config.get(key) for key in DEEPCAD_AE_CONFIG} == DEEPCAD_AE_CONFIG, "autoencoder_configuration")
    require(lineage.get("autoencoder_config") == DEEPCAD_AE_CONFIG, "recorded_autoencoder_configuration")
    require(lineage.get("imported_state_prefix") == "autoencoder."
        and all(lineage.get(key) is False for key in ("point_weights_imported", "optimizer_imported",
            "rng_state_imported", "autoencoder_retrained_in_this_run")), "import_scope")
    budget = initial.get("phase_budgets", {}).get("autoencoder", {})
    source_arguments = original.get("arguments", {})
    rows, batch, epochs = original.get("train_rows"), source_arguments.get("batch_size"), source_arguments.get("epochs")
    require(type(rows) is int and rows > 0 and type(batch) is int and batch > 0 and epochs == 1000
        and config.get("train_rows") == rows and not source_arguments.get("max_steps", 0)
        and not source_arguments.get("smoke", False), "source_budget_arguments")
    required = math.ceil(rows / batch) * epochs
    expected_budget = {"epochs": epochs, "batch_size": batch, "training_rows": rows,
        "expected_full_steps": required, "actual_steps": required, "step_limit": 0, "full_budget_completed": True}
    require(all(budget.get(key) == value for key, value in expected_budget.items()), "source_budget")
    history = initial.get("phase_history", [])
    require(len(history) == 1 and history[0].get("phase") == "autoencoder", "source_phase_history")
    phase = history[0]
    expected_phase = {"start_step": 0, "end_step": required, "phase_steps": required,
        "expected_full_steps": required, "full_budget_completed": True, "step_limit": 0,
        "epochs_requested": epochs, "batch_size": batch}
    require(all(phase.get(key) == value for key, value in expected_phase.items()), "source_phase_history")
    expected_training = {"phase_step": required, "epoch": epochs, "batch_size": batch,
        "phase_limit": 0, "batch_offset": 0, "epoch_complete": True}
    require(all(training.get(key) == value for key, value in expected_training.items())
        and initial.get("global_step") == lineage.get("inherited_global_step") == required, "source_final_step")
    source_log = source_path.parent / "metrics.jsonl"
    source_steps = _train_steps(source_log, ("autoencoder",))["autoencoder"]
    require(source_steps == set(range(1, required + 1)), "source_autoencoder_log_budget")
    # An interrupted old point phase is irrelevant: read only AE-tagged events,
    # and preserve the exact AE history/budget rather than its later status.
    for destination in (checkpoint, status if status and status.get("status") == "COMPLETE" else None):
        if destination is not None:
            entries = destination.get("phase_history", destination.get("phases", []))
            ae_entries = [item for item in entries if item.get("phase") == "autoencoder"]
            require(ae_entries == history and destination.get("phase_budgets", {}).get("autoencoder") == budget,
                    "inherited_phase_receipts")
    specs = _official_ae_tensor_specs()
    source_state = {key: value for key, value in initial.get("state_dict", {}).items() if key.startswith("autoencoder.")}
    destination_state = {key: value for key, value in checkpoint.get("state_dict", {}).items() if key.startswith("autoencoder.")}
    require(source_state.keys() == destination_state.keys() == specs.keys(), "autoencoder_tensor_keys")
    for key, (shape, dtype) in specs.items():
        before, after = source_state[key], destination_state[key]
        require(isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor)
            and tuple(before.shape) == tuple(after.shape) == shape and before.dtype == after.dtype == dtype,
            "autoencoder_tensor_spec:" + key)
        # torch.equal treats +0/-0 as equal; compare bytes for literal identity.
        require(before.detach().contiguous().view(torch.uint8).numpy().tobytes() ==
                after.detach().contiguous().view(torch.uint8).numpy().tobytes(), "autoencoder_tensor_mismatch:" + key)
    return {"verified": True, "schema": lineage["schema"], "checkpoint_path": str(source_path),
        "checkpoint_sha256": lineage["checkpoint_sha256"], "original_config_path": str(source_config_path),
        "original_config_sha256": lineage["original_config_sha256"], "source_metrics_path": str(source_log),
        "source_metrics_sha256": file_hash(source_log), "logged_autoencoder_unique_steps": len(source_steps),
        "inherited_global_step": required, "autoencoder_tensor_count": len(specs),
        "autoencoder_tensors_bitwise_identical": True, "original_source_sha256": source_hashes}


def training_evidence(report):
    path = Path(report["checkpoint"])
    if file_hash(path) != report["checkpoint_sha256"]:
        raise ValueError("checkpoint receipt mismatch")
    checkpoint = _load_pt(path)
    method = report["method"]
    if checkpoint.get("schema") != "external_baselines.checkpoint.v1" or checkpoint.get("method") != method:
        raise ValueError("checkpoint method/schema mismatch")
    run = path.parent
    status, config = read_json(run / "status.json"), read_json(run / "config.json")
    training = checkpoint.get("training", {})
    reasons = []
    if path.name != "last.pt":
        reasons.append("正式评估必须使用固定完整预算的last.pt；best仅用于诊断")
    if training.get("selection_source") != "fixed_declared_budget_final":
        reasons.append("检查点不是固定完整预算后的最终权重")
    declared_checkpoint = status.get("formal_evaluation_checkpoint")
    if not declared_checkpoint or Path(declared_checkpoint).resolve() != path.resolve():
        reasons.append("正式检查点声明不匹配")
    if status.get("status") != "COMPLETE" or not status.get("full_training_completed"):
        reasons.append("训练尚未完成完整预算")
    if status.get("smoke") or training.get("smoke") or config.get("smoke"):
        reasons.append("smoke 权重")
    arguments = config.get("arguments", {})
    if arguments.get("max_steps", 0) or arguments.get("smoke", False):
        reasons.append("训练设置含缩短预算")
    for key, expected in NATIVE_CORE[method].items():
        if checkpoint.get("config", {}).get(key) != expected:
            reasons.append(f"核心配置非论文规模:{key}")
    if config.get("dataset_sha256") != checkpoint.get("dataset_sha256"):
        raise ValueError("training config/checkpoint dataset mismatch")
    lineage = dataset_lineage(checkpoint["dataset_path"])
    if lineage["lineage"][0]["sha256"] != checkpoint.get("dataset_sha256"):
        raise ValueError("training dataset receipt mismatch")
    if not lineage["base_full_requested"] or lineage["base_candidate_rows"] != 1877:
        reasons.append("训练数据不是完整1877候选清单")
    if lineage["validation_scope"] != "overlapping_train_domain_only":
        reasons.append("训练域验证协议改变")
    expected_phases = ("autoencoder", "point_regression") if method == "deepcad" else ("train",)
    expected_epochs = {"autoencoder": 1000, "point_regression": 100, "train": 100}
    phase_status = {item["phase"]: item for item in status.get("phases", [])}
    checkpoint_phases = {item["phase"]: item for item in checkpoint.get("phase_history", [])}
    if method == "deepcad" and any(value != "final" for value in (
            arguments.get("ae_latent_checkpoint_policy"),
            checkpoint.get("ae_latent_checkpoint_policy"),
            status.get("ae_latent_checkpoint_policy"))):
        reasons.append("DeepCAD潜空间未使用最终AE检查点策略")
    imported_ae = None
    if method == "deepcad" and (arguments.get("ae_checkpoint") or any(
            source.get("autoencoder_lineage") for source in (checkpoint, config, status))):
        imported_ae = verify_autoencoder_lineage(checkpoint, config, status)
    # Independently check the persistent log instead of trusting completion
    # flags. Count unique global steps so duplicated appends cannot add budget.
    metric_path = run / "metrics.jsonl"
    logged_steps = _train_steps(metric_path, expected_phases)
    if imported_ae:
        if logged_steps["autoencoder"]:
            reasons.append("复用AE的新run不应包含重训练AE日志")
        # These steps were verified in the original log by the lineage helper;
        # they are not fabricated events in the new run's point-only log.
        logged_steps["autoencoder"] = set(range(1, imported_ae["inherited_global_step"] + 1))
    budgets = []
    expected_global = 0
    for phase in expected_phases:
        point = phase == "point_regression"
        phase_arguments = (config["autoencoder_lineage"]["original_config"]["arguments"]
                           if imported_ae and phase == "autoencoder" else arguments)
        epochs = phase_arguments.get("point_epochs" if point else "epochs")
        batch = phase_arguments.get("point_batch_size" if point else "batch_size")
        if epochs != expected_epochs[phase]:
            reasons.append(f"{phase} epoch预算非约定默认:{epochs}")
        required = math.ceil(config["train_rows"] / batch) * epochs if batch and epochs else None
        count = len(logged_steps[phase])
        if required is None or count != required:
            reasons.append(f"{phase}训练步数不完整:{count}/{required}")
        if required is not None:
            if logged_steps[phase] != set(range(expected_global + 1, expected_global + required + 1)):
                reasons.append(f"{phase}训练日志global_step区间不连续或阶段重叠")
            expected_global += required
        if phase in phase_status and phase_status[phase].get("step_limit"):
            reasons.append(f"{phase}有step cap")
        for label, records in (("状态", phase_status), ("检查点", checkpoint_phases)):
            entry = records.get(phase, {})
            if (entry.get("phase_steps") != required or entry.get("expected_full_steps") != required
                    or entry.get("full_budget_completed") is not True):
                reasons.append(f"{phase}{label}阶段历史不完整")
        expected_budget = {"epochs": epochs, "batch_size": batch,
                           "training_rows": config["train_rows"], "expected_full_steps": required,
                           "actual_steps": required, "step_limit": 0, "full_budget_completed": True}
        for label, source_record in (("状态", status), ("检查点", checkpoint)):
            recorded_budget = source_record.get("phase_budgets", {}).get(phase, {})
            if any(recorded_budget.get(key) != value for key, value in expected_budget.items()):
                reasons.append(f"{phase}{label}预算凭据不完整")
        budgets.append({"phase": phase, "epochs": epochs, "batch_size": batch,
                        "required_steps": required, "logged_unique_steps": count,
                        "log_source": imported_ae["source_metrics_path"]
                            if imported_ae and phase == "autoencoder" else str(metric_path)})
    if method == "deepcad" and checkpoint.get("phase") != "point_regression":
        reasons.append("DeepCAD尚无点云回归阶段权重")
    if imported_ae and status.get("global_step") != checkpoint.get("global_step"):
        reasons.append("复用AE的新run状态与检查点global_step不一致")
    logged_global = set().union(*logged_steps.values())
    if (checkpoint.get("global_step") != len(logged_global)
            or checkpoint.get("global_step") != max(logged_global, default=0)):
        reasons.append("最终检查点与实际训练日志步数不一致")
    source = training.get("selection_source", "unrecorded")
    return {"formal_training_complete": not reasons, "ineligibility_reasons": reasons,
            "checkpoint_phase": checkpoint.get("phase"), "checkpoint_global_step": checkpoint.get("global_step"),
            "checkpoint_filename": path.name, "checkpoint_selection_source": source,
            "overlap_validation_rows": config.get("val_rows"), "budgets": budgets,
            "train_rows": config["train_rows"], "dataset_lineage": lineage,
            "autoencoder_lineage_verification": imported_ae,
            "training_run": str(run), "scope": config.get("scope")}


def _verify_output(step):
    execution = step.get("execution") or {}
    internal = execution.get("internal_steps") or []
    if not internal or not all(item.get("executed") and item.get("solid_valid")
                               and item.get("metrics", {}).get("serialized_solid_valid") is True
                               for item in internal):
        raise ValueError("successful step lacks all-internal-EXT serialized validity evidence")
    output = step.get("output_step")
    if not output or not Path(output).is_file() or file_hash(output) != step.get("output_step_sha256"):
        raise ValueError("successful step lacks a hash-verified output STEP")


def report_evidence(path, *, allow_diagnostic=False):
    report = read_json(path)
    if report.get("schema") != "external_baselines.closed_loop.v1" or report.get("method") not in METHODS:
        raise ValueError("unknown closed-loop report")
    if report.get("status") != "COMPLETE_EVALUATION":
        raise ValueError("closed-loop evaluation is not complete")
    for field in ("teacher_recovery_used", "gt_next_action_input_used", "geometry_repair_used",
                  "training_compatibility_filter_changes_denominator", "frozen_ours_features_used"):
        if report.get(field) is not False:
            raise ValueError(f"unverified autonomous protocol:{field}")
    catalog = report["canonical_catalog"]
    if file_hash(catalog["trajectory_manifest"]) != catalog["trajectories_sha256"]:
        raise ValueError("canonical manifest hash mismatch")
    manifest = [json.loads(line) for line in Path(catalog["trajectory_manifest"]).read_text().splitlines() if line.strip()]
    canonical = {str(item["trajectory_id"]): int(item["length"]) for item in manifest}
    if len(canonical) != 720 or sum(canonical.values()) != 1877:
        raise ValueError("canonical manifest must retain all 720 trajectories / 1877 transitions")
    planned = report["plan"]
    identities = [(item["trajectory_id"], item["view_id"]) for item in planned]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate planned trajectory/view")
    reasons = []
    oom_failures = infrastructure_oom_receipts(report)
    if oom_failures:
        reasons.append("infrastructure OOM invalidates formal evaluation: " + ", ".join(
            item["path"] for item in oom_failures[:3]))
    if len(planned) != 720 or {value[0] for value in identities} != set(canonical):
        reasons.append("评测不是完整720条轨迹")
    for item in planned:
        if item["trajectory_id"] not in canonical or item["declared_steps"] != canonical[item["trajectory_id"]]:
            raise ValueError("rollout plan differs from canonical manifest")
        if item["planned_steps"] != item["declared_steps"]:
            reasons.append("轨迹被step cap截短")
    if report.get("input_points") != 512 or report.get("input_channels") != 6:
        raise ValueError("point input protocol mismatch")
    fixed_protocol = {"frame_policy": "canonical_full_goal_template_frame",
        "next_step_policy": "previous_valid_predicted_STEP_only",
        "goal_policy": "fixed_original_final_design_goal", "target_conditioned_language": True,
        "independently_trained_point_encoder": True}
    if any(report.get(key) != value for key, value in fixed_protocol.items()):
        raise ValueError("unverified frame/goal/conditioning protocol")
    if report.get("config", {}).get("sampling_views") != 1:
        reasons.append("不是每轨迹一次采样的720评测")
    records = report["trajectories"]
    if len(records) != len(planned) or {(item["trajectory_id"], item["view_id"]) for item in records} != set(identities):
        raise ValueError("completed report is missing planned trajectory records")
    completed, valid_steps, attempted_steps = 0, 0, 0
    errors = Counter()
    goal_receipts, initial_receipts = {}, {}
    for trajectory in records:
        steps = trajectory["steps"]
        if not steps:
            reasons.append("存在首次模型推理前的轨迹设置失败")
        if [step["position"] for step in steps] != list(range(len(steps))):
            raise ValueError("nonconsecutive attempted step records")
        attempted_steps += len(steps)
        complete = len(steps) == canonical[trajectory["trajectory_id"]] and all(
            step.get("executed") is True and step.get("solid_valid") is True for step in steps)
        if bool(trajectory["execution_completed"]) != complete:
            raise ValueError("trajectory execution success was not derived from all required steps")
        completed += int(complete)
        for step in steps:
            if step.get("executed") and step.get("solid_valid"):
                _verify_output(step)
                valid_steps += 1
            if step.get("error"):
                errors[step["error"].split(":", 1)[0]] += 1
            key = (trajectory["trajectory_id"], trajectory["view_id"], step["position"])
            if step.get("task_goal_input_sha256"):
                goal_receipts[key] = step["task_goal_input_sha256"]
            if step["position"] == 0 and step.get("sampling_receipt"):
                initial_receipts[key] = json.dumps(step["sampling_receipt"], sort_keys=True)
    denominator = len(planned)
    if report.get("aggregate", {}).get("completed_trajectory_instances") != completed:
        raise ValueError("aggregate trajectory success count mismatch")
    evidence = training_evidence(report)
    reasons.extend(evidence["ineligibility_reasons"])
    if not allow_diagnostic and reasons:
        raise ValueError("formal comparison rejected: " + "; ".join(dict.fromkeys(reasons)))
    result = {"method": report["method"], "name": NAMES[report["method"]],
        "report": str(Path(path).resolve()), "report_sha256": file_hash(path),
        "formal_eligible": not reasons, "ineligibility_reasons": list(dict.fromkeys(reasons)),
        "completed_trajectories": completed, "trajectory_denominator": denominator,
        "closed_loop_execution_rate": completed / denominator if denominator else 0.,
        "strict_geometry_status": "not_assessed", "strict_geometry_rate": None,
        "valid_executed_steps": valid_steps, "planned_steps": sum(item["planned_steps"] for item in planned),
        "attempted_steps": attempted_steps, "failure_types": dict(errors), "training": evidence,
        "infrastructure_oom_failures": oom_failures,
        "sampling": {key: report.get("config", {}).get(key) for key in SAMPLING_KEYS},
        "canonical_manifest_sha256": catalog["trajectories_sha256"],
        "canonical_selection_sha256": catalog["selection_sha256"],
        "plan": [(item["trajectory_id"], item["view_id"], item["declared_steps"], item["planned_steps"]) for item in planned],
        "protocol": {key: report.get(key) for key in ("frame_policy", "next_step_policy", "goal_policy", "target_conditioned_language")}}
    return result, goal_receipts, initial_receipts


def summarize(paths, output_dir, *, allow_diagnostic=False):
    rows, goal_receipts, initial_receipts = [], {}, {}
    for path in paths:
        row, goals, initial = report_evidence(path, allow_diagnostic=allow_diagnostic)
        if any(existing["method"] == row["method"] for existing in rows):
            raise ValueError("duplicate method report")
        if rows:
            previous = rows[0]
            for field in ("canonical_manifest_sha256", "canonical_selection_sha256", "plan", "sampling", "protocol"):
                if row[field] != previous[field]:
                    raise ValueError(f"incomparable four-method protocol:{field}")
            if row["training"]["dataset_lineage"]["base_sha256"] != previous["training"]["dataset_lineage"]["base_sha256"]:
                raise ValueError("methods do not descend from the same native training dataset")
        for destination, observed in ((goal_receipts, goals), (initial_receipts, initial)):
            for key, receipt in observed.items():
                if key in destination and destination[key] != receipt:
                    raise ValueError("same trajectory/step has inconsistent goal or initial sampling receipt")
                destination[key] = receipt
        rows.append(row)
    if not rows:
        raise ValueError("at least one completed report is required")
    missing = sorted(set(METHODS) - {row["method"] for row in rows})
    if missing and not allow_diagnostic:
        raise ValueError("missing external methods: " + ",".join(missing))
    rows.sort(key=lambda row: METHODS.index(row["method"]))
    formal = not missing and all(row["formal_eligible"] for row in rows)
    result = {"schema": "external_baselines.four_method_summary.v1", "status": "COMPLETE",
        "formal_comparison_eligible": formal, "result_kind": "formal_seen_domain_execution_comparison" if formal else "diagnostic_only",
        "metric": "all_planned_edits_and_all_internal_EXT_execute_to_valid_serialized_CAD",
        "strict_geometry_status": "not_assessed", "strict_geometry_rate": None,
        "target_reconstruction_success_claimed": False, "heldout_generalization_claimed": False,
        "missing_methods": missing, "canonical_trajectory_count": 720, "canonical_transition_count": 1877,
        "sampling_protocol_identical": True, "training_dataset_lineage_identical": True,
        "goal_and_initial_sampling_receipts_consistent_where_reached": True, "rows": rows}
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    lines = ["# 四种外部方法的闭环执行评测", "",
        "本表统计完成规定多步操作、且每次内部 EXT 均生成有效并可重新读取的 CAD 实体的比例。该指标不表示最终形状达到目标。", "",
        "Strict：未评估（not_assessed），严格几何通过率留空。有效 STEP 生成后的表面采样等诊断错误不改变该步已完成执行的事实。", "",
        "当前范围：已见训练域；没有独立未见零件泛化结论。", "",
        "正式同协议比较已通过核验。" if formal else "当前仅为诊断结果，不能用作正式四方法比较成绩。", "",
        "| 方法 | 训练行数 | 完成轨迹/分母 | 闭环执行完成率 | 正式成绩资格 |",
        "|---|---:|---:|---:|---|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['training']['train_rows']} | {row['completed_trajectories']}/{row['trajectory_denominator']} | "
                     f"{row['closed_loop_execution_rate']:.2%} | {'通过' if row['formal_eligible'] else '仅诊断'} |")
    lines += ["", "四种方法必须共享原始720条轨迹清单、完整步数、点云采样协议与训练数据来源；训练表示排除不会缩减评测分母。"]
    for row in rows:
        training = row["training"]
        lines.append(f"\n{row['name']}：checkpoint `{training['checkpoint_filename']}`；选择依据 `{training['checkpoint_selection_source']}`；"
                     f"重叠训练域验证行数 {training['overlap_validation_rows']}。")
        if row["ineligibility_reasons"]:
            lines.append("未满足正式比较的原因：" + "；".join(row["ineligibility_reasons"]) + "。")
    lines += ["", "正式比较使用固定完整训练预算后的 last.pt；DeepCAD 点云阶段使用最终 AE 潜空间。按少量重叠训练行的验证损失选择的 best.pt 仅用于诊断。",
              "严格几何通过率和终点目标达成率不在本表中推断。smoke 只验证实现和接口，完整训练状态、实际步数和原生核心配置另行核验。"]
    (output / "REPORT_ZH.md").write_text("\n".join(lines) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True, help="Each runner report.json; method inferred from contents.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-diagnostic", action="store_true", help="Write clearly labeled smoke/partial diagnostics; never mark them formal.")
    args = parser.parse_args(argv)
    result = summarize(args.reports, args.output_dir, allow_diagnostic=args.allow_diagnostic)
    print(json.dumps({key: result[key] for key in ("status", "formal_comparison_eligible", "result_kind", "missing_methods")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
