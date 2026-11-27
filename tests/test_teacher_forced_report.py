"""Merging must retain the full frozen experiment and disjoint evidence."""
import copy
import hashlib
import json

import pytest

from minimal_cad.teacher_forced_strict import aggregate_teacher_forced, fingerprint
from tools import report_teacher_forced_strict as report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def shards(tmp_path):
    full, cursor = [], 0
    for number in range(720):
        tid, length = f"train_{number:05d}", 3 if number < 437 else 2
        trajectory = {"trajectory_id": tid, "trajectory_number": number,
            "view_id": 0, "planned_steps": length, "rows": []}
        for position in range(length):
            trajectory["rows"].append({"trajectory_id": tid, "position": position,
                "row_index": cursor, "sample_id": f"{tid}_{position}",
                "canonical_step_index": position + 1,
                "current_step": f"/gt/{tid}/state_{position}.step",
                "target_step": f"/gt/{tid}/state_{position+1}.step",
                "goal_step": f"/gt/{tid}/final.step"})
            cursor += 1
        full.append(trajectory)
    protocol = {"scope": "GT_state_teacher_forced_independent_steps",
        "teacher_actions_used": False, "point_sample_count_limit": 16384,
        "tessellation_tolerance": .2}
    directories = []
    for number, selected in enumerate((full[:360], full[360:])):
        directory = tmp_path / f"shard_{number}"
        records = [{**r, "view_id": 0,
            "observation_source": "GT_current_STEP_teacher_forcing",
            "executed": True, "solid_valid": True, "inference_completed": True,
            "strict_success": True} for t in selected for r in t["rows"]]
        manifest = {"schema": "minimal_cad.teacher_forced_strict_manifest.v1",
            "protocol": protocol, "checkpoint": {"path": "/frozen.pt", "sha256": "checkpoint"},
            "reference_checkpoint": {"path": "/reference.pt", "sha256": "reference"},
            "checkpoint_mode": "explicit_checkpoint_comparison",
            "expected_checkpoint_sha256": "checkpoint",
            "cache": {"path": "/index.json", "sha256": "cache"},
            "selection": {"path": "/selection.json", "sha256": "selection"},
            "trajectory_manifest": {"path": "/trajectories.jsonl", "sha256": "trajectories"},
            "source_summaries": {"/old/summary.json": "old-summary"},
            "cache_shards": [{"path": "/cache/shard.pt", "sha256": "shard", "size_bytes": 100}],
            "sources": {"minimal_cad/model.py": "model-code", "tools/evaluate_teacher_forced_strict.py": "runner"},
            "freecad": {"path": "/freecad", "sha256": "freecad"},
            "pointercad_builder": {"path": "/builder.py", "sha256": "builder"},
            "full_plan_sha256": fingerprint(full), "selected_plan_sha256": fingerprint(selected),
            "device": "cuda:0", "inputs": {str(r["row_index"]): {"fixture": True} for r in records}}
        write(directory / "manifest.json", manifest)
        for record in records:
            record["manifest_sha256"] = sha(directory / "manifest.json")
            record["input_provenance"] = manifest["inputs"][str(record["row_index"])]
        write(directory / "plan.json", {"full_plan": full, "selected_plan": selected,
            "full_plan_sha256": fingerprint(full), "selected_plan_sha256": fingerprint(selected)})
        write(directory / "summary.json", {"schema": "minimal_cad.teacher_forced_strict.v1",
            "status": "COMPLETE_REDUCED_TEACHER_FORCED", "protocol": protocol,
            "full_plan_sha256": fingerprint(full), "selected_plan_sha256": fingerprint(selected),
            "checkpoint_sha256": "checkpoint", "manifest_sha256": sha(directory / "manifest.json"),
            "aggregate": aggregate_teacher_forced(selected, records), "records": records})
        directories.append(directory)
    return directories


def test_disjoint_complete_shards_merge_once_with_all_720_1877_denominators(shards):
    result = report.combine(shards)
    aggregate = result["aggregate"]
    assert aggregate["planned_trajectories"] == aggregate["strict_trajectories"] == 720
    assert aggregate["planned_steps"] == aggregate["attempted_steps"] == aggregate["strict_steps"] == 1877
    assert aggregate["pending_steps"] == aggregate["unknown_steps"] == aggregate["failed_steps"] == 0
    assert len(result["records"]) == 1877
    assert {r["row_index"] for r in result["records"]} == set(range(1877))


def test_overlapping_shard_cannot_be_double_counted(shards):
    with pytest.raises(ValueError):
        report.combine([shards[0], shards[0], shards[1]])


def test_missing_shard_is_not_published_as_complete_720_result(shards):
    with pytest.raises(ValueError):
        report.combine(shards[:1])


@pytest.mark.parametrize("mutation", ["local_aggregate", "record_missing", "unfinished", "full_plan",
    "protocol", "selected_plan", "manifest_hash", "checkpoint", "code", "cache",
    "reference_checkpoint", "checkpoint_mode", "expected_checkpoint_sha256",
    "summary_checkpoint"])
def test_merge_rejects_inconsistent_or_different_experiments(shards, mutation):
    directory = shards[1]
    summary = read(directory / "summary.json")
    plan = read(directory / "plan.json")
    manifest = read(directory / "manifest.json")
    if mutation == "local_aggregate":
        summary["aggregate"]["strict_steps"] -= 1
    elif mutation == "record_missing":
        summary["records"].pop()
    elif mutation == "unfinished":
        summary["status"] = "RUNNING_TEACHER_FORCED"
    elif mutation == "full_plan":
        plan["full_plan"][0]["rows"][0]["goal_step"] = "/another_goal.step"
        plan["full_plan_sha256"] = fingerprint(plan["full_plan"])
    elif mutation == "selected_plan":
        plan["selected_plan"][0]["rows"][0]["goal_step"] = "/another_goal.step"
        plan["selected_plan_sha256"] = fingerprint(plan["selected_plan"])
        summary["selected_plan_sha256"] = plan["selected_plan_sha256"]
        manifest["selected_plan_sha256"] = plan["selected_plan_sha256"]
    elif mutation == "protocol":
        summary["protocol"]["point_sample_count_limit"] = 4096
        manifest["protocol"] = copy.deepcopy(summary["protocol"])
    elif mutation == "manifest_hash":
        manifest["device"] = "changed_after_receipt"
    elif mutation == "checkpoint":
        manifest["checkpoint"]["sha256"] = "different_weights"
        summary["checkpoint_sha256"] = "different_weights"
    elif mutation == "code":
        manifest["sources"]["minimal_cad/model.py"] = "different_code"
    elif mutation == "reference_checkpoint":
        manifest["reference_checkpoint"]["sha256"] = "different_reference"
    elif mutation == "checkpoint_mode":
        manifest["checkpoint_mode"] = "historical_checkpoint"
    elif mutation == "expected_checkpoint_sha256":
        manifest["expected_checkpoint_sha256"] = "another_expected_weight"
    elif mutation == "summary_checkpoint":
        summary["checkpoint_sha256"] = "another_evaluated_weight"
    else:
        manifest["cache"]["sha256"] = "different_data"
    write(directory / "plan.json", plan)
    write(directory / "manifest.json", manifest)
    if mutation != "manifest_hash":
        summary["manifest_sha256"] = sha(directory / "manifest.json")
        for record in summary["records"]:
            record["manifest_sha256"] = summary["manifest_sha256"]
    write(directory / "summary.json", summary)
    with pytest.raises(ValueError):
        report.combine(shards)


def test_comparison_report_names_actual_actor_and_distinguishes_cached_metric(shards):
    result = report.combine(shards)
    text = report.markdown(result, None)
    assert '实际评估权重：`/frozen.pt`' in text
    assert '同一个固定模型' in text
    assert '重建GT观测与原固定训练缓存输入不同' in text
    assert '同一个最新模型' not in text
