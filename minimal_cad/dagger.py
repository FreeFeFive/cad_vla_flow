"""Conservative dataset aggregation helpers for executed-state imitation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .data import SCHEMA
from .io import atomic_json, digest
from .sharded_cache import SHARD_SCHEMA

DAGGER_RECEIPT_SCHEMA = "cad_autonomous.dagger_cache.v1"
SHARDED_CACHE_SCHEMA = "cad_autonomous.sharded_frozen_cache.v1"


def discover_rollout_cases(rollout_dir: str | Path) -> list[tuple[Path, dict[str, Any]]]:
    """Return deterministic, labelable noninitial states from a completed rollout."""
    root = Path(rollout_dir).resolve()
    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "COMPLETE":
        raise ValueError("DAgger collection requires a completed rollout")
    declared = []
    for value in summary.get("steps") or []:
        case_path = value.get("case_path")
        if not case_path:
            continue
        path = Path(case_path).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError("rollout case escapes its declared directory") from error
        declared.append(path)
    paths = declared or list(root.glob("trajectory_*/step_*/case.json"))
    if len(paths) != len(set(paths)):
        raise ValueError("rollout summary declares duplicate case paths")
    result = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        record = json.loads(path.read_text(encoding="utf-8"))
        if dagger_case_rejection(record) is None:
            result.append((path, record))
    result.sort(key=lambda value: (
        int(value[1]["trajectory_number"]), int(value[1].get("view_id", 0)),
        int(value[1]["position"]), int(value[1]["row"])
    ))
    return result


def dagger_case_rejection(record: Mapping[str, Any]) -> str | None:
    if int(record.get("position", 0)) <= 0:
        return "initial_GT_state"
    if record.get("observation_source") not in {
            "previous_autonomous_FreeCAD_STEP",
            "previous_teacher_recovery_FreeCAD_STEP",
    }:
        return "not_an_executed_policy_state"
    if record.get("inference_completed") is not True:
        return "rollout_inference_failed"
    if record.get("metric_target_available") is not True or record.get("gt") is None:
        return "support_remap_unavailable"
    if record.get("split") != "train":
        return "outside_declared_training_split"
    return None


def pointercad_asset(step_dir: str | Path) -> tuple[str, Path]:
    directory = Path(step_dir).resolve()
    manifest = directory / "pointercad_row.jsonl"
    index_path = directory / "pointercad" / "pointercad_brep_index.json"
    lines = [line for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError("rollout Pointer-CAD manifest must contain exactly one row")
    sample_id = str(json.loads(lines[0])["sample_id"])
    index = json.loads(index_path.read_text(encoding="utf-8"))
    entry = index.get("entries", {}).get(sample_id)
    if not entry:
        raise ValueError("rollout Pointer-CAD index is missing its declared sample")
    root = (directory / "pointercad").resolve()
    asset = (root / str(entry["path"])).resolve()
    try:
        asset.relative_to(root)
    except ValueError as error:
        raise ValueError("Pointer-CAD asset escapes its rollout directory") from error
    if not asset.is_file():
        raise FileNotFoundError(asset)
    return sample_id, asset


def oracle_admitted(result: Mapping[str, Any], policy: str) -> bool:
    if policy == "remap-only":
        return True
    execution = result.get("execution") or {}
    executable = execution.get("executed") is True and execution.get("solid_valid") is True
    if policy == "executable":
        return executable
    if policy == "strict":
        return executable and result.get("success") is True
    raise ValueError(f"unknown oracle admission policy: {policy}")


def exact_pointer_frame_target(targets: Mapping[str, torch.Tensor], pointer: int) -> dict[str, torch.Tensor]:
    """Narrow a coplanar face label to the frame used to encode Profile UVs.

    Coplanar faces can have different in-plane origins. They are equivalent as
    infinite support planes, but not as coordinate frames for Profile values.
    """
    result = dict(targets)
    truth = int(torch.as_tensor(result["pointer"]).item())
    positive = torch.as_tensor(result["pointer_positive_mask"]).bool()
    if truth != pointer or not 0 <= pointer < positive.numel() or not bool(positive[pointer]):
        raise ValueError("exact Pointer frame is inconsistent with the remapped target")
    exact = torch.zeros_like(positive)
    exact[pointer] = True
    result["pointer_positive_mask"] = exact
    return result


def assert_row_contract(reference: Mapping[str, Any], row: Mapping[str, Any]) -> None:
    for group in ("features", "targets"):
        if set(reference[group]) != set(row[group]):
            raise ValueError(f"DAgger {group} fields differ from the source cache")
        for key, expected in reference[group].items():
            actual = row[group][key]
            if not isinstance(expected, torch.Tensor) or not isinstance(actual, torch.Tensor):
                raise TypeError(f"DAgger {group}.{key} must remain a tensor")
            if expected.shape != actual.shape or expected.dtype != actual.dtype:
                raise ValueError(f"DAgger {group}.{key} tensor contract differs")


class DaggerShardWriter:
    """Append only newly admitted rows, keeping host memory bounded by shard size."""

    def __init__(self, source: Mapping[str, Any], directory: Path, *, shard_size: int) -> None:
        if shard_size < 1:
            raise ValueError("DAgger shard size must be positive")
        self.source = source
        self.directory = directory
        self.shard_size = shard_size
        self.reference = source["train"][0]
        self.buffer: list[Mapping[str, Any]] = []
        self.sample_ids: set[str] = set()
        self.descriptors: list[dict[str, Any]] = []
        self.count = 0
        (directory / "shards").mkdir(exist_ok=False)

    def append(self, row: Mapping[str, Any]) -> None:
        assert_row_contract(self.reference, row)
        sample_id = str(row["metadata"]["sample_id"])
        if sample_id in self.sample_ids:
            raise ValueError(f"duplicate DAgger sample id: {sample_id}")
        self.sample_ids.add(sample_id)
        self.buffer.append(row)
        self.count += 1
        if len(self.buffer) >= self.shard_size:
            self._flush()

    def _flush(self) -> None:
        if not self.buffer:
            return
        destination = self.directory / "shards" / f"new_{len(self.descriptors):05d}.pt"
        with destination.open("xb") as stream:
            torch.save({"schema": SHARD_SCHEMA, "rows": self.buffer}, stream)
        self.descriptors.append({"path": str(destination.relative_to(self.directory)),
                                 "rows": len(self.buffer),
                                 "sha256": digest(destination),
                                 "size_bytes": destination.stat().st_size})
        self.buffer = []

    def finish(self, provenance: Mapping[str, Any]) -> Path:
        if not self.count:
            raise ValueError("cannot publish an empty DAgger cache index")
        self._flush()
        payload = {key: copy.deepcopy(value) for key, value in self.source.items()
                   if key not in {"schema", "status", "train", "val", "splits",
                                  "cache_index_path", "dagger_provenance"}}
        payload.update(schema=SHARDED_CACHE_SCHEMA, status="COMPLETE",
                       dagger_provenance=dict(provenance),
                       splits={split: {"count": self.count, "shards": self.descriptors}
                               for split in ("train", "val")})
        destination = self.directory / "cache_index.json"
        if destination.exists():
            raise FileExistsError(destination)
        atomic_json(destination, payload)
        return destination


def aggregate_cache(source: Mapping[str, Any], dagger_rows: Sequence[Mapping[str, Any]], *,
                    iteration: int, rollout_dir: str | Path,
                    oracle_policy: str) -> dict[str, Any]:
    if source.get("schema") not in {SCHEMA, SHARDED_CACHE_SCHEMA}:
        raise ValueError("DAgger requires the modern autonomous cache schema")
    if not dagger_rows:
        raise ValueError("DAgger produced no admitted executed-state rows")
    if iteration < 1:
        raise ValueError("DAgger iteration must be positive")
    reference = source["train"][0]
    base_ids = {str(row["metadata"]["sample_id"]) for row in source["train"]}
    dagger_ids = []
    for row in dagger_rows:
        assert_row_contract(reference, row)
        sample_id = str(row["metadata"]["sample_id"])
        if sample_id in base_ids or sample_id in dagger_ids:
            raise ValueError(f"duplicate DAgger sample id: {sample_id}")
        dagger_ids.append(sample_id)
    payload = {key: copy.deepcopy(value) for key, value in source.items()
               if key not in ("train", "val", "dagger_provenance")}
    payload["schema"] = SCHEMA
    # DAgger aggregates prior demonstrations with newly visited policy states.
    # Validation intentionally measures fit on the new states; it is not a
    # held-out generalization claim.
    payload["train"] = list(source["train"]) + list(dagger_rows)
    payload["val"] = list(dagger_rows)
    payload["dagger_provenance"] = {
        "schema": DAGGER_RECEIPT_SCHEMA,
        "iteration": iteration,
        "rollout_dir": str(Path(rollout_dir).resolve()),
        "oracle_policy": oracle_policy,
        "base_train_count": len(source["train"]),
        "aggregated_state_count": len(dagger_rows),
        "train_count": len(payload["train"]),
        "val_count": len(payload["val"]),
        "collection_policy": "current_actor_executed_state",
        "optimization": "supervised_backpropagation_not_reward_learning",
        "validation_scope": "same_aggregated_policy_states_not_generalization",
    }
    return payload
