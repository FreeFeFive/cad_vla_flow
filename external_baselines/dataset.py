"""Compact native CAD supervision without copying frozen Ours features.

Templates are memory mapped; only XYZ/normals, small target tensors and
provenance are materialized. The development split deliberately overlaps
training and must never be described as held-out evaluation.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from minimal_cad.language import encode_fixed_scale_text, fixed_text_for_row
from .native_codec import (ARGUMENT_MASK, COMMAND_NAMES, RepresentationError,
                           decode_sequence, encode_schema)


SCHEMA = "external_baselines.compact_native_dataset.v1"
DEFAULT_SOURCE = Path("/data1/LFM_data/cad_vla_flow_runs/"
                      "cad_autonomous_fusion360_native_multistep_all_20261006_v1")
TENSOR_FIELDS = ("commands", "parameters", "parameters_float", "parameter_mask", "padding_mask",
                 "current_points", "goal_points", "task_tokens", "normalization_center",
                 "normalization_scale")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_small(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _copy_small(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_small(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_small(item) for item in value)
    return copy.deepcopy(value)


def _scalar(value) -> float:
    return float(value.item() if isinstance(value, torch.Tensor) else value)


def compact_row(template: Mapping[str, Any], source_spec: Mapping[str, Any],
                language_contract: Mapping[str, Any], *, max_length: int = 60,
                max_parameters: int = 280, point_count: int = 512) -> dict[str, Any]:
    """One native edit label, retaining the original observation and hints.

    The hint is generated using exactly the original fixed-scale cache tool's
    function and its existing vocabulary. Its target conditioning is declared;
    it is not a newly invented prompt or an extra future-state observation.
    """
    observation, original_targets = template["observation"], template["targets"]
    metadata = template["metadata"]
    center = torch.as_tensor(observation["normalization_center"], dtype=torch.float32).reshape(3).clone()
    scale = _scalar(observation["normalization_scale"])
    if not torch.isfinite(center).all() or not scale > 0:
        raise ValueError("invalid template normalization frame")
    points = {}
    for prefix in ("current", "goal"):
        xyz, normals = observation[prefix + "_points"], observation[prefix + "_normals"]
        if xyz.shape != (point_count, 3) or normals.shape != (point_count, 3):
            raise ValueError(f"{prefix}: expected original [{point_count},3] points and normals")
        combined = torch.cat((xyz, normals), dim=-1).detach().cpu().float().clone()
        if not torch.isfinite(combined).all():
            raise ValueError(f"{prefix}: nonfinite point input")
        points[prefix + "_points"] = combined
    point_mask = observation.get("point_mask")
    if point_mask is not None and (point_mask.shape != (point_count,) or not point_mask.bool().all()):
        raise ValueError("padded point populations need an explicit point-mask-aware model adapter")
    targets = _copy_small(original_targets)
    schema = metadata.get("profile_schema_json")
    if not isinstance(schema, Mapping):
        raise ValueError("template is missing its original GT profile_schema_json")
    operation = source_spec["operations"][int(targets["operation"])]
    extent = source_spec["extent_types"][int(targets["extent"])]
    kwargs = dict(operation=operation, extent=extent, distance_mm=_scalar(targets["distance_mm"]),
                  center=center.numpy(), scale=scale, max_length=max_length)
    continuous = encode_schema(schema, **kwargs, quantize=False)
    if continuous.parameter_count > max_parameters:
        raise RepresentationError(f"native_parameter_capacity:{continuous.parameter_count}>{max_parameters}")
    # CPU codec checks are not a GT CAD-kernel success claim.
    decode_sequence(continuous.commands, continuous.parameters, center=center.numpy(),
                    scale=scale, quantized=False)
    native = encode_schema(schema, **kwargs, quantize=True)
    decode_sequence(native.commands, native.parameters, center=center.numpy(), scale=scale)
    text = fixed_text_for_row({"metadata": metadata, "targets": original_targets})
    existing_text = metadata.get("language_text")
    if existing_text is not None and existing_text != text:
        raise ValueError("existing language_text differs from original fixed-scale generation contract")
    ids, _ = encode_fixed_scale_text(text, language_contract["vocab"], int(language_contract["max_tokens"]))
    if len(ids) != 24 or len(language_contract["vocab"]) != 31:
        raise ValueError("this dataset adapter requires the existing 31-word, 24-token contract")
    # The original source_row embeds lengthy upstream dataset/config payloads.
    # Its source file and original sample ID remain in metadata/report receipts.
    copied_metadata = {key: _copy_small(value) for key, value in metadata.items()
                       if key not in ("source_row", "entities", "candidate_planes", "profile_curve_order")}
    copied_metadata["language_text"] = text
    copied_metadata["language_contract"] = copy.deepcopy(dict(language_contract))
    copied_metadata["native_representation"] = "DeepCAD_six_commands_sixteen_arguments_256_bins"
    commands = torch.from_numpy(native.commands.copy()).long()
    padding = torch.arange(max_length) >= native.length
    argument_mask = torch.from_numpy(ARGUMENT_MASK[native.commands].copy()).bool()
    argument_mask &= ~padding[:, None]
    return {"commands": commands, "parameters": torch.from_numpy(native.parameters.copy()).long(),
            "parameters_float": torch.from_numpy(continuous.parameters.copy()).float(),
            "parameter_mask": argument_mask, "padding_mask": padding,
            "length": int(native.length), "parameter_count": int(native.parameter_count),
            **points, "task_tokens": torch.tensor(ids, dtype=torch.long),
            "normalization_center": center, "normalization_scale": torch.tensor(scale, dtype=torch.float32),
            "metadata": copied_metadata, "targets": targets,
            "gt_schema": copied_metadata["profile_schema_json"]}


def collate_rows(rows: Sequence[Mapping[str, Any]], device=None) -> dict[str, Any]:
    """Stack model tensors; keep GT geometry/provenance outside model inputs."""
    if not rows:
        raise ValueError("cannot collate an empty native batch")
    result = {key: torch.stack([row[key] for row in rows]).to(device=device) for key in TENSOR_FIELDS}
    result["lengths"] = torch.tensor([row["length"] for row in rows], dtype=torch.long, device=device)
    result["parameter_counts"] = torch.tensor([row["parameter_count"] for row in rows], dtype=torch.long, device=device)
    for key in ("metadata", "targets", "gt_schema"):
        result[key] = [row[key] for row in rows]
    return result


def _row_receipt(row: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in TENSOR_FIELDS:
        tensor = row[key].contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    digest.update(json.dumps(row["gt_schema"], sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def build_compact_dataset(source: Path, output_dir: Path, *, train_limit: int = 32,
                          val_limit: int = 4, full: bool = False, max_length: int = 60,
                          max_parameters: int = 280, point_count: int = 512) -> dict[str, Any]:
    """Build a new dataset and audit. Existing outputs are never overwritten."""
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    if train_limit < 1 or val_limit < 0 or min(max_length, max_parameters, point_count) < 1:
        raise ValueError("positive training/capacity limits and nonnegative validation limit required")
    templates = source / "rollout_templates_full_v1"
    report_path = templates / "templates_report.json"
    index_path = source / "cache_sharded_aligned_zero2cad31_v1/cache_index.json"
    report = json.loads(report_path.read_text())
    index = json.loads(index_path.read_text())
    if report.get("status") != "COMPLETE" or index.get("status") != "COMPLETE":
        raise ValueError("source template/cache index is incomplete")
    if not report.get("native_next_preserved") or report.get("surrogate_substitution_used"):
        raise ValueError("source templates do not preserve native immediate-next supervision")
    language = index["language_contract"]
    declared = report["rows"]
    if len(declared) != int(report["train_count"]):
        raise ValueError("template report row count disagrees with train_count")
    selected = declared if full else declared[:train_limit]
    if not selected:
        raise ValueError("no declared training rows")
    for item in selected:
        path = templates / "rows" / f"{int(item['row']):04d}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
    started = time.monotonic()
    rows, exclusions, receipts = [], [], []
    for position, item in enumerate(selected):
        path = templates / "rows" / f"{int(item['row']):04d}.pt"
        # mmap avoids touching huge face/edge tensor storages; they are never
        # copied or included in the compact row or model input.
        template = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        identity = template["metadata"]["sample_id"]
        if identity != item["sample_id"]:
            raise ValueError(f"template identity disagrees with source report: {path}")
        try:
            row = compact_row(template, index["spec"], language, max_length=max_length,
                              max_parameters=max_parameters, point_count=point_count)
        except RepresentationError as error:
            exclusions.append({"row": int(item["row"]), "sample_id": identity,
                               "trajectory_id": item["trajectory_id"], "reason": str(error)})
        else:
            row["metadata"]["template_path"] = str(path)
            row["metadata"]["canonical_template_row"] = int(item["row"])
            rows.append(row)
            receipts.append({"row": int(item["row"]), "sample_id": identity,
                             "template_path": str(path), "template_size_bytes": path.stat().st_size,
                             "selected_content_sha256": _row_receipt(row),
                             "native_commands": row["length"], "native_parameters": row["parameter_count"]})
        del template
        if position == 0 or (position + 1) % 25 == 0 or position + 1 == len(selected):
            print(json.dumps({"event": "compact_native_row", "processed": position + 1,
                              "candidates": len(selected), "retained": len(rows),
                              "excluded": len(exclusions)}), flush=True)
    if not rows:
        raise ValueError(f"no compatible training rows; exclusions={exclusions}")
    validation = rows[:min(val_limit, len(rows))]
    canonical_trajectories = len({item["trajectory_id"] for item in declared})
    sources = {str(path): file_sha256(path) for path in
               (report_path, index_path, Path(__file__), Path(__file__).with_name("native_codec.py"),
                Path(__file__).parents[1] / "minimal_cad/language.py")}
    audit = {"schema": SCHEMA + ".audit", "status": "COMPLETE", "full_requested": full,
             "canonical_source_rows": len(declared), "candidate_rows": len(selected),
             "retained_train_rows": len(rows), "excluded_rows": len(exclusions),
             "exclusion_counts": dict(Counter(item["reason"].split(":")[0] for item in exclusions)),
             "exclusions": exclusions, "retained_receipts": receipts,
             "validation_rows": len(validation), "validation_source": "first_training_rows_overlap",
             "validation_is_held_out": False, "evaluation_scope": "seen_train_domain_diagnostic",
             "canonical_closedloop_trajectory_denominator": canonical_trajectories,
             "training_compatibility_filter_changes_closedloop_denominator": False,
             "gt_kernel_roundtrip_performed": False, "float_and_quantized_codec_decoded": True,
             "frozen_features_copied": False, "template_access": "torch_mmap_selected_tensor_copy_only",
             "template_full_file_hashes_recomputed": False, "selected_content_hashes_recorded": True,
             "language_generation": "original_fixed_text_for_row_and_existing_fixed_contract",
             "target_conditioned_language": True, "source_hashes": sources}
    spec = {"schema": SCHEMA + ".spec", "command_names": list(COMMAND_NAMES),
            "command_count": 6, "parameter_slots": 16, "parameter_bins": 256,
            "max_length": max_length, "max_parameters": max_parameters,
            "argument_mask": ARGUMENT_MASK.tolist(), "point_count": point_count, "point_channels": 6,
            "language_contract": copy.deepcopy(language),
            "operations": index["spec"]["operations"], "extent_types": index["spec"]["extent_types"],
            "point_coordinate_frame": "original_template_normalized_xyz_plus_world_normals",
            "world_coordinate_conversion": "world_mm=normalized_xyz*normalization_scale+normalization_center",
            "target_semantics": "native_immediate_next_action_with_fixed_final_goal_observation",
            "validation_scope": "overlapping_train_domain_only"}
    payload = {"schema": SCHEMA, "status": "COMPLETE", "spec": spec,
               "train": rows, "val": validation, "audit": audit}
    output_dir.mkdir(parents=True, exist_ok=False)
    destination = output_dir / "dataset.pt"
    with destination.open("xb") as stream:
        torch.save(payload, stream)
    # Compact readback checks shape/identity, not a model or CAD score.
    check = torch.load(destination, map_location="cpu", mmap=True, weights_only=False)
    if len(check["train"]) != len(rows) or len(check["val"]) != len(validation):
        raise RuntimeError("compact dataset readback count mismatch")
    audit["output"] = str(destination)
    audit["output_sha256"] = file_sha256(destination)
    audit["output_size_bytes"] = destination.stat().st_size
    audit["elapsed_seconds"] = time.monotonic() - started
    with (output_dir / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return audit
