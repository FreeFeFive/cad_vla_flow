"""Resumable, row-isolated wrapper for the authoritative Profile target builder.

Every row is built by :func:`cad_vla_flow.build_profile_targets.build_profile_targets`
inside an isolated attempt directory.  This module does not reproduce the
Fusion frame conversion, curve replacement, CAD tick quantization or strict
Profile compiler.  It only provides content-addressed assets, atomic row
records, failure quarantine and deterministic final manifests around that
existing authority.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from cad_foundation.training.train_cad_vla import load_config

from cad_vla_flow.build_profile_targets import (
    PROFILE_MANIFEST_SCHEMA,
    PROFILE_TARGET_SCHEMA,
    build_profile_targets,
)
from cad_vla_flow.cad_quantization import canonical_sha256
from cad_vla_flow.curve_contract import (
    configured_curve_replacement,
    configured_profile_curve_types,
)
from cad_vla_flow.export_strict_candidates import (
    ResumeFingerprintMismatch,
    _atomic_json,
    _row_content_payload,
    _sha256_file,
)
from cad_vla_flow.summary_hash import (
    summary_content_sha256,
    summary_hash_metadata,
    typed_finite_json_projection,
)


SCHEMA = "cad_vla_flow.resumable_profile_target_build.v1"
STATE_SCHEMA = "cad_vla_flow.resumable_profile_target_state.v1"
RECORD_SCHEMA = "cad_vla_flow.resumable_profile_target_record.v1"


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".target.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _configured_builder_contract(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    allowed_curve_types = configured_profile_curve_types(config)
    replacement = configured_curve_replacement(config)
    data_capacity = (config.get("data") or {}).get("profile_capacity") or {}
    model_capacity = ((config.get("model") or {}).get("profile_flow") or {}).get(
        "capacity"
    ) or {}
    data_max_curves = int(data_capacity.get("max_curves", 0))
    model_max_curves = int(model_capacity.get("max_curves", 0))
    if data_max_curves <= 0 or data_max_curves != model_max_curves:
        raise ValueError(
            "data/model max_curves must be equal and positive before Profile conversion"
        )
    return {
        "allowed_curve_types": allowed_curve_types,
        "replacement_config": replacement,
        "max_curves_per_loop": data_max_curves,
        "public": {
            "allowed_profile_curve_types": sorted(allowed_curve_types),
            "profile_curve_replacement": replacement.to_dict(),
            "max_curves_per_loop": data_max_curves,
        },
    }


def _invocation_payload(
    *,
    manifest: Path,
    fusion_root: Path,
    output_manifest: Path,
    asset_dir: Path,
    config: Path,
    source_dataset: str,
    source_split: str,
) -> dict[str, Any]:
    authoritative_module = Path(
        __import__("cad_vla_flow.build_profile_targets", fromlist=["__file__"]).__file__
    ).resolve()
    implementation = Path(__file__).resolve()
    payload = {
        "schema": STATE_SCHEMA,
        "source_manifest": manifest.as_posix(),
        "source_manifest_sha256": _sha256_file(manifest),
        "fusion_root": fusion_root.as_posix(),
        "output_manifest": output_manifest.as_posix(),
        "asset_dir": asset_dir.as_posix(),
        "config": config.as_posix(),
        "config_sha256": _sha256_file(config),
        "source_dataset": source_dataset,
        "source_split": source_split,
        "implementation_sha256": _sha256_file(implementation),
        "authoritative_builder_sha256": _sha256_file(authoritative_module),
        "profile_target_schema": PROFILE_TARGET_SCHEMA,
        "profile_manifest_schema": PROFILE_MANIFEST_SCHEMA,
    }
    return {**payload, "invocation_sha256": canonical_sha256(payload)}


def _record_path(record_dir: Path, row_index: int) -> Path:
    return record_dir / f"row_{row_index:012d}.json"


def _load_record(
    path: Path,
    *,
    row_content_sha256: str,
    decision_context_sha256: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or value.get("schema") != RECORD_SCHEMA:
        return None
    if value.get("row_content_sha256") != row_content_sha256:
        return None
    if value.get("decision_context_sha256") != decision_context_sha256:
        return None
    if value.get("outcome") not in {"prepared", "quarantined"}:
        return None
    return value if isinstance(value.get("payload"), dict) else None


def _source_identity(
    row: dict[str, Any], *, source_dataset: str, source_split: str
) -> dict[str, Any]:
    result = copy.deepcopy(row)
    for key, expected in (
        ("source_dataset", source_dataset),
        ("source_split", source_split),
    ):
        existing = result.get(key)
        if existing not in (None, "", expected):
            raise ValueError(
                f"{key} conflict: row={existing!r}, invocation={expected!r}"
            )
        result[key] = expected
    return result


def _quarantine(
    *,
    row_index: int,
    row: Mapping[str, Any] | None,
    source_dataset: str,
    source_split: str,
    source_content_sha256: str,
    stage: str,
    code: str,
    detail: str,
    exception: Exception | None = None,
) -> dict[str, Any]:
    transition_id = (
        str(row.get("transition_id") or row.get("sample_id") or row_index)
        if row is not None
        else f"source_row_{row_index}"
    )
    error: dict[str, Any] = {
        "stage": stage,
        "code": code,
        "detail": detail[:4000],
    }
    if exception is not None:
        error["exception_type"] = type(exception).__name__
        traceback_text = traceback.format_exc()
        if traceback_text.strip() != "NoneType: None":
            error["traceback_tail"] = traceback_text[-4000:]
    return {
        "schema": SCHEMA,
        "source_row_index": row_index,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "transition_id": transition_id,
        "source_content_sha256": source_content_sha256,
        "error": error,
    }


def _build_one_row(
    *,
    row: dict[str, Any],
    row_index: int,
    row_content_sha256: str,
    fusion_root: Path,
    asset_dir: Path,
    builder_contract: Mapping[str, Any],
    source_dataset: str,
    source_split: str,
) -> dict[str, Any]:
    normalized = _source_identity(
        row, source_dataset=source_dataset, source_split=source_split
    )
    transition_id = str(
        normalized.get("transition_id") or normalized.get("sample_id") or ""
    )
    if not transition_id:
        raise ValueError("transition_id/sample_id is missing")
    with tempfile.TemporaryDirectory(prefix="cad_vla_profile_target_row_") as temporary:
        attempt_root = Path(temporary)
        input_manifest = attempt_root / "input.jsonl"
        attempt_manifest = attempt_root / "prepared.jsonl"
        attempt_assets = attempt_root / "assets"
        input_manifest.write_text(
            json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        summary = build_profile_targets(
            input_manifest,
            fusion_root,
            attempt_manifest,
            attempt_assets,
            allowed_curve_types=builder_contract["allowed_curve_types"],
            replacement_config=builder_contract["replacement_config"],
            max_curves_per_loop=int(builder_contract["max_curves_per_loop"]),
        )
        prepared_lines = [
            line
            for line in attempt_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(prepared_lines) != 1 or int(summary.get("rows", 0)) != 1:
            raise RuntimeError(
                "authoritative Profile target builder did not emit exactly one row"
            )
        prepared = json.loads(prepared_lines[0])
        temporary_asset = Path(str(prepared.get("profile_target_path") or ""))
        if not temporary_asset.is_file():
            raise RuntimeError(
                "authoritative builder did not emit a Profile target asset"
            )
        asset_bytes = temporary_asset.read_bytes()
        asset_payload = json.loads(asset_bytes.decode("utf-8"))
        if asset_payload.get("schema") != PROFILE_TARGET_SCHEMA:
            raise RuntimeError("authoritative builder emitted the wrong target schema")
        if str(asset_payload.get("transition_id") or "") != transition_id:
            raise RuntimeError("authoritative target transition_id changed")
        asset_sha256 = hashlib.sha256(asset_bytes).hexdigest()
        final_asset = (
            asset_dir / row_content_sha256[:2] / f"{row_content_sha256}.profile.json"
        )
        if final_asset.is_file():
            if _sha256_file(final_asset) != asset_sha256:
                raise RuntimeError(
                    "content-addressed Profile target exists with different bytes: "
                    f"{final_asset}"
                )
        else:
            _atomic_write_bytes(final_asset, asset_bytes)
        prepared["profile_target_path"] = final_asset.resolve().as_posix()
        prepared["profile_target_sha256"] = asset_sha256
        prepared["profile_target_build"] = {
            "schema": SCHEMA,
            "source_row_index": row_index,
            "source_dataset": source_dataset,
            "source_split": source_split,
            "source_content_sha256": row_content_sha256,
            "authoritative_builder": (
                "cad_vla_flow.build_profile_targets.build_profile_targets"
            ),
            "profile_target_sha256": asset_sha256,
        }
        return prepared


def _commit_outputs(
    *,
    record_dir: Path,
    row_count: int,
    output_manifest: Path,
    quarantine_manifest: Path,
) -> dict[str, Any]:
    prepared_descriptor, prepared_name = tempfile.mkstemp(
        prefix=f".{output_manifest.name}.",
        suffix=".tmp",
        dir=output_manifest.parent,
    )
    quarantine_descriptor, quarantine_name = tempfile.mkstemp(
        prefix=f".{quarantine_manifest.name}.",
        suffix=".tmp",
        dir=quarantine_manifest.parent,
    )
    prepared_temporary = Path(prepared_name)
    quarantine_temporary = Path(quarantine_name)
    prepared_count = 0
    quarantined_count = 0
    rejection_reasons: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    curve_types: Counter[str] = Counter()
    try:
        with (
            os.fdopen(
                prepared_descriptor, "w", encoding="utf-8", newline="\n"
            ) as prepared_stream,
            os.fdopen(
                quarantine_descriptor, "w", encoding="utf-8", newline="\n"
            ) as quarantine_stream,
        ):
            for row_index in range(row_count):
                record = json.loads(
                    _record_path(record_dir, row_index).read_text(encoding="utf-8")
                )
                payload = record["payload"]
                line = (
                    json.dumps(
                        payload,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
                if record["outcome"] == "prepared":
                    prepared_stream.write(line)
                    prepared_count += 1
                    statistics = payload.get("profile_target_statistics") or {}
                    totals["profiles"] += int(statistics.get("profile_count", 0))
                    totals["loops"] += int(statistics.get("loop_count", 0))
                    totals["curves"] += int(statistics.get("curve_count", 0))
                    for curve_type, count in (
                        statistics.get("curve_types") or {}
                    ).items():
                        curve_types[str(curve_type)] += int(count)
                elif record["outcome"] == "quarantined":
                    quarantine_stream.write(line)
                    quarantined_count += 1
                    error = payload.get("error") or {}
                    rejection_reasons[str(error.get("code") or "unknown")] += 1
                else:
                    raise RuntimeError(
                        f"invalid Profile target record outcome: {record['outcome']!r}"
                    )
            for stream in (prepared_stream, quarantine_stream):
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(prepared_temporary, output_manifest)
        os.replace(quarantine_temporary, quarantine_manifest)
    finally:
        for temporary in (prepared_temporary, quarantine_temporary):
            if temporary.exists():
                temporary.unlink()
    return {
        "prepared_rows": prepared_count,
        "quarantined_rows": quarantined_count,
        "totals": dict(sorted(totals.items())),
        "observed_curve_types": dict(sorted(curve_types.items())),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
    }


def build_profile_targets_resumable(
    *,
    manifest: Path,
    fusion_root: Path,
    output_manifest: Path,
    asset_dir: Path,
    config: Path,
    source_dataset: str,
    source_split: str,
    resume: bool = True,
) -> dict[str, Any]:
    manifest = manifest.resolve()
    fusion_root = fusion_root.resolve()
    output_manifest = output_manifest.resolve()
    asset_dir = asset_dir.resolve()
    config = config.resolve()
    source_dataset = str(source_dataset).strip()
    source_split = str(source_split).strip()
    if not source_dataset or not source_split:
        raise ValueError("source_dataset and source_split must be non-empty")
    for path in (manifest, config):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not fusion_root.is_dir():
        raise FileNotFoundError(fusion_root)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)
    quarantine_manifest = output_manifest.with_suffix(".quarantine.jsonl")
    summary_path = output_manifest.with_suffix(".summary.json")
    state_path = output_manifest.with_suffix(".state.json")
    record_dir = output_manifest.parent / f".{output_manifest.name}.records"
    invocation = _invocation_payload(
        manifest=manifest,
        fusion_root=fusion_root,
        output_manifest=output_manifest,
        asset_dir=asset_dir,
        config=config,
        source_dataset=source_dataset,
        source_split=source_split,
    )
    if state_path.exists():
        if not resume:
            raise FileExistsError(f"Profile target state already exists: {state_path}")
        existing = json.loads(state_path.read_text(encoding="utf-8"))
        if existing.get("invocation_sha256") != invocation["invocation_sha256"]:
            raise ResumeFingerprintMismatch(
                "Profile target build invocation changed; use a new output manifest"
            )
    else:
        occupied = [
            path
            for path in (output_manifest, quarantine_manifest, summary_path)
            if path.exists()
        ]
        if occupied:
            raise FileExistsError(
                "Profile target outputs exist without matching state: "
                + ", ".join(path.as_posix() for path in occupied)
            )
        _atomic_json(state_path, invocation)
    record_dir.mkdir(parents=True, exist_ok=True)
    builder_contract = _configured_builder_contract(config)
    # Validate report-only diagnostic floats before publishing manifests.
    typed_finite_json_projection(builder_contract["public"])
    file_hash_cache: dict[str, str] = {}
    seen_transitions: set[str] = set()
    source_rows = 0
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        for physical_line, line_with_newline in enumerate(stream, start=1):
            if not line_with_newline.strip():
                continue
            row_index = source_rows
            source_rows += 1
            raw_line = line_with_newline.rstrip("\r\n")
            row: dict[str, Any] | None = None
            parse_error: Exception | None = None
            try:
                value = json.loads(raw_line)
                if not isinstance(value, dict):
                    raise TypeError("manifest row is not an object")
                row = value
            except (json.JSONDecodeError, TypeError) as exc:
                parse_error = exc
            content = _row_content_payload(
                raw_line=raw_line,
                parsed_row=row,
                manifest_parent=manifest.parent,
                fusion_root=fusion_root,
                source_dataset=source_dataset,
                source_split=source_split,
                invocation_sha256=invocation["invocation_sha256"],
                file_hash_cache=file_hash_cache,
            )
            decision_context_sha256 = canonical_sha256(
                {"prepared_transition_ids": sorted(seen_transitions)}
            )
            path = _record_path(record_dir, row_index)
            record = _load_record(
                path,
                row_content_sha256=content["row_content_sha256"],
                decision_context_sha256=decision_context_sha256,
            )
            if record is not None and record["outcome"] == "prepared":
                cached_prepared = record["payload"]
                cached_target = Path(
                    str(cached_prepared.get("profile_target_path") or "")
                )
                if not cached_target.is_file() or _sha256_file(
                    cached_target
                ) != cached_prepared.get("profile_target_sha256"):
                    record = None
            if record is None:
                if parse_error is not None:
                    payload = _quarantine(
                        row_index=row_index,
                        row=None,
                        source_dataset=source_dataset,
                        source_split=source_split,
                        source_content_sha256=content["row_content_sha256"],
                        stage="manifest_parse",
                        code=type(parse_error).__name__,
                        detail=f"physical line {physical_line}: {parse_error}",
                        exception=parse_error,
                    )
                    outcome = "quarantined"
                else:
                    assert row is not None
                    try:
                        transition_id = str(
                            row.get("transition_id") or row.get("sample_id") or ""
                        )
                        if not transition_id:
                            raise ValueError("transition_id/sample_id is missing")
                        if transition_id in seen_transitions:
                            raise ValueError(
                                f"duplicate transition_id: {transition_id}"
                            )
                        payload = _build_one_row(
                            row=row,
                            row_index=row_index,
                            row_content_sha256=content["row_content_sha256"],
                            fusion_root=fusion_root,
                            asset_dir=asset_dir,
                            builder_contract=builder_contract,
                            source_dataset=source_dataset,
                            source_split=source_split,
                        )
                        outcome = "prepared"
                    except Exception as exc:
                        payload = _quarantine(
                            row_index=row_index,
                            row=row,
                            source_dataset=source_dataset,
                            source_split=source_split,
                            source_content_sha256=content["row_content_sha256"],
                            stage="profile_target_build",
                            code=f"{type(exc).__name__}",
                            detail=str(exc),
                            exception=exc,
                        )
                        outcome = "quarantined"
                record = {
                    "schema": RECORD_SCHEMA,
                    "source_row_index": row_index,
                    "row_content_sha256": content["row_content_sha256"],
                    "decision_context_sha256": decision_context_sha256,
                    "outcome": outcome,
                    "payload": payload,
                }
                _atomic_json(path, record)
            if record["outcome"] == "prepared":
                prepared = record["payload"]
                transition_id = str(
                    prepared.get("transition_id") or prepared.get("sample_id") or ""
                )
                if not transition_id or transition_id in seen_transitions:
                    raise RuntimeError(
                        "cached Profile target record violates transition uniqueness: "
                        f"{transition_id!r}"
                    )
                seen_transitions.add(transition_id)

    stale_records = sum(
        1
        for path in record_dir.glob("row_*.json")
        if int(path.stem.rsplit("_", 1)[-1]) >= source_rows
    )
    output_statistics = _commit_outputs(
        record_dir=record_dir,
        row_count=source_rows,
        output_manifest=output_manifest,
        quarantine_manifest=quarantine_manifest,
    )
    prepared_count = int(output_statistics["prepared_rows"])
    quarantine_count = int(output_statistics["quarantined_rows"])
    status = (
        "PASS"
        if quarantine_count == 0
        else ("PARTIAL" if prepared_count > 0 else "FAIL")
    )
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "status": status,
        "source_manifest": manifest.as_posix(),
        "source_dataset": source_dataset,
        "source_split": source_split,
        "input_rows": source_rows,
        "output_manifest": output_manifest.as_posix(),
        "output_manifest_sha256": _sha256_file(output_manifest),
        "quarantine_manifest": quarantine_manifest.as_posix(),
        "quarantine_manifest_sha256": _sha256_file(quarantine_manifest),
        "asset_dir": asset_dir.as_posix(),
        "invocation_sha256": invocation["invocation_sha256"],
        "input_fingerprints": invocation,
        "all_rows_prepared": quarantine_count == 0,
        "stale_resume_record_count": stale_records,
        "failure_isolation_enabled": True,
        "content_addressed_assets": True,
        "contract_relaxation_used": False,
        "sample_drop_allowed": False,
        **summary_hash_metadata(),
        **builder_contract["public"],
        **output_statistics,
    }
    summary["summary_content_sha256"] = summary_content_sha256(summary)
    _atomic_json(summary_path, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-dataset", required=True)
    parser.add_argument("--source-split", required=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_profile_targets_resumable(
        manifest=args.manifest,
        fusion_root=args.fusion_root,
        output_manifest=args.output_manifest,
        asset_dir=args.asset_dir,
        config=args.config,
        source_dataset=args.source_dataset,
        source_split=args.source_split,
        resume=args.resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
