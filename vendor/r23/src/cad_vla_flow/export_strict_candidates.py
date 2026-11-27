"""Export every row that satisfies the authoritative Profile pilot contract.

This module intentionally does *not* select a fixed-size pilot.  It delegates
all row-level geometry, adapter, pointer, distance-FSQ and executable Profile
checks to :func:`cad_vla_flow.select_pilot_samples._strict_candidate_from_row`
and merely adds a resumable, content-addressed export ledger around it.

The public outputs are committed atomically only after the complete source
manifest has been visited:

``accepted.jsonl``
    Every strict candidate, in source row order.
``quarantine.jsonl``
    Every rejected or malformed source row with an explicit stage/code/detail.
``summary.json``
    Contract fingerprints, counts and content hashes for the two manifests.

Interrupted work is resumed from one atomic record per source row.  A resume
record is reused only when the canonical row, all discoverable referenced
files, the reconstruction JSON and the accepted-transition prefix are
unchanged.  A changed manifest/config/vocabulary requires a fresh output
directory instead of silently mixing two dataset builds.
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
from typing import Any, Iterable, Mapping

from cad_vla_flow.action_contract import ACTION_CONTRACT_SCHEMA
from cad_vla_flow.cad_quantization import canonical_sha256
from cad_vla_flow.fusion_profile_frame import (
    FUSION_PROFILE_COORDINATE_CONTRACT,
    FUSION_PROFILE_COORDINATE_CONTRACT_SHA256,
)
from cad_vla_flow.profile_schema import (
    PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT,
    PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256,
)
from cad_vla_flow.select_pilot_samples import (
    Candidate,
    CandidateRejected,
    ValidationContext,
    _build_validation_context,
    _strict_candidate_from_row,
)
from cad_vla_flow.summary_hash import (
    summary_content_sha256,
    summary_hash_metadata,
    typed_finite_json_projection,
)


SCHEMA = "cad_vla_flow.strict_candidate_export.v1"
STATE_SCHEMA = "cad_vla_flow.strict_candidate_export_state.v1"
RECORD_SCHEMA = "cad_vla_flow.strict_candidate_export_record.v1"
ACCEPTED_NAME = "accepted.jsonl"
QUARANTINE_NAME = "quarantine.jsonl"
SUMMARY_NAME = "summary.json"
STATE_NAME = "run_state.json"
RECORD_DIRECTORY_NAME = ".strict_candidate_records"


class ResumeFingerprintMismatch(RuntimeError):
    """Existing output state belongs to a different immutable invocation."""


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_file(path: Path, *, cache: dict[str, str] | None = None) -> str:
    resolved = path.resolve()
    key = resolved.as_posix()
    if cache is not None and key in cache:
        return cache[key]
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    result = digest.hexdigest()
    if cache is not None:
        cache[key] = result
    return result


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(
            dict(payload),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
    )


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    _atomic_write_text(
        path,
        "".join(
            json.dumps(
                dict(row),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
            for row in rows
        ),
    )


def _normalized_source(value: str, *, name: str) -> str:
    result = str(value).strip()
    if not result:
        raise ValueError(f"{name} must be non-empty")
    if any(character in result for character in "\r\n\x00"):
        raise ValueError(f"{name} contains a forbidden control character")
    return result


def _invocation_payload(
    *,
    manifest: Path,
    vocab: Path,
    config: Path,
    fusion_root: Path,
    source_dataset: str,
    source_split: str,
) -> dict[str, Any]:
    implementation = Path(__file__).resolve()
    validator = Path(
        __import__(
            "cad_vla_flow.select_pilot_samples",
            fromlist=["__file__"],
        ).__file__
    ).resolve()
    payload = {
        "schema": STATE_SCHEMA,
        "manifest": manifest.as_posix(),
        "manifest_sha256": _sha256_file(manifest),
        "vocab": vocab.as_posix(),
        "vocab_sha256": _sha256_file(vocab),
        "config": config.as_posix(),
        "config_sha256": _sha256_file(config),
        "fusion_root": fusion_root.as_posix(),
        "source_dataset": source_dataset,
        "source_split": source_split,
        "implementation_sha256": _sha256_file(implementation),
        "authoritative_validator_sha256": _sha256_file(validator),
        "action_contract_schema": ACTION_CONTRACT_SCHEMA,
        "fusion_profile_coordinate_contract_sha256": (
            FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
        ),
        "profile_representation_sha256": (PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256),
    }
    return {**payload, "invocation_sha256": canonical_sha256(payload)}


def _path_candidates(
    raw: str,
    *,
    manifest_parent: Path,
    fusion_root: Path,
) -> list[Path]:
    path = Path(raw)
    if path.is_absolute():
        return [path]
    return [manifest_parent / path, fusion_root / path]


def _referenced_paths(
    value: object,
    *,
    manifest_parent: Path,
    fusion_root: Path,
    parent_key: str = "",
) -> list[Path]:
    result: list[Path] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            result.extend(
                _referenced_paths(
                    child,
                    manifest_parent=manifest_parent,
                    fusion_root=fusion_root,
                    parent_key=key_text,
                )
            )
    elif isinstance(value, (list, tuple)):
        for child in value:
            result.extend(
                _referenced_paths(
                    child,
                    manifest_parent=manifest_parent,
                    fusion_root=fusion_root,
                    parent_key=parent_key,
                )
            )
    elif isinstance(value, str) and (
        parent_key == "path"
        or parent_key.endswith("_path")
        or parent_key.endswith("_file")
    ):
        for candidate in _path_candidates(
            value,
            manifest_parent=manifest_parent,
            fusion_root=fusion_root,
        ):
            if candidate.is_file():
                result.append(candidate.resolve())
                break
    return result


def _row_content_payload(
    *,
    raw_line: str,
    parsed_row: Mapping[str, Any] | None,
    manifest_parent: Path,
    fusion_root: Path,
    source_dataset: str,
    source_split: str,
    invocation_sha256: str,
    file_hash_cache: dict[str, str],
) -> dict[str, Any]:
    dependency_paths: set[Path] = set()
    if parsed_row is not None:
        dependency_paths.update(
            _referenced_paths(
                parsed_row,
                manifest_parent=manifest_parent,
                fusion_root=fusion_root,
            )
        )
        design_id = str(parsed_row.get("design_id") or "")
        if design_id:
            reconstruction_root = (
                fusion_root
                if fusion_root.name == "reconstruction"
                else fusion_root / "reconstruction"
            )
            dependency_paths.add((reconstruction_root / f"{design_id}.json").resolve())
    dependencies: list[dict[str, Any]] = []
    for path in sorted(dependency_paths, key=lambda item: item.as_posix()):
        if path.is_file():
            dependencies.append(
                {
                    "path": path.as_posix(),
                    "sha256": _sha256_file(path, cache=file_hash_cache),
                }
            )
        else:
            dependencies.append({"path": path.as_posix(), "missing": True})
    payload: dict[str, Any] = {
        "invocation_sha256": invocation_sha256,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "raw_line_sha256": hashlib.sha256(raw_line.encode("utf-8")).hexdigest(),
        "dependencies": dependencies,
    }
    if parsed_row is not None:
        payload["canonical_row_sha256"] = hashlib.sha256(
            _canonical_json_bytes(parsed_row)
        ).hexdigest()
    return {**payload, "row_content_sha256": canonical_sha256(payload)}


def _candidate_export_metadata(
    candidate: Candidate,
    *,
    row_content_sha256: str,
    source_dataset: str,
    source_split: str,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "source_row_index": candidate.row_index,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "source_content_sha256": row_content_sha256,
        "strict_contract_passed": True,
        "candidate": candidate.public_record(),
    }


def _accepted_row(
    candidate: Candidate,
    *,
    row_content_sha256: str,
    source_dataset: str,
    source_split: str,
) -> dict[str, Any]:
    row = copy.deepcopy(candidate.row)
    for key, expected in (
        ("source_dataset", source_dataset),
        ("source_split", source_split),
    ):
        existing = row.get(key)
        if existing not in (None, "", expected):
            raise CandidateRejected(
                f"conflicting_{key}",
                f"row declares {existing!r}, exporter declares {expected!r}",
            )
        row[key] = expected
    row["strict_candidate_export"] = _candidate_export_metadata(
        candidate,
        row_content_sha256=row_content_sha256,
        source_dataset=source_dataset,
        source_split=source_split,
    )
    return row


def _transition_label(row: Mapping[str, Any] | None, row_index: int) -> str:
    if row is None:
        return f"source_row_{row_index}"
    return str(
        row.get("transition_id") or row.get("sample_id") or f"source_row_{row_index}"
    )


def _quarantine_record(
    *,
    row_index: int,
    row: Mapping[str, Any] | None,
    row_content_sha256: str,
    source_dataset: str,
    source_split: str,
    stage: str,
    code: str,
    detail: str,
    raw_line_sha256: str,
    exception_type: str | None = None,
    traceback_tail: str | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {
        "stage": str(stage),
        "code": str(code),
        "detail": str(detail)[:4000],
    }
    if exception_type:
        error["exception_type"] = exception_type
    if traceback_tail:
        error["traceback_tail"] = traceback_tail[-4000:]
    return {
        "schema": SCHEMA,
        "source_row_index": int(row_index),
        "source_dataset": source_dataset,
        "source_split": source_split,
        "transition_id": _transition_label(row, row_index),
        "source_content_sha256": row_content_sha256,
        "raw_line_sha256": raw_line_sha256,
        "error": error,
    }


def _record_path(record_directory: Path, row_index: int) -> Path:
    return record_directory / f"row_{row_index:012d}.json"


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
    outcome = value.get("outcome")
    if outcome not in {"accepted", "quarantined"}:
        return None
    payload = value.get("payload")
    return value if isinstance(payload, dict) else None


def _context_summary(context: ValidationContext) -> dict[str, Any]:
    distance_fsq = context.distance_fsq
    execution = context.parameter_execution_contract
    replacement = context.curve_replacement
    return {
        "fusion_profile_coordinate_contract": FUSION_PROFILE_COORDINATE_CONTRACT,
        "fusion_profile_coordinate_contract_sha256": (
            FUSION_PROFILE_COORDINATE_CONTRACT_SHA256
        ),
        "profile_representation_contract": (
            PROFILE_SHARED_VERTEX_REPRESENTATION_CONTRACT
        ),
        "profile_representation_sha256": (PROFILE_SHARED_VERTEX_REPRESENTATION_SHA256),
        "ordered_magnitude_fsq": distance_fsq.to_dict(),
        "ordered_magnitude_fsq_sha256": distance_fsq.contract_sha256,
        "parameter_execution_contract": execution.to_dict(),
        "parameter_execution_contract_sha256": execution.contract_sha256,
        "allowed_profile_curve_types": sorted(context.allowed_profile_curves),
        "profile_curve_replacement": replacement.to_dict(),
        "strict_profile_scope": context.profile_scope.to_dict(),
    }


def _distribution_from_counters(
    operation: Counter[str],
    pointer: Counter[str],
    sign: Counter[str],
    code: Counter[str],
) -> dict[str, dict[str, int]]:
    return {
        "operation": dict(sorted(operation.items())),
        "pointer": dict(sorted(pointer.items())),
        "distance_sign": dict(sorted(sign.items())),
        "distance_code": dict(sorted(code.items(), key=lambda item: item[0])),
    }


def _commit_record_outputs(
    *,
    record_directory: Path,
    row_count: int,
    accepted_path: Path,
    quarantine_path: Path,
) -> dict[str, Any]:
    """Stream the row ledger into bounded-memory, atomically replaced outputs."""

    accepted_descriptor, accepted_temporary_name = tempfile.mkstemp(
        prefix=f".{accepted_path.name}.", suffix=".tmp", dir=accepted_path.parent
    )
    quarantine_descriptor, quarantine_temporary_name = tempfile.mkstemp(
        prefix=f".{quarantine_path.name}.",
        suffix=".tmp",
        dir=quarantine_path.parent,
    )
    accepted_temporary = Path(accepted_temporary_name)
    quarantine_temporary = Path(quarantine_temporary_name)
    accepted_count = 0
    quarantine_count = 0
    rejection_reasons: Counter[str] = Counter()
    rejection_stages: Counter[str] = Counter()
    operation: Counter[str] = Counter()
    pointer: Counter[str] = Counter()
    sign: Counter[str] = Counter()
    code: Counter[str] = Counter()
    try:
        with (
            os.fdopen(
                accepted_descriptor, "w", encoding="utf-8", newline="\n"
            ) as accepted_stream,
            os.fdopen(
                quarantine_descriptor, "w", encoding="utf-8", newline="\n"
            ) as quarantine_stream,
        ):
            for row_index in range(row_count):
                record_path = _record_path(record_directory, row_index)
                record = json.loads(record_path.read_text(encoding="utf-8"))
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
                if record["outcome"] == "accepted":
                    accepted_stream.write(line)
                    accepted_count += 1
                    metadata = payload.get("strict_candidate_export") or {}
                    candidate = metadata.get("candidate") or {}
                    operation[str(candidate.get("operation") or "unknown")] += 1
                    pointer[str(candidate.get("pointer_bucket") or "unknown")] += 1
                    sign[str(candidate.get("distance_sign") or "unknown")] += 1
                    code[str(candidate.get("distance_code") or "unknown")] += 1
                elif record["outcome"] == "quarantined":
                    quarantine_stream.write(line)
                    quarantine_count += 1
                    error = payload.get("error") or {}
                    rejection_reasons[str(error.get("code") or "unknown")] += 1
                    rejection_stages[str(error.get("stage") or "unknown")] += 1
                else:
                    raise RuntimeError(
                        f"invalid strict-export outcome in {record_path}: "
                        f"{record.get('outcome')!r}"
                    )
            for stream in (accepted_stream, quarantine_stream):
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(accepted_temporary, accepted_path)
        os.replace(quarantine_temporary, quarantine_path)
    finally:
        for temporary in (accepted_temporary, quarantine_temporary):
            if temporary.exists():
                temporary.unlink()
    return {
        "accepted_rows": accepted_count,
        "quarantined_rows": quarantine_count,
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "rejection_stages": dict(sorted(rejection_stages.items())),
        "accepted_distribution": _distribution_from_counters(
            operation, pointer, sign, code
        ),
    }


def export_strict_candidates(
    *,
    manifest: Path,
    vocab: Path,
    config: Path,
    fusion_root: Path,
    output_dir: Path,
    source_dataset: str,
    source_split: str,
    resume: bool = True,
) -> dict[str, Any]:
    """Validate all source rows and atomically export the complete strict set."""

    manifest = manifest.resolve()
    vocab = vocab.resolve()
    config = config.resolve()
    fusion_root = fusion_root.resolve()
    output_dir = output_dir.resolve()
    source_dataset = _normalized_source(source_dataset, name="source_dataset")
    source_split = _normalized_source(source_split, name="source_split")
    for path in (manifest, vocab, config):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not fusion_root.is_dir():
        raise FileNotFoundError(fusion_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    accepted_path = output_dir / ACCEPTED_NAME
    quarantine_path = output_dir / QUARANTINE_NAME
    summary_path = output_dir / SUMMARY_NAME
    state_path = output_dir / STATE_NAME
    record_directory = output_dir / RECORD_DIRECTORY_NAME
    public_paths = (accepted_path, quarantine_path, summary_path)

    invocation = _invocation_payload(
        manifest=manifest,
        vocab=vocab,
        config=config,
        fusion_root=fusion_root,
        source_dataset=source_dataset,
        source_split=source_split,
    )
    if state_path.exists():
        if not resume:
            raise FileExistsError(
                f"strict export state already exists: {state_path}; use a new output dir"
            )
        existing = json.loads(state_path.read_text(encoding="utf-8"))
        if existing.get("invocation_sha256") != invocation["invocation_sha256"]:
            raise ResumeFingerprintMismatch(
                "strict export invocation changed; refusing to mix manifests, "
                "configuration, vocabulary, validator or source identity in "
                f"{output_dir}. Use a new output directory."
            )
    else:
        occupied = [path for path in public_paths if path.exists()]
        if occupied:
            raise FileExistsError(
                "public strict-export outputs exist without run_state.json: "
                + ", ".join(path.as_posix() for path in occupied)
            )
        _atomic_json(state_path, invocation)
    record_directory.mkdir(parents=True, exist_ok=True)

    context = _build_validation_context(config_path=config, vocab_path=vocab)
    context_summary = _context_summary(context)
    # Validate all diagnostic values before accepted/quarantine manifests can
    # be published. CAD tick payload hashing remains strictly float-free.
    typed_finite_json_projection(context_summary)
    seen_transitions: set[str] = set()
    file_hash_cache: dict[str, str] = {}
    design_cache: dict[str, dict[str, Any]] = {}
    source_nonempty_rows = 0

    with tempfile.TemporaryDirectory(prefix="cad_vla_strict_export_") as temporary:
        candidate_manifest = Path(temporary) / "candidate.jsonl"
        with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
            for physical_line_index, raw_line_with_newline in enumerate(stream):
                if not raw_line_with_newline.strip():
                    continue
                row_index = source_nonempty_rows
                source_nonempty_rows += 1
                raw_line = raw_line_with_newline.rstrip("\r\n")
                parsed_row: dict[str, Any] | None = None
                parse_error: Exception | None = None
                try:
                    value = json.loads(raw_line)
                    if not isinstance(value, dict):
                        raise TypeError("JSONL row is not an object")
                    parsed_row = value
                except (json.JSONDecodeError, TypeError) as exc:
                    parse_error = exc

                row_content = _row_content_payload(
                    raw_line=raw_line,
                    parsed_row=parsed_row,
                    manifest_parent=manifest.parent,
                    fusion_root=fusion_root,
                    source_dataset=source_dataset,
                    source_split=source_split,
                    invocation_sha256=invocation["invocation_sha256"],
                    file_hash_cache=file_hash_cache,
                )
                accepted_prefix = canonical_sha256(
                    {
                        "accepted_transition_ids": sorted(seen_transitions),
                    }
                )
                record_path = _record_path(record_directory, row_index)
                record = _load_record(
                    record_path,
                    row_content_sha256=row_content["row_content_sha256"],
                    decision_context_sha256=accepted_prefix,
                )

                if record is None:
                    if parse_error is not None:
                        payload = _quarantine_record(
                            row_index=row_index,
                            row=None,
                            row_content_sha256=row_content["row_content_sha256"],
                            source_dataset=source_dataset,
                            source_split=source_split,
                            stage="manifest_parse",
                            code=type(parse_error).__name__,
                            detail=(
                                f"physical line {physical_line_index + 1}: {parse_error}"
                            ),
                            raw_line_sha256=row_content["raw_line_sha256"],
                            exception_type=type(parse_error).__name__,
                        )
                        outcome = "quarantined"
                    else:
                        assert parsed_row is not None
                        try:
                            candidate = _strict_candidate_from_row(
                                parsed_row,
                                row_index=row_index,
                                context=context,
                                fusion_root=fusion_root,
                                candidate_manifest=candidate_manifest,
                                design_cache=design_cache,
                            )
                            if candidate.transition_id in seen_transitions:
                                raise CandidateRejected("duplicate_transition_id")
                            payload = _accepted_row(
                                candidate,
                                row_content_sha256=row_content["row_content_sha256"],
                                source_dataset=source_dataset,
                                source_split=source_split,
                            )
                            outcome = "accepted"
                        except CandidateRejected as exc:
                            payload = _quarantine_record(
                                row_index=row_index,
                                row=parsed_row,
                                row_content_sha256=row_content["row_content_sha256"],
                                source_dataset=source_dataset,
                                source_split=source_split,
                                stage="strict_candidate_validation",
                                code=exc.reason,
                                detail=exc.detail or exc.reason,
                                raw_line_sha256=row_content["raw_line_sha256"],
                                exception_type=type(exc).__name__,
                            )
                            outcome = "quarantined"
                        except Exception as exc:  # isolated and auditable by design
                            payload = _quarantine_record(
                                row_index=row_index,
                                row=parsed_row,
                                row_content_sha256=row_content["row_content_sha256"],
                                source_dataset=source_dataset,
                                source_split=source_split,
                                stage="strict_candidate_internal",
                                code=f"unexpected_{type(exc).__name__}",
                                detail=str(exc),
                                raw_line_sha256=row_content["raw_line_sha256"],
                                exception_type=type(exc).__name__,
                                traceback_tail=traceback.format_exc(),
                            )
                            outcome = "quarantined"
                    record = {
                        "schema": RECORD_SCHEMA,
                        "source_row_index": row_index,
                        "row_content_sha256": row_content["row_content_sha256"],
                        "decision_context_sha256": accepted_prefix,
                        "outcome": outcome,
                        "payload": payload,
                    }
                    _atomic_json(record_path, record)

                payload = record["payload"]
                if record["outcome"] == "accepted":
                    transition_id = str(
                        payload.get("transition_id") or payload.get("sample_id") or ""
                    )
                    if not transition_id or transition_id in seen_transitions:
                        raise RuntimeError(
                            "cached strict-export record violates transition uniqueness: "
                            f"row={row_index}, transition={transition_id!r}"
                        )
                    seen_transitions.add(transition_id)
                elif record["outcome"] != "quarantined":
                    raise RuntimeError(
                        f"invalid cached strict-export outcome: {record['outcome']!r}"
                    )

    # Stale records from a former interrupted attempt with more rows may not
    # influence the result, but are reported rather than silently interpreted.
    stale_record_count = sum(
        1
        for path in record_directory.glob("row_*.json")
        if int(path.stem.rsplit("_", 1)[-1]) >= source_nonempty_rows
    )
    output_statistics = _commit_record_outputs(
        record_directory=record_directory,
        row_count=source_nonempty_rows,
        accepted_path=accepted_path,
        quarantine_path=quarantine_path,
    )
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "PASS",
        "source_manifest": manifest.as_posix(),
        "source_dataset": source_dataset,
        "source_split": source_split,
        "invocation_sha256": invocation["invocation_sha256"],
        "input_fingerprints": invocation,
        "rows_scanned": source_nonempty_rows,
        "accepted_manifest": accepted_path.as_posix(),
        "accepted_manifest_sha256": _sha256_file(accepted_path),
        "quarantine_manifest": quarantine_path.as_posix(),
        "quarantine_manifest_sha256": _sha256_file(quarantine_path),
        "stale_resume_record_count": stale_record_count,
        "fixed_sample_quota": None,
        "all_strict_candidates_exported": True,
        "sample_drop_allowed": False,
        "contract_relaxation_used": False,
        "action_contract_schema": ACTION_CONTRACT_SCHEMA,
        **summary_hash_metadata(),
        **output_statistics,
        **context_summary,
    }
    summary["summary_content_sha256"] = summary_content_sha256(summary)
    _atomic_json(summary_path, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-dataset", required=True)
    parser.add_argument("--source-split", required=True)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse only row records whose full content fingerprints still match.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = export_strict_candidates(
        manifest=args.manifest,
        vocab=args.vocab,
        config=args.config,
        fusion_root=args.fusion_root,
        output_dir=args.output_dir,
        source_dataset=args.source_dataset,
        source_split=args.source_split,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "accepted_rows": summary["accepted_rows"],
                "quarantined_rows": summary["quarantined_rows"],
                "summary": (args.output_dir.resolve() / SUMMARY_NAME).as_posix(),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
