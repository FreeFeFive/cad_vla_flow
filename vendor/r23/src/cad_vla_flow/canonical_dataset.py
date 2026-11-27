"""Content-addressed, resumable admission compiler for CAD Flow datasets.

This module deliberately does not execute a CAD kernel.  It sits around the
existing source adapters, surrogate builder, and round-trip verifier and gives
those expensive stages an immutable per-transition cache and a fail-closed
publication boundary.  A transition is trainable only after :func:`seal_job`
has verified an exactly-one-row surrogate manifest and a PASS round-trip
report.  :func:`commit_dataset` publishes only those sealed rows.

The implementation is source-neutral.  Fusion and Zero-to-CAD rows use the
same admission state machine; source-specific conversion happens before the
``merge`` command.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any


CANONICAL_COMPILER_SCHEMA = "cad_vla_flow.canonical_dataset_compiler.v1"
CANONICAL_JOB_SCHEMA = "cad_vla_flow.canonical_dataset_job.v1"
CANONICAL_PASS_SCHEMA = "cad_vla_flow.canonical_dataset_job_pass.v1"
CANONICAL_FAILURE_SCHEMA = "cad_vla_flow.canonical_dataset_failure.v1"
CANONICAL_DATASET_CONTRACT_SCHEMA = "cad_vla_flow.canonical_dataset_contract.v1"
CANONICAL_ROUNDTRIP_AGGREGATE_SCHEMA = (
    "cad_vla_flow.canonical_roundtrip_aggregate.v1"
)
CANONICAL_ADMISSION_SCHEMA = "cad_vla_flow.canonical_dataset_admission.v1"
CANONICAL_DATASET_CONTRACT_FILENAME = "canonical_dataset_contract.json"
ROUNDTRIP_AGGREGATE_FILENAME = "roundtrip_aggregate_pass.json"
CANONICAL_ADMISSION_FILENAME = "canonical_dataset_admission.json"
CANONICAL_JOB_INDEX_FILENAME = "canonical_job_index.json"

DEFAULT_IMPLEMENTATION_REVISION = (
    "canonical-dataset-compiler-r4-strict-roundtrip-hotfix"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_OFFICIAL_SPLIT_SOURCE_TOKENS = ("zero2cad", "zero_to_cad", "zero-to-cad")
_PATH_KEYS = frozenset(
    {
        "step_path",
        "surface_point_path",
        "change_supervision_path",
        "profile_target_path",
        "state_descriptor_path",
        "surrogate_step_path",
        "surrogate_surface_path",
        "surrogate_delta_path",
        "report_path",
        "current_step_path",
        "next_step_path",
        "goal_step_path",
        "current_surface_path",
        "next_surface_path",
        "goal_surface_path",
    }
)


class CanonicalDatasetError(RuntimeError):
    """Raised when a dataset cannot be admitted without weakening a contract."""


def _normalise_json(value: Any, *, path: str = "$") -> Any:
    """Return a JSON value with deterministic Python scalar semantics.

    Unlike the 0.001 mm tick-payload encoder, dataset manifests legitimately
    contain finite floating-point metrics.  They are accepted here, while NaN
    and infinities are rejected so two processes cannot disagree about their
    JSON spelling.
    """

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalDatasetError(f"non-finite float at {path}")
        # JSON has two zero spellings; canonicalise them for identity hashing.
        return 0.0 if value == 0.0 else value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise CanonicalDatasetError(
                    f"canonical JSON key at {path} is not a string: {key!r}"
                )
            output[key] = _normalise_json(child, path=f"{path}.{key}")
        return output
    if isinstance(value, (list, tuple)):
        return [
            _normalise_json(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    raise CanonicalDatasetError(
        f"unsupported canonical JSON value at {path}: {type(value).__name__}"
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Encode *value* as stable, finite JSON bytes."""

    return json.dumps(
        _normalise_json(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    """SHA-256 of :func:`canonical_json_bytes`."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Stream a file into SHA-256 without loading large CAD assets in memory."""

    resolved = Path(path)
    if not resolved.is_file():
        raise CanonicalDatasetError(f"asset is not a file: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: str | Path, payload: bytes) -> Path:
    """Durably replace *path* with *payload* using a same-directory rename."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        if os.name == "posix":
            directory_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: str | Path, value: Any) -> Path:
    return atomic_write_bytes(path, canonical_json_bytes(value) + b"\n")


def atomic_write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    payload = b"".join(canonical_json_bytes(row) + b"\n" for row in rows)
    return atomic_write_bytes(path, payload)


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CanonicalDatasetError(f"cannot read JSON {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise CanonicalDatasetError(f"JSON root is not an object: {source}")
    _normalise_json(value)
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CanonicalDatasetError(f"cannot read JSONL {source}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CanonicalDatasetError(
                f"invalid JSON at {source}:{line_number}: {exc}"
            ) from exc
        if not isinstance(row, dict):
            raise CanonicalDatasetError(
                f"row at {source}:{line_number} is not an object"
            )
        _normalise_json(row, path=f"{source}:{line_number}")
        rows.append(row)
    return rows


def _transition_id(row: Mapping[str, Any]) -> str:
    for key in ("transition_id", "sample_id", "id"):
        value = row.get(key)
        if isinstance(value, (str, int)) and str(value):
            return str(value)
    return f"anonymous-{canonical_sha256(row)[:24]}"


def _source_dataset(row: Mapping[str, Any]) -> str:
    for key in ("source_dataset", "dataset_source", "dataset"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    provenance = row.get("source_provenance")
    if isinstance(provenance, Mapping):
        value = provenance.get("dataset")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unspecified"


def transition_uid(row: Mapping[str, Any]) -> str:
    return f"{_source_dataset(row)}::{_transition_id(row)}"


def _design_id(row: Mapping[str, Any]) -> str:
    for key in ("design_id", "uuid", "part_id", "document_id"):
        value = row.get(key)
        if isinstance(value, (str, int)) and str(value):
            return str(value)
    transition = _transition_id(row)
    # Fusion transitions conventionally begin with the design identifier and
    # then contain two state identifiers.  Do not guess that convention unless
    # the explicit field is absent; the derived value is recorded in audit.
    if "_" in transition:
        return transition.split("_", 1)[0]
    raise CanonicalDatasetError(
        f"row {transition_uid(row)!r} has no design_id/uuid/part_id/document_id"
    )


def _is_asset_key(key: str) -> bool:
    return key in _PATH_KEYS or key.endswith(
        ("_step_path", "_surface_path", "_asset_path")
    )


def _resolve_asset(value: str, *, manifest_base: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (manifest_base / path).resolve()


def row_content_identity(
    row: Mapping[str, Any],
    *,
    manifest_base: str | Path,
    hash_cache: dict[Path, tuple[str, int]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replace asset locations with their byte hashes for portable identity.

    Returns ``(identity_row, assets)``.  Every path-like contract field must
    resolve to an existing file.  This prevents a missing asset from receiving
    a cache key that might later alias a real transition.
    """

    base = Path(manifest_base).resolve()
    cache = hash_cache if hash_cache is not None else {}
    assets: list[dict[str, Any]] = []

    def visit(value: Any, *, pointer: str, key: str | None = None) -> Any:
        if key is not None and _is_asset_key(key) and isinstance(value, str):
            resolved = _resolve_asset(value, manifest_base=base)
            if not resolved.is_file():
                raise CanonicalDatasetError(
                    f"asset at {pointer} does not exist: {resolved}"
                )
            if resolved not in cache:
                cache[resolved] = (file_sha256(resolved), resolved.stat().st_size)
            digest, size = cache[resolved]
            asset = {
                "json_pointer": pointer,
                "path": str(resolved),
                "sha256": digest,
                "size_bytes": size,
            }
            assets.append(asset)
            return {"$canonical_asset": {"sha256": digest, "size_bytes": size}}
        if isinstance(value, Mapping):
            return {
                str(child_key): visit(
                    child,
                    pointer=f"{pointer}/{str(child_key).replace('~', '~0').replace('/', '~1')}",
                    key=str(child_key),
                )
                for child_key, child in value.items()
            }
        if isinstance(value, list):
            return [
                visit(child, pointer=f"{pointer}/{index}")
                for index, child in enumerate(value)
            ]
        return _normalise_json(value, path=pointer)

    identity = visit(row, pointer="")
    assert isinstance(identity, dict)
    assets.sort(key=lambda item: item["json_pointer"])
    return identity, assets


def _materialise_asset_paths(
    row: Mapping[str, Any], *, manifest_base: str | Path
) -> dict[str, Any]:
    """Copy a row while making every critical asset path location-independent."""

    base = Path(manifest_base).resolve()

    def visit(value: Any, *, key: str | None = None) -> Any:
        if key is not None and _is_asset_key(key) and isinstance(value, str):
            return str(_resolve_asset(value, manifest_base=base))
        if isinstance(value, Mapping):
            return {
                str(child_key): visit(child, key=str(child_key))
                for child_key, child in value.items()
            }
        if isinstance(value, list):
            return [visit(child) for child in value]
        return copy.deepcopy(value)

    result = visit(row)
    assert isinstance(result, dict)
    return result


def _failure(
    *,
    stage: str,
    code: str,
    detail: str,
    row: Mapping[str, Any] | None = None,
    job_key: str | None = None,
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": CANONICAL_FAILURE_SCHEMA,
        "stage": stage,
        "code": code,
        "detail": detail,
    }
    if row is not None:
        payload["transition_uid"] = transition_uid(row)
        payload["row_sha256"] = canonical_sha256(row)
    if job_key is not None:
        payload["job_key"] = job_key
    if source_path is not None:
        payload["source_path"] = str(Path(source_path).resolve())
    payload["failure_sha256"] = canonical_sha256(payload)
    return payload


def update_quarantine(
    path: str | Path | None,
    records: Iterable[Mapping[str, Any]],
) -> None:
    if path is None:
        return
    target = Path(path)
    existing = read_jsonl(target) if target.is_file() else []
    by_digest: dict[str, dict[str, Any]] = {}
    for record in [*existing, *records]:
        body = dict(record)
        body.pop("failure_sha256", None)
        digest = canonical_sha256(body)
        body["failure_sha256"] = digest
        by_digest[digest] = body
    atomic_write_jsonl(target, [by_digest[key] for key in sorted(by_digest)])


def merge_prepared_manifests(
    inputs: Sequence[str | Path],
    output: str | Path,
    *,
    quarantine: str | Path | None = None,
) -> dict[str, Any]:
    """Merge prepared manifests and fail closed on conflicting transition IDs."""

    if not inputs:
        raise CanonicalDatasetError("merge needs at least one input manifest")
    groups: dict[str, list[tuple[str, dict[str, Any], str]]] = defaultdict(list)
    failures: list[dict[str, Any]] = []
    hash_cache: dict[Path, tuple[str, int]] = {}
    input_rows = 0
    for input_value in inputs:
        source = Path(input_value).resolve()
        for row in read_jsonl(source):
            input_rows += 1
            try:
                identity, _ = row_content_identity(
                    row, manifest_base=source.parent, hash_cache=hash_cache
                )
                materialised = _materialise_asset_paths(
                    row, manifest_base=source.parent
                )
            except CanonicalDatasetError as exc:
                failures.append(
                    _failure(
                        stage="merge",
                        code="asset_identity_error",
                        detail=str(exc),
                        row=row,
                        source_path=source,
                    )
                )
                continue
            groups[transition_uid(row)].append(
                (canonical_sha256(identity), materialised, str(source))
            )

    accepted: list[dict[str, Any]] = []
    exact_duplicates = 0
    conflicts = 0
    for uid in sorted(groups):
        entries = groups[uid]
        identities = {entry[0] for entry in entries}
        if len(identities) != 1:
            conflicts += 1
            for _, row, source in entries:
                failures.append(
                    _failure(
                        stage="merge",
                        code="conflicting_transition_uid",
                        detail=(
                            f"{uid} has {len(identities)} distinct content identities"
                        ),
                        row=row,
                        source_path=source,
                    )
                )
            continue
        accepted.append(entries[0][1])
        exact_duplicates += len(entries) - 1

    accepted.sort(key=lambda row: (transition_uid(row), canonical_sha256(row)))
    atomic_write_jsonl(output, accepted)
    update_quarantine(quarantine, failures)
    summary = {
        "schema": CANONICAL_COMPILER_SCHEMA,
        "stage": "merge",
        "status": "PASS" if conflicts == 0 else "PASS_WITH_QUARANTINE",
        "inputs": [str(Path(path).resolve()) for path in inputs],
        "output": str(Path(output).resolve()),
        "input_rows": input_rows,
        "output_rows": len(accepted),
        "exact_duplicates_removed": exact_duplicates,
        "conflicting_transition_uids": conflicts,
        "quarantined_rows": len(failures),
        "output_sha256": file_sha256(output),
    }
    summary["summary_sha256"] = canonical_sha256(summary)
    atomic_write_json(Path(output).with_suffix(Path(output).suffix + ".summary.json"), summary)
    return summary


def _file_bindings(paths: Sequence[str | Path], *, role: str) -> list[dict[str, Any]]:
    bindings: list[dict[str, Any]] = []
    for index, value in enumerate(paths):
        path = Path(value).resolve()
        if not path.is_file():
            raise CanonicalDatasetError(f"{role} file does not exist: {path}")
        bindings.append(
            {
                "role": role,
                "index": index,
                "name": path.name,
                "sha256": file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return bindings


def build_binding(
    *,
    config_files: Sequence[str | Path],
    vocab_files: Sequence[str | Path],
    contract_files: Sequence[str | Path],
    thresholds: Mapping[str, Any],
    tensorization_fingerprint: Mapping[str, Any],
    implementation_revision: str,
) -> dict[str, Any]:
    if not implementation_revision.strip():
        raise CanonicalDatasetError("implementation_revision must be non-empty")
    if not thresholds:
        raise CanonicalDatasetError("round-trip thresholds must be non-empty")
    if not tensorization_fingerprint:
        raise CanonicalDatasetError("tensorization fingerprint must be non-empty")
    binding: dict[str, Any] = {
        "schema": "cad_vla_flow.canonical_build_binding.v1",
        "implementation_revision": implementation_revision,
        "files": [
            *_file_bindings(config_files, role="config"),
            *_file_bindings(vocab_files, role="vocab"),
            *_file_bindings(contract_files, role="contract"),
        ],
        "roundtrip_thresholds": copy.deepcopy(dict(thresholds)),
        "roundtrip_thresholds_sha256": canonical_sha256(thresholds),
        "tensorization_behavioral_fingerprint": copy.deepcopy(
            dict(tensorization_fingerprint)
        ),
        "tensorization_behavioral_fingerprint_sha256": canonical_sha256(
            tensorization_fingerprint
        ),
    }
    binding["binding_sha256"] = canonical_sha256(binding)
    return binding


def create_jobs(
    manifest: str | Path,
    jobs_root: str | Path,
    *,
    config_files: Sequence[str | Path],
    vocab_files: Sequence[str | Path],
    contract_files: Sequence[str | Path],
    thresholds: Mapping[str, Any],
    tensorization_fingerprint: Mapping[str, Any],
    implementation_revision: str = DEFAULT_IMPLEMENTATION_REVISION,
    quarantine: str | Path | None = None,
) -> dict[str, Any]:
    """Create immutable per-row jobs; existing matching jobs are cache hits."""

    source = Path(manifest).resolve()
    root = Path(jobs_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    binding = build_binding(
        config_files=config_files,
        vocab_files=vocab_files,
        contract_files=contract_files,
        thresholds=thresholds,
        tensorization_fingerprint=tensorization_fingerprint,
        implementation_revision=implementation_revision,
    )
    failures: list[dict[str, Any]] = []
    keys: list[str] = []
    cache_hits = 0
    pass_hits = 0
    hash_cache: dict[Path, tuple[str, int]] = {}
    seen_uids: set[str] = set()
    for row in read_jsonl(source):
        uid = transition_uid(row)
        if uid in seen_uids:
            failures.append(
                _failure(
                    stage="prepare_jobs",
                    code="duplicate_transition_uid",
                    detail=f"duplicate transition in prepared manifest: {uid}",
                    row=row,
                    source_path=source,
                )
            )
            continue
        seen_uids.add(uid)
        try:
            design_id = _design_id(row)
            identity, assets = row_content_identity(
                row, manifest_base=source.parent, hash_cache=hash_cache
            )
            materialised_row = _materialise_asset_paths(
                row, manifest_base=source.parent
            )
        except CanonicalDatasetError as exc:
            failures.append(
                    _failure(
                        stage="prepare_jobs",
                        code="row_identity_error",
                    detail=str(exc),
                    row=row,
                    source_path=source,
                )
            )
            continue
        key_payload = {
            "schema": "cad_vla_flow.canonical_job_key.v1",
            "row_identity": identity,
            "build_binding_sha256": binding["binding_sha256"],
        }
        job_key = canonical_sha256(key_payload)
        job_dir = root / job_key
        prepared_path = job_dir / "prepared.jsonl"
        job_path = job_dir / "job.json"
        prepared_bytes = canonical_json_bytes(materialised_row) + b"\n"
        prepared_sha = hashlib.sha256(prepared_bytes).hexdigest()
        payload: dict[str, Any] = {
            "schema": CANONICAL_JOB_SCHEMA,
            "job_key": job_key,
            "transition_uid": uid,
            "transition_id": _transition_id(row),
            "source_dataset": _source_dataset(row),
            "design_id": design_id,
            "source_manifest_path": str(source),
            "row_identity_sha256": canonical_sha256(identity),
            "prepared_manifest_path": str(prepared_path),
            "prepared_manifest_sha256": prepared_sha,
            "assets": assets,
            "build_binding": binding,
            "key_payload": key_payload,
        }
        payload["job_payload_sha256"] = canonical_sha256(payload)
        if job_path.is_file() != prepared_path.is_file():
            # Recover a process interruption between the two atomic file
            # replacements.  Never repair a sealed directory and never
            # overwrite bytes that disagree with the newly derived identity.
            try:
                if (job_dir / "PASS.json").is_file():
                    raise CanonicalDatasetError(
                        f"sealed job is missing an immutable input file: {job_dir}"
                    )
                if prepared_path.is_file() and file_sha256(prepared_path) != prepared_sha:
                    raise CanonicalDatasetError(
                        f"partial prepared manifest disagrees at {job_dir}"
                    )
                if job_path.is_file():
                    partial = read_json(job_path)
                    if (
                        partial.get("job_key") != job_key
                        or partial.get("row_identity_sha256")
                        != payload["row_identity_sha256"]
                        or partial.get("build_binding", {}).get("binding_sha256")
                        != binding["binding_sha256"]
                    ):
                        raise CanonicalDatasetError(
                            f"partial job metadata disagrees at {job_dir}"
                        )
                atomic_write_bytes(prepared_path, prepared_bytes)
                atomic_write_json(job_path, payload)
            except CanonicalDatasetError as exc:
                failures.append(
                    _failure(
                        stage="prepare_jobs",
                        code="partial_job_recovery_failed",
                        detail=str(exc),
                        row=row,
                        job_key=job_key,
                        source_path=source,
                    )
                )
                continue
        elif job_path.is_file() and prepared_path.is_file():
            try:
                existing = read_json(job_path)
                _verify_job(job_dir)
                if (
                    existing.get("job_key") != job_key
                    or existing.get("row_identity_sha256")
                    != payload["row_identity_sha256"]
                    or existing.get("build_binding", {}).get("binding_sha256")
                    != binding["binding_sha256"]
                ):
                    raise CanonicalDatasetError(
                        f"immutable job collision at {job_dir}"
                    )
            except CanonicalDatasetError as exc:
                failures.append(
                    _failure(
                        stage="prepare_jobs",
                        code="immutable_job_collision",
                        detail=str(exc),
                        row=row,
                        job_key=job_key,
                        source_path=source,
                    )
                )
                continue
            cache_hits += 1
            if (job_dir / "PASS.json").is_file():
                pass_hits += 1
        else:
            job_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(prepared_path, prepared_bytes)
            atomic_write_json(job_path, payload)
        keys.append(job_key)

    update_quarantine(quarantine, failures)
    index = {
        "schema": CANONICAL_COMPILER_SCHEMA,
        "stage": "prepare_jobs",
        "source_manifest_path": str(source),
        "source_manifest_sha256": file_sha256(source),
        "jobs_root": str(root),
        "build_binding": binding,
        "job_keys": sorted(keys),
        "jobs_created_or_reused": len(keys),
        "cache_hits": cache_hits,
        "sealed_pass_hits": pass_hits,
        "quarantined_rows": len(failures),
    }
    index["index_sha256"] = canonical_sha256(index)
    atomic_write_json(root / "job_index.json", index)
    return index


def _assert_hash(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise CanonicalDatasetError(f"{label} is not a lowercase SHA-256")
    return value


def _verify_job(job_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    job = read_json(job_dir / "job.json")
    if job.get("schema") != CANONICAL_JOB_SCHEMA:
        raise CanonicalDatasetError(f"wrong job schema in {job_dir}")
    if job.get("job_key") != job_dir.name:
        raise CanonicalDatasetError(f"job key/path mismatch in {job_dir}")
    body = dict(job)
    claimed = body.pop("job_payload_sha256", None)
    if claimed != canonical_sha256(body):
        raise CanonicalDatasetError(f"job payload digest mismatch in {job_dir}")
    prepared = Path(str(job.get("prepared_manifest_path", "")))
    if prepared.resolve() != (job_dir / "prepared.jsonl").resolve():
        raise CanonicalDatasetError(f"job prepared manifest escapes job directory: {job_dir}")
    if file_sha256(prepared) != job.get("prepared_manifest_sha256"):
        raise CanonicalDatasetError(f"prepared manifest digest mismatch in {job_dir}")
    rows = read_jsonl(prepared)
    if len(rows) != 1:
        raise CanonicalDatasetError(
            f"prepared manifest must contain exactly one row: {prepared}"
        )
    if transition_uid(rows[0]) != job.get("transition_uid"):
        raise CanonicalDatasetError(f"prepared transition does not match job: {job_dir}")
    identity, current_assets = row_content_identity(
        rows[0], manifest_base=prepared.parent
    )
    if canonical_sha256(identity) != job.get("row_identity_sha256"):
        raise CanonicalDatasetError(f"job row identity changed in {job_dir}")
    expected_assets = job.get("assets")
    if not isinstance(expected_assets, list) or current_assets != expected_assets:
        raise CanonicalDatasetError(f"job asset bytes/path binding changed in {job_dir}")
    return job, rows[0]


def _report_status(report: Mapping[str, Any]) -> str | None:
    value = report.get("status")
    return str(value).upper() if isinstance(value, str) else None


def record_job_failure(
    job_dir: str | Path,
    *,
    stage: str,
    code: str,
    detail: str | None = None,
    detail_file: str | Path | None = None,
    quarantine: str | Path | None = None,
) -> dict[str, Any]:
    """Record an external per-job failure without invalidating an old PASS.

    The expensive surrogate and FreeCAD round-trip processes run outside this
    module.  Their non-zero exits need a durable row-local marker so the master
    loop can continue.  A subsequent successful :func:`seal_job` removes this
    marker.  If a job was already sealed, the PASS remains authoritative and is
    never removed by this diagnostic operation.
    """

    directory = Path(job_dir).resolve()
    if not stage.strip() or not code.strip():
        raise CanonicalDatasetError("failure stage and code must be non-empty")
    if detail is not None and detail_file is not None:
        raise CanonicalDatasetError("provide detail or detail_file, not both")
    if detail is None and detail_file is None:
        raise CanonicalDatasetError("failure detail or detail_file is required")
    job, row = _verify_job(directory)
    evidence: dict[str, Any] | None = None
    if detail_file is not None:
        path = Path(detail_file).resolve()
        if not path.is_file():
            raise CanonicalDatasetError(f"failure detail file does not exist: {path}")
        size = path.stat().st_size
        with path.open("rb") as stream:
            if size > 64 * 1024:
                stream.seek(size - 64 * 1024)
            tail = stream.read().decode("utf-8", errors="replace")
        detail = tail
        evidence = {
            "path": str(path),
            "sha256": file_sha256(path),
            "size_bytes": size,
            "captured_tail_bytes_max": 64 * 1024,
        }
    assert detail is not None
    failure = _failure(
        stage=stage.strip(),
        code=code.strip(),
        detail=detail,
        row=row,
        job_key=directory.name,
        source_path=directory,
    )
    # _failure hashes the basic body.  Add the job binding and evidence, then
    # recompute so the marker itself remains content-addressed.
    failure.pop("failure_sha256")
    failure.update(
        {
            "transition_id": job["transition_id"],
            "source_dataset": job["source_dataset"],
            "design_id": job["design_id"],
            "build_binding_sha256": job["build_binding"]["binding_sha256"],
            "pass_marker_preserved": (directory / "PASS.json").is_file(),
        }
    )
    if evidence is not None:
        failure["detail_file"] = evidence
    failure["failure_sha256"] = canonical_sha256(failure)
    atomic_write_json(directory / "FAIL.json", failure)
    update_quarantine(quarantine, [failure])
    return failure


def seal_job(
    job_dir: str | Path,
    surrogate_manifest: str | Path,
    roundtrip_report: str | Path,
    *,
    quarantine: str | Path | None = None,
) -> dict[str, Any]:
    """Atomically seal one job after strict surrogate and round-trip checks."""

    directory = Path(job_dir).resolve()
    job_key = directory.name
    pass_path = directory / "PASS.json"
    if pass_path.is_file():
        payload = read_json(pass_path)
        _verify_pass(directory, payload)
        (directory / "FAIL.json").unlink(missing_ok=True)
        return payload
    row: dict[str, Any] | None = None
    try:
        job, row = _verify_job(directory)
        surrogate_path = Path(surrogate_manifest).resolve()
        report_path = Path(roundtrip_report).resolve()
        surrogate_rows = read_jsonl(surrogate_path)
        if len(surrogate_rows) != 1:
            raise CanonicalDatasetError(
                "surrogate manifest must contain exactly one non-empty row; "
                f"found {len(surrogate_rows)} in {surrogate_path}"
            )
        surrogate_row = surrogate_rows[0]
        if transition_uid(surrogate_row) != job["transition_uid"]:
            raise CanonicalDatasetError(
                "surrogate transition_uid does not match prepared job"
            )
        report = read_json(report_path)
        if _report_status(report) != "PASS":
            raise CanonicalDatasetError(
                f"round-trip report status is {report.get('status')!r}, not PASS"
            )
        report_transition = report.get("transition_id")
        if report_transition is not None and str(report_transition) != str(
            job["transition_id"]
        ):
            raise CanonicalDatasetError(
                "round-trip report transition_id does not match prepared job"
            )
        expected_thresholds = job["build_binding"]["roundtrip_thresholds"]
        if "thresholds" in report and canonical_sha256(report["thresholds"]) != (
            job["build_binding"]["roundtrip_thresholds_sha256"]
        ):
            raise CanonicalDatasetError(
                "round-trip report thresholds do not match the job binding"
            )
        payload: dict[str, Any] = {
            "schema": CANONICAL_PASS_SCHEMA,
            "status": "PASS",
            "job_key": job_key,
            "transition_uid": job["transition_uid"],
            "transition_id": job["transition_id"],
            "source_dataset": job["source_dataset"],
            "design_id": job["design_id"],
            "prepared_manifest_path": job["prepared_manifest_path"],
            "prepared_manifest_sha256": job["prepared_manifest_sha256"],
            "surrogate_manifest_path": str(surrogate_path),
            "surrogate_manifest_sha256": file_sha256(surrogate_path),
            "surrogate_row_sha256": canonical_sha256(surrogate_row),
            "roundtrip_report_path": str(report_path),
            "roundtrip_report_sha256": file_sha256(report_path),
            "roundtrip_status": "PASS",
            "roundtrip_thresholds_sha256": canonical_sha256(expected_thresholds),
            "tensorization_behavioral_fingerprint_sha256": job[
                "build_binding"
            ]["tensorization_behavioral_fingerprint_sha256"],
            "build_binding_sha256": job["build_binding"]["binding_sha256"],
        }
        payload["pass_payload_sha256"] = canonical_sha256(payload)
        atomic_write_json(pass_path, payload)
        (directory / "FAIL.json").unlink(missing_ok=True)
        return payload
    except (CanonicalDatasetError, KeyError, TypeError) as exc:
        failure = _failure(
            stage="seal",
            code="strict_seal_failed",
            detail=str(exc),
            row=row,
            job_key=job_key,
            source_path=directory,
        )
        atomic_write_json(directory / "FAIL.json", failure)
        update_quarantine(quarantine, [failure])
        if isinstance(exc, CanonicalDatasetError):
            raise
        raise CanonicalDatasetError(str(exc)) from exc


def _verify_pass(job_dir: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("schema") != CANONICAL_PASS_SCHEMA or payload.get("status") != "PASS":
        raise CanonicalDatasetError(f"invalid PASS marker in {job_dir}")
    body = dict(payload)
    claimed = body.pop("pass_payload_sha256", None)
    if claimed != canonical_sha256(body):
        raise CanonicalDatasetError(f"PASS payload digest mismatch in {job_dir}")
    if payload.get("job_key") != job_dir.name:
        raise CanonicalDatasetError(f"PASS job key mismatch in {job_dir}")
    job, _ = _verify_job(job_dir)
    if payload.get("build_binding_sha256") != job["build_binding"]["binding_sha256"]:
        raise CanonicalDatasetError(f"PASS build binding mismatch in {job_dir}")
    for path_key, hash_key in (
        ("prepared_manifest_path", "prepared_manifest_sha256"),
        ("surrogate_manifest_path", "surrogate_manifest_sha256"),
        ("roundtrip_report_path", "roundtrip_report_sha256"),
    ):
        path = Path(str(payload.get(path_key, "")))
        if file_sha256(path) != payload.get(hash_key):
            raise CanonicalDatasetError(
                f"PASS-bound {path_key} digest mismatch in {job_dir}"
            )
    rows = read_jsonl(str(payload["surrogate_manifest_path"]))
    if len(rows) != 1 or canonical_sha256(rows[0]) != payload.get(
        "surrogate_row_sha256"
    ):
        raise CanonicalDatasetError(f"PASS surrogate row mismatch in {job_dir}")
    report = read_json(str(payload["roundtrip_report_path"]))
    if _report_status(report) != "PASS":
        raise CanonicalDatasetError(f"PASS-bound report no longer passes in {job_dir}")
    return rows[0]


def verify_job_pass(job_dir: str | Path) -> dict[str, Any]:
    """Revalidate an existing PASS marker and every byte it binds.

    The dataset build script calls this before treating a sealed job as a
    cache hit.  A mere ``PASS.json`` existence check is insufficient because
    an interrupted copy, edited asset, or changed round-trip report must stop
    the resume instead of silently skipping the expensive job.
    """

    directory = Path(job_dir).resolve()
    pass_path = directory / "PASS.json"
    if not pass_path.is_file():
        raise CanonicalDatasetError(f"PASS marker is missing: {pass_path}")
    payload = read_json(pass_path)
    row = _verify_pass(directory, payload)
    return {
        "schema": CANONICAL_PASS_SCHEMA,
        "status": "PASS",
        "job_key": directory.name,
        "transition_uid": transition_uid(row),
        "pass_path": str(pass_path),
        "pass_sha256": file_sha256(pass_path),
    }


def _official_split(row: Mapping[str, Any]) -> str | None:
    source = _source_dataset(row).lower()
    if not any(token in source for token in _OFFICIAL_SPLIT_SOURCE_TOKENS):
        return None
    value: Any = None
    for key in ("source_split", "official_split", "zero_to_cad_split", "split"):
        if key in row:
            value = row[key]
            break
    if not isinstance(value, str):
        raise CanonicalDatasetError(
            f"Zero-to-CAD row {transition_uid(row)} has no official source split"
        )
    normalised = value.lower().strip()
    aliases = {
        "train": "train",
        "training": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "dev": "val",
        "test": "test",
        "testing": "test",
    }
    if normalised not in aliases:
        raise CanonicalDatasetError(
            f"unsupported Zero-to-CAD official split {value!r}"
        )
    return aliases[normalised]


def _stable_split(
    row: Mapping[str, Any],
    *,
    seed: str,
    train_percent: int,
    val_percent: int,
) -> str:
    official = _official_split(row)
    if official is not None:
        return official
    design_key = f"{seed}\0{_source_dataset(row)}\0{_design_id(row)}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(design_key).digest()[:8], "big") % 100
    if bucket < train_percent:
        return "train"
    if bucket < train_percent + val_percent:
        return "val"
    return "test"


def _goal_step_sha256(
    row: Mapping[str, Any],
    *,
    manifest_base: Path,
) -> str:
    goal = row.get("goal")
    if isinstance(goal, Mapping) and isinstance(goal.get("step_path"), str):
        return file_sha256(_resolve_asset(goal["step_path"], manifest_base=manifest_base))
    for key in ("goal_step_path", "target_step_path"):
        value = row.get(key)
        if isinstance(value, str):
            return file_sha256(_resolve_asset(value, manifest_base=manifest_base))
    raise CanonicalDatasetError(
        f"row {transition_uid(row)} has no goal STEP path for leakage audit"
    )


def _distribution(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sources = Counter(_source_dataset(row) for row in rows)
    designs = {f"{_source_dataset(row)}::{_design_id(row)}" for row in rows}
    return {
        "rows": len(rows),
        "designs": len(designs),
        "source_dataset": dict(sorted(sources.items())),
    }


def commit_dataset(
    jobs_root: str | Path,
    output_root: str | Path,
    *,
    seed: str = "cad-vla-canonical-v1",
    train_percent: int = 80,
    val_percent: int = 10,
    quarantine: str | Path | None = None,
) -> dict[str, Any]:
    """Publish train/val/test manifests containing verified PASS jobs only."""

    if train_percent < 0 or val_percent < 0 or train_percent + val_percent > 100:
        raise CanonicalDatasetError("invalid train/validation split percentages")
    jobs = Path(jobs_root).resolve()
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    index_path = jobs / "job_index.json"
    index = read_json(index_path)
    if index.get("stage") != "prepare_jobs":
        raise CanonicalDatasetError("job_index.json is not a prepare_jobs index")
    _validate_embedded_digest(index, "index_sha256", label="canonical job index")
    source_manifest_path = Path(str(index.get("source_manifest_path", "")))
    if file_sha256(source_manifest_path) != index.get("source_manifest_sha256"):
        raise CanonicalDatasetError("prepared source manifest changed after job indexing")
    indexed_keys = index.get("job_keys")
    if not isinstance(indexed_keys, list) or not all(
        isinstance(key, str) and _SHA256_RE.fullmatch(key) for key in indexed_keys
    ):
        raise CanonicalDatasetError("job index contains invalid job keys")
    if len(indexed_keys) != len(set(indexed_keys)):
        raise CanonicalDatasetError("job index contains duplicate job keys")
    indexed_directories = [jobs / key for key in sorted(indexed_keys)]
    for directory in indexed_directories:
        if not directory.is_dir():
            raise CanonicalDatasetError(f"indexed job directory is missing: {directory}")
    failures: list[dict[str, Any]] = []
    admitted: list[tuple[dict[str, Any], dict[str, Any], Path, str]] = []
    binding_sha: str | None = None
    pending = 0
    failed = 0
    for directory in indexed_directories:
        pass_path = directory / "PASS.json"
        if not pass_path.is_file():
            if (directory / "FAIL.json").is_file():
                failed += 1
                failures.append(read_json(directory / "FAIL.json"))
            else:
                pending += 1
            continue
        try:
            pass_payload = read_json(pass_path)
            row = _verify_pass(directory, pass_payload)
            current_binding = str(pass_payload["build_binding_sha256"])
            if binding_sha is None:
                binding_sha = current_binding
            elif binding_sha != current_binding:
                raise CanonicalDatasetError(
                    "PASS jobs have mixed build bindings; use separate dataset roots"
                )
            split = _stable_split(
                row,
                seed=seed,
                train_percent=train_percent,
                val_percent=val_percent,
            )
            admitted.append((row, pass_payload, directory, split))
        except (CanonicalDatasetError, KeyError, TypeError) as exc:
            failure = _failure(
                stage="commit",
                code="pass_revalidation_failed",
                detail=str(exc),
                job_key=directory.name,
                source_path=directory,
            )
            failures.append(failure)
            failed += 1

    if not admitted:
        update_quarantine(quarantine, failures)
        raise CanonicalDatasetError("no verified PASS jobs are available to commit")

    uid_entries: dict[str, list[tuple[dict[str, Any], Path]]] = defaultdict(list)
    design_splits: dict[str, set[str]] = defaultdict(set)
    goal_splits: dict[str, set[str]] = defaultdict(set)
    for row, _, directory, split in admitted:
        uid_entries[transition_uid(row)].append((row, directory))
        design_key = f"{_source_dataset(row)}::{_design_id(row)}"
        design_splits[design_key].add(split)
        try:
            goal_sha = _goal_step_sha256(
                row,
                manifest_base=Path(
                    str(read_json(directory / "job.json")["prepared_manifest_path"])
                ).parent,
            )
        except CanonicalDatasetError as exc:
            failures.append(
                _failure(
                    stage="commit",
                    code="goal_step_audit_failed",
                    detail=str(exc),
                    row=row,
                    job_key=directory.name,
                )
            )
            update_quarantine(quarantine, failures)
            raise
        goal_splits[goal_sha].add(split)

    duplicate_uids = {key: value for key, value in uid_entries.items() if len(value) > 1}
    leaking_designs = {key: value for key, value in design_splits.items() if len(value) > 1}
    leaking_goals = {key: value for key, value in goal_splits.items() if len(value) > 1}
    if duplicate_uids or leaking_designs or leaking_goals:
        detail = (
            f"duplicate transitions={len(duplicate_uids)}, "
            f"cross-split designs={len(leaking_designs)}, "
            f"cross-split goal STEP hashes={len(leaking_goals)}"
        )
        failure = _failure(
            stage="commit", code="dataset_leakage_detected", detail=detail
        )
        failures.append(failure)
        update_quarantine(quarantine, failures)
        raise CanonicalDatasetError(detail)

    contract_path = output / CANONICAL_DATASET_CONTRACT_FILENAME
    aggregate_path = output / ROUNDTRIP_AGGREGATE_FILENAME
    admission_path = output / CANONICAL_ADMISSION_FILENAME
    index_snapshot_path = output / CANONICAL_JOB_INDEX_FILENAME
    atomic_write_json(index_snapshot_path, index)
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    report_entries: list[dict[str, Any]] = []
    for row, pass_payload, directory, split in sorted(
        admitted, key=lambda item: (item[3], transition_uid(item[0]), item[2].name)
    ):
        pass_path = directory / "PASS.json"
        committed = copy.deepcopy(row)
        committed.update(
            {
                "canonical_job_key": directory.name,
                "canonical_job_pass_path": str(pass_path),
                "canonical_job_pass_sha256": file_sha256(pass_path),
                "roundtrip_report_path": pass_payload["roundtrip_report_path"],
                "roundtrip_report_sha256": pass_payload[
                    "roundtrip_report_sha256"
                ],
                "canonical_dataset_contract_path": str(contract_path),
                "canonical_dataset_admission_path": str(admission_path),
                "canonical_split": split,
            }
        )
        split_rows[split].append(committed)
        report_entries.append(
            {
                "transition_uid": transition_uid(row),
                "job_key": directory.name,
                "report_path": pass_payload["roundtrip_report_path"],
                "report_sha256": pass_payload["roundtrip_report_sha256"],
                "status": "PASS",
            }
        )

    manifest_paths: dict[str, Path] = {}
    split_contracts: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        path = output / f"{split}.canonical.jsonl"
        atomic_write_jsonl(path, split_rows[split])
        manifest_paths[split] = path
        split_contracts[split] = {
            "manifest_path": str(path),
            "manifest_sha256": file_sha256(path),
            **_distribution(split_rows[split]),
        }

    aggregate: dict[str, Any] = {
        "schema": CANONICAL_ROUNDTRIP_AGGREGATE_SCHEMA,
        "status": "PASS",
        "build_binding_sha256": binding_sha,
        "report_count": len(report_entries),
        "reports": sorted(report_entries, key=lambda item: item["transition_uid"]),
        "all_reports_status_pass": True,
        "all_report_hashes_verified_at_commit": True,
    }
    aggregate["aggregate_payload_sha256"] = canonical_sha256(aggregate)
    atomic_write_json(aggregate_path, aggregate)

    first_job = read_json(admitted[0][2] / "job.json")
    contract: dict[str, Any] = {
        "schema": CANONICAL_DATASET_CONTRACT_SCHEMA,
        "status": "PASS",
        "compiler_schema": CANONICAL_COMPILER_SCHEMA,
        "build_binding": first_job["build_binding"],
        "build_binding_sha256": binding_sha,
        "split_policy": {
            "fusion_and_other": "design_sha256_bucket",
            "zero_to_cad": "preserve_official_source_split",
            "seed": seed,
            "train_percent": train_percent,
            "val_percent": val_percent,
            "test_percent": 100 - train_percent - val_percent,
        },
        "splits": split_contracts,
        "roundtrip_aggregate_path": str(aggregate_path),
        "roundtrip_aggregate_sha256": file_sha256(aggregate_path),
        "canonical_job_index_path": str(index_snapshot_path),
        "canonical_job_index_sha256": file_sha256(index_snapshot_path),
        "dataset": {
            "rows": len(admitted),
            "designs": len(design_splits),
            "source_dataset": dict(
                sorted(Counter(_source_dataset(item[0]) for item in admitted).items())
            ),
            "excluded_failed_jobs": failed,
            "excluded_pending_jobs": pending,
            "excluded_unindexed_cache_jobs": len(
                [path for path in jobs.iterdir() if path.is_dir()]
            )
            - len(indexed_directories),
        },
        "leakage_audit": {
            "transition_uid_unique": True,
            "design_split_isolation": True,
            "goal_step_sha256_split_isolation": True,
            "transition_uid_count": len(uid_entries),
            "design_count": len(design_splits),
            "goal_step_sha256_count": len(goal_splits),
        },
        "publication_rule": "only_verified_PASS_jobs",
    }
    contract["contract_payload_sha256"] = canonical_sha256(contract)
    atomic_write_json(contract_path, contract)

    admission: dict[str, Any] = {
        "schema": CANONICAL_ADMISSION_SCHEMA,
        "status": "PASS",
        "canonical_dataset_contract_path": str(contract_path),
        "canonical_dataset_contract_sha256": file_sha256(contract_path),
        "roundtrip_aggregate_path": str(aggregate_path),
        "roundtrip_aggregate_sha256": file_sha256(aggregate_path),
        "canonical_job_index_path": str(index_snapshot_path),
        "canonical_job_index_sha256": file_sha256(index_snapshot_path),
        "manifests": split_contracts,
        "training_requirement": (
            "validate_admission_contract_before_dataset_construction_and_bind_"
            "the_admission_file_sha256_into_every_checkpoint"
        ),
    }
    admission["admission_payload_sha256"] = canonical_sha256(admission)
    atomic_write_json(admission_path, admission)
    update_quarantine(quarantine, failures)
    return {
        "status": "PASS",
        "output_root": str(output),
        "canonical_dataset_contract": str(contract_path),
        "canonical_dataset_contract_sha256": file_sha256(contract_path),
        "roundtrip_aggregate": str(aggregate_path),
        "roundtrip_aggregate_sha256": file_sha256(aggregate_path),
        "canonical_job_index": str(index_snapshot_path),
        "canonical_job_index_sha256": file_sha256(index_snapshot_path),
        "canonical_dataset_admission": str(admission_path),
        "canonical_dataset_admission_sha256": file_sha256(admission_path),
        "splits": split_contracts,
    }


def _validate_embedded_digest(payload: Mapping[str, Any], field: str, *, label: str) -> None:
    body = dict(payload)
    claimed = body.pop(field, None)
    if claimed != canonical_sha256(body):
        raise CanonicalDatasetError(f"{label} internal payload digest mismatch")


def _validate_build_binding(binding: Mapping[str, Any]) -> str:
    body = dict(binding)
    claimed = body.pop("binding_sha256", None)
    if claimed != canonical_sha256(body):
        raise CanonicalDatasetError("canonical build binding digest mismatch")
    if binding.get("roundtrip_thresholds_sha256") != canonical_sha256(
        binding.get("roundtrip_thresholds")
    ):
        raise CanonicalDatasetError("round-trip threshold digest mismatch")
    if binding.get("tensorization_behavioral_fingerprint_sha256") != canonical_sha256(
        binding.get("tensorization_behavioral_fingerprint")
    ):
        raise CanonicalDatasetError("tensorization behavioral fingerprint mismatch")
    return _assert_hash(claimed, label="canonical build binding digest")


def validate_admission_contract(
    admission_path: str | Path,
    train_manifest: str | Path,
    val_manifest: str | Path,
    test_manifest: str | Path,
) -> dict[str, Any]:
    """Validate every byte-level admission link before training starts.

    The returned payload is safe to embed as a checkpoint's independent
    ``dataset_admission`` field.  Callers should additionally store the
    returned ``admission_file_sha256`` so resuming cannot switch datasets.
    """

    admission_file = Path(admission_path).resolve()
    admission = read_json(admission_file)
    if admission.get("schema") != CANONICAL_ADMISSION_SCHEMA:
        raise CanonicalDatasetError("wrong canonical admission schema")
    if admission.get("status") != "PASS":
        raise CanonicalDatasetError("canonical admission status is not PASS")
    _validate_embedded_digest(
        admission, "admission_payload_sha256", label="canonical admission"
    )
    contract_path = Path(str(admission.get("canonical_dataset_contract_path", "")))
    aggregate_path = Path(str(admission.get("roundtrip_aggregate_path", "")))
    index_path = Path(str(admission.get("canonical_job_index_path", "")))
    if file_sha256(contract_path) != _assert_hash(
        admission.get("canonical_dataset_contract_sha256"),
        label="admission contract digest",
    ):
        raise CanonicalDatasetError("admission contract byte digest mismatch")
    if file_sha256(aggregate_path) != _assert_hash(
        admission.get("roundtrip_aggregate_sha256"),
        label="admission aggregate digest",
    ):
        raise CanonicalDatasetError("admission aggregate byte digest mismatch")
    if file_sha256(index_path) != _assert_hash(
        admission.get("canonical_job_index_sha256"),
        label="admission job-index digest",
    ):
        raise CanonicalDatasetError("admission job-index byte digest mismatch")

    contract = read_json(contract_path)
    aggregate = read_json(aggregate_path)
    job_index = read_json(index_path)
    if contract.get("schema") != CANONICAL_DATASET_CONTRACT_SCHEMA:
        raise CanonicalDatasetError("wrong canonical dataset contract schema")
    if contract.get("status") != "PASS":
        raise CanonicalDatasetError("canonical dataset contract status is not PASS")
    _validate_embedded_digest(
        contract, "contract_payload_sha256", label="canonical dataset contract"
    )
    if aggregate.get("schema") != CANONICAL_ROUNDTRIP_AGGREGATE_SCHEMA:
        raise CanonicalDatasetError("wrong round-trip aggregate schema")
    if aggregate.get("status") != "PASS" or aggregate.get(
        "all_reports_status_pass"
    ) is not True:
        raise CanonicalDatasetError("round-trip aggregate is not an all-PASS set")
    _validate_embedded_digest(
        aggregate,
        "aggregate_payload_sha256",
        label="round-trip aggregate",
    )
    build_binding = contract.get("build_binding")
    if not isinstance(build_binding, Mapping):
        raise CanonicalDatasetError("canonical dataset contract has no build binding")
    build_binding_sha256 = _validate_build_binding(build_binding)
    if contract.get("build_binding_sha256") != build_binding_sha256:
        raise CanonicalDatasetError("contract/build binding digest mismatch")
    if aggregate.get("build_binding_sha256") != build_binding_sha256:
        raise CanonicalDatasetError("aggregate/build binding digest mismatch")
    if contract.get("roundtrip_aggregate_sha256") != file_sha256(aggregate_path):
        raise CanonicalDatasetError("contract/aggregate digest mismatch")
    if Path(str(contract.get("roundtrip_aggregate_path", ""))).resolve() != (
        aggregate_path.resolve()
    ):
        raise CanonicalDatasetError("contract/aggregate path mismatch")
    if contract.get("canonical_job_index_sha256") != file_sha256(index_path):
        raise CanonicalDatasetError("contract/job-index digest mismatch")
    if Path(str(contract.get("canonical_job_index_path", ""))).resolve() != (
        index_path.resolve()
    ):
        raise CanonicalDatasetError("contract/job-index path mismatch")
    _validate_embedded_digest(job_index, "index_sha256", label="canonical job index")
    if (job_index.get("build_binding") or {}).get("binding_sha256") != (
        build_binding_sha256
    ):
        raise CanonicalDatasetError("job-index/build binding digest mismatch")

    supplied = {
        "train": Path(train_manifest).resolve(),
        "val": Path(val_manifest).resolve(),
        "test": Path(test_manifest).resolve(),
    }
    manifest_rows: dict[str, list[dict[str, Any]]] = {}
    for split, path in supplied.items():
        expected = contract.get("splits", {}).get(split)
        admission_expected = admission.get("manifests", {}).get(split)
        if not isinstance(expected, Mapping) or not isinstance(
            admission_expected, Mapping
        ):
            raise CanonicalDatasetError(f"missing {split} manifest binding")
        if path != Path(str(expected.get("manifest_path", ""))).resolve():
            raise CanonicalDatasetError(f"supplied {split} manifest path mismatch")
        if path != Path(str(admission_expected.get("manifest_path", ""))).resolve():
            raise CanonicalDatasetError(
                f"admission {split} manifest path mismatch"
            )
        digest = file_sha256(path)
        if digest != expected.get("manifest_sha256") or digest != admission_expected.get(
            "manifest_sha256"
        ):
            raise CanonicalDatasetError(f"{split} manifest byte digest mismatch")
        rows = read_jsonl(path)
        if len(rows) != expected.get("rows") or len(rows) != admission_expected.get(
            "rows"
        ):
            raise CanonicalDatasetError(f"{split} manifest row-count mismatch")
        manifest_rows[split] = rows

    aggregate_reports = aggregate.get("reports")
    if not isinstance(aggregate_reports, list):
        raise CanonicalDatasetError("aggregate reports must be a list")
    report_by_uid: dict[str, Mapping[str, Any]] = {}
    for entry in aggregate_reports:
        if not isinstance(entry, Mapping) or entry.get("status") != "PASS":
            raise CanonicalDatasetError("aggregate contains a non-PASS report entry")
        uid = entry.get("transition_uid")
        if not isinstance(uid, str) or uid in report_by_uid:
            raise CanonicalDatasetError("aggregate has invalid/duplicate transition_uid")
        report_path = Path(str(entry.get("report_path", "")))
        if file_sha256(report_path) != entry.get("report_sha256"):
            raise CanonicalDatasetError(f"round-trip report bytes changed for {uid}")
        report = read_json(report_path)
        if _report_status(report) != "PASS":
            raise CanonicalDatasetError(f"round-trip report no longer passes for {uid}")
        if "thresholds" not in report or canonical_sha256(report["thresholds"]) != (
            build_binding["roundtrip_thresholds_sha256"]
        ):
            raise CanonicalDatasetError(
                f"round-trip report threshold binding changed for {uid}"
            )
        report_by_uid[uid] = entry

    rows = [row for values in manifest_rows.values() for row in values]
    if len(rows) != aggregate.get("report_count") or len(rows) != len(report_by_uid):
        raise CanonicalDatasetError("manifest/aggregate admitted-row count mismatch")
    if len(rows) != (contract.get("dataset") or {}).get("rows"):
        raise CanonicalDatasetError("manifest/contract admitted-row count mismatch")
    for row in rows:
        uid = transition_uid(row)
        entry = report_by_uid.get(uid)
        if entry is None:
            raise CanonicalDatasetError(f"manifest row has no aggregate report: {uid}")
        if Path(str(row.get("roundtrip_report_path", ""))).resolve() != Path(
            str(entry.get("report_path", ""))
        ).resolve():
            raise CanonicalDatasetError(f"row/aggregate report path mismatch: {uid}")
        if row.get("roundtrip_report_sha256") != entry.get("report_sha256"):
            raise CanonicalDatasetError(f"row/aggregate report digest mismatch: {uid}")
        pass_path = Path(str(row.get("canonical_job_pass_path", ""))).resolve()
        if file_sha256(pass_path) != row.get("canonical_job_pass_sha256"):
            raise CanonicalDatasetError(f"row PASS marker digest mismatch: {uid}")
        pass_payload = read_json(pass_path)
        _verify_pass(pass_path.parent, pass_payload)
        if pass_payload.get("job_key") != row.get("canonical_job_key"):
            raise CanonicalDatasetError(f"row/PASS job key mismatch: {uid}")
        if pass_payload.get("roundtrip_report_sha256") != row.get(
            "roundtrip_report_sha256"
        ):
            raise CanonicalDatasetError(f"row/PASS report digest mismatch: {uid}")
        if pass_payload.get("build_binding_sha256") != build_binding_sha256:
            raise CanonicalDatasetError(f"row/PASS build binding mismatch: {uid}")
        if Path(str(row.get("canonical_dataset_contract_path", ""))).resolve() != (
            contract_path.resolve()
        ):
            raise CanonicalDatasetError(f"row/contract path mismatch: {uid}")
        if Path(str(row.get("canonical_dataset_admission_path", ""))).resolve() != (
            admission_file
        ):
            raise CanonicalDatasetError(f"row/admission path mismatch: {uid}")

    return {
        "schema": CANONICAL_ADMISSION_SCHEMA,
        "status": "PASS",
        "admission_path": str(admission_file),
        "admission_file_sha256": file_sha256(admission_file),
        "canonical_dataset_contract_path": str(contract_path.resolve()),
        "canonical_dataset_contract_sha256": file_sha256(contract_path),
        "roundtrip_aggregate_path": str(aggregate_path.resolve()),
        "roundtrip_aggregate_sha256": file_sha256(aggregate_path),
        "canonical_job_index_path": str(index_path.resolve()),
        "canonical_job_index_sha256": file_sha256(index_path),
        "build_binding_sha256": build_binding_sha256,
        "manifests": {
            split: {
                "path": str(path),
                "sha256": file_sha256(path),
                "rows": len(manifest_rows[split]),
            }
            for split, path in supplied.items()
        },
    }


def _load_mapping(path: str | Path, *, label: str) -> dict[str, Any]:
    value = read_json(path)
    if not value:
        raise CanonicalDatasetError(f"{label} JSON must be non-empty")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    merge = commands.add_parser("merge", help="merge and content-deduplicate prepared rows")
    merge.add_argument("--input", action="append", required=True)
    merge.add_argument("--output", required=True)
    merge.add_argument("--quarantine")

    prepare = commands.add_parser("prepare-jobs", help="create content-addressed row jobs")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--jobs-root", required=True)
    prepare.add_argument("--config", action="append", default=[])
    prepare.add_argument("--vocab", action="append", default=[])
    prepare.add_argument("--contract", action="append", default=[])
    prepare.add_argument("--thresholds-json", required=True)
    prepare.add_argument("--tensorization-fingerprint-json", required=True)
    prepare.add_argument(
        "--implementation-revision", default=DEFAULT_IMPLEMENTATION_REVISION
    )
    prepare.add_argument("--quarantine")

    seal = commands.add_parser("seal", help="seal one strict PASS job")
    seal.add_argument("--job-dir", required=True)
    seal.add_argument("--surrogate-manifest", required=True)
    seal.add_argument("--roundtrip-report", required=True)
    seal.add_argument("--quarantine")

    verify_pass = commands.add_parser(
        "verify-pass", help="rehash and validate one existing PASS job"
    )
    verify_pass.add_argument("--job-dir", required=True)

    failure = commands.add_parser(
        "record-failure", help="durably quarantine one failed external job stage"
    )
    failure.add_argument("--job-dir", required=True)
    failure.add_argument("--stage", required=True)
    failure.add_argument("--code", required=True)
    detail_group = failure.add_mutually_exclusive_group(required=True)
    detail_group.add_argument("--detail")
    detail_group.add_argument("--detail-file")
    failure.add_argument("--quarantine")

    commit = commands.add_parser("commit", help="publish only sealed PASS jobs")
    commit.add_argument("--jobs-root", required=True)
    commit.add_argument("--output-root", required=True)
    commit.add_argument("--seed", default="cad-vla-canonical-v1")
    commit.add_argument("--train-percent", type=int, default=80)
    commit.add_argument("--val-percent", type=int, default=10)
    commit.add_argument("--quarantine")

    validate = commands.add_parser("validate-admission", help="validate before training")
    validate.add_argument("--admission", required=True)
    validate.add_argument("--train-manifest", required=True)
    validate.add_argument("--val-manifest", required=True)
    validate.add_argument("--test-manifest", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "merge":
        result = merge_prepared_manifests(
            args.input, args.output, quarantine=args.quarantine
        )
    elif args.command == "prepare-jobs":
        result = create_jobs(
            args.manifest,
            args.jobs_root,
            config_files=args.config,
            vocab_files=args.vocab,
            contract_files=args.contract,
            thresholds=_load_mapping(args.thresholds_json, label="thresholds"),
            tensorization_fingerprint=_load_mapping(
                args.tensorization_fingerprint_json,
                label="tensorization fingerprint",
            ),
            implementation_revision=args.implementation_revision,
            quarantine=args.quarantine,
        )
    elif args.command == "seal":
        result = seal_job(
            args.job_dir,
            args.surrogate_manifest,
            args.roundtrip_report,
            quarantine=args.quarantine,
        )
    elif args.command == "verify-pass":
        result = verify_job_pass(args.job_dir)
    elif args.command == "record-failure":
        result = record_job_failure(
            args.job_dir,
            stage=args.stage,
            code=args.code,
            detail=args.detail,
            detail_file=args.detail_file,
            quarantine=args.quarantine,
        )
    elif args.command == "commit":
        result = commit_dataset(
            args.jobs_root,
            args.output_root,
            seed=args.seed,
            train_percent=args.train_percent,
            val_percent=args.val_percent,
            quarantine=args.quarantine,
        )
    else:
        result = validate_admission_contract(
            args.admission,
            args.train_manifest,
            args.val_manifest,
            args.test_manifest,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
