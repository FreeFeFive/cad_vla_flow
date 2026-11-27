"""Row-isolated wrapper for authoritative CAD-VLA Point-Delta labels.

Each source row is passed, unchanged except for explicit source provenance and
absolute surface paths, through a one-row temporary manifest to
``cad_foundation.data.build_fusion_point_delta_labels``.  This module does not
reimplement Point-Delta geometry.  It adds content-addressed assets, atomic
records, deterministic publication, failure quarantine, and strict resume
fingerprints around that authority.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from typing import Any, Mapping, Sequence

import numpy as np

from cad_vla_flow.canonical_dataset import canonical_sha256
from cad_vla_flow.export_strict_candidates import (
    ResumeFingerprintMismatch,
    _atomic_json,
    _sha256_file,
)
from cad_vla_flow.summary_hash import summary_content_sha256, summary_hash_metadata


SCHEMA = "cad_vla_flow.resumable_point_delta_build.v1"
STATE_SCHEMA = "cad_vla_flow.resumable_point_delta_state.v1"
RECORD_SCHEMA = "cad_vla_flow.resumable_point_delta_record.v1"
AUTHORITY_MODULE = "cad_foundation.data.build_fusion_point_delta_labels"


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".point_delta.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _authority_path() -> Path:
    module = __import__(AUTHORITY_MODULE, fromlist=["__file__"])
    return Path(module.__file__).resolve()


def _parameters(
    *,
    spacing_multiplier: float,
    relative_distance_floor: float,
    normal_angle_degrees: float,
) -> dict[str, float]:
    result = {
        "spacing_multiplier": float(spacing_multiplier),
        "relative_distance_floor": float(relative_distance_floor),
        "normal_angle_degrees": float(normal_angle_degrees),
    }
    if result["spacing_multiplier"] <= 0.0:
        raise ValueError("spacing_multiplier must be positive")
    if result["relative_distance_floor"] <= 0.0:
        raise ValueError("relative_distance_floor must be positive")
    if not 0.0 < result["normal_angle_degrees"] < 180.0:
        raise ValueError("normal_angle_degrees must be in (0, 180)")
    return result


def _invocation_payload(
    *,
    manifest: Path,
    output_manifest: Path,
    label_root: Path,
    source_dataset: str,
    source_split: str,
    parameters: Mapping[str, float],
) -> dict[str, Any]:
    implementation = Path(__file__).resolve()
    authority = _authority_path()
    payload: dict[str, Any] = {
        "schema": STATE_SCHEMA,
        "source_manifest": manifest.as_posix(),
        "source_manifest_sha256": _sha256_file(manifest),
        "output_manifest": output_manifest.as_posix(),
        "label_root": label_root.as_posix(),
        "source_dataset": source_dataset,
        "source_split": source_split,
        "parameters": dict(parameters),
        "implementation_sha256": _sha256_file(implementation),
        "authoritative_module": AUTHORITY_MODULE,
        "authoritative_builder_sha256": _sha256_file(authority),
        "strict_authoritative_invocation": True,
        "workers_per_row": 1,
    }
    return {**payload, "invocation_sha256": canonical_sha256(payload)}


def _source_identity(
    row: Mapping[str, Any], *, source_dataset: str, source_split: str
) -> dict[str, Any]:
    result = copy.deepcopy(dict(row))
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
    transition = str(result.get("transition_id") or result.get("sample_id") or "")
    if not transition:
        raise ValueError("transition_id/sample_id is missing")
    result.setdefault("sample_id", transition)
    result.setdefault("transition_id", transition)
    return result


def _resolve_surface_paths(
    row: dict[str, Any], *, manifest_parent: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    result = copy.deepcopy(row)
    bindings: list[dict[str, Any]] = []
    for role in ("current", "next", "goal"):
        block = result.get(role)
        if not isinstance(block, dict):
            bindings.append({"role": role, "missing": True, "reason": "block"})
            continue
        raw_path = block.get("surface_point_path")
        if not isinstance(raw_path, str) or not raw_path:
            bindings.append({"role": role, "missing": True, "reason": "path"})
            continue
        path = Path(raw_path)
        path = path.resolve() if path.is_absolute() else (manifest_parent / path).resolve()
        block["surface_point_path"] = path.as_posix()
        if path.is_file():
            bindings.append(
                {
                    "role": role,
                    "path": path.as_posix(),
                    "sha256": _sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
        else:
            bindings.append(
                {"role": role, "path": path.as_posix(), "missing": True}
            )
    return result, bindings


def _row_content(
    *,
    raw_line: str,
    row: Mapping[str, Any] | None,
    manifest_parent: Path,
    source_dataset: str,
    source_split: str,
    parameters: Mapping[str, float],
    authority_sha256: str,
    implementation_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    normalized: dict[str, Any] | None = None
    bindings: list[dict[str, Any]] = []
    identity_error: str | None = None
    if row is not None:
        try:
            normalized = _source_identity(
                row,
                source_dataset=source_dataset,
                source_split=source_split,
            )
            normalized, bindings = _resolve_surface_paths(
                normalized, manifest_parent=manifest_parent
            )
        except Exception as exc:
            identity_error = f"{type(exc).__name__}: {exc}"
    payload: dict[str, Any] = {
        "schema": "cad_vla_flow.point_delta_row_content.v1",
        "raw_line_sha256": hashlib.sha256(raw_line.encode("utf-8")).hexdigest(),
        "canonical_row_sha256": (
            canonical_sha256(normalized) if normalized is not None else None
        ),
        "source_dataset": source_dataset,
        "source_split": source_split,
        "surface_assets": bindings,
        "parameters": dict(parameters),
        "authoritative_builder_sha256": authority_sha256,
        "implementation_sha256": implementation_sha256,
        "identity_error": identity_error,
    }
    payload["row_content_sha256"] = canonical_sha256(payload)
    return payload, normalized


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


def _quarantine(
    *,
    row_index: int,
    row: Mapping[str, Any] | None,
    source_dataset: str,
    source_split: str,
    row_content_sha256: str,
    stage: str,
    code: str,
    detail: str,
    exception: Exception | None = None,
) -> dict[str, Any]:
    transition = (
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
        trace = traceback.format_exc()
        if trace.strip() != "NoneType: None":
            error["traceback_tail"] = trace[-4000:]
    return {
        "schema": SCHEMA,
        "source_row_index": row_index,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "transition_id": transition,
        "row_content_sha256": row_content_sha256,
        "error": error,
    }


def _run_authoritative_builder(
    *,
    input_manifest: Path,
    output_manifest: Path,
    label_root: Path,
    summary_path: Path,
    parameters: Mapping[str, float],
) -> None:
    command = [
        sys.executable,
        "-m",
        AUTHORITY_MODULE,
        "--manifest",
        str(input_manifest),
        "--out",
        str(output_manifest),
        "--label-root",
        str(label_root),
        "--summary",
        str(summary_path),
        "--workers",
        "1",
        "--limit",
        "1",
        "--spacing-multiplier",
        format(parameters["spacing_multiplier"], ".17g"),
        "--relative-distance-floor",
        format(parameters["relative_distance_floor"], ".17g"),
        "--normal-angle-degrees",
        format(parameters["normal_angle_degrees"], ".17g"),
        "--strict",
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "authoritative Point-Delta builder failed: "
            f"returncode={completed.returncode}; stdout_tail={completed.stdout[-2000:]!r}; "
            f"stderr_tail={completed.stderr[-2000:]!r}"
        )


def _npz_semantic_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as archive:
        for key in sorted(archive.files):
            array = np.ascontiguousarray(archive[key])
            header = {
                "key": key,
                "dtype": array.dtype.str,
                "shape": list(array.shape),
            }
            digest.update(canonical_sha256(header).encode("ascii"))
            digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _build_one_row(
    *,
    row: dict[str, Any],
    row_index: int,
    row_content: Mapping[str, Any],
    label_root: Path,
    parameters: Mapping[str, float],
) -> dict[str, Any]:
    missing = [
        binding
        for binding in row_content["surface_assets"]
        if binding.get("missing") is True
    ]
    roles = {binding.get("role") for binding in row_content["surface_assets"]}
    if missing or roles != {"current", "next", "goal"}:
        raise FileNotFoundError(
            "missing current/next/goal surface assets: "
            + json.dumps(missing, ensure_ascii=False, sort_keys=True)
        )
    transition = str(row["transition_id"])
    key = str(row_content["row_content_sha256"])
    with tempfile.TemporaryDirectory(prefix="cad_vla_point_delta_row_") as temporary:
        attempt = Path(temporary)
        input_manifest = attempt / "input.jsonl"
        output_manifest = attempt / "output.jsonl"
        attempt_labels = attempt / "labels"
        summary_path = attempt / "summary.json"
        input_manifest.write_text(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        _run_authoritative_builder(
            input_manifest=input_manifest,
            output_manifest=output_manifest,
            label_root=attempt_labels,
            summary_path=summary_path,
            parameters=parameters,
        )
        lines = [
            line
            for line in output_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(lines) != 1:
            raise RuntimeError(
                "authoritative Point-Delta builder did not emit exactly one row"
            )
        prepared = json.loads(lines[0])
        if str(prepared.get("transition_id") or prepared.get("sample_id") or "") != (
            transition
        ):
            raise RuntimeError("authoritative Point-Delta transition identity changed")
        temporary_label = Path(str(prepared.get("change_supervision_path") or ""))
        if not temporary_label.is_file():
            raise RuntimeError("authoritative Point-Delta label asset is missing")
        semantic_sha256 = _npz_semantic_sha256(temporary_label)
        label_bytes = temporary_label.read_bytes()
        label_sha256 = hashlib.sha256(label_bytes).hexdigest()
        final_label = label_root / key[:2] / f"{key}.point_delta.npz"
        if final_label.is_file():
            if _npz_semantic_sha256(final_label) != semantic_sha256:
                raise RuntimeError(
                    "content-addressed Point-Delta label has different semantic arrays: "
                    f"{final_label}"
                )
            label_sha256 = _sha256_file(final_label)
        else:
            _atomic_write_bytes(final_label, label_bytes)
        prepared["change_supervision_path"] = final_label.resolve().as_posix()
        prepared["change_supervision_sha256"] = label_sha256
        prepared["point_delta_build"] = {
            "schema": SCHEMA,
            "source_row_index": row_index,
            "row_content_sha256": key,
            "surface_assets": copy.deepcopy(row_content["surface_assets"]),
            "parameters": dict(parameters),
            "authoritative_module": AUTHORITY_MODULE,
            "authoritative_builder_sha256": row_content[
                "authoritative_builder_sha256"
            ],
            "label_sha256": label_sha256,
            "label_semantic_sha256": semantic_sha256,
        }
        return prepared


def _commit_outputs(
    *,
    record_dir: Path,
    row_count: int,
    output_manifest: Path,
    quarantine_manifest: Path,
) -> dict[str, Any]:
    prepared_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    flags: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    operations: Counter[str] = Counter()
    for index in range(row_count):
        record = json.loads(_record_path(record_dir, index).read_text(encoding="utf-8"))
        payload = record["payload"]
        if record["outcome"] == "prepared":
            prepared_rows.append(payload)
            supervision = payload.get("change_supervision") or {}
            statuses[str(supervision.get("status") or "unknown")] += 1
            flags.update(str(value) for value in supervision.get("quality_flags") or [])
            operation = str((payload.get("macro_action") or {}).get("operation") or "")
            operations[operation] += 1
        elif record["outcome"] == "quarantined":
            quarantine_rows.append(payload)
        else:
            raise RuntimeError(f"invalid Point-Delta record outcome at row {index}")

    def atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        payload = "".join(
            json.dumps(
                dict(row),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
            for row in rows
        ).encode("utf-8")
        _atomic_write_bytes(path, payload)

    atomic_jsonl(output_manifest, prepared_rows)
    atomic_jsonl(quarantine_manifest, quarantine_rows)
    return {
        "prepared_rows": len(prepared_rows),
        "quarantined_rows": len(quarantine_rows),
        "status_counts": dict(sorted(statuses.items())),
        "quality_flags": dict(sorted(flags.items())),
        "operations": dict(sorted(operations.items())),
    }


def build_point_delta_labels_resumable(
    *,
    manifest: Path,
    output_manifest: Path,
    label_root: Path,
    source_dataset: str,
    source_split: str,
    spacing_multiplier: float = 1.75,
    relative_distance_floor: float = 2.5e-4,
    normal_angle_degrees: float = 35.0,
    resume: bool = True,
) -> dict[str, Any]:
    manifest = manifest.resolve()
    output_manifest = output_manifest.resolve()
    label_root = label_root.resolve()
    source_dataset = str(source_dataset).strip()
    source_split = str(source_split).strip()
    if not source_dataset or not source_split:
        raise ValueError("source_dataset and source_split must be non-empty")
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    parameters = _parameters(
        spacing_multiplier=spacing_multiplier,
        relative_distance_floor=relative_distance_floor,
        normal_angle_degrees=normal_angle_degrees,
    )
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    label_root.mkdir(parents=True, exist_ok=True)
    quarantine_manifest = output_manifest.with_suffix(".quarantine.jsonl")
    summary_path = output_manifest.with_suffix(".summary.json")
    state_path = output_manifest.with_suffix(".state.json")
    record_dir = output_manifest.parent / f".{output_manifest.name}.records"
    invocation = _invocation_payload(
        manifest=manifest,
        output_manifest=output_manifest,
        label_root=label_root,
        source_dataset=source_dataset,
        source_split=source_split,
        parameters=parameters,
    )
    if state_path.exists():
        if not resume:
            raise FileExistsError(f"Point-Delta state already exists: {state_path}")
        existing = json.loads(state_path.read_text(encoding="utf-8"))
        if existing.get("invocation_sha256") != invocation["invocation_sha256"]:
            raise ResumeFingerprintMismatch(
                "Point-Delta build invocation changed; use a new output manifest"
            )
    else:
        occupied = [
            path
            for path in (output_manifest, quarantine_manifest, summary_path)
            if path.exists()
        ]
        if occupied:
            raise FileExistsError(
                "Point-Delta outputs exist without matching state: "
                + ", ".join(path.as_posix() for path in occupied)
            )
        _atomic_json(state_path, invocation)

    record_dir.mkdir(parents=True, exist_ok=True)
    authority_sha256 = str(invocation["authoritative_builder_sha256"])
    implementation_sha256 = str(invocation["implementation_sha256"])
    seen: set[str] = set()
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
            content, normalized = _row_content(
                raw_line=raw_line,
                row=row,
                manifest_parent=manifest.parent,
                source_dataset=source_dataset,
                source_split=source_split,
                parameters=parameters,
                authority_sha256=authority_sha256,
                implementation_sha256=implementation_sha256,
            )
            decision_sha256 = canonical_sha256({"prepared_transition_ids": sorted(seen)})
            record_path = _record_path(record_dir, row_index)
            record = _load_record(
                record_path,
                row_content_sha256=str(content["row_content_sha256"]),
                decision_context_sha256=decision_sha256,
            )
            if record is not None and record["outcome"] == "prepared":
                cached = record["payload"]
                label = Path(str(cached.get("change_supervision_path") or ""))
                if (
                    not label.is_file()
                    or _sha256_file(label) != cached.get("change_supervision_sha256")
                    or _npz_semantic_sha256(label)
                    != (cached.get("point_delta_build") or {}).get(
                        "label_semantic_sha256"
                    )
                ):
                    record = None
            if record is None:
                if parse_error is not None:
                    payload = _quarantine(
                        row_index=row_index,
                        row=None,
                        source_dataset=source_dataset,
                        source_split=source_split,
                        row_content_sha256=str(content["row_content_sha256"]),
                        stage="manifest_parse",
                        code=type(parse_error).__name__,
                        detail=f"physical line {physical_line}: {parse_error}",
                        exception=parse_error,
                    )
                    outcome = "quarantined"
                elif normalized is None:
                    payload = _quarantine(
                        row_index=row_index,
                        row=row,
                        source_dataset=source_dataset,
                        source_split=source_split,
                        row_content_sha256=str(content["row_content_sha256"]),
                        stage="row_identity",
                        code="invalid_source_identity",
                        detail=str(content.get("identity_error")),
                    )
                    outcome = "quarantined"
                else:
                    try:
                        transition = str(normalized["transition_id"])
                        if transition in seen:
                            raise ValueError(f"duplicate transition_id: {transition}")
                        payload = _build_one_row(
                            row=normalized,
                            row_index=row_index,
                            row_content=content,
                            label_root=label_root,
                            parameters=parameters,
                        )
                        outcome = "prepared"
                    except Exception as exc:
                        payload = _quarantine(
                            row_index=row_index,
                            row=normalized,
                            source_dataset=source_dataset,
                            source_split=source_split,
                            row_content_sha256=str(content["row_content_sha256"]),
                            stage="point_delta_build",
                            code=type(exc).__name__,
                            detail=str(exc),
                            exception=exc,
                        )
                        outcome = "quarantined"
                record = {
                    "schema": RECORD_SCHEMA,
                    "source_row_index": row_index,
                    "row_content_sha256": content["row_content_sha256"],
                    "decision_context_sha256": decision_sha256,
                    "outcome": outcome,
                    "payload": payload,
                }
                _atomic_json(record_path, record)
            if record["outcome"] == "prepared":
                prepared = record["payload"]
                transition = str(
                    prepared.get("transition_id") or prepared.get("sample_id") or ""
                )
                if not transition or transition in seen:
                    raise RuntimeError(
                        "cached Point-Delta record violates transition uniqueness: "
                        f"{transition!r}"
                    )
                seen.add(transition)

    statistics = _commit_outputs(
        record_dir=record_dir,
        row_count=source_rows,
        output_manifest=output_manifest,
        quarantine_manifest=quarantine_manifest,
    )
    stale_records = sum(
        1
        for path in record_dir.glob("row_*.json")
        if int(path.stem.rsplit("_", 1)[-1]) >= source_rows
    )
    prepared_count = int(statistics["prepared_rows"])
    quarantined_count = int(statistics["quarantined_rows"])
    status = (
        "PASS"
        if quarantined_count == 0
        else ("PARTIAL" if prepared_count else "FAIL")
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
        "label_root": label_root.as_posix(),
        "parameters": parameters,
        "invocation_sha256": invocation["invocation_sha256"],
        "input_fingerprints": invocation,
        "all_rows_prepared": quarantined_count == 0,
        "failure_isolation_enabled": True,
        "content_addressed_assets": True,
        "strict_authoritative_invocation": True,
        "stale_resume_record_count": stale_records,
        **summary_hash_metadata(),
        **statistics,
    }
    summary["summary_content_sha256"] = summary_content_sha256(summary)
    _atomic_json(summary_path, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", "--out", dest="output_manifest", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--source-dataset", required=True)
    parser.add_argument("--source-split", required=True)
    parser.add_argument("--spacing-multiplier", type=float, default=1.75)
    parser.add_argument("--relative-distance-floor", type=float, default=2.5e-4)
    parser.add_argument("--normal-angle-degrees", type=float, default=35.0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_point_delta_labels_resumable(
        manifest=args.manifest,
        output_manifest=args.output_manifest,
        label_root=args.label_root,
        source_dataset=args.source_dataset,
        source_split=args.source_split,
        spacing_multiplier=args.spacing_multiplier,
        relative_distance_floor=args.relative_distance_floor,
        normal_angle_degrees=args.normal_angle_degrees,
        resume=args.resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
