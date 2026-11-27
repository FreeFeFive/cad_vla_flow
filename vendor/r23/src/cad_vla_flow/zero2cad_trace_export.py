"""Shardable exporter for strict, frame-complete Zero-to-CAD traces.

This intentionally mirrors the upstream exporter interface, but every worker
uses :mod:`cad_vla_flow.zero_to_cad_strict_runtime`.  In particular,
``--worker-mode subprocess`` never falls back to the upstream frame-incomplete
worker module.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Iterator, Mapping

from cad_foundation.data.cad_geometry_quality import DEFAULT_MAX_ABS_COORDINATE
from cad_foundation.data.export_zero_to_cad_prefix_states import (
    bounded_futures,
    iter_huggingface_rows,
    iter_jsonl_rows,
    iter_parquet_rows,
    make_job,
    selected_rows,
    state_rows_from_trace,
    validate_trace_requirements,
)

from cad_vla_flow.zero_to_cad_strict_runtime import (
    SOURCE_HASH_CONTRACT,
    STRICT_TRACE_SCHEMA,
    cadquery_source_sha256,
    execute_job,
)


FAILURE_SCHEMA = "cad_vla_flow.zero_to_cad.strict_trace_failure.v1"
SUMMARY_SCHEMA = "cad_vla_flow.zero_to_cad.strict_trace_export_summary.v1"


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _strict_validate(
    trace: dict[str, Any],
    *,
    require_face_count_match: bool,
    require_operation_coverage: bool,
) -> None:
    if trace.get("schema") != STRICT_TRACE_SCHEMA:
        raise ValueError(
            f"cached trace uses {trace.get('schema')!r}, required {STRICT_TRACE_SCHEMA!r}"
        )
    validate_trace_requirements(
        trace,
        require_face_count_match=require_face_count_match,
        require_operation_coverage=require_operation_coverage,
    )


def _cache_identity_error(trace: Mapping[str, Any], job: Mapping[str, Any]) -> str | None:
    metadata = trace.get("source_metadata") or {}
    if not isinstance(metadata, Mapping):
        return "trace.source_metadata is not an object"
    expected = {
        "cadquery_source_sha256": cadquery_source_sha256(str(job.get("source") or "")),
        "cadquery_source_hash_contract": SOURCE_HASH_CONTRACT,
        "source_file": job.get("source_file"),
        "source_row_index": job.get("source_row_index"),
        "official_split": str(job.get("split", "train")),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            return f"cache identity mismatch for {key}: {metadata.get(key)!r} != {value!r}"
    if str(trace.get("episode_id")) != str(job.get("sample_id")):
        return "cache identity mismatch for episode_id/sample_id"
    if str(trace.get("split")) != str(job.get("split")):
        return "cache identity mismatch for official split"
    return None


def cache_identity_matches(trace: Mapping[str, Any], job: Mapping[str, Any]) -> bool:
    """Return whether an existing trace is authoritative for the current job."""

    return _cache_identity_error(trace, job) is None


def _failure(job: dict[str, Any], exc: Exception) -> dict[str, Any]:
    return {
        "schema": FAILURE_SCHEMA,
        "sample_id": str(job.get("sample_id")),
        "split": job.get("split"),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "source_file": job.get("source_file"),
        "source_row_index": job.get("source_row_index"),
    }


def process_job(
    job: dict[str, Any],
    *,
    skip_existing: bool,
    require_face_count_match: bool,
    require_operation_coverage: bool,
) -> dict[str, Any]:
    out_root = Path(job["out_root"])
    trace_path = out_root / "traces" / f"{job['sample_id']}.json"
    failure_path = out_root / "failures" / f"{job['sample_id']}.json"
    if skip_existing and trace_path.is_file():
        try:
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            _strict_validate(
                trace,
                require_face_count_match=require_face_count_match,
                require_operation_coverage=require_operation_coverage,
            )
            identity_error = _cache_identity_error(trace, job)
            if identity_error is not None:
                raise ValueError(identity_error)
            return {"status": "existing", "sample_id": job["sample_id"]}
        except Exception:
            trace_path.unlink(missing_ok=True)
    try:
        trace = execute_job(job)
        _strict_validate(
            trace,
            require_face_count_match=require_face_count_match,
            require_operation_coverage=require_operation_coverage,
        )
        identity_error = _cache_identity_error(trace, job)
        if identity_error is not None:
            raise RuntimeError(identity_error)
        _atomic_json(trace_path, trace)
        failure_path.unlink(missing_ok=True)
        return {"status": "ok", "sample_id": job["sample_id"]}
    except Exception as exc:
        failure = _failure(job, exc)
        _atomic_json(failure_path, failure)
        return {"status": "failed", "sample_id": job["sample_id"]}


def process_job_entry(payload: tuple[dict[str, Any], bool, bool, bool]) -> dict[str, Any]:
    job, skip_existing, require_faces, require_coverage = payload
    return process_job(
        job,
        skip_existing=skip_existing,
        require_face_count_match=require_faces,
        require_operation_coverage=require_coverage,
    )


def subprocess_job_entry(
    payload: tuple[dict[str, Any], bool, bool, bool, float]
) -> dict[str, Any]:
    job, skip_existing, require_faces, require_coverage, timeout = payload
    out_root = Path(job["out_root"])
    trace_path = out_root / "traces" / f"{job['sample_id']}.json"
    failure_path = out_root / "failures" / f"{job['sample_id']}.json"
    if skip_existing and trace_path.is_file():
        try:
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            _strict_validate(
                trace,
                require_face_count_match=require_faces,
                require_operation_coverage=require_coverage,
            )
            identity_error = _cache_identity_error(trace, job)
            if identity_error is not None:
                raise ValueError(identity_error)
            return {"status": "existing", "sample_id": job["sample_id"]}
        except Exception:
            trace_path.unlink(missing_ok=True)
    jobs_root = out_root / ".strict_jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(
            prefix=f"{job['sample_id']}-", dir=jobs_root
        ) as directory:
            root = Path(directory)
            job_path = root / "job.json"
            result_path = root / "result.json"
            job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cad_vla_flow.zero_to_cad_strict_runtime",
                    "--job",
                    str(job_path),
                    "--result",
                    str(result_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=max(1.0, float(timeout)),
                check=False,
            )
            result = (
                json.loads(result_path.read_text(encoding="utf-8"))
                if result_path.is_file()
                else {}
            )
            if completed.returncode != 0 or not result.get("ok"):
                raise RuntimeError(
                    str(
                        result.get("error")
                        or completed.stderr[-2000:]
                        or "strict isolated worker failed"
                    )
                )
            trace = result["trace"]
            _strict_validate(
                trace,
                require_face_count_match=require_faces,
                require_operation_coverage=require_coverage,
            )
            identity_error = _cache_identity_error(trace, job)
            if identity_error is not None:
                raise RuntimeError(identity_error)
            _atomic_json(trace_path, trace)
            failure_path.unlink(missing_ok=True)
            return {"status": "ok", "sample_id": job["sample_id"]}
    except Exception as exc:
        _atomic_json(failure_path, _failure(job, exc))
        return {"status": "failed", "sample_id": job["sample_id"]}


def _rows(args: argparse.Namespace, split: str) -> Iterator[dict[str, Any]]:
    if args.jsonl:
        source: Iterable[dict[str, Any]] = iter_jsonl_rows(args.jsonl.resolve())
    elif args.hf_dataset:
        source = iter_huggingface_rows(args.hf_dataset, split)
    else:
        source = iter_parquet_rows(
            args.dataset_root.resolve(), split, batch_size=args.parquet_batch_size
        )
    return selected_rows(
        source,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        limit=args.limit,
    )


def _atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            count += 1
    temporary.replace(path)
    return count


def export_split(args: argparse.Namespace, split: str) -> dict[str, Any]:
    started = time.perf_counter()
    normalized = "val" if split.lower() in {"val", "valid", "validation"} else split.lower()
    out_root = args.out_root.resolve()
    manifests = out_root / "manifests"
    suffix = (
        f"_shard_{args.shard_index:05d}_of_{args.num_shards:05d}"
        if args.num_shards > 1
        else ""
    )
    jobs = (
        make_job(
            row,
            split=normalized,
            out_root=out_root,
            point_count=args.point_count,
            tessellation_tolerance=args.tessellation_tolerance,
            max_entities=args.max_entities,
            max_abs_coordinate=args.max_abs_coordinate,
        )
        for row in _rows(args, split)
    )
    if args.worker_mode == "subprocess":
        payloads = (
            (
                job,
                args.skip_existing,
                args.require_face_count_match,
                args.require_operation_coverage,
                args.sample_timeout,
            )
            for job in jobs
        )
        executor_class = ThreadPoolExecutor
        submit = subprocess_job_entry
        executor_kwargs: dict[str, Any] = {"max_workers": args.num_workers}
    else:
        payloads = (
            (
                job,
                args.skip_existing,
                args.require_face_count_match,
                args.require_operation_coverage,
            )
            for job in jobs
        )
        executor_class = ProcessPoolExecutor
        submit = process_job_entry
        executor_kwargs = {
            "max_workers": args.num_workers,
            "mp_context": mp.get_context("spawn"),
            "max_tasks_per_child": max(1, args.max_tasks_per_child),
        }
    results: list[dict[str, Any]] = []
    with executor_class(**executor_kwargs) as executor:
        results.extend(
            bounded_futures(
                executor,
                submit,
                payloads,
                max_pending=max(args.num_workers * 2, 1),
            )
        )
    results.sort(key=lambda item: str(item["sample_id"]))
    successful_ids = [
        str(item["sample_id"])
        for item in results
        if item.get("status") in {"ok", "existing"}
    ]
    failed_ids = [
        str(item["sample_id"])
        for item in results
        if item.get("status") == "failed"
    ]

    def traces() -> Iterator[dict[str, Any]]:
        for sample_id in successful_ids:
            yield json.loads(
                (out_root / "traces" / f"{sample_id}.json").read_text(
                    encoding="utf-8"
                )
            )

    trace_manifest = manifests / f"zero_to_cad_{normalized}_strict_traces{suffix}.jsonl"
    trace_count = _atomic_jsonl(trace_manifest, traces())

    def states() -> Iterator[dict[str, Any]]:
        for trace in traces():
            yield from state_rows_from_trace(trace)

    state_manifest = manifests / f"zero_to_cad_{normalized}_strict_states{suffix}.jsonl"
    state_count = _atomic_jsonl(state_manifest, states())

    def failures() -> Iterator[dict[str, Any]]:
        for sample_id in failed_ids:
            path = out_root / "failures" / f"{sample_id}.json"
            if path.is_file():
                yield json.loads(path.read_text(encoding="utf-8"))

    failure_manifest = manifests / f"zero_to_cad_{normalized}_strict_failures{suffix}.jsonl"
    _atomic_jsonl(failure_manifest, failures())
    statuses = Counter(str(item.get("status")) for item in results)
    summary = {
        "schema": SUMMARY_SCHEMA,
        "strict_trace_schema": STRICT_TRACE_SCHEMA,
        "split": normalized,
        "input_jobs": len(results),
        "trace_rows": trace_count,
        "state_rows": state_count,
        "failed_rows": len(failed_ids),
        "status_counts": dict(sorted(statuses.items())),
        "trace_manifest": trace_manifest.as_posix(),
        "state_manifest": state_manifest.as_posix(),
        "failure_manifest": failure_manifest.as_posix(),
        "worker_module": "cad_vla_flow.zero_to_cad_strict_runtime",
        "worker_mode": args.worker_mode,
        "elapsed_seconds": time.perf_counter() - started,
    }
    summary_path = manifests / f"zero_to_cad_{normalized}_strict_export_summary{suffix}.json"
    _atomic_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export frame-complete executable Zero-to-CAD traces."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-root", type=Path)
    source.add_argument("--hf-dataset", type=str)
    source.add_argument("--jsonl", type=Path)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--worker-mode", choices=("process", "subprocess"), default="subprocess")
    parser.add_argument("--sample-timeout", type=float, default=180.0)
    parser.add_argument("--max-tasks-per-child", type=int, default=32)
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--tessellation-tolerance", type=float, default=0.1)
    parser.add_argument("--max-entities", type=int, default=256)
    parser.add_argument("--max-abs-coordinate", type=float, default=DEFAULT_MAX_ABS_COORDINATE)
    parser.add_argument("--parquet-batch-size", type=int, default=64)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--require-face-count-match", action="store_true")
    parser.add_argument("--require-operation-coverage", action="store_true")
    args = parser.parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")
    if args.num_workers <= 0:
        parser.error("num-workers must be positive")
    if not math.isfinite(args.max_abs_coordinate) or args.max_abs_coordinate <= 0.0:
        parser.error("max-abs-coordinate must be finite and positive")
    for split in [part.strip() for part in args.splits.split(",") if part.strip()]:
        export_split(args, split)


if __name__ == "__main__":
    main()
