"""Build executable prefix trajectories from Zero-to-CAD parquet rows.

The exporter is resumable and shardable.  It reads only the lightweight source
columns from parquet, executes each CadQuery program through the AST tracer, and
writes both per-episode traces and a flat state manifest for optional BRep graph
extraction.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Iterator

from tqdm import tqdm

from cad_foundation.data.zero_to_cad_runtime import execute_job
from cad_foundation.data.cad_geometry_quality import (
    DEFAULT_MAX_ABS_COORDINATE,
    inspect_zero_to_cad_trace,
)


SOURCE_COLUMNS = (
    "uuid",
    "cadquery_file",
    "num_faces",
    "cadquery_ops_json",
    "cadquery_ops_count",
)


def _looks_like_python(value: bytes) -> bool:
    sample = value.lstrip()[:128]
    return b"import " in sample or b"from " in sample or b"result" in sample


def decode_cadquery_source(value: Any) -> str:
    """Decode HF binary, viewer base64, or datasets-style byte payloads."""

    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            value = value["bytes"]
        elif value.get("path"):
            value = Path(value["path"]).read_bytes()
    if isinstance(value, bytearray):
        value = bytes(value)
    if isinstance(value, bytes):
        if _looks_like_python(value):
            return value.decode("utf-8")
        try:
            decoded = base64.b64decode(value, validate=True)
            if _looks_like_python(decoded):
                return decoded.decode("utf-8")
        except Exception:
            pass
        return value.decode("utf-8")
    if isinstance(value, str):
        if "\n" in value or value.lstrip().startswith(("import ", "from ")):
            return value
        try:
            decoded = base64.b64decode(value.encode("ascii"), validate=True)
            if _looks_like_python(decoded):
                return decoded.decode("utf-8")
        except Exception:
            pass
        return value
    raise TypeError(f"Unsupported cadquery_file payload: {type(value)!r}")


def _split_names(split: str) -> list[str]:
    lowered = str(split).lower()
    if lowered in {"val", "valid", "validation"}:
        return ["validation", "val", "valid"]
    return [lowered]


def discover_parquet_files(dataset_root: Path, split: str) -> list[Path]:
    candidates: list[Path] = []
    for name in _split_names(split):
        patterns = (
            f"data/{name}-*.parquet",
            f"data/{name}/*.parquet",
            f"{name}-*.parquet",
            f"{name}/*.parquet",
            f"**/{name}-*.parquet",
        )
        for pattern in patterns:
            candidates.extend(dataset_root.glob(pattern))
    unique = sorted({path.resolve() for path in candidates if path.is_file()})
    if not unique:
        raise FileNotFoundError(
            f"No parquet files found for split={split!r} under {dataset_root}. "
            "Expected a Hugging Face dataset snapshot containing data/*.parquet."
        )
    return unique


def iter_parquet_rows(dataset_root: Path, split: str, *, batch_size: int = 64) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError("Zero-to-CAD parquet reading requires pyarrow (`pip install pyarrow`).") from exc
    global_index = 0
    for path in discover_parquet_files(dataset_root, split):
        parquet = pq.ParquetFile(path)
        available = set(parquet.schema_arrow.names)
        columns = [column for column in SOURCE_COLUMNS if column in available]
        required = {"uuid", "cadquery_file"}
        if not required.issubset(columns):
            raise ValueError(f"Parquet {path} is missing required columns {sorted(required - set(columns))}")
        for batch in parquet.iter_batches(batch_size=max(1, batch_size), columns=columns):
            for row in batch.to_pylist():
                row["_source_file"] = path.as_posix()
                row["_source_row_index"] = global_index
                global_index += 1
                yield row


def iter_jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_source_file"] = path.resolve().as_posix()
            row["_source_row_index"] = index
            yield row


def iter_huggingface_rows(dataset_name: str, split: str) -> Iterator[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError("Direct Hugging Face streaming requires `pip install datasets`.") from exc
    hf_split = "validation" if split.lower() in {"val", "valid", "validation"} else split
    dataset = load_dataset(dataset_name, split=hf_split, streaming=True)
    for index, row in enumerate(dataset):
        selected = {key: row.get(key) for key in SOURCE_COLUMNS}
        selected["_source_file"] = f"hf://{dataset_name}/{hf_split}"
        selected["_source_row_index"] = index
        yield selected


def selected_rows(
    rows: Iterable[dict[str, Any]],
    *,
    num_shards: int,
    shard_index: int,
    limit: int,
) -> Iterator[dict[str, Any]]:
    emitted = 0
    for index, row in enumerate(rows):
        if index % num_shards != shard_index:
            continue
        yield row
        emitted += 1
        if limit > 0 and emitted >= limit:
            break


def make_job(
    row: dict[str, Any],
    *,
    split: str,
    out_root: Path,
    point_count: int,
    tessellation_tolerance: float,
    max_entities: int,
    max_abs_coordinate: float = DEFAULT_MAX_ABS_COORDINATE,
) -> dict[str, Any]:
    return {
        "sample_id": str(row["uuid"]),
        "split": "val" if split.lower() in {"val", "valid", "validation"} else split.lower(),
        "source": decode_cadquery_source(row["cadquery_file"]),
        "num_faces": int(row["num_faces"]) if row.get("num_faces") is not None else None,
        "cadquery_ops_json": row.get("cadquery_ops_json"),
        "cadquery_ops_count": int(row["cadquery_ops_count"]) if row.get("cadquery_ops_count") is not None else None,
        "source_file": row.get("_source_file"),
        "source_row_index": row.get("_source_row_index"),
        "out_root": out_root.resolve().as_posix(),
        "point_count": int(point_count),
        "tessellation_tolerance": float(tessellation_tolerance),
        "max_entities": int(max_entities),
        "max_abs_coordinate": float(max_abs_coordinate),
    }


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_trace_requirements(
    trace: dict[str, Any],
    *,
    require_face_count_match: bool,
    require_operation_coverage: bool,
) -> None:
    event_index, quality_issue = inspect_zero_to_cad_trace(trace)
    if quality_issue is not None:
        raise ValueError(
            "Zero-to-CAD geometry quality validation failed: "
            f"event_index={event_index} issue={json.dumps(quality_issue.to_dict(), ensure_ascii=False)}"
        )
    coverage = trace.get("coverage") or {}
    if require_face_count_match and not bool(coverage.get("face_count_match", False)):
        raise ValueError(
            "Final face-count validation failed: "
            f"expected={coverage.get('expected_num_faces')} actual={coverage.get('actual_num_faces')}"
        )
    if require_operation_coverage and not bool(coverage.get("operation_coverage_match", False)):
        raise ValueError(
            "Supported operation coverage validation failed: "
            f"missing_features={coverage.get('missing_feature_counts')} "
            f"missing_traceable={coverage.get('missing_traceable_counts')}"
        )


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
    if skip_existing and trace_path.exists():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        try:
            validate_trace_requirements(
                trace,
                require_face_count_match=require_face_count_match,
                require_operation_coverage=require_operation_coverage,
            )
            return {"status": "existing", "sample_id": job["sample_id"], "trace": trace}
        except ValueError:
            trace_path.unlink(missing_ok=True)
    try:
        trace = execute_job(job)
        validate_trace_requirements(
            trace,
            require_face_count_match=require_face_count_match,
            require_operation_coverage=require_operation_coverage,
        )
        _atomic_json(trace_path, trace)
        failure_path.unlink(missing_ok=True)
        return {"status": "ok", "sample_id": job["sample_id"], "trace": trace}
    except Exception as exc:
        import traceback

        failure = {
            "schema": "zero_to_cad.failure.v1",
            "sample_id": job["sample_id"],
            "split": job.get("split"),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "source_file": job.get("source_file"),
            "source_row_index": job.get("source_row_index"),
        }
        _atomic_json(failure_path, failure)
        return {"status": "failed", "sample_id": job["sample_id"], "failure": failure}


def process_job_entry(payload: tuple[dict[str, Any], bool, bool, bool]) -> dict[str, Any]:
    job, skip_existing, require_face_count_match, require_operation_coverage = payload
    return process_job(
        job,
        skip_existing=skip_existing,
        require_face_count_match=require_face_count_match,
        require_operation_coverage=require_operation_coverage,
    )


def subprocess_job_entry(
    payload: tuple[dict[str, Any], bool, bool, bool, float],
) -> dict[str, Any]:
    job, skip_existing, require_face_count_match, require_operation_coverage, timeout = payload
    out_root = Path(job["out_root"])
    trace_path = out_root / "traces" / f"{job['sample_id']}.json"
    if skip_existing and trace_path.exists():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        try:
            validate_trace_requirements(
                trace,
                require_face_count_match=require_face_count_match,
                require_operation_coverage=require_operation_coverage,
            )
            return {"status": "existing", "sample_id": job["sample_id"], "trace": trace}
        except ValueError:
            trace_path.unlink(missing_ok=True)
    jobs_root = out_root / ".jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{job['sample_id']}-", dir=jobs_root) as directory:
        directory_path = Path(directory)
        job_path = directory_path / "job.json"
        result_path = directory_path / "result.json"
        job_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "cad_foundation.data.zero_to_cad_runtime",
            "--job",
            str(job_path),
            "--result",
            str(result_path),
        ]
        try:
            completed = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=max(1.0, timeout),
                check=False,
            )
            payload_out = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
            if completed.returncode != 0 or not payload_out.get("ok"):
                raise RuntimeError(
                    str(payload_out.get("error") or completed.stderr[-2000:] or "isolated worker failed")
                )
            trace = payload_out["trace"]
            validate_trace_requirements(
                trace,
                require_face_count_match=require_face_count_match,
                require_operation_coverage=require_operation_coverage,
            )
            _atomic_json(trace_path, trace)
            return {"status": "ok", "sample_id": job["sample_id"], "trace": trace}
        except Exception as exc:
            failure = {
                "schema": "zero_to_cad.failure.v1",
                "sample_id": job["sample_id"],
                "split": job.get("split"),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            _atomic_json(out_root / "failures" / f"{job['sample_id']}.json", failure)
            return {"status": "failed", "sample_id": job["sample_id"], "failure": failure}


def bounded_futures(
    executor: ProcessPoolExecutor | ThreadPoolExecutor,
    submit,
    payloads: Iterable[Any],
    *,
    max_pending: int,
) -> Iterator[dict[str, Any]]:
    iterator = iter(payloads)
    pending: set[Future] = set()
    for _ in range(max(1, max_pending)):
        try:
            pending.add(executor.submit(submit, next(iterator)))
        except StopIteration:
            break
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            yield future.result()
            try:
                pending.add(executor.submit(submit, next(iterator)))
            except StopIteration:
                pass


def state_rows_from_trace(trace: dict[str, Any]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for event in trace.get("events") or []:
        for asset in (event.get("current"), event.get("next")):
            sample_id = str((asset or {}).get("sample_id") or "")
            if not sample_id or sample_id in seen:
                continue
            seen.add(sample_id)
            rows.append(
                {
                    **asset,
                    "dataset": "zero_to_cad",
                    "episode_id": trace.get("episode_id"),
                    "split": trace.get("split"),
                }
            )
    goal = trace.get("goal") or {}
    goal_id = str(goal.get("sample_id") or "")
    if goal_id and goal_id not in seen:
        rows.append(
            {
                **goal,
                "dataset": "zero_to_cad",
                "episode_id": trace.get("episode_id"),
                "split": trace.get("split"),
            }
        )
    return rows


def export_split(args: argparse.Namespace, split: str) -> dict[str, Any]:
    started_at = time.perf_counter()
    out_root = args.out_root.resolve()
    manifests = out_root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    normalized_split = "val" if split.lower() in {"val", "valid", "validation"} else split.lower()
    if args.jsonl:
        rows = iter_jsonl_rows(args.jsonl.resolve())
    elif args.hf_dataset:
        rows = iter_huggingface_rows(args.hf_dataset, split)
    else:
        rows = iter_parquet_rows(args.dataset_root.resolve(), split, batch_size=args.parquet_batch_size)
    rows = selected_rows(
        rows,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        limit=args.limit,
    )

    jobs = (
        make_job(
            row,
            split=normalized_split,
            out_root=out_root,
            point_count=args.point_count,
            tessellation_tolerance=args.tessellation_tolerance,
            max_entities=args.max_entities,
            max_abs_coordinate=args.max_abs_coordinate,
        )
        for row in rows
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
            (job, args.skip_existing, args.require_face_count_match, args.require_operation_coverage)
            for job in jobs
        )
        executor_class = ProcessPoolExecutor
        submit = process_job_entry
        context = mp.get_context("spawn")
        executor_kwargs = {
            "max_workers": args.num_workers,
            "mp_context": context,
            "max_tasks_per_child": max(1, args.max_tasks_per_child),
        }

    shard_suffix = (
        f"_shard_{args.shard_index:05d}_of_{args.num_shards:05d}"
        if args.num_shards > 1
        else ""
    )
    trace_manifest = manifests / f"zero_to_cad_{normalized_split}_traces{shard_suffix}.jsonl"
    state_manifest = manifests / f"zero_to_cad_{normalized_split}_states{shard_suffix}.jsonl"
    failure_manifest = manifests / f"zero_to_cad_{normalized_split}_failures{shard_suffix}.jsonl"
    counters: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    call_counts: Counter[str] = Counter()
    unsupported_operation_counts: Counter[str] = Counter()
    skipped_feature_counts: Counter[str] = Counter()
    failure_types: Counter[str] = Counter()
    trace_manifest.parent.mkdir(parents=True, exist_ok=True)
    with (
        trace_manifest.open("w", encoding="utf-8") as traces_out,
        state_manifest.open("w", encoding="utf-8") as states_out,
        failure_manifest.open("w", encoding="utf-8") as failures_out,
        executor_class(**executor_kwargs) as executor,
    ):
        iterator = bounded_futures(
            executor,
            submit,
            payloads,
            max_pending=max(1, args.num_workers * 2),
        )
        for result in tqdm(iterator, desc=f"zero_to_cad:{normalized_split}", unit="sample"):
            counters[result["status"]] += 1
            trace = result.get("trace")
            if trace is not None:
                traces_out.write(json.dumps(trace, ensure_ascii=False) + "\n")
                for state in state_rows_from_trace(trace):
                    states_out.write(json.dumps(state, ensure_ascii=False) + "\n")
                for event in trace.get("events") or []:
                    action_counts[str(event.get("action"))] += 1
                coverage = trace.get("coverage") or {}
                call_counts.update(coverage.get("instrumented_call_counts") or {})
                unsupported_operation_counts.update(coverage.get("unsupported_operation_counts") or {})
                skipped_feature_counts.update(
                    str(item.get("method", "unknown")) for item in coverage.get("skipped_feature_calls") or []
                )
            elif result.get("failure") is not None:
                failures_out.write(json.dumps(result["failure"], ensure_ascii=False) + "\n")
                failure_types[str(result["failure"].get("error_type", "unknown"))] += 1

    elapsed_seconds = time.perf_counter() - started_at
    completed = int(counters.get("ok", 0) + counters.get("existing", 0) + counters.get("failed", 0))
    summary = {
        "schema": "zero_to_cad.export_summary.v1",
        "split": normalized_split,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "worker_mode": args.worker_mode,
        "elapsed_seconds": elapsed_seconds,
        "samples_per_second": completed / max(elapsed_seconds, 1.0e-9),
        "counts": dict(counters),
        "actions": dict(action_counts.most_common()),
        "instrumented_calls": dict(call_counts.most_common()),
        "unsupported_metadata_operations": dict(unsupported_operation_counts.most_common()),
        "skipped_feature_calls": dict(skipped_feature_counts.most_common()),
        "failure_types": dict(failure_types.most_common()),
        "trace_manifest": trace_manifest.as_posix(),
        "state_manifest": state_manifest.as_posix(),
        "failure_manifest": failure_manifest.as_posix(),
    }
    _atomic_json(
        manifests / f"zero_to_cad_{normalized_split}_export_summary{shard_suffix}.json",
        summary,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Zero-to-CAD source into executable CAD-VLA states.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-root", type=Path, help="Downloaded HF snapshot/parquet root.")
    source.add_argument("--hf-dataset", type=str, help="Stream a Hugging Face dataset by name.")
    source.add_argument("--jsonl", type=Path, help="Small JSONL input for debugging.")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--splits", type=str, default="train,val,test")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--worker-mode", choices=("process", "subprocess"), default="process")
    parser.add_argument("--sample-timeout", type=float, default=180.0)
    parser.add_argument("--max-tasks-per-child", type=int, default=32)
    parser.add_argument("--point-count", type=int, default=4096)
    parser.add_argument("--tessellation-tolerance", type=float, default=0.1)
    parser.add_argument("--max-entities", type=int, default=256)
    parser.add_argument(
        "--max-abs-coordinate",
        type=float,
        default=DEFAULT_MAX_ABS_COORDINATE,
        help="Reject OCC sentinel or implausible coordinates above this absolute value.",
    )
    parser.add_argument("--parquet-batch-size", type=int, default=64)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--require-face-count-match", action="store_true")
    parser.add_argument("--require-operation-coverage", action="store_true")
    args = parser.parse_args()
    if args.num_shards <= 0 or args.shard_index < 0 or args.shard_index >= args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")
    if args.num_workers <= 0:
        parser.error("num-workers must be positive")
    if not math.isfinite(args.max_abs_coordinate) or args.max_abs_coordinate <= 0.0:
        parser.error("max-abs-coordinate must be finite and positive")
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        export_split(args, split)


if __name__ == "__main__":
    main()
