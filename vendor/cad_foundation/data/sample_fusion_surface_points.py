"""Launch isolated FreeCAD workers to sample Fusion STEP surfaces."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from cad_foundation.vla.io import iter_jsonl


def _stable_seed(value: str, base_seed: int) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") + int(base_seed)) % (2**32 - 1)


def collect_jobs(
    manifest: Path,
    *,
    overwrite: bool,
    limit: int,
    num_shards: int,
    shard_index: int,
) -> list[dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(manifest):
        for role in ("current", "next", "goal"):
            asset = row.get(role) or {}
            sample_id = str(asset.get("sample_id") or "")
            step_path = str(asset.get("step_path") or "")
            output_path = str(asset.get("surface_point_path") or "")
            if not sample_id or not step_path or not output_path:
                continue
            if num_shards > 1:
                shard = int.from_bytes(
                    hashlib.blake2b(sample_id.encode("utf-8"), digest_size=8).digest(),
                    "little",
                ) % num_shards
                if shard != shard_index:
                    continue
            if Path(output_path).exists() and not overwrite:
                continue
            jobs.setdefault(sample_id, {
                "sample_id": sample_id,
                "step_path": str(Path(step_path).resolve()),
                "output_path": str(Path(output_path).resolve()),
            })
            if limit > 0 and len(jobs) >= limit:
                return sorted(jobs.values(), key=lambda item: item["sample_id"])
    return sorted(jobs.values(), key=lambda item: item["sample_id"])


def _chunks(values: list[dict[str, Any]], size: int):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def _write_launcher(
    path: Path,
    *,
    source_root: Path,
    payload_path: Path,
) -> None:
    script = (
        "import sys\n"
        f"sys.path.insert(0, {source_root.as_posix()!r})\n"
        "from cad_foundation.data.fusion_surface_worker import run_payload\n"
        f"raise SystemExit(run_payload({payload_path.as_posix()!r}))\n"
    )
    path.write_text(script, encoding="utf-8")


def _run_batch(freecad_cmd: str, launcher: Path, log_path: Path, timeout: int) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            [freecad_cmd, launcher.as_posix()],
            check=False,
            capture_output=True,
            text=True,
            timeout=None if timeout <= 0 else timeout,
        )
        log_path.write_text(
            completed.stdout + "\n--- STDERR ---\n" + completed.stderr,
            encoding="utf-8",
        )
        return {
            "launcher": launcher.as_posix(),
            "returncode": completed.returncode,
            "log": log_path.as_posix(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        log_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        return {
            "launcher": launcher.as_posix(),
            "returncode": -1,
            "log": log_path.as_posix(),
            "error": f"{type(exc).__name__}:{exc}",
        }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def _surface_failures(
    jobs: list[dict[str, Any]],
    latest_results: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    failures = []
    for job in jobs:
        if Path(job["output_path"]).exists():
            continue
        sample_id = str(job["sample_id"])
        result = latest_results.get(sample_id) or {}
        failures.append({
            "sample_id": sample_id,
            "step_path": str(job["step_path"]),
            "output_path": str(job["output_path"]),
            "status": "quarantined",
            "error": result.get("error", "FreeCAD worker exited before reporting this asset"),
            "traceback": result.get("traceback"),
        })
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freecad-cmd", type=str, default=os.environ.get("FREECAD_CMD", "freecadcmd"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=16384)
    parser.add_argument("--deflection", type=float, default=0.1)
    parser.add_argument("--min-points-per-face", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--retry-attempts", type=int, default=1)
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument("--failure-manifest", type=Path)
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")
    work_dir = args.work_dir.resolve()
    payload_dir = work_dir / "payloads"
    launcher_dir = work_dir / "launchers"
    summary_dir = work_dir / "batch_summaries"
    log_dir = work_dir / "logs"
    for directory in (payload_dir, launcher_dir, summary_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)

    jobs = collect_jobs(
        args.manifest.resolve(),
        overwrite=bool(args.overwrite),
        limit=int(args.limit),
        num_shards=max(int(args.num_shards), 1),
        shard_index=int(args.shard_index),
    )
    batches = list(_chunks(jobs, max(int(args.batch_size), 1)))
    source_root = Path(__file__).resolve().parents[2]
    invocation_tag = f"run{time.time_ns()}_{os.getpid()}"

    def prepare_launchers(
        attempt_batches: list[list[dict[str, Any]]],
        *,
        attempt: int,
    ) -> list[tuple[Path, Path, Path]]:
        prepared = []
        for batch_index, batch in enumerate(attempt_batches):
            tag = (
                f"{invocation_tag}_attempt{attempt:02d}_"
                f"shard{args.shard_index:03d}_batch{batch_index:05d}"
            )
            payload_path = payload_dir / f"{tag}.json"
            launcher_path = launcher_dir / f"{tag}.py"
            summary_path = summary_dir / f"{tag}.json"
            payload = {
                "jobs": [
                    {**job, "seed": _stable_seed(job["sample_id"], args.seed)}
                    for job in batch
                ],
                "num_points": int(args.num_points),
                "deflection": float(args.deflection),
                "min_points_per_face": int(args.min_points_per_face),
                "overwrite": bool(args.overwrite),
                "summary_path": summary_path.as_posix(),
            }
            payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            _write_launcher(
                launcher_path,
                source_root=source_root,
                payload_path=payload_path,
            )
            prepared.append((
                launcher_path,
                log_dir / f"{tag}.log",
                summary_path,
            ))
        return prepared

    def execute_launchers(
        prepared: list[tuple[Path, Path, Path]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        process_results = []
        with ThreadPoolExecutor(max_workers=max(int(args.workers), 1)) as executor:
            pending = {
                executor.submit(
                    _run_batch,
                    args.freecad_cmd,
                    launcher,
                    log_path,
                    int(args.timeout),
                ): launcher
                for launcher, log_path, _ in prepared
            }
            for future in as_completed(pending):
                result = future.result()
                process_results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)

        summaries = []
        for path in sorted(summary_path for _, _, summary_path in prepared):
            try:
                summaries.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return process_results, summaries

    launchers = prepare_launchers(batches, attempt=0)

    rendered = {
        "manifest": args.manifest.resolve().as_posix(),
        "jobs": len(jobs),
        "batches": len(batches),
        "work_dir": work_dir.as_posix(),
        "freecad_cmd": args.freecad_cmd,
        "render_only": bool(args.render_only),
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
    }
    print(json.dumps(rendered, ensure_ascii=False, indent=2))
    if args.render_only or not launchers:
        return

    all_process_results: list[dict[str, Any]] = []
    all_batch_summaries: list[dict[str, Any]] = []
    latest_results: dict[str, dict[str, Any]] = {}
    process_results, batch_summaries = execute_launchers(launchers)
    all_process_results.extend(process_results)
    all_batch_summaries.extend(batch_summaries)
    for batch_summary in batch_summaries:
        for item in batch_summary.get("results") or []:
            latest_results[str(item.get("sample_id"))] = item

    retries_run = 0
    for retry_index in range(max(int(args.retry_attempts), 0)):
        unresolved = [
            job for job in jobs
            if not Path(job["output_path"]).exists()
            and str((latest_results.get(str(job["sample_id"])) or {}).get("error", "")).find(
                "STEP shape is null"
            ) < 0
        ]
        if not unresolved:
            break
        retries_run += 1
        retry_batches = [[job] for job in unresolved]
        retry_launchers = prepare_launchers(retry_batches, attempt=retry_index + 1)
        process_results, batch_summaries = execute_launchers(retry_launchers)
        all_process_results.extend(process_results)
        all_batch_summaries.extend(batch_summaries)
        for batch_summary in batch_summaries:
            for item in batch_summary.get("results") or []:
                latest_results[str(item.get("sample_id"))] = item

    failures = _surface_failures(jobs, latest_results)
    failure_manifest = args.failure_manifest or (
        work_dir / f"surface_failures_shard{args.shard_index:03d}.jsonl"
    )
    _write_jsonl(failure_manifest.resolve(), failures)
    summary = {
        **rendered,
        "invocation_tag": invocation_tag,
        "processes_launched": len(all_process_results),
        "returncode_failures": sum(
            item["returncode"] != 0 for item in all_process_results
        ),
        "batch_summaries_found": len(all_batch_summaries),
        "retries_run": retries_run,
        "ok": sum(Path(job["output_path"]).exists() for job in jobs),
        "skipped": 0,
        "failed": len(failures),
        "failure_manifest": failure_manifest.resolve().as_posix(),
        "failure_examples": failures[:20],
        "allow_failures": bool(args.allow_failures),
    }
    summary_path = work_dir / f"surface_sampling_summary_shard{args.shard_index:03d}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["failed"] and not args.allow_failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
