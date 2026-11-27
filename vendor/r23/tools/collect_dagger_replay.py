"""Collect closed-loop rollout failures into an offline DAgger replay index."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
from typing import Any


DAGGER_REPLAY_SCHEMA = "cad_vla_flow.dagger_replay.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--dataset-admission-sha256")
    parser.add_argument("--include-passing", action="store_true")
    parser.add_argument("--max-candidates-per-row", type=int, default=8)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def report_paths(roots: list[Path]) -> list[Path]:
    result: set[Path] = set()
    for raw in roots:
        root = raw.resolve()
        if root.is_file():
            result.add(root)
        elif root.is_dir():
            result.update(root.rglob("profile_flow_rollout.json"))
        else:
            raise FileNotFoundError(root)
    return sorted(result)


def compact_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate.get("candidate_id"),
        "action_skeleton": candidate.get("action_skeleton"),
        "action_schema": candidate.get("action_schema"),
        "pre_execution_score": candidate.get("pre_execution_score"),
        "quality_pass": candidate.get("next_step_quality_pass") is True,
        "quality_failures": candidate.get("next_step_quality_failures") or [],
        "error": candidate.get("error"),
    }


def main() -> None:
    args = parse_args()
    if args.max_candidates_per_row <= 0:
        raise ValueError("max-candidates-per-row must be positive")
    paths = report_paths(args.rollout_root)
    if not paths:
        raise FileNotFoundError("no profile_flow_rollout.json reports found")

    grouped: dict[str, dict[str, Any]] = {}
    skipped_passing = 0
    technical_reports = 0
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        sample_id = str(report.get("sample_id") or "")
        if not sample_id:
            technical_reports += 1
            continue
        candidates = report.get("candidates") or []
        if not isinstance(candidates, list):
            technical_reports += 1
            continue
        passing = report.get("status") == "PASS" and any(
            isinstance(candidate, dict)
            and candidate.get("next_step_quality_pass") is True
            for candidate in candidates
        )
        if passing and not args.include_passing:
            skipped_passing += 1
            continue
        entry = grouped.setdefault(
            sample_id,
            {
                "sample_id": sample_id,
                "report_count": 0,
                "failure_reasons": collections.Counter(),
                "report_paths": [],
                "report_sha256": [],
                "hard_candidates": [],
            },
        )
        entry["report_count"] += 1
        entry["report_paths"].append(path.as_posix())
        entry["report_sha256"].append(file_sha256(path))
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            for reason in candidate.get("next_step_quality_failures") or []:
                entry["failure_reasons"][str(reason)] += 1
            if len(entry["hard_candidates"]) < args.max_candidates_per_row:
                entry["hard_candidates"].append(compact_candidate(candidate))

    entries: list[dict[str, Any]] = []
    for sample_id in sorted(grouped):
        entry = grouped[sample_id]
        entry["failure_reasons"] = dict(
            sorted(entry["failure_reasons"].items())
        )
        entries.append(entry)
    payload = {
        "schema": DAGGER_REPLAY_SCHEMA,
        "status": "PASS",
        "policy": (
            "offline_dagger_row_replay_with_online_sampled_parent_training"
        ),
        "checkpoint_sha256": args.checkpoint_sha256,
        "dataset_admission_sha256": args.dataset_admission_sha256,
        "source_reports": len(paths),
        "technical_reports_skipped": technical_reports,
        "passing_reports_skipped": skipped_passing,
        "hard_rows": len(entries),
        "entries": entries,
    }
    atomic_json(args.output.resolve(), payload)
    print(json.dumps({
        "status": "PASS",
        "output": args.output.resolve().as_posix(),
        "source_reports": len(paths),
        "hard_rows": len(entries),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
