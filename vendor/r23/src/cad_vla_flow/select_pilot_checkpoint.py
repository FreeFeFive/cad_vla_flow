"""Select the best pilot checkpoint using real CAD rollout summaries.

Every checkpoint must be evaluated on the exact same sample panel.  Ranking is
lexicographic and deterministic: CAD quality-gate pass rate, solid-valid rate,
and exact Action rate dominate; normalized geometric errors break remaining
ties.  Missing metrics are always worse than available finite measurements.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import uuid
from typing import Any

from cad_vla_flow.report_pilot_results import PILOT_SUMMARY_SCHEMA


CHECKPOINT_SELECTION_SCHEMA = "cad_vla_flow.profile_pilot_checkpoint_selection.v1"


@dataclass(frozen=True)
class Candidate:
    label: str
    summary_path: Path
    checkpoint_path: Path


def _mapping(value: object, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _load_candidate(candidate: Candidate) -> tuple[Mapping[str, Any], dict[str, Any]]:
    if not candidate.label or any(character.isspace() for character in candidate.label):
        raise ValueError("candidate labels must be non-empty and contain no whitespace")
    if not candidate.summary_path.is_file():
        raise FileNotFoundError(f"summary is missing: {candidate.summary_path}")
    if not candidate.checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint is missing: {candidate.checkpoint_path}")
    value = json.loads(candidate.summary_path.read_text(encoding="utf-8"))
    summary = _mapping(value, name=str(candidate.summary_path))
    if summary.get("schema") != PILOT_SUMMARY_SCHEMA:
        raise ValueError(
            f"{candidate.summary_path}: unsupported summary schema {summary.get('schema')!r}"
        )
    sample_ids = summary.get("sample_ids")
    if (
        not isinstance(sample_ids, Sequence)
        or isinstance(sample_ids, (str, bytes))
        or not sample_ids
        or not all(isinstance(value, str) and value for value in sample_ids)
    ):
        raise ValueError(f"{candidate.summary_path}: sample_ids must be a non-empty list")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"{candidate.summary_path}: sample_ids contains duplicates")
    if summary.get("sample_count") != len(sample_ids):
        raise ValueError(f"{candidate.summary_path}: sample_count differs from sample_ids")

    rates = _mapping(summary.get("rates"), name="rates")
    metrics = _mapping(summary.get("metrics"), name="metrics")

    def rate(name: str) -> float | None:
        payload = _mapping(rates.get(name), name=f"rates.{name}")
        return _finite(payload.get("rate"))

    def mean(name: str) -> float | None:
        payload = _mapping(metrics.get(name), name=f"metrics.{name}")
        return _finite(payload.get("mean"))

    ranking = {
        "cad_pass_rate": rate("pass"),
        "solid_valid_rate": rate("solid_valid"),
        "action_exact_rate": rate("action_exact"),
        "kernel_symmetric_difference_rel_change_mean": mean(
            "kernel_symmetric_difference_rel_change"
        ),
        "point_chamfer_norm_mean": mean("point_chamfer_norm"),
        "area_rel_error_mean": mean("area_rel_error"),
        "profile_vertex_rmse_mm_mean": mean("profile_vertex_rmse_mm"),
    }
    return summary, ranking


def _rank_key(label: str, ranking: Mapping[str, float | None]) -> tuple[Any, ...]:
    def higher(name: str) -> float:
        value = ranking.get(name)
        return -value if value is not None else math.inf

    def lower(name: str) -> float:
        value = ranking.get(name)
        return value if value is not None else math.inf

    return (
        higher("cad_pass_rate"),
        higher("solid_valid_rate"),
        higher("action_exact_rate"),
        lower("kernel_symmetric_difference_rel_change_mean"),
        lower("point_chamfer_norm_mean"),
        lower("area_rel_error_mean"),
        lower("profile_vertex_rmse_mm_mean"),
        label,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _atomic_copy(source: Path, target: Path, *, overwrite: bool) -> None:
    source_resolved = source.resolve()
    target_resolved = target.resolve()
    if source_resolved == target_resolved:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"output checkpoint already exists: {target}; pass --overwrite to replace it"
        )
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copy2(source, temporary)
        if temporary.stat().st_size != source.stat().st_size:
            raise OSError("checkpoint copy size differs from source")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def select_checkpoint(
    candidates: Sequence[Candidate],
    *,
    output_checkpoint: Path,
    selection_json: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    if len(candidates) < 2:
        raise ValueError("checkpoint selection needs at least two candidates")
    labels = [candidate.label for candidate in candidates]
    if len(set(labels)) != len(labels):
        raise ValueError("checkpoint candidate labels must be unique")

    loaded: list[tuple[Candidate, Mapping[str, Any], dict[str, Any]]] = []
    expected_panel: tuple[str, ...] | None = None
    for candidate in candidates:
        summary, ranking = _load_candidate(candidate)
        panel = tuple(summary["sample_ids"])
        if expected_panel is None:
            expected_panel = panel
        elif panel != expected_panel:
            raise ValueError(
                "all checkpoint candidates must use the exact same ordered sample panel"
            )
        loaded.append((candidate, summary, ranking))

    ranked = sorted(loaded, key=lambda item: _rank_key(item[0].label, item[2]))
    winner, winner_summary, winner_ranking = ranked[0]
    _atomic_copy(winner.checkpoint_path, output_checkpoint, overwrite=overwrite)
    output_hash = _sha256(output_checkpoint)
    records = []
    for rank, (candidate, summary, ranking) in enumerate(ranked, start=1):
        records.append({
            "rank": rank,
            "label": candidate.label,
            "summary": candidate.summary_path.resolve().as_posix(),
            "checkpoint": candidate.checkpoint_path.resolve().as_posix(),
            "sample_count": summary["sample_count"],
            "ranking_metrics": ranking,
        })
    result = {
        "schema": CHECKPOINT_SELECTION_SCHEMA,
        "ranking_policy": {
            "type": "deterministic_lexicographic",
            "higher_is_better": [
                "cad_pass_rate",
                "solid_valid_rate",
                "action_exact_rate",
            ],
            "lower_is_better": [
                "kernel_symmetric_difference_rel_change_mean",
                "point_chamfer_norm_mean",
                "area_rel_error_mean",
                "profile_vertex_rmse_mm_mean",
            ],
            "missing_metric_policy": "always_worse_than_available",
            "final_tie_break": "candidate_label_ascending",
        },
        "sample_ids": list(expected_panel or ()),
        "winner": {
            "label": winner.label,
            "source_checkpoint": winner.checkpoint_path.resolve().as_posix(),
            "source_summary": winner.summary_path.resolve().as_posix(),
            "ranking_metrics": winner_ranking,
        },
        "output_checkpoint": output_checkpoint.resolve().as_posix(),
        "output_checkpoint_sha256": output_hash,
        "candidates": records,
    }
    selection_json.parent.mkdir(parents=True, exist_ok=True)
    selection_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        nargs=3,
        action="append",
        metavar=("LABEL", "SUMMARY_JSON", "CHECKPOINT"),
        required=True,
        help="repeat for every checkpoint evaluated on the common CAD panel",
    )
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--selection-json", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    candidates = [
        Candidate(label, Path(summary), Path(checkpoint))
        for label, summary, checkpoint in args.candidate
    ]
    result = select_checkpoint(
        candidates,
        output_checkpoint=args.output_checkpoint,
        selection_json=args.selection_json,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "status": "ok",
        "winner": result["winner"]["label"],
        "best_cad_checkpoint": result["output_checkpoint"],
        "selection_json": args.selection_json.resolve().as_posix(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
