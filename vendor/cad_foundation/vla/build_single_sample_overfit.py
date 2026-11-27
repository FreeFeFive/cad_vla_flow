"""Select one non-trivial CAD-VLA row for an architecture overfit test."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from cad_foundation.data.cad_geometry_quality import inspect_cad_vla_row
from cad_foundation.vla.io import iter_jsonl, resolve_path, write_json, write_jsonl
from cad_foundation.vla.schema import entity_type_name
from cad_foundation.vla.vocab import CADVLAVocabulary


def _token_counts(row: dict[str, Any]) -> Counter[str]:
    return Counter(
        str(token.get("kind", "")).strip().lower()
        for token in row.get("target_sequence") or []
    )


def _pointer_details(
    row: dict[str, Any],
    vocab: CADVLAVocabulary,
) -> tuple[list[dict[str, Any]], str | None]:
    entities = list(row.get("entities") or [])
    entity_types = [entity_type_name(entity.get("entity_type")) for entity in entities]
    details: list[dict[str, Any]] = []
    for position, token in enumerate(row.get("target_sequence") or []):
        if str(token.get("kind", "")).lower() != "pointer":
            continue
        try:
            target = int(token.get("value", -1))
        except (TypeError, ValueError):
            return [], f"pointer at position {position} is not an integer"
        if target < 0 or target >= len(entities):
            return [], f"pointer at position {position} targets {target} outside {len(entities)} entities"
        role = str(token.get("aux") or "UNKNOWN_ROLE")
        allowed = {
            entity_type_name(value)
            for value in vocab.pointer_role_allowed_entity_types.get(role, [])
        }
        candidate_indices = [
            index
            for index, entity_type in enumerate(entity_types)
            if not allowed or entity_type in allowed
        ]
        if target not in candidate_indices:
            return [], (
                f"pointer role {role} masks its target {target} "
                f"of type {entity_types[target]}"
            )
        details.append(
            {
                "position": position,
                "role": role,
                "target_local_id": target,
                "target_entity_type": entity_types[target],
                "candidate_count": len(candidate_indices),
                "candidate_local_ids": candidate_indices,
            }
        )
    return details, None


def _existing_point_path(
    row: dict[str, Any],
    name: str,
    roots: Iterable[Path],
) -> Path | None:
    path = resolve_path((row.get(name) or {}).get("point_path"), roots)
    return path if path is not None and path.is_file() else None


def _candidate_score(
    row: dict[str, Any],
    pointer_details: list[dict[str, Any]],
    counts: Counter[str],
) -> tuple[int, int, int, int]:
    # Prefer real pointer competition and several geometry targets, while
    # keeping free-running generation short enough to be a practical test.
    maximum_candidates = max(
        (int(item["candidate_count"]) for item in pointer_details),
        default=0,
    )
    sequence_length = len(row.get("target_sequence") or [])
    return (
        min(maximum_candidates, 16),
        min(counts["pointer"], 8),
        min(counts["geometry"], 32),
        -sequence_length,
    )


def select_single_overfit_row(
    manifest: Path,
    vocab: CADVLAVocabulary,
    *,
    roots: list[Path],
    dataset: str = "fusion360",
    sample_id: str | None = None,
    max_scan_rows: int = 100_000,
    eligible_limit: int = 128,
    max_target_tokens: int = 128,
    max_entities: int = 256,
    min_pointer_candidates: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    requested_dataset = str(dataset).strip().lower()
    skipped: Counter[str] = Counter()
    eligible: list[tuple[tuple[int, int, int, int], dict[str, Any], dict[str, Any]]] = []
    scanned = 0

    for row in iter_jsonl(manifest):
        scanned += 1
        if max_scan_rows > 0 and scanned > max_scan_rows:
            break
        row_sample_id = str(row.get("sample_id", ""))
        if sample_id is not None and row_sample_id != sample_id:
            continue
        row_dataset = str(row.get("dataset", "unknown")).strip().lower()
        if requested_dataset not in {"", "any", "all"} and row_dataset != requested_dataset:
            skipped["dataset_mismatch"] += 1
            continue

        sequence = row.get("target_sequence") or []
        if not (2 <= len(sequence) <= int(max_target_tokens)):
            skipped["target_length"] += 1
            continue
        entities = row.get("entities") or []
        if len(entities) > int(max_entities):
            skipped["too_many_entities"] += 1
            continue
        counts = _token_counts(row)
        if not all(counts[kind] > 0 for kind in ("static", "pointer", "geometry")):
            skipped["missing_token_domain"] += 1
            continue
        issue = inspect_cad_vla_row(row)
        if issue is not None:
            skipped[f"quality:{issue.code}"] += 1
            continue
        current_path = _existing_point_path(row, "current", roots)
        goal_path = _existing_point_path(row, "goal", roots)
        if current_path is None:
            skipped["missing_current_points"] += 1
            continue
        if goal_path is None:
            skipped["missing_goal_points"] += 1
            continue
        pointer_details, pointer_error = _pointer_details(row, vocab)
        if pointer_error is not None:
            skipped["invalid_pointer"] += 1
            continue
        maximum_candidates = max(
            (int(item["candidate_count"]) for item in pointer_details),
            default=0,
        )
        if maximum_candidates < int(min_pointer_candidates):
            skipped["trivial_pointer"] += 1
            continue

        detail = {
            "sample_id": row_sample_id,
            "episode_id": str(row.get("episode_id", "")),
            "dataset": row_dataset,
            "action": str((row.get("target_ir") or {}).get("action", "unknown")),
            "target_tokens": len(sequence),
            "token_counts": dict(counts),
            "entity_count": len(entities),
            "pointer_details": pointer_details,
            "current_point_path": current_path.as_posix(),
            "goal_point_path": goal_path.as_posix(),
            "geometry_tokenizer": row.get("geometry_tokenizer") or {},
        }
        eligible.append((_candidate_score(row, pointer_details, counts), row, detail))
        if sample_id is not None or len(eligible) >= max(1, int(eligible_limit)):
            break

    if not eligible:
        requested = f" sample_id={sample_id!r}" if sample_id else ""
        raise ValueError(
            "No eligible single-sample overfit row found"
            f" in {manifest}{requested}; scanned={scanned}; skipped={dict(skipped)}"
        )
    _, selected, detail = max(eligible, key=lambda item: item[0])
    report = {
        "schema": "cad_vla.single_sample_selection.v1",
        "manifest": manifest.resolve().as_posix(),
        "scanned_rows": scanned,
        "eligible_rows": len(eligible),
        "skipped": dict(skipped),
        "selection": detail,
    }
    return selected, report


def build_single_sample_manifests(
    manifest: Path,
    vocab_path: Path,
    output_dir: Path,
    *,
    roots: list[Path],
    dataset: str = "fusion360",
    sample_id: str | None = None,
    max_scan_rows: int = 100_000,
    eligible_limit: int = 128,
    max_target_tokens: int = 128,
    max_entities: int = 256,
    min_pointer_candidates: int = 2,
) -> dict[str, Any]:
    vocab = CADVLAVocabulary.load(vocab_path)
    row, report = select_single_overfit_row(
        manifest,
        vocab,
        roots=roots,
        dataset=dataset,
        sample_id=sample_id,
        max_scan_rows=max_scan_rows,
        eligible_limit=eligible_limit,
        max_target_tokens=max_target_tokens,
        max_entities=max_entities,
        min_pointer_candidates=min_pointer_candidates,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "single_sample_train.jsonl"
    val_path = output_dir / "single_sample_val.jsonl"
    write_jsonl(train_path, [row])
    write_jsonl(val_path, [row])
    encoded = json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")
    report.update(
        {
            "train_manifest": train_path.resolve().as_posix(),
            "val_manifest": val_path.resolve().as_posix(),
            "row_sha256": hashlib.sha256(encoded).hexdigest(),
            "train_val_identical": train_path.read_bytes() == val_path.read_bytes(),
        }
    )
    write_json(output_dir / "selection_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build identical one-row train/val manifests for CAD-VLA overfitting."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append", default=[])
    parser.add_argument("--dataset", default="fusion360")
    parser.add_argument("--sample-id")
    parser.add_argument("--max-scan-rows", type=int, default=100_000)
    parser.add_argument("--eligible-limit", type=int, default=128)
    parser.add_argument("--max-target-tokens", type=int, default=128)
    parser.add_argument("--max-entities", type=int, default=256)
    parser.add_argument("--min-pointer-candidates", type=int, default=2)
    args = parser.parse_args()
    report = build_single_sample_manifests(
        args.manifest.resolve(),
        args.vocab.resolve(),
        args.output_dir.resolve(),
        roots=[path.resolve() for path in args.root],
        dataset=args.dataset,
        sample_id=args.sample_id,
        max_scan_rows=args.max_scan_rows,
        eligible_limit=args.eligible_limit,
        max_target_tokens=args.max_target_tokens,
        max_entities=args.max_entities,
        min_pointer_candidates=args.min_pointer_candidates,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
