"""Augment inverse-dynamics manifests with STEP and BRep graph paths.

The current inverse-dynamics manifests are action-centric: they contain state
latent paths and CAD action labels, but they do not keep the STEP paths from the
state manifests. This script joins the two manifest families so future
multimodal mapper variants can read:

    R_t / R_next / R_goal latents + STEP/BRep_t / STEP/BRep_next / STEP/BRep_goal

It does not parse STEP files. Use ``extract_step_brep_features.py`` afterwards
to materialize BRep graph tensors.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


STEP_OUTPUT_KEYS = {
    "state_t_sample_id": "state_t_step_path",
    "state_next_sample_id": "state_next_step_path",
    "goal_sample_id": "goal_step_path",
}
SMT_OUTPUT_KEYS = {
    "state_t_sample_id": "state_t_smt_path",
    "state_next_sample_id": "state_next_smt_path",
    "goal_sample_id": "goal_smt_path",
}
BREP_OUTPUT_KEYS = {
    "state_t_sample_id": "brep_t_path",
    "state_next_sample_id": "brep_next_path",
    "goal_sample_id": "brep_goal_path",
}


@dataclass
class AugmentStats:
    rows_in: int = 0
    rows_out: int = 0
    missing_state_rows: int = 0
    missing_step_paths: int = 0
    missing_step_files: int = 0
    filtered_rows: int = 0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def path_as_posix(path: Path) -> str:
    return path.resolve().as_posix() if path.exists() else path.as_posix()


def reconstruction_tail(path: Path) -> Path | None:
    parts = list(path.parts)
    lowered = [part.lower() for part in parts]
    if "reconstruction" not in lowered:
        return None
    index = lowered.index("reconstruction")
    if index + 1 >= len(parts):
        return None
    return Path(*parts[index + 1 :])


def resolve_asset_path(
    raw_value: str | None,
    *,
    workspace_root: Path,
    fusion_root: Path | None,
) -> tuple[str | None, bool]:
    """Resolve a manifest asset path while tolerating different server layouts."""

    if not raw_value:
        return None, False

    raw_path = Path(raw_value)
    candidates: list[Path] = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append(workspace_root / raw_path)

    if fusion_root is not None:
        tail = reconstruction_tail(raw_path)
        if tail is not None:
            candidates.append(fusion_root / "reconstruction" / tail)
        candidates.append(fusion_root / "reconstruction" / raw_path.name)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve().as_posix(), True

    fallback = candidates[0] if candidates else raw_path
    return fallback.as_posix(), False


def build_state_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if sample_id:
            index[str(sample_id)] = row
    return index


def brep_path_for_sample(sample_id: str, brep_root: Path | None) -> str | None:
    if brep_root is None:
        return None
    return (brep_root / f"{sample_id}.pt").as_posix()


def augment_rows(
    rows: list[dict[str, Any]],
    *,
    state_index: dict[str, dict[str, Any]],
    workspace_root: Path,
    fusion_root: Path | None,
    brep_root: Path | None,
    require_step_files: bool,
    strict: bool,
) -> tuple[list[dict[str, Any]], AugmentStats]:
    stats = AugmentStats(rows_in=len(rows))
    out_rows: list[dict[str, Any]] = []

    for row in rows:
        new_row = dict(row)
        row_missing = False
        missing_messages: list[str] = []

        for sample_key, step_key in STEP_OUTPUT_KEYS.items():
            sample_id = row.get(sample_key)
            state_row = state_index.get(str(sample_id)) if sample_id is not None else None
            if state_row is None:
                stats.missing_state_rows += 1
                row_missing = True
                missing_messages.append(f"{sample_key}={sample_id!r} not found in state manifest")
                continue

            step_path, step_exists = resolve_asset_path(
                state_row.get("step_path"),
                workspace_root=workspace_root,
                fusion_root=fusion_root,
            )
            if step_path is None:
                stats.missing_step_paths += 1
                row_missing = True
                missing_messages.append(f"{sample_key}={sample_id!r} has no step_path")
            elif not step_exists:
                stats.missing_step_files += 1
                row_missing = True
                missing_messages.append(f"{sample_key}={sample_id!r} STEP missing: {step_path}")
            new_row[step_key] = step_path

            smt_key = SMT_OUTPUT_KEYS[sample_key]
            smt_path, _ = resolve_asset_path(
                state_row.get("smt_path"),
                workspace_root=workspace_root,
                fusion_root=fusion_root,
            )
            new_row[smt_key] = smt_path

            brep_key = BREP_OUTPUT_KEYS[sample_key]
            new_row[brep_key] = brep_path_for_sample(str(sample_id), brep_root)

        new_row["step_paths_available"] = not row_missing
        if missing_messages:
            new_row["step_path_missing_reasons"] = missing_messages

        if strict and row_missing:
            raise FileNotFoundError("; ".join(missing_messages))
        if require_step_files and row_missing:
            stats.filtered_rows += 1
            continue

        out_rows.append(new_row)

    stats.rows_out = len(out_rows)
    return out_rows, stats


def print_stats(name: str, stats: AugmentStats) -> None:
    print(
        json.dumps(
            {
                "split": name,
                "rows_in": stats.rows_in,
                "rows_out": stats.rows_out,
                "missing_state_rows": stats.missing_state_rows,
                "missing_step_paths": stats.missing_step_paths,
                "missing_step_files": stats.missing_step_files,
                "filtered_rows": stats.filtered_rows,
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inverse-train", type=Path, required=True)
    parser.add_argument("--inverse-test", type=Path, required=True)
    parser.add_argument("--state-train", type=Path, required=True)
    parser.add_argument("--state-test", type=Path, required=True)
    parser.add_argument("--out-train", type=Path, required=True)
    parser.add_argument("--out-test", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--fusion-root", type=Path, default=None)
    parser.add_argument("--brep-root", type=Path, default=None)
    parser.add_argument("--require-step-files", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    workspace_root = args.workspace_root.resolve()
    fusion_root = args.fusion_root.resolve() if args.fusion_root is not None else None
    brep_root = args.brep_root.resolve() if args.brep_root is not None else None

    state_index = build_state_index(load_jsonl(args.state_train) + load_jsonl(args.state_test))

    train_rows, train_stats = augment_rows(
        load_jsonl(args.inverse_train),
        state_index=state_index,
        workspace_root=workspace_root,
        fusion_root=fusion_root,
        brep_root=brep_root,
        require_step_files=args.require_step_files,
        strict=args.strict,
    )
    test_rows, test_stats = augment_rows(
        load_jsonl(args.inverse_test),
        state_index=state_index,
        workspace_root=workspace_root,
        fusion_root=fusion_root,
        brep_root=brep_root,
        require_step_files=args.require_step_files,
        strict=args.strict,
    )

    write_jsonl(args.out_train, train_rows)
    write_jsonl(args.out_test, test_rows)
    print_stats("train", train_stats)
    print_stats("test", test_stats)
    print(f"wrote_train={args.out_train}")
    print(f"wrote_test={args.out_test}")


if __name__ == "__main__":
    main()
