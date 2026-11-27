"""Build causal-history inverse-dynamics manifests.

The output keeps the original one-step CAD action labels, but adds a left-padded
history window ending at the current state. Future ground-truth states are not
used as model inputs; predicted next-state paths are written as references to an
offline DiT/Planner cache.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_TRAIN = Path("/data1/LFM_data/cad_foundation_manifests/fusion360_train_inverse_dynamics_step_brep.jsonl")
DEFAULT_TEST = Path("/data1/LFM_data/cad_foundation_manifests/fusion360_test_inverse_dynamics_step_brep.jsonl")
DEFAULT_PREDICTED_NEXT_ROOT = Path("/data1/LFM_data/cad_foundation_predicted_next/trajectory_dit_goal_conditioned_v1")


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


def sort_key(row: dict[str, Any]) -> tuple[int, str]:
    for key in ("step_index", "state_t_index", "timeline_index", "action_index"):
        value = row.get(key)
        if value is not None:
            try:
                return int(value), str(row.get("transition_id", ""))
            except (TypeError, ValueError):
                pass
    sample_id = str(row.get("state_t_sample_id") or "")
    parts = sample_id.rsplit("_", 1)
    if len(parts) == 2:
        try:
            return int(parts[1]), str(row.get("transition_id", ""))
        except ValueError:
            pass
    return 0, str(row.get("transition_id", ""))


def current_state_entry(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": row.get("state_t_sample_id"),
        "r_path": row.get("r_t_path"),
        "brep_path": row.get("brep_t_path"),
        "step_path": row.get("state_t_step_path"),
    }


def build_temporal_rows(
    rows: list[dict[str, Any]],
    *,
    history_size: int,
    predicted_next_root: Path,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("design_id", ""))].append(row)

    temporal_rows: list[dict[str, Any]] = []
    for _, design_rows in sorted(grouped.items()):
        ordered = sorted(design_rows, key=sort_key)
        state_entries = [current_state_entry(row) for row in ordered]
        if not state_entries:
            continue
        for index, row in enumerate(ordered):
            start = max(0, index - history_size + 1)
            window = state_entries[start : index + 1]
            pad_count = max(0, history_size - len(window))
            padded = [state_entries[0]] * pad_count + window
            history_mask = [False] * pad_count + [True] * len(window)
            out = dict(row)
            out["history_size"] = history_size
            out["history_sample_ids"] = [entry.get("sample_id") for entry in padded]
            out["history_r_paths"] = [entry.get("r_path") for entry in padded]
            out["history_brep_paths"] = [entry.get("brep_path") for entry in padded]
            out["history_step_paths"] = [entry.get("step_path") for entry in padded]
            out["history_mask"] = history_mask
            out["predicted_r_next_path"] = str(predicted_next_root / f"{row['transition_id']}.pt")
            temporal_rows.append(out)
            if limit is not None and len(temporal_rows) >= limit:
                return temporal_rows
    return temporal_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inverse-train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--inverse-test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--out-train", type=Path, default=None)
    parser.add_argument("--out-test", type=Path, default=None)
    parser.add_argument("--history-size", type=int, default=4)
    parser.add_argument("--predicted-next-root", type=Path, default=DEFAULT_PREDICTED_NEXT_ROOT)
    parser.add_argument("--limit", type=int, default=None, help="Optional per-split row limit for smoke checks.")
    return parser.parse_args()


def default_out_path(path: Path) -> Path:
    return path.with_name(path.stem + "_temporal_brep_prednext.jsonl")


def main() -> None:
    args = parse_args()
    if args.history_size < 1:
        raise ValueError("--history-size must be >= 1")
    train_rows = build_temporal_rows(
        load_jsonl(args.inverse_train),
        history_size=args.history_size,
        predicted_next_root=args.predicted_next_root,
        limit=args.limit,
    )
    test_rows = build_temporal_rows(
        load_jsonl(args.inverse_test),
        history_size=args.history_size,
        predicted_next_root=args.predicted_next_root,
        limit=args.limit,
    )
    out_train = args.out_train or default_out_path(args.inverse_train)
    out_test = args.out_test or default_out_path(args.inverse_test)
    write_jsonl(out_train, train_rows)
    write_jsonl(out_test, test_rows)
    print(json.dumps(
        {
            "history_size": args.history_size,
            "predicted_next_root": str(args.predicted_next_root),
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "out_train": str(out_train),
            "out_test": str(out_test),
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
