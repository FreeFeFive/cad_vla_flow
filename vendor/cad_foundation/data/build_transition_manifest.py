"""Build CAD trajectory transition manifests from state manifests and latents."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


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


def state_sort_key(row: dict[str, Any]) -> tuple[int, int, int, str]:
    timeline = row.get("timeline")
    sequence_index = row.get("sequence_index")
    is_final = 1 if timeline is None or row.get("entity_type") == "FinalState" else 0
    timeline_key = int(timeline) if timeline is not None else 10**9
    sequence_key = int(sequence_index) if sequence_index is not None else timeline_key
    return (is_final, timeline_key, sequence_key, row["sample_id"])


def make_condition_text(next_state: dict[str, Any]) -> str:
    entity_type = next_state.get("entity_type") or "CADState"
    operation = next_state.get("operation") or "unknown operation"
    extent_type = next_state.get("extent_type") or "unknown extent"

    if entity_type == "FinalState" or operation == "FinalState":
        return "Move the CAD construction toward the final target geometry."
    if entity_type == "ExtrudeFeature":
        return f"Apply an extrude feature with {operation} and {extent_type}."
    return f"Apply a {entity_type} operation with {operation}."


def latent_path(latent_dir: Path, sample_id: str) -> str:
    return (latent_dir / f"{sample_id}.pt").as_posix()


def build_transitions(
    state_rows: list[dict[str, Any]],
    latent_dir: Path,
    split: str,
    require_latents: bool,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in state_rows:
        grouped[row["design_id"]].append(row)

    transitions: list[dict[str, Any]] = []
    for design_id, rows in sorted(grouped.items()):
        states = sorted(rows, key=state_sort_key)
        if len(states) < 2:
            continue

        goal_sample_id = design_id
        goal_path = latent_dir / f"{goal_sample_id}.pt"
        if require_latents and not goal_path.exists():
            continue

        for step_index, (current_state, next_state) in enumerate(zip(states[:-1], states[1:])):
            current_path = latent_dir / f"{current_state['sample_id']}.pt"
            next_path = latent_dir / f"{next_state['sample_id']}.pt"
            if require_latents and not (current_path.exists() and next_path.exists()):
                continue

            transitions.append(
                {
                    "transition_id": f"{design_id}_{step_index:04d}_{next_state['sample_id']}",
                    "design_id": design_id,
                    "split": split,
                    "step_index": step_index,
                    "state_t_sample_id": current_state["sample_id"],
                    "state_next_sample_id": next_state["sample_id"],
                    "goal_sample_id": goal_sample_id,
                    "r_t_path": latent_path(latent_dir, current_state["sample_id"]),
                    "r_next_path": latent_path(latent_dir, next_state["sample_id"]),
                    "r_goal_path": latent_path(latent_dir, goal_sample_id),
                    "timeline_t": current_state.get("timeline"),
                    "timeline_next": next_state.get("timeline"),
                    "entity_type": next_state.get("entity_type"),
                    "operation": next_state.get("operation"),
                    "extent_type": next_state.get("extent_type"),
                    "condition_text": make_condition_text(next_state),
                }
            )

    return transitions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-train", type=Path, default=Path("data/manifests/fusion360_train_states.jsonl"))
    parser.add_argument("--state-test", type=Path, default=Path("data/manifests/fusion360_test_states.jsonl"))
    parser.add_argument("--latent-dir", type=Path, default=Path("data/state_latents"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--require-latents", action="store_true")
    args = parser.parse_args()

    train_rows = build_transitions(load_jsonl(args.state_train), args.latent_dir, "train", args.require_latents)
    test_rows = build_transitions(load_jsonl(args.state_test), args.latent_dir, "test", args.require_latents)

    write_jsonl(args.out_dir / "fusion360_train_transitions.jsonl", train_rows)
    write_jsonl(args.out_dir / "fusion360_test_transitions.jsonl", test_rows)
    print(f"train_transitions={len(train_rows)}")
    print(f"test_transitions={len(test_rows)}")


if __name__ == "__main__":
    main()
