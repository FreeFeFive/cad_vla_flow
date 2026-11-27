"""Build one geometry-changing Fusion macro action per Extrude transition.

The existing CAD-VLA manifest expands a sketch/extrude pair into two token
decisions.  A solid-only point cloud cannot observe the sketch-only step, so
the point-delta dataset keeps the original inverse-dynamics transition and
represents it as one ``SKETCH_EXTRUDE`` macro action.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterator

from cad_foundation.vla.io import iter_jsonl


SCHEMA = "cad_vla.fusion_point_delta_step.v1"


def _load_state_index(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["sample_id"]): row for row in iter_jsonl(path)}


def _resolve_asset_path(
    value: str | None,
    *,
    workspace_root: Path,
    fusion_root: Path,
) -> str | None:
    if not value:
        return None
    raw = Path(value)
    candidates = [raw] if raw.is_absolute() else [workspace_root / raw]
    candidates.extend([
        fusion_root / "reconstruction" / raw.name,
        fusion_root / raw,
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve().as_posix()
    return candidates[0].resolve().as_posix()


def _surface_path(surface_root: Path, sample_id: str) -> str:
    return (surface_root / f"{sample_id}.npz").resolve().as_posix()


def _state_asset(
    row: dict[str, Any] | None,
    *,
    workspace_root: Path,
    fusion_root: Path,
    surface_root: Path,
) -> dict[str, Any]:
    if row is None:
        return {
            "sample_id": None,
            "step_path": None,
            "obj_path": None,
            "surface_point_path": None,
        }
    sample_id = str(row["sample_id"])
    return {
        "sample_id": sample_id,
        "step_path": _resolve_asset_path(
            row.get("step_path"),
            workspace_root=workspace_root,
            fusion_root=fusion_root,
        ),
        "obj_path": _resolve_asset_path(
            row.get("obj_path"),
            workspace_root=workspace_root,
            fusion_root=fusion_root,
        ),
        "surface_point_path": _surface_path(surface_root, sample_id),
        "timeline": row.get("timeline"),
        "sequence_index": row.get("sequence_index"),
    }


def iter_macro_rows(
    inverse_manifest: Path,
    *,
    states: dict[str, dict[str, Any]],
    workspace_root: Path,
    fusion_root: Path,
    surface_root: Path,
    strict: bool,
    limit: int,
) -> Iterator[dict[str, Any]]:
    written = 0
    for inverse in iter_jsonl(inverse_manifest):
        if limit > 0 and written >= limit:
            return
        current_id = str(inverse.get("state_t_sample_id") or "")
        next_id = str(inverse.get("state_next_sample_id") or "")
        goal_id = str(inverse.get("goal_sample_id") or "")
        current_state = states.get(current_id)
        next_state = states.get(next_id)
        goal_state = states.get(goal_id)
        missing = [
            name
            for name, value in (
                ("current", current_state),
                ("next", next_state),
                ("goal", goal_state),
            )
            if value is None
        ]
        if missing:
            if strict:
                raise KeyError(
                    f"{inverse.get('transition_id')} is missing state rows: {', '.join(missing)}"
                )
            continue
        current = _state_asset(
            current_state,
            workspace_root=workspace_root,
            fusion_root=fusion_root,
            surface_root=surface_root,
        )
        next_asset = _state_asset(
            next_state,
            workspace_root=workspace_root,
            fusion_root=fusion_root,
            surface_root=surface_root,
        )
        goal = _state_asset(
            goal_state,
            workspace_root=workspace_root,
            fusion_root=fusion_root,
            surface_root=surface_root,
        )
        if strict:
            for role, asset in (("current", current), ("next", next_asset), ("goal", goal)):
                step_path = Path(str(asset.get("step_path") or ""))
                if not step_path.exists():
                    raise FileNotFoundError(
                        f"{inverse.get('transition_id')} {role} STEP is missing: {step_path}"
                    )
        action = dict(inverse.get("cad_action") or {})
        operation = str(inverse.get("operation") or action.get("operation") or "Unknown")
        extent_type = str(inverse.get("extent_type") or action.get("extent_type") or "Unknown")
        transition_id = str(inverse.get("transition_id"))
        yield {
            "schema": SCHEMA,
            "dataset": "fusion360",
            "sample_id": transition_id,
            "transition_id": transition_id,
            "design_id": str(inverse.get("design_id")),
            "split": str(inverse.get("split") or "train"),
            "step_index": int(inverse.get("step_index") or 0),
            "current": current,
            "next": next_asset,
            "goal": goal,
            "instruction": (
                "Create an editable parametric CAD part that matches the "
                "supplied target geometry."
            ),
            "macro_action": {
                "type": "SKETCH_EXTRUDE",
                "operation": operation,
                "extent_type": extent_type,
                "expands_to": ["CREATE_SKETCH_PROFILE", "EXTRUDE"],
            },
            "target_action": {
                "cad_action": action,
                "theta": inverse.get("theta") or {},
                "theta_mask": inverse.get("theta_mask") or {},
                "geometry": inverse.get("geometry") or {},
                "geometry_mask": inverse.get("geometry_mask") or {},
                "profile_bbox_local": inverse.get("profile_bbox_local") or {},
                "profile_bbox_local_mask": inverse.get("profile_bbox_local_mask") or {},
                "profile_curve_types": inverse.get("profile_curve_types") or [],
                "profile_curve_outer": inverse.get("profile_curve_outer") or [],
                "profile_curve_loop_id": inverse.get("profile_curve_loop_id") or [],
                "profile_curve_valid_mask": inverse.get("profile_curve_valid_mask") or [],
                "profile_curve_params_local": inverse.get("profile_curve_params_local") or [],
                "profile_curve_param_local_mask": inverse.get("profile_curve_param_local_mask") or [],
            },
            "change_supervision_path": None,
            "source_inverse_manifest": inverse_manifest.resolve().as_posix(),
        }
        written += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inverse-manifest", type=Path, required=True)
    parser.add_argument("--state-manifest", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, default=Path("."))
    parser.add_argument("--surface-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    workspace_root = args.workspace_root.resolve()
    fusion_root = args.fusion_root.resolve()
    surface_root = args.surface_root.resolve()
    states = _load_state_index(args.state_manifest.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    counters: dict[str, Counter[str]] = {
        "operation": Counter(),
        "extent_type": Counter(),
        "split": Counter(),
    }
    rows = 0
    unique_states: set[str] = set()
    with temporary.open("w", encoding="utf-8") as stream:
        for row in iter_macro_rows(
            args.inverse_manifest.resolve(),
            states=states,
            workspace_root=workspace_root,
            fusion_root=fusion_root,
            surface_root=surface_root,
            strict=bool(args.strict),
            limit=int(args.limit),
        ):
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            rows += 1
            counters["operation"][row["macro_action"]["operation"]] += 1
            counters["extent_type"][row["macro_action"]["extent_type"]] += 1
            counters["split"][row["split"]] += 1
            for role in ("current", "next", "goal"):
                sample_id = row[role].get("sample_id")
                if sample_id:
                    unique_states.add(str(sample_id))
    temporary.replace(args.out)
    summary = {
        "schema": SCHEMA,
        "manifest": args.out.resolve().as_posix(),
        "rows": rows,
        "unique_states": len(unique_states),
        **{name: dict(counter) for name, counter in counters.items()},
    }
    summary_path = args.summary or args.out.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
