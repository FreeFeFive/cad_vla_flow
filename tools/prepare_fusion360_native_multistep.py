#!/usr/bin/env python3
"""Select real multi-step trajectories from the native Fusion 360 dataset.

This selector reads the native-derived Point-Delta manifest directly.  It does
not infer trajectories from the mixed canonical dataset and it never replaces
unsupported actions.  The emitted transition rows are byte-for-byte semantic
copies of the native rows; trajectory identity and split metadata live in a
separate index.

The first-stage eligibility check is deliberately conservative about executor
semantics, but only a pre-screen for Profile capacity.  Authoritative Profile,
Pointer/BRep and CAD execution validation must still be run before calling the
rows training-ready.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


SCHEMA = "cad_autonomous.fusion360_native_multistep_selection.v1"
AUDIT_SCHEMA = "cad_autonomous.fusion360_native_multistep_audit.v1"
NATIVE_SCHEMA = "cad_vla.fusion_point_delta_step.v1"
SUPPORTED_OPERATIONS = frozenset({"JoinFeatureOperation", "CutFeatureOperation"})
SUPPORTED_EXTENT_TYPES = frozenset({"OneSideFeatureExtentType"})
DIRECT_CURVE_TYPES = frozenset({"Line3D", "Circle3D", "Arc3D"})
CONVERTIBLE_CURVE_TYPES = frozenset({"NurbsCurve3D"})

DEFAULT_MANIFEST = Path(
    "/data1/LFM_data/cad_vla_data_v1/fusion360_point_delta_v1/manifests/"
    "fusion360_train_point_delta.jsonl"
)
DEFAULT_SPLIT = Path(
    "/data1/LFM_data/fusion_dataset/fusion_dataset/r1.0.1/train_test.json"
)


@dataclass(frozen=True)
class Capacity:
    max_profiles: int = 2
    max_loops_per_profile: int = 3
    max_curves_per_loop: int = 16

    def to_dict(self) -> dict[str, int]:
        return {
            "max_profiles": self.max_profiles,
            "max_loops_per_profile": self.max_loops_per_profile,
            "max_curves_per_loop": self.max_curves_per_loop,
        }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: row must be an object")
            rows.append(value)
    return rows


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for value in values:
            stream.write(
                json.dumps(dict(value), ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def official_train_designs(path: Path) -> set[str]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("train"), list):
        raise ValueError(f"invalid native train/test split: {path}")
    return {str(item) for item in value["train"]}


def _finite_zero(value: Any, tolerance: float = 1.0e-12) -> bool:
    if value is None:
        return True
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return abs(number) <= tolerance


def _asset_reason(row: Mapping[str, Any]) -> str | None:
    for role in ("current", "next", "goal"):
        asset = row.get(role)
        if not isinstance(asset, Mapping):
            return f"missing_{role}_asset"
        for field in ("step_path", "surface_point_path"):
            raw = str(asset.get(field) or "")
            if not raw or not Path(raw).is_file():
                return f"missing_{role}_{field}"
    return None


def preliminary_rejection_reason(
    row: Mapping[str, Any],
    *,
    capacity: Capacity,
    official_train: set[str] | None,
    require_assets: bool = True,
) -> str | None:
    """Return the first exact reason a row cannot enter the executable pool."""

    if row.get("schema") != NATIVE_SCHEMA:
        return "schema"
    if row.get("dataset") != "fusion360" or row.get("split") != "train":
        return "source_or_split"
    design_id = str(row.get("design_id") or "")
    if not design_id:
        return "missing_design_id"
    if official_train is not None and design_id not in official_train:
        return "not_in_official_train_split"
    macro = row.get("macro_action")
    if not isinstance(macro, Mapping) or macro.get("type") != "SKETCH_EXTRUDE":
        return "macro_action"
    if macro.get("operation") not in SUPPORTED_OPERATIONS:
        return "unsupported_operation"
    if macro.get("extent_type") not in SUPPORTED_EXTENT_TYPES:
        return "unsupported_extent_type"

    target = row.get("target_action")
    if not isinstance(target, Mapping):
        return "missing_target_action"
    action = target.get("cad_action")
    if not isinstance(action, Mapping):
        return "missing_cad_action"
    start = action.get("start_extent")
    if not isinstance(start, Mapping) or start.get("type") != "ProfilePlaneStartDefinition":
        return "unsupported_start_extent"
    offset = start.get("offset")
    if isinstance(offset, Mapping):
        offset = offset.get("value")
    if not _finite_zero(offset):
        return "unsupported_start_offset"
    theta = target.get("theta") or {}
    if not isinstance(theta, Mapping) or not _finite_zero(theta.get("taper_angle_one")):
        return "unsupported_nonzero_taper"

    geometry = target.get("geometry") or {}
    if not isinstance(geometry, Mapping):
        return "missing_geometry"
    try:
        profile_count = int(geometry.get("profile_count") or 0)
        outer_count = int(geometry.get("profile_outer_loop_count") or 0)
        inner_count = int(geometry.get("profile_inner_loop_count") or 0)
    except (TypeError, ValueError):
        return "invalid_profile_counts"
    if not 1 <= profile_count <= capacity.max_profiles:
        return "profile_capacity"
    if outer_count != profile_count or inner_count < 0:
        return "profile_loop_structure"
    if outer_count + inner_count > profile_count * capacity.max_loops_per_profile:
        return "loop_capacity_prescreen"

    valid_mask = list(target.get("profile_curve_valid_mask") or [])
    curve_types = list(target.get("profile_curve_types") or [])
    if len(valid_mask) != len(curve_types):
        return "curve_array_length"
    active_types = {
        str(curve_type)
        for curve_type, valid in zip(curve_types, valid_mask)
        if bool(valid)
    }
    if not active_types:
        return "empty_profile_curves"
    if active_types - DIRECT_CURVE_TYPES - CONVERTIBLE_CURVE_TYPES:
        return "unsupported_curve_type"
    active_count = sum(bool(value) for value in valid_mask)
    maximum_total = (
        profile_count * capacity.max_loops_per_profile * capacity.max_curves_per_loop
    )
    if active_count > maximum_total:
        return "curve_capacity_prescreen"
    if require_assets:
        return _asset_reason(row)
    return None


def admitted_rejection_reason(
    row: Mapping[str, Any], *, capacity: Capacity
) -> str | None:
    """Validate authoritative prepared-row details unavailable in raw rows."""

    statistics = row.get("profile_target_statistics")
    if not isinstance(statistics, Mapping):
        return None
    try:
        profile_count = int(statistics.get("profile_count") or 0)
        loops = int(statistics.get("maximum_loops_per_profile") or 0)
        curves = int(statistics.get("maximum_curves_per_loop") or 0)
    except (TypeError, ValueError):
        return "invalid_authoritative_profile_statistics"
    if not 1 <= profile_count <= capacity.max_profiles:
        return "authoritative_profile_capacity"
    if not 1 <= loops <= capacity.max_loops_per_profile:
        return "authoritative_loop_capacity"
    if not 1 <= curves <= capacity.max_curves_per_loop:
        return "authoritative_curve_capacity"
    curve_types = statistics.get("curve_types") or {}
    if not isinstance(curve_types, Mapping) or set(map(str, curve_types)) - DIRECT_CURVE_TYPES:
        return "authoritative_curve_type"
    replacement = row.get("profile_curve_replacement") or {}
    if not isinstance(replacement, Mapping):
        return "invalid_profile_replacement_audit"
    try:
        replacement_count = int(replacement.get("replacement_count") or 0)
    except (TypeError, ValueError):
        return "invalid_profile_replacement_count"
    if replacement_count:
        # A converted target no longer corresponds exactly to native next.
        return "requires_surrogate_for_native_next"
    return None


def state_continuous(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    left_next = left.get("next") or {}
    right_current = right.get("current") or {}
    left_goal = left.get("goal") or {}
    right_goal = right.get("goal") or {}
    return (
        str(left.get("design_id") or "") == str(right.get("design_id") or "")
        and int(right.get("step_index") or 0) == int(left.get("step_index") or 0) + 1
        and str(left_next.get("sample_id") or "")
        == str(right_current.get("sample_id") or "")
        and str(left_next.get("step_path") or "")
        == str(right_current.get("step_path") or "")
        and str(left_goal.get("sample_id") or "")
        == str(right_goal.get("sample_id") or "")
        and str(left_goal.get("step_path") or "")
        == str(right_goal.get("step_path") or "")
    )


def continuous_runs(
    rows: Sequence[dict[str, Any]],
    *,
    admitted_ids: set[str] | None = None,
    minimum_steps: int = 2,
) -> tuple[list[list[dict[str, Any]]], Counter[str]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("design_id") or "")].append(row)
    runs: list[list[dict[str, Any]]] = []
    breaks: Counter[str] = Counter()
    for values in grouped.values():
        values.sort(key=lambda row: (int(row.get("step_index") or 0), str(row.get("sample_id"))))
        current: list[dict[str, Any]] = []
        for row in values:
            sample_id = str(row.get("sample_id") or "")
            if admitted_ids is not None and sample_id not in admitted_ids:
                if current:
                    if len(current) >= minimum_steps:
                        runs.append(current)
                    current = []
                breaks["not_in_authoritative_admitted_manifest"] += 1
                continue
            if current and not state_continuous(current[-1], row):
                if len(current) >= minimum_steps:
                    runs.append(current)
                current = []
                breaks["state_discontinuity"] += 1
            current.append(row)
        if len(current) >= minimum_steps:
            runs.append(current)
    return runs, breaks


def partition_runs(
    runs: Sequence[Sequence[dict[str, Any]]], exact_steps: int | None
) -> list[list[dict[str, Any]]]:
    if exact_steps is None:
        return [list(run) for run in runs]
    if exact_steps < 2:
        raise ValueError("exact_steps must be at least two")
    output: list[list[dict[str, Any]]] = []
    for run in runs:
        for start in range(0, len(run) - exact_steps + 1, exact_steps):
            output.append(list(run[start : start + exact_steps]))
    return output


def trajectory_score(rows: Sequence[Mapping[str, Any]]) -> tuple[Any, ...]:
    operations = {str(row["macro_action"]["operation"]) for row in rows}
    curves = {
        str(curve_type)
        for row in rows
        for curve_type, valid in zip(
            row["target_action"].get("profile_curve_types") or [],
            row["target_action"].get("profile_curve_valid_mask") or [],
        )
        if bool(valid)
    }
    return (
        len(operations),
        len(curves & DIRECT_CURVE_TYPES),
        -sum("NurbsCurve3D" in {
            str(value) for value in row["target_action"].get("profile_curve_types") or []
        } for row in rows),
        -int(rows[0].get("step_index") or 0),
        str(rows[0].get("design_id") or ""),
    )


def select_chunks(
    chunks: Sequence[list[dict[str, Any]]], transition_count: int
) -> list[list[dict[str, Any]]]:
    if transition_count == 0:
        return sorted(chunks, key=trajectory_score, reverse=True)
    ordered = sorted(chunks, key=trajectory_score, reverse=True)
    selected: list[list[dict[str, Any]]] = []
    remaining = transition_count
    for chunk in ordered:
        if len(chunk) <= remaining:
            selected.append(chunk)
            remaining -= len(chunk)
        if remaining == 0:
            return selected
    raise ValueError(
        f"cannot select exactly {transition_count} transitions from whole trajectories; "
        f"{transition_count - remaining} were composable"
    )


def histogram(runs: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, int]:
    counts = Counter(len(run) for run in runs)
    return {str(length): counts[length] for length in sorted(counts)}


def _trajectory_record(
    rows: Sequence[Mapping[str, Any]], *, trajectory_id: str, split: str
) -> dict[str, Any]:
    return {
        "trajectory_id": trajectory_id,
        "split": split,
        "design_id": str(rows[0]["design_id"]),
        "length": len(rows),
        "goal_sample_id": str(rows[0]["goal"]["sample_id"]),
        "goal_step_path": str(rows[0]["goal"]["step_path"]),
        "transitions": [
            {
                "position": position,
                "sample_id": str(row["sample_id"]),
                "step_index": int(row["step_index"]),
                "current_sample_id": str(row["current"]["sample_id"]),
                "next_sample_id": str(row["next"]["sample_id"]),
                "current_step_path": str(row["current"]["step_path"]),
                "next_step_path": str(row["next"]["step_path"]),
                "operation": str(row["macro_action"]["operation"]),
                "extent_type": str(row["macro_action"]["extent_type"]),
            }
            for position, row in enumerate(rows)
        ],
    }


def iter_selected_rows(chunks: Sequence[Sequence[dict[str, Any]]]) -> Iterator[dict[str, Any]]:
    for chunk in chunks:
        yield from chunk


def build(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    capacity = Capacity(
        max_profiles=args.max_profiles,
        max_loops_per_profile=args.max_loops,
        max_curves_per_loop=args.max_curves,
    )
    if min(capacity.to_dict().values()) <= 0:
        raise ValueError("all capacity values must be positive")
    rows = read_jsonl(args.manifest.resolve())
    official = official_train_designs(args.official_split.resolve())
    all_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        all_grouped[str(row.get("design_id") or "")].append(row)
    native_runs: list[list[dict[str, Any]]] = []
    for values in all_grouped.values():
        values.sort(key=lambda row: (int(row.get("step_index") or 0), str(row.get("sample_id"))))
        current: list[dict[str, Any]] = []
        for row in values:
            if current and not state_continuous(current[-1], row):
                if len(current) >= args.minimum_steps:
                    native_runs.append(current)
                current = []
            current.append(row)
        if len(current) >= args.minimum_steps:
            native_runs.append(current)

    rejection_counts: Counter[str] = Counter()
    eligible: list[dict[str, Any]] = []
    for row in rows:
        reason = preliminary_rejection_reason(
            row,
            capacity=capacity,
            official_train=official,
            require_assets=not args.skip_asset_checks,
        )
        if reason is None:
            eligible.append(row)
        else:
            rejection_counts[reason] += 1

    admitted_ids: set[str] | None = None
    admitted_by_id: dict[str, dict[str, Any]] = {}
    admitted_rejections: Counter[str] = Counter()
    admitted_sha256 = None
    if args.admitted_manifest is not None:
        admitted_rows = read_jsonl(args.admitted_manifest.resolve())
        for row in admitted_rows:
            reason = admitted_rejection_reason(row, capacity=capacity)
            if reason is not None:
                admitted_rejections[reason] += 1
                continue
            sample_id = str(row.get("sample_id") or "")
            if not sample_id:
                admitted_rejections["missing_admitted_sample_id"] += 1
                continue
            if sample_id in admitted_by_id:
                raise ValueError(f"duplicate admitted sample_id: {sample_id}")
            admitted_by_id[sample_id] = row
        admitted_ids = set(admitted_by_id)
        admitted_sha256 = sha256(args.admitted_manifest.resolve())
    runs, break_counts = continuous_runs(
        eligible,
        admitted_ids=admitted_ids,
        minimum_steps=args.minimum_steps,
    )
    chunks = partition_runs(runs, args.exact_steps)
    train_chunks = select_chunks(chunks, args.train_transitions)
    train_ids = {str(row["sample_id"]) for row in iter_selected_rows(train_chunks)}
    remaining_chunks = [
        chunk
        for chunk in chunks
        if not train_ids.intersection(str(row["sample_id"]) for row in chunk)
    ]
    val_chunks = select_chunks(remaining_chunks, args.val_transitions) if args.val_transitions else []

    args.output_dir.mkdir(parents=True, exist_ok=False)
    suffix = "prepared" if args.emit_admitted_rows else "native"
    train_path = args.output_dir / f"train.{suffix}.jsonl"
    val_path = args.output_dir / f"val.{suffix}.jsonl"
    trajectory_path = args.output_dir / "trajectories.jsonl"
    if args.emit_admitted_rows:
        if not admitted_by_id:
            raise ValueError("--emit-admitted-rows requires a nonempty --admitted-manifest")
        train_values = [
            admitted_by_id[str(row["sample_id"])] for row in iter_selected_rows(train_chunks)
        ]
        val_values = [
            admitted_by_id[str(row["sample_id"])] for row in iter_selected_rows(val_chunks)
        ]
    else:
        train_values = list(iter_selected_rows(train_chunks))
        val_values = list(iter_selected_rows(val_chunks))
    write_jsonl(train_path, train_values)
    write_jsonl(val_path, val_values)
    trajectory_rows = [
        _trajectory_record(chunk, trajectory_id=f"train_{index:05d}", split="train")
        for index, chunk in enumerate(train_chunks)
    ] + [
        _trajectory_record(chunk, trajectory_id=f"val_{index:05d}", split="val")
        for index, chunk in enumerate(val_chunks)
    ]
    write_jsonl(trajectory_path, trajectory_rows)

    selected = list(iter_selected_rows(train_chunks)) + list(iter_selected_rows(val_chunks))
    prepared_rows_emitted = bool(args.emit_admitted_rows)
    report = {
        "schema": SCHEMA,
        "status": (
            "COMPLETE_PREPARED_SELECTION"
            if prepared_rows_emitted
            else "COMPLETE_PRELIMINARY_SELECTION"
        ),
        "training_ready": False,
        "required_next_validation": ([
            "pointer_brep_tensorization",
            "dataset_tensorization_and_fsq_roundtrip",
            "real_cad_gt_oracle_execution",
        ] if prepared_rows_emitted else [
            "authoritative_profile_target_build",
            "pointer_brep_tensorization",
            "dataset_tensorization_and_fsq_roundtrip",
            "real_cad_gt_oracle_execution",
        ]),
        "source_policy": "native_fusion360_train_point_delta_only",
        "trajectory_policy": "exact_recorded_current_to_next_state_continuity",
        "goal_policy": "native_recorded_final_design_goal",
        "unsupported_action_policy": "reject_without_relabeling",
        "source_manifest": str(args.manifest.resolve()),
        "source_manifest_sha256": sha256(args.manifest.resolve()),
        "official_split": str(args.official_split.resolve()),
        "official_split_sha256": sha256(args.official_split.resolve()),
        "admitted_manifest": (
            str(args.admitted_manifest.resolve()) if args.admitted_manifest else None
        ),
        "admitted_manifest_sha256": admitted_sha256,
        "admitted_row_source_emitted": prepared_rows_emitted,
        "admitted_rejection_counts": dict(sorted(admitted_rejections.items())),
        "capacity": capacity.to_dict(),
        "minimum_steps": args.minimum_steps,
        "exact_steps": args.exact_steps,
        "source_rows": len(rows),
        "source_designs": len(all_grouped),
        "native_continuous_run_count": len(native_runs),
        "native_continuous_run_length_histogram": histogram(native_runs),
        "preliminary_eligible_rows": len(eligible),
        "preliminary_rejection_counts": dict(sorted(rejection_counts.items())),
        "trajectory_break_counts": dict(sorted(break_counts.items())),
        "eligible_run_count": len(runs),
        "eligible_run_length_histogram": histogram(runs),
        "candidate_chunk_count": len(chunks),
        "candidate_chunk_length_histogram": histogram(chunks),
        "train_transition_count": sum(map(len, train_chunks)),
        "val_transition_count": sum(map(len, val_chunks)),
        "train_trajectory_count": len(train_chunks),
        "val_trajectory_count": len(val_chunks),
        "selected_design_count": len({str(row["design_id"]) for row in selected}),
        "operation_distribution": dict(sorted(Counter(
            str(row["macro_action"]["operation"]) for row in selected
        ).items())),
        "outputs": {
            "train": str(train_path.resolve()),
            "train_sha256": sha256(train_path),
            "val": str(val_path.resolve()),
            "val_sha256": sha256(val_path),
            "trajectories": str(trajectory_path.resolve()),
            "trajectories_sha256": sha256(trajectory_path),
        },
    }
    write_json(args.output_dir / "selection.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--official-split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--admitted-manifest", type=Path)
    parser.add_argument("--emit-admitted-rows", action="store_true")
    parser.add_argument("--minimum-steps", type=int, default=2)
    parser.add_argument("--exact-steps", type=int)
    parser.add_argument("--train-transitions", type=int, default=0)
    parser.add_argument("--val-transitions", type=int, default=0)
    parser.add_argument("--max-profiles", type=int, default=2)
    parser.add_argument("--max-loops", type=int, default=3)
    parser.add_argument("--max-curves", type=int, default=16)
    parser.add_argument("--skip-asset-checks", action="store_true")
    return parser.parse_args()


def main() -> None:
    report = build(parse_args())
    print(json.dumps({
        "status": report["status"],
        "source_rows": report["source_rows"],
        "preliminary_eligible_rows": report["preliminary_eligible_rows"],
        "eligible_run_count": report["eligible_run_count"],
        "train_transition_count": report["train_transition_count"],
        "val_transition_count": report["val_transition_count"],
        "selected_design_count": report["selected_design_count"],
        "output_dir": str(Path(report["outputs"]["train"]).parent),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
