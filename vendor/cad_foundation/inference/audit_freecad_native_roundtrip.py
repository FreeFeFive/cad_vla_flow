"""Audit GT token -> native IR -> FreeCAD without loading the policy model."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from cad_foundation.vla.action_ir import parse_action_tokens
from cad_foundation.vla.compiler import CADActionCompiler
from cad_foundation.vla.executor import (
    ExecutionContext,
    FreeCADExecutor,
    length_unit_scale_for_dataset,
    next_state_oracle_quality,
)
from cad_foundation.vla.io import iter_jsonl, resolve_path, write_json, write_jsonl
from cad_foundation.vla.schema import deserialize_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--action", default="extrude")
    parser.add_argument("--freecad-cmd", default="/usr/bin/freecadcmd")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--root", type=Path, action="append", default=[])
    return parser.parse_args()


def _existing_asset(value: Any, roots: list[Path]) -> Path | None:
    path = resolve_path(value, roots)
    if path is not None and path.exists():
        return path
    if value:
        name = Path(str(value)).name
        for root in roots:
            direct = root / "reconstruction" / name
            if direct.exists():
                return direct.resolve()
    return None


def _design_json(row: dict[str, Any], fusion_root: Path) -> Path | None:
    candidate = fusion_root / "reconstruction" / f"{row.get('episode_id')}.json"
    return candidate.resolve() if candidate.exists() else None


def _increment(counter: dict[str, Counter[str]], operation: str, name: str, value: bool) -> None:
    counter[operation][name] += int(bool(value))
    counter["__all__"][name] += int(bool(value))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    roots = [args.manifest.resolve().parent, args.fusion_root.resolve(), *[root.resolve() for root in args.root]]
    compiler = CADActionCompiler()
    executor = FreeCADExecutor(freecad_cmd=args.freecad_cmd, timeout=args.timeout)
    rows_out: list[dict[str, Any]] = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    selected = 0

    for source_index, row in enumerate(iter_jsonl(args.manifest)):
        target_ir = row.get("target_ir") or {}
        if str(target_ir.get("action", "")).lower() != str(args.action).lower():
            continue
        if selected < max(int(args.start_index), 0):
            selected += 1
            continue
        if args.max_rows > 0 and len(rows_out) >= args.max_rows:
            break

        tokens = deserialize_tokens(row.get("target_sequence") or [])
        action_ir = parse_action_tokens(tokens, entities=row.get("entities") or [])
        compiled = compiler.compile(action_ir)
        operation = str(compiled.cad_action.get("operation") or "unknown")
        native_valid = not bool((compiled.native_action or {}).get("validation_errors"))
        current = row.get("current") or {}
        next_state = row.get("next") or {}
        goal = row.get("goal") or {}
        current_step = _existing_asset(current.get("step_path"), roots)
        next_step = _existing_asset(next_state.get("step_path"), roots)
        goal_step = _existing_asset(goal.get("step_path"), roots)
        context = ExecutionContext(
            current_step=current_step,
            next_step=next_step,
            goal_step=goal_step,
            output_root=args.output_dir / "executions" / f"row_{source_index:06d}",
            design_json=_design_json(row, args.fusion_root),
            entities=list(row.get("entities") or []),
            length_unit_scale=length_unit_scale_for_dataset(row.get("dataset")),
        )
        missing_assets = [
            name for name, value in (("current_step", current_step), ("next_step", next_step))
            if value is None
        ]
        result = None
        oracle = {"passed": False, "reasons": ["compile_only"]}
        if not args.compile_only and not missing_assets and native_valid:
            result = executor.execute(
                compiled,
                action_ir,
                context,
                candidate_id=f"gt_{source_index:06d}",
            )
            oracle = next_state_oracle_quality(
                result.metrics,
                executed=result.executed,
                solid_valid=result.solid_valid,
            )
        record = {
            "source_manifest_index": source_index,
            "sample_id": row.get("sample_id"),
            "operation": operation,
            "native_contract_valid": native_valid,
            "missing_assets": missing_assets,
            "compiled": compiled.to_json(),
            "execution": result.to_json() if result is not None else None,
            "next_state_oracle": oracle,
        }
        rows_out.append(record)
        counts[operation]["rows"] += 1
        counts["__all__"]["rows"] += 1
        _increment(counts, operation, "native_contract_valid", native_valid)
        _increment(counts, operation, "assets_ready", not missing_assets)
        _increment(counts, operation, "executed", bool(result and result.executed))
        _increment(counts, operation, "solid_valid", bool(result and result.solid_valid))
        _increment(counts, operation, "fcstd_written", bool(result and result.output_document))
        _increment(counts, operation, "oracle_passed", bool(oracle.get("passed")))

    output_jsonl = args.output_dir / "native_roundtrip.jsonl"
    write_jsonl(output_jsonl, rows_out)
    summary = {
        "schema": "cad_vla.freecad_native_roundtrip_summary.v1",
        "manifest": args.manifest.resolve().as_posix(),
        "compile_only": bool(args.compile_only),
        "rows": len(rows_out),
        "by_operation": {key: dict(value) for key, value in sorted(counts.items())},
        "output": output_jsonl.as_posix(),
    }
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

