#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir
    phase = (root / ".phase").read_text().strip() if (root / ".phase").is_file() else "waiting"
    lines: list[str] = []
    for path in sorted(root.glob("rollout_status.*.tsv")):
        lines.extend(path.read_text(encoding="utf-8").splitlines()[1:])
    panel_path = root / "panel_rows.json"
    expected = None
    if panel_path.is_file():
        expected = len(json.loads(panel_path.read_text(encoding="utf-8"))["selected_rows"])
    final_path = root / "FINAL_STATUS.json"
    final = json.loads(final_path.read_text()) if final_path.is_file() else None
    config_path = root / "config_nested_module_topk.json"
    complete = "N/A"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        complete = (config.get("inference") or {}).get("candidate_count", "N/A")

    print("CAD-VLA-FLOW R10 Nested Module Top-K FreeCAD Closed Loop")
    print("=" * 76)
    print(f"phase                 : {phase}")
    print(f"completed rows        : {len(lines)}" + (f"/{expected}" if expected else ""))
    print(f"complete actions/row  : {complete}")
    print("combination policy    : conditional Cartesian product, no parent pruning")
    print("FreeCAD policy        : execute every compilable complete Action")
    print(f"final                 : {final.get('status') if final else 'RUNNING'}")
    print(f"run_dir               : {root}")
    if lines:
        print("\nlatest rows:")
        print("\n".join(lines[-6:]))


if __name__ == "__main__":
    main()

