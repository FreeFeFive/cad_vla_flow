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
    status_paths = sorted(root.glob("rollout_status.*.tsv"))
    lines = []
    for path in status_paths:
        lines.extend(path.read_text(encoding="utf-8").splitlines()[1:])
    panel_path = root / "panel_rows.json"
    expected = None
    if panel_path.is_file():
        panel = json.loads(panel_path.read_text(encoding="utf-8"))
        expected = len(panel.get("selected_rows") or [])
    final_path = root / "FINAL_STATUS.json"
    final = json.loads(final_path.read_text()) if final_path.is_file() else None

    print("CAD-VLA-FLOW Recall-first R8 FreeCAD Closed Loop")
    print("=" * 76)
    print(f"phase                 : {phase}")
    print(f"completed rows        : {len(lines)}" + (f"/{expected}" if expected else ""))
    print("candidate policy      : Skeleton>=12, complete Action<=36")
    print("effect learned prune  : disabled")
    print("FreeCAD per row       : all compilable candidates, up to 36")
    print(f"final                  : {final.get('status') if final else 'RUNNING'}")
    print(f"run_dir                : {root}")
    if lines:
        print("\nlatest rows:")
        print("\n".join(lines[-6:]))


if __name__ == "__main__":
    main()
