#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir
    phase_path = root / ".phase"
    phase = phase_path.read_text().strip() if phase_path.is_file() else "waiting"
    panel = read_json(root / "panel_rows.json")
    expected = len(panel.get("selected_rows") or [])
    rows = []
    for path in sorted(root.glob("rollout_status.*.tsv")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle, delimiter="\t"))
    report_status = Counter(row.get("report_status", "MISSING") for row in rows)
    process_exit = Counter(row.get("process_exit", "MISSING") for row in rows)
    config = read_json(root / "config_search_boundary.json")
    candidate_count = (config.get("inference") or {}).get("candidate_count", "N/A")
    final = read_json(root / "FINAL_STATUS.json")

    print("CAD-VLA-FLOW Serial Top-8 Boundary R16")
    print("=" * 76)
    print(f"phase                    : {phase}")
    print(f"completed rows           : {len(rows)}/{expected or 'N/A'}")
    print(f"retained complete paths  : {candidate_count}/row")
    print(f"report PASS/FAIL         : {report_status.get('PASS', 0)}/{report_status.get('FAIL', 0)}")
    print(f"process exit distribution: {dict(process_exit)}")
    print(f"final                    : {final.get('status', 'RUNNING')}")
    if final:
        print(f"strict oracle rows       : {final.get('strict_oracle_rows', 'N/A')}")
    print(f"run_dir                  : {root}")
    if rows:
        print("\nlatest rows:")
        for row in rows[-6:]:
            print("\t".join(str(row.get(key, "")) for key in (
                "split", "row_index", "source_dataset", "operation",
                "process_exit", "report_status", "elapsed_seconds",
            )))


if __name__ == "__main__":
    main()
