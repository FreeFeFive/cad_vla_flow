"""Merge/deduplicate CAD-VLA manifests while preserving dataset provenance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cad_foundation.vla.builders_common import manifest_stats
from cad_foundation.vla.io import iter_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()
    written = 0
    with output.open("w", encoding="utf-8") as handle:
        for path in args.manifest:
            for row in iter_jsonl(path.resolve()):
                key = (str(row.get("dataset", "unknown")), str(row.get("sample_id")))
                if key in seen:
                    continue
                seen.add(key)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
    summary = manifest_stats(iter_jsonl(output))
    summary["written_rows"] = written
    summary["saved_manifest"] = args.out.resolve().as_posix()
    if args.summary:
        write_json(args.summary.resolve(), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
