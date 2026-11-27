#!/usr/bin/env python3
"""Create compact native-command training data; default is a 32-row CPU smoke."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from external_baselines.dataset import DEFAULT_SOURCE, build_compact_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--val-limit", type=int, default=4)
    parser.add_argument("--full", action="store_true", help="explicitly process all 1877 canonical training candidates")
    parser.add_argument("--max-length", type=int, default=60)
    parser.add_argument("--max-parameters", type=int, default=280)
    args = parser.parse_args()
    audit = build_compact_dataset(args.source, args.output_dir, train_limit=args.train_limit,
                                  val_limit=args.val_limit, full=args.full,
                                  max_length=args.max_length, max_parameters=args.max_parameters)
    print(json.dumps({"event": "compact_native_complete", "output": audit["output"],
                      "candidates": audit["candidate_rows"], "train": audit["retained_train_rows"],
                      "val": audit["validation_rows"], "excluded": audit["excluded_rows"],
                      "output_sha256": audit["output_sha256"]}), flush=True)


if __name__ == "__main__":
    main()
