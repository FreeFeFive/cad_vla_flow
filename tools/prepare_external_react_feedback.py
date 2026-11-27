#!/usr/bin/env python3
"""Prepare ReACT demonstration feedback; no GPU training or CAD synthesis."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from external_baselines.react.feedback import prepare_react_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Full compact native dataset.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--val-limit", type=int, default=4)
    parser.add_argument("--max-sequence", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare_react_dataset(args.input, args.output_dir,
                          train_limit=None if args.full else args.train_limit,
                          val_limit=args.val_limit, max_sequence=args.max_sequence)


if __name__ == "__main__":
    main()
