#!/usr/bin/env python3
"""Run the unchanged trainer and record process-local CUDA peak memory."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    args, _ = parser.parse_known_args()
    if args.run_dir.exists():
        raise FileExistsError(f"Refusing to measure or modify an existing run: {args.run_dir}")
    import torch
    from minimal_cad.io import atomic_json

    started = time.monotonic()
    succeeded = False
    sys.argv[0] = str(ROOT / "tools" / "train.py")
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
        succeeded = True
    finally:
        # No CUDA allocation or lock acquisition occurs before the original
        # trainer: it retains the physical-GPU0/GPU3 guard and shared file lock.
        owns_run = succeeded
        if not owns_run:
            try:
                status = json.loads((args.run_dir / "status.json").read_text())
                owns_run = status.get("pid") == os.getpid()
            except (OSError, ValueError):
                owns_run = False
        if owns_run:
            result = {"schema": "cad_sketch.training_resources.v1", "trainer_returned": succeeded,
                      "elapsed_seconds": time.monotonic() - started,
                      "process_local_cuda_counters": True, "cuda_initialized": torch.cuda.is_initialized()}
            if torch.cuda.is_initialized():
                result.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                              cuda_device_name=torch.cuda.get_device_name())
            atomic_json(args.run_dir / "resource_usage.json", result)


if __name__ == "__main__":
    main()
