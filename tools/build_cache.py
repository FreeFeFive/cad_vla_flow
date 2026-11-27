#!/usr/bin/env python3
"""Retired minimal-cache entry point; the sketch project uses a declared panel."""


def main() -> None:
    raise SystemExit(
        "This legacy cache entry is disabled in CAD-VLA-FLOW-SKETCH-20260914. "
        "Use tools/build_sketch_cache.py with --source-cache, --source-index 27, "
        "--panel-dir and --output-dir; add --preflight-only for CPU validation."
    )


if __name__ == "__main__":
    main()
