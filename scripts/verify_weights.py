"""Check local checkpoint and provenance files against the repository manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=os.environ.get("CAD_VLA_WEIGHTS", ROOT / "weights"))
    parser.add_argument("--required-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "weights.manifest.json").read_text())
    checked = failures = 0
    for item in manifest:
        if args.required_only and not item["required"]:
            continue
        checked += 1
        path = args.weights.expanduser() / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            print(f"Missing or incorrect size: {path}")
            failures += 1
            continue
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != item["sha256"]:
            print(f"SHA-256 mismatch: {path}")
            failures += 1
    print(f"{checked - failures}/{checked} files verified")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
