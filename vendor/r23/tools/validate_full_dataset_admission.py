"""Validate the exact full Admission selected for Direct Q256 training."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


EXPECTED_ADMISSION_SHA256 = (
    "8b4de1f519574b4a281023abc1c6a41788834b18ffcdc26a308603e16594f32d"
)
EXPECTED_ROWS = {"train": 12441, "val": 127, "test": 132}
EXPECTED_SOURCES = {
    "train": {"fusion360_gallery": 400, "zero_to_cad": 12041},
    "val": {"fusion360_gallery": 45, "zero_to_cad": 82},
    "test": {"fusion360_gallery": 49, "zero_to_cad": 83},
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_name(row: dict[str, object]) -> str:
    for key in ("source_dataset", "dataset_source", "dataset"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return "unspecified"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    admission_path = root / "canonical_dataset_admission.json"
    if not admission_path.is_file():
        raise FileNotFoundError(f"full Admission is missing: {admission_path}")
    digest = file_sha256(admission_path)
    if digest != EXPECTED_ADMISSION_SHA256:
        raise ValueError(
            "full Admission bytes differ: "
            f"actual={digest}, expected={EXPECTED_ADMISSION_SHA256}"
        )
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    if admission.get("status") != "PASS":
        raise ValueError("full Admission status is not PASS")

    observed_rows: dict[str, int] = {}
    observed_sources: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        manifest = root / f"{split}.canonical.jsonl"
        count = 0
        sources: Counter[str] = Counter()
        with manifest.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(
                        f"non-object row in {manifest}:{line_number}"
                    )
                count += 1
                sources[source_name(row)] += 1
        expected_admission_rows = (
            ((admission.get("manifests") or {}).get(split) or {}).get("rows")
        )
        if count != EXPECTED_ROWS[split] or count != expected_admission_rows:
            raise ValueError(
                f"{split} row count differs: actual={count}, "
                f"package={EXPECTED_ROWS[split]}, admission={expected_admission_rows}"
            )
        if dict(sorted(sources.items())) != EXPECTED_SOURCES[split]:
            raise ValueError(
                f"{split} source distribution differs: {dict(sources)}"
            )
        observed_rows[split] = count
        observed_sources[split] = dict(sorted(sources.items()))

    print(
        json.dumps(
            {
                "schema": "cad_vla_flow.full_admission_preflight.v1",
                "status": "PASS",
                "dataset_root": root.as_posix(),
                "admission_sha256": digest,
                "rows": observed_rows,
                "total_rows": sum(observed_rows.values()),
                "sources": observed_sources,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
