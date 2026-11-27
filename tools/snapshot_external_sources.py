#!/usr/bin/env python3
"""Keep a small source snapshot and verify recorded training source hashes."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execution_dependencies():
    """Resolve the same legacy compiler/renderer imports as native execution."""
    from minimal_cad.data import configure_legacy
    configure_legacy()
    for name in ("cad_vla_flow.profile_compiler", "cad_vla_flow.profile_schema",
                 "minimal_cad.sketch_executor"):
        importlib.import_module(name)
    result = []
    for name, module in sorted(sys.modules.items()):
        if not (name == "cad_vla_flow" or name.startswith("cad_vla_flow.")
                or name == "cad_foundation" or name.startswith("cad_foundation.")):
            continue
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).suffix == ".py":
            path = Path(filename).resolve()
            parts = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
            result.append((name, path, Path("dependencies", *parts, path.name)))
    return result


def copy_verified(source, destination):
    before = sha(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if sha(destination) != before or sha(source) != before:
        raise ValueError(f"source changed during snapshot: {source}")
    return before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    files = set((ROOT / "external_baselines").rglob("*.py"))
    files.update((ROOT / "third_party/DeepCAD/model").rglob("*.py"))
    files.update((ROOT / "tools").glob("*external*.py"))
    files.update((ROOT / "external_baselines").rglob("*.md"))
    files.update((ROOT / "third_party/DeepCAD/cadlib/__init__.py",
                  ROOT / "third_party/DeepCAD/cadlib/macro.py", ROOT / "pyproject.toml"))
    for name in ("minimal_cad/language.py", "minimal_cad/multiview.py", "minimal_cad/data.py",
                 "minimal_cad/sketch_geometry.py", "minimal_cad/sketch_executor.py",
                 "minimal_cad/sketch_kernel.py", "minimal_cad/sketch_kernel_metrics.py",
                 "tools/run_multistep_closed_loop.py"):
        files.add(ROOT / name)
    for candidate in (ROOT / "third_party/DeepCAD/LICENSE", ROOT / "third_party/DeepCAD/LICENSE.txt"):
        if candidate.is_file():
            files.add(candidate)
    bindings = []
    for config in args.training_config:
        recorded = json.loads(config.read_text())
        verified = {}
        for name, expected in recorded["source_sha256"].items():
            path = ROOT / name
            if sha(path) != expected:
                raise ValueError(f"training source changed since initialization: {path}")
            verified[name] = expected
        bindings.append({"config": str(config.resolve()), "config_sha256": sha(config),
                         "originally_recorded_sources_verified": verified})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    receipts = []
    for source in sorted(files):
        relative = source.relative_to(ROOT)
        destination = args.output_dir / "project" / relative
        before = copy_verified(source, destination)
        receipts.append({"path": str(relative), "sha256": before, "bytes": source.stat().st_size})
    dependencies = []
    for module_name, source, relative in execution_dependencies():
        before = copy_verified(source, args.output_dir / relative)
        dependencies.append({"module": module_name, "source_path": str(source),
            "snapshot_path": str(relative), "sha256": before, "bytes": source.stat().st_size})
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT / "third_party/DeepCAD",
                            check=True, text=True, capture_output=True).stdout.strip()
    manifest = {"schema": "external_baselines.source_snapshot.v1", "created_at": time.time(),
        "project": str(ROOT), "official_deepcad_commit": commit,
        "source_files": receipts, "execution_dependency_modules": dependencies, "training_bindings": bindings,
        "timing": "snapshot taken during active task; originally recorded training sources independently verified",
        "datasets_or_weights_copied": False}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"snapshot": str(args.output_dir), "files": len(receipts),
                      "dependency_modules": len(dependencies),
                      "bytes": sum(r["bytes"] for r in receipts + dependencies),
                      "verified_training_configs": len(bindings)}))


if __name__ == "__main__":
    main()
