"""Paths for the portable checkout and the FreeCAD subprocess."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
DEFAULT_SOURCE = VENDOR / "r23"
WEIGHTS = Path(os.environ.get("CAD_VLA_WEIGHTS", ROOT / "weights")).expanduser().resolve()
RUNS = Path(os.environ.get("CAD_VLA_RUNS", ROOT / "runs")).expanduser().resolve()
FRONTEND_ASSETS = WEIGHTS / "frontend-contract"


def gpu_lock_path(physical_gpu: str) -> Path:
    """Use the second lock only for an explicitly co-scheduled GPU process."""
    suffix = "-shared" if os.environ.get("CAD_VLA_SHARE_GPU") == "1" else ""
    return Path(f"/tmp/cad_vla_minimal_gpu{physical_gpu}{suffix}.lock")


def configure_imports(source_root: Path = DEFAULT_SOURCE) -> None:
    for path in (VENDOR, VENDOR / "sonata", source_root / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def freecad_command() -> Path:
    command = os.environ.get("CAD_VLA_FREECAD")
    if command:
        return Path(shutil.which(command) or command)
    packaged = Path("/usr/lib/freecad/bin/freecadcmd-python3")
    if packaged.is_file():
        return packaged
    return Path(shutil.which("FreeCADCmd") or shutil.which("freecadcmd") or "freecadcmd")


def freecad_environment() -> dict[str, str]:
    """Keep FreeCAD's embedded Python isolated from the model environment."""
    env = os.environ.copy()
    virtual_env = env.pop("VIRTUAL_ENV", None)
    if virtual_env:
        model_bin = (Path(virtual_env) / "bin").resolve()
        env["PATH"] = os.pathsep.join(
            entry for entry in env.get("PATH", os.defpath).split(os.pathsep)
            if entry and Path(entry).resolve() != model_bin
        )
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env
