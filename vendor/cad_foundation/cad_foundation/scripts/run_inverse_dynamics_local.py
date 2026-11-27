"""Local launcher for inverse-dynamics mapper training.

This script sets the src-layout import path and the local data root, then
delegates to the regular training entrypoint.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
LOCAL_CONFIG = PROJECT_ROOT / "configs" / "inverse_dynamics_process_prior_mapper_dtype_moe_local.yaml"


def _has_arg(name: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in sys.argv[1:])


def main() -> None:
    sys.path.insert(0, str(SRC_ROOT))
    os.environ.setdefault("CAD_FOUNDATION_LOCAL_DATA_ROOT", str(PROJECT_ROOT / "data"))
    if not _has_arg("--config"):
        sys.argv.extend(["--config", str(LOCAL_CONFIG)])

    from cad_foundation.training.train_inverse_dynamics_head import main as train_main

    train_main()


if __name__ == "__main__":
    main()
