#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$cad_repo"
example="${CAD_VLA_EXAMPLE:-$cad_repo/data/example}"
exec bash run_inference.sh --current-step "$example/current.step" \
    --current-points "$example/current.npz" --target-points "$example/target.npz" \
    --text 'create one circular profile on the selected support face and extrude it' "$@"
