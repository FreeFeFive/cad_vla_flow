#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec uv run --project "$cad_repo" --no-sync python "$cad_repo/tools/run_multistep_closed_loop.py" "$@"
