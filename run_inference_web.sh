#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/env.sh"
exec uv run --project "$cad_repo" --no-sync python "$cad_repo/serve_inference.py" "$@"
