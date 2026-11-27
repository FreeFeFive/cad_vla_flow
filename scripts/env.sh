#!/usr/bin/env bash
cad_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$cad_repo:$cad_repo/vendor/r23/src:$cad_repo/vendor:$cad_repo/vendor/sonata${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
