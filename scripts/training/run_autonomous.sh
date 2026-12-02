#!/usr/bin/env bash
# Independent v3 outputs; no implicit resume, no full-data loading.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../env.sh"
autonomous_project=$cad_repo
autonomous_run="${CAD_VLA_RUNS:-$cad_repo/runs}/autonomous32"
autonomous_python=(uv run --project "$cad_repo" --no-sync python)
if [[ $# -ne 1 ]]; then
    echo 'Usage: bash scripts/training/run_autonomous.sh tests|prepare|dry|train|cad' >&2
    exit 2
fi
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export QT_QPA_PLATFORM=offscreen
cd "$autonomous_project"
case "$1" in
    tests)
        export CUDA_VISIBLE_DEVICES=''
        exec "${autonomous_python[@]}" -m pytest -q -p no:cacheprovider
        ;;
    prepare)
        : "${CAD_VLA_SOURCE_CACHE:?Set CAD_VLA_SOURCE_CACHE to the source feature cache}"
        export CUDA_VISIBLE_DEVICES=''
        exec "${autonomous_python[@]}" tools/prepare_autonomous_cache.py \
            --source-cache "$CAD_VLA_SOURCE_CACHE" --output-dir "$autonomous_run/cache" \
            --train-limit 32 --val-limit 4
        ;;
    dry|train)
        if [[ "$1" == dry ]]; then
            exec "${autonomous_python[@]}" tools/run_measured_train.py --cache "$autonomous_run/cache/cache.pt" \
                --run-dir "$autonomous_run/dry_v1" --device cuda:0 \
                --stage1-steps 2 --stage2-steps 2 --eval-every 1 --force-stage2 \
                --stage1-lr 0.0005 --stage2-lr 0.0003
        fi
        exec "${autonomous_python[@]}" tools/run_measured_train.py --cache "$autonomous_run/cache/cache.pt" \
            --run-dir "$autonomous_run/train_v1" --device cuda:0 \
            --stage1-steps 800 --stage2-steps 600 --eval-every 25 \
            --stage1-lr 0.0005 --stage2-lr 0.0003
        ;;
    cad)
        export CUDA_VISIBLE_DEVICES=''
        exec "${autonomous_python[@]}" tools/evaluate_cad.py --cache "$autonomous_run/cache/cache.pt" \
            --run-dir "$autonomous_run/train_v1" --output-dir "$autonomous_run/cad_v1" \
            --splits train val --max-per-split 32
        ;;
    *) echo "Unknown phase: $1" >&2; exit 2 ;;
esac
