#!/usr/bin/env bash
# Independent v3 outputs; no implicit resume, no full-data loading.
set -euo pipefail
autonomous_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
autonomous_run=/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_train32_20260916_v1
autonomous_source=/home/amax/LFM/cad_vla_flow_runs/cad_sketch_train32_no_r20c_20260915_v1/cache/cache.pt
autonomous_python=/home/amax/anaconda3/envs/lfm/bin/python
if [[ $# -ne 1 ]]; then
    echo 'Usage: bash run_autonomous.sh tests|prepare|dry|train|cad' >&2
    exit 2
fi
if [[ "$1" == tests && -n "${PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$autonomous_project:$PYTHONPATH"
else
    export PYTHONPATH="$autonomous_project:/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata"
fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export QT_QPA_PLATFORM=offscreen
cd "$autonomous_project"
case "$1" in
    tests)
        export CUDA_VISIBLE_DEVICES=''
        exec uv run --locked python -m pytest -q -p no:cacheprovider
        ;;
    prepare)
        export CUDA_VISIBLE_DEVICES=''
        exec "$autonomous_python" tools/prepare_autonomous_cache.py \
            --source-cache "$autonomous_source" --output-dir "$autonomous_run/cache" \
            --train-limit 32 --val-limit 4
        ;;
    dry|train)
        export CUDA_VISIBLE_DEVICES=3
        if [[ "$1" == dry ]]; then
            exec "$autonomous_python" tools/run_measured_train.py --cache "$autonomous_run/cache/cache.pt" \
                --run-dir "$autonomous_run/dry_v1" --device cuda:0 \
                --stage1-steps 2 --stage2-steps 2 --eval-every 1 --force-stage2 \
                --stage1-lr 0.0005 --stage2-lr 0.0003
        fi
        exec "$autonomous_python" tools/run_measured_train.py --cache "$autonomous_run/cache/cache.pt" \
            --run-dir "$autonomous_run/train_v1" --device cuda:0 \
            --stage1-steps 800 --stage2-steps 600 --eval-every 25 \
            --stage1-lr 0.0005 --stage2-lr 0.0003
        ;;
    cad)
        export CUDA_VISIBLE_DEVICES=''
        exec "$autonomous_python" tools/evaluate_cad.py --cache "$autonomous_run/cache/cache.pt" \
            --run-dir "$autonomous_run/train_v1" --output-dir "$autonomous_run/cad_v1" \
            --splits train val --max-per-split 32
        ;;
    *) echo "Unknown phase: $1" >&2; exit 2 ;;
esac
