#!/usr/bin/env bash
set -euo pipefail
scale_project=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
scale_run=/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real1000_20260917_v1
scale_python=/home/amax/anaconda3/envs/lfm/bin/python
export PYTHONPATH="$scale_project:/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1
cd "$scale_project"
case "${1:-}" in
 tests)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" -m pytest -q -p no:cacheprovider ;;
 gt-preflight)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/check_scale_preflight.py --input-dir "$scale_run/preflight4" --output-dir "$scale_run/gt_preflight4" ;;
 prepare)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/prepare_scale1000.py prepare --input-dir "$scale_run/selection" --output-dir "$scale_run/prepared1000" ;;
 cache-dry)
    export CUDA_VISIBLE_DEVICES=3
    exec "$scale_python" tools/prepare_scale1000.py cache --input-dir "$scale_run/preflight4" --output-dir "$scale_run/cache_dry4" ;;
 cache)
    export CUDA_VISIBLE_DEVICES=3
    exec "$scale_python" tools/prepare_scale1000.py cache --input-dir "$scale_run/prepared1000" --output-dir "$scale_run/cache1000" ;;
 dry)
    export CUDA_VISIBLE_DEVICES=3
    exec "$scale_python" tools/run_measured_train.py --cache "$scale_run/cache_dry4/cache.pt" \
      --run-dir "$scale_run/dry_v1" --device cuda:0 --batch-size 2 \
      --stage1-steps 2 --stage2-steps 2 --eval-every 1 --force-stage2 \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 ;;
 train)
    export CUDA_VISIBLE_DEVICES=3
    exec "$scale_python" tools/run_measured_train.py --cache "$scale_run/cache1000/cache.pt" \
      --run-dir "$scale_run/train_v1" --device cuda:0 --train-limit 900 --val-limit 100 --batch-size 8 \
      --stage1-steps 10000 --stage2-steps 4000 --eval-every 500 \
      --stage1-lr 0.0003 --stage2-lr 0.0003 --stage2-policy budget \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 --seed 20260917 ;;
 cad)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/evaluate_cad.py --cache "$scale_run/cache1000/cache.pt" \
      --run-dir "$scale_run/train_v1" --output-dir "$scale_run/cad_v1" \
      --train-limit 900 --val-limit 100 --splits train val --max-per-split 900 --workers 4 ;;
 *) echo 'Usage: bash scripts/experiments/run_scale1000.sh tests|gt-preflight|prepare|cache-dry|dry|cache|train|cad' >&2; exit 2 ;;
esac
