#!/usr/bin/env bash
set -euo pipefail
compare_project=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
compare_run=/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real128_20260919_v1
compare_bs16_run=/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real128_bs16_lr0p0006_20260919_v1
compare_python=/home/amax/anaconda3/envs/lfm/bin/python
export PYTHONPATH="$compare_project:/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1
cd "$compare_project"
case "${1:-}" in
  prepare)
    export CUDA_VISIBLE_DEVICES=''
    exec "$compare_python" tools/scale128_compare.py prepare ;;
  dry)
    export CUDA_VISIBLE_DEVICES=3
    exec "$compare_python" tools/run_measured_train.py --cache "$compare_run/cache_dry4/cache.pt" \
      --run-dir "$compare_run/dry_v1" --device cuda:0 --batch-size 2 \
      --stage1-steps 2 --stage2-steps 2 --eval-every 1 --force-stage2 \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 --seed 20260917 ;;
  train)
    export CUDA_VISIBLE_DEVICES=3
    exec "$compare_python" tools/run_measured_train.py --cache "$compare_run/cache128/cache.pt" \
      --run-dir "$compare_run/train_v1" --device cuda:0 --train-limit 112 --val-limit 16 --batch-size 8 \
      --stage1-steps 10000 --stage2-steps 4000 --eval-every 500 \
      --stage1-lr 0.0003 --stage2-lr 0.0003 --stage2-policy budget \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 --seed 20260917 ;;
  cad)
    export CUDA_VISIBLE_DEVICES=''
    exec "$compare_python" tools/evaluate_cad.py --cache "$compare_run/cache128/cache.pt" \
      --run-dir "$compare_run/train_v1" --output-dir "$compare_run/cad_v1" \
      --train-limit 112 --val-limit 16 --splits train val --max-per-split 112 --workers 4 ;;
  report)
    export CUDA_VISIBLE_DEVICES=''
    exec "$compare_python" tools/scale128_compare.py report ;;
  bs16-prepare)
    export CUDA_VISIBLE_DEVICES=''
    exec "$compare_python" tools/scale128_bs16.py prepare ;;
  bs16-dry)
    export CUDA_VISIBLE_DEVICES=3
    exec "$compare_python" tools/run_measured_train.py --cache "$compare_bs16_run/cache_dry18/cache.pt" \
      --run-dir "$compare_bs16_run/dry_v1" --device cuda:0 --train-limit 16 --val-limit 2 --batch-size 16 \
      --stage1-steps 2 --stage2-steps 2 --eval-every 1 --force-stage2 \
      --stage1-lr 0.0006 --stage2-lr 0.0006 --stage2-final-lr-ratio 0.01 \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 --seed 20260917 ;;
  bs16-train)
    export CUDA_VISIBLE_DEVICES=3
    exec "$compare_python" tools/run_measured_train.py --cache "$compare_run/cache128/cache.pt" \
      --run-dir "$compare_bs16_run/train_v1" --device cuda:0 --train-limit 112 --val-limit 16 --batch-size 16 \
      --stage1-steps 10000 --stage2-steps 4000 --eval-every 500 \
      --stage1-lr 0.0006 --stage2-lr 0.0006 --stage2-final-lr-ratio 0.01 --stage2-policy budget \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 --seed 20260917 ;;
  bs16-cad)
    export CUDA_VISIBLE_DEVICES=''
    exec "$compare_python" tools/evaluate_cad.py --cache "$compare_run/cache128/cache.pt" \
      --run-dir "$compare_bs16_run/train_v1" --output-dir "$compare_bs16_run/cad_v1" \
      --train-limit 112 --val-limit 16 --splits train val --max-per-split 112 --workers 4 ;;
  bs16-report)
    export CUDA_VISIBLE_DEVICES=''
    exec "$compare_python" tools/scale128_bs16.py report ;;
  *) echo 'Usage: bash scripts/experiments/run_scale128.sh prepare|dry|train|cad|report|bs16-prepare|bs16-dry|bs16-train|bs16-cad|bs16-report' >&2; exit 2 ;;
esac
