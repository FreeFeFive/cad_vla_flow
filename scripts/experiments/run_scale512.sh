#!/usr/bin/env bash
set -euo pipefail

# 512-row scale-up: preserve the v3 autonomous architecture and the latest
# 128-row optimizer settings while using a fresh output directory.
project=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
source_run=/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real1000_20260917_v1
run=/home/amax/LFM/cad_vla_flow_runs/cad_autonomous_real512_20260920_v1
cache="$run/cache512/cache.pt"
python=/home/amax/anaconda3/envs/lfm/bin/python

export PYTHONPATH="$project:/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1
cd "$project"

case "${1:-}" in
  tests)
    CUDA_VISIBLE_DEVICES='' exec "$python" -m pytest -q -p no:cacheprovider
    ;;
  dry)
    # CPU smoke is intentionally tiny and only validates the 512-path wiring.
    # It is not evidence for training quality.
    CUDA_VISIBLE_DEVICES='' exec "$python" tools/run_measured_train.py \
      --cache "$source_run/cache_dry4/cache.pt" --run-dir "$run/dry_cpu" \
      --device cpu --train-limit 2 --val-limit 2 --batch-size 2 \
      --stage1-steps 2 --stage2-steps 2 --eval-every 1 --force-stage2 \
      --stage1-lr 0.0006 --stage2-lr 0.0006 \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 --seed 20260920
    ;;
  train)
    # 512 total rows = 448 train + 64 val, preserving the prior 7:1 split.
    # Use physical GPU 0 for this run; the trainer still rejects CPU fallback.
    export CUDA_VISIBLE_DEVICES=0
    exec "$python" tools/run_measured_train.py \
      --cache "$cache" --run-dir "$run/train_v1" \
      --device cuda:0 --train-limit 448 --val-limit 64 --batch-size 16 \
      --stage1-steps 10000 --stage2-steps 4000 --eval-every 500 \
      --stage1-lr 0.0006 --stage2-lr 0.0006 --stage2-final-lr-ratio 0.01 \
      --stage2-policy budget --profile-tolerance-mm 0.5 \
      --distance-tolerance-mm 0.5 --tensorboard --seed 20260920
    ;;
  cad)
    CUDA_VISIBLE_DEVICES='' exec "$python" tools/evaluate_cad.py \
      --cache "$cache" --run-dir "$run/train_v1" \
      --output-dir "$run/cad_v1" --train-limit 448 --val-limit 64 \
      --splits train val --max-per-split 448 --workers 4
    ;;
  *)
    echo 'Usage: bash scripts/experiments/run_scale512.sh tests|dry|train|cad' >&2
    exit 2
    ;;
esac
