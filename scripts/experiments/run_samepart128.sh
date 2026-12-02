#!/usr/bin/env bash
set -euo pipefail
project=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
python=/home/amax/anaconda3/envs/lfm/bin/python
run=/home/amax/LFM/cad_vla_flow_runs/cad_samepart128_smoke_20260920_v13
export PYTHONPATH="$project:/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1
cd "$project"
case "${1:-}" in
  prepare) CUDA_VISIBLE_DEVICES='' exec "$python" tools/prepare_samepart128.py ;;
  cache) CUDA_VISIBLE_DEVICES=3 exec "$python" tools/cache_samepart128.py ;;
  dry) CUDA_VISIBLE_DEVICES=3 exec "$python" tools/run_measured_train.py --cache "$run/cache/cache.pt" --run-dir "$run/dry_v2" --device cuda:0 --train-limit 96 --val-limit 16 --batch-size 16 --stage1-steps 2 --stage2-steps 2 --eval-every 1 --force-stage2 --stage1-lr 0.0003 --stage2-lr 0.0003 --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 --tensorboard --seed 20260920 ;;
  train) CUDA_VISIBLE_DEVICES=3 exec "$python" tools/run_measured_train.py --cache "$run/cache/cache.pt" --run-dir "$run/train" --device cuda:0 --train-limit 96 --val-limit 16 --batch-size 16 --stage1-steps 3000 --stage2-steps 1500 --eval-every 100 --stage1-lr 0.0003 --stage2-lr 0.0003 --stage2-policy budget --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 --tensorboard --seed 20260920 ;;
  cad) CUDA_VISIBLE_DEVICES='' exec "$python" tools/evaluate_cad.py --cache "$run/cache/cache.pt" --run-dir "$run/train" --output-dir "$run/cad" --train-limit 96 --val-limit 16 --splits train val --max-per-split 96 --workers 4 ;;
  *) echo 'Usage: bash scripts/experiments/run_samepart128.sh prepare|cache|dry|train|cad' >&2; exit 2 ;;
esac
