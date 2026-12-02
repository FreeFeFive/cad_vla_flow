#!/usr/bin/env bash
set -euo pipefail

scale_project=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
scale_run=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_real10000_language_fixed_single_step_20260924_v1
scale_python=/home/amax/anaconda3/envs/lfm/bin/python
physical_gpu=0

export PYTHONPATH="$scale_project:/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1
cd "$scale_project"

case "${1:-}" in
  tests)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" -m pytest -q -p no:cacheprovider ;;
  select)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/prepare_scale10000.py select \
      --output-dir "$scale_run/selection" --train-count 10000 --val-count 127 \
      --max-transitions-per-design 3 ;;
  prepare-dry)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/prepare_scale10000.py prepare \
      --input-dir "$scale_run/selection" --output-dir "$scale_run/prepared_dry" \
      --prepare-per-split 2 ;;
  cache-dry)
    export CUDA_VISIBLE_DEVICES="$physical_gpu"
    exec "$scale_python" tools/prepare_scale10000.py cache \
      --input-dir "$scale_run/prepared_dry" --output-dir "$scale_run/cache_dry" \
      --physical-gpu "$physical_gpu" ;;
  language-dry)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/build_language_fixed_scale.py \
      --source-cache "$scale_run/cache_dry/cache.pt" --output-dir "$scale_run/language_dry" ;;
  dry)
    export CUDA_VISIBLE_DEVICES="$physical_gpu"
    exec "$scale_python" tools/run_measured_train.py \
      --cache "$scale_run/language_dry/cache.pt" --run-dir "$scale_run/dry_v1" \
      --device cuda:0 --train-limit 2 --val-limit 2 --batch-size 2 \
      --stage1-steps 2 --stage2-steps 2 --eval-every 1 --force-stage2 \
      --stage1-lr 0.0006 --stage2-lr 0.0006 \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 ;;
  prepare)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/prepare_scale10000.py prepare \
      --input-dir "$scale_run/selection" --output-dir "$scale_run/prepared" ;;
  cache)
    export CUDA_VISIBLE_DEVICES="$physical_gpu"
    exec "$scale_python" tools/prepare_scale10000.py cache \
      --input-dir "$scale_run/prepared" --output-dir "$scale_run/cache" \
      --physical-gpu "$physical_gpu" ;;
  language)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/build_language_fixed_scale.py \
      --source-cache "$scale_run/cache/cache.pt" --output-dir "$scale_run/language" ;;
  train)
    export CUDA_VISIBLE_DEVICES="$physical_gpu"
    exec "$scale_python" tools/run_measured_train.py \
      --cache "$scale_run/language/cache.pt" --run-dir "$scale_run/train_v1" \
      --device cuda:0 --train-limit 10000 --val-limit 127 --batch-size 16 \
      --stage1-steps 20000 --stage2-steps 8000 --eval-every 2000 \
      --stage1-lr 0.0006 --stage2-lr 0.0006 --stage2-policy budget \
      --profile-tolerance-mm 0.5 --distance-tolerance-mm 0.5 \
      --seed 20260924 --tensorboard ;;
  cad-val)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/evaluate_cad.py \
      --cache "$scale_run/language/cache.pt" --run-dir "$scale_run/train_v1" \
      --output-dir "$scale_run/cad_val127_v1" --train-limit 10000 --val-limit 127 \
      --splits val --max-per-split 127 --workers 4 ;;
  cad-train1000)
    export CUDA_VISIBLE_DEVICES=''
    exec "$scale_python" tools/evaluate_cad.py \
      --cache "$scale_run/language/cache.pt" --run-dir "$scale_run/train_v1" \
      --output-dir "$scale_run/cad_train1000_v1" --train-limit 10000 --val-limit 127 \
      --splits train --max-per-split 1000 --workers 4 ;;
  pipeline)
    mkdir -p "$scale_run/logs"
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" prepare \
      >"$scale_run/logs/prepare.log" 2>&1
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" cache \
      >"$scale_run/logs/cache.log" 2>&1
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" language \
      >"$scale_run/logs/language.log" 2>&1
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" train \
      >"$scale_run/logs/train.log" 2>&1 ;;
  auto)
    mkdir -p "$scale_run/logs"
    waited=0
    while [[ ! -f "$scale_run/selection/selection.json" ]]; do
      if (( waited >= 21600 )); then
        echo 'Timed out waiting six hours for selection validation' >&2
        exit 1
      fi
      sleep 30
      waited=$((waited + 30))
    done
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" prepare-dry \
      >"$scale_run/logs/prepare_dry.log" 2>&1
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" cache-dry \
      >"$scale_run/logs/cache_dry.log" 2>&1
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" language-dry \
      >"$scale_run/logs/language_dry.log" 2>&1
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" dry \
      >"$scale_run/logs/dry.log" 2>&1
    bash "$scale_project/scripts/experiments/run_scale10000_language_fixed.sh" pipeline ;;
  *)
    echo 'Usage: bash scripts/experiments/run_scale10000_language_fixed.sh tests|select|prepare-dry|cache-dry|language-dry|dry|prepare|cache|language|train|cad-val|cad-train1000|pipeline|auto' >&2
    exit 2 ;;
esac
