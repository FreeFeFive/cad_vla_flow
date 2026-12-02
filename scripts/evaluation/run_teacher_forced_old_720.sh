#!/usr/bin/env bash
set -euo pipefail
tf_old_project=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
tf_old_root=/home/amax/LFM/cad_vla_flow_runs/cad_external_four_closedloop_20261018_v1/official_pc_pipeline_v2/ours_old_teacher_forced_strict720_v1
tf_old_python=/home/amax/anaconda3/envs/lfm/bin/python
tf_old_checkpoint=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_stage3_dagger_i01_train_full2051_20261013_v2/final.pt
tf_old_sha=13d2cf73ed77648664c883ae4eb5dd51ba6a131a4e153b6fe70826f085c3c31f
if [[ $# -ne 1 ]]; then
    echo 'Usage: bash scripts/evaluation/run_teacher_forced_old_720.sh preflight|smoke|shard0|shard1|report'
    exit 2
fi
export PYTHONPATH="$tf_old_project:/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911/src:/home/amax/LFM/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export QT_QPA_PLATFORM=offscreen
cd "$tf_old_project"
tf_old_arguments=(--checkpoint "$tf_old_checkpoint" --allow-checkpoint-comparison --checkpoint-sha256 "$tf_old_sha")
case "$1" in
    preflight)
        export CUDA_VISIBLE_DEVICES=''
        exec "$tf_old_python" -u tools/evaluate_teacher_forced_strict.py \
            "${tf_old_arguments[@]}" --output-dir "$tf_old_root/preflight_v1" --preflight-only
        ;;
    smoke)
        export CUDA_VISIBLE_DEVICES=0
        exec flock -n /tmp/cad_vla_minimal_gpu0.lock "$tf_old_python" -u tools/evaluate_teacher_forced_strict.py \
            "${tf_old_arguments[@]}" --output-dir "$tf_old_root/smoke_v1" --limit-trajectories 2 \
            --workers 2 --device cuda:0 > "$tf_old_root/smoke_v1.log" 2>&1
        ;;
    shard0)
        export CUDA_VISIBLE_DEVICES=0
        exec flock -n /tmp/cad_vla_minimal_gpu0.lock "$tf_old_python" -u tools/evaluate_teacher_forced_strict.py \
            "${tf_old_arguments[@]}" --output-dir "$tf_old_root/shard_gpu0" --start 0 --end 360 \
            --workers 2 --device cuda:0 > "$tf_old_root/shard_gpu0.log" 2>&1
        ;;
    shard1)
        export CUDA_VISIBLE_DEVICES=1
        exec flock -n /tmp/cad_vla_minimal_gpu1.lock "$tf_old_python" -u tools/evaluate_teacher_forced_strict.py \
            "${tf_old_arguments[@]}" --output-dir "$tf_old_root/shard_gpu1" --start 360 --end 720 \
            --workers 2 --device cuda:0 > "$tf_old_root/shard_gpu1.log" 2>&1
        ;;
    report)
        export CUDA_VISIBLE_DEVICES=''
        exec "$tf_old_python" tools/report_teacher_forced_strict.py \
            --shard-dir "$tf_old_root/shard_gpu0" --shard-dir "$tf_old_root/shard_gpu1" \
            --output-dir "$tf_old_root"
        ;;
    *) echo 'Unknown phase'; exit 2 ;;
esac
