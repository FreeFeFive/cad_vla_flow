#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
LEGACY=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911
RUN=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_zero2cad_full_single_step_20261005_v3
SELECTION=${CAD_VLA_FLOW_ZERO2CAD_SELECTION:-${RUN}/selection_tensorized_v1}
REUSE=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_real10000_language_fixed_single_step_20260924_v1/cache/cache.pt
OUTPUT=${CAD_VLA_FLOW_ZERO2CAD_CACHE_OUTPUT:-${RUN}/cache_tensorized_full_v1}
PHYSICAL_GPU=${CAD_VLA_FLOW_PHYSICAL_GPU:-0}

test -s "${SELECTION}/selection.json"
EXPECTED_TRAIN=$(jq -r '.counts.train' "${SELECTION}/selection.json")
EXPECTED_VAL=$(jq -r '.counts.val' "${SELECTION}/selection.json")
test "${EXPECTED_TRAIN}" -gt 0
test "${EXPECTED_VAL}" -gt 0
test -s "${REUSE}"
test ! -e "${OUTPUT}"

cd "${ROOT}"
PYTHONPATH="${ROOT}:${LEGACY}/src:/home/amax/LFM/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata" \
CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}" \
  /home/amax/anaconda3/envs/lfm/bin/python \
  tools/prepare_zero2cad_full.py cache \
  --input-dir "${SELECTION}" \
  --output-dir "${OUTPUT}" \
  --reuse-cache "${REUSE}" \
  --shard-size 64 \
  --train-limit 0 \
  --val-limit 0 \
  --physical-gpu "${PHYSICAL_GPU}" \
  --fixed-language \
  --preflight-rows 8

test "$(jq -r '.status' "${OUTPUT}/cache_report.json")" = COMPLETE
test "$(jq -r '.split_counts.train.rows' "${OUTPUT}/cache_report.json")" -eq "${EXPECTED_TRAIN}"
test "$(jq -r '.split_counts.val.rows' "${OUTPUT}/cache_report.json")" -eq "${EXPECTED_VAL}"
echo "ZERO2CAD_FULL_SINGLE_STEP_CACHE_COMPLETE=${OUTPUT}/cache_index.json"
