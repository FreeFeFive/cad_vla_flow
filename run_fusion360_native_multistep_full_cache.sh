#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
LEGACY=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911
SOURCE_RUN=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_native_multistep_20261005_v1
RUN=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_native_multistep_all_20261006_v1
SELECTION="${RUN}/training_selection_tensorized_v2"
TENSORS="${RUN}/training_tensorization_tensorized_v2"
TEMPLATE="${SOURCE_RUN}/smoke_cache/cache.pt"
OUTPUT=${CAD_VLA_FLOW_FUSION_CACHE_OUTPUT:-${RUN}/cache_sharded_full_v1}
PHYSICAL_GPU=${CAD_VLA_FLOW_PHYSICAL_GPU:-0}

test "$(jq -r '.status' "${RUN}/FINAL_STATUS.json")" = TENSORIZATION_PASS
test -s "${SELECTION}/selection.json"
test -s "${TENSORS}/tensorization_report.json"
test -s "${TEMPLATE}"
test ! -e "${OUTPUT}"

cd "${ROOT}"
PYTHONPATH="${ROOT}:${LEGACY}/src:/home/amax/LFM/src:/home/amax/LFM:/data1/models-sht/models/repos/sonata" \
CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}" \
  /home/amax/anaconda3/envs/lfm/bin/python \
  tools/cache_fusion360_native_multistep_sharded.py \
  --tensorization-dir "${TENSORS}" \
  --selection-dir "${SELECTION}" \
  --template-cache "${TEMPLATE}" \
  --reuse-cache "${TEMPLATE}" \
  --output-dir "${OUTPUT}" \
  --physical-gpu "${PHYSICAL_GPU}" \
  --shard-size 64 \
  --train-limit 0 \
  --val-limit 0 \
  --preflight-rows 8

test "$(jq -r '.status' "${OUTPUT}/cache_report.json")" = COMPLETE
test "$(jq -r '.native_next_preserved' "${OUTPUT}/cache_report.json")" = true
echo "FUSION360_NATIVE_MULTISTEP_CACHE_COMPLETE=${OUTPUT}/cache_index.json"
