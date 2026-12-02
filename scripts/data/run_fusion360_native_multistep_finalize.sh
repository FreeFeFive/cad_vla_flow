#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
LEGACY=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911
SOURCE_RUN=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_native_multistep_20261005_v1
RUN=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_native_multistep_all_20261006_v1
SOURCE_SELECTION="${RUN}/training_selection_all_admitted_v1"
POINTER="${RUN}/training_pointer_brep_all/pointercad_brep_index.json"
AUDIT="${RUN}/training_tensor_admission_v1"
FINAL_SELECTION="${RUN}/training_selection_tensorized_v2"
TENSORS="${RUN}/training_tensorization_tensorized_v2"
VAL="${SOURCE_RUN}/smoke_prepared/val.prepared.jsonl"
CONFIG=/data1/LFM_data/cad_vla_flow_runs/cad_flow_dense1088_r21_hotfix1_20260910_163340_794596/config_resolved.json

test -s "${SOURCE_SELECTION}/train.prepared.jsonl"
test -s "${SOURCE_SELECTION}/trajectories.jsonl"
test -s "${POINTER}"
test -s "${VAL}"
test -s "${CONFIG}"

cd "${ROOT}"
if ! test -s "${AUDIT}/report.json"; then
  test ! -e "${AUDIT}"
  PYTHONPATH="${LEGACY}/src:/home/amax/LFM" \
    /home/amax/anaconda3/envs/lfm/bin/python \
    tools/audit_fusion360_native_multistep_tensorization.py \
    --train-manifest "${SOURCE_SELECTION}/train.prepared.jsonl" \
    --pointer-index "${POINTER}" \
    --template-config "${CONFIG}" \
    --legacy-source "${LEGACY}" \
    --output-dir "${AUDIT}"
fi

test -s "${AUDIT}/admitted.prepared.jsonl"
test "$((
  $(jq -r '.admitted_rows' "${AUDIT}/report.json") +
  $(jq -r '.quarantined_rows' "${AUDIT}/report.json")
))" -eq "$(jq -r '.input_rows' "${AUDIT}/report.json")"

if ! test -s "${FINAL_SELECTION}/selection.json"; then
  test ! -e "${FINAL_SELECTION}"
  /home/amax/anaconda3/envs/lfm/bin/python \
    tools/prepare_fusion360_native_multistep.py \
    --output-dir "${FINAL_SELECTION}" \
    --admitted-manifest "${AUDIT}/admitted.prepared.jsonl" \
    --emit-admitted-rows \
    --minimum-steps 2 \
    --train-transitions 0 \
    --val-transitions 0
fi

test -s "${FINAL_SELECTION}/train.prepared.jsonl"
if ! test -s "${TENSORS}/tensorization_report.json"; then
  test ! -e "${TENSORS}"
  PYTHONPATH="${LEGACY}/src:/home/amax/LFM" \
    /home/amax/anaconda3/envs/lfm/bin/python \
    tools/validate_fusion360_native_multistep.py \
    --selection-dir "${FINAL_SELECTION}" \
    --train-manifest "${FINAL_SELECTION}/train.prepared.jsonl" \
    --val-manifest "${VAL}" \
    --pointer-index "${POINTER}" \
    --template-config "${CONFIG}" \
    --legacy-source "${LEGACY}" \
    --output-dir "${TENSORS}" \
    --allow-scaled
fi

test "$(jq -r '.status' "${TENSORS}/tensorization_report.json")" = PASS
test "$(jq -r '.native_next_preserved' "${TENSORS}/tensorization_report.json")" = true

jq -n \
  --arg schema cad_autonomous.fusion360_native_multistep_finalized.v1 \
  --arg status TENSORIZATION_PASS \
  --arg admission_report "${AUDIT}/report.json" \
  --arg selection "${FINAL_SELECTION}/selection.json" \
  --arg tensorization_report "${TENSORS}/tensorization_report.json" \
  --argjson tensor_admitted_rows "$(jq -r '.admitted_rows' "${AUDIT}/report.json")" \
  --argjson tensor_quarantined_rows "$(jq -r '.quarantined_rows' "${AUDIT}/report.json")" \
  --argjson train_transitions "$(jq -r '.train_transition_count' "${FINAL_SELECTION}/selection.json")" \
  --argjson train_trajectories "$(jq -r '.train_trajectory_count' "${FINAL_SELECTION}/selection.json")" \
  '{
    schema: $schema,
    status: $status,
    tensor_admitted_rows: $tensor_admitted_rows,
    tensor_quarantined_rows: $tensor_quarantined_rows,
    train_transitions: $train_transitions,
    train_trajectories: $train_trajectories,
    native_next_preserved: true,
    surrogate_substitution_used: false,
    supervised_tensorization_ready: true,
    frozen_feature_cache_ready: false,
    strict_closed_loop_ready: false,
    admission_report: $admission_report,
    selection: $selection,
    tensorization_report: $tensorization_report
  }' > "${RUN}/FINAL_STATUS.json"

echo "FUSION360_NATIVE_MULTISTEP_FINALIZED=${RUN}/FINAL_STATUS.json"
