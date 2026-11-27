#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
LEGACY=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911
SOURCE_RUN=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_native_multistep_20261005_v1
RUN=${CAD_VLA_FLOW_FUSION_FULL_RUN:-/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_native_multistep_all_20261006_v1}

NATIVE_SELECTION="${SOURCE_RUN}/native_selection_full"
NATIVE_MANIFEST="${NATIVE_SELECTION}/train.native.jsonl"
PROFILE_DIR="${RUN}/profile_prepared_all"
PREPARED_MANIFEST="${PROFILE_DIR}/train.prepared.jsonl"
PREPARED_SUMMARY="${PROFILE_DIR}/train.prepared.summary.json"
SELECTION="${RUN}/training_selection_all_admitted_v1"
BREP="${RUN}/training_pointer_brep_all"
TENSORS="${RUN}/training_tensorization_all"
VAL="${SOURCE_RUN}/smoke_prepared/val.prepared.jsonl"
CONFIG=/data1/LFM_data/cad_vla_flow_runs/cad_flow_dense1088_r21_hotfix1_20260910_163340_794596/config_resolved.json
FUSION_ROOT=/data1/LFM_data/fusion_dataset/fusion_dataset/r1.0.1

test -s "${NATIVE_SELECTION}/selection.json"
test -s "${NATIVE_SELECTION}/trajectories.jsonl"
test -s "${NATIVE_MANIFEST}"
test -s "${VAL}"
test -s "${CONFIG}"
test "$(wc -l < "${NATIVE_MANIFEST}")" -eq 3932

mkdir -p "${RUN}" "${PROFILE_DIR}"

cd "${LEGACY}"
PYTHONPATH="${LEGACY}/src:/home/amax/LFM" \
  /home/amax/anaconda3/envs/lfm/bin/python \
  -m cad_vla_flow.build_profile_targets_resumable \
  --manifest "${NATIVE_MANIFEST}" \
  --fusion-root "${FUSION_ROOT}" \
  --output-manifest "${PREPARED_MANIFEST}" \
  --asset-dir "${PROFILE_DIR}/profile_targets/train" \
  --config "${CONFIG}" \
  --source-dataset fusion360_gallery \
  --source-split train \
  --resume

test -s "${PREPARED_SUMMARY}"
test "$(jq -r '.input_rows' "${PREPARED_SUMMARY}")" -eq 3932
test "$((
  $(jq -r '.prepared_rows' "${PREPARED_SUMMARY}") +
  $(jq -r '.quarantined_rows' "${PREPARED_SUMMARY}")
))" -eq 3932

cd "${ROOT}"
if ! test -s "${SELECTION}/selection.json"; then
  test ! -e "${SELECTION}"
  /home/amax/anaconda3/envs/lfm/bin/python \
    tools/prepare_fusion360_native_multistep.py \
    --output-dir "${SELECTION}" \
    --admitted-manifest "${PREPARED_MANIFEST}" \
    --emit-admitted-rows \
    --minimum-steps 2 \
    --train-transitions 0 \
    --val-transitions 0
fi

test -s "${SELECTION}/train.prepared.jsonl"
test "$(jq -r '.train_transition_count' "${SELECTION}/selection.json")" -gt 0
test "$(jq -r '.train_trajectory_count' "${SELECTION}/selection.json")" -gt 0

if ! test -s "${BREP}/pointercad_brep_index.json"; then
  test ! -e "${BREP}"
  env \
    CAD_VLA_FLOW_POINTERCAD_RUN=1 \
    CAD_VLA_FLOW_POINTERCAD_MANIFESTS="${SELECTION}/train.prepared.jsonl:${VAL}" \
    CAD_VLA_FLOW_POINTERCAD_ADMISSION="${SELECTION}/selection.json" \
    CAD_VLA_FLOW_POINTERCAD_OUTPUT_ROOT="${BREP}" \
    CAD_VLA_FLOW_POINTERCAD_OVERWRITE=0 \
    CAD_VLA_FLOW_POINTERCAD_LIMIT=0 \
    CAD_VLA_FLOW_POINTERCAD_MAX_ROWS_PER_MANIFEST=0 \
    /usr/bin/freecadcmd "${LEGACY}/tools/build_pointercad_brep_cache.py"
fi

if ! test -s "${TENSORS}/tensorization_report.json"; then
  test ! -e "${TENSORS}"
  PYTHONPATH="${LEGACY}/src:/home/amax/LFM" \
    /home/amax/anaconda3/envs/lfm/bin/python \
    tools/validate_fusion360_native_multistep.py \
    --selection-dir "${SELECTION}" \
    --train-manifest "${SELECTION}/train.prepared.jsonl" \
    --val-manifest "${VAL}" \
    --pointer-index "${BREP}/pointercad_brep_index.json" \
    --template-config "${CONFIG}" \
    --legacy-source "${LEGACY}" \
    --output-dir "${TENSORS}" \
    --allow-scaled
fi

test "$(jq -r '.status' "${TENSORS}/tensorization_report.json")" = PASS
test "$(jq -r '.native_next_preserved' "${TENSORS}/tensorization_report.json")" = true

jq -n \
  --arg schema cad_autonomous.fusion360_native_multistep_full_preprocess.v1 \
  --arg status PASS \
  --arg source_selection "${NATIVE_SELECTION}/selection.json" \
  --arg prepared_summary "${PREPARED_SUMMARY}" \
  --arg admitted_selection "${SELECTION}/selection.json" \
  --arg tensorization_report "${TENSORS}/tensorization_report.json" \
  --argjson candidate_transitions 3932 \
  --argjson prepared_rows "$(jq -r '.prepared_rows' "${PREPARED_SUMMARY}")" \
  --argjson quarantined_rows "$(jq -r '.quarantined_rows' "${PREPARED_SUMMARY}")" \
  --argjson admitted_transitions "$(jq -r '.train_transition_count' "${SELECTION}/selection.json")" \
  --argjson admitted_trajectories "$(jq -r '.train_trajectory_count' "${SELECTION}/selection.json")" \
  '{
    schema: $schema,
    status: $status,
    candidate_transitions: $candidate_transitions,
    prepared_rows: $prepared_rows,
    quarantined_rows: $quarantined_rows,
    admitted_transitions: $admitted_transitions,
    admitted_trajectories: $admitted_trajectories,
    native_next_preserved: true,
    surrogate_substitution_used: false,
    source_selection: $source_selection,
    prepared_summary: $prepared_summary,
    admitted_selection: $admitted_selection,
    tensorization_report: $tensorization_report
  }' > "${RUN}/FINAL_STATUS.json"

echo "FUSION360_NATIVE_MULTISTEP_FULL_PREPROCESS_COMPLETE=${RUN}"
