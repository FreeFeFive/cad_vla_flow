#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/amax/LFM/CAD-VLA-FLOW-AUTONOMOUS-20260916
LEGACY=/home/amax/LFM/CAD-VLA-FLOW-ONLINE-RL-R23-QCRIT-HOTFIX3-20260911
RUN=/data1/LFM_data/cad_vla_flow_runs/cad_autonomous_fusion360_native_multistep_20261005_v1
SELECTION="${RUN}/training_selection_553_v2"
BREP="${RUN}/training_pointer_brep_553"
TENSORS="${RUN}/training_tensorization_553"
VAL="${RUN}/smoke_prepared/val.prepared.jsonl"

test -s "${SELECTION}/train.prepared.jsonl"
test -s "${VAL}"
test ! -e "${BREP}"
test ! -e "${TENSORS}"

env \
  CAD_VLA_FLOW_POINTERCAD_RUN=1 \
  CAD_VLA_FLOW_POINTERCAD_MANIFESTS="${SELECTION}/train.prepared.jsonl:${VAL}" \
  CAD_VLA_FLOW_POINTERCAD_ADMISSION="${SELECTION}/selection.json" \
  CAD_VLA_FLOW_POINTERCAD_OUTPUT_ROOT="${BREP}" \
  CAD_VLA_FLOW_POINTERCAD_OVERWRITE=0 \
  CAD_VLA_FLOW_POINTERCAD_LIMIT=0 \
  CAD_VLA_FLOW_POINTERCAD_MAX_ROWS_PER_MANIFEST=0 \
  /usr/bin/freecadcmd "${LEGACY}/tools/build_pointercad_brep_cache.py"

cd "${ROOT}"
PYTHONPATH="${LEGACY}/src:/home/amax/LFM" \
  /home/amax/anaconda3/envs/lfm/bin/python \
  tools/validate_fusion360_native_multistep.py \
  --selection-dir "${SELECTION}" \
  --train-manifest "${SELECTION}/train.prepared.jsonl" \
  --val-manifest "${VAL}" \
  --pointer-index "${BREP}/pointercad_brep_index.json" \
  --template-config /data1/LFM_data/cad_vla_flow_runs/cad_flow_dense1088_r21_hotfix1_20260910_163340_794596/config_resolved.json \
  --legacy-source "${LEGACY}" \
  --output-dir "${TENSORS}" \
  --allow-scaled
