#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-${ROOT}/data}"
RUN_DIR="${RUN_DIR:-${ROOT}/runs/v2_$(date +%Y%m%d_%H%M%S)}"
PY="${PY:-python3.8}"
MODEL_NAME="${MODEL_NAME:-facebook/esm2_t12_35M_UR50D}"
DEVICE="${DEVICE:-cuda}"
CACHE_DIR="${CACHE_DIR:-${ROOT}/cache}"
EMB_CACHE="${EMB_CACHE:-${CACHE_DIR}/esm2_t12_surface_adapter_v2.pt}"
EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-8e-4}"
SEED="${SEED:-42}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
mkdir -p "${RUN_DIR}" "${CACHE_DIR}" "${ROOT}/logs"
echo "[aux-v2] ROOT=${ROOT}"
echo "[aux-v2] DATA_DIR=${DATA_DIR}"
echo "[aux-v2] RUN_DIR=${RUN_DIR}"
echo "[aux-v2] DEVICE=${DEVICE}"
if [[ ! -f "${EMB_CACHE}" ]]; then
  FLAGS=()
  [[ "${LOCAL_FILES_ONLY}" == "1" ]] && FLAGS+=(--local_files_only)
  "${PY}" -u "${ROOT}/src/build_esm2_cache_v2.py" \
    --data_dir "${DATA_DIR}" --out "${EMB_CACHE}" --model_name "${MODEL_NAME}" \
    --batch_size 32 --device "${DEVICE}" --fp16_save "${FLAGS[@]}"
else
  echo "[aux-v2] reuse cache ${EMB_CACHE}"
fi
"${PY}" -u "${ROOT}/src/train_aux_adapter_v2.py" \
  --data_dir "${DATA_DIR}" --out_dir "${RUN_DIR}" --embedding_cache "${EMB_CACHE}" \
  --device "${DEVICE}" --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}" \
  --lr "${LR}" --seed "${SEED}"
"${PY}" -u "${ROOT}/src/export_aux_adapter_v2.py" \
  --checkpoint "${RUN_DIR}/best_model.pt" \
  --out "${RUN_DIR}/surface_family_motif_adapter_v2_for_downstream.pt"
echo "[aux-v2] complete: ${RUN_DIR}"
