#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3.8}"
SEEDS="${SEEDS:-11 22 33 44 55}"
BASE_RUN_DIR="${BASE_RUN_DIR:-${ROOT}/runs/multiseed_v2}"
DEVICE="${DEVICE:-cuda}"
DATA_DIR="${DATA_DIR:-${ROOT}/data}"
CACHE_DIR="${CACHE_DIR:-${ROOT}/cache}"
EMB_CACHE="${EMB_CACHE:-${CACHE_DIR}/esm2_t12_surface_adapter_v2.pt}"
mkdir -p "${BASE_RUN_DIR}" "${ROOT}/logs"
for SEED in ${SEEDS}; do
  RUN_DIR="${BASE_RUN_DIR}/seed_${SEED}"
  echo "========== auxiliary v2 seed ${SEED} =========="
  DATA_DIR="${DATA_DIR}" RUN_DIR="${RUN_DIR}" DEVICE="${DEVICE}" PY="${PY}" \
  CACHE_DIR="${CACHE_DIR}" EMB_CACHE="${EMB_CACHE}" SEED="${SEED}" \
  bash "${ROOT}/scripts/run_aux_adapter_v2.sh" 2>&1 | tee "${BASE_RUN_DIR}/seed_${SEED}.log"
done
"${PY}" "${ROOT}/src/select_multiseed_v2.py" \
  --runs_dir "${BASE_RUN_DIR}" --out_dir "${BASE_RUN_DIR}/selected" --top_k 3
