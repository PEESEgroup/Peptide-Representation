#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_ROOT="${CODE_ROOT:-$(pwd)}"
TRAIN43_PACKAGE="${TRAIN43_PACKAGE:-${CODE_ROOT}/train43_train32_aux_downstream_package}"
CHECKPOINT_ENV="${CHECKPOINT_ENV:-${TRAIN43_PACKAGE}/configs/checkpoints.env}"
PY="${PY:-python3.8}"

if [[ ! -f "${CHECKPOINT_ENV}" ]]; then
  echo "[ERROR] checkpoint env not found: ${CHECKPOINT_ENV}" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "${CHECKPOINT_ENV}"

VARIANT="${VARIANT:?Set VARIANT}"
SURFACE="${SURFACE:?Set SURFACE}"
SEED="${SEED:-42}"
OUT_ROOT="${OUT_ROOT:-${CODE_ROOT}/seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream}"
EPOCHS="${EPOCHS:-60}"
MAX_EPOCHS_PER_RUN="${MAX_EPOCHS_PER_RUN:-10}"
MAX_CYCLES="${MAX_CYCLES:-16}"
FREEZE_EPOCHS="${FREEZE_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1024}"
TRAIN_SAMPLES_PER_EPOCH_LOSO="${TRAIN_SAMPLES_PER_EPOCH_LOSO:-700000}"
NUM_WORKERS="${NUM_WORKERS:-0}"
LOG_EVERY="${LOG_EVERY:-300}"
NO_AMP="${NO_AMP:-0}"
PIN_MEMORY="${PIN_MEMORY:-0}"
DESCRIPTOR_NOISE_STD="${DESCRIPTOR_NOISE_STD:-0.02}"
AUX_DELTA_BOUND="${AUX_DELTA_BOUND:-0.30}"

export PYTHONPATH="${CODE_ROOT}:${TRAIN43_PACKAGE}/src:${PYTHONPATH:-}"
export TRAIN43_CODE_ROOT="${CODE_ROOT}"

MAIN="${TRAIN43_PACKAGE}/src/train43_train32_aux_downstream.py"
FINAL="${OUT_ROOT}/${VARIANT}/seed_${SEED}/LOSO_${SURFACE}/heldout_test_metrics_calibrated.csv"
RUN_DIR="$(dirname "${FINAL}")"
LOG_DIR="${OUT_ROOT}/logs_loso"
LOG="${LOG_DIR}/${VARIANT}_seed${SEED}_LOSO_${SURFACE}.out"
LOCK="${RUN_DIR}.lock"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "[SKIP] lock exists; another process may be running: ${LOCK}" | tee -a "${LOG}"
  exit 0
fi
cleanup() { rmdir "${LOCK}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

if [[ -s "${FINAL}" ]]; then
  echo "[SKIP] complete: ${FINAL}" | tee -a "${LOG}"
  exit 0
fi

extra=()
[[ "${NO_AMP}" == "1" ]] && extra+=(--no_amp)
[[ "${PIN_MEMORY}" == "1" ]] && extra+=(--pin_memory)

cycle=0
while [[ ! -s "${FINAL}" ]]; do
  cycle=$((cycle + 1))
  if (( cycle > MAX_CYCLES )); then
    echo "[ERROR] exceeded MAX_CYCLES=${MAX_CYCLES}" | tee -a "${LOG}"
    exit 3
  fi

  echo "==================================================================" | tee -a "${LOG}"
  echo "[Train43 strict LOSO] variant=${VARIANT} seed=${SEED} surface=${SURFACE} cycle=${cycle}" | tee -a "${LOG}"
  echo "[Train43 strict LOSO] epochs=${EPOCHS} chunk=${MAX_EPOCHS_PER_RUN} batch=${BATCH_SIZE}" | tee -a "${LOG}"
  echo "==================================================================" | tee -a "${LOG}"

  "${PY}" "${MAIN}" \
    --mode loso \
    --heldout_surface "${SURFACE}" \
    --variant "${VARIANT}" \
    --seed "${SEED}" \
    --out_root "${OUT_ROOT}" \
    --train32_root "${TRAIN32_ROOT}" \
    --legacy_v1_checkpoint "${LEGACY_V1_CHECKPOINT}" \
    --full_v2_checkpoint "${FULL_V2_CHECKPOINT}" \
    --tier_ab_v2_checkpoint "${TIER_AB_V2_CHECKPOINT}" \
    --surface_atlas_v2 "${SURFACE_ATLAS_V2}" \
    --epochs "${EPOCHS}" \
    --max_epochs_per_run "${MAX_EPOCHS_PER_RUN}" \
    --freeze_epochs "${FREEZE_EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --train_samples_per_epoch_loso "${TRAIN_SAMPLES_PER_EPOCH_LOSO}" \
    --num_workers "${NUM_WORKERS}" \
    --log_every "${LOG_EVERY}" \
    --descriptor_noise_std "${DESCRIPTOR_NOISE_STD}" \
    --aux_delta_bound "${AUX_DELTA_BOUND}" \
    "${extra[@]}" \
    2>&1 | tee -a "${LOG}"

done

echo "[DONE] ${VARIANT} seed=${SEED} LOSO=${SURFACE}" | tee -a "${LOG}"
