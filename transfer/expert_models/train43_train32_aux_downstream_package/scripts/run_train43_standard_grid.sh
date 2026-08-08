#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_ROOT="${CODE_ROOT:-$(pwd)}"
PY="${PY:-python3.8}"
CHECKPOINT_ENV="${CHECKPOINT_ENV:-${PKG_DIR}/configs/checkpoints.env}"
if [[ -f "${CHECKPOINT_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${CHECKPOINT_ENV}"
fi

TRAIN32_ROOT="${TRAIN32_ROOT:-${CODE_ROOT}/seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp}"
LEGACY_V1_CHECKPOINT="${LEGACY_V1_CHECKPOINT:-}"
FULL_V2_CHECKPOINT="${FULL_V2_CHECKPOINT:-}"
TIER_AB_V2_CHECKPOINT="${TIER_AB_V2_CHECKPOINT:-}"
SURFACE_ATLAS_V2="${SURFACE_ATLAS_V2:-${PKG_DIR}/data/surface_atlas_v2.csv}"

OUT_ROOT="${OUT_ROOT:-${CODE_ROOT}/seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream}"
FIG_DIR="${FIG_DIR:-${OUT_ROOT}/figures}"
VARIANTS="${VARIANTS:-train32_baseline train32_legacy_v1 train32_full_v2 train32_tier_ab_v2 train32_random_capacity}"
SEEDS="${SEEDS:-42}"
EPOCHS="${EPOCHS:-40}"
MAX_EPOCHS_PER_RUN="${MAX_EPOCHS_PER_RUN:-10}"
MAX_CYCLES="${MAX_CYCLES:-12}"
FREEZE_EPOCHS="${FREEZE_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1024}"
TRAIN_SAMPLES_PER_EPOCH="${TRAIN_SAMPLES_PER_EPOCH:-900000}"

export PYTHONPATH="${CODE_ROOT}:${PKG_DIR}/src:${PYTHONPATH:-}"
export TRAIN43_CODE_ROOT="${CODE_ROOT}"
mkdir -p "${OUT_ROOT}" "${OUT_ROOT}/logs" "${FIG_DIR}"

MAIN="${PKG_DIR}/src/train43_train32_aux_downstream.py"
SUMMARY="${PKG_DIR}/src/summarize_train43_downstream.py"
PLOT="${PKG_DIR}/src/plot_train43_downstream_nature.py"

run_one_until_complete() {
  local variant="$1" seed="$2"
  local final="${OUT_ROOT}/${variant}/seed_${seed}/standard/full_test_overall_metrics_calibrated.csv"
  local log="${OUT_ROOT}/logs/${variant}_seed${seed}_standard.out"
  local cycle=0
  while [[ ! -f "${final}" ]]; do
    cycle=$((cycle+1))
    if (( cycle > MAX_CYCLES )); then
      echo "[ERROR] exceeded MAX_CYCLES=${MAX_CYCLES} for ${variant} seed=${seed}" | tee -a "${log}"
      return 1
    fi
    echo "==================================================================" | tee -a "${log}"
    echo "[Train43 standard] variant=${variant} seed=${seed} cycle=${cycle}" | tee -a "${log}"
    echo "==================================================================" | tee -a "${log}"
    "${PY}" "${MAIN}" \
      --mode standard \
      --variant "${variant}" \
      --seed "${seed}" \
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
      --train_samples_per_epoch "${TRAIN_SAMPLES_PER_EPOCH}" \
      2>&1 | tee -a "${log}"
  done
  echo "[Train43 standard] complete: ${final}" | tee -a "${log}"
}

# Check adapter paths before spending GPU time. Baseline is not checked here.
"${PY}" "${PKG_DIR}/src/inspect_train43_checkpoints.py" \
  --legacy_v1_checkpoint "${LEGACY_V1_CHECKPOINT}" \
  --full_v2_checkpoint "${FULL_V2_CHECKPOINT}" \
  --tier_ab_v2_checkpoint "${TIER_AB_V2_CHECKPOINT}" \
  --surface_atlas_v2 "${SURFACE_ATLAS_V2}" \
  --out "${OUT_ROOT}/checkpoint_audit.json"

for seed in ${SEEDS}; do
  for variant in ${VARIANTS}; do
    run_one_until_complete "${variant}" "${seed}"
  done
done

"${PY}" "${SUMMARY}" --root "${OUT_ROOT}" --out_dir "${OUT_ROOT}/summary"
"${PY}" "${PLOT}" --summary_dir "${OUT_ROOT}/summary" --out_dir "${FIG_DIR}"
echo "[Train43 standard] all requested runs finished."
