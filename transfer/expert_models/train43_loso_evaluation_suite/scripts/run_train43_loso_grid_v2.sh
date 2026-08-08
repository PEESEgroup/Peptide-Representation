#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_ROOT="${CODE_ROOT:-$(pwd)}"
TRAIN43_PACKAGE="${TRAIN43_PACKAGE:-${CODE_ROOT}/train43_train32_aux_downstream_package}"
CHECKPOINT_ENV="${CHECKPOINT_ENV:-${TRAIN43_PACKAGE}/configs/checkpoints.env}"
OUT_ROOT="${OUT_ROOT:-${CODE_ROOT}/seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream}"
PROTOCOL="${PROTOCOL:-core_unseen}"
STOP_ON_ERROR="${STOP_ON_ERROR:-1}"

case "${PROTOCOL}" in
  core_unseen)
    DEFAULT_VARIANTS="train32_baseline train32_full_v2 train32_tier_ab_v2 train32_random_capacity"
    DEFAULT_SURFACES="PE PET PVC PMMA"
    DEFAULT_SEEDS="42"
    ;;
  all6_one_seed)
    DEFAULT_VARIANTS="train32_baseline train32_full_v2 train32_tier_ab_v2 train32_random_capacity"
    DEFAULT_SURFACES="PE PP PET PVC NYLON PMMA"
    DEFAULT_SEEDS="42"
    ;;
  external_transfer)
    DEFAULT_VARIANTS="train32_baseline train32_full_v2 train32_tier_ab_v2 train32_random_capacity"
    DEFAULT_SURFACES="PP NYLON"
    DEFAULT_SEEDS="42"
    ;;
  full_multiseed)
    DEFAULT_VARIANTS="train32_baseline train32_legacy_v1 train32_full_v2 train32_tier_ab_v2 train32_random_capacity"
    DEFAULT_SURFACES="PE PP PET PVC NYLON PMMA"
    DEFAULT_SEEDS="42 43 44"
    ;;
  custom)
    DEFAULT_VARIANTS=""
    DEFAULT_SURFACES=""
    DEFAULT_SEEDS=""
    ;;
  *)
    echo "[ERROR] unknown PROTOCOL=${PROTOCOL}" >&2
    exit 2
    ;;
esac

VARIANTS="${VARIANTS:-${DEFAULT_VARIANTS}}"
SURFACES="${SURFACES:-${DEFAULT_SURFACES}}"
SEEDS="${SEEDS:-${DEFAULT_SEEDS}}"

if [[ -z "${VARIANTS}" || -z "${SURFACES}" || -z "${SEEDS}" ]]; then
  echo "[ERROR] VARIANTS/SURFACES/SEEDS must be non-empty." >&2
  exit 2
fi

mkdir -p "${OUT_ROOT}/logs_loso"
MANIFEST="${OUT_ROOT}/train43_loso_requested_grid.tsv"
printf "protocol\tvariant\tseed\theldout_surface\n" > "${MANIFEST}"
for seed in ${SEEDS}; do
  for variant in ${VARIANTS}; do
    for surface in ${SURFACES}; do
      printf "%s\t%s\t%s\t%s\n" "${PROTOCOL}" "${variant}" "${seed}" "${surface}" >> "${MANIFEST}"
    done
  done
done

if [[ "${PROTOCOL}" == "all6_one_seed" || "${PROTOCOL}" == "full_multiseed" || "${PROTOCOL}" == "external_transfer" ]]; then
  cat <<'EOF'
[NOTE] PP and NYLON have positive exposure in auxiliary v2 pretraining.
       Report these folds as external-pretraining transfer unless surface-heldout
       auxiliary checkpoints are used. PE/PET/PVC/PMMA form the clean material-unseen subset.
EOF
fi

echo "[Train43 LOSO grid] protocol=${PROTOCOL}"
echo "[Train43 LOSO grid] variants=${VARIANTS}"
echo "[Train43 LOSO grid] surfaces=${SURFACES}"
echo "[Train43 LOSO grid] seeds=${SEEDS}"
echo "[Train43 LOSO grid] manifest=${MANIFEST}"

for seed in ${SEEDS}; do
  for variant in ${VARIANTS}; do
    for surface in ${SURFACES}; do
      echo "[GRID] ${variant} seed=${seed} LOSO=${surface}"
      if ! CODE_ROOT="${CODE_ROOT}" \
           TRAIN43_PACKAGE="${TRAIN43_PACKAGE}" \
           CHECKPOINT_ENV="${CHECKPOINT_ENV}" \
           OUT_ROOT="${OUT_ROOT}" \
           VARIANT="${variant}" \
           SURFACE="${surface}" \
           SEED="${seed}" \
           EPOCHS="${EPOCHS:-60}" \
           MAX_EPOCHS_PER_RUN="${MAX_EPOCHS_PER_RUN:-10}" \
           MAX_CYCLES="${MAX_CYCLES:-16}" \
           FREEZE_EPOCHS="${FREEZE_EPOCHS:-5}" \
           BATCH_SIZE="${BATCH_SIZE:-128}" \
           EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1024}" \
           TRAIN_SAMPLES_PER_EPOCH_LOSO="${TRAIN_SAMPLES_PER_EPOCH_LOSO:-700000}" \
           NUM_WORKERS="${NUM_WORKERS:-0}" \
           PIN_MEMORY="${PIN_MEMORY:-0}" \
           NO_AMP="${NO_AMP:-0}" \
           bash "${SCRIPT_DIR}/run_train43_loso_single.sh"; then
        echo "[ERROR] failed: ${variant} seed=${seed} LOSO=${surface}"
        if [[ "${STOP_ON_ERROR}" == "1" ]]; then
          exit 4
        fi
      fi
    done
  done
done

OUT_ROOT="${OUT_ROOT}" bash "${SCRIPT_DIR}/run_train43_loso_analysis.sh"
echo "[Train43 LOSO grid] complete."
