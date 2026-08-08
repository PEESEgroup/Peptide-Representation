#!/usr/bin/env bash
set -euo pipefail

PY="${PY:-python3.8}"
SEED_CSV="${SEED_CSV:-./train42_cargo_flow_package/sample_data/sample_seed_peptides.csv}"
TARGET_SURFACE="${TARGET_SURFACE:-PET}"
SURFACES="${SURFACES:-PE,PP,PET,PVC,NYLON,PMMA}"
OUT_ROOT="${OUT_ROOT:-./seq2surface_runs_transf_6suf_real5d_train42_cargo_flow_${TARGET_SURFACE}}"
SCORER_CMD="${SCORER_CMD:-}"
COMMON_SCORER_CMD="${COMMON_SCORER_CMD:-${SCORER_CMD:-}}"
CALIBRATION_JSON="${CALIBRATION_JSON:-}"
REFERENCE_LIBRARY_CSV="${REFERENCE_LIBRARY_CSV:-}"

ROUNDS="${ROUNDS:-30}"
SAMPLES_PER_ROUND="${SAMPLES_PER_ROUND:-128}"
PLM_EDITS_PER_ROUND="${PLM_EDITS_PER_ROUND:-128}"
UPDATES_PER_ROUND="${UPDATES_PER_ROUND:-50}"
FINAL_SAMPLES="${FINAL_SAMPLES:-3000}"
TOP_N="${TOP_N:-250}"
SUMMARY_TOP_N="${SUMMARY_TOP_N:-100}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda}"

METHODS="${METHODS:-random_control heuristic_hac train32_target_only response_profile calibrated_response_profile cargo_flow}"

mkdir -p "${OUT_ROOT}" logs

echo "[Train42] OUT_ROOT=${OUT_ROOT}"
echo "[Train42] TARGET_SURFACE=${TARGET_SURFACE}"
echo "[Train42] METHODS=${METHODS}"
echo "[Train42] CALIBRATION_JSON=${CALIBRATION_JSON}"

run_one() {
  local method="$1"
  local out_dir="${OUT_ROOT}/${method}"
  mkdir -p "${out_dir}"
  echo "=============================================================="
  echo "[Train42] method=${method} out=${out_dir}"
  echo "=============================================================="

  local extra_calib=()
  if [ -n "${CALIBRATION_JSON}" ] && [ -f "${CALIBRATION_JSON}" ]; then
    extra_calib=(--calibration_json "${CALIBRATION_JSON}")
  fi

  local extra_ref=()
  if [ -n "${REFERENCE_LIBRARY_CSV}" ] && [ -f "${REFERENCE_LIBRARY_CSV}" ]; then
    extra_ref=(--reference_library_csv "${REFERENCE_LIBRARY_CSV}")
  fi

  "${PY}" train42_scripts/train42_cargo_flow_generator.py \
    --method "${method}" \
    --seed_csv "${SEED_CSV}" \
    --out_dir "${out_dir}" \
    --target_surface "${TARGET_SURFACE}" \
    --surfaces "${SURFACES}" \
    --scorer_cmd "${SCORER_CMD}" \
    --common_scorer_cmd "${COMMON_SCORER_CMD}" \
    --rounds "${ROUNDS}" \
    --samples_per_round "${SAMPLES_PER_ROUND}" \
    --plm_edits_per_round "${PLM_EDITS_PER_ROUND}" \
    --updates_per_round "${UPDATES_PER_ROUND}" \
    --final_samples "${FINAL_SAMPLES}" \
    --top_n "${TOP_N}" \
    --summary_top_n "${SUMMARY_TOP_N}" \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    "${extra_calib[@]}" \
    "${extra_ref[@]}"
}

for method in ${METHODS}; do
  run_one "${method}"
done

"${PY}" train42_scripts/train42_summarize_runs.py \
  --root "${OUT_ROOT}" \
  --out "${OUT_ROOT}/train42_cargo_flow_ablation_summary.csv"

"${PY}" train42_scripts/plot_train42_cargo_flow_nature.py \
  --summary_csv "${OUT_ROOT}/train42_cargo_flow_ablation_summary.csv" \
  --out_dir "${OUT_ROOT}/figures"

echo "[Train42] complete: ${OUT_ROOT}"
