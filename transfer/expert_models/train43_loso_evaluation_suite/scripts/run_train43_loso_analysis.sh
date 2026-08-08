#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PY:-python3.8}"
OUT_ROOT="${OUT_ROOT:-$(pwd)/seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream}"
SUMMARY_DIR="${SUMMARY_DIR:-${OUT_ROOT}/summary_v2}"
FIG_DIR="${FIG_DIR:-${OUT_ROOT}/figures_loso_v2}"
mkdir -p "${SUMMARY_DIR}" "${FIG_DIR}"
"${PY}" "${SUITE_DIR}/src/summarize_train43_loso_v2.py" --root "${OUT_ROOT}" --out_dir "${SUMMARY_DIR}"
"${PY}" "${SUITE_DIR}/src/plot_train43_loso_nature_v2.py" --summary_dir "${SUMMARY_DIR}" --out_dir "${FIG_DIR}"
echo "[Train43 LOSO analysis] summary=${SUMMARY_DIR}"
echo "[Train43 LOSO analysis] figures=${FIG_DIR}"
