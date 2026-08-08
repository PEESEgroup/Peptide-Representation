#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3.8}"
"${PY}" "${ROOT}/src/rebuild_positive_pairs_v2.py" \
  --base_positive_csv "${ROOT}/data/base_positive_pairs_v1.csv" \
  --fast_additions_csv "${ROOT}/data/fast_additions_verified.csv" \
  --out_csv "${ROOT}/data/positive_pairs_v2.csv"
"${PY}" "${ROOT}/src/build_aux_tasks_v2.py" \
  --positive_csv "${ROOT}/data/positive_pairs_v2.csv" \
  --surface_atlas_csv "${ROOT}/data/surface_atlas_v2.csv" \
  --out_dir "${ROOT}/data" --seed 42 \
  --same_family_negatives 2 --same_superfamily_negatives 1 --cross_superfamily_negatives 1
echo "[rebuild] data v2 complete"
