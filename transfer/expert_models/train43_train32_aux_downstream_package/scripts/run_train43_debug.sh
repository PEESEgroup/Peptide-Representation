#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_ROOT="${CODE_ROOT:-$(pwd)}"
PY="${PY:-python3.8}"
CHECKPOINT_ENV="${CHECKPOINT_ENV:-${PKG_DIR}/configs/checkpoints.env}"
[[ -f "${CHECKPOINT_ENV}" ]] && source "${CHECKPOINT_ENV}"
export PYTHONPATH="${CODE_ROOT}:${PKG_DIR}/src:${PYTHONPATH:-}"
export TRAIN43_CODE_ROOT="${CODE_ROOT}"
VARIANT="${VARIANT:-train32_full_v2}"
"${PY}" "${PKG_DIR}/src/train43_train32_aux_downstream.py" \
  --mode standard --variant "${VARIANT}" --seed 42 \
  --out_root "${CODE_ROOT}/debug_train43_aux_downstream" \
  --train32_root "${TRAIN32_ROOT}" \
  --legacy_v1_checkpoint "${LEGACY_V1_CHECKPOINT:-}" \
  --full_v2_checkpoint "${FULL_V2_CHECKPOINT:-}" \
  --tier_ab_v2_checkpoint "${TIER_AB_V2_CHECKPOINT:-}" \
  --surface_atlas_v2 "${SURFACE_ATLAS_V2:-${PKG_DIR}/data/surface_atlas_v2.csv}" \
  --epochs 1 --max_epochs_per_run 1 --freeze_epochs 0 \
  --batch_size 64 --eval_batch_size 512 --train_samples_per_epoch 4096 \
  --max_train_batches 3 --log_every 1 --force
