#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
: "${SEED_CSV:?Supply a seed library CSV with a Sequence column}"
: "${SCORER_CMD:?Supply a trusted scorer command for the input and output files}"
if [[ -n "${CALIBRATION_JSON:-}" ]]; then
  echo 'Source offsets are disabled for normalised generation scores.' >&2
  exit 2
fi
OUT_ROOT="${OUT_ROOT:-./train42_zero_offsets}"
if [[ -e "$OUT_ROOT" ]]; then
  echo "Choose a new OUT_ROOT to keep archives separate." >&2
  exit 2
fi
mkdir -p "$OUT_ROOT"
METHODS="${METHODS:-train32_target_only response_profile cargo_flow}"

for method in $METHODS; do
  "$PY" "$SCRIPT_DIR/train42_cargo_flow_generator.py" \
    --method "$method" --out_dir "$OUT_ROOT/$method" \
    --seed_csv "$SEED_CSV" --reference_library_csv "${REFERENCE_LIBRARY_CSV:-}" \
    --scorer_cmd "$SCORER_CMD" --common_scorer_cmd "${COMMON_SCORER_CMD:-$SCORER_CMD}" \
    --rounds "${ROUNDS:-50}" --samples_per_round "${SAMPLES_PER_ROUND:-128}" \
    --archive_edits_per_round "${ARCHIVE_EDITS_PER_ROUND:-128}" \
    --updates_per_round "${UPDATES_PER_ROUND:-50}" --final_samples "${FINAL_SAMPLES:-5000}" \
    --top_n "${TOP_N:-250}" --summary_top_n "${SUMMARY_TOP_N:-100}" \
    --seed "${SEED:-42}" --device "${DEVICE:-cpu}"
done

"$PY" "$SCRIPT_DIR/train42_summarize_runs.py" \
  --root "$OUT_ROOT" --out "$OUT_ROOT/train42_cargo_flow_ablation_summary.csv"
