#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3.8}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"
VARIANTS="${VARIANTS:-full_v2 tier_ab no_synthetic legacy_v1}"
ABLATION_DATA_ROOT="${ABLATION_DATA_ROOT:-${ROOT}/data_ablations}"
BASE_RUN_DIR="${BASE_RUN_DIR:-${ROOT}/runs/evidence_ablation_seed${SEED}}"
EMB_CACHE="${EMB_CACHE:-${ROOT}/cache/esm2_t12_surface_adapter_v2.pt}"
mkdir -p "${BASE_RUN_DIR}" "${ROOT}/logs"
"${PY}" "${ROOT}/src/prepare_ablation_data_v2.py" \
  --data_dir "${ROOT}/data" --out_root "${ABLATION_DATA_ROOT}" \
  --variants "$(echo ${VARIANTS} | tr ' ' ',')" --seed "${SEED}"
for V in ${VARIANTS}; do
  echo "========== v2 ablation ${V} =========="
  DATA_DIR="${ABLATION_DATA_ROOT}/${V}" RUN_DIR="${BASE_RUN_DIR}/${V}" \
  DEVICE="${DEVICE}" PY="${PY}" SEED="${SEED}" EMB_CACHE="${EMB_CACHE}" \
  bash "${ROOT}/scripts/run_aux_adapter_v2.sh" 2>&1 | tee "${BASE_RUN_DIR}/${V}.log"
done
"${PY}" - <<PY
from pathlib import Path
import json, pandas as pd
base=Path('${BASE_RUN_DIR}')
rows=[]
for d in sorted(p for p in base.iterdir() if p.is_dir()):
    m=d/'test_metrics.json'
    if not m.exists(): continue
    x=json.load(open(m))
    rows.append({'variant':d.name,'best_selection_score':x.get('best_selection_score'),
                 'test_auprc':x['binary'].get('auprc'),'test_auroc':x['binary'].get('auroc'),
                 'test_mrr':x['surface_retrieval'].get('mrr'),
                 'test_recall_at_1':x['surface_retrieval'].get('recall_at_1'),
                 'test_recall_at_3':x['surface_retrieval'].get('recall_at_3')})
df=pd.DataFrame(rows).sort_values('best_selection_score',ascending=False)
df.to_csv(base/'evidence_ablation_summary.csv',index=False)
print(df.to_string(index=False))
PY
