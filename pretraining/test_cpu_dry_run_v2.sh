#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
OUT="${OUT:-${ROOT}/runs/cpu_dry_run}"
TMP_DATA="${OUT}/data_small"
rm -rf "${OUT}"
mkdir -p "${TMP_DATA}"
cp "${ROOT}/data/surface_atlas_v2.csv" "${TMP_DATA}/"
cp "${ROOT}/data/aux_adapter_v2_config.json" "${TMP_DATA}/"
"${PY}" - <<PY
from pathlib import Path
import pandas as pd
src=Path('${ROOT}/data'); out=Path('${TMP_DATA}')
for name in ['aux_binary_pairs_v2.csv','aux_contrastive_pairs_v2.csv','positive_pairs_v2.csv']:
    df=pd.read_csv(src/name)
    parts=[]
    for split,n in [('train',48),('val',8),('test',8)]:
        g=df[df['split']==split]
        if name=='aux_binary_pairs_v2.csv':
            # Keep both labels when possible.
            pos=g[g.label==1].head(max(2,n//4))
            neg=g[g.label==0].head(max(2,n-len(pos)))
            h=pd.concat([pos,neg]).head(n)
        else:
            h=g.head(n)
        parts.append(h)
    pd.concat(parts,ignore_index=True).to_csv(out/name,index=False)
PY
"${PY}" -u "${ROOT}/src/train_aux_adapter_v2.py" \
  --data_dir "${TMP_DATA}" --out_dir "${OUT}" --aa_fallback \
  --device cpu --epochs 1 --batch_size 32 --hidden_dim 32 \
  --surface_emb_dim 8 --family_emb_dim 8 --superfamily_emb_dim 6 \
  --descriptor_emb_dim 12 --projection_dim 16 --n_queries 1 \
  --patience 1 --retrieval_batch_size 4 --num_workers 0
"${PY}" -u "${ROOT}/src/export_aux_adapter_v2.py" \
  --checkpoint "${OUT}/best_model.pt" \
  --out "${OUT}/surface_family_motif_adapter_v2_for_downstream.pt"
echo "[dry-run] success: ${OUT}"
