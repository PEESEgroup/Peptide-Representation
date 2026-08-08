#!/usr/bin/env python3
"""Find likely Train32/v1/v2 checkpoints under a project root."""
from __future__ import annotations
import argparse
from pathlib import Path

PATTERNS = {
    "train32": [
        "**/seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp/k1_default/best_train32_model_calibrated.pt",
        "**/seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp/k1_default/best_train32_model.pt",
    ],
    "legacy_v1": [
        "**/topk_averaged_aux_for_train35b.pt",
        "**/best_aux_for_train35b.pt",
        "**/surface_family_experts_for_train35b.pt",
    ],
    "full_v2": [
        "**/topk_averaged_aux_adapter_v2.pt",
        "**/best_aux_adapter_v2.pt",
        "**/surface_family_motif_adapter_v2_for_downstream.pt",
    ],
    "tier_ab_v2": [
        "**/tier_ab/**/surface_family_motif_adapter_v2_for_downstream.pt",
        "**/tier_ab/**/*aux_adapter_v2*.pt",
    ],
    "atlas_v2": ["**/surface_atlas_v2.csv"],
}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default='.')
    ap.add_argument('--max_results',type=int,default=20)
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve()
    for kind,patterns in PATTERNS.items():
        found=[]
        for pattern in patterns:
            found.extend(root.glob(pattern))
        unique=[]; seen=set()
        for p in found:
            rp=str(p.resolve())
            if rp not in seen:
                seen.add(rp); unique.append(rp)
        print('\n[%s]' % kind)
        if not unique:
            print('  NOT FOUND')
        else:
            for p in unique[:args.max_results]: print(' ',p)

if __name__=='__main__': main()
