
#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch

TRANSFER_PREFIXES=(
    "family_emb","superfamily_emb","descriptor_encoder","experts","router",
    "global_proj","tail_proj","fusion","pair_proj","surface_proj"
)
SKIP_PREFIXES=("surface_emb","binder_head","family_head","superfamily_head","descriptor_reconstruction_head")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",required=True)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    ck=torch.load(args.checkpoint,map_location="cpu")
    state=ck["model"] if "model" in ck else ck
    keep={}
    skipped=[]
    for k,v in state.items():
        if k.startswith(TRANSFER_PREFIXES) and not k.startswith(SKIP_PREFIXES):
            keep[k]=v
        else:
            skipped.append(k)
    payload={
      "state_dict":keep,
      "config":ck.get("config",{}),
      "atlas":ck.get("atlas",[]),
      "descriptor_columns":ck.get("descriptor_columns",[]),
      "maps":ck.get("maps",{}),
      "selection_score":ck.get("selection_score"),
      "transfer_note":"Load with strict=False. Skip surface-ID embeddings and auxiliary heads; reuse hierarchical experts, router, descriptor encoder and motif/tail projections.",
      "n_tensors":len(keep),
      "skipped_keys":skipped,
    }
    p=Path(args.out); p.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,p)
    print(f"Exported {len(keep)} tensors to {p}")
if __name__=="__main__": main()
