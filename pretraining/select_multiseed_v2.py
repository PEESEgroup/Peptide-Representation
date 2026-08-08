
#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import pandas as pd
import torch

def load_state(p):
    x=torch.load(p,map_location="cpu")
    return x["state_dict"] if isinstance(x,dict) and "state_dict" in x else x

def average(paths,out):
    states=[load_state(p) for p in paths]
    keys=set(states[0])
    for s in states[1:]: keys &= set(s)
    avg={}
    for k in sorted(keys):
        ts=[s[k] for s in states]
        if all(torch.is_tensor(t) and t.shape==ts[0].shape for t in ts):
            if torch.is_floating_point(ts[0]):
                avg[k]=torch.stack([t.float() for t in ts]).mean(0).to(ts[0].dtype)
            else: avg[k]=ts[0]
    torch.save({"state_dict":avg,"source_checkpoints":[str(p) for p in paths],"n_tensors":len(avg)},out)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs_dir",required=True); ap.add_argument("--out_dir",required=True)
    ap.add_argument("--top_k",type=int,default=3)
    args=ap.parse_args()
    runs=Path(args.runs_dir); out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for d in sorted(runs.glob("seed_*")):
        mp=d/"test_metrics.json"; hp=d/"history.csv"; cp=d/"surface_family_motif_adapter_v2_for_downstream.pt"
        if not (mp.exists() and cp.exists()): continue
        m=json.load(open(mp)); h=pd.read_csv(hp) if hp.exists() else pd.DataFrame()
        rows.append({
            "run":d.name,"checkpoint":str(cp),
            "best_val_selection_score":float(h.selection_score.max()) if "selection_score" in h else float(m.get("best_selection_score",0)),
            "test_auprc":m["binary"].get("auprc"),"test_auroc":m["binary"].get("auroc"),
            "test_mrr":m["surface_retrieval"].get("mrr"),"test_r1":m["surface_retrieval"].get("recall_at_1"),
            "test_r3":m["surface_retrieval"].get("recall_at_3")
        })
    df=pd.DataFrame(rows).sort_values("best_val_selection_score",ascending=False)
    df.to_csv(out/"multiseed_summary.csv",index=False)
    if df.empty: raise RuntimeError("No completed seed runs.")
    top=df.head(args.top_k)
    shutil.copy2(top.iloc[0].checkpoint,out/"best_aux_adapter_v2.pt")
    average([Path(p) for p in top.checkpoint],out/"topk_averaged_aux_adapter_v2.pt")
    top.to_csv(out/"selected_runs.csv",index=False)
    print(df.to_string(index=False))
    print(f"Selected outputs in {out}")
if __name__=="__main__": main()
