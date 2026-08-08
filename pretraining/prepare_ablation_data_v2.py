#!/usr/bin/env python3
"""Prepare evidence/domain ablation datasets from the v2 positive table."""
from __future__ import annotations
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import pandas as pd

VARIANTS={
    "full_v2":"all evidence and all v2 surfaces",
    "tier_ab":"evidence tiers A/B only",
    "no_synthetic":"exclude synthetic-polymer positives",
    "legacy_v1":"exclude fast_literature_v2 additions",
}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data_dir",required=True)
    ap.add_argument("--out_root",required=True)
    ap.add_argument("--variants",default=",".join(VARIANTS))
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    src=Path(args.data_dir); out_root=Path(args.out_root); out_root.mkdir(parents=True,exist_ok=True)
    pos0=pd.read_csv(src/"positive_pairs_v2.csv")
    atlas0=pd.read_csv(src/"surface_atlas_v2.csv")
    config=json.load(open(src/"aux_adapter_v2_config.json"))
    builder=Path(__file__).with_name("build_aux_tasks_v2.py")

    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        if variant not in VARIANTS: raise ValueError(f"Unknown variant {variant}")
        pos=pos0.copy()
        if variant=="tier_ab": pos=pos[pos.evidence_tier.isin(["A","B"])].copy()
        elif variant=="no_synthetic": pos=pos[pos.surface_family!="synthetic_polymer"].copy()
        elif variant=="legacy_v1": pos=pos[pos.dataset_source!="fast_literature_v2"].copy()
        d=out_root/variant; d.mkdir(parents=True,exist_ok=True)
        pos.to_csv(d/"positive_pairs_v2.csv",index=False)
        atlas=atlas0.copy()
        available=set(pos.surface_slug.astype(str))
        atlas["pretrain_available"]=atlas.surface_slug.astype(str).isin(available)
        atlas["n_positive_pairs"]=atlas.surface_slug.map(pos.surface_slug.value_counts()).fillna(0).astype(int)
        atlas["n_unique_sequences"]=atlas.surface_slug.map(pos.groupby('surface_slug').sequence.nunique()).fillna(0).astype(int)
        atlas.to_csv(d/"surface_atlas_v2.csv",index=False)
        cfg=dict(config); cfg["ablation_variant"]=variant; cfg["ablation_description"]=VARIANTS[variant]
        cfg["merged_positive_pairs"]=int(len(pos)); cfg["pretrain_surfaces"]=int(pos.surface_slug.nunique())
        (d/"aux_adapter_v2_config.json").write_text(json.dumps(cfg,indent=2))
        subprocess.run([sys.executable,str(builder),"--positive_csv",str(d/"positive_pairs_v2.csv"),
                        "--surface_atlas_csv",str(d/"surface_atlas_v2.csv"),"--out_dir",str(d),
                        "--seed",str(args.seed)],check=True)
        print(f"[{variant}] positives={len(pos)} surfaces={pos.surface_slug.nunique()} families={pos.surface_family.nunique()}")

if __name__=="__main__": main()
