
#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

AA = set("ACDEFGHIKLMNPQRSTVWY")
TIER_RANK = {"A":4, "B":3, "C":2, "D":1}

SUBFAMILY_MAP = {
    "gold":"noble_metal", "silver":"noble_metal",
    "silica_quartz":"oxide_ceramic", "tio2":"oxide_ceramic", "zno":"oxide_ceramic",
    "hydroxyapatite":"calcium_phosphate",
    "cellulose":"polysaccharide", "chitin":"polysaccharide",
    "silk":"protein_fiber", "collagen":"protein_matrix", "keratin":"protein_matrix",
}

def clean_seq(s: str) -> str:
    return re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", str(s).upper())

class DSU:
    def __init__(self,n): self.p=list(range(n))
    def find(self,x):
        while self.p[x]!=x:
            self.p[x]=self.p[self.p[x]]
            x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b: self.p[b]=a

def make_hamming1_clusters(seqs: List[str]) -> Dict[str,str]:
    seqs=sorted(set(seqs))
    dsu=DSU(len(seqs))
    bylen={}
    for i,s in enumerate(seqs): bylen.setdefault(len(s),[]).append(i)
    for ids in bylen.values():
        for ii in range(len(ids)):
            a=seqs[ids[ii]]
            for jj in range(ii+1,len(ids)):
                b=seqs[ids[jj]]
                dif=0
                for x,y in zip(a,b):
                    if x!=y:
                        dif+=1
                        if dif>1: break
                if dif<=1: dsu.union(ids[ii],ids[jj])
    roots={}
    for i,s in enumerate(seqs):
        roots.setdefault(dsu.find(i),[]).append(s)
    out={}
    for k,(_, members) in enumerate(sorted(roots.items(), key=lambda kv:min(kv[1]))):
        cid=f"C{k:04d}"
        for s in members: out[s]=cid
    return out

def stable_u01(text: str) -> float:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)/0xffffffff

def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    cmap=make_hamming1_clusters(df["sequence"].tolist())
    df=df.copy()
    df["sequence_cluster_id"]=df["sequence"].map(cmap)
    smap={}
    for cid in sorted(df.sequence_cluster_id.unique()):
        u=stable_u01(cid)
        smap[cid]="train" if u<0.8 else ("val" if u<0.9 else "test")
    df["split"]=df.sequence_cluster_id.map(smap)

    # Give surfaces with >=5 positives at least one val/test cluster when possible.
    for surf, grp in df.groupby("surface_slug"):
        if len(grp)<5: continue
        for sp in ("val","test"):
            if int((grp["split"]==sp).sum())==0:
                cand=grp[grp["split"]=="train"].sort_values("positive_confidence_weight")
                if len(cand):
                    cid=cand.iloc[0]["sequence_cluster_id"]
                    df.loc[df.sequence_cluster_id==cid,"split"]=sp
    return df

def adapt_base(base: pd.DataFrame) -> pd.DataFrame:
    x=base.copy()
    x["sequence"]=x["sequence"].map(clean_seq)
    x["surface_subfamily"]=x["surface_slug"].map(SUBFAMILY_MAP).fillna(x.get("surface_subfamily","unknown"))
    x.loc[x.surface_slug.eq("hydroxyapatite"),"surface_family"]="biomineral"
    x["surface_superfamily"]=x["surface_superfamily"].replace(
        {"inorganic_biomineral":"inorganic","organic_biopolymer":"organic_biopolymer"}
    )
    x["evidence_tier"]=np.where(
        x["source_type"].astype(str).str.contains("bdb",case=False,na=False),"B","A"
    )
    x["study_id"]=x.apply(
        lambda r: f"BDB_{r.get('bdb_mimoset_id')}" if pd.notna(r.get("bdb_mimoset_id"))
        else (str(r.get("doi")) if pd.notna(r.get("doi")) else f"PMID_{r.get('pmid')}"), axis=1
    )
    x["crystal_facet"]=""
    x["morphology"]=""
    if "positive_confidence_weight" not in x:
        x["positive_confidence_weight"]=1.0
    return x

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base_positive_csv", required=True)
    ap.add_argument("--fast_additions_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    args=ap.parse_args()

    base=adapt_base(pd.read_csv(args.base_positive_csv))
    add=pd.read_csv(args.fast_additions_csv)
    add["sequence"]=add["sequence"].map(clean_seq)
    # Canonicalize aliases so fast additions match the atlas/downstream naming.
    alias_map={"nylon_suture":"nylon"}
    add["surface_slug"]=add["surface_slug"].replace(alias_map)
    add.loc[add["surface_slug"].eq("nylon"),"target_surface"]="Nylon"

    cols=[
        "sequence","surface_slug","target_surface","surface_family","surface_superfamily",
        "surface_subfamily","dataset_source","source_type","evidence_type","evidence_tier",
        "positive_confidence_weight","source_title","year","doi","pmid","source_url",
        "evidence_note","study_id","crystal_facet","morphology","label"
    ]
    for df in (base,add):
        for c in cols:
            if c not in df: df[c]=""
    df=pd.concat([base[cols],add[cols]],ignore_index=True)
    df["sequence"]=df["sequence"].map(clean_seq)
    df=df[df.sequence.map(lambda s: len(s)>=5 and len(s)<=40 and set(s)<=AA)].copy()
    df["seq_len"]=df.sequence.str.len()
    df["positive_confidence_weight"]=pd.to_numeric(df.positive_confidence_weight,errors="coerce").fillna(0.3)
    df["_tier"]=df.evidence_tier.map(TIER_RANK).fillna(0)
    df=df.sort_values(
        ["sequence","surface_slug","positive_confidence_weight","_tier"],
        ascending=[True,True,False,False]
    ).drop_duplicates(["sequence","surface_slug"],keep="first").drop(columns="_tier")
    df=assign_splits(df)
    df["loss_weight_base"]=df["positive_confidence_weight"]
    df=df.sort_values(["split","surface_family","surface_slug","sequence"]).reset_index(drop=True)
    Path(args.out_csv).parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.out_csv,index=False)
    print(f"Wrote {len(df)} positive pairs to {args.out_csv}")
    print(df.groupby(["surface_family","surface_slug"]).size().to_string())

if __name__=="__main__":
    main()
