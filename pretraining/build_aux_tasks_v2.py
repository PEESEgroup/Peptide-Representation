
#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--positive_csv", required=True)
    ap.add_argument("--surface_atlas_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--same_family_negatives", type=int, default=2)
    ap.add_argument("--same_superfamily_negatives", type=int, default=1)
    ap.add_argument("--cross_superfamily_negatives", type=int, default=1)
    args=ap.parse_args()

    rng=np.random.default_rng(args.seed)
    pos=pd.read_csv(args.positive_csv)
    atlas=pd.read_csv(args.surface_atlas_csv)
    atlas=atlas[atlas["pretrain_available"].astype(bool)].copy().reset_index(drop=True)
    surfaces=atlas.surface_slug.tolist()
    meta=atlas.set_index("surface_slug").to_dict("index")

    fam_counts=pos.groupby("surface_family").size().to_dict()
    med=float(np.median(list(fam_counts.values())))
    fam_balance={f:float(np.clip(np.sqrt(med/c),0.55,3.0)) for f,c in fam_counts.items()}

    pos_by_seq=pos.groupby("sequence").surface_slug.apply(set).to_dict()
    b_rows=[]; t_rows=[]
    for _,r in pos.iterrows():
        seq=str(r.sequence); ps=str(r.surface_slug); fam=str(r.surface_family)
        sup=str(r.surface_superfamily); split=str(r.split)
        basew=float(r.positive_confidence_weight)*fam_balance[fam]
        common=dict(sequence=seq,split=split,sequence_cluster_id=r.sequence_cluster_id,evidence_tier=r.evidence_tier)
        b_rows.append({
            **common,"surface_slug":ps,"surface_family":fam,"surface_superfamily":sup,
            "label":1,"loss_weight":basew,"negative_type":"positive"
        })
        forbidden=pos_by_seq[seq]
        same_f=[s for s in surfaces if s not in forbidden and meta[s]["surface_family"]==fam]
        same_sup=[s for s in surfaces if s not in forbidden and meta[s]["surface_superfamily"]==sup and meta[s]["surface_family"]!=fam]
        cross=[s for s in surfaces if s not in forbidden and meta[s]["surface_superfamily"]!=sup]
        specs=[
            ("same_family_hard",same_f,args.same_family_negatives,0.38),
            ("same_superfamily_hard",same_sup,args.same_superfamily_negatives,0.28),
            ("cross_superfamily",cross,args.cross_superfamily_negatives,0.18),
        ]
        chosen=[]
        for typ,pool,n,wfac in specs:
            if n>0 and pool:
                for ns in rng.choice(pool,size=min(n,len(pool)),replace=False).tolist():
                    chosen.append((ns,typ,wfac))
        if not chosen:
            pool=[s for s in surfaces if s not in forbidden]
            if pool: chosen=[(str(rng.choice(pool)),"random",0.15)]

        for ns,typ,wfac in chosen:
            nf=str(meta[ns]["surface_family"]); nsup=str(meta[ns]["surface_superfamily"])
            b_rows.append({
                **common,"surface_slug":ns,"surface_family":nf,"surface_superfamily":nsup,
                "label":0,"loss_weight":basew*wfac,"negative_type":typ
            })
            t_rows.append({
                **common,"positive_surface_slug":ps,"negative_surface_slug":ns,
                "positive_surface_family":fam,"negative_surface_family":nf,
                "positive_superfamily":sup,"negative_superfamily":nsup,
                "negative_type":typ,"triplet_loss_weight":basew*wfac
            })

    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    binary=pd.DataFrame(b_rows)
    trip=pd.DataFrame(t_rows)
    binary.to_csv(out/"aux_binary_pairs_v2.csv",index=False)
    trip.to_csv(out/"aux_contrastive_pairs_v2.csv",index=False)
    with open(out/"task_build_report.json","w") as f:
        json.dump({
            "n_positive_pairs":int(len(pos)),
            "n_binary_pairs":int(len(binary)),
            "n_contrastive_pairs":int(len(trip)),
            "family_balance":fam_balance,
            "negative_type_counts":trip.negative_type.value_counts().to_dict(),
        },f,indent=2)
    print(binary.label.value_counts().to_string())
    print(trip.negative_type.value_counts().to_string())
    print(f"Wrote tasks to {out}")

if __name__=="__main__":
    main()
