
#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math, random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from models_hierarchical_surface_adapter import (
    HierarchicalSurfaceAdapterConfig, HierarchicalSurfaceMotifAdapter,
    expert_orthogonality_loss, route_entropy_floor_loss
)
try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except Exception:
    average_precision_score=roc_auc_score=None

AA="ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID={a:i for i,a in enumerate(AA)}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def clean(s): return "".join(a for a in str(s).upper() if a in set(AA))

class EmbeddingStore:
    def __init__(self,path=None,aa_fallback=False):
        self.cache=None; self.token_dim=len(AA)+1
        if path:
            p=torch.load(path,map_location="cpu")
            self.cache=p["token_embeddings"]; self.token_dim=int(p["embedding_dim"])
            print(f"[EmbeddingStore] n={len(self.cache)} dim={self.token_dim}")
        elif aa_fallback:
            print("[EmbeddingStore] AA one-hot fallback")
        else: raise ValueError("Need --embedding_cache or --aa_fallback")
    def get(self,seq):
        seq=clean(seq)
        if self.cache is not None: return self.cache[seq].float()
        x=torch.zeros((len(seq),self.token_dim))
        for i,a in enumerate(seq): x[i,AA_TO_ID.get(a,self.token_dim-1)]=1
        return x

def load_maps(data_dir):
    atlas=pd.read_csv(data_dir/"surface_atlas_v2.csv").reset_index(drop=True)
    descriptor_cols=json.load(open(data_dir/"aux_adapter_v2_config.json"))["descriptor_columns"]
    families=sorted(atlas.surface_family.unique())
    supers=sorted(atlas.surface_superfamily.unique())
    surface_to_id={s:i for i,s in enumerate(atlas.surface_slug)}
    fam_to_id={s:i for i,s in enumerate(families)}
    sup_to_id={s:i for i,s in enumerate(supers)}
    surface_to_family=[fam_to_id[x] for x in atlas.surface_family]
    surface_to_super=[sup_to_id[x] for x in atlas.surface_superfamily]
    desc=atlas[descriptor_cols].apply(pd.to_numeric,errors="coerce").fillna(0).to_numpy(np.float32)
    pretrain_ids=atlas.index[atlas.pretrain_available.astype(bool)].tolist()
    return atlas,descriptor_cols,surface_to_id,fam_to_id,sup_to_id,surface_to_family,surface_to_super,torch.tensor(desc),pretrain_ids

class BinaryDS(Dataset):
    def __init__(self,df,store,s2i,f2i,sup2i):
        self.df=df.reset_index(drop=True); self.store=store; self.s2i=s2i; self.f2i=f2i; self.sup2i=sup2i
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; seq=clean(r.sequence)
        return dict(seq=seq,x=self.store.get(seq),sid=self.s2i[r.surface_slug],
                    fid=self.f2i[r.surface_family],sfid=self.sup2i[r.surface_superfamily],
                    y=float(r.label),w=float(r.loss_weight))

class TripletDS(Dataset):
    def __init__(self,df,store,s2i,f2i,sup2i):
        self.df=df.reset_index(drop=True); self.store=store; self.s2i=s2i; self.f2i=f2i; self.sup2i=sup2i
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; seq=clean(r.sequence)
        return dict(seq=seq,x=self.store.get(seq),
          psid=self.s2i[r.positive_surface_slug],nsid=self.s2i[r.negative_surface_slug],
          pfid=self.f2i[r.positive_surface_family],nfid=self.f2i[r.negative_surface_family],
          psfid=self.sup2i[r.positive_superfamily],nsfid=self.sup2i[r.negative_superfamily],
          w=float(r.triplet_loss_weight))

def collate(batch):
    L=max(b["x"].shape[0] for b in batch); D=batch[0]["x"].shape[1]; B=len(batch)
    x=torch.zeros((B,L,D)); mask=torch.zeros((B,L),dtype=torch.bool)
    for i,b in enumerate(batch):
        n=b["x"].shape[0]; x[i,:n]=b["x"]; mask[i,:n]=1
    out={"x":x,"mask":mask,"seq":[b["seq"] for b in batch]}
    for k in batch[0]:
        if k in ("x","seq"): continue
        dtype=torch.float32 if k in ("y","w") else torch.long
        out[k]=torch.tensor([b[k] for b in batch],dtype=dtype)
    return out

def cycle(loader):
    while True:
        for b in loader: yield b

def wmean(loss,w): return (loss*w).sum()/w.sum().clamp_min(1e-8)

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    pred=(p>=0.5).astype(int)
    out={"accuracy":float((pred==y).mean())}
    if len(np.unique(y))>1 and roc_auc_score:
        out["auroc"]=float(roc_auc_score(y,p))
        out["auprc"]=float(average_precision_score(y,p))
    else:
        out["auroc"]=out["auprc"]=float("nan")
    return out

@torch.no_grad()
def eval_binary(model,loader,device):
    model.eval(); ys=[]; ps=[]; fam_ok=[]; npos=0
    for b in loader:
        x=b["x"].to(device); mask=b["mask"].to(device); sid=b["sid"].to(device)
        fid=b["fid"].to(device); sfid=b["sfid"].to(device)
        o=model(x,mask,sid,fid,sfid)
        ys.extend(b["y"].numpy().tolist()); ps.extend(torch.sigmoid(o["logit"]).cpu().numpy().tolist())
        pos=b["y"].to(device)>0.5
        if pos.any():
            fam_ok.extend((o["family_logits"][pos].argmax(-1)==fid[pos]).cpu().numpy().tolist()); npos+=int(pos.sum())
    m=metrics(ys,ps); m["family_accuracy"]=float(np.mean(fam_ok)) if fam_ok else float("nan"); m["n_positive"]=npos
    return m

@torch.no_grad()
def eval_surface_retrieval(model,pos_df,store,s2i,f2i,sup2i,pretrain_ids,device,batch_size=32):
    model.eval(); ranks=[]
    pos_df=pos_df.reset_index(drop=True)
    for st in range(0,len(pos_df),batch_size):
        rows=pos_df.iloc[st:st+batch_size]
        for _,r in rows.iterrows():
            seq=clean(r.sequence); xx=store.get(seq)
            S=len(pretrain_ids); x=xx[None].repeat(S,1,1).to(device)
            mask=torch.ones((S,xx.shape[0]),dtype=torch.bool,device=device)
            sid=torch.tensor(pretrain_ids,dtype=torch.long,device=device)
            fid=model.surface_to_family[sid]; sfid=model.surface_to_superfamily[sid]
            logits=model(x,mask,sid,fid,sfid)["logit"]
            order=torch.argsort(logits,descending=True)
            true_sid=s2i[r.surface_slug]
            loc=(sid[order]==true_sid).nonzero(as_tuple=False)
            if len(loc): ranks.append(int(loc[0].item())+1)
    if not ranks: return {"mrr":float("nan"),"recall_at_1":float("nan"),"recall_at_3":float("nan"),"n":0}
    a=np.asarray(ranks)
    return {"mrr":float(np.mean(1/a)),"recall_at_1":float(np.mean(a<=1)),"recall_at_3":float(np.mean(a<=3)),"n":len(a)}

def train(args):
    data_dir=Path(args.data_dir); out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    seed_all(args.seed)
    device=args.device
    if device.startswith("cuda") and not torch.cuda.is_available(): device="cpu"

    atlas,dcols,s2i,f2i,sup2i,s2f,s2sup,desc,pretrain_ids=load_maps(data_dir)
    store=EmbeddingStore(args.embedding_cache,args.aa_fallback)
    bdf=pd.read_csv(data_dir/"aux_binary_pairs_v2.csv")
    tdf=pd.read_csv(data_dir/"aux_contrastive_pairs_v2.csv")
    pdf=pd.read_csv(data_dir/"positive_pairs_v2.csv")

    loaders={}
    for split in ("train","val","test"):
        b=BinaryDS(bdf[bdf.split==split],store,s2i,f2i,sup2i)
        t=TripletDS(tdf[tdf.split==split],store,s2i,f2i,sup2i)
        loaders[split]=(
            DataLoader(b,batch_size=args.batch_size,shuffle=(split=="train"),collate_fn=collate,num_workers=args.num_workers),
            DataLoader(t,batch_size=args.batch_size,shuffle=(split=="train"),collate_fn=collate,num_workers=args.num_workers)
        )

    cfg=HierarchicalSurfaceAdapterConfig(
      token_dim=store.token_dim,hidden_dim=args.hidden_dim,
      surface_emb_dim=args.surface_emb_dim,family_emb_dim=args.family_emb_dim,
      superfamily_emb_dim=args.superfamily_emb_dim,descriptor_emb_dim=args.descriptor_emb_dim,
      descriptor_dim=len(dcols),n_surfaces=len(atlas),n_families=len(f2i),n_superfamilies=len(sup2i),
      n_queries=args.n_queries,projection_dim=args.projection_dim,dropout=args.dropout,
      surface_id_dropout=args.surface_id_dropout,descriptor_dropout=args.descriptor_dropout
    )
    model=HierarchicalSurfaceMotifAdapter(cfg,desc,s2f,s2sup).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)

    # Family/superfamily labels are highly imbalanced. Use inverse-sqrt class
    # weights computed only from positive training pairs, with conservative caps.
    train_pos=bdf[(bdf.split=="train") & (bdf.label==1)].copy()
    fam_counts=train_pos.surface_family.value_counts().to_dict()
    sup_counts=train_pos.surface_superfamily.value_counts().to_dict()
    def _class_weights(names,counts):
        vals=np.asarray([max(float(counts.get(n,0)),1.0) for n in names],dtype=np.float32)
        w=np.sqrt(np.median(vals)/vals)
        w=np.clip(w,0.50,3.00); w=w/np.mean(w)
        return torch.tensor(w,dtype=torch.float32,device=device)
    fam_names=[x for x,_ in sorted(f2i.items(),key=lambda kv:kv[1])]
    sup_names=[x for x,_ in sorted(sup2i.items(),key=lambda kv:kv[1])]
    fam_class_weight=_class_weights(fam_names,fam_counts)
    sup_class_weight=_class_weights(sup_names,sup_counts)

    # InfoNCE uses only surfaces with positive pretraining evidence. Downstream-only
    # surfaces remain in the descriptor atlas for transfer, but are never trained as
    # universal negatives, which would otherwise bias their embeddings away from all peptides.
    pretrain_ids_t=torch.tensor(pretrain_ids,dtype=torch.long,device=device)
    sid_to_pretrain_local=torch.full((len(atlas),),-1,dtype=torch.long,device=device)
    sid_to_pretrain_local[pretrain_ids_t]=torch.arange(len(pretrain_ids),device=device)

    best=-1e9; bad=0; history=[]
    btrain,ttrain=loaders["train"]; tc=cycle(ttrain)

    for epoch in range(1,args.epochs+1):
        model.train(); losses=[]
        for bb in btrain:
            tb=next(tc)
            x=bb["x"].to(device); mask=bb["mask"].to(device); sid=bb["sid"].to(device)
            fid=bb["fid"].to(device); sfid=bb["sfid"].to(device); y=bb["y"].to(device); w=bb["w"].to(device)
            o=model(x,mask,sid,fid,sfid)
            bce=wmean(F.binary_cross_entropy_with_logits(o["logit"],y,reduction="none"),w)
            pos=y>0.5
            fam=o["logit"].new_tensor(0.0); sup=fam
            if pos.any():
                fam=F.cross_entropy(o["family_logits"][pos],fid[pos],weight=fam_class_weight)
                sup=F.cross_entropy(o["superfamily_logits"][pos],sfid[pos],weight=sup_class_weight)
            desc_loss=F.mse_loss(o["descriptor_reconstruction"],o["descriptor_target"])
            # Encourage matching family/superfamily routes.
            sf_idx=1+sfid; f_idx=1+cfg.n_superfamilies+fid
            route_loss=(-torch.log(o["route"][torch.arange(len(sid),device=device),sf_idx].clamp_min(1e-8))
                        -torch.log(o["route"][torch.arange(len(sid),device=device),f_idx].clamp_min(1e-8))).mean()/2
            orth=expert_orthogonality_loss(o["expert_outputs"])
            ent_floor,ent=route_entropy_floor_loss(o["route"],args.router_entropy_floor)

            tx=tb["x"].to(device); tm=tb["mask"].to(device); psid=tb["psid"].to(device); nsid=tb["nsid"].to(device)
            pfid=tb["pfid"].to(device); nfid=tb["nfid"].to(device); psfid=tb["psfid"].to(device); nsfid=tb["nsfid"].to(device)
            tw=tb["w"].to(device)
            op=model(tx,tm,psid,pfid,psfid); on=model(tx,tm,nsid,nfid,nsfid)
            sp=F.cosine_similarity(op["pair_z"],op["surface_z"],dim=-1)
            sn=F.cosine_similarity(on["pair_z"],on["surface_z"],dim=-1)
            rank=wmean(F.relu(args.margin-sp+sn),tw)
            # Compatibility classification over evidence-supported pretraining surfaces.
            surfz_all=model.all_surface_vectors(device)
            surfz=surfz_all[pretrain_ids_t]
            logits=op["pair_z"]@surfz.T/args.temperature
            local_target=sid_to_pretrain_local[psid]
            if (local_target<0).any():
                raise RuntimeError("Positive contrastive target is not a pretraining surface.")
            nce=F.cross_entropy(logits,local_target)

            loss=(args.bce_weight*bce+args.rank_weight*rank+args.nce_weight*nce+
                  args.family_weight*fam+args.superfamily_weight*sup+
                  args.descriptor_weight*desc_loss+args.route_weight*route_loss+
                  args.orth_weight*orth+args.entropy_weight*ent_floor)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip); opt.step()
            losses.append(float(loss.detach().cpu()))

        vm=eval_binary(model,loaders["val"][0],device)
        vr=eval_surface_retrieval(model,pdf[pdf.split=="val"],store,s2i,f2i,sup2i,pretrain_ids,device,args.retrieval_batch_size)
        score=float(vm.get("auprc",0))+0.5*float(vr.get("mrr",0))+0.15*float(vm.get("family_accuracy",0))
        row={"epoch":epoch,"train_loss":float(np.mean(losses)),"selection_score":score,**{f"val_{k}":v for k,v in vm.items()},**{f"val_retrieval_{k}":v for k,v in vr.items()}}
        history.append(row); pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        print(f"Epoch {epoch:03d} loss={row['train_loss']:.4f} AUPRC={vm['auprc']:.4f} AUROC={vm['auroc']:.4f} MRR={vr['mrr']:.4f} R@1={vr['recall_at_1']:.4f}")
        torch.save({"model":model.state_dict(),"config":asdict(cfg),"atlas":atlas.to_dict("records"),"descriptor_columns":dcols,
                    "maps":{"surface_to_id":s2i,"family_to_id":f2i,"superfamily_to_id":sup2i},
                    "class_weights":{"family":fam_class_weight.detach().cpu().tolist(),"superfamily":sup_class_weight.detach().cpu().tolist()},
                    "pretrain_surface_ids":pretrain_ids,
                    "epoch":epoch,"selection_score":score},out/"last_model.pt")
        if score>best:
            best=score; bad=0
            torch.save({"model":model.state_dict(),"config":asdict(cfg),"atlas":atlas.to_dict("records"),"descriptor_columns":dcols,
                        "maps":{"surface_to_id":s2i,"family_to_id":f2i,"superfamily_to_id":sup2i},
                        "class_weights":{"family":fam_class_weight.detach().cpu().tolist(),"superfamily":sup_class_weight.detach().cpu().tolist()},
                        "pretrain_surface_ids":pretrain_ids,
                        "epoch":epoch,"selection_score":score},out/"best_model.pt")
        else:
            bad+=1
            if bad>=args.patience:
                print(f"Early stopping after {bad} non-improving epochs."); break

    ck=torch.load(out/"best_model.pt",map_location=device); model.load_state_dict(ck["model"])
    test=eval_binary(model,loaders["test"][0],device)
    ret=eval_surface_retrieval(model,pdf[pdf.split=="test"],store,s2i,f2i,sup2i,pretrain_ids,device,args.retrieval_batch_size)
    result={"binary":test,"surface_retrieval":ret,"best_selection_score":best}
    json.dump(result,open(out/"test_metrics.json","w"),indent=2)
    print(json.dumps(result,indent=2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data_dir",required=True); ap.add_argument("--out_dir",required=True)
    ap.add_argument("--embedding_cache",default=""); ap.add_argument("--aa_fallback",action="store_true")
    ap.add_argument("--device",default="cuda"); ap.add_argument("--epochs",type=int,default=80)
    ap.add_argument("--batch_size",type=int,default=64); ap.add_argument("--lr",type=float,default=8e-4)
    ap.add_argument("--weight_decay",type=float,default=1e-4); ap.add_argument("--hidden_dim",type=int,default=256)
    ap.add_argument("--surface_emb_dim",type=int,default=48); ap.add_argument("--family_emb_dim",type=int,default=32)
    ap.add_argument("--superfamily_emb_dim",type=int,default=24); ap.add_argument("--descriptor_emb_dim",type=int,default=64)
    ap.add_argument("--n_queries",type=int,default=4); ap.add_argument("--projection_dim",type=int,default=128)
    ap.add_argument("--dropout",type=float,default=.10); ap.add_argument("--surface_id_dropout",type=float,default=.45)
    ap.add_argument("--descriptor_dropout",type=float,default=.08); ap.add_argument("--patience",type=int,default=15)
    ap.add_argument("--seed",type=int,default=42); ap.add_argument("--num_workers",type=int,default=0)
    ap.add_argument("--margin",type=float,default=.25); ap.add_argument("--temperature",type=float,default=.10)
    ap.add_argument("--grad_clip",type=float,default=2.0); ap.add_argument("--retrieval_batch_size",type=int,default=32)
    ap.add_argument("--router_entropy_floor",type=float,default=1.25)
    ap.add_argument("--bce_weight",type=float,default=1.0); ap.add_argument("--rank_weight",type=float,default=.60)
    ap.add_argument("--nce_weight",type=float,default=.50); ap.add_argument("--family_weight",type=float,default=.12)
    ap.add_argument("--superfamily_weight",type=float,default=.08); ap.add_argument("--descriptor_weight",type=float,default=.08)
    ap.add_argument("--route_weight",type=float,default=.03); ap.add_argument("--orth_weight",type=float,default=.01)
    ap.add_argument("--entropy_weight",type=float,default=.01)
    args=ap.parse_args(); train(args)
if __name__=="__main__": main()
