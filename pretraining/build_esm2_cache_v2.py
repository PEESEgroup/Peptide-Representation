
#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, EsmModel

AA=set("ACDEFGHIKLMNPQRSTVWY")
def clean(s): return "".join([a for a in str(s).upper() if a in AA])

def gather_sequences(data_dir: Path):
    seqs=set()
    for name in ["positive_pairs_v2.csv","aux_binary_pairs_v2.csv","aux_contrastive_pairs_v2.csv"]:
        p=data_dir/name
        if not p.exists(): continue
        df=pd.read_csv(p)
        if "sequence" in df:
            seqs.update(clean(s) for s in df["sequence"].astype(str))
    return sorted(s for s in seqs if s)

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data_dir",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--model_name",default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--batch_size",type=int,default=32)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--fp16_save",action="store_true")
    ap.add_argument("--local_files_only",action="store_true")
    args=ap.parse_args()

    device=args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[cache] CUDA unavailable; falling back to CPU")
        device="cpu"

    seqs=gather_sequences(Path(args.data_dir))
    print(f"[cache] unique sequences: {len(seqs)}")
    tok=AutoTokenizer.from_pretrained(args.model_name,local_files_only=args.local_files_only)
    model=EsmModel.from_pretrained(args.model_name,local_files_only=args.local_files_only)
    model.eval().to(device)
    cache={}
    emb_dim=int(model.config.hidden_size)

    for st in tqdm(range(0,len(seqs),args.batch_size),desc="ESM-2 batches"):
        batch=seqs[st:st+args.batch_size]
        enc=tok(batch,return_tensors="pt",padding=True,add_special_tokens=True)
        enc={k:v.to(device) for k,v in enc.items()}
        out=model(**enc).last_hidden_state
        ids=enc["input_ids"]; mask=enc["attention_mask"].bool()
        for i,seq in enumerate(batch):
            # Remove BOS/EOS; retain one vector per amino acid.
            valid=torch.where(mask[i])[0]
            if len(valid)>=2:
                x=out[i,valid[1:-1]].detach().cpu()
            else:
                x=out[i,valid].detach().cpu()
            if x.size(0)!=len(seq):
                x=x[:len(seq)]
            if args.fp16_save: x=x.half()
            cache[seq]=x
    payload={"token_embeddings":cache,"embedding_dim":emb_dim,"model_name":args.model_name}
    outp=Path(args.out); outp.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,outp)
    print(f"[cache] saved {outp}; dim={emb_dim}; n={len(cache)}")

if __name__=="__main__":
    main()
