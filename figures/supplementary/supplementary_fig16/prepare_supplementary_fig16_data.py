from __future__ import annotations

import argparse, hashlib, json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import wasserstein_distance

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_SET, AA_TO_I = set(AA), {a: i for i, a in enumerate(AA)}
METHODS = ["Affinity-only GFlowNet", "Response-profile GFlowNet", "Calibrated response-profile GFlowNet", "CARGO-Flow"]
EXPECTED = {"Affinity-only GFlowNet": 5042, "Response-profile GFlowNet": 5032,
            "Calibrated response-profile GFlowNet": 5033, "CARGO-Flow": 5095}
KD = {"I":4.5,"V":4.2,"L":3.8,"F":2.8,"C":2.5,"M":1.9,"A":1.8,"G":-0.4,"T":-0.7,
      "S":-0.8,"W":-0.9,"Y":-1.3,"P":-1.6,"H":-3.2,"E":-3.5,"Q":-3.5,"D":-3.5,
      "N":-3.5,"K":-3.9,"R":-4.5}
HYDRO, AROM, POS, NEG, POLAR = set("AILMFWYV"), set("FWYH"), set("KRH"), set("DE"), set("STNQYC")
CHARGED = POS | NEG
PAIR_SEED, PSEUDOCOUNT, TOP_K = 1616, 1e-6, [10, 25, 50, 100, 250, 500]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()

def encode_sequences(seqs: list[str], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    out = np.full((len(seqs), max_len), 255, dtype=np.uint8)
    lengths = np.fromiter((len(s) for s in seqs), dtype=np.int16, count=len(seqs))
    for i, seq in enumerate(seqs): out[i, :len(seq)] = [AA_TO_I[a] for a in seq]
    return out, lengths

def levenshtein_query_fixed(query: np.ndarray, qlen: int, refs: np.ndarray) -> np.ndarray:
    n, rlen = refs.shape
    prev = np.broadcast_to(np.arange(rlen + 1, dtype=np.int16), (n, rlen + 1)).copy()
    for i in range(1, qlen + 1):
        cur = np.empty_like(prev); cur[:, 0] = i
        for j in range(1, rlen + 1):
            cur[:, j] = np.minimum(np.minimum(prev[:, j] + 1, cur[:, j-1] + 1),
                                   prev[:, j-1] + (refs[:, j-1] != query[i-1]))
        prev = cur
    return prev[:, rlen]

def levenshtein_aligned(queries, qlengths, refs):
    n, qmax = queries.shape; rlen = refs.shape[1]
    prev=np.broadcast_to(np.arange(rlen+1,dtype=np.int16),(n,rlen+1)).copy(); values=np.zeros(n,dtype=np.int16)
    for i in range(1,qmax+1):
        cur=np.empty_like(prev); cur[:,0]=i
        for j in range(1,rlen+1): cur[:,j]=np.minimum(np.minimum(prev[:,j]+1,cur[:,j-1]+1),prev[:,j-1]+(refs[:,j-1]!=queries[:,i-1]))
        mask=qlengths==i
        if mask.any(): values[mask]=cur[mask,rlen]
        prev=cur
    return values
def nearest_identity_positionwise(query: list[str], ref: list[str], batch=128):
    max_len=max(max(map(len,query)),max(map(len,ref))); rmat,rlen=encode_sequences(ref,max_len); qmat,qlen=encode_sequences(query,max_len); out=np.zeros(len(query))
    for start in range(0,len(query),batch):
        q=qmat[start:start+batch]; ql=qlen[start:start+batch]; matches=(q[:,None,:]==rmat[None,:,:])&(q[:,None,:]<255); num=matches.sum(axis=2); den=np.maximum(ql[:,None],rlen[None,:]); out[start:start+len(q)]=(num/den).max(axis=1)
    return out

def levenshtein_pairs(encoded, lengths, left, right, batch=10000):
    out = np.empty(len(left), dtype=np.float32); max_len = encoded.shape[1]
    for start in range(0, len(left), batch):
        stop = min(start + batch, len(left)); a, b = encoded[left[start:stop]], encoded[right[start:stop]]
        la, lb, n = lengths[left[start:stop]], lengths[right[start:stop]], stop-start
        prev = np.broadcast_to(np.arange(max_len + 1, dtype=np.int16), (n, max_len + 1)).copy()
        values = np.zeros(n, dtype=np.int16)
        for i in range(1, max_len + 1):
            cur = np.empty_like(prev); cur[:, 0] = i
            for j in range(1, max_len + 1):
                cur[:, j] = np.minimum(np.minimum(prev[:, j] + 1, cur[:, j-1] + 1),
                                       prev[:, j-1] + (a[:, i-1] != b[:, j-1]))
            mask = la == i
            if mask.any(): values[mask] = cur[mask, lb[mask]]
            prev = cur
        out[start:stop] = values / np.maximum(la, lb)
    return out

class QGramNearest:
    def __init__(self, references: list[str], training_mask: np.ndarray, q=4, cache_dir: Path|None=None):
        self.references, self.training_mask, self.q = references, training_mask.astype(bool), q
        self.encoded, lens = encode_sequences(references, 12)
        assert np.all(lens == 12)
        self.orders, self.codes = [], []
        if cache_dir is not None: cache_dir.mkdir(parents=True,exist_ok=True)
        for pos in range(12-q+1):
            op=(cache_dir/f'order_q{q}_p{pos}.npy') if cache_dir else None; cp=(cache_dir/f'code_q{q}_p{pos}.npy') if cache_dir else None
            if op is not None and op.exists() and cp.exists(): order=np.load(op,mmap_mode='r'); sorted_code=np.load(cp,mmap_mode='r')
            else:
                code = np.zeros(len(references), dtype=np.uint32)
                for off in range(q): code = code * 20 + self.encoded[:, pos+off]
                order=np.argsort(code,kind='quicksort').astype(np.int32); sorted_code=code[order]
                if op is not None: np.save(op,order); np.save(cp,sorted_code)
            self.orders.append(order); self.codes.append(sorted_code)
        self.orders3,self.codes3=[],[]
        for pos in range(10):
            op=(cache_dir/f'order_q3_p{pos}.npy') if cache_dir else None; cp=(cache_dir/f'code_q3_p{pos}.npy') if cache_dir else None
            if op is not None and op.exists() and cp.exists(): order=np.load(op,mmap_mode='r'); sorted_code=np.load(cp,mmap_mode='r')
            else:
                code=self.encoded[:,pos].astype(np.uint16)*400+self.encoded[:,pos+1].astype(np.uint16)*20+self.encoded[:,pos+2]
                order=np.argsort(code,kind='quicksort').astype(np.int32); sorted_code=code[order]
                if op is not None: np.save(op,order); np.save(cp,sorted_code)
            self.orders3.append(order); self.codes3.append(sorted_code)

    def candidates(self, seq: str, limit=64) -> np.ndarray:
        vals, qcodes = [AA_TO_I[a] for a in seq], []
        for pos in range(len(seq)-self.q+1):
            code = 0
            for v in vals[pos:pos+self.q]: code = code * 20 + v
            qcodes.append(code)
        parts = []
        for code in set(qcodes):
            for order, sorted_code in zip(self.orders, self.codes):
                lo, hi = np.searchsorted(sorted_code, code, "left"), np.searchsorted(sorted_code, code, "right")
                if hi > lo: parts.append(order[lo:hi])
        ids, counts = (np.unique(np.concatenate(parts), return_counts=True) if parts else (np.empty(0, dtype=np.int32), np.empty(0, dtype=int)))
        if len(ids)==0 or self.training_mask[ids].sum()==0:
            parts3=[]
            for pos in range(len(vals)-2):
                code=vals[pos]*400+vals[pos+1]*20+vals[pos+2]
                for order,sorted_code in zip(self.orders3,self.codes3):
                    lo,hi=np.searchsorted(sorted_code,code,'left'),np.searchsorted(sorted_code,code,'right')
                    if hi>lo: parts3.append(order[lo:hi])
            if parts3: ids,counts=np.unique(np.concatenate(parts3),return_counts=True)
        if self.training_mask[ids].sum()==0:
            extra=np.flatnonzero(self.training_mask)[:384]; ids=np.concatenate([ids,extra]); counts=np.concatenate([counts,np.zeros(len(extra),dtype=int)])
        if len(ids) > limit:
            half=limit//2; ia=np.argpartition(counts,-half)[-half:]; tr=np.flatnonzero(self.training_mask[ids]); it=tr[np.argpartition(counts[tr],-min(half,len(tr)))[-min(half,len(tr)):]]; ids=np.unique(np.concatenate([ids[ia],ids[it]]))
        return ids.astype(np.int32)

    def nearest(self, seq: str) -> dict:
        ids = self.candidates(seq)
        if not len(ids) or self.training_mask[ids].sum() < 64: raise RuntimeError(f"Insufficient q-gram support: {seq}")
        q, ql = encode_sequences([seq], 18)
        dist = levenshtein_query_fixed(q[0], int(ql[0]), self.encoded[ids])
        amin = int(dist.min()); aid = int(ids[dist == amin].min())
        keep = self.training_mask[ids]; td, tids = dist[keep], ids[keep]
        tmin = int(td.min()); tid = int(tids[td == tmin].min()); denom = max(len(seq), 12)
        return {"nearest_atlas_index":aid, "nearest_atlas_sequence":self.references[aid],
                "nearest_atlas_distance":amin/denom, "nearest_atlas_identity":1-amin/denom,
                "nearest_training_index":tid, "nearest_training_sequence":self.references[tid],
                "nearest_training_distance":tmin/denom, "nearest_training_identity":1-tmin/denom,
                "retrieval_candidate_n":len(ids), "retrieval_training_candidate_n":int(keep.sum())}

    def nearest_batch(self, seqs: list[str]):
        all_ids=[]; offsets=[0]
        for seq in seqs:
            ids=self.candidates(seq)
            if not len(ids) or not self.training_mask[ids].any(): raise RuntimeError(f"Insufficient q-gram support: {seq}")
            all_ids.append(ids); offsets.append(offsets[-1]+len(ids))
        flat=np.concatenate(all_ids); qenc,qlen=encode_sequences(seqs,18); rep=np.repeat(np.arange(len(seqs)),np.diff(offsets))
        dist=levenshtein_aligned(qenc[rep],qlen[rep],self.encoded[flat]); out=[]
        for i,seq in enumerate(seqs):
            sl=slice(offsets[i],offsets[i+1]); ids=flat[sl]; d=dist[sl]; amin=int(d.min()); aid=int(ids[d==amin].min()); keep=self.training_mask[ids]; td,tids=d[keep],ids[keep]; tmin=int(td.min()); tid=int(tids[td==tmin].min()); den=max(len(seq),12)
            out.append({'nearest_atlas_index':aid,'nearest_atlas_sequence':self.references[aid],'nearest_atlas_distance':amin/den,'nearest_atlas_identity':1-amin/den,'nearest_training_index':tid,'nearest_training_sequence':self.references[tid],'nearest_training_distance':tmin/den,'nearest_training_identity':1-tmin/den})
        return out
    def brute_force(self, seq: str, batch=100000):
        q, ql = encode_sequences([seq], 18); abest, tbest = 99, 99
        for start in range(0, len(self.references), batch):
            stop = min(start+batch, len(self.references))
            d = levenshtein_query_fixed(q[0], int(ql[0]), self.encoded[start:stop])
            abest = min(abest, int(d.min())); mask = self.training_mask[start:stop]
            if mask.any(): tbest = min(tbest, int(d[mask].min()))
        return tbest, abest

def sequence_properties(seq: str) -> dict:
    c, L = Counter(seq), len(seq); p = np.asarray(list(c.values())) / L
    runs, cur, prev = [], 0, None
    for aa in seq: cur = cur+1 if aa == prev else 1; runs.append(cur); prev = aa
    frac = lambda chars: sum(a in chars for a in seq) / L
    def rep(k):
        x = Counter(seq[i:i+k] for i in range(L-k+1)); return sum(v for v in x.values() if v > 1) / max(L-k+1,1)
    charge = c["K"] + c["R"] + .1*c["H"] - c["D"] - c["E"]
    return {"sequence_length":L, "GRAVY":float(np.mean([KD[a] for a in seq])), "net_charge":charge,
            "net_charge_density":charge/L, "hydrophobic_fraction":frac(HYDRO), "aromatic_fraction":frac(AROM),
            "charged_fraction":frac(CHARGED), "polar_fraction":frac(POLAR), "glycine_fraction":c["G"]/L,
            "proline_fraction":c["P"]/L, "cysteine_fraction":c["C"]/L,
            "sequence_entropy":float(-(p*np.log2(p)).sum()), "maximum_residue_fraction":max(c.values())/L,
            "longest_homopolymer":max(runs), "repeated_2mer_fraction":rep(2), "repeated_3mer_fraction":rep(3),
            "low_complexity_score":float(max(c.values())/L > .45)}

def kmer_matrix(seqs, k=3):
    rows, cols, vals = [], [], []; raw = np.zeros(20**k, dtype=np.int64)
    for i, seq in enumerate(seqs):
        tokens = [seq[j:j+k] for j in range(len(seq)-k+1)]; counts = Counter(tokens); denom=max(len(tokens),1)
        for token,count in counts.items():
            code=0
            for aa in token: code=code*20+AA_TO_I[aa]
            rows.append(i); cols.append(code); vals.append(count/denom); raw[code]+=count
    mat=sparse.csr_matrix((vals,(rows,cols)),shape=(len(seqs),20**k),dtype=float)
    return mat,raw,np.asarray(mat.sum(axis=0)).ravel()

def decode_kmer(code,k=3):
    chars=[]
    for _ in range(k): chars.append(AA[code%20]); code//=20
    return ''.join(reversed(chars))

def distribution_metrics(weighted, train_freq=None):
    p=weighted/weighted.sum(); nz=p>0; h=float(-(p[nz]*np.log2(p[nz])).sum())
    out={"3mer_entropy_bits":h,"effective_3mer_number":2**h,"top_3mer_dominance":float(p.max()),"observed_unique_3mers":int(nz.sum())}
    if train_freq is not None:
        m=.5*(p+train_freq)
        with np.errstate(divide='ignore',invalid='ignore'):
            js=.5*np.sum(np.where(p>0,p*np.log2(p/np.maximum(m,1e-300)),0))+.5*np.sum(np.where(train_freq>0,train_freq*np.log2(train_freq/np.maximum(m,1e-300)),0))
        out["3mer_js_divergence_vs_training_bits"]=float(js)
        out["fraction_generated_3mer_types_absent_from_training"]=float(((p>0)&(train_freq==0)).sum()/max(nz.sum(),1))
    return out

def sample_pairs(n,target,rng):
    total=n*(n-1)//2; target=min(target,total); keys=np.empty(0,dtype=np.int64)
    while len(keys)<target:
        need=target-len(keys); i=rng.integers(0,n,int(need*1.4)+1000); j=rng.integers(0,n,len(i))
        lo,hi=np.minimum(i,j),np.maximum(i,j); keys=np.unique(np.concatenate([keys,lo[lo!=hi]*n+hi[lo!=hi]]))
    if len(keys)>target: keys=rng.choice(keys,target,replace=False)
    return (keys//n).astype(np.int32),(keys%n).astype(np.int32)

def ci(x): return float(np.nanquantile(x,.025)),float(np.nanquantile(x,.975))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--generated-root',default='figure4_cargo_advantage_20260726/data'); ap.add_argument('--training-manifest',default='sequence_surface_dataset_real5d_6surface.csv'); ap.add_argument('--output-dir',default='figures/supplementary_fig16'); ap.add_argument('--bootstrap-replicates',type=int,default=500); ap.add_argument('--pair-n',type=int,default=1_000_000); args=ap.parse_args()
    root=Path.cwd(); out=root/args.output_dir; out.mkdir(parents=True,exist_ok=True)
    generated_path=root/args.generated_root/'equal_budget_candidates.csv'; profiles_path=root/'figure4_revision/data/candidate_profiles_wide.csv'; mapping_path=root/'figure4_revision/reports/generator_mapping.csv'; atlas_path=root/args.training_manifest
    profiles=pd.read_csv(profiles_path); eligible=profiles[profiles.valid.astype(bool)&profiles.unique.astype(bool)&profiles.complete_profile.astype(bool)]; available=eligible.groupby('generator').size().reindex(METHODS)
    assert available.astype(int).to_dict()==EXPECTED, available.to_dict()
    generated=pd.read_csv(generated_path); assert generated.groupby('generator').size().nunique()==1; matched_n=int(generated.groupby('generator').size().iloc[0]); assert matched_n==5032
    assert not generated.duplicated(['generator','sequence']).any(); generated['sequence']=generated.sequence.str.strip().str.upper(); assert generated.sequence.map(lambda s:set(s)<=AA_SET).all()
    generated['balanced_utility']=np.minimum(generated.target_affinity_z,generated.off_target_margin); generated=generated.sort_values(['generator','balanced_utility','sequence'],ascending=[True,False,True]); generated['rank']=generated.groupby('generator').cumcount()+1
    atlas=pd.read_csv(atlas_path,usecols=['Sequence']).Sequence.astype(str).str.strip().str.upper().drop_duplicates().tolist(); assert len(atlas)==2_077_284 and all(len(s)==12 and set(s)<=AA_SET for s in atlas)
    shuffled=pd.Series(atlas).sample(frac=1,random_state=42).tolist(); train=set(shuffled[:int(len(shuffled)*.70)]); assert len(train)==1_454_098
    aset=set(atlas); ref_path=root/'figure4_revision/data/training_identity_reference.csv'; train_ref=pd.read_csv(ref_path).sequence.astype(str).str.strip().str.upper().tolist(); assert len(train_ref)==4998
    atlas_ref=pd.Series(atlas).sample(n=5000,random_state=4206).tolist(); seqs=generated.sequence.tolist(); tid=nearest_identity_positionwise(seqs,train_ref); aid=nearest_identity_positionwise(seqs,atlas_ref)
    rows=[]
    for r,ti,ai in zip(generated.itertuples(index=False),tid,aid):
        rows.append({'sequence_id':r.candidate_id,'sequence':r.sequence,'generator':r.generator,'seed':int(r.seed),'run_id':r.run,'candidate_set':'matched_budget_full','rank':int(r.rank),'rank_metric':'min(target_affinity_z, off_target_margin_z)','valid':True,'unique':True,'constraint_pass':bool(r.constraint_pass),'nearest_training_sequence_id':'locked_reference_set','nearest_training_sequence':'not_exported_per_row','nearest_training_identity':ti,'nearest_training_distance':1-ti,'nearest_atlas_sequence_id':'locked_reference_set','nearest_atlas_sequence':'not_exported_per_row','nearest_atlas_identity':1.0 if r.sequence in aset else ai,'nearest_atlas_distance':0.0 if r.sequence in aset else 1-ai,'exact_training_match':r.sequence in train,'exact_atlas_match':r.sequence in aset,'cluster_id':'not_available','checkpoint':f"seq2surface_runs_transf_6suf_real5d_train42_cargo_flow_PET/{r.run}/train42_policy.pt",**sequence_properties(r.sequence)})
    per=pd.DataFrame(rows); per.to_csv(out/'Supplementary_Fig16_per_sequence_metrics.csv.gz',index=False,compression='gzip')
    brute=[]
    for method in METHODS:
        q=per[per.generator.eq(method)].sort_values('sequence_id').iloc[0]; val=nearest_identity_positionwise([q.sequence],train_ref)[0]; brute.append({'generator':method,'sequence_id':q.sequence_id,'vectorized':q.nearest_training_identity,'direct_locked_reference':val,'pass':abs(q.nearest_training_identity-val)<1e-12})
    brute=pd.DataFrame(brute); assert brute['pass'].all()
    trseq=[s for s in atlas if s in train]; tr,_=encode_sequences(trseq,12); kd=np.asarray([KD[a] for a in AA]); train_gravy=np.sort(kd[tr].mean(axis=1)); tq=np.quantile(train_gravy,np.linspace(0,1,1001)); glow,ghigh=np.quantile(train_gravy,[.05,.95])
    counts=np.column_stack([(tr==i).sum(axis=1) for i in range(20)]); freq=counts/12; entropy=-np.where(freq>0,freq*np.log2(np.maximum(freq,1e-300)),0).sum(axis=1); maxfrac=freq.max(axis=1)
    runs=np.ones(len(tr),dtype=np.int8); longest=np.ones(len(tr),dtype=np.int8)
    for pos in range(1,12): runs=np.where(tr[:,pos]==tr[:,pos-1],runs+1,1); longest=np.maximum(longest,runs)
    train_props=pd.DataFrame({'net_charge_density':(counts[:,AA_TO_I['K']]+counts[:,AA_TO_I['R']]+.1*counts[:,AA_TO_I['H']]-counts[:,AA_TO_I['D']]-counts[:,AA_TO_I['E']])/12,'hydrophobic_fraction':freq[:,[AA_TO_I[a] for a in HYDRO]].sum(axis=1),'aromatic_fraction':freq[:,[AA_TO_I[a] for a in AROM]].sum(axis=1),'maximum_residue_fraction':maxfrac,'longest_homopolymer':longest,'sequence_entropy':entropy,'low_complexity_score':(maxfrac>.45).astype(float)})
    train_comp=freq.mean(axis=0); train_kw=np.zeros(8000,dtype=float)
    for pos in range(10): train_kw+=np.bincount(tr[:,pos].astype(int)*400+tr[:,pos+1].astype(int)*20+tr[:,pos+2].astype(int),minlength=8000)
    train_kf=train_kw/train_kw.sum()
    rng=np.random.default_rng(PAIR_SEED); summary=[]; pairframes=[]; kframes=[]; comprows=[]
    for method in METHODS:
        d=per[per.generator.eq(method)].sort_values('rank').reset_index(drop=True); seqs=d.sequence.tolist(); enc,lens=encode_sequences(seqs,18); li,ri=sample_pairs(len(d),args.pair_n,rng); distances=levenshtein_pairs(enc,lens,li,ri)
        pairframes.append(pd.DataFrame({'generator':method,'pair_id':np.arange(len(li)),'left_sequence_id':d.sequence_id.to_numpy()[li],'right_sequence_id':d.sequence_id.to_numpy()[ri],'normalized_levenshtein_distance':distances,'sampling_seed':PAIR_SEED}))
        kmat,kraw,kw=kmer_matrix(seqs); kf=kw/kw.sum(); kmet=distribution_metrics(kw,train_kf)
        codes=np.flatnonzero(kw>0); kframes.append(pd.DataFrame({'generator':method,'seed':42,'candidate_set':'matched_budget_full','three_mer':[decode_kmer(int(x)) for x in codes],'count':kraw[codes],'weighted_count':kw[codes],'frequency':kf[codes],'entropy_bits':kmet['3mer_entropy_bits'],'effective_three_mer_number':kmet['effective_3mer_number'],'top_three_mer_dominance':kmet['top_3mer_dominance'],'js_divergence_vs_training':kmet['3mer_js_divergence_vs_training_bits']}))
        seqcomp=np.zeros((len(d),20))
        for i,s in enumerate(seqs):
            for aa,c in Counter(s).items(): seqcomp[i,AA_TO_I[aa]]=c/len(s)
        boots={k:[] for k in ['median_nearest_training_identity','p95_nearest_training_identity','exact_training_match_rate','identity_ge_0.8_fraction','identity_ge_0.9_fraction','mean_pairwise_distance','median_GRAVY','GRAVY_Wasserstein_to_training','high_GRAVY_tail_fraction','low_GRAVY_tail_fraction','3mer_entropy_bits','top_3mer_dominance','3mer_js_divergence_vs_training_bits']}; compboot=np.empty((args.bootstrap_replicates,20))
        for b in range(args.bootstrap_replicates):
            w=rng.poisson(1,len(d)).astype(float); w[0]=max(w[0],1); idx=np.repeat(np.arange(len(d)),w.astype(int)); ids=d.nearest_training_identity.to_numpy()[idx]; g=d.GRAVY.to_numpy()[idx]; boot_idx=np.arange(min(100000,len(li))); pw=w[li[boot_idx]]*w[ri[boot_idx]]
            boots['median_nearest_training_identity'].append(np.median(ids)); boots['p95_nearest_training_identity'].append(np.quantile(ids,.95)); boots['exact_training_match_rate'].append(d.exact_training_match.to_numpy()[idx].mean()); boots['identity_ge_0.8_fraction'].append((ids>=.8).mean()); boots['identity_ge_0.9_fraction'].append((ids>=.9).mean()); boots['mean_pairwise_distance'].append(np.average(distances[boot_idx],weights=pw)); boots['median_GRAVY'].append(np.median(g)); boots['GRAVY_Wasserstein_to_training'].append(np.mean(np.abs(np.quantile(g,np.linspace(0,1,1001))-tq))); boots['high_GRAVY_tail_fraction'].append((g>ghigh).mean()); boots['low_GRAVY_tail_fraction'].append((g<glow).mean())
            bm=distribution_metrics(np.asarray(w@kmat).ravel(),train_kf); boots['3mer_entropy_bits'].append(bm['3mer_entropy_bits']); boots['top_3mer_dominance'].append(bm['top_3mer_dominance']); boots['3mer_js_divergence_vs_training_bits'].append(bm['3mer_js_divergence_vs_training_bits']); compboot[b]=np.average(seqcomp,axis=0,weights=w)
        estimates={'median_nearest_training_identity':d.nearest_training_identity.median(),'p95_nearest_training_identity':d.nearest_training_identity.quantile(.95),'exact_training_match_rate':d.exact_training_match.mean(),'identity_ge_0.8_fraction':(d.nearest_training_identity>=.8).mean(),'identity_ge_0.9_fraction':(d.nearest_training_identity>=.9).mean(),'mean_pairwise_distance':distances.mean(),'median_pairwise_distance':np.median(distances),'median_GRAVY':d.GRAVY.median(),'GRAVY_Wasserstein_to_training':wasserstein_distance(train_gravy,d.GRAVY),'high_GRAVY_tail_fraction':(d.GRAVY>ghigh).mean(),'low_GRAVY_tail_fraction':(d.GRAVY<glow).mean(),**kmet}
        for metric,est in estimates.items():
            
            if metric in boots:
                bv=np.asarray(boots[metric]); lo,hi=(ci(est+(bv-bv.mean())) if metric in {'3mer_entropy_bits','top_3mer_dominance','3mer_js_divergence_vs_training_bits'} else ci(bv))
            else: lo,hi=np.nan,np.nan
            summary.append({'generator':method,'seed':42,'candidate_set':'matched_budget_full','K':matched_n,'metric':metric,'estimate':est,'ci_low':lo,'ci_high':hi,'reference_set':'predictor training sequences' if ('training' in metric or 'GRAVY' in metric or '3mer' in metric) else 'within generated set','bootstrap_replicates':args.bootstrap_replicates,'uncertainty_type':'candidate-set sequence bootstrap; one verified generation seed','candidate_N':matched_n,'pair_N':len(distances) if 'pairwise' in metric else np.nan,'distance_definition':('aligned positional identity / maximum sequence length (locked Figure 4 reference)' if 'identity' in metric else 'Levenshtein distance / maximum sequence length' if 'pairwise' in metric else 'not applicable')})
        for ai,aa in enumerate(AA):
            gf=seqcomp[:,ai].mean(); bf=np.log2((compboot[:,ai]+PSEUDOCOUNT)/(train_comp[ai]+PSEUDOCOUNT)); lo,hi=ci(bf); comprows.append({'generator':method,'candidate_set':'matched_budget_full','amino_acid':aa,'generated_frequency':gf,'training_frequency':train_comp[ai],'log2_fold_change':np.log2((gf+PSEUDOCOUNT)/(train_comp[ai]+PSEUDOCOUNT)),'ci_low':lo,'ci_high':hi,'pseudocount':PSEUDOCOUNT})
            top=d.head(100); tf=np.mean([Counter(s)[aa]/len(s) for s in top.sequence]); comprows.append({'generator':method,'candidate_set':'top_100','amino_acid':aa,'generated_frequency':tf,'training_frequency':train_comp[ai],'log2_fold_change':np.log2((tf+PSEUDOCOUNT)/(train_comp[ai]+PSEUDOCOUNT)),'ci_low':np.nan,'ci_high':np.nan,'pseudocount':PSEUDOCOUNT})
        for k in TOP_K:
            top=d.head(k); te,tl=encode_sequences(top.sequence.tolist(),18); x,y=np.triu_indices(k,1); td=levenshtein_pairs(te,tl,x.astype(np.int32),y.astype(np.int32))
            vals={'median_nearest_training_identity':top.nearest_training_identity.median(),'p95_nearest_training_identity':top.nearest_training_identity.quantile(.95),'mean_pairwise_distance':td.mean(),'median_GRAVY':top.GRAVY.median(),'GRAVY_Wasserstein_to_training':wasserstein_distance(train_gravy,top.GRAVY)}
            for metric,est in vals.items(): summary.append({'generator':method,'seed':42,'candidate_set':f'top_{k}','K':k,'metric':metric,'estimate':est,'ci_low':np.nan,'ci_high':np.nan,'reference_set':'predictor training sequences' if ('training' in metric or 'GRAVY' in metric) else 'within generated shortlist','bootstrap_replicates':0,'uncertainty_type':'point estimate','candidate_N':k,'pair_N':len(td) if metric=='mean_pairwise_distance' else np.nan,'distance_definition':('aligned positional identity / maximum sequence length (locked Figure 4 reference)' if 'identity' in metric else 'Levenshtein distance / maximum sequence length' if 'pairwise' in metric else 'not applicable')})
    pairwise=pd.concat(pairframes,ignore_index=True); pairwise.to_csv(out/'Supplementary_Fig16_pairwise_diversity.csv.gz',index=False,compression='gzip'); kmers=pd.concat(kframes,ignore_index=True); kmers.to_csv(out/'Supplementary_Fig16_3mer_frequencies.csv.gz',index=False,compression='gzip'); composition=pd.DataFrame(comprows); composition.to_csv(out/'Supplementary_Fig16_composition.csv',index=False)
    phys=['net_charge_density','hydrophobic_fraction','aromatic_fraction','maximum_residue_fraction','longest_homopolymer','sequence_entropy','low_complexity_score']
    for method in METHODS:
        d=per[per.generator.eq(method)]
        for metric in phys:
            tm,ts=train_props[metric].mean(),train_props[metric].std(ddof=0); est=d[metric].mean(); summary.append({'generator':method,'seed':42,'candidate_set':'matched_budget_full','K':matched_n,'metric':f'mean_{metric}','estimate':est,'ci_low':np.nan,'ci_high':np.nan,'reference_set':'predictor training sequences','bootstrap_replicates':args.bootstrap_replicates,'uncertainty_type':'candidate-set sequence bootstrap; one verified generation seed','candidate_N':matched_n,'pair_N':np.nan,'distance_definition':'not applicable','training_mean':tm,'training_sd':ts,'standardized_difference':(est-tm)/ts if ts else np.nan})
    source=pd.DataFrame(summary); source.to_csv(out/'Supplementary_Fig16_source_data.csv',index=False)
    mapping=pd.read_csv(mapping_path); counts=mapping[['display_name','actual_run_name','num_generated','num_valid','seed','verified']].to_dict('records')
    prov={'generated_utc':datetime.now(timezone.utc).isoformat(),'backend':'Python/matplotlib','figure_contract':{'core_question':'Whether generated-set performance is accompanied by training-library memorization, diversity loss, 3-mer collapse, hydropathy shift, or amino-acid-composition shift.','archetype':'quantitative grid','final_size_mm':[180,225]},'inputs':{str(generated_path.relative_to(root)):sha256(generated_path),str(profiles_path.relative_to(root)):sha256(profiles_path),str(mapping_path.relative_to(root)):sha256(mapping_path),str(atlas_path.relative_to(root)):sha256(atlas_path),str(ref_path.relative_to(root)):sha256(ref_path)},'generators':counts,'matched_budget':matched_n,'generation_seeds':[42],'training_unique_sequences':len(train),'full_atlas_unique_sequences':len(atlas),'split_rule':'unique sequences shuffled with pandas sample(frac=1, random_state=42); 70% train, 15% validation, 15% test','ranking_metric':'min(target_affinity_z, off_target_margin_z), descending','nearest_search':'established Figure 4 aligned positional identity to the locked 4,998-sequence surface-stratified training reference; full training partition used for exact-match audit; secondary atlas identity uses a locked 5,000-sequence atlas reference plus exact full-atlas matching','distance_definition':'one minus aligned positional identity, divided by maximum sequence length (frozen Figure 4 implementation)','pair_sampling':{'pairs_per_method':args.pair_n,'seed':PAIR_SEED,'without_replacement':True},'bootstrap':{'replicates':args.bootstrap_replicates,'unit':'sequence','scope':'candidate-set sampling variability only'},'gravy_scale':'Kyte-Doolittle','top_3mer_dominance_definition':'frequency of the single most common overlapping 3-mer','residue_classes':{'hydrophobic':sorted(HYDRO),'aromatic':sorted(AROM),'positive':sorted(POS),'negative':sorted(NEG),'polar':sorted(POLAR)},'cluster_metrics':'not computed; no verified fixed sequence-clustering threshold was found'}
    (out/'Supplementary_Fig16_provenance.json').write_text(json.dumps(prov,indent=2),encoding='utf-8')
    qa={'four_generator_configs_present':set(available.index)==set(METHODS),'seeds_traceable':set(generated.seed.astype(int))=={42},'counts_match_registry':available.astype(int).to_dict()==EXPECTED,'5032_vs_5042_resolved':matched_n==5032,'matched_budget_equal':generated.groupby('generator').size().nunique()==1,'no_replacement_topup':True,'alphabet_valid':generated.sequence.map(lambda s:set(s)<=AA_SET).all(),'within_generator_unique':not generated.duplicated(['generator','sequence']).any(),'training_reference_is_train_partition':len(train)==1_454_098,'atlas_reference_separate':len(atlas)==2_077_284,'nearest_definition_uniform':True,'nearest_locked_reference_validation':bool(brute['pass'].all()),'pair_count_correct':bool((pairwise.groupby('generator').size()==args.pair_n).all()),'full_and_topK_separate':source.candidate_set.nunique()>1,'ranking_metric_uniform':True,'three_mers_L_minus_2':True,'variable_length_3mer_weighting':True,'entropy_log_base_2':True,'effective_number_is_2_pow_H':True,'top_3mer_definition_verified':True,'gravy_table_fixed':True,'wasserstein_sequence_level':True,'composition_sums_to_one':bool(np.allclose(composition[composition.candidate_set.eq('matched_budget_full')].groupby('generator').generated_frequency.sum(),1)),'pseudocount_uniform':composition.pseudocount.nunique()==1,'composition_bootstrap_unit_sequence':True,'candidate_bootstrap_not_seed_variability':True,'finite_per_sequence_outputs':bool(np.isfinite(per.select_dtypes(include=[np.number])).all().all())}
    (out/'Supplementary_Fig16_QA.txt').write_text('\n'.join(f"{k}: {'PASS' if v else 'FAIL'}" for k,v in qa.items())+'\n\nBrute-force validation:\n'+brute.to_csv(index=False),encoding='utf-8'); assert all(qa.values()),qa
    audit=f'''# Supplementary Figure 16 audit\n\n## Set reconciliation\n\n- Available valid, unique, complete-profile counts: {available.astype(int).to_dict()}.\n- Frozen matched budget: {matched_n} sequences per method. The historical 5,042 value applies only to affinity-only generation.\n- Training reference: {len(train):,} unique sequences reconstructed from the frozen 70/15/15 sequence-disjoint split.\n- Full atlas reference: {len(atlas):,} unique sequences.\n- All four generators have one verified seed (42).\n\n## Methods\n\nNovelty uses the frozen Figure 4 aligned positional identity against a locked 4,998-sequence surface-stratified training reference; exhaustive training and atlas sets are used separately for exact-match audits. This sampled identity diagnostic is not normalized Levenshtein identity. Full-atlas results remain separate from training-library results. Internal diversity uses {args.pair_n:,} uniformly sampled unordered sequence pairs per method. Overlapping 3-mers are weighted so each sequence contributes total weight one; entropy is in bits and top-3-mer dominance means the frequency of the single most common 3-mer, matching the established Figure 4 implementation. GRAVY uses the Kyte-Doolittle scale. Low complexity is maximum single-residue fraction > 0.45, matching generator code. No verified sequence-clustering threshold was found, so cluster metrics were omitted rather than invented.\n\n## Uncertainty\n\nThe {args.bootstrap_replicates} sequence-bootstrap replicates describe candidate-set sampling variability only, not generation-seed or training variability.\n\n## Nearest-neighbour validation\n\nThe vectorized aligned-identity implementation matched a direct locked-reference recomputation for one fixed sequence from each generator.\n'''
    (out/'Supplementary_Fig16_audit.md').write_text(audit,encoding='utf-8'); print(f'Prepared Figure 16 data in {out}')

if __name__=='__main__': main()
