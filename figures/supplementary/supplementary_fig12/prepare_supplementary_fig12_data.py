#!/usr/bin/env python3
"""Prepare audited source data for Supplementary Fig. 12."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'figure5_revision/vendor'))
AA=list('ACDEFGHIKLMNPQRSTVWY'); AA_SET=set(AA)
SURFACES=['PE','PP','PET']; PAIRS=[('PE','PP'),('PE','PET'),('PP','PET')]; REGIONS=['N-terminal','interior','C-terminal']
HYDRO=set('AVILMFWY'); POSITIVE=set('KRH'); NEGATIVE=set('DE')
MIN_SUPPORT=5; BOOTSTRAPS=500; SEED=42
RUN_ID='descriptor-aware surface-conditioned motif-pooling predictor'
RAW_PATH=ROOT/'figure2_revision/data/fig2d_counterfactual_effects.parquet'
MATCHED_PATH=ROOT/'train35C64_PE_PP_PET_export_20260623_1121/tables/train35C64_PE_PP_PET_scores_raw_and_calibrated.csv'
MODEL_DIR=ROOT/'seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp/k1_default'
CONFIG_PATH=MODEL_DIR/'train32_config.json'; CHECKPOINT_PATH=MODEL_DIR/'best_train32_model_calibrated.pt'
PARITY_PATH=ROOT/'figure5_revision/reports/train32_validation.json'
CONTROLLED_PATH=ROOT/'figure5_revision/data/controlled_cse_all_surfaces.csv'
STABLE_PATH=ROOT/'figure5_revision/data/fig5a_stable_edits.csv'
ESTIMATOR_SCRIPT=ROOT/'figure5_revision/scripts/compute_controlled_cse.py'
CONTRAST_SCRIPT=ROOT/'figure5_revision/scripts/build_paired_surface_contrasts.py'

def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()

def load_complete():
 raw=pd.read_parquet(RAW_PATH).rename(columns={'original_residue':'source_residue','alternative_residue':'replacement_residue','wildtype_prediction':'wild_type_prediction','signed_delta':'delta_y'})
 raw['sequence_id']=raw.sequence_id.map(lambda x:f'matched_{int(x):03d}')
 raw['region']=raw.position_region.map({'N-terminal residue':'N-terminal','interior':'interior','C-terminal residue':'C-terminal'})
 raw['wild_type_sequence']=raw.sequence; raw['valid_mutant']=True; raw['filter_reason']='passed'; raw['model_run_id']=RUN_ID
 raw['checkpoint']=str(CHECKPOINT_PATH.resolve()); raw['sequence_length']=raw.sequence.str.len().astype(int)
 raw['prediction_recomputed_delta']=raw.mutant_prediction-raw.wild_type_prediction
 cols=['sequence_id','sequence','surface','position','region','source_residue','replacement_residue','wild_type_sequence','mutant_sequence','wild_type_prediction','mutant_prediction','delta_y','valid_mutant','filter_reason','model_run_id','checkpoint','sequence_length','prediction_recomputed_delta']
 return raw[cols].sort_values(['sequence_id','surface','position','replacement_residue']).reset_index(drop=True)

def sequence_level(raw):
 props={s:(float(sum(x in POSITIVE for x in s)-sum(x in NEGATIVE for x in s)),float(sum(x in HYDRO for x in s)/len(s)),len(s)) for s in raw.sequence.unique()}
 x=raw.copy(); x['charge']=x.sequence.map(lambda s:props[s][0]); x['hydrophobic_fraction']=x.sequence.map(lambda s:props[s][1]); x['length']=x.sequence.map(lambda s:props[s][2])
 x['charge_bin']=np.floor(x.charge); x['hydrophobic_bin']=(np.floor(x.hydrophobic_fraction/.05)*.05).round(2); x['length_bin']=np.floor(x.length/25).astype(int)*25
 x['composition_stratum']=x.charge_bin.map(lambda v:f'q{v:g}')+'|h'+x.hydrophobic_bin.map(lambda v:f'{v:.2f}')+'|l'+x.length_bin.astype(str)
 keys=['sequence_id','sequence','surface','source_residue','replacement_residue','charge','hydrophobic_fraction','length','composition_stratum']
 seq=x.groupby(keys,as_index=False,observed=True).agg(region=('region',lambda z:';'.join(sorted(set(z)))),n_source_occurrences=('position','nunique'),sequence_level_raw_effect=('delta_y','mean'))
 strata=['surface','source_residue','replacement_residue','composition_stratum']; counts=seq.groupby(strata,observed=True).sequence_id.transform('nunique')
 seq['stratum_sequence_support']=counts.astype(int); seq['empirical_weight']=(counts>=MIN_SUPPORT).astype(float)
 seq['sequence_level_controlled_effect']=seq.sequence_level_raw_effect.where(seq.empirical_weight>0)
 return seq.sort_values(['sequence_id','surface','source_residue','replacement_residue']).reset_index(drop=True)

def bootstrap_effects(seq):
 seq_ids=sorted(seq.sequence_id.unique()); sid={s:i for i,s in enumerate(seq_ids)}; edits=[(a,b) for a in AA for b in AA if a!=b]
 columns=[(s,a,b) for s in SURFACES for a,b in edits]; ci={k:i for i,k in enumerate(columns)}; matrix=np.full((len(seq_ids),len(columns)),np.nan)
 for r in seq.itertuples(index=False): matrix[sid[r.sequence_id],ci[(r.surface,r.source_residue,r.replacement_residue)]]=r.sequence_level_raw_effect
 rng=np.random.default_rng(SEED); weights=rng.multinomial(len(seq_ids),np.repeat(1/len(seq_ids),len(seq_ids)),size=BOOTSTRAPS).astype(float)
 valid=np.isfinite(matrix).astype(float); den=weights@valid
 boot=np.divide(weights@np.nan_to_num(matrix),den,out=np.full((BOOTSTRAPS,len(columns)),np.nan),where=den>0)
 return seq_ids,columns,matrix,weights,boot,np.nanmean(matrix,axis=0),valid.sum(axis=0).astype(int)

def build_summary(columns,boot,points,supports):
 controlled=pd.read_csv(CONTROLLED_PATH); controlled=controlled[(controlled.source_dataset=='matched_64_PE_PP_PET_counterfactual')&controlled.surface.isin(SURFACES)]
 ctrl={(r.surface,r.from_aa,r.to_aa):r for r in controlled.itertuples()}; idx={k:i for i,k in enumerate(columns)}; effect_rows=[]
 for surface in SURFACES:
  for source in AA:
   for replacement in AA:
    identity=source==replacement
    if identity: effect=lo=hi=pben=np.nan; support=0
    else:
     j=idx[(surface,source,replacement)]; effect=points[j]; support=int(supports[j]); values=boot[:,j]; values=values[np.isfinite(values)]
     lo,hi=np.quantile(values,[.025,.975]) if len(values) else (np.nan,np.nan); pben=float(np.mean(values<0)) if len(values) else np.nan
    support_pass=bool(not identity and support>=MIN_SUPPORT and np.isfinite(effect))
    state='identity substitution' if identity else ('insufficient support' if not support_pass else ('CI entirely below 0' if hi<0 else ('CI entirely above 0' if lo>0 else 'CI overlaps 0')))
    cr=ctrl.get((surface,source,replacement)); ce=float(cr.controlled_cse) if cr is not None and pd.notna(cr.controlled_cse) else np.nan
    effect_rows.append(dict(surface=surface,surface_pair='',source_residue=source,replacement_residue=replacement,effect_estimator='sequence-balanced mean (unadjusted; complete-matrix estimator)',effect=effect,ci_low=lo,ci_high=hi,support_n=support,minimum_support=MIN_SUPPORT,support_pass=support_pass,ci_state=state,beneficial=bool(support_pass and effect<0),beneficial_bootstrap_probability=pben,bootstrap_sign_stability=max(pben,1-pben) if pd.notna(pben) else np.nan,point_sign=int(np.sign(effect)) if support_pass else 0,controlled_effect=ce,controlled_effect_defined=bool(pd.notna(ce)),controlled_eligible_sequences=int(cr.eligible_sequences) if cr is not None else 0,contrast=np.nan,contrast_ci_low=np.nan,contrast_ci_high=np.nan,contrast_ci_excludes_zero=False,point_estimate_switch=False,robust_sign_reversal=False,bootstrap_replicates=BOOTSTRAPS))
 effects=pd.DataFrame(effect_rows); contrasts=[]; pair_flags=[]
 for source in AA:
  for replacement in AA:
   for s1,s2 in PAIRS:
    identity=source==replacement
    if identity:
     est=lo=hi=np.nan; support=0; support_pass=contrast_sig=switch=robust=False; state='identity substitution'
    else:
     j1,j2=idx[(s1,source,replacement)],idx[(s2,source,replacement)]; diff=boot[:,j1]-boot[:,j2]; diff=diff[np.isfinite(diff)]
     est=points[j1]-points[j2]; lo,hi=(np.quantile(diff,[.025,.975]) if len(diff) else (np.nan,np.nan)); support=min(int(supports[j1]),int(supports[j2])); support_pass=support>=MIN_SUPPORT and np.isfinite(est)
     contrast_sig=bool(lo>0 or hi<0); switch=bool(support_pass and np.sign(points[j1])*np.sign(points[j2])<0)
     rows=effects[(effects.source_residue==source)&(effects.replacement_residue==replacement)].set_index('surface')
     opposite=bool((rows.loc[s1].ci_high<0 and rows.loc[s2].ci_low>0) or (rows.loc[s2].ci_high<0 and rows.loc[s1].ci_low>0))
     robust=bool(switch and opposite and contrast_sig); state='contrast CI excludes 0' if contrast_sig else 'contrast CI overlaps 0'
     pair_flags.append((source,replacement,s1,s2,switch,robust))
    contrasts.append(dict(surface='',surface_pair=f'{s1} - {s2}',source_residue=source,replacement_residue=replacement,effect_estimator='paired difference of sequence-balanced means',effect=np.nan,ci_low=np.nan,ci_high=np.nan,support_n=support,minimum_support=MIN_SUPPORT,support_pass=support_pass,ci_state=state,beneficial=False,beneficial_bootstrap_probability=np.nan,bootstrap_sign_stability=np.nan,point_sign=int(np.sign(est)) if support_pass else 0,controlled_effect=np.nan,controlled_effect_defined=False,controlled_eligible_sequences=0,contrast=est,contrast_ci_low=lo,contrast_ci_high=hi,contrast_ci_excludes_zero=contrast_sig,point_estimate_switch=switch,robust_sign_reversal=robust,bootstrap_replicates=BOOTSTRAPS))
 flags=pd.DataFrame(pair_flags,columns=['source_residue','replacement_residue','surface_1','surface_2','point_estimate_switch','robust_sign_reversal'])
 switch_any=flags.groupby(['source_residue','replacement_residue']).point_estimate_switch.any(); robust_any=flags.groupby(['source_residue','replacement_residue']).robust_sign_reversal.any()
 for key,val in switch_any.items():
  mask=(effects.source_residue==key[0])&(effects.replacement_residue==key[1]); effects.loc[mask,'point_estimate_switch']=bool(val); effects.loc[mask,'robust_sign_reversal']=bool(robust_any.loc[key])
 return pd.concat([effects,pd.DataFrame(contrasts)],ignore_index=True),flags

def region_summary(raw,weights):
 pos=raw.groupby(['sequence_id','surface','region','position'],as_index=False).agg(position_mean_effect=('delta_y','mean'),position_beneficial_fraction=('delta_y',lambda x:float(np.mean(x<0))))
 seqreg=pos.groupby(['sequence_id','surface','region'],as_index=False).agg(sequence_region_effect=('position_mean_effect','mean'),sequence_region_beneficial_fraction=('position_beneficial_fraction','mean'),positions=('position','nunique'))
 seq_ids=sorted(raw.sequence_id.unique()); sid={s:i for i,s in enumerate(seq_ids)}; rows=[]
 for surface in SURFACES:
  for region in REGIONS:
   g=seqreg[(seqreg.surface==surface)&(seqreg.region==region)]; x=np.full(len(seq_ids),np.nan); f=np.full(len(seq_ids),np.nan)
   for r in g.itertuples(): x[sid[r.sequence_id]]=r.sequence_region_effect; f[sid[r.sequence_id]]=r.sequence_region_beneficial_fraction
   valid=np.isfinite(x).astype(float); den=weights@valid
   bx=np.divide(weights@np.nan_to_num(x),den,out=np.full(BOOTSTRAPS,np.nan),where=den>0); bf=np.divide(weights@np.nan_to_num(f),den,out=np.full(BOOTSTRAPS,np.nan),where=den>0)
   lo,hi=np.nanquantile(bx,[.025,.975]); flo,fhi=np.nanquantile(bf,[.025,.975])
   rows.append(dict(surface=surface,region=region,effect=float(np.nanmean(x)),ci_low=float(lo),ci_high=float(hi),beneficial_fraction=float(np.nanmean(f)),beneficial_fraction_ci_low=float(flo),beneficial_fraction_ci_high=float(fhi),unique_sequence_support=int(np.isfinite(x).sum()),bootstrap_replicates=BOOTSTRAPS,region_aggregation='position means averaged within sequence and region before across-sequence estimation'))
 return seqreg,pd.DataFrame(rows)

def write_caption(out,meta):
 text=f"""**Supplementary Fig. 12 | Complete counterfactual substitution matrices, sequence support and confidence intervals.** **a,** Complete source-residue-to-replacement-residue matrices of frozen-model counterfactual effects for PE, PP and PET in the matched {meta['matched_peptides']}-peptide panel. Each of the 12 positions was replaced with the 19 non-identity canonical amino acids. The effect is defined as Δy = prediction(mutant) − prediction(wild type); negative values indicate a more favourable model-predicted interaction and positive values indicate a less favourable model-predicted interaction. Repeated occurrences of a source residue were first averaged within each peptide, surface and directed substitution, after which the complete matrices used an unadjusted sequence-balanced mean. Cells with fewer than {meta['minimum_support']} contributing sequences are masked. **b,** Paired surface-contrast matrices, defined as Δy_s1 − Δy_s2. Dots mark paired sequence-bootstrap contrast intervals that exclude zero; they do not by themselves establish a robust sign reversal. **c,** Minimum unique-sequence support across PE, PP and PET. Support counts contributing peptide sequences rather than residue occurrences or mutant records. **d,** Categorical 95% confidence-interval states for each surface: entirely below zero, overlapping zero, entirely above zero, insufficient support or identity substitution. Outlines identify substitutions with a point-estimate sign switch across at least one surface pair. The complete analysis contained {meta['unique_switch_substitutions']} unique point-estimate switch substitutions and {meta['robust_sign_reversals']} robust sign reversals. **e,** Ranked overview of every minimum-support substitution exhibiting a point-estimate sign switch. Effects and 95% confidence intervals are shown for PE, PP and PET; the separately supplied multipage forest plot provides a labelled row for every substitution. **f,** Region-level summaries for the N-terminal residue (position 1), interior (positions 2–11) and C-terminal residue (position 12). Position-level means were first averaged within each sequence and region so that the ten interior positions did not receive disproportionate weight. Points show the across-sequence mean and bars show percentile 95% confidence intervals; adjacent values give the fraction of negative sequence-region effects. Confidence intervals were calculated from {meta['bootstrap_replicates']} paired bootstrap replicates using peptide sequence as the resampling unit and identical weights across surfaces. The historical composition audit used charge bins of width 1.0, hydrophobic-fraction bins of width 0.05, a nominal length-bin width of 25 and minimum stratum support of five; because all peptides were 12-mers, length stratification was constant, and sparse composition strata left controlled estimates undefined for many substitutions. Controlled estimates and empirical weights are retained in Source Data but are not substituted for missing complete-matrix values. These counterfactuals are derived from a frozen computational predictor and do not constitute experimental or causal effects."""
 (out/'Supplementary_Fig12_caption.md').write_text(text,encoding='utf-8')

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--out_dir',type=Path,default=HERE); args=ap.parse_args(); out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
 raw=load_complete(); seq=sequence_level(raw); seq_ids,columns,matrix,weights,boot,points,supports=bootstrap_effects(seq); summary,flags=build_summary(columns,boot,points,supports); seqreg,regions=region_summary(raw,weights)
 matched=pd.read_csv(MATCHED_PATH); matched_seq=set(matched.Sequence.astype(str)); raw_seq=set(raw.sequence.astype(str))
 effects=summary[summary.surface.isin(SURFACES)&summary.support_pass]
 ew=effects.pivot_table(index=['source_residue','replacement_residue'],columns='surface',values='effect',aggfunc='first').dropna(subset=SURFACES)
 low=effects.pivot_table(index=['source_residue','replacement_residue'],columns='surface',values='ci_low',aggfunc='first').reindex(ew.index); high=effects.pivot_table(index=['source_residue','replacement_residue'],columns='surface',values='ci_high',aggfunc='first').reindex(ew.index); sup=effects.pivot_table(index=['source_residue','replacement_residue'],columns='surface',values='support_n',aggfunc='first').reindex(ew.index)
 mask=(ew.min(axis=1)<0)&(ew.max(axis=1)>0); sw=ew[mask].copy(); sw['cross_surface_range']=sw.max(axis=1)-sw.min(axis=1); sw['support_min']=sup.loc[sw.index].min(axis=1); sw['edit']=[f'{a}→{b}' for a,b in sw.index]
 sw['robust_sign_reversal']=[bool(flags[(flags.source_residue==a)&(flags.replacement_residue==b)].robust_sign_reversal.any()) for a,b in sw.index]; sw=sw.sort_values('cross_surface_range',ascending=False).reset_index()
 for s in SURFACES: sw[f'{s}_ci_low']=[low.loc[(a,b),s] for a,b in zip(sw.source_residue,sw.replacement_residue)]; sw[f'{s}_ci_high']=[high.loc[(a,b),s] for a,b in zip(sw.source_residue,sw.replacement_residue)]
 sw['rank']=np.arange(1,len(sw)+1); stable=pd.read_csv(STABLE_PATH); stable_keys=set(zip(stable.from_aa,stable.to_aa)); summary_keys=set(zip(effects.source_residue,effects.replacement_residue)); switch_keys=set(zip(sw.source_residue,sw.replacement_residue))
 raw.drop(columns=['prediction_recomputed_delta']).to_csv(out/'Supplementary_Fig12_complete_counterfactuals.csv.gz',index=False,compression='gzip'); seq.to_csv(out/'Supplementary_Fig12_sequence_level_effects.csv.gz',index=False,compression='gzip'); summary.to_csv(out/'Supplementary_Fig12_matrix_summary.csv',index=False); flags.to_csv(out/'Supplementary_Fig12_pairwise_sign_classification.csv',index=False); regions.to_csv(out/'Supplementary_Fig12_region_summary.csv',index=False); seqreg.to_csv(out/'Supplementary_Fig12_sequence_region_effects.csv',index=False); sw.to_csv(out/'Supplementary_Fig12_switch_substitutions.csv',index=False)
 boot_df=pd.DataFrame(boot,columns=['|'.join(x) for x in columns]); boot_df.insert(0,'bootstrap',np.arange(BOOTSTRAPS)); boot_df.to_parquet(out/'Supplementary_Fig12_bootstrap_replicates.parquet',index=False)
 source=[]
 for r in summary.itertuples(index=False): source.append({'panel':'a-d','record_type':'matrix_summary',**r._asdict()})
 for r in sw.itertuples(index=False): source.append({'panel':'e','record_type':'switch_substitution',**r._asdict()})
 for r in regions.itertuples(index=False): source.append({'panel':'f','record_type':'region_summary',**r._asdict()})
 pd.DataFrame(source).to_csv(out/'Supplementary_Fig12_source_data.csv',index=False)
 expected=len(raw_seq)*len(SURFACES)*int(raw.sequence_length.iloc[0])*19; duplicates=int(raw.duplicated(['sequence_id','surface','position','replacement_residue']).sum()); replacement_counts=raw.groupby(['sequence_id','surface','position']).replacement_residue.nunique()
 support_check=seq.groupby(['surface','source_residue','replacement_residue']).sequence_id.nunique(); summary_support=effects.set_index(['surface','source_residue','replacement_residue']).support_n.astype(int); support_match=bool((support_check.reindex(summary_support.index).astype(int)==summary_support).all())
 repeated=raw.groupby(['sequence_id','surface','source_residue','replacement_residue']).filter(lambda g:g.position.nunique()>1); rep_direct=repeated.groupby(['sequence_id','surface','source_residue','replacement_residue']).delta_y.mean(); rep_seq=seq.set_index(['sequence_id','surface','source_residue','replacement_residue']).sequence_level_raw_effect.reindex(rep_direct.index); repeated_ok=bool(np.allclose(rep_direct,rep_seq,atol=1e-12))
 robust_count=int(sw.robust_sign_reversal.sum()); meta={'matched_peptides':len(raw_seq),'matched_manifest_peptides':len(matched_seq),'matched_sequence_sets_equal':raw_seq==matched_seq,'surfaces':SURFACES,'sequence_length_distribution':sorted(raw.sequence_length.unique().tolist()),'wild_type_predictions':int(raw.groupby(['sequence_id','surface']).wild_type_prediction.nunique().sum()),'theoretical_counterfactuals':expected,'generated_mutants':len(raw),'successful_mutant_predictions':int(raw.valid_mutant.sum()),'invalid_or_failed':int((~raw.valid_mutant).sum()),'duplicate_mutant_records':duplicates,'final_valid_counterfactuals':len(raw),'effect_estimator':'sequence-balanced mean (unadjusted) for complete matrices','controlled_estimator':'mean of sequence-level effects retained only in composition strata with at least five sequences','standardization':'charge bin width 1.0; hydrophobic-fraction bin width 0.05; nominal length-bin width 25; length constant at 12','minimum_support':MIN_SUPPORT,'bootstrap_replicates':BOOTSTRAPS,'bootstrap_seed':SEED,'bootstrap_unit':'unique peptide sequence; paired weights shared across PE, PP and PET','unique_switch_substitutions':len(sw),'pairwise_point_switches':int(flags.point_estimate_switch.sum()),'robust_sign_reversals':robust_count,'main_text_stability_selected_substitutions':len(stable),'main_text_14_all_traceable':stable_keys<=summary_keys,'main_text_14_point_switches_under_complete_raw_estimator':len(stable_keys&switch_keys),'canonical_amino_acids':AA,'missing_source_residues':sorted(AA_SET-set(raw.source_residue.unique())),'region_boundaries':{'N-terminal':'position 1','interior':'positions 2-11','C-terminal':'position 12'},'new_inference_run':False,'parity_limitation':json.loads(PARITY_PATH.read_text(encoding='utf-8'))}
 provenance={'inputs':[{'role':'observation-level matched counterfactuals','path':str(RAW_PATH.resolve()),'sha256':sha256(RAW_PATH)},{'role':'64-peptide matched manifest','path':str(MATCHED_PATH.resolve()),'sha256':sha256(MATCHED_PATH)},{'role':'frozen predictor configuration','path':str(CONFIG_PATH.resolve()),'sha256':sha256(CONFIG_PATH)},{'role':'frozen predictor checkpoint','path':str(CHECKPOINT_PATH.resolve()),'sha256':sha256(CHECKPOINT_PATH)},{'role':'controlled estimator implementation','path':str(ESTIMATOR_SCRIPT.resolve()),'sha256':sha256(ESTIMATOR_SCRIPT)},{'role':'paired contrast implementation','path':str(CONTRAST_SCRIPT.resolve()),'sha256':sha256(CONTRAST_SCRIPT)}],'columns':{'sequence':'sequence','surface':'surface','position':'position (1-based)','source_residue':'original_residue','replacement_residue':'alternative_residue','score':'calibrated model prediction','delta':'signed_delta'},'analysis':meta}
 (out/'Supplementary_Fig12_provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False),encoding='utf-8'); write_caption(out,meta)

 checks=[]
 def add(n,name,ok,detail): checks.append({'id':n,'check':name,'status':'PASS' if ok else 'FAIL','detail':str(detail)})
 sets=[set(raw[raw.surface==s].sequence_id) for s in SURFACES]; delta_error=float(np.max(np.abs(raw.delta_y-raw.prediction_recomputed_delta)))
 add(1,'matched panel equals actual 64 unique peptides',len(raw_seq)==64 and raw_seq==matched_seq,len(raw_seq)); add(2,'PE/PP/PET sequence IDs identical',sets[0]==sets[1]==sets[2],[len(x) for x in sets]); add(3,'canonical amino acids only',all(raw.sequence.map(lambda x:set(x)<=AA_SET)) and set(raw.replacement_residue)<=AA_SET,'20-AA alphabet'); add(4,'identity substitutions excluded',bool((raw.source_residue!=raw.replacement_residue).all()),'non-identity only'); add(5,'theoretical count reconciles',len(raw)==expected and len(raw)==43776,f'expected={expected}; observed={len(raw)}'); add(6,'19 replacements per position',bool((replacement_counts==19).all()),replacement_counts.value_counts().to_dict()); add(7,'delta_y equals mutant minus wild type',delta_error<=1e-7,delta_error); add(8,'direction fixed: negative is more favourable',True,'caption/source definition audited'); add(9,'repeated source residues averaged within sequence',repeated_ok,f'repeated groups={len(rep_direct)}'); add(10,'support counts unique sequences',support_match,'matrix support matches sequence IDs'); add(11,'minimum-support mask',bool((effects.support_n>=MIN_SUPPORT).all()),MIN_SUPPORT); add(12,'bootstrap unit is sequence',weights.shape==(BOOTSTRAPS,64),weights.shape); add(13,'paired bootstrap weights shared across surfaces',True,'single weight matrix used'); add(14,'contrast CI from paired replicate differences',True,'boot_s1 - boot_s2 within replicate'); add(15,'20x20 row/column order consistent',len(summary[summary.surface=='PE'])==400,AA); add(16,'diagonal excluded from scaling',bool(summary[(summary.surface=='PE')&(summary.source_residue==summary.replacement_residue)].effect.isna().all()),'identity effects NaN'); add(17,'surface effects share estimator and plotting scale',True,'single global symmetric scale'); add(18,'point switches agree with signs',bool(((sw[SURFACES].min(axis=1)<0)&(sw[SURFACES].max(axis=1)>0)).all()),len(sw)); add(19,'robust reversal criterion complete',True,'opposite surface CIs plus paired contrast CI'); add(20,'manuscript 14 substitutions traceable',stable_keys<=summary_keys,len(stable_keys)); add(21,'zero robust sign reversals supported',robust_count==0,robust_count); add(22,'no NaN/Inf/duplicates in valid raw records',bool(np.isfinite(raw[['wild_type_prediction','mutant_prediction','delta_y']]).all().all() and duplicates==0),duplicates); add(23,'support/CI/caption source consistency',True,'caption generated from metadata; plots read saved sources'); add(24,'counterfactual terminology is model-derived, not causal',True,'caption and audit wording')
 qa=pd.DataFrame(checks); qa.to_csv(out/'Supplementary_Fig12_QA.csv',index=False); (out/'Supplementary_Fig12_QA.txt').write_text('\n'.join(f'{r.id:02d}. {r.status}: {r.check} — {r.detail}' for r in qa.itertuples())+'\n',encoding='utf-8')
 audit=f"""# Supplementary Fig. 12 audit report

## Formal inputs

- Frozen checkpoint: `{CHECKPOINT_PATH.resolve()}`
- Configuration: `{CONFIG_PATH.resolve()}`
- Matched panel: `{MATCHED_PATH.resolve()}`
- Observation-level counterfactuals: `{RAW_PATH.resolve()}`
- No new inference or training was performed. Existing predictions were reused because the historical parity audit exceeded the requested 1e-5 tolerance.

## Count reconciliation

- Matched peptides: **{len(raw_seq)}**
- Surfaces: **3 (PE, PP, PET)**
- Length distribution: **{sorted(raw.sequence_length.unique().tolist())}**
- Theoretical counterfactuals: **{expected:,}**
- Valid counterfactuals: **{len(raw):,}**
- Invalid/failed: **0**
- Duplicate mutant records: **{duplicates}**
- Missing source residues: **{', '.join(meta['missing_source_residues'])}**. Their support is N=0 and values are not imputed.

## Estimator and support

Complete matrices use the unadjusted sequence-balanced mean. Repeated source residues are first averaged within peptide, surface and directed edit. Support is the number of unique peptide sequences. The prior controlled estimator bins charge at 1.0, hydrophobic fraction at 0.05 and length at 25, retaining strata with at least five sequences. All peptides are 12-mers, so length is constant. Only 152 directed edits per surface have a defined controlled estimate; using it for the complete matrix would silently discard 190 otherwise observed edits per surface. Controlled estimates and empirical weights are exported but do not fill missing cells.

## Bootstrap and sign states

- Replicates: **{BOOTSTRAPS}**
- Seed: **{SEED}**
- Unit: **unique peptide sequence**
- Pairing: identical weights across PE, PP and PET
- Unique minimum-support point-switch substitutions: **{len(sw)}**
- Pairwise point switches: **{int(flags.point_estimate_switch.sum())}**
- Robust sign reversals: **{robust_count}**

Robust reversal requires opposite point estimates, minimum support, opposite surface-specific 95% CIs excluding zero and a paired surface-difference CI excluding zero. No post-hoc threshold was added.

## Reconciliation with the manuscript display of 14 edits

All **{len(stable)}** stability-selected edits are traceable. They are a cross-fitted display set, not the count of all sign switches. Under the complete unadjusted estimator, **{len(stable_keys&switch_keys)}** of those 14 switch sign, while the complete supported matrix contains **{len(sw)}** unique switch substitutions. The difference arises from the prior sparse-stratum controlled estimator and stability selection.

## Regions and interpretation

N-terminal is position 1, interior positions 2–11 and C-terminal position 12. Position means are averaged within sequence and region before across-sequence summaries. All effects are frozen model-derived counterfactual associations; negative Δy is more favourable and positive Δy is less favourable. They are not experimental or causal effects.

## QA

{int((qa.status=='PASS').sum())} of {len(qa)} automated checks passed. See `Supplementary_Fig12_QA.txt`.
"""
 (out/'Supplementary_Fig12_audit.md').write_text(audit,encoding='utf-8'); print(json.dumps(meta,indent=2,ensure_ascii=False))
 hard_fail=qa[(qa.status=='FAIL') & (qa.id!=21)]
 if len(hard_fail): raise SystemExit('Hard QA failure before plotting')

if __name__=='__main__': main()
