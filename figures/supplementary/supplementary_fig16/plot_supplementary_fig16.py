from __future__ import annotations
import argparse
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

METHODS=['Affinity-only GFlowNet','Response-profile GFlowNet','Calibrated response-profile GFlowNet','CARGO-Flow']
SHORT={'Affinity-only GFlowNet':'Affinity-only','Response-profile GFlowNet':'Response profile','Calibrated response-profile GFlowNet':'Calibrated profile','CARGO-Flow':'CARGO-Flow'}
COLORS={'Affinity-only GFlowNet':'#3F78A8','Response-profile GFlowNet':'#91B6CF','Calibrated response-profile GFlowNet':'#8CC7B5','CARGO-Flow':'#16856B'}
AA_ORDER=list('AILMFWVYCGPSTNQDEKRH')
KD={'I':4.5,'V':4.2,'L':3.8,'F':2.8,'C':2.5,'M':1.9,'A':1.8,'G':-.4,'T':-.7,'S':-.8,'W':-.9,'Y':-1.3,'P':-1.6,'H':-3.2,'E':-3.5,'Q':-3.5,'D':-3.5,'N':-3.5,'K':-3.9,'R':-4.5}

def ecdf(v):
    x=np.sort(np.asarray(v)); return x,np.arange(1,len(x)+1)/len(x)
def label(ax,s): ax.text(-.10,1.055,s,transform=ax.transAxes,fontsize=10,fontweight='bold',ha='right',va='bottom',clip_on=False)
def style(ax,axis='y'):
    ax.spines[['top','right']].set_visible(False); ax.tick_params(length=2.5,width=.7); ax.grid(axis=axis,color='#E8E8E8',lw=.45,zorder=0)
def metric(src,name,cset='matched_budget_full'):
    return src[src.metric.eq(name)&src.candidate_set.eq(cset)].set_index('generator').reindex(METHODS)
def train_gravy(atlas,out):
    cache=out/'Supplementary_Fig16_training_reference_gravy.csv.gz'
    if cache.exists(): return pd.read_csv(cache).GRAVY.to_numpy()
    s=pd.read_csv(atlas,usecols=['Sequence']).Sequence.astype(str).str.strip().str.upper().drop_duplicates().sample(frac=1,random_state=42)
    s=s.iloc[:int(len(s)*.70)]; g=s.map(lambda x:np.mean([KD[a] for a in x])).to_numpy()
    pd.DataFrame({'GRAVY':g}).to_csv(cache,index=False,compression='gzip'); return g

def build(data,out,atlas):
    per=pd.read_csv(data/'Supplementary_Fig16_per_sequence_metrics.csv.gz'); pairs=pd.read_csv(data/'Supplementary_Fig16_pairwise_diversity.csv.gz')
    kmers=pd.read_csv(data/'Supplementary_Fig16_3mer_frequencies.csv.gz'); comp=pd.read_csv(data/'Supplementary_Fig16_composition.csv'); src=pd.read_csv(data/'Supplementary_Fig16_source_data.csv')
    tg=train_gravy(atlas,out)
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':7.2,'axes.labelsize':7.5,'axes.titlesize':8,'xtick.labelsize':6.8,'ytick.labelsize':6.8,'axes.linewidth':.7,'lines.linewidth':.9,'svg.fonttype':'none','svg.hashsalt':'Supplementary_Fig16','pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    fig=plt.figure(figsize=(180/25.4,225/25.4),facecolor='white'); outer=fig.add_gridspec(3,2,left=.17,right=.95,top=.945,bottom=.105,hspace=.46,wspace=.50,height_ratios=[1.03,1.02,1])
    ga=outer[0,0].subgridspec(1,2,wspace=.36,width_ratios=[1.05,.95]); a1,a2=fig.add_subplot(ga[0]),fig.add_subplot(ga[1]); label(a1,'a')
    for m in METHODS:
        x,y=ecdf(per.loc[per.generator.eq(m),'nearest_training_identity']); a1.plot(x,y,color=COLORS[m])
    a1.set(xlabel='Nearest-training identity',ylabel='Cumulative fraction',xlim=(.38,1.01),ylim=(0,1.01)); style(a1,'both')
    for name,ls in [('median_nearest_training_identity','-'),('p95_nearest_training_identity','--')]:
        d=src[src.metric.eq(name)&src.candidate_set.str.startswith('top_')]
        for m in METHODS:
            z=d[d.generator.eq(m)].sort_values('K'); a2.plot(z.K,z.estimate,color=COLORS[m],ls=ls,marker='o',ms=2.4)
    a2.set(xlabel='Shortlist depth, K',ylabel='Nearest-training identity',xscale='log'); a2.set_xticks([10,25,50,100,250,500],['10','25','50','100','250','500']); style(a2,'y')
    a2.legend([Line2D([0],[0],color='#555'),Line2D([0],[0],color='#555',ls='--')],['Median','95th percentile'],frameon=False,fontsize=6.2,loc='best')

    gb=outer[0,1].subgridspec(1,2,wspace=.36); b1,b2=fig.add_subplot(gb[0]),fig.add_subplot(gb[1]); label(b1,'b')
    for m in METHODS:
        x,y=ecdf(pairs.loc[pairs.generator.eq(m),'normalized_levenshtein_distance']); b1.plot(x,y,color=COLORS[m])
    b1.set(xlabel='Pairwise normalized edit distance',ylabel='Cumulative fraction',ylim=(0,1.01)); style(b1,'both')
    d=src[src.metric.eq('mean_pairwise_distance')]
    for m in METHODS:
        z=d[d.generator.eq(m)].sort_values('K'); b2.plot(z.K,z.estimate,color=COLORS[m],marker='o',ms=2.5)
        q=z[z.candidate_set.eq('matched_budget_full')]
        if len(q): b2.errorbar(q.K,q.estimate,yerr=[q.estimate-q.ci_low,q.ci_high-q.estimate],fmt='o',color=COLORS[m],ms=3,capsize=1.5)
    b2.set(xlabel='Candidate-set size',ylabel='Mean pairwise distance',xscale='log'); b2.set_xticks([10,25,100,500,5032],['10','25','100','500','full']); style(b2,'y')

    gc=outer[1,0].subgridspec(1,2,wspace=.48,width_ratios=[.88,1.12]); c1,c2=fig.add_subplot(gc[0]),fig.add_subplot(gc[1]); label(c1,'c')
    mm=[('3mer_entropy_bits','Entropy\n(bits)',1),('top_3mer_dominance','Top frequency\n(%)',100),('3mer_js_divergence_vs_training_bits','JS divergence\n(bits)',1)]
    raw=np.array([[metric(src,name).loc[m,'estimate']*scale for name,_,scale in mm] for m in METHODS]); scaled=(raw-raw.mean(axis=0))/np.where(raw.std(axis=0)>0,raw.std(axis=0),1)
    c1.pcolormesh(np.arange(4)-.5,np.arange(5)-.5,scaled,cmap='Greys',vmin=-2,vmax=2,shading='flat'); c1.set_xlim(-.5,2.5); c1.set_ylim(3.5,-.5); c1.set_xticks(range(3),[r'H$_{3mer}$','Top freq.','JS']); c1.set_yticks(range(4),[SHORT[m] for m in METHODS])
    for i in range(4):
        for j in range(3): c1.text(j,i,f'{raw[i,j]:.2f}' if j!=1 else f'{raw[i,j]:.3f}',ha='center',va='center',fontsize=6.1,color='white' if abs(scaled[i,j])>1.1 else '#222')
    top=[]
    for m in METHODS: top+=kmers[kmers.generator.eq(m)].nlargest(3,'frequency').three_mer.tolist()
    top=list(dict.fromkeys(top))[:12]; mat=kmers[kmers.three_mer.isin(top)].pivot(index='generator',columns='three_mer',values='frequency').reindex(METHODS).reindex(columns=top).fillna(0)*100
    im=c2.pcolormesh(np.arange(mat.shape[1]+1)-.5,np.arange(5)-.5,mat.to_numpy(),cmap='YlGnBu',vmin=0,shading='flat'); c2.set_xlim(-.5,mat.shape[1]-.5); c2.set_ylim(3.5,-.5); c2.set_xticks(range(len(top)),top,rotation=90); c2.set_yticks(range(4),['']*4); c2.set_xlabel('Most frequent overlapping 3-mers')
    cb=fig.colorbar(im,ax=c2,fraction=.045,pad=.02); cb.solids.set_rasterized(False); cb.set_label('Frequency (%)',fontsize=6.8); cb.ax.tick_params(labelsize=6.2)

    gd=outer[1,1].subgridspec(1,2,wspace=.39,width_ratios=[1.23,.77]); d1,d2=fig.add_subplot(gd[0]),fig.add_subplot(gd[1]); label(d1,'d')
    x,y=ecdf(tg); d1.plot(x,y,color='#555',lw=1.0)
    for m in METHODS:
        x,y=ecdf(per.loc[per.generator.eq(m),'GRAVY']); d1.plot(x,y,color=COLORS[m]); x,y=ecdf(per[per.generator.eq(m)].nsmallest(100,'rank').GRAVY); d1.plot(x,y,color=COLORS[m],ls='--',lw=.75)
    q5,q95=np.quantile(tg,[.05,.95]); d1.axvline(q5,color='#999',ls=':',lw=.7); d1.axvline(q95,color='#999',ls=':',lw=.7)
    d1.set(xlabel='GRAVY (Kyte–Doolittle)',ylabel='Cumulative fraction',ylim=(0,1.01)); style(d1,'both')
    z=metric(src,'GRAVY_Wasserstein_to_training')
    for i,m in enumerate(METHODS): d2.errorbar(z.loc[m,'estimate'],i,xerr=[[z.loc[m,'estimate']-z.loc[m,'ci_low']],[z.loc[m,'ci_high']-z.loc[m,'estimate']]],fmt='o',color=COLORS[m],ms=4,capsize=1.5)
    d2.set_yticks(range(4),[SHORT[m] for m in METHODS]); d2.invert_yaxis(); d2.set_xlabel('Wasserstein distance'); style(d2,'x')
    e=fig.add_subplot(outer[2,0]); label(e,'e'); rows=[]; labs=[]
    for cset,suffix in [('matched_budget_full','Full'),('top_100','Top 100')]:
        for m in METHODS:
            z=comp[(comp.generator.eq(m))&(comp.candidate_set.eq(cset))].set_index('amino_acid'); rows.append(z.reindex(AA_ORDER).log2_fold_change.to_numpy()); labs.append(f"{SHORT[m].replace(' profile','')} · {suffix}")
    matrix=np.asarray(rows); lim=max(float(np.nanmax(np.abs(np.nanquantile(matrix,[.02,.98])))),.5); im=e.pcolormesh(np.arange(21)-.5,np.arange(9)-.5,matrix,cmap='PuOr_r',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),shading='flat'); e.set_xlim(-.5,19.5); e.set_ylim(7.5,-.5)
    e.set_xticks(range(20),AA_ORDER); e.set_yticks(range(8),labs); e.axhline(3.5,color='white',lw=1.5); e.set_xlabel('Amino acid')
    cb=fig.colorbar(im,ax=e,fraction=.03,pad=.02); cb.solids.set_rasterized(False); cb.set_label('log$_2$ FC',fontsize=6.6); cb.ax.tick_params(labelsize=6.2)

    f=fig.add_subplot(outer[2,1]); label(f,'f'); phys=[('mean_net_charge_density','Charge / residue'),('mean_hydrophobic_fraction','Hydrophobic'),('mean_aromatic_fraction','Aromatic'),('mean_maximum_residue_fraction','Max residue'),('mean_longest_homopolymer','Longest run'),('mean_sequence_entropy','Entropy'),('mean_low_complexity_score','Low complexity')]
    arr=np.array([[metric(src,k).loc[m,'standardized_difference'] for k,_ in phys] for m in METHODS]); lim=max(1,float(np.nanmax(np.abs(arr)))); im=f.pcolormesh(np.arange(8)-.5,np.arange(5)-.5,arr,cmap='BrBG',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),shading='flat'); f.set_xlim(-.5,6.5); f.set_ylim(3.5,-.5)
    f.set_xticks(range(len(phys)),[x[1] for x in phys],rotation=35,ha='right'); f.set_yticks(range(4),[SHORT[m] for m in METHODS])
    cb=fig.colorbar(im,ax=f,fraction=.03,pad=.02); cb.solids.set_rasterized(False); cb.ax.tick_params(labelsize=6.2)
    handles=[Line2D([0],[0],color=COLORS[m],label=SHORT[m]) for m in METHODS]+[Line2D([0],[0],color='#555',label='Training reference')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.992),ncol=5,frameon=False,fontsize=6.1,handlelength=1.5)
    return fig

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='figures/supplementary_fig16'); p.add_argument('--generated-root',default='figure4_cargo_advantage_20260726/data'); p.add_argument('--training-manifest',default='sequence_surface_dataset_real5d_6surface.csv'); p.add_argument('--output-dir',default='figures/supplementary_fig16'); a=p.parse_args()
    root=Path.cwd(); out=root/a.output_dir; out.mkdir(parents=True,exist_ok=True); fig=build(root/a.input,out,root/a.training_manifest)
    fig.savefig(out/'Supplementary_Fig16.svg',metadata={'Date':None}); fig.savefig(out/'Supplementary_Fig16.pdf',metadata={'CreationDate':None,'ModDate':None}); fig.savefig(out/'Supplementary_Fig16.png',dpi=600); fig.savefig(out/'Supplementary_Fig16_preview.png',dpi=180); plt.close(fig)
    print(f'Wrote Supplementary Figure 16 to {out}')
if __name__=='__main__': main()
