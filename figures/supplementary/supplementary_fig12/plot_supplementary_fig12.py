#!/usr/bin/env python3
"""Plot Nature-style Supplementary Fig. 12 from audited source tables."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch, Rectangle
HERE=Path(__file__).resolve().parent; MM=1/25.4
AA=list('ACDEFGHIKLMNPQRSTVWY'); SURFACES=['PE','PP','PET']; PAIRS=['PE - PP','PE - PET','PP - PET']; SURFACE_COLORS={'PE':'#4477AA','PP':'#E69F00','PET':'#2A9D78'}
def style(): mpl.rcParams.update({'font.family':'Arial','font.size':7.7,'axes.labelsize':8.0,'axes.titlesize':8.1,'xtick.labelsize':6.9,'ytick.labelsize':6.9,'legend.fontsize':7.0,'axes.linewidth':.7,'lines.linewidth':.8,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white'})
def label(ax,s): ax.text(-.12,1.08,s,transform=ax.transAxes,fontsize=10,fontweight='bold',va='top')
def clean(ax): ax.spines[['top','right']].set_visible(False); ax.tick_params(width=.7,length=2.5)
def matrix(df,value,index_col='surface',key=None): return df[df[index_col]==key].pivot(index='source_residue',columns='replacement_residue',values=value).reindex(index=AA,columns=AA).to_numpy(float)
def ticks(ax,left=True,bottom=True):
 ax.set_xticks(np.arange(20),AA if bottom else []); ax.set_yticks(np.arange(20),AA if left else []); ax.tick_params(length=0,pad=1.5); ax.set_xlabel('Replacement residue' if bottom else ''); ax.set_ylabel('Source residue' if left else '')
def missing_overlay(ax,df,index_col,key):
 d=df[df[index_col]==key]; support=d.pivot(index='source_residue',columns='replacement_residue',values='support_pass').reindex(index=AA,columns=AA).fillna(False).to_numpy(bool)
 for i,a in enumerate(AA):
  for j,b in enumerate(AA):
   if a!=b and not support[i,j]: ax.add_patch(Rectangle((j-.5,i-.5),1,1,fc='#D9D9D9',ec='white',lw=.2,zorder=3))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--out_dir',type=Path,default=HERE); args=ap.parse_args(); d=args.out_dir; style()
 summary=pd.read_csv(d/'Supplementary_Fig12_matrix_summary.csv'); switches=pd.read_csv(d/'Supplementary_Fig12_switch_substitutions.csv'); regions=pd.read_csv(d/'Supplementary_Fig12_region_summary.csv')
 effects=summary[summary.surface.isin(SURFACES)].copy(); contrasts=summary[summary.surface_pair.isin(PAIRS)].copy()
 effect_lim=float(np.quantile(effects.loc[effects.support_pass.astype(bool),'effect'].dropna().abs(),.99)); contrast_lim=float(np.quantile(contrasts.loc[contrasts.support_pass.astype(bool),'contrast'].dropna().abs(),.99))
 effect_cmap=sns.diverging_palette(240,20,s=75,l=55,as_cmap=True); contrast_cmap=sns.diverging_palette(35,220,s=75,l=55,as_cmap=True)
 fig=plt.figure(figsize=(180*MM,250*MM)); outer=GridSpec(4,1,figure=fig,height_ratios=[1.02,1.02,.88,1.16],hspace=.35)
 ag=GridSpecFromSubplotSpec(1,4,subplot_spec=outer[0],width_ratios=[1,1,1,.06],wspace=.13); aaxes=[]
 for j,s in enumerate(SURFACES):
  ax=fig.add_subplot(ag[0,j]); arr=matrix(effects,'effect',key=s); arr[~matrix(effects,'support_pass',key=s).astype(bool)]=np.nan
  im=ax.imshow(arr,cmap=effect_cmap,vmin=-effect_lim,vmax=effect_lim,interpolation='none',aspect='equal'); missing_overlay(ax,effects,'surface',s); ax.set_title(s,fontweight='bold'); ticks(ax,left=j==0,bottom=True); aaxes.append(ax)
 label(aaxes[0],'a'); cb=fig.colorbar(im,cax=fig.add_subplot(ag[0,3])); cb.set_label('Delta y  (negative = more favourable)')
 bg=GridSpecFromSubplotSpec(1,4,subplot_spec=outer[1],width_ratios=[1,1,1,.06],wspace=.13); baxes=[]
 for j,pair in enumerate(PAIRS):
  ax=fig.add_subplot(bg[0,j]); arr=matrix(contrasts,'contrast',index_col='surface_pair',key=pair); support=matrix(contrasts,'support_pass',index_col='surface_pair',key=pair).astype(bool); arr[~support]=np.nan
  im2=ax.imshow(arr,cmap=contrast_cmap,vmin=-contrast_lim,vmax=contrast_lim,interpolation='none',aspect='equal'); missing_overlay(ax,contrasts,'surface_pair',pair); sig=matrix(contrasts,'contrast_ci_excludes_zero',index_col='surface_pair',key=pair).astype(bool)&support; yy,xx=np.where(sig); ax.scatter(xx,yy,s=3.2,c='black',linewidths=0); ax.set_title(pair,fontweight='bold'); ticks(ax,left=j==0,bottom=True); baxes.append(ax)
 label(baxes[0],'b'); cb2=fig.colorbar(im2,cax=fig.add_subplot(bg[0,3])); cb2.set_label('Paired contrast: Delta y(s1) - Delta y(s2)')
 cd=GridSpecFromSubplotSpec(1,2,subplot_spec=outer[2],width_ratios=[.72,2.28],wspace=.22); axc=fig.add_subplot(cd[0,0]); support=np.nanmin(np.stack([matrix(effects,'support_n',key=s) for s in SURFACES]),axis=0); np.fill_diagonal(support,np.nan)
 imc=axc.imshow(support,cmap='Blues',vmin=0,vmax=64,interpolation='none',aspect='equal'); ticks(axc); axc.set_title('Minimum N across surfaces'); label(axc,'c'); fig.colorbar(imc,ax=axc,fraction=.047,pad=.03,label='Unique sequences')
 dg=GridSpecFromSubplotSpec(1,3,subplot_spec=cd[0,1],wspace=.13); state_order=['CI entirely below 0','CI overlaps 0','CI entirely above 0','insufficient support','identity substitution']; state_colors=['#4C78A8','#BDBDBD','#E07A5F','#E8E8E8','#FFFFFF']; state_map={s:i for i,s in enumerate(state_order)}; dax=[]
 for j,s in enumerate(SURFACES):
  ax=fig.add_subplot(dg[0,j]); sub=effects[effects.surface==s]; p=sub.pivot(index='source_residue',columns='replacement_residue',values='ci_state').reindex(index=AA,columns=AA); arr=np.vectorize(state_map.get)(p.to_numpy()); ax.imshow(arr,cmap=ListedColormap(state_colors),norm=BoundaryNorm(np.arange(-.5,5.5),5),interpolation='none',aspect='equal'); sw=sub.pivot(index='source_residue',columns='replacement_residue',values='point_estimate_switch').reindex(index=AA,columns=AA).fillna(False).to_numpy(bool)
  for y,x in zip(*np.where(sw)): ax.add_patch(Rectangle((x-.46,y-.46),.92,.92,fill=False,ec='black',lw=.45))
  ax.set_title(s,fontweight='bold'); ticks(ax,left=j==0,bottom=True); dax.append(ax)
 label(dax[0],'d'); dax[1].legend(handles=[Patch(fc=c,ec='#888',label=l) for c,l in zip(state_colors[:4],['CI < 0','CI overlaps 0','CI > 0','N < 5'])]+[Rectangle((0,0),1,1,fill=False,ec='black',label='Point switch')],loc='upper center',bbox_to_anchor=(.5,-.16),ncol=5,frameon=False,columnspacing=.7,handlelength=1)
 ef=GridSpecFromSubplotSpec(1,2,subplot_spec=outer[3],width_ratios=[1.45,1],wspace=.28); axe=fig.add_subplot(ef[0,0]); offsets={'PE':-.22,'PP':0,'PET':.22}; y=np.arange(len(switches))
 for s in SURFACES:
  lo=switches[f'{s}_ci_low'].to_numpy(); hi=switches[f'{s}_ci_high'].to_numpy(); x=switches[s].to_numpy(); axe.errorbar(x,y+offsets[s],xerr=[x-lo,hi-x],fmt='o',ms=2.5,lw=.45,capsize=0,color=SURFACE_COLORS[s],label=s,alpha=.85)
 axe.axvline(0,color='#777',ls='--',lw=.7); axe.invert_yaxis(); axe.set_ylabel('Point-switch substitutions (ranked)'); axe.set_xlabel('Counterfactual effect, Delta y'); axe.set_yticks([0,24,49,74,99,len(switches)-1],[1,25,50,75,100,len(switches)]); clean(axe); axe.legend(frameon=False,ncol=3,loc='lower right'); axe.text(.99,.98,f"{len(switches)} unique switches\n{int(switches.robust_sign_reversal.sum())} robust reversals",transform=axe.transAxes,ha='right',va='top'); label(axe,'e')
 fg=GridSpecFromSubplotSpec(1,2,subplot_spec=ef[0,1],wspace=.35); axf1=fig.add_subplot(fg[0,0]); axf2=fig.add_subplot(fg[0,1]); xpos=np.arange(3); ro=['N-terminal','interior','C-terminal']; markers={'PE':'o','PP':'s','PET':'^'}
 for k,s in enumerate(SURFACES):
  g=regions[regions.surface==s].set_index('region').reindex(ro); xx=xpos+(k-1)*.12; axf1.errorbar(xx,g.effect,yerr=[g.effect-g.ci_low,g.ci_high-g.effect],fmt=markers[s],ms=4,lw=.8,color=SURFACE_COLORS[s],label=s); axf2.errorbar(xx,g.beneficial_fraction,yerr=[g.beneficial_fraction-g.beneficial_fraction_ci_low,g.beneficial_fraction_ci_high-g.beneficial_fraction],fmt=markers[s],ms=4,lw=.8,color=SURFACE_COLORS[s])
 for ax in [axf1,axf2]: ax.set_xticks(xpos,['N','Interior','C'],rotation=25); clean(ax); ax.axhline(0,color='#AAA',lw=.5)
 axf1.set_ylabel('Mean Delta y'); axf2.set_ylabel('Fraction Delta y < 0'); axf2.set_ylim(0,1); axf1.legend(frameon=False,loc='best'); label(axf1,'f')
 fig.subplots_adjust(left=.08,right=.94,top=.955,bottom=.055); base=d/'Supplementary_Fig12'; fig.savefig(base.with_suffix('.svg')); fig.savefig(base.with_suffix('.pdf')); fig.savefig(base.with_suffix('.png'),dpi=600); fig.savefig(d/'Supplementary_Fig12_preview.png',dpi=180); plt.close(fig)
 with PdfPages(d/'Supplementary_Fig12_switch_forest.pdf') as pdf:
  per=24
  for start in range(0,len(switches),per):
   g=switches.iloc[start:start+per].reset_index(drop=True); fh=max(5.8,.24*len(g)+1.3); f,ax=plt.subplots(figsize=(7.1,fh)); yy=np.arange(len(g))
   for s in SURFACES:
    x=g[s].to_numpy(); lo=g[f'{s}_ci_low'].to_numpy(); hi=g[f'{s}_ci_high'].to_numpy(); ax.errorbar(x,yy+offsets[s],xerr=[x-lo,hi-x],fmt='o',ms=3,lw=.6,color=SURFACE_COLORS[s],label=s)
   ax.axvline(0,color='#777',ls='--',lw=.7); ax.set_yticks(yy,g.edit); ax.invert_yaxis(); ax.set_xlabel('Counterfactual effect, Delta y'); ax.set_title(f'Point-estimate switches {start+1}-{start+len(g)} of {len(switches)}'); clean(ax); ax.legend(frameon=False,ncol=3); f.tight_layout(); pdf.savefig(f); plt.close(f)
 print(base.with_suffix('.pdf')); print(base.with_suffix('.svg')); print(base.with_suffix('.png'))
if __name__=='__main__': main()
