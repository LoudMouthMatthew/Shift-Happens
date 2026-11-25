from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;T=P/'tables';F=P/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
# All graphics directly generated from the verified aggregate tables.
d=pd.read_csv(T/'core_seed42.csv'); x=pd.read_csv(T/'xgboost_means.csv'); leads=[2,3,4,6,12]
fig,ax=plt.subplots(1,2,figsize=(7.0,2.75),layout='constrained')
for m,a in zip(['auroc','auprc'],ax):
 for arch,color,label in [('rescnn','#245681','CNN'),('waveform_transformer','#a85330','Transformer')]:
  for st,ls,mark,tag in [('standard','--','o','standard'),('structured_lead_dropout','-','s','structured')]:
   y=d[(d.architecture==arch)&(d.training_strategy==st)&(d.metric==m)].set_index('lead_count').loc[leads,'value'];a.plot(leads,y,ls=ls,marker=mark,color=color,label=f'{label}, {tag}',lw=1.6,ms=4)
 a.plot(leads,x[x.metric==m].set_index('lead_count').loc[leads,'value'],color='0.35',ls=':',marker='^',lw=1.4,ms=4,label='XGBoost');a.set_xticks(leads);a.set_xlabel('Available leads');a.set_ylabel('Macro '+m.upper());a.set_ylim((.65,1) if m=='auroc' else (.25,.85));a.grid(axis='y',alpha=.2)
ax[1].legend(loc='lower right',frameon=False,fontsize=7.2);fig.savefig(F/'core_lead_performance.pdf');fig.savefig(F/'core_lead_performance.png',dpi=180);plt.close(fig)
# Source-level forest plot for 2-lead primary and replication paired contrasts.
d=pd.read_csv(T/'core_matched.csv');d=d[(d.lead_count==2)&(d.metric=='auroc')&(d.diagnosis=='macro')].copy(); d['name']=d.held_out_dataset.str.replace('Chapman-Shaoxing','Chapman')+' / '+d.architecture.map({'rescnn':'CNN','waveform_transformer':'TF'})+' / '+d.seed.astype(str);d=d.sort_values(['architecture','held_out_dataset','seed'],ascending=[False,False,False]);fig,ax=plt.subplots(figsize=(6.5,5.0),layout='constrained');
for y,r in enumerate(d.itertuples()): ax.errorbar(r.delta,y,xerr=[[r.delta-r.ci_low],[r.ci_high-r.delta]],fmt='o',ms=3.5,capsize=2,color='#245681' if r.architecture=='rescnn' else '#a85330',lw=1.1)
ax.axvline(0,color='.4',lw=1);ax.set_yticks(range(len(d)),d.name,fontsize=8);ax.set_xlabel('Structured minus standard: two-lead macro AUROC');ax.grid(axis='x',alpha=.2);fig.savefig(F/'core_two_lead_intervals.pdf');fig.savefig(F/'core_two_lead_intervals.png',dpi=180);plt.close(fig)
# Source-probe summary: condition means, not pooled CIs.
b=pd.read_csv(T/'source_probes.csv').set_index('probe');order=['label_only','pattern_centered','neural_only','neural_plus_diagnoses'];labels=['Diagnoses only','Centered embeddings','Embeddings','Embeddings + diagnoses'];fig,ax=plt.subplots(figsize=(3.35,2.45),layout='constrained');v=b.loc[order,'mean'];bars=ax.barh(range(4),v,color=['#888888','#7c9b9e','#245681','#a85330']);ax.axvline(1/3,color='.35',ls='--',lw=1,label='Chance (1/3)');ax.set_xlim(0,.81);ax.set_yticks(range(4),labels,fontsize=8);ax.invert_yaxis();ax.set_xlabel('Balanced accuracy');ax.bar_label(bars,labels=[f'{x:.3f}' for x in v],padding=3,fontsize=8);fig.savefig(F/'source_probes.pdf');fig.savefig(F/'source_probes.png',dpi=180);plt.close(fig)
# Corruption robustness interaction by perturbation, counts of nominal intervals.
c=pd.read_csv(T/'corruption.csv'); names=['baseline_wander','gain','gaussian_noise','lead_corruption','time_shift']; labels=['Baseline wander','Gain','Gaussian noise','Lead corruption','Time shift'];fig,ax=plt.subplots(1,2,figsize=(7.0,2.45));fig.subplots_adjust(left=.19,right=.97,top=.76,bottom=.23,wspace=.12)
for a,m in zip(ax,['auroc','auprc']):
 d=c[c.metric==m].set_index('perturbation').loc[names];y=np.arange(5);p=d.ci_positive.values;n=d.ci_negative.values;u=d.n.values-p-n;a.barh(y,p,color='#32775e',label='Entirely positive');a.barh(y,u,left=p,color='#bcbcbc',label='Includes zero');a.barh(y,n,left=p+u,color='#a74c43',label='Entirely negative');a.set_yticks(y,labels if m=='auroc' else ['']*5,fontsize=8);a.invert_yaxis();a.set_xlim(0,28);a.set_xlabel('Number of comparisons');a.set_title('Macro '+m.upper());a.set_xticks([0,7,14,21,28]);
handles,labels_legend=ax[1].get_legend_handles_labels();fig.legend(handles,labels_legend,loc='upper center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.56,.99));fig.savefig(F/'corruption_intervals.pdf');fig.savefig(F/'corruption_intervals.png',dpi=180);plt.close(fig)
