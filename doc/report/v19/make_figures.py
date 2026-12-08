from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
P=Path(__file__).parent;T=P/'tables';F=P/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
blue='#245681';teal='#317969';orange='#a85330';gray='#6b7280';dark='#253444';light='#f2f5f7'
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.04);plt.close(fig)
def diagram(name,sz,boxes,arrows,annotations=[]):
 fig,ax=plt.subplots(figsize=sz);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
 for x,y,w,h,title,sub,color in boxes:
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.007,rounding_size=0.012',edgecolor=color,facecolor=light,linewidth=.9));ax.text(x+w/2,y+h*.66,title,ha='center',va='center',fontsize=8.2,fontweight='bold',color=dark);ax.text(x+w/2,y+h*.30,sub,ha='center',va='center',fontsize=7.1,color=dark,linespacing=1.15)
 for x,y,x2,y2 in arrows:ax.annotate('',(x2,y2),(x,y),arrowprops={'arrowstyle':'->','color':gray,'lw':.85,'shrinkA':1,'shrinkB':1})
 for x,y,text in annotations:ax.text(x,y,text,ha='center',va='center',fontsize=7.3,color=dark)
 save(fig,name)
diagram('design_flow',(3.45,2.8),[(.12,.80,.76,.17,'Four ECG datasets','75,653 records; four targets',blue),(.03,.53,.58,.18,'Three sources','Grouped train / validation',teal),(.67,.53,.30,.18,'One source','Test only',orange),(.03,.28,.58,.16,'Train and select','Weights / validation',teal),(.03,.03,.58,.16,'Freeze model','Thresholds fixed',teal),(.67,.03,.30,.16,'Test scores','Same records',orange)],[(.50,.80,.32,.71),(.50,.80,.82,.71),(.32,.53,.32,.44),(.32,.28,.32,.19),(.61,.11,.67,.11),(.82,.53,.82,.19)],[(.50,.985,'Rotate the held-out source')])
# Explicit four inputs; arrows originate at a shared input rail, not other probes.
fig,ax=plt.subplots(figsize=(3.45,3.7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def bx(x,y,w,h,title,sub,col):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.005,rounding_size=0.012',edgecolor=col,facecolor=light,linewidth=.9));ax.text(x+w/2,y+h*.65,title,ha='center',va='center',fontsize=7.6,fontweight='bold',color=dark);ax.text(x+w/2,y+h*.27,sub,ha='center',va='center',fontsize=6.9,color=dark)
def ar(x,y,a,b):ax.annotate('',(a,b),(x,y),arrowprops={'arrowstyle':'->','color':gray,'lw':.8,'shrinkA':1,'shrinkB':1})
bx(.04,.86,.92,.12,'Development ECGs','Three known sources; external test excluded',blue)
bx(.04,.66,.44,.13,'Frozen backbone','Pooled features z',teal);bx(.52,.66,.44,.13,'True diagnoses','Four binary labels y',blue)
ar(.28,.86,.26,.79);ar(.72,.86,.74,.79)
ax.plot([.26,.26,.74,.74],[.66,.61,.61,.66],color=gray,lw=.8);ar(.5,.61,.5,.56)
ax.text(.5,.545,'Four separate probe inputs',ha='center',va='center',fontsize=7.4,color=dark)
for x,y,title,sub,col in [(.04,.37,'Diagnosis only','y',blue),(.52,.37,'Neural only','z',teal),(.04,.20,'Combined','[z, y]',teal),(.52,.20,'Centered','z − train mean(y)',teal)]:bx(x,y,.44,.12,title,sub,col)
ax.add_patch(FancyBboxPatch((.018,.18),.964,.335,boxstyle='round,pad=0.004',edgecolor=gray,facecolor='none',linestyle='--',linewidth=.7))
bx(.04,.01,.92,.13,'Predict source identity','Fit on train; score validation BA',orange)
ar(.5,.18,.5,.14)
save(fig,'rq2_flow')
diagram('rq3_flow',(3.45,2.85),[(.02,.71,.44,.18,'Original','No augmentation',blue),(.54,.71,.44,.18,'Augmented','Mild augmentation',teal),(.02,.39,.21,.20,'Clean','Score A',blue),(.25,.39,.21,.20,'Corrupt','Score B',blue),(.54,.39,.21,.20,'Clean','Score C',teal),(.77,.39,.21,.20,'Corrupt','Score D',teal),(.08,.04,.84,.18,'Robustness interaction','(D − C) − (B − A)',orange)],[(.24,.71,.12,.59),(.24,.71,.35,.59),(.76,.71,.64,.59),(.76,.71,.88,.59),(.12,.39,.27,.22),(.35,.39,.40,.22),(.64,.39,.60,.22),(.88,.39,.73,.22)],[(.5,.965,'Same held-out records and lead mask'),])
# Data prevalence (not stacked, labels overlap)
d=pd.read_csv(T/'dataset_prevalence.csv').set_index('dataset').loc[['PTB-XL','Georgia','Chapman-Shaoxing','Ningbo']];fig,ax=plt.subplots(figsize=(6.7,2.7),layout='constrained');x=np.arange(4)
for j,(name,color) in enumerate(zip(['NSR','SB','STach','TAb'],[blue,teal,orange,gray])):ax.bar(x+(j-1.5)*.19,d['y_'+name+'_prevalence']*100,.18,label=name,color=color)
ax.set_xticks(x,['PTB-XL','Georgia','Chapman','Ningbo']);ax.set_ylabel('Positive labels (% of records)');ax.legend(ncol=4,frameon=False);ax.set_ylim(0,90);ax.grid(axis='y',alpha=.18);save(fig,'prevalence')
# Main seed-42 comparison vs baseline + full-seed figure in appendix.
p=pd.read_csv(T/'original_point_metrics.csv');b=pd.read_csv(T/'xgboost_means.csv');leads=[2,3,4,6,12]
for seed,name in [(42,'core_seed42'),(None,'core_allseeds')]:
 q=p[p.diagnosis=='macro'];q=q[q.seed==seed] if seed else q;fig,axs=plt.subplots(1,3,figsize=(7.0,2.35),layout='constrained');
 for m,a in zip(['auroc','auprc','f1'],axs):
  for arch,color,lab in [('rescnn',blue,'CNN'),('waveform_transformer',orange,'TF')]:
   for st,ls,mark,tag in [('standard','--','o','std'),('structured_lead_dropout','-','s','struct')]:
    d=q[(q.architecture==arch)&(q.strategy==st)].groupby('lead')[m].mean().reindex(leads);a.plot(leads,d*100,ls=ls,marker=mark,color=color,ms=3,lw=1.4,label=f'{lab} {tag}')
  a.plot(leads,b[b.metric==m].set_index('lead_count').loc[leads,'value']*100,':^',color=gray,ms=3,lw=1.3,label='XGBoost');a.set_xticks(leads);a.set_xlabel('Leads');a.set_ylabel({'auroc':'AUROC (%)','auprc':'AP (%)','f1':'F1 (%)'}[m]);a.grid(axis='y',alpha=.2)
 axs[0].legend(loc='best',fontsize=6.4,frameon=False);save(fig,name)
# Official paired confidence interval forest, all 24 pairs.
d=pd.read_csv(T/'core_matched.csv');d=d[(d.lead==2)&(d.metric=='auroc')&(d.diagnosis=='macro')].sort_values(['architecture','held_out_dataset','seed']);fig,ax=plt.subplots(figsize=(6.7,5.4),layout='constrained');
for i,r in enumerate(d.itertuples()):ax.errorbar(100*r.delta,i,xerr=[[100*(r.delta-r.ci_low)],[100*(r.ci_high-r.delta)]],fmt='o',ms=3.3,capsize=2,color=blue if r.architecture=='rescnn' else orange,lw=1.1)
ax.axvline(0,color='.4',lw=.8);ax.set_yticks(range(len(d)),[f"{'CNN' if r.architecture=='rescnn' else 'TF'} / {r.held_out_dataset.replace('Chapman-Shaoxing','Chapman')} / {r.seed}" for r in d.itertuples()],fontsize=8);ax.invert_yaxis();ax.set_xlabel('Structured − standard, two-lead macro AUROC (percentage points)');ax.grid(axis='x',alpha=.2);save(fig,'two_lead_forest')
# Unseen masks by architecture and identities; all points and CIs (four masks with 24 original pairs, augmented separately)
d=pd.read_csv(T/'unseen_contrasts.csv');d=d[(d.contrast=='unseen_strategy')&(d.metric=='auroc')&(d.diagnosis=='macro')];fig,ax=plt.subplots(2,2,figsize=(6.8,5.1),layout='constrained',sharey=True);masks=['I_V2','II_V2','I_II_V3','I_II_V2_V5'];
for a,mask in zip(ax.flat,masks):
 q=d[d.condition==mask].sort_values(['training_condition','architecture','held_out_dataset','seed']);
 for i,r in enumerate(q.itertuples()):a.errorbar(i,100*r.delta,yerr=[[100*(r.delta-r.ci_low)],[100*(r.ci_high-r.delta)]],fmt='o',ms=2.3,lw=.75,color=blue if r.architecture=='rescnn' else orange,alpha=.8 if r.training_condition=='original' else .45)
 a.axhline(0,color=gray,lw=.8);a.set_title(mask.replace('_',', '));a.set_xlabel('Matched groups (n='+str(len(q))+')');a.set_xticks([]);a.grid(axis='y',alpha=.2)
for a in ax[:,0]:a.set_ylabel('Macro AUROC gain (pp)')
save(fig,'unseen_intervals')
# RQ2 four probes and matched differences.
d=pd.read_csv(T/'rq2_probe_summary.csv').set_index('probe');order=['label_only','neural_only','neural_plus_diagnoses','pattern_centered'];v=d.loc[order,'mean']*100;fig,ax=plt.subplots(figsize=(3.4,2.3),layout='constrained');bar=ax.barh(range(4),v,color=[gray,blue,orange,teal]);ax.set_yticks(range(4),['Diagnoses','Embedding','Both','Centered']);ax.invert_yaxis();ax.axvline(100/3,color=gray,ls='--',lw=.9);ax.bar_label(bar,labels=[f'{x:.1f}' for x in v],padding=2,fontsize=8);ax.set_xlim(0,83);ax.set_xlabel('Balanced accuracy (%)');save(fig,'source_probes')
# RQ3 interval sign counts.
c=pd.read_csv(T/'corruption.csv');names=['baseline_wander','gain','gaussian_noise','lead_corruption','time_shift'];labs=['Baseline wander','Gain','Gaussian noise','Lead corruption','Time shift'];fig,axs=plt.subplots(1,2,figsize=(6.8,2.55),layout='constrained');
for a,m in zip(axs,['auroc','auprc']):
 q=c[c.metric==m].set_index('perturbation').loc[names];pos=q.ci_positive.to_numpy();neg=q.ci_negative.to_numpy();mid=q.n.to_numpy()-pos-neg;a.barh(range(5),pos,color=teal,label='Positive');a.barh(range(5),mid,left=pos,color='#c2c7cd',label='Includes zero');a.barh(range(5),neg,left=pos+mid,color='#b45c51',label='Negative');a.set_yticks(range(5),labs if m=='auroc' else ['']*5);a.invert_yaxis();a.set_xlim(0,28);a.set_xticks([0,7,14,21,28]);a.set_title(m.upper());a.set_xlabel('Matched comparisons')
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.065),ncol=3,fontsize=8,frameon=False);save(fig,'corruption_intervals')
# Stylized waveforms, explicitly schematic not recorded patient ECG or implementation output.
t=np.linspace(0,1.6,801);signal=np.zeros_like(t)
for beat in [.32,1.13]:
 for amp,off,width in [(0.12,-.15,.025),(-.12,-.025,.009),(1,0,.011),(-.22,.032,.012),(.25,.23,.06)]:signal+=amp*np.exp(-.5*((t-(beat+off))/width)**2)
rng=np.random.default_rng(17);samples=25;shift=np.r_[np.repeat(signal[0],samples),signal[:-samples]];cor=signal.copy();cor[375:625]=0
variants=[('Reference',signal),('Time shift (+50 ms)',shift),('Gain (×1.1)',signal*1.1),('Baseline wander (0.1 mV, 0.5 Hz)',signal+.1*np.sin(2*np.pi*.5*t)),('Gaussian noise (SD 0.02 mV)',signal+rng.normal(0,.02,len(t))),('Lead corruption (0.5 s zeroed)',cor)]
fig,axs=plt.subplots(3,2,figsize=(6.8,4.2),layout='constrained',sharex=True,sharey=True)
for a,(title,v) in zip(axs.flat,variants):a.plot(t,v,color=blue,lw=.9);a.set_title(title,fontsize=9);a.set_ylim(-.4,1.3);a.grid(alpha=.13)
for a in axs[:,0]:a.set_ylabel('mV')
for a in axs[-1]:a.set_xlabel('Time (s)')
save(fig,'perturbation_schematic')
