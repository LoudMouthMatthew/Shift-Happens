import sys, json, hashlib, zipfile, collections
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data/shift_audit_work')
A=R/'artifacts'; O=Path(__file__).resolve().parent; T=O/'tables'; F=O/'figures'; T.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
D='held_out_dataset'; S='training_strategy'; H='architecture'; L='lead_count'; K=[H,S,D,'seed',L,'diagnosis','metric']; G=[H,S,D,'seed']; short={'structured_lead_dropout':'structured','waveform_transformer':'Transformer','rescnn':'ResCNN','standard':'standard','xgboost':'XGBoost','baseline':'baseline'}
def load(pat):
 frames=[]
 for f in sorted(A.glob(pat)):
  d=pd.read_csv(f);d['source_gcs']=str(f.relative_to(A));frames.append(d)
 return pd.concat(frames,ignore_index=True)
def save(d,n): d.to_csv(T/(n+'.csv'),index=False);return d
def desc(d,c='delta'):
 x=d[c];return {'n':len(x),'mean':x.mean(),'min':x.min(),'max':x.max(),'positive':int((x>0).sum()),'negative':int((x<0).sum())}
base=pd.concat([load('production/**/evaluation/results.csv'),load('replication/**/evaluation/results.csv')],ignore_index=True); aug=load('extensions/augmentation_mild_v1/*/evaluation/results.csv'); xgb=load('extensions/cpu_analysis_v1/xgboost/*/fit/evaluation/results.csv');
assert len(base)==7000 and not base.duplicated(K).any();assert len(aug)==2800 and len(xgb)==700
for df in [base,aug,xgb]: assert set(df.evaluation_split)=={'test'}
# Check config hash and complete metric row identities, macro reconstruction, each checkpoint reference. 
checks=[]
for df in [base,aug,xgb]:
 for path,g in df.groupby('source_gcs'):
  cfg=A/Path(path).parent.parent/'config.json'; raw=cfg.read_bytes(); c=json.loads(raw); digest=hashlib.sha256(raw).hexdigest()
  # Some saved provenance uses canonical JSON, record both rather than assume.
  e=A/Path(path).parent/'evaluation.json'; ec=json.loads(e.read_text());
  check={'path':path,'rows':len(g),'config_raw_sha_match':bool((g.config_sha256==digest).all()),'checkpoint_ids':g.checkpoint_sha256.nunique(),'config_ids':g.config_sha256.nunique(),'macro_max_abs_error':0.0}
  for (l,m),sub in g[g.metric.isin(['auroc','auprc','f1'])].groupby([L,'metric']):
   macro=sub[sub.diagnosis=='macro'].value.iloc[0]; labs=sub[sub.diagnosis!='macro'].value
   check['macro_max_abs_error']=max(check['macro_max_abs_error'],abs(macro-labs.mean()))
  checks.append(check)
save(pd.DataFrame(checks),'metric_table_checks')
# Unique augmentation identities, choose original chronological run (not highest score). Duplicate earlier alias primary even if no marker: explicitly provisional.
inv=[]; selected=[]
for ids,g in aug.groupby(G):
 for path,sub in g.groupby('source_gcs'):
  p=A/Path(path).parent.parent; c=json.loads((p/'config.json').read_text()); meta=c['runtime'];
  # deterministic earliest timestamp from export catalog, independent of outcomes
  inv.append(dict(zip(G,ids))|{'source_gcs':path,'run':p.name,'complete_marker':(p/'COMPLETE.json').exists(),'checkpoint_sha256':sub.checkpoint_sha256.iloc[0],'workers':meta['num_workers'],'commit':meta['git_commit'],'config_sha256':sub.config_sha256.iloc[0]})
inv=pd.DataFrame(inv);catalog=pd.read_csv(R/'artifact_catalog.csv'); inv=inv.merge(catalog[['gcs_name','updated_utc']],left_on='source_gcs',right_on='gcs_name',validate='one_to_one').drop(columns='gcs_name');inv=inv.sort_values('updated_utc');inv['selected']=~inv.duplicated(G);save(inv,'augmentation_identity_inventory'); primary=aug.merge(inv[inv.selected][['source_gcs','complete_marker','workers']],on='source_gcs',validate='many_to_one');assert len(primary)==2450
# Include all source configurations incl incomplete, paths and relevant metadata
allcfg=[]
for f in sorted(A.glob('extensions/augmentation_mild_v1/*/config.json')):
 c=json.loads(f.read_text());a=c['runtime'];allcfg.append({'run':f.parent.name,'architecture':c['architecture'],'strategy':c['training_strategy'],'dataset':c['holdout_dataset'],'workers':a['num_workers'],'seed':c['seed'],'augmentation_seed':c['augmentation']['seed'],'augmentation_sha256':c['augmentation']['config_sha256'],'manifest_sha256':a['manifest_sha256'],'label_map_sha256':a['label_map_sha256'],'commit':a['git_commit'],'has_evaluation':(f.parent/'evaluation/results.csv').exists(),'has_marker':(f.parent/'COMPLETE.json').exists(),'n_test':a.get('n_test')})
save(pd.DataFrame(allcfg),'augmentation_all_configs')
# full inventory grouped by run and configuration
runs=base.groupby(G).agg(source_gcs=('source_gcs','first'),checkpoint=('checkpoint_sha256','first'),rows=('value','size')).reset_index();save(runs,'frozen_run_inventory')
# macro comparisons
macro=base[(base.diagnosis=='macro')&base.metric.isin(['auroc','auprc','f1'])]; au=macro[macro.metric=='auroc']; ap=macro[macro.metric=='auprc'];
pair=base[base.metric.isin(['auroc','auprc','f1'])].pivot(index=[H,D,'seed',L,'diagnosis','metric'],columns=S,values='value').reset_index();pair['delta']=pair.structured_lead_dropout-pair.standard;save(pair,'structured_minus_standard');
arch=base[base.metric.isin(['auroc','auprc','f1'])].pivot(index=[S,D,'seed',L,'diagnosis','metric'],columns=H,values='value').reset_index();arch['delta']=arch.waveform_transformer-arch.rescnn;save(arch,'transformer_minus_rescnn');
# seed 42 balanced main means, all matched runs as sensitivity, dataset balanced separately
m42=save(macro[macro.seed==42].groupby([H,S,L,'metric']).value.mean().reset_index(),'seed42_macro_means');mall=save(macro.groupby([H,S,L,'metric']).value.mean().reset_index(),'all_run_macro_means');
# macro robustness interactions each architecture/source/seed
wide=au.pivot(index=G,columns=L,values='value');wide['loss12_to2']=wide[12]-wide[2];rob=wide.reset_index();save(rob,'lead_degradation');
# Compare each unique augmentation run to frozen seed42; check scientific config equality and track exceptions
am=primary.merge(base[base.seed==42],on=K,suffixes=('_aug','_base'),validate='one_to_one');am['delta']=am.value_aug-am.value_base;save(am,'augmentation_matched_primary');
dup=aug.merge(base[base.seed==42],on=K,suffixes=('_aug','_base'),validate='many_to_one');dup['delta']=dup.value_aug-dup.value_base;save(dup,'augmentation_all_alias_sensitivity');
configdiff=[]
for _,r in inv.iterrows():
 apath=A/Path(r.source_gcs).parent.parent/'config.json';a=json.loads(apath.read_text());bpath=A/Path(base[(base[H]==r[H])&(base[S]==r[S])&(base[D]==r[D])&(base.seed==42)].source_gcs.iloc[0]).parent.parent/'config.json';b=json.loads(bpath.read_text());
 diffs=[k for k in ('seed','training','structured_lead_dropout','labels','holdout_dataset','architecture','model','training_strategy','smoke') if a.get(k)!=b.get(k)];rd=[k for k in ('manifest_sha256','label_map_sha256','n_train','n_validation','n_test','threshold_policy','num_workers','git_commit') if a['runtime'].get(k)!=b['runtime'].get(k)];configdiff.append({'run':apath.parent.name,'core_config_differences':';'.join(diffs),'runtime_differences':';'.join(rd),'aug_workers':a['runtime']['num_workers'],'base_workers':b['runtime']['num_workers']})
save(pd.DataFrame(configdiff),'augmentation_config_differences')
# compare bootstrap point estimates to independently keyed metrics, not prediction resampling
snap=next(A.glob('extensions/cpu_analysis_v10/**/snapshots/*/bootstrap_all_metrics.csv')).parent
boot=pd.read_csv(snap/'bootstrap_all_metrics.csv');assert len(boot)==3600;assert len(boot.source_gcs.unique())==360
lookup=base.set_index(K).value; mismatches=[]; maxerr=0
for r in boot.itertuples(index=False):
 for side in ('reference','candidate'):
  key=(getattr(r,side+'_architecture'),getattr(r,side+'_training_strategy'),r.held_out_dataset,r.experiment_seed,getattr(r,side+'_lead_count'),r.diagnosis,r.metric)
  val=lookup.loc[key];err=abs(val-getattr(r,side+'_value'));maxerr=max(maxerr,err)
  if err>1e-10:mismatches.append((key,err))
assert not mismatches
# direct source csv identity and comparison count
bi=pd.read_csv(snap/'bootstrap_source_inventory.csv');bad=[]
for r in bi.itertuples():
 if hashlib.sha256((A/r.path).read_bytes()).hexdigest()!=r.sha256:bad.append(r.path)
assert not bad
boot['ci_positive']=boot.delta_ci_low>0;boot['ci_negative']=boot.delta_ci_high<0
bmacro=boot[boot.diagnosis=='macro'];bs=save(bmacro.groupby(['comparison_kind','metric','candidate_lead_count']).agg(n=('delta','size'),mean_delta=('delta','mean'),positive=('delta',lambda x:(x>0).sum()),ci_positive=('ci_positive','sum'),ci_negative=('ci_negative','sum')).reset_index(),'bootstrap_macro_summary');save(boot,'bootstrap_all_metrics')
# xgboost comparisons balanced seed42
xb=xgb[(xgb.diagnosis=='macro')&xgb.metric.isin(['auroc','auprc','f1'])];xbm=save(xb.groupby([L,'metric']).value.mean().reset_index(),'xgboost_macro_means');xc=macro[macro.seed==42].merge(xb,on=[D,L,'diagnosis','metric','seed'],suffixes=('_dl','_xgb'),validate='many_to_one');xc['delta']=xc.value_dl-xc.value_xgb;save(xc,'dl_minus_xgboost');
# calibration, threshold, errors, importance
cal=load('extensions/cpu_analysis_v11/**/summary/verified_calibration_brier_ece.csv');print('cal columns',list(cal.columns));
cs=save(cal.groupby(['arch','strategy','lead'])[['brier','ece10']].mean().reset_index(),'calibration_means');
th=load('extensions/cpu_analysis_v3/**/sensitivity.csv');thm=save(th[th.diagnosis=='macro'].groupby([H,S,L]).agg(mean_f1_per_lead=('value_per_lead','mean'),mean_f1_shared12=('value_shared_12','mean'),mean_delta=('delta_per_lead_minus_shared_12','mean')).reset_index(),'threshold_sensitivity');
ov=load('extensions/cpu_analysis_v5/**/overlap.csv');ovs=save(ov[ov.diagnosis=='micro_observed_labels'].groupby([S,L])[['disagreement_rate','both_wrong_rate','rescnn_error_rate','transformer_error_rate']].mean().reset_index(),'error_overlap_summary');
imp=load('extensions/cpu_analysis_v6/**/summary/macro_feature_importance.csv');im=save(imp[imp.lead_count==12].groupby('feature').mean_normalized_total_gain.mean().sort_values(ascending=False).reset_index(),'xgboost_12lead_importance');
# perturbation raw probabilities present: actually recompute AUROC/AP for all 100 scenarios
pilot=[];pmax=0
for f in sorted(A.glob('extensions/perturbation_pilot_v1/*/lead_*/*.json')):
 c=json.loads(f.read_text()); rows=c['rows'];labels=np.array([r['labels'] for r in rows]);mask=np.array([r['label_mask'] for r in rows],bool);clean=np.array([r['clean_probability'] for r in rows]);pert=np.array([r['perturbed_probability'] for r in rows]);rec={'run':f.parent.parent.name,'lead':c['lead_count'],'perturbation':c['perturbation'],'n':len(rows),'record_keys_sha256':c['record_keys_sha256'],'clean_reproduction_max_abs':c['baseline_vs_saved_max_abs_diff']}
 for m,fn in [('auroc',roc_auc_score),('auprc',average_precision_score)]:
  v=[]
  for name,probs in [('clean',clean),('perturbed',pert)]:
   score=np.mean([fn(labels[mask[:,i],i],probs[mask[:,i],i]) for i in range(4) if np.unique(labels[mask[:,i],i]).size>1]);v.append(score); pmax=max(pmax,abs(score-c[name+'_metrics']['macro_'+m]));rec[name+'_'+m]=score
  rec['delta_'+m]=v[1]-v[0]
 pilot.append(rec)
pilot=save(pd.DataFrame(pilot),'perturbation_recomputed');assert len(pilot)==100;ps=save(pilot.groupby('perturbation').agg(n=('n','size'),mean_delta_auroc=('delta_auroc','mean'),min_delta_auroc=('delta_auroc','min'),max_delta_auroc=('delta_auroc','max'),mean_delta_auprc=('delta_auprc','mean')).reset_index(),'perturbation_summary')
# check independent V11 item statuses and recorded artifact hashes where available
items=[json.loads(f.read_text()) for f in A.glob('extensions/cpu_analysis_v11/**/items/**/*.json')];audit_counts=collections.Counter((i['task'],i['status']) for i in items);save(pd.DataFrame([{'task':k[0],'status':k[1],'count':v} for k,v in sorted(audit_counts.items())]),'cpu_a_audit_counts');assert len(items)==988
# Summary print
print('base seed counts',runs.seed.value_counts().to_dict(),'primary aug',len(inv[inv.selected]),'markers',inv[inv.selected].complete_marker.sum(),'all aliases',len(inv),'all marker',inv.complete_marker.sum())
print('table checks',pd.DataFrame(checks).agg({'rows':'sum','config_raw_sha_match':'sum','macro_max_abs_error':'max'}).to_dict(),'bootstrap max error',maxerr,'pilot max error',pmax,'pilot clean diff max',pilot.clean_reproduction_max_abs.max())
for l in [12,6,4,3,2]:
 p=pair[(pair.diagnosis=='macro')&(pair.metric=='auroc')&(pair[L]==l)]; print('strategy',l,desc(p), 'seed42',desc(p[p.seed==42])); print('arch',l,arch[(arch.diagnosis=='macro')&(arch.metric=='auroc')&(arch[L]==l)].groupby(S).delta.mean().to_dict())
print('lead loss',rob.groupby([H,S]).loss12_to2.mean()); print('seed42 means',m42[m42.metric=='auroc'].pivot(index=[H,S],columns=L,values='value'));print('xgb means',xbm.pivot(index='metric',columns=L,values='value'));print('xgb 2/12',xc[(xc.metric=='auroc')&xc[L].isin([2,12])].groupby([H+'_dl',S+'_dl',L]).delta.agg(['mean','min','max',lambda x:(x>0).sum()]));print('RQ1 label2',pair[(pair.metric=='auroc')&(pair[L]==2)].groupby('diagnosis').delta.agg(['mean','min','max',lambda x:(x>0).sum()]));print('bootstrap strategy 2',bmacro[(bmacro.comparison_kind=='strategy')&(bmacro.candidate_lead_count==2)].groupby('metric').agg(n=('delta','size'),mean=('delta','mean'),ci_positive=('ci_positive','sum'),ci_negative=('ci_negative','sum')))
print('aug by lead',am[(am.diagnosis=='macro')&(am.metric=='auroc')].groupby(L).delta.agg(['mean','min','max',lambda x:(x>0).sum()])); print('aug 2',am[(am.diagnosis=='macro')&(am.metric=='auroc')&(am[L]==2)][G+['value_base','value_aug','delta','complete_marker']].to_string(index=False));print('aug marker only',desc(am[(am.diagnosis=='macro')&(am.metric=='auroc')&(am[L]==2)&am.complete_marker]));print('duplicate sensitivity',dup[(dup.diagnosis=='macro')&(dup.metric=='auroc')&(dup[L]==2)&(dup[D]=='Chapman-Shaoxing')][['source_gcs_aug','delta']].to_string(index=False));print('config diff',pd.DataFrame(configdiff).value_counts(['core_config_differences','runtime_differences','aug_workers','base_workers']));print('cal',cs.to_string(index=False)); print('threshold',thm.to_string(index=False));print('overlap',ovs.to_string(index=False));print('pilot',ps.to_string(index=False));print('importance',im.head(10));
# plots
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':200})
def finish(fig,name):fig.tight_layout();fig.savefig(F/(name+'.png'),bbox_inches='tight');fig.savefig(F/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.4,4.3))
for (a,s),g in m42[m42.metric=='auroc'].groupby([H,S]):ax.plot(g[L],g.value,marker='o',label=f'{short[a]} / {short[s]}')
ax.plot(xbm[xbm.metric=='auroc'][L],xbm[xbm.metric=='auroc'].value,marker='s',linestyle='--',label='XGBoost / fixed mask');ax.set(xticks=[2,3,4,6,12],xlabel='Available leads',ylabel='Mean held-out macro AUROC',title='Seed 42: equal weight across four held-out sources',ylim=(.55,1));ax.legend(fontsize=8);ax.grid(alpha=.2);finish(fig,'01_seed42_performance')
fig,ax=plt.subplots(figsize=(7.4,4.5));pp=pair[(pair.diagnosis=='macro')&(pair.metric=='auroc')&(pair[L]==2)].copy(); pp['group']=pp[D]+' / '+pp[H].map(short); groups=sorted(pp.group.unique());
for i,g in enumerate(groups):
 z=pp[pp.group==g];ax.scatter(z.delta,[i]*len(z),c=z.seed.map({42:'C0',43:'C1',44:'C2'}),s=32);ax.plot([z.delta.min(),z.delta.max()],[i,i],alpha=.35,color='gray',zorder=0)
ax.axvline(0,color='k',lw=.8);ax.set(yticks=range(len(groups)),yticklabels=groups,xlabel='Structured minus standard macro AUROC',title='Two-lead benefit across all 20 matched seed/source/model pairs');
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0],[0],marker='o',linestyle='',color=c,label=f'Seed {s}') for s,c in [(42,'C0'),(43,'C1'),(44,'C2')]],fontsize=8);finish(fig,'02_two_lead_pairs')
fig,ax=plt.subplots(figsize=(7.5,4.8));p=bmacro[(bmacro.comparison_kind=='strategy')&(bmacro.metric=='auroc')&(bmacro.candidate_lead_count==2)].sort_values(['held_out_dataset','reference_architecture','experiment_seed']);yy=np.arange(len(p));ax.errorbar(p.delta,yy,xerr=[p.delta-p.delta_ci_low,p.delta_ci_high-p.delta],fmt='o',ms=3,capsize=2);ax.axvline(0,color='k',lw=.8);ax.set(yticks=yy,yticklabels=[f'{r.held_out_dataset} / {short[r.reference_architecture]} / {r.experiment_seed}' for r in p.itertuples()],xlabel='Delta macro AUROC (95% paired group-bootstrap CI)',title='Fixed-checkpoint uncertainty: two-lead structured dropout');ax.tick_params(axis='y',labelsize=7);finish(fig,'03_bootstrap_two_lead')
fig,ax=plt.subplots(figsize=(7.5,5.2));p=am[(am.diagnosis=='macro')&(am.metric=='auroc')&(am[L]==2)].sort_values('delta');labels=[f'{r.held_out_dataset} / {short[r.architecture]} / {short[r.training_strategy]}' for r in p.itertuples()];bars=ax.barh(np.arange(len(p)),p.delta,color=['C0' if m else 'C1' for m in p.complete_marker]);ax.axvline(0,color='k',lw=.8);ax.set(yticks=range(len(p)),yticklabels=labels,xlabel='Augmented minus original macro AUROC',title='Clean two-lead augmentation: 14 unique configurations');ax.tick_params(axis='y',labelsize=8);ax.legend(handles=[plt.Rectangle((0,0),1,1,color='C0',label='Completion marker'),plt.Rectangle((0,0),1,1,color='C1',label='No completion marker')],fontsize=8);finish(fig,'04_augmentation_deltas')
fig,ax=plt.subplots(figsize=(7.3,4.2));ax.barh(ps.perturbation,ps.mean_delta_auroc);ax.axvline(0,color='k',lw=.8);ax.set(xlabel='Mean perturbed minus clean macro AUROC',title='Exploratory original-model pilot (128 PTB-XL records)');finish(fig,'05_perturbation_pilot')
fig,ax=plt.subplots(figsize=(7.4,4.3));
for (a,s),g in cs.groupby(['arch','strategy']):ax.plot(g.lead,g.brier,marker='o',label=f'{short[a]} / {short[s]}')
ax.set(xticks=[2,3,4,6,12],xlabel='Available leads',ylabel='Mean per-label Brier score (lower is better)',title='Calibration diagnostics: available original/replication runs');ax.legend(fontsize=8);ax.grid(alpha=.2);finish(fig,'06_brier')
# summary for provenance
json.dump({'macro_max_error':float(pd.DataFrame(checks).macro_max_abs_error.max()),'config_raw_hash_matches':int(pd.DataFrame(checks).config_raw_sha_match.sum()),'metric_tables':len(checks),'bootstrap_point_max_error':maxerr,'bootstrap_source_hashes_verified':len(bi),'pilot_recomputed_max_error':pmax,'pilot_baseline_diff_max':float(pilot.clean_reproduction_max_abs.max()),'audit_items':len(items)},(O/'recomputed_checks.json').open('w'),indent=2)
