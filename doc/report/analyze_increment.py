from pathlib import Path
import pandas as pd, numpy as np, hashlib,json,zipfile,sys,base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
new=Path(sys.argv[1]);old=Path(sys.argv[2]);
res=json.loads((new/'DOWNLOAD_RESULTS.json').read_text()); assert len(res)==189
for x in res:
 f=new/x['local_path']; assert x['status']=='PASS' and f.stat().st_size==x['size'] and hashlib.sha256(f.read_bytes()).hexdigest()==x['sha256'],x['name']
counts={'same':0,'changed':0,'new':0}; diff=[]
for x in res:
 f=old/x['local_path']; state='new' if not f.exists() else ('same' if hashlib.sha256(f.read_bytes()).hexdigest()==x['sha256'] else 'changed');counts[state]+=1;diff.append({'gcs_name':x['name'],'sha256':x['sha256'],'comparison':state})
pd.DataFrame(diff).to_csv(p/'tables/v13_vs_v12_artifacts.csv',index=False)
assert counts=={'same':153,'changed':0,'new':36},counts
root=new/'artifacts/extensions/cpu_analysis_v10/overnight_synthesis/snapshots'
for s in sorted(root.iterdir()):
 m=json.loads((s/'artifact_manifest.json').read_text()); marker=json.loads((s/'COMPLETE.json').read_text());assert marker['source_fingerprint']==m['input_fingerprint'];assert marker['status']=='complete'
 for x in m['files']:
  f=s/x['name']; assert f.stat().st_size==x['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==x['sha256']
 assert len(m['files'])==20
s=root/'20261124T002557Z_48129d35a1'
a=pd.read_csv(s/'lead_dropout_robustness_interaction.csv'); assert len(a)==160
# Independently verify descriptive interaction against original delta columns, not a joint CI.
np.testing.assert_allclose(a.robustness_interaction,a.delta_structured-a.delta_standard,rtol=0,atol=1e-14)
b=a.groupby(['metric','reference_architecture','candidate_lead_count']).robustness_interaction.agg(n='size',mean='mean',minimum='min',maximum='max',positive=lambda x:(x>0).sum()).reset_index();b.to_csv(p/'tables/cpu_b_robustness_interaction_summary.csv',index=False)
assert (b.n==10).all() and (b.positive==10).all()
# Cross-check CPU B's source delta values against the frozen bootstrap table.
base=pd.read_csv(p/'tables/bootstrap_all_metrics.csv')
for suffix in ['standard','structured']:
 for _,r in a.iterrows():
  match=base[(base['comparison_kind']=='lead')&(base['held_out_dataset']==r['held_out_dataset'])&(base['experiment_seed']==r['experiment_seed'])&(base['candidate_architecture']==r['candidate_architecture_'+suffix])&(base['candidate_training_strategy']==r['candidate_training_strategy_'+suffix])&(base['candidate_lead_count']==r['candidate_lead_count'])&(base['diagnosis']=='macro')&(base['metric']==r['metric'])]
  assert len(match)==1, (suffix,r.to_dict());assert abs(match.iloc[0].delta-r['delta_'+suffix])<1e-12
fig,ax=plt.subplots(figsize=(8,3.8));
for arch,marker in [('rescnn','o'),('waveform_transformer','s')]:
 d=b[(b.metric=='auroc')&(b.reference_architecture==arch)].sort_values('candidate_lead_count'); ax.plot(d.candidate_lead_count,d['mean'],marker=marker,label='Residual CNN' if arch=='rescnn' else 'Waveform Transformer',lw=2);ax.fill_between(d.candidate_lead_count.to_numpy(),d.minimum.to_numpy(),d.maximum.to_numpy(),alpha=.15)
ax.axhline(0,lw=.8,color='gray');ax.set_xticks([2,3,4,6]);ax.set_xlabel('Official available leads');ax.set_ylabel('Reduction in AUROC loss');ax.set_title('Structured dropout reduces lead-removal degradation');ax.legend(frameon=False);ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(p/'figures/07_robustness_interaction.pdf');fig.savefig(p/'figures/07_robustness_interaction.png',dpi=220);plt.close(fig)
summary={'v13_artifact_count':len(res),'v13_vs_v12':counts,'latest_two_snapshot_files_verified':40,'robustness_interactions':len(a),'positive_macro_auroc_interactions':int((a.loc[a.metric=='auroc','robustness_interaction']>0).sum()),'positive_macro_auprc_interactions':int((a.loc[a.metric=='auprc','robustness_interaction']>0).sum()),'interpretation':'Descriptive matched difference in within-checkpoint lead degradation; no joint bootstrap interval.'};(p/'incremental_checks.json').write_text(json.dumps(summary,indent=2));print(summary)
