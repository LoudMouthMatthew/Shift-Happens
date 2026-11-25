import json,zipfile,glob,hashlib,collections,sys
from pathlib import Path
import pandas as pd,numpy as np
W=Path(__file__).resolve().parent; O=W/'tables';O.mkdir(exist_ok=True)
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else glob.glob('/mnt/data/Shift_Happens_Final_Research*')[0]); names=set(z.namelist()); read=lambda n:json.loads(z.read(n)); sha=lambda b:hashlib.sha256(b).hexdigest()
checks=z.read('SHA256SUMS.txt').decode().splitlines(); assert len(names)==len(checks)+1==len(z.namelist());assert z.testzip() is None
for line in checks:
 h,n=line.split('  ',1);assert sha(z.read(n))==h,n
s=read('EXPORT_SUMMARY.json'); inv={e['name']:e for e in read('gcs_inventory.json')}; ri={r['prefix']:r for r in read('run_index.json')}
for k,v in s['authoritative_handoff_checks'].items():assert sha(z.read('artifacts/'+v['path']))==v['expected_sha256'],k
print('verified archive',len(checks),flush=True)
def items(f):return [(n.removeprefix('artifacts/'),read(n)) for n in sorted(names) if '/'+f+'/' in n and n.endswith('.json')]
def save(name,rows):
 df=pd.DataFrame(rows);df.to_csv(O/(name+'.csv'),index=False);return df
u=[];c=[];em=[];refs={};modes=collections.Counter();used=set()
metrics=['macro_auroc','macro_auprc','macro_f1']+[f'{l}/{m}' for l in ['y_NSR','y_SB','y_STach','y_TAb'] for m in ['auroc','auprc','f1']]
for fam in ['unseen','corruption','embedding']:
 for n,d in items('gpu_inference_v8/items/'+fam):
  r=d['result'];o=r['outputs'];spec=r['spec'];a,b=spec['runs'];arch,strategy,source,seed=a['key'];modes[spec['precision']]+=1
  for x in [a,b]:
   actual=ri[x['path']];assert actual['checkpoint_sha256_declared']==x['checkpoint_sha256'];assert actual['evaluation_sha256']==x['evaluation_sha256'];used.add(x['checkpoint_sha256'])
  base=dict(object=n,architecture=arch,source=source,seed=seed,condition='augmented' if a['augmented'] else 'original',run0=a['path'],run1=b['path'],mask_or_lead=d['task']['condition'],precision=spec['precision'])
  if fam=='unseen':
   for m in metrics:
    x,y=[t[m] for t in o['metrics']];p,q=[t[m] for t in o['official_saved_reference_metrics']];assert np.isclose(y-x,o['structured_minus_standard'][m]);u.append(dict(base,metric=m,standard=x,structured=y,gain=y-x,official_gain=q-p,standard_unseen_minus_official=x-p,structured_unseen_minus_official=y-q,n_test=o['n_test']))
  elif fam=='corruption':
   for perturb,delta in o['augmentation_robustness_interaction'].items():
    for m in metrics:
     x,y=o['metrics'];oc,op,ac,ap=x['clean'][m],x['corrupted'][perturb][m],y['clean'][m],y['corrupted'][perturb][m];v=(oc-op)-(ac-ap);assert np.isclose(v,delta[m]);c.append(dict(base,strategy=strategy,perturbation=perturb,metric=m,original_clean=oc,original_corrupt=op,augmented_clean=ac,augmented_corrupt=ap,interaction=v,absolute_corrupt_gain=ap-op,n_test=o['n_test']))
  else:em.append(dict(base,representation=o['representation'],split_policy=o['split_policy'],train_manifest=o['manifests']['train']['name'],val_manifest=o['manifests']['val']['name']))
  for ref in ([o['test'],o['val']] if fam=='unseen' else [o['test']] if fam=='corruption' else list(o['manifests'].values())):
   rn=ref['name'];raw=z.read('artifacts/'+rn);assert sha(raw)==ref['sha256'];assert inv[rn]['generation']==ref['generation'] and len(raw)==ref['bytes']==inv[rn]['bytes'];refs[rn]=read('artifacts/'+rn)
print('manifest sample',str(next(iter(refs.values())))[:1000],flush=True)
U=save('gpu_unseen_metric_rows',u);C=save('gpu_corruption_metric_rows',c);E=save('gpu_embedding_groups',em)
cb=[];probes=[];labels=[];f=[];ac=[]
for n,d in items('cpu_engineering_v14/items/unseen_named_mask'):
 r=d['result'];p=d['inputs']['run']['directory'];a,st,src,seed=ri[p]['identity'];cb.append(dict(object=n,architecture=a,strategy=st,source=src,seed=seed,mask=r['mask_name'],run=p,**{m:r['metrics'][m] for m in metrics}))
B=save('cpu_b_unseen_individual',cb);bp=B.pivot(index=['architecture','source','seed','mask'],columns='strategy',values='macro_auroc').reset_index();bp['gain']=bp['structured_lead_dropout']-bp['standard'];bp.to_csv(O/'cpu_b_unseen_pairs.csv',index=False)
for n,d in items('cpu_engineering_v14/items/development_source_probe'):
 r=d['result']['report'];p=d['inputs']['run']['directory'];a,st,src,seed=ri[p]['identity'];probes.append(dict(object=n,source=src,architecture=a,strategy=st,seed=seed,lead=d['inputs']['condition'],balanced_accuracy=r['metrics']['balanced_accuracy'],accuracy=r['metrics']['accuracy'],n_train=r['n_train'],n_val=r['n_eval']))
for n,d in items('cpu_engineering_v14/items/development_label_source_control'):
 r=d['result'];labels.append(dict(object=n,source=r['holdout'],label_only=r['label_only']['balanced_accuracy']))
P=save('neural_probes',probes);L=save('label_controls',labels)
for n,d in items('cpu_diagnostics_v14/items/feature_source_probe'):
 r=d['result'];f.append(dict(object=n,source=r['holdout'],lead=r['lead'],features=r['features_only']['balanced_accuracy'],features_labels=r['features_plus_diagnoses']['balanced_accuracy'],centered=r['diagnosis_pattern_centered_features']['balanced_accuracy']))
for n,d in items('cpu_diagnostics_v14/items/acquisition_source_probe'):
 r=d['result'];ac.append(dict(object=n,source=r['holdout'],acquisition=r['balanced_accuracy']))
F=save('engineered_source_probes',f);AC=save('acquisition_source_probes',ac)
bs=[];trans=[]
for fam in ['augmentation_bootstrap','robustness_interaction','core_prediction_transitions']:
 for lead in ([2,3,4,6,12] if fam=='augmentation_bootstrap' else [2,3,4,6]):
  for n,d in items(f'cpu_analysis_v14/items/{fam}_L{lead}'):
   rr=d['inputs']['runs'];ex=rr[0]['experiment'];paths=[x['evaluation_object']['name'].removesuffix('/evaluation/evaluation.json') for x in rr];base=dict(object=n,family=fam,lead=lead,architecture=ex['architecture'],source=ex['held_out_dataset'],strategy=ex['training_strategy'],seed=ex['seed'],run_paths=';'.join(paths));
   for row in d['result']['rows']:(trans if fam=='core_prediction_transitions' else bs).append(dict(base,**row))
BS=save('cpu_a_bootstrap_rows',bs);T=save('cpu_a_transition_rows',trans)
M=pd.read_csv(z.open('consolidated_macro_metrics.csv'));a=M[M.condition=='augmented'];b=M[M.condition=='original'];keys=['architecture','training_strategy','held_out_dataset','seed','lead_count','metric'];A=a.merge(b,on=keys,suffixes=('_aug','_orig'));A['delta']=A.value_aug-A.value_orig;A['evaluation_generation']=A.run_prefix_aug.map(lambda p:inv[p+'/evaluation/evaluation.json']['generation']);A['earliest_alias']=A.evaluation_generation==A.groupby(keys).evaluation_generation.transform('min');A.to_csv(O/'clean_augmentation_contrasts.csv',index=False)
for fam in ['dataset_shift','selected_v16_claim_audit','table_sensitivity','record_bootstrap_sensitivity','persistent_errors','existing_bootstrap_synthesis']:
 (W/(fam+'.json')).write_text(json.dumps([{'object':n,'result':d['result']} for n,d in items('cpu_diagnostics_v14/items/'+fam)],indent=2))
fail=[]
for n,d in items('cpu_engineering_v14/attempts'):
 inp=d.get('inputs',{});run=inp.get('run',inp);fail.append(dict(object=n,error=d.get('error'),checkpoint=run.get('checkpoint_sha256'),run=run.get('directory'),condition=inp.get('condition'),task=d.get('task')))
FAIL=save('cpu_b_failure_attempts',fail)
print('GPU unseen',U[U.metric=='macro_auroc'].groupby(['condition','architecture']).gain.agg(['count','mean','min','max',lambda x:(x>0).sum()]).to_string());print('CPU B',bp.to_string(index=False));print('corrupt',C[C.metric.str.startswith('macro')].groupby('metric').interaction.agg(['count','mean',lambda x:(x>0).sum()]).to_string());print('corrupt by lead',C[C.metric=='macro_auroc'].groupby(['perturbation','mask_or_lead']).interaction.agg(['mean',lambda x:(x>0).sum()]).to_string());print('bootstrap',BS[BS.diagnosis=='macro'].groupby(['family','lead','metric']).apply(lambda g:pd.Series({'n':len(g),'mean':g.delta.mean(),'pos':(g.delta>0).sum(),'ci_pos':(g.ci_low>0).sum(),'ci_neg':(g.ci_high<0).sum(),'valid_min':g.n_valid.min()})).to_string());print('aug clean',A[(A.metric=='auroc')&A.earliest_alias].groupby('lead_count').delta.agg(['count','mean',lambda x:(x>0).sum()]).to_string());print('sources',F[F.lead.isin([2,12])].merge(L,on='source').merge(AC,on='source')[['source','lead','features','centered','features_labels','label_only','acquisition']].to_string(index=False));print('transitions',T[T.lead==2].groupby(['architecture','strategy']).decision_flip_rate.mean().to_string());print('fail',len(FAIL),FAIL.checkpoint.nunique(),len(set(FAIL.checkpoint)-used));
summary={'archive_files_verified':len(checks),'inventory_count':len(inv),'handoffs':s['authoritative_handoff_checks'],'gpu_manifest_count':len(refs),'precision':dict(modes),'run_report':s['run_identity_report'],'cpu_a_null_fields':s['cpu_a_recovery']['undefined_field_locations'],'worker_reports':s['worker_reports']};chunks=set()
for name,m in refs.items():
 for ch in m['chunks']:
  rn=ch['artifact']['name'];e=inv[rn];assert e['generation']==ch['artifact']['generation'] and e['bytes']==ch['artifact']['bytes'];assert rn not in chunks;chunks.add(rn)
summary['chunk_count']=len(chunks);(W/'audit.json').write_text(json.dumps(summary,indent=2));print('chunks',len(chunks),flush=True)
