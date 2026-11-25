from pathlib import Path
import zipfile,json,hashlib,glob,io,collections,os,itertools
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent; DATA=Path(os.environ.get("SHIFT_EVIDENCE_DIR",ROOT.parent))
sha=lambda b:hashlib.sha256(b).hexdigest()
def js(z,n):return json.loads(z.read(n))
def csv(z,n):return pd.read_csv(io.BytesIO(z.read(n)))
base=next(DATA.glob('Shift_Happens_Final_Research_*.zip')); v15=next(DATA.glob('Shift_Happens_V15_Consolidated_*.zip')); cut=DATA/'Shift_Happens_Poster_Cutoff_20261125.zip'
z0,z1,z2=map(zipfile.ZipFile,[base,v15,cut]); freeze=js(z2,'POSTER_EVIDENCE_FREEZE.json'); checks={}
for p,z in zip([base,v15,cut],[z0,z1,z2]):
 assert z.testzip() is None
 lines=z.read('SHA256SUMS.txt').decode().splitlines(); assert len(set(z.namelist()))==len(z.namelist())
 for line in lines:
  h,n=line.split('  ',1);assert sha(z.read(n))==h,(p,n)
 if p.name in freeze['baseline_archives_sha256']:assert sha(p.read_bytes())==freeze['baseline_archives_sha256'][p.name]
 checks[p.name]=len(lines)
for k,v in freeze['handoffs'].items():
 n='artifacts/'+v['name'];assert sha(z2.read(n))==v['sha256'];
 if k.endswith('original'):assert z2.read(n)==z1.read(n)
items={}; manifest=[]
for z in [z1,z2]:
 for n in z.namelist():
  if not n.startswith('artifacts/extensions/cpu_analysis_v15_rq') or '/items/' not in n or not n.endswith('.json'):continue
  j=js(z,n); assert j['status']=='PASS';r=j['result']; h=j['result_sha256']; hashes=[sha(json.dumps(r,sort_keys=True,allow_nan=False,**kw).encode()) for kw in [{'separators':(',',':')},{'indent':2}]];assert h in hashes,(n,h)
  k=j.get('fingerprint',j.get('key'));assert k not in items;items[k]=j;manifest.append(dict(path=n,archive=z.filename.split('/')[-1],sha256=sha(z.read(n)),result_sha256=h,identity=k))
assert len(items)==451
A=[];C=[];B=[];P=[];controls=[];other=[];algebra=0
for k,j in items.items():
 r=j['result'];t=j.get('task_id',j.get('task'));inp=j.get('inputs',{});task=inp.get('task',{})
 if 'point_metrics' in r and 'contrasts' in r and 'roles' in r:
  scores={role:{(a['diagnosis'],a['metric']):a['value'] for a in r['point_metrics'][role]} for role in r['roles']}
  for row in r['rows']:
   key=(row['diagnosis'],row['metric']);d=sum(c*scores[role][key] for c,role in zip(r['contrasts'][row['contrast']],r['roles']));assert abs(d-row['delta'])<1e-12;assert row['ci_low']<=row['ci_high'] and row['n_valid']==2000;algebra+=1
   rec={**row,'task_key':k, 'task':t}
   if t in ('unseen','augmentation'):
    rec.update(dict(zip(['architecture','strategy','dataset','seed'],inp['runs'][0]['identity'])),condition=inp['runs'][0]['condition'],mask=task.get('condition'),lead=task.get('lead'),backend=task.get('backend'));A.append(rec)
   elif t=='corruption':rec.update(dict(zip(['architecture','strategy','dataset','seed'],task['identity'])),lead=task['lead'],perturbation=task['perturbation']);C.append(rec)
   else:other.append(rec)
 elif t=='source_probe_condition':
  for name,v in r['bootstrap']['intervals'].items(): B.append(dict(id=r['id'],backend=r['backend'],condition=r['condition'],lead=r['lead'],**dict(zip(['architecture','strategy','dataset','seed'],r['identity'])),probe=name,**v))
 elif t=='matched_representation_comparison':
  for name,v in r['bootstrap']['intervals'].items():P.append(dict(kind=r['kind'],reference=r['reference'],candidate=r['candidate'],same_backend=r['same_extraction_backend'],probe=name,**v))
 elif t=='diagnosis_only_control':controls.append(j)
 else:print('other',t, list(r))
A,C,B,P=map(pd.DataFrame,[A,C,B,P]); assert len(A)==7330 and len(C)==7000 and B.id.nunique()==56 and len(P)==306
for name,df in [('rq1',A),('rq2_probes',B),('rq2_pairs',P),('rq3',C),('task_inventory',pd.DataFrame(manifest))]:df.to_csv(ROOT/'tables'/f'{name}.csv',index=False)
def summarize(df,group,point='delta',ref=0):
 a=df.assign(pos=df[point]>ref,ci_pos=df.ci_low>ref,ci_neg=df.ci_high<ref);return a.groupby(group,dropna=False).agg(n=(point,'size'),mean=(point,'mean'),min=(point,'min'),max=(point,'max'),positive=('pos','sum'),ci_positive=('ci_pos','sum'),ci_negative=('ci_neg','sum')).reset_index()
U=A[(A.task=='unseen')];M=U[U.diagnosis=='macro'];
for name,d in [('unseen_overall',summarize(M,['contrast','metric'])),('unseen_arch',summarize(M[M.contrast=='unseen_strategy'],['condition','architecture','metric'])),('unseen_diagnosis',summarize(U[U.contrast=='unseen_strategy'],['diagnosis','metric'])),('source_probes',summarize(B,['probe'],'point')),('source_pairs',summarize(P,['kind','probe'],'point')),('corruption',summarize(C[(C.diagnosis=='macro')&(C.contrast=='augmentation_robustness_interaction')],['metric','perturbation'])),('corruption_overall',summarize(C[(C.diagnosis=='macro')&(C.contrast=='augmentation_robustness_interaction')],['metric']))]:
 d.to_csv(ROOT/'tables'/f'{name}.csv',index=False);print(name,'\n',d.to_string(index=False))
# Original saved result tables directly from the earlier consolidated archive.
D=[]
for n in z0.namelist():
 if n.endswith('/evaluation/results.csv') and n.startswith(('artifacts/production/','artifacts/replication/','artifacts/extensions/augmentation_mild_v1/')):
  d=csv(z0,n);d['path']=n;D.append(d)
D=pd.concat(D,ignore_index=True);assert len(D)==10150
D.to_csv(ROOT/'tables'/'saved_metrics.csv',index=False)
orig=D[~D.path.str.contains('augmentation_mild_v1')];assert orig.path.nunique()==40
metric=orig[orig.metric.isin(['auroc','auprc','f1'])]; idx=['architecture','held_out_dataset','seed','lead_count','diagnosis','metric'];wide=metric.pivot(index=idx,columns='training_strategy',values='value').reset_index();wide['delta']=wide.structured_lead_dropout-wide.standard
n=next(n for n in z0.namelist() if n.endswith('/bootstrap_all_metrics.csv')); boot=csv(z0,n);strat=boot[boot.comparison_kind=='strategy'];assert len(strat)==1000
b=strat.rename(columns={'candidate_architecture':'architecture','candidate_lead_count':'lead_count','experiment_seed':'seed'});joined=wide.merge(b,on=idx,validate='one_to_one');assert len(joined)==1000 and np.max(np.abs(joined.delta_x-joined.delta_y))<1e-12
wide=wide.merge(b[idx+['delta_ci_low','delta_ci_high']],on=idx,validate='one_to_one').rename(columns={'delta_ci_low':'ci_low','delta_ci_high':'ci_high'});wide.to_csv(ROOT/'tables'/'core_matched.csv',index=False)
for name,d in [('core_macro',summarize(wide[wide.diagnosis=='macro'],['lead_count','metric'])),('core_two_diagnosis',summarize(wide[(wide.lead_count==2)&(wide.diagnosis!='macro')],['diagnosis','metric'])),('core_seed42',metric[(metric.seed==42)&(metric.diagnosis=='macro')].groupby(['architecture','training_strategy','lead_count','metric']).value.mean().reset_index()),('core_seed42_rotation',metric[(metric.seed==42)&(metric.diagnosis=='macro')&(metric.lead_count.isin([2,12]))][['architecture','training_strategy','held_out_dataset','lead_count','metric','value']])]:
 d.to_csv(ROOT/'tables'/f'{name}.csv',index=False);print(name,'\n',d.to_string(index=False)[:6000])
aug=D[D.path.str.contains('augmentation_mild_v1') & (D.diagnosis=='macro') & (D.lead_count==2)&(D.metric.isin(['auroc','auprc','f1']))];keys=['architecture','training_strategy','held_out_dataset','seed','lead_count','diagnosis','metric'];a=aug.merge(orig[keys+['value']],on=keys,suffixes=('_aug','_orig'),validate='many_to_one');a['delta']=a.value_aug-a.value_orig; a['ambiguous']=a.duplicated(keys,False);a.to_csv(ROOT/'tables'/'clean_augmentation.csv',index=False);print('clean augmentation',a[~a.ambiguous].groupby('metric').delta.agg(['count','mean',lambda x:(x>0).sum()]));
# Recovery mapping and independent hash checks
print('checks',checks,'algebra',algebra)
(ROOT/'verification.json').write_text(json.dumps({'archive_checksums_verified':checks,'handoffs_verified':5,'task_records_verified':len(items),'point_contrast_algebra_rows_verified':algebra,'core_strategy_rows_reconciled':len(joined),'cutoff':freeze,'limitations':['No fresh inference, bootstrap binary or raw waveform re-evaluation.','Point contrast algebra verified against saved component metrics; interval endpoints preserved from verified worker results.']},indent=2))
# Exact recovery queue reconciliation, including original failed fingerprints.
h={k:js(z2,'artifacts/'+v['name']) for k,v in freeze['handoffs'].items()}
old_fail={i['fingerprint'] for i in h['A_original']['items'] if i['status']=='FAIL'}
new_fail={i['supersedes_failed_fingerprint'] for i in h['A_recovery']['items']};assert old_fail==new_fail and len(old_fail)==4
for i in h['A_recovery']['items']:assert sha(z2.read('artifacts/'+i['path']))==i['sha256']
ri=js(z2,'recovery_task_index.json');assert len(ri)==9
for i in ri:assert items[i['key']]['result_sha256']==i['result_sha256'] and items[i['key']]==js(z2,'artifacts/'+i['object'])
assert h['B_recovery']['combined_successful_tasks']==162 and not h['B_recovery']['missing_conditions'] and not h['B_recovery']['missing_pairs']
old=h['B_original'];print('B old missing',old['missing_conditions'],old['missing_pairs'])
new=[items[i['key']]['result'] for i in ri if i['worker']=='B'];assert {r['id'] for r in new if 'id' in r}==set(old['missing_conditions'])
assert {(r['reference'],r['candidate'],r['kind']) for r in new if 'reference' in r}=={tuple(x) for x in old['missing_pairs']}
# Matched probe point estimates equal the corresponding primary point differences.
bi=B.pivot(index='id',columns='probe',values='point');mp={'neural_candidate_minus_reference':'neural_only','combined_candidate_minus_reference':'neural_plus_diagnoses','centered_candidate_minus_reference':'pattern_centered'}
for p in P.itertuples():assert abs(p.point-(bi.loc[p.candidate,mp[p.probe]]-bi.loc[p.reference,mp[p.probe]]))<1e-12
assert B[B.probe.isin(['neural_only','pattern_centered'])].ci_low.min()>1/3
# Match four-way robustness interactions to core saved metrics.
R=[]; origindex=orig.set_index(['checkpoint_sha256','lead_count','diagnosis','metric']).value
for n in z0.namelist():
 if '/cpu_analysis_v14/items/robustness_interaction_L' not in n:continue
 j=js(z0,n);assert j['status']=='PASS';rs=j['inputs']['runs']; rr=j['result'];lead=int(n.split('robustness_interaction_L')[1].split('/')[0]);
 # Roles are determined by stored strategy, with both checkpoints evaluated at both leads.
 st=next(x['experiment']['checkpoint_sha256'] for x in rs if x['experiment']['training_strategy']=='standard');sd=next(x['experiment']['checkpoint_sha256'] for x in rs if x['experiment']['training_strategy']=='structured_lead_dropout')
 for row in rr['rows']:
  d,m=row['diagnosis'],row['metric'];v=origindex.loc[(st,12,d,m)]-origindex.loc[(st,lead,d,m)]-origindex.loc[(sd,12,d,m)]+origindex.loc[(sd,lead,d,m)];assert abs(v-row['delta'])<1e-12;R.append({**row,'lead':lead,'source':n})
R=pd.DataFrame(R);assert len(R)==800; R.to_csv(ROOT/'tables'/'core_robustness_interactions.csv',index=False);print('core interaction macro',summarize(R[R.diagnosis=='macro'],['metric','lead']).to_string(index=False));print('positive core interactions',sum((R.diagnosis=='macro')&(R.ci_low>0)))
# XGBoost baseline directly from its historical evaluation tables, not derived report prose.
zx=zipfile.ZipFile(next(DATA.glob('Shift_Happens_Research_Results_20261124*.zip'))); xx=[]
for n in zx.namelist():
 if '/xgboost/' in n and n.endswith('/evaluation/results.csv'):
  xx.append(csv(zx,n))
X=pd.concat(xx,ignore_index=True);assert X.held_out_dataset.nunique()==4;X.to_csv(ROOT/'tables'/'xgboost_saved_metrics.csv',index=False)
Xmean=X[(X.diagnosis=='macro')&(X.metric.isin(['auroc','auprc','f1']))].groupby(['lead_count','metric']).value.mean().reset_index(); Xmean.to_csv(ROOT/'tables'/'xgboost_means.csv',index=False);print(Xmean.to_string(index=False))
verify=json.loads((ROOT/'verification.json').read_text());verify.update({'recovery_tasks_verified':9,'rq1_failed_fingerprints_resolved':4,'rq2_pair_point_differences_verified':len(P),'official_robustness_interaction_rows_verified':len(R),'xgboost_evaluation_tables':len(xx),'xgboost_source_archive_sha256':sha(Path(zx.filename).read_bytes())});(ROOT/'verification.json').write_text(json.dumps(verify,indent=2))
# Secondary corruption contrasts, using exact parent task identities and hashes.
lookup=C.set_index(['task_key','contrast','diagnosis','metric']).delta
secondary=[]
for j in items.values():
 r=j['result']
 if 'pair' not in r or 'dependencies' not in r or 'n_perturbations' not in r:continue
 deps={d['perturbation']:d for d in r['dependencies']}
 for d in deps.values():
  for role in ['reference','candidate']:assert items[d[role]]['result_sha256']==d[role+'_result_sha256']
 for row in r['rows']:
  d=deps[row['perturbation']]; k=(row['contrast'].removeprefix('candidate_minus_reference_'),row['diagnosis'],row['metric']);assert abs(lookup.loc[(d['candidate'],*k)]-lookup.loc[(d['reference'],*k)]-row['delta'])<1e-12;assert row['n_valid']==2000 and row['ci_low']<=row['ci_high'];secondary.append({**row,**r['pair']})
assert len(secondary)==6000
pd.DataFrame(secondary).to_csv(ROOT/'tables'/'rq3_secondary.csv',index=False)
# Source-probe balanced accuracy independently calculated from confusion matrices.
count=0
for j in items.values():
 r=j['result']
 if 'primary_report' not in r or 'centered' not in r:continue
 vals={}
 for probe,m in [('neural_only',r['primary_report']['metrics']),('neural_plus_diagnoses',r['combined']),('pattern_centered',r['centered']),('label_only',r['label_only'])]:
  mat=np.asarray(m['confusion_matrix']);assert mat.shape==(3,3) and (mat.sum(1)>0).all();v=np.mean(np.diag(mat)/mat.sum(1));assert abs(v-m['balanced_accuracy'])<1e-12;vals[probe]=v
 vals.update(centered_minus_neural=vals['pattern_centered']-vals['neural_only'],combined_minus_label_only=vals['neural_plus_diagnoses']-vals['label_only'],neural_minus_label_only=vals['neural_only']-vals['label_only'])
 for probe,v in vals.items():assert abs(v-r['bootstrap']['intervals'][probe]['point'])<1e-12;count+=1
assert count==392
# Alias sensitivity: all four possible combinations, no selection based on outcomes.
amb=a[(a.metric=='auroc')&a.ambiguous];unamb=a[(a.metric=='auroc')&~a.ambiguous]; choices=[g.to_dict('records') for _,g in amb.groupby(keys)];assert [len(g) for g in choices]==[2,2]
ss=[]
for pair in itertools.product(*choices):
 d=list(unamb.delta)+[x['delta'] for x in pair];ss.append(dict(alias_1=pair[0]['path'],alias_2=pair[1]['path'],mean=np.mean(d),positive=sum(v>0 for v in d),n=len(d)))
pd.DataFrame(ss).to_csv(ROOT/'tables'/'augmentation_alias_sensitivity.csv',index=False)
verify.update({'rq3_secondary_point_rows_verified':len(secondary),'rq2_probe_points_verified_from_confusion_matrices':count,'rq2_recovered_pairs_exact_match':4,'archive_sha256':{p.name:sha(p.read_bytes()) for p in [base,v15,cut]},'frozen_commit':'73a98b52d4013ce0c06640b3518286d003236348','extension_commit':'4d64b1cdd2910f1da7f99a583e31c8d15929b2ac'});(ROOT/'verification.json').write_text(json.dumps(verify,indent=2))
