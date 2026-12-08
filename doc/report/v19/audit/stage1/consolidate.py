from pathlib import Path
import zipfile,json,hashlib,io,collections,glob,ast
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
D=Path('/mnt/data'); O=Path(__file__).parent; T=O/'tables';T.mkdir(exist_ok=True)
sha=lambda x:hashlib.sha256(x).hexdigest()
fp=lambda x:sha(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
patterns=['*Research_Results_20261124*zip','*Final_Research_20261125*zip','*V15_Consolidated*zip','*Poster_Cutoff*zip','*20261201*zip','*20261202*zip','*20261203*zip']
zs=[zipfile.ZipFile(next(D.glob(p))) for p in patterns]; v18=zipfile.ZipFile(D/'v18_github_upload/Shifts_Happen_Handoff_v18.zip'); old18=zipfile.ZipFile(D/'Shifts_Happen_Handoff_v18.zip')
idx={}; inv={}; have=set(); archive_audit=[]; conflicts=[]; refs={}; reasons=collections.defaultdict(set)
def j(z,n):return json.loads(z.read(n))
def dump(n,x): (O/n).write_text(json.dumps(x,indent=2,sort_keys=True,default=str)+'\n')
def get(n):
 if n.startswith('artifacts/'):n=n[10:]
 z,p=idx[n];return z.read(p)
def js(n):return json.loads(get(n))
def df(z,n):return pd.read_csv(io.BytesIO(z.read(n)))
def out(n,x):x.to_csv(T/(n+'.csv'),index=False)
for z in zs+[v18]:
 names=z.namelist();assert len(names)==len(set(names));assert z.testzip() is None
 count=0
 if 'SHA256SUMS.txt' in names:
  for l in z.read('SHA256SUMS.txt').decode().splitlines():
   h,n=l.split('  ',1);assert sha(z.read(n))==h,(z.filename,n);count+=1
 archive_audit.append(dict(archive=Path(z.filename).name,zip_sha256=sha(Path(z.filename).read_bytes()),members=len(names),manifest_hashes_verified=count))
 if z==v18:continue
 for n in names:
  if n.startswith('artifacts/') and not n.endswith('/'):
   k=n[10:];
   if k in idx and sha(get(k))!=sha(z.read(n)):conflicts.append({'name':k,'earlier':Path(idx[k][0].filename).name,'later':Path(z.filename).name})
   idx[k]=(z,n)
 for n in ('gcs_inventory.json','gcs_full_inventory.json','supplementary_inventory.json'):
  if n in names:
   for r in j(z,n):
    if not isinstance(r,dict) or 'name' not in r:continue
    r=dict(r);r['bytes']=int(r.get('bytes',r.get('size',0)));r['generation']=int(r['generation']);inv[(r['name'],r['generation'])]=r
 for n in ('download_manifest.json','download_results.json'):
  if n in names:
   rr=j(z,n)
   if isinstance(rr,list):
    for r in rr:
     if isinstance(r,dict) and r.get('generation') and r.get('local_path') in names and r.get('status') in ('PASS','REUSED','DOWNLOADED'):
      have.add((r['name'],int(r['generation'])))
print('archive verified',archive_audit,'conflicting copies',len(conflicts),flush=True)
# select original V15 tasks + cutoff recoveries, V16 only new tasks, V17 items. Dedup by path and result hash.
items={}; counts=collections.Counter(); A=[];B=[];P=[];C=[];v17=[];conditional=[];excluded=[]; algebra=0
for n in sorted(idx):
 if '/items/' not in n or not n.endswith('.json') or not n.startswith('extensions/cpu_analysis_v1'):continue
 if not any(f'cpu_analysis_v{i}_rq' in n for i in (15,16,17)):continue
 a=js(n)
 if a.get('status')!='PASS' or 'result_sha256' not in a:continue
 r=a['result'];assert a['result_sha256'] in (fp(r),sha(json.dumps(r,sort_keys=True,indent=2,allow_nan=False).encode())),n
 items[n]=a;counts[n.split('/')[1]+'/'+n.split('/')[3]]+=1
 if isinstance(r,dict) and all(k in r for k in ('roles','contrasts','point_metrics','rows')):
  scores={role:{(x['diagnosis'],x['metric']):x['value'] for x in r['point_metrics'][role]} for role in r['roles']}
  for row in r['rows']:
   k=(row['diagnosis'],row['metric']);delta=sum(c*scores[role][k] for c,role in zip(r['contrasts'][row['contrast']],r['roles']));assert abs(delta-row['delta'])<1e-10,(n,row);assert row['ci_low']<=row['ci_high'];algebra+=1
print('task hashes',len(items),'algebra rows',algebra,flush=True)
# manuscript baseline tables identical between two versions
for n in v18.namelist():
 if n.startswith('tables/') and n in old18.namelist():assert v18.read(n)==old18.read(n),n
# authoritative V17 handoff and exports
last=max(n for n in idx if 'cpu_analysis_v17_rq1/sessions/' in n and n.endswith('/FINAL_HANDOFF.json')); h=js(last);session=last.rsplit('/',1)[0]
assert h['new_official_intervals']==340 and h['new_unseen_intervals']==1120 and h['original_model_count']==48 and h['worker_error'] is None
readcsv=lambda n:pd.read_csv(io.BytesIO(get(n)))
points=readcsv(session+'/original_point_metrics.csv');assert len(points)==1200;out('original_point_metrics',points)
new=readcsv(session+'/v17_contrast_rows.csv');reuse=readcsv(session+'/v16_reused_contrasts.csv');assert len(new)==1460 and len(reuse)==620
for name in reuse.loc[reuse.kind=='unseen','previous_item'].unique():
 a=js(name); ref=a['inputs']['record'];assert sha(get(ref['name']))==ref['sha256'];gpu=js(ref['name'])['result'];arch,_,source,seed=gpu['spec']['runs'][0]['key'];m=reuse.previous_item==name
 for k,v in {'architecture':arch,'held_out_dataset':source,'seed':seed,'lead':len(gpu['outputs']['lead_names']),'condition':gpu['spec']['task']['condition'],'backend':gpu['spec']['backend']}.items():reuse.loc[m,k]=v

# reconstruct new 1460 CIs from underlying cache blocks, check exported rows via merge
cache={}; ci=[]; taskrows=[]
for n,a in items.items():
 if 'cpu_analysis_v17_rq1/items/' not in n:continue
 r=a['result'];meta=a['spec']['metadata']
 if 'score_cache_keys' not in r:continue
 arr=[]
 for key in r['score_cache_keys']:
  if key not in cache:
   base='extensions/cpu_analysis_v17_rq1/score_cache/'+key+'/';pr=js(base+'protocol.json');assert fp(pr)==key
   vals=np.concatenate([np.load(io.BytesIO(get(base+f'{i:04d}.npy')),allow_pickle=False) for i in range(0,2000,250)]);assert vals.shape==(2000,10) and np.isfinite(vals).all();cache[key]=vals
  arr.append(cache[key])
 for contrast,c in r['contrasts'].items():
  v=np.einsum('m,mbs->bs',np.array(c),np.array(arr)); rr=[x for x in r['rows'] if x['contrast']==contrast];assert len(rr)==10
  for i,x in enumerate(rr):
   lo,hi=np.quantile(v[:,i],[.025,.975]);se=v[:,i].std(ddof=1);err=max(abs(lo-x['ci_low']),abs(hi-x['ci_high']),abs(se-x['se']));assert err<1e-12,(n,x,err);ci.append({'artifact':n,'contrast':contrast,'diagnosis':x['diagnosis'],'metric':x['metric'],'max_absolute_error':err});taskrows.append({**meta,**x,'artifact':n})
assert len(ci)==1460;out('v17_interval_reconstruction',pd.DataFrame(ci));out('v17_task_rows',pd.DataFrame(taskrows));print('all 1460 V17 CIs reconstructed from',len(cache),'score caches',flush=True)
# Reconcile exported V17 tables with task records
keys=['architecture','held_out_dataset','seed','lead','kind','contrast','diagnosis','metric','condition']; tr=pd.DataFrame(taskrows);comp=new.merge(tr,on=keys,validate='one_to_one');assert len(comp)==1460
for col in ('delta','ci_low','ci_high','se'):assert np.max(abs(comp[col+'_x']-comp[col+'_y']))<1e-12
# Original strategy AUROC/AP from V18 and V16/V17; F1 point only for new pairs (no CI invented).
core=df(v18,'tables/core_matched.csv').rename(columns={'lead_count':'lead'}); core['evidence']='V18';add=pd.concat([reuse,new],ignore_index=True);add=add[(add.kind=='new_replication')&(add.contrast=='strategy')].copy();assert len(add)==200
key=['architecture','held_out_dataset','seed','lead','diagnosis','metric'];wide=points.melt(id_vars=['architecture','held_out_dataset','seed','lead','diagnosis','strategy'],value_vars=['auroc','auprc','f1'],var_name='metric',value_name='value').pivot(index=key,columns='strategy',values='value').reset_index();wide['delta']=wide.structured_lead_dropout-wide.standard
base=core[key+['ci_low','ci_high','evidence']];a=add[key+['ci_low','ci_high']].copy();a['evidence']='V16/V17';base=pd.concat([base,a]);assert not base.duplicated(key).any();allcore=wide.merge(base,on=key,how='left',validate='one_to_one');assert len(allcore)==1800;assert allcore[allcore.metric.isin(['auroc','auprc'])].ci_low.notna().all();out('core_matched',allcore)
def summarize(x,groups,point='delta'):
 return x.assign(pos=x[point]>0,ci_pos=x.ci_low>0,ci_neg=x.ci_high<0,ci_available=x.ci_low.notna()).groupby(groups,dropna=False).agg(n=(point,'size'),mean=(point,'mean'),min=(point,'min'),max=(point,'max'),positive=('pos','sum'),ci_positive=('ci_pos','sum'),ci_negative=('ci_neg','sum'),ci_available=('ci_available','sum')).reset_index()
out('core_macro',summarize(allcore[allcore.diagnosis=='macro'],['lead','metric']))
# unified unseen task identities, normalize historical fields
u=df(v18,'tables/rq1.csv');u=u[u.task=='unseen'].rename(columns={'dataset':'held_out_dataset','condition':'training_condition','mask':'condition'});u['evidence']='V15'; u2=add.iloc[0:0] # explicit separate extraction
u2=pd.concat([reuse,new],ignore_index=True);u2=u2[u2.kind=='unseen'].copy();u2['training_condition']='original';u2['evidence']='V16/V17';u=pd.concat([u,u2],ignore_index=True);uk=['architecture','held_out_dataset','seed','training_condition','condition','contrast','diagnosis','metric'];assert len(u)==8680 and not u.duplicated(uk).any(),u[u.duplicated(uk,False)][uk];out('unseen_contrasts',u);out('unseen_macro',summarize(u[u.diagnosis=='macro'],['contrast','metric']));out('unseen_by_architecture',summarize(u[(u.diagnosis=='macro')&(u.contrast=='unseen_strategy')],['training_condition','architecture','metric']))
# RQ2 use exact pinned primary inputs from supplied V17 code, not arbitrary duplicates
source=(D/'shift_final_workers/CPU_B_V17_Cell_1.py').read_text();tree=ast.parse(source)
def literal(name):return ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id==name for y in x.targets)))
pins=literal('PROBE_PINS');controls=literal('CONTROL_PINS'); probes={};ctrl={};
for key,ref in pins.items():assert sha(get(ref['name']))==ref['sha256'];probes[key]=js(ref['name'])['result']
for key,ref in controls.items():assert sha(get(ref['name']))==ref['sha256'];ctrl[key]=js(ref['name'])['result']
for cid,r in probes.items():
 for name,v in r['bootstrap']['intervals'].items():B.append(dict(id=cid,backend=r['backend'],condition=r['condition'],lead=r['lead'],**dict(zip(['architecture','strategy','dataset','seed'],r['identity'])),probe=name,**v))
b=pd.DataFrame(B);assert len(b)==420;out('rq2_probes',b)
p=df(v18,'tables/rq2_pairs.csv');bn=max(n for n in idx if 'cpu_analysis_v17_rq2/sessions/' in n and n.endswith('/recovered_pair_intervals.csv'));b17=readcsv(bn).rename(columns={'same_extraction_backend':'same_backend','contrast':'probe'});p=pd.concat([p,b17],ignore_index=True);assert len(p)==348 and not p.duplicated(['kind','reference','candidate','probe']).any();bi=b.pivot(index='id',columns='probe',values='point');mp={'neural_candidate_minus_reference':'neural_only','combined_candidate_minus_reference':'neural_plus_diagnoses','centered_candidate_minus_reference':'pattern_centered'}
for row in p.itertuples():assert abs(row.point-(bi.loc[row.candidate,mp[row.probe]]-bi.loc[row.reference,mp[row.probe]]))<1e-12
out('rq2_pairs',p);out('rq2_probe_summary',summarize(b,['probe'],'point'));out('rq2_pair_summary',summarize(p,['kind','probe'],'point'))
for n in ['diagnosis_conditional_corrected.csv','conditional_exclusions.csv']:out(n[:-4],readcsv(bn.rsplit('/',1)[0]+'/'+n))
# RQ3 baseline unchanged, retain provenance and no heldout selection
for n in ['rq3','rq3_secondary','corruption','corruption_overall','clean_augmentation','augmentation_alias_sensitivity','xgboost_saved_metrics','xgboost_means']:
 out(n,df(v18,'tables/'+n+'.csv'))
# Frozen split and source identities, exact hashes against handoff
rot={}; labs=['y_NSR','y_SB','y_STach','y_TAb'];split=[];prevalence=[]
for s in ['Georgia','Chapman-Shaoxing','PTB-XL','Ningbo']:
 n=next(n for n in idx if 'cpu_analysis_v17_rq1/references/manifests/' in n and n.endswith('rotation_heldout_'+s+'.csv.gz'));raw=get(n);assert sha(raw)==h['method']['manifest_hashes'][s];r=pd.read_csv(io.BytesIO(raw),compression='gzip',dtype=str,keep_default_na=False);assert len(r)==75653 and r.record_key.is_unique and ((r.dataset==s)==(r.split=='test')).all();assert r[labs].isin(['0','1']).all().all();assert (r.training_eligible=='1').all() and (r.signal_eligible=='1').all()
 for col in ('group_id','patient_id','physical_sha256'):
  k=[col] if col=='physical_sha256' else ['dataset',col];assert r[r[col]!=''].groupby(k).split.nunique().max()==1
 rot[s]=r
 for sp,g in r.groupby('split'):split.append({'held_out_dataset':s,'split':sp,'records':len(g),'groups':g.group_id.nunique(),**{l:int(g[l].astype(int).sum()) for l in labs}})
for s,g in rot['Georgia'].groupby('dataset'):prevalence.append({'dataset':s,'records':len(g),**{l:int(g[l].astype(int).sum()) for l in labs},**{l+'_prevalence':g[l].astype(int).mean() for l in labs}})
out('dataset_prevalence',pd.DataFrame(prevalence));out('split_audit',pd.DataFrame(split))
# Direct independent BA point metrics and conditional stratum scores
pointcheck=0; strata_check=0; cond=readcsv(bn.rsplit('/',1)[0]+'/diagnosis_conditional_corrected.csv');excl=readcsv(bn.rsplit('/',1)[0]+'/conditional_exclusions.csv')
for cid,r in probes.items():
 s=r['identity'][2];rr=rot[s].query("split=='val'").sort_values('record_key',kind='stable');c=ctrl[s];assert fp(rr.record_key.tolist())==r['val_keys_sha256']==c['val_keys_sha256'];y=np.array([c['classes'].index(x) for x in rr.dataset]);pred={k:np.array(v) for k,v in r['predicted'].items()};pred['label_only']=np.array(c['predicted']); mapping={'neural':'neural_only','centered':'pattern_centered','combined':'neural_plus_diagnoses','label_only':'label_only'}
 for k,v in mapping.items():assert abs(balanced_accuracy_score(y,pred[k])-r['bootstrap']['intervals'][v]['point'])<1e-12;pointcheck+=1
 labels=rr[labs].to_numpy(int);pat=labels@(2**np.arange(4));
 for x in cond[cond.id==cid].itertuples():
  m=(pat==x.value) if x.stratum=='exact_diagnosis_pattern' else (labels[:,labs.index(x.stratum)]==x.value);assert m.sum()==x.n_records and np.bincount(y[m],minlength=3).min()>=30;assert abs(balanced_accuracy_score(y[m],pred[x.mode][m])-x.balanced_accuracy)<1e-12;strata_check+=1
 for x in excl[excl.id==cid].itertuples():
  m=(pat==x.value) if x.stratum=='exact_diagnosis_pattern' else (labels[:,labs.index(x.stratum)]==x.value);assert np.bincount(y[m],minlength=3).min()<30 and m.sum()==x.n_records
print('RQ2 independent BA',pointcheck,'strata',strata_check,flush=True)
# targeted retrieval: exact refs of scientific task dependencies, recursive manifest expansion; choose archive generation, not current guessed names.
byname=collections.defaultdict(list)
for (n,g),r in inv.items():byname[n].append(r)
missing={}; unresolved=[]; seen=set()
def request(n,reason,ref=None):
 ref=ref or {};g=ref.get('generation');expected=ref.get('sha256');
 if n in idx and (not expected or sha(get(n))==expected):return
 if g is None:
  candidates=byname[n];
  if len(candidates)!=1:unresolved.append({'name':n,'reason':reason,'generation_candidates':[x['generation'] for x in candidates]});return
  g=candidates[0]['generation']
 g=int(g);r=inv.get((n,g),{});size=ref.get('bytes',r.get('bytes'))
 if size is None:unresolved.append({'name':n,'reason':reason,'generation':g});return
 key=(n,g);m=missing.setdefault(key,{'name':n,'generation':g,'bytes':int(size),'crc32c':ref.get('crc32c',r.get('crc32c')),'md5_hash':ref.get('md5_hash',r.get('md5_hash')),'sha256':expected,'reasons':[]})
 if expected and m['sha256'] and expected!=m['sha256']:raise ValueError(('conflicting ref hash',n))
 if expected:m['sha256']=expected
 if reason not in m['reasons']:m['reasons'].append(reason)
def walk(obj,reason):
 if isinstance(obj,dict):
  n=obj.get('name');
  if isinstance(n,str) and n.startswith(('extensions/','replication/','production/','source/')) and ('generation' in obj or 'sha256' in obj):
   # Skip weights, raw ECG, and non-result historical logs. Follow actual scientific references.
   if n.endswith(('.npz','.npy','.json','.csv','.csv.gz')):
    request(n,reason,obj)
    if n.endswith('.json') and n in idx and (not obj.get('sha256') or sha(get(n))==obj['sha256']) and (n,reason) not in seen:
     seen.add((n,reason));walk(js(n),reason)
  for v in obj.values():walk(v,reason)
 elif isinstance(obj,list):
  for v in obj:walk(v,reason)
# Source records for full frozen V18 historical official prediction inventory + XGBoost prediction refs
for row in j(zs[1],'run_index.json'):
 ev=js(row['evaluation_name']);base=row['prefix'];
 for f in ev['prediction_files']:
  n=base+'/predictions/'+f['name'];request(n,'official_predictions' if row['condition']=='original' else 'augmented_predictions',{'sha256':f['sha256']})
for n in idx:
 if '/xgboost/' in n and n.endswith('/evaluation/evaluation.json'):
  ev=js(n);base=n.removesuffix('/evaluation/evaluation.json')
  for f in ev['prediction_files']:request(base+'/predictions/'+f['name'],'xgboost_predictions',{'sha256':f['sha256']})
# Only tasks used for primary claims and their dependencies. Cache blocks separately, not mandatory for fresh recomputation.
for n,a in items.items():
 if '/rq' in n:pass
 if 'cpu_analysis_v15_rq1/' in n and '/items/' in n:reason='historical_unseen_or_augmentation'
 elif 'cpu_analysis_v15_rq3/' in n:reason='historical_corruption'
 elif 'cpu_analysis_v16_rq1/' in n and ('/unseen/' in n or '/new_replication/' in n):reason='historical_unseen_or_augmentation'
 else:continue
 walk(a.get('inputs',a.get('spec',{})),reason);r=a['result'];walk(r,reason)
 for key in r.get('score_cache_keys',[]):
  base=n.split('/items/')[0]+'/score_cache/'+key+'/'
  for name in byname:
   if name.startswith(base):request(name,'historical_bootstrap_cache')
for cid,ref in pins.items():walk(js(ref['name'])['spec']['inputs'],'representation_refit')
# V17 RQ2 cache already available; historical RQ2 predicted labels already available; no historical feature cache unless explicit ref.
missing_rows=sorted(missing.values(),key=lambda x:x['name']);dump('targeted_missing_artifacts.json',missing_rows);dump('unresolved_dependencies.json',unresolved)
ms=pd.DataFrame([{**x,'reasons':';'.join(x['reasons'])} for x in missing_rows]);out('targeted_missing_artifacts',ms)
dump('archive_audit.json',archive_audit);dump('archive_version_differences.json',conflicts);dump('task_counts.json',dict(counts));
summary={'verified_archive_manifest_entries':sum(x['manifest_hashes_verified'] for x in archive_audit),'archives':len(archive_audit),'task_hashes_verified':len(items),'contrast_point_algebra_rows':algebra,'v17_intervals_reconstructed':len(ci),'v17_score_caches':len(cache),'rq2_independent_point_checks':pointcheck,'rq2_strata_checked':strata_check,'rq2_exclusions_checked':len(excl),'missing_objects':len(ms),'missing_bytes':int(ms.bytes.sum()),'unresolved_dependencies':len(unresolved),'missing_by_reason':ms.groupby('reasons').bytes.agg(['count','sum']).reset_index().to_dict('records'),'scope':'Consolidation, stored-draw interval reconstruction and independent RQ2 point validation; not full independent resampling or end-to-end rerun.'};dump('audit_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
