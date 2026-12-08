from pathlib import Path
import json,zipfile,hashlib,io,collections,re
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,f1_score
D=Path('/mnt/data'); O=Path(__file__).parent; T=O/'stage1/tables'; sha=lambda b:hashlib.sha256(b).hexdigest()
J=lambda p:json.loads(p.read_bytes()); dump=lambda p,x:p.write_text(json.dumps(x,indent=2,sort_keys=True,default=str)+'\n')
plan=J(O/'stage1/primary_retrieval_manifest.json'); ci=J(D/'collection_index.json'); assert sha((O/'stage1/primary_retrieval_manifest.json').read_bytes())==ci['manifest_sha256']; expected={a['name']:a for a in plan}; assert len(expected)==8162
idx={}; zz=[]; verified=[]; seen=set()
for p in ci['parts']:
 path=D/p['file']; assert path.stat().st_size==p['bytes'] and sha(path.read_bytes())==p['sha256']; z=zipfile.ZipFile(path);zz.append(z); assert z.testzip() is None; m=json.loads(z.read('download_manifest.json'));assert m['manifest_sha256']==ci['manifest_sha256']; sums=dict((n,h) for h,n in (s.split('  ',1) for s in z.read('SHA256SUMS.txt').decode().splitlines())); assert len(z.namelist())==len(set(z.namelist())); assert len(m['objects'])==sum(p['outcomes'].values()); assert set(z.namelist())=={'artifacts/'+r['name'] for r in m['objects']}|{'download_manifest.json','SHA256SUMS.txt'}
 for r in m['objects']:
  n=r['name']; a=expected[n]; assert n not in seen;seen.add(n); assert r['status'] in ('PASS','REUSED'); assert all(r[k]==a[k] for k in ('sha256','bytes','generation','crc32c','md5_hash')); key='artifacts/'+n; raw=z.read(key); assert len(raw)==a['bytes'] and sha(raw)==a['sha256']==sums[key]; idx[n]=(z,key)
 verified.append({'file':p['file'],'objects':len(m['objects']),'sha256':p['sha256']});print('verified',p['file'],len(m['objects']),flush=True)
assert seen==set(expected); dump(O/'targeted_verification.json',verified)
versions=collections.defaultdict(list)
for pattern in ['*Research_Results_20261124*zip','*Final_Research_20261125*zip','*V15_Consolidated*zip','*Poster_Cutoff*zip','*20261201*zip','*20261202*zip','*20261203*zip']:
 z=zipfile.ZipFile(next(D.glob(pattern)));zz.append(z)
 for n in z.namelist():
  if n.startswith('artifacts/') and not n.endswith('/'):
   k=n[10:];versions[k].append((z,n));idx.setdefault(k,(z,n))
for k,v in versions.items():
 if k not in seen:idx[k]=v[-1]
def get(n,h=None):
 if h is None:z,k=idx[n];return z.read(k)
 for z,k in [idx[n]]+versions[n]:
  b=z.read(k)
  if sha(b)==h:return b
 raise ValueError(('hash not available',n,h))
def js(n,h=None):return json.loads(get(n,h))
def arr(n,h=None):return np.load(io.BytesIO(get(n,h)),allow_pickle=False)
L=['y_NSR','y_SB','y_STach','y_TAb'];rot={};mh={}
for n in idx:
 if 'cpu_analysis_v17_rq1/references/manifests/rotation_heldout_' in n:
  s=n.split('rotation_heldout_')[1].removesuffix('.csv.gz');b=get(n);rot[s]=pd.read_csv(io.BytesIO(b),compression='gzip',dtype=str,keep_default_na=False);mh[s]=sha(b)
assert len(rot)==4
frames={(s,t):r[r.split==t].set_index('record_key',drop=False) for s,r in rot.items() for t in ('val','test')}
def pred(n,h=None):
 a=arr(n,h);meta=json.loads(a['metadata'].item()); e=meta['experiment'];s=e['held_out_dataset'];sp=meta['split'];r=frames[s,sp]; keys=a['record_key'];assert len(keys)==len(r) and len(set(keys))==len(keys); rr=r.loc[keys]; y=rr[L].to_numpy(int);p=a['y_prob'];assert np.array_equal(a['record_id'],rr.record_id.to_numpy()) and np.array_equal(a['dataset_id'],rr.dataset.to_numpy()) and np.array_equal(a['y_true'],y) and a['label_mask'].all();assert meta['label_names']==L and p.shape==y.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return meta,y,p
def thresholds(y,p):
 out=[]
 for i in range(4):
  pr,rc,t=precision_recall_curve(y[:,i],p[:,i]);f=np.divide(2*pr[:-1]*rc[:-1],pr[:-1]+rc[:-1],out=np.zeros(len(t)),where=pr[:-1]+rc[:-1]>0);out.append(t[np.argmax(f)])
 return np.array(out)
def metrics(y,p,t):
 a=np.array([[roc_auc_score(y[:,i],p[:,i]),average_precision_score(y[:,i],p[:,i]),f1_score(y[:,i],p[:,i]>=t[i],zero_division=0)] for i in range(4)]);return np.vstack([a,a.mean(0)])
results=[]; errors=[]; lineage=[]
saved=pd.read_csv(T/'xgboost_saved_metrics.csv');xgb=[]
for n in sorted(seen):
 if '/xgboost/' not in n or not re.search(r'/test_\d+\.npz$',n):continue
 try:
  m,y,p=pred(n); e=m['experiment'];lead=m['lead_count'];v,vy,vp=pred(n.replace('/test_','/val_'));assert v['experiment']==e;cut=thresholds(vy,vp);vals=metrics(y,p,cut);sv=saved[(saved.held_out_dataset==e['held_out_dataset'])&(saved.lead_count==lead)];assert (sv.checkpoint_sha256==e['checkpoint_sha256']).all() and (sv.config_sha256==e['config_sha256']).all()
  for j,d in enumerate(L+['macro']):
   for k,metric in enumerate(['auroc','auprc','f1']):
    val=float(sv[(sv.diagnosis==d)&(sv.metric==metric)].value.item());xgb.append(dict(run=n,source=e['held_out_dataset'],lead=lead,diagnosis=d,metric=metric,saved=val,recomputed=vals[j,k],error=abs(val-vals[j,k])))
 except Exception as x:errors.append(dict(run=n,error=repr(x)))
print('xgb metrics',len(xgb),flush=True);pd.DataFrame(xgb).to_csv(O/'xgboost_metric_audit.csv',index=False);dump(O/'metric_errors.json',errors)
# RQ3 replicate arrays
rq=[]; rep={}; tasks={}
for n in sorted(idx):
 if '/cpu_analysis_v15_rq3/items/' not in n or not n.endswith('.json'):continue
 a=js(n);r=a.get('result',{})
 if a.get('status')!='PASS':continue
 if 'replicate_artifact' in r:
  ref=r['replicate_artifact'];v=arr(ref['name'],ref['sha256']); key=Path(n).stem;rep[key]=v;tasks[key]=r
  if len(rep)==1:print('rep shape',v.shape,flush=True)
  if v.shape==(2000,3,10):v=v.transpose(1,0,2)
  assert v.shape==(3,2000,10),v.shape
  for i,c in enumerate(r['replicate_effect_order']):
   rows=[x for x in r['rows'] if x['contrast']==c];assert len(rows)==10
   for j,x in enumerate(rows):
    lo,hi=np.quantile(v[i,:,j],[.025,.975]);se=v[i,:,j].std(ddof=1);rq.append(dict(task=key,contrast=c,diagnosis=x['diagnosis'],metric=x['metric'],error=max(abs(lo-x['ci_low']),abs(hi-x['ci_high']),abs(se-x['se']))))
print('rq3 replicated',len(rq),len(rep),flush=True);pd.DataFrame(rq).to_csv(O/'rq3_replicate_audit.csv',index=False)
# RQ3 secondary matched effects, directly from primary replicate arrays
secondary=[]; primary_ci99=[]
for n in sorted(idx):
 if '/cpu_analysis_v15_rq3/items/' not in n or not n.endswith('.json'):continue
 a=js(n);r=a.get('result',{})
 if a.get('status')!='PASS' or 'dependencies' not in r:continue
 for dep in r['dependencies']:
  c=dep['candidate'];b=dep['reference'];cv=rep[c];bv=rep[b]
  if cv.shape==(2000,3,10):cv=cv.transpose(1,0,2)
  if bv.shape==(2000,3,10):bv=bv.transpose(1,0,2)
  for i,eff in enumerate(tasks[c]['replicate_effect_order']):
   assert tasks[b]['replicate_effect_order'][i]==eff
   v=cv[i]-bv[i];rows=[x for x in r['rows'] if x['contrast']=='candidate_minus_reference_'+eff and x['perturbation']==dep['perturbation']];assert len(rows)==10
   for j,x in enumerate(rows):
    lo,hi=np.quantile(v[:,j],[.025,.975]);se=v[:,j].std(ddof=1);secondary.append(dict(task=Path(n).stem,perturbation=dep['perturbation'],contrast=x['contrast'],diagnosis=x['diagnosis'],metric=x['metric'],error=max(abs(lo-x['ci_low']),abs(hi-x['ci_high']),abs(se-x['se']))))
pd.DataFrame(secondary).to_csv(O/'rq3_secondary_replicate_audit.csv',index=False);print('rq3 secondary',len(secondary),flush=True)
