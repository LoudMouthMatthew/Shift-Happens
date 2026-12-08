from pathlib import Path
import json,zipfile,hashlib,io,collections
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor,as_completed
D=Path('/mnt/data');O=Path(__file__).parent;sha=lambda b:hashlib.sha256(b).hexdigest(); idx={};versions=collections.defaultdict(list)
for pattern in ['*Research_Results_20261124*zip','*Final_Research_20261125*zip','*V15_Consolidated*zip','*Poster_Cutoff*zip','*20261201*zip','*20261202*zip','*20261203*zip','*Targeted*zip']:
 for p in sorted(D.glob(pattern)):
  z=zipfile.ZipFile(p)
  for n in z.namelist():
   if n.startswith('artifacts/') and not n.endswith('/'):
    idx[n[10:]]=(z,n);versions[n[10:]].append((z,n))
def get(n,h=None):
 if h is None:z,k=idx[n];return z.read(k)
 for z,k in reversed(versions[n]):
  b=z.read(k)
  if sha(b)==h:return b
 raise ValueError(('hash not available',n,h))
L=['y_NSR','y_SB','y_STach','y_TAb'];frames={};mh={}
for n in idx:
 if 'cpu_analysis_v17_rq1/references/manifests/rotation_heldout_' in n:
  s=n.split('rotation_heldout_')[1].removesuffix('.csv.gz');b=get(n);mh[s]=sha(b);r=pd.read_csv(io.BytesIO(b),compression='gzip',dtype=str,keep_default_na=False)
  for t in ('val','test'):
   f=r[r.split==t].sort_values('record_key');frames[s,t]=(f.record_key.to_numpy(str),f.record_id.to_numpy(str),f.dataset.to_numpy(str),f[L].to_numpy(int))
def pred(n,h,ex,sp,lead):
 with np.load(io.BytesIO(get(n,h)),allow_pickle=False) as a:
  meta=json.loads(a['metadata'].item());assert meta['experiment']==ex and meta['split']==sp and meta['lead_count']==lead and meta['label_names']==L;keys=a['record_key'];order=np.argsort(keys);k,r,d,y=frames[ex['held_out_dataset'],sp]; assert np.array_equal(keys[order],k); assert np.array_equal(a['record_id'][order],r) and np.array_equal(a['dataset_id'][order],d) and np.array_equal(a['y_true'][order],y) and a['label_mask'].all();p=a['y_prob'][order];assert p.shape==y.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return y,p
def rank(y,p):
 order=np.argsort(-p,kind='stable');p=p[order];y=y[order];starts=np.r_[0,np.flatnonzero(p[1:]!=p[:-1])+1];a=np.add.reduceat(y,starts).astype(float);b=np.add.reduceat(1-y,starts).astype(float);P=a.sum();N=b.sum();tp=np.cumsum(a);fp=np.cumsum(b);auroc=(a*(N-fp+.5*b)).sum()/(P*N);ap=(a*tp/(tp+fp)).sum()/P;f=2*tp/(P+tp+fp);return auroc,ap,float(f.max())
def f1(y,p,t):
 d=p>=t;return 2*np.sum(d& (y==1))/(d.sum()+y.sum())
def run(n):
 base=n.removesuffix('/evaluation/evaluation.json');e=json.loads(get(n));ex=e['experiment'];s=ex['held_out_dataset'];assert e['manifest_sha256']==mh[s];refs={x['name']:x['sha256'] for x in e['prediction_files']};saved=pd.read_csv(io.BytesIO(get(base+'/evaluation/results.csv')));typ='augmented' if 'augmentation_mild_v1' in base else 'original';out=[];th=[];errs=[]
 for lead in (12,6,4,3,2):
  try:
   vy,vp=pred(base+f'/predictions/val_{lead}.npz',refs[f'val_{lead}.npz'],ex,'val',lead);y,p=pred(base+f'/predictions/test_{lead}.npz',refs[f'test_{lead}.npz'],ex,'test',lead);cut=e['thresholds'][str(lead)];a=[]
   for i in range(4):
    ar,ap,_=rank(y[:,i],p[:,i]);_,_,best=rank(vy[:,i],vp[:,i]);delta=abs(best-f1(vy[:,i],vp[:,i],cut[i]));th.append(dict(run=base,lead=lead,diagnosis=L[i],validation_f1_optimality_error=delta));assert delta<1e-12,(base,lead,L[i],delta);a.append([ar,ap,f1(y[:,i],p[:,i],cut[i])])
   a=np.array(a);vals=np.vstack([a,a.mean(0)]);sv=saved[(saved.lead_count==lead)&(saved.evaluation_split=='test')]
   for j,d in enumerate(L+['macro']):
    for i,m in enumerate(['auroc','auprc','f1']):
     r=sv[(sv.diagnosis==d)&(sv.metric==m)];assert len(r)==1;assert r.checkpoint_sha256.item()==ex['checkpoint_sha256'] and r.config_sha256.item()==ex['config_sha256'];val=float(r.value.item());out.append(dict(run=base,kind=typ,source=s,architecture=ex['architecture'],strategy=ex['training_strategy'],seed=ex['seed'],lead=lead,diagnosis=d,metric=m,saved=val,recomputed=vals[j,i],error=abs(val-vals[j,i])))
  except Exception as exc:errs.append(dict(run=base,lead=lead,error=repr(exc)))
 return out,th,errs
names=sorted(n for n in idx if n.endswith('/evaluation/evaluation.json'));print('runs',len(names),flush=True);out=[];th=[];errs=[]
with ThreadPoolExecutor(max_workers=4) as pool:
 futures={pool.submit(run,n):n for n in names}
 for i,f in enumerate(as_completed(futures),1):
  try:a,b,c=f.result();out+=a;th+=b;errs+=c
  except Exception as e:errs.append(dict(run=futures[f],error=repr(e)))
  if i%5==0 or i==len(names):
   pd.DataFrame(out).to_csv(O/'neural_metric_audit.csv',index=False);pd.DataFrame(th).to_csv(O/'threshold_optimality_audit.csv',index=False);(O/'neural_errors.json').write_text(json.dumps(errs,indent=2));print(i,len(out),len(errs),flush=True)
