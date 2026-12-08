from pathlib import Path
import json,zipfile,hashlib,io,collections,functools
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
D=Path('/mnt/data');O=Path(__file__).parent; sha=lambda b:hashlib.sha256(b).hexdigest();fp=lambda o:sha(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode());idx=collections.defaultdict(list)
for pattern in ['*Research_Results_20261124*zip','*Final_Research_20261125*zip','*V15_Consolidated*zip','*Poster_Cutoff*zip','*20261201*zip','*20261202*zip','*20261203*zip','*Targeted*zip']:
 for p in sorted(D.glob(pattern)):
  z=zipfile.ZipFile(p)
  for n in z.namelist():
   if n.startswith('artifacts/') and not n.endswith('/'):idx[n[10:]].append((z,n))
def get(n,h=None):
 for z,k in reversed(idx[n]):
  b=z.read(k)
  if h is None or sha(b)==h:return b
 raise ValueError(('unavailable',n,h))
def js(n):return json.loads(get(n))
def ref(r):return get(r['name'],r.get('sha256'))
L=['y_NSR','y_SB','y_STach','y_TAb']; scopes=[(d,m) for m in ['auroc','auprc'] for d in L+['macro']];frames={};mh={}
for n in list(idx):
 if 'cpu_analysis_v17_rq1/references/manifests/rotation_heldout_' in n:
  s=n.split('rotation_heldout_')[1].removesuffix('.csv.gz');b=get(n);mh[s]=sha(b);r=pd.read_csv(io.BytesIO(b),compression='gzip',dtype=str,keep_default_na=False)
  for t in ('val','test'):frames[s,t]=r[r.split==t].reset_index(drop=True)
class Rank:
 def __init__(self,y,p):
  self.o=np.argsort(-p,kind='stable');self.y=y[self.o].astype(np.int64);v=p[self.o];self.s=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]
 def score(self,w):
  z=w[self.o];a=np.add.reduceat(z*self.y,self.s).astype(float);b=np.add.reduceat(z*(1-self.y),self.s).astype(float);P=a.sum();N=b.sum();tp=np.cumsum(a);f=np.cumsum(b);pr=np.divide(tp,tp+f,out=np.zeros_like(tp),where=tp+f>0);return (a*(N-f+.5*b)).sum()/(P*N),(a*pr).sum()/P
 def __call__(self,w):return self.score(w)
def rankvec(rs,w):
 a=np.array([r(w) for r in rs]);return np.r_[a[:,0],a[:,0].mean(),a[:,1],a[:,1].mean()]
def group(rr):return pd.factorize(['group:'+g if g else 'record:'+k for k,g in zip(rr.record_key,rr.group_id)],sort=False)[0]
def weights(rr,n=2000):
 u=group(rr);G=u.max()+1;rng=np.random.Generator(np.random.PCG64(2026))
 for _ in range(n):yield np.bincount(rng.integers(0,G,size=G),minlength=G)[u]
@functools.lru_cache(maxsize=36)
def official(base,lead,split):
 e=js(base+'/evaluation/evaluation.json');s=e['experiment']['held_out_dataset'];assert e['manifest_sha256']==mh[s];n=f'{split}_{lead}.npz';h={x['name']:x['sha256'] for x in e['prediction_files']}[n];rr=frames[s,split];a=np.load(io.BytesIO(get(base+'/predictions/'+n,h)),allow_pickle=False);keys=a['record_key'];ix=pd.Index(keys).get_indexer(rr.record_key);assert len(keys)==len(rr) and len(set(keys))==len(keys) and (ix>=0).all();assert np.array_equal(a['y_true'][ix],rr[L].to_numpy(int)) and a['label_mask'].all();return a['y_prob'][ix]
@functools.lru_cache(maxsize=12)
def chunks(name,h,s,split):
 m=json.loads(get(name,h));rr=frames[s,split];keys=rr.record_key.to_numpy(str);assert m['record_keys_sha256']==fp(keys.tolist()) and m['n_records']==len(rr) and m['split']==split;vals={k:[] for k in m['fields']};pos=0
 for c in m['chunks']:
  i,j=c['start'],c['stop'];assert i==pos and j>i;pos=j;a=np.load(io.BytesIO(ref(c['artifact'])),allow_pickle=False);assert np.array_equal(a['keys'],keys[i:j]);assert json.loads(a['metadata'].item())==dict(job=m['job'],split=split,start=i,stop=j)
  for k in vals:
   p=a[k];assert p.shape==(j-i,4) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();vals[k].append(p)
 assert pos==len(rr);return {k:np.concatenate(v) for k,v in vals.items()}
def ch(r,s,sp):return chunks(r['name'],r['sha256'],s,sp)
rows=[];errors=[];checks=[];regens=[];tasks=[]
for n in sorted(idx):
 if any(t in n for t in ['cpu_analysis_v15_rq1/items/unseen/','cpu_analysis_v16_rq1/items/unseen/','cpu_analysis_v17_rq1/items/unseen/','cpu_analysis_v15_rq3/items/corruption/']) and n.endswith('.json'):
  a=js(n)
  if a.get('status')=='PASS':tasks.append((n,a))
print('tasks',len(tasks),flush=True)
for i,(n,a) in enumerate(tasks):
 try:
  r=a['result'];b=a.get('inputs',a.get('spec')); t=b.get('task',{});cor='rq3/items' in n;is15='v15_' in n
  if is15:
   base=[x['evaluation']['name'].removesuffix('/evaluation/evaluation.json') for x in b['runs']];s=b['runs'][0]['identity'][2];lead=t['lead']
   if cor:
    q=ch(t['manifest_ref'],s,'test');p=t['perturbation'];ps=[q['m0_clean'],q['m0_'+p],q['m1_clean'],q['m1_'+p]]
   else:
    refs=t['manifest_refs']['test'];assert len(refs)==1,('multiple manifests',len(refs));q=ch(refs[0],s,'test');ps=[q['m0_clean'],q['m1_clean']]
  else:
   g=json.loads(ref(b.get('record',b.get('inputs'))))['result'];runs=g['spec']['runs'];base=[x['path'] for x in runs];s=runs[0]['key'][2];lead=len(g['outputs']['lead_names']);q=ch(g['outputs']['test'],s,'test');ps=[q['m0_clean'],q['m1_clean']]
  if not cor:ps += [official(x,lead,'test') for x in base]+[official(x,12,'test') for x in base]
  rr=frames[s,'test'];y=rr[L].to_numpy(int);assert len(rr)==r['n_records'] and group(rr).max()+1==r['n_groups']
  rs=[[Rank(y[:,j],p[:,j]) for j in range(4)] for p in ps];vals=np.array([rankvec(q,np.ones(len(rr),np.int64)) for q in rs]);
  if i%40==0:
   v=np.array([[roc_auc_score(y[:,j],ps[0][:,j]),average_precision_score(y[:,j],ps[0][:,j])] for j in range(4)]);assert np.max(np.abs(vals[0]-np.r_[v[:,0],v[:,0].mean(),v[:,1],v[:,1].mean()]))<1e-12
  for k,role in enumerate(r['roles']):
   for z in r['point_metrics'][role]:
    j=scopes.index((z['diagnosis'],z['metric']));rows.append(dict(task=n,role=role,diagnosis=z['diagnosis'],metric=z['metric'],saved=z['value'],recomputed=vals[k,j],error=abs(vals[k,j]-z['value'])))
  for z in r['rows']:
   j=scopes.index((z['diagnosis'],z['metric']));v=np.array(r['contrasts'][z['contrast']])@vals[:,j];checks.append(dict(task=n,contrast=z['contrast'],diagnosis=z['diagnosis'],metric=z['metric'],error=abs(v-z['delta'])))
  if cor:
   ar=np.load(io.BytesIO(ref(r['replicate_artifact'])),allow_pickle=False)
   if ar.shape==(3,2000,10):ar=ar.transpose(1,0,2)
   assert ar.shape==(2000,3,10),ar.shape
   for draw,w in enumerate(weights(rr,3)):
    v=np.array([rankvec(q,w) for q in rs]);
    for j,name in enumerate(r['replicate_effect_order']):
     calc=np.array(r['contrasts'][name])@v;regens.append(dict(task=n,draw=draw,contrast=name,error=float(np.max(np.abs(calc-ar[draw,j,:])))))
 except Exception as e:errors.append(dict(task=n,error=repr(e)));print('ERROR',n,repr(e),flush=True)
 if i%10==0 or i+1==len(tasks):
  pd.DataFrame(rows).to_csv(O/'prediction_point_audit.csv',index=False);pd.DataFrame(checks).to_csv(O/'prediction_contrast_audit.csv',index=False);pd.DataFrame(regens).to_csv(O/'corruption_draw_sample_audit.csv',index=False);(O/'prediction_errors.json').write_text(json.dumps(errors,indent=2));print(i+1,len(rows),len(errors),flush=True)
