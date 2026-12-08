"""Full fixed-prediction bootstrap regeneration. Saves incrementally; no retraining."""
from pathlib import Path
exec(Path(__file__).with_name('audit_predictions.py').read_text().split('rows=[];errors=[];checks=[];regens=[];tasks=[]')[0])
from numba import njit,prange,set_num_threads
set_num_threads(4)
@njit(parallel=True,cache=False)
def draw_scores(w,unit,y,order,starts,den):
    B=w.shape[0];out=np.empty((B,2),np.float64)
    # Order group indices once; sorted positive flag; boundaries are score ties.
    for k in prange(B):
        P=den[k,0];N=den[k,1];tp=0.;fp_=0.;auc=0.;ap=0.
        for i in range(len(starts)-1):
            a=0.;b=0.
            for j in range(starts[i],starts[i+1]):
                v=w[k,unit[j]]
                if y[j]:a+=v
                else:b+=v
            tp+=a;fp_+=b
            if a:
                auc+=a*(N-fp_+0.5*b)
                ap+=a*tp/(tp+fp_)
        out[k,0]=auc/(P*N);out[k,1]=ap/P
    return out
cache=O/'rank_cache';cache.mkdir(exist_ok=True)
@functools.lru_cache(maxsize=4)
def cohort(s):
 rr=frames[s,'test'];u=group(rr);G=u.max()+1;y=rr[L].to_numpy(np.uint8);cnt=np.zeros((G,8),np.int32)
 for j in range(4):
  np.add.at(cnt[:,2*j],u,y[:,j]);np.add.at(cnt[:,2*j+1],u,1-y[:,j])
 rng=np.random.Generator(np.random.PCG64(2026));w=np.array([np.bincount(rng.integers(0,G,size=G),minlength=G) for _ in range(2000)],dtype=np.int16);assert w.min()>=0
 # do not use int16 arithmetic for totals
 den=np.stack([(w*cnt[:,j]).sum(1) for j in range(8)],axis=1).astype(np.float64);assert (den>0).all();return u,y,w,den

def score(s,p):
 key=sha(s.encode()+np.asarray(p,dtype=np.float64).tobytes());file=cache/(key+'.npy')
 if file.exists():return np.load(file,allow_pickle=False)
 u,y,w,den=cohort(s);vals=[]
 for j in range(4):
  rank=Rank(y[:,j],p[:,j]);o=rank.o;v=draw_scores(w,u[o].astype(np.int32),y[o,j],o,np.r_[rank.s,len(o)].astype(np.int32),den[:,2*j:2*j+2]);vals.append(v)
 a=np.stack(vals,axis=1);v=np.c_[a[:,:,0],a[:,:,0].mean(1),a[:,:,1],a[:,:,1].mean(1)];assert np.isfinite(v).all()
 # numerical acceptance against direct expansion for first draw of EVERY unique prediction array.
 ww=w[0,u];ix=np.repeat(np.arange(len(u)),ww);truth=y[ix];pred=p[ix];q=np.array([[roc_auc_score(truth[:,j],pred[:,j]),average_precision_score(truth[:,j],pred[:,j])] for j in range(4)]);expected=np.r_[q[:,0],q[:,0].mean(),q[:,1],q[:,1].mean()];assert np.max(abs(v[0]-expected))<1e-12
 np.save(file,v,allow_pickle=False);return v

def cpu_chunk(r,s,split):
 m=json.loads(ref(r));rr=frames[s,split];keys=rr.record_key.to_numpy(str);assert m['n_records']==len(keys);out=[];pos=0
 for c in m['chunks']:
  i,j=c['start'],c['stop'];assert i==pos;pos=j;a=np.load(io.BytesIO(ref(c['artifact'])),allow_pickle=False);assert np.array_equal(a['record_keys'],keys[i:j]);out.append(a['values'])
 assert pos==len(rr);return np.concatenate(out)
def task_data(n,a):
 r=a['result'];b=a.get('inputs',a.get('spec'));t=b.get('task',{});cor='rq3/items' in n;is15='v15_' in n
 if is15:
  base=[x['evaluation']['name'].removesuffix('/evaluation/evaluation.json') for x in b['runs']];s=b['runs'][0]['identity'][2];lead=t['lead']
  if cor:
   q=ch(t['manifest_ref'],s,'test');p=t['perturbation'];ps=[q['m0_clean'],q['m0_'+p],q['m1_clean'],q['m1_'+p]]
  else:
   refs=t['manifest_refs']['test']
   if len(refs)==2:ps=[cpu_chunk(x,s,'test') for x in refs]
   else:q=ch(refs[0],s,'test');ps=[q['m0_clean'],q['m1_clean']]
 else:
  g=json.loads(ref(b.get('record',b.get('inputs'))))['result'];runs=g['spec']['runs'];base=[x['path'] for x in runs];s=runs[0]['key'][2];lead=len(g['outputs']['lead_names']);q=ch(g['outputs']['test'],s,'test');ps=[q['m0_clean'],q['m1_clean']]
 if not cor:ps += [official(x,lead,'test') for x in base]+[official(x,12,'test') for x in base]
 return s,ps
rows=[];errs=[]
def emit():
 pd.DataFrame(rows).to_csv(O/'full_rank_bootstrap_audit.csv',index=False);(O/'full_rank_bootstrap_errors.json').write_text(json.dumps(errs,indent=2))
def cmp(n,r,dist):
 for z in r['rows']:
  j=scopes.index((z['diagnosis'],z['metric']));x=dist[z['contrast']][:,j];lo,hi=np.quantile(x,[.025,.975]);row=dict(task=n,contrast=z['contrast'],diagnosis=z['diagnosis'],metric=z['metric'],ci_low_error=abs(lo-z['ci_low']),ci_high_error=abs(hi-z['ci_high']),se_error=abs(x.std(ddof=1)-z['se']));rows.append(row)
# Core official masks first, then corruption/unseen grouped for cache reuse.
evals={}
for n in idx:
 if not n.endswith('/evaluation/evaluation.json') or 'augmentation_mild_v1' in n or '/xgboost/' in n:continue
 e=js(n);x=e['experiment'];key=(x['architecture'],x['training_strategy'],x['held_out_dataset'],x['seed']);assert key not in evals;evals[key]=n.removesuffix('/evaluation/evaluation.json')
core=pd.read_csv('/tmp/v19/stage1/tables/core_matched.csv');core=core[core.metric.isin(['auroc','auprc'])]
for (arch,s,seed,lead),g in core.groupby(['architecture','held_out_dataset','seed','lead'],sort=True):
 n=f'official/{arch}/{s}/{seed}/{lead}'
 try:
  p0=official(evals[arch,'standard',s,seed],lead,'test');p1=official(evals[arch,'structured_lead_dropout',s,seed],lead,'test');d=score(s,p1)-score(s,p0)
  for z in g.itertuples():
   j=scopes.index((z.diagnosis,z.metric));lo,hi=np.quantile(d[:,j],[.025,.975]);rows.append(dict(task=n,contrast='strategy',diagnosis=z.diagnosis,metric=z.metric,ci_low_error=abs(lo-z.ci_low),ci_high_error=abs(hi-z.ci_high),se_error=np.nan))
 except Exception as e:errs.append(dict(task=n,error=repr(e)));print('ERROR',n,repr(e),flush=True)
 if len(rows)%100==0:emit();print('official rows',len(rows),'cache',len(list(cache.glob('*.npy'))),flush=True)
emit();print('OFFICIAL COMPLETE',len(rows),len(errs),flush=True)
tasks=[]
for n in sorted(idx):
 if any(t in n for t in ['cpu_analysis_v15_rq1/items/unseen/','cpu_analysis_v16_rq1/items/unseen/','cpu_analysis_v17_rq1/items/unseen/','cpu_analysis_v15_rq3/items/corruption/']) and n.endswith('.json'):
  a=js(n)
  if a.get('status')=='PASS':
   b=a.get('inputs',a.get('spec'));t=b.get('task',{});cor='rq3/items' in n
   order=(0,t.get('identity',['','','',0])[2],t.get('group_id','')) if cor else (1,str(t.get('runs',[]))[:300],n)
   tasks.append((order,n,a))
for i,(_,n,a) in enumerate(sorted(tasks,key=lambda x:x[0]),1):
 try:
  s,ps=task_data(n,a);rep=np.array([score(s,p) for p in ps]);r=a['result'];dist={name:np.einsum('m,mbs->bs',np.array(c,float),rep) for name,c in r['contrasts'].items()};cmp(n,r,dist)
 except Exception as e:errs.append(dict(task=n,error=repr(e)));print('ERROR',n,repr(e),flush=True)
 if i%5==0 or i==len(tasks):emit();print('tasks',i,'rows',len(rows),'cache',len(list(cache.glob('*.npy'))),'errors',len(errs),flush=True)
