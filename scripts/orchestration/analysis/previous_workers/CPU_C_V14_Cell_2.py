# CPU C V14 — Cell 2: independent saved-artifact diagnostics
import io, base64, traceback, warnings, shutil, itertools
from collections import Counter, defaultdict
from google.api_core.exceptions import PreconditionFailed
import google_crc32c
from scipy.stats import spearmanr, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, balanced_accuracy_score, accuracy_score, confusion_matrix, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
LEADS=(12,6,4,3,2); SLUG={'PTB-XL':'ptbxl','Georgia':'georgia','Chapman-Shaoxing':'chapmanshaoxing','Ningbo':'ningbo'}
SESSION=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); CACHE=ROOT/'cache'; CACHE.mkdir(exist_ok=True)
# Change revision whenever analysis implementation changes. Notebook embeds exact code hash below.
REV='cpu-c-v14-r1'; CODE_SHA=globals().get('CPU_C_CODE_SHA',REV)
class Blocked(Exception): pass
class Deferred(Exception): pass
def budget():
    if time.monotonic()>DEADLINE-90: raise Deferred('12-hour cooperative budget reached')
def tidy(v):
    if isinstance(v,np.generic): return tidy(v.item())
    if isinstance(v,np.ndarray): return tidy(v.tolist())
    if isinstance(v,float) and not np.isfinite(v): return None
    if isinstance(v,dict): return {str(k):tidy(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [tidy(x) for x in v]
    if isinstance(v,Path): return str(v)
    return v
def jb(v): return json.dumps(tidy(v),sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def digest(v): return hashlib.sha256(v).hexdigest()
def fp(v): return digest(jb(v))
def put(rel,data):
    assert not rel.startswith('/') and '..' not in Path(rel).parts
    b=bucket.blob(PREFIX+'/'+rel)
    try: b.upload_from_string(data,if_generation_match=0,checksum='crc32c',timeout=120)
    except PreconditionFailed: pass
    b.reload(); g=int(b.generation); assert digest(b.download_as_bytes(if_generation_match=g,checksum='auto',timeout=120))==digest(data),f'Output collision {rel}'
    return {'name':b.name,'generation':g,'sha256':digest(data),'bytes':len(data)}
INV={}; LEDGER={}; RESULTS={}; TASKS=[]
PREFIXES=['production/','replication/','extensions/augmentation_mild_v1/','extensions/cpu_analysis_v1/','extensions/cpu_analysis_v2/','extensions/cpu_analysis_v3/','extensions/cpu_analysis_v4/','extensions/cpu_analysis_v6/','extensions/cpu_analysis_v7/','extensions/cpu_analysis_v8/','extensions/cpu_analysis_v11/']
def inventory():
    for prefix in PREFIXES:
        for b in client.list_blobs(BUCKET,prefix=prefix):
            INV[b.name]={'name':b.name,'generation':int(b.generation),'size':int(b.size or 0),'crc32c':b.crc32c}
    log(f'Inventoried {len(INV):,} source objects')
def refs(names):
    return [INV.get(n,{'name':n,'missing':True}) for n in sorted(set(names))]
def fetch(n):
    budget()
    if n not in INV: raise Blocked('Missing '+n)
    e=INV[n]; p=CACHE/(fp(e)+Path(n).suffix)
    def check(p):
        assert p.stat().st_size==e['size']; c=google_crc32c.Checksum()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''): c.update(chunk)
        assert base64.b64encode(c.digest()).decode()==e['crc32c'],n
    if p.exists(): check(p); return p
    tmp=p.with_suffix(p.suffix+'.partial'); b=bucket.blob(n,generation=e['generation'])
    b.download_to_filename(str(tmp),if_generation_match=e['generation'],raw_download=True,checksum='auto',timeout=180)
    check(tmp); tmp.replace(p); return p
def read(n): return json.loads(fetch(n).read_bytes())
def table(n): return pd.read_csv(fetch(n))
def add(name,inputs,fn): TASKS.append((name,inputs,fn))
def task(name,inputs,fn):
    key=fp({'task':name,'inputs':inputs,'code':CODE_SHA,'environment':{k:ENV[k] for k in ('commit','manifests','label_map','numpy','pandas','sklearn','scipy','bootstrap','seed')}})
    if key in LEDGER and LEDGER[key]['status'] in ('PASS','REUSED'): return RESULTS.get(key)
    rel=f'items/{name}/{key}.json'; b=bucket.blob(PREFIX+'/'+rel)
    try:
        budget()
        if b.exists():
            b.reload(); g=int(b.generation); raw=b.download_as_bytes(if_generation_match=g,checksum='auto'); record=json.loads(raw)
            assert record['key']==key and record['status']=='PASS' and record['result_sha256']==fp(record['result'])
            value=record['result']; status='REUSED'; artifact={'name':b.name,'generation':g,'sha256':digest(raw),'bytes':len(raw)}
        else:
            log('START '+name); value=tidy(fn()); record={'key':key,'task':name,'inputs':inputs,'code':CODE_SHA,'status':'PASS','utc':utc(),'result':value,'result_sha256':fp(value)}
            artifact=put(rel,jb(record)); status='PASS'
        LEDGER[key]={'task':name,'status':status,'artifact':artifact}; RESULTS[key]=value; log(status+' '+name); return value
    except Exception as ex:
        status='BLOCKED' if isinstance(ex,Blocked) else 'DEFERRED' if isinstance(ex,Deferred) else 'FAIL'
        record={'key':key,'task':name,'inputs':inputs,'status':status,'error':repr(ex),'utc':utc(),'traceback':traceback.format_exc()}
        LEDGER[key]={'task':name,'status':status,'error':repr(ex)}; log(status+' '+name+': '+repr(ex))
        try: put(f'attempts/{SESSION}/{name}/{key}_{time.time_ns()}.json',jb(record))
        except Exception as persist_error: log('Failure record persistence error: '+repr(persist_error))
        return None

def checked(name,expected):
    p=fetch(name); assert sha(p)==expected, name; return p
RUNS={}; CORE={}; XGB={}; AUG=defaultdict(list); AMBIG_CORE=set()
def discover():
    for n in sorted(INV):
        if not n.endswith('/evaluation/evaluation.json'): continue
        if not n.startswith(('production/','replication/','extensions/augmentation_mild_v1/','extensions/cpu_analysis_v1/xgboost/')): continue
        root=n.removesuffix('/evaluation/evaluation.json')
        try:
            ev=read(n); e=ev['experiment']; c=json.loads(e['config_text'])
            if e['smoke']: continue
            assert digest(e['config_text'].encode())==e['config_sha256']; assert ev['manifest_sha256']==MANIFESTS[e['held_out_dataset']] and ev['label_map_sha256']==ENV['label_map']
            assert ev['label_names']==LABELS and ev['threshold_source']=='development validation only' and ev['threshold_policy']=='per-lead'
            files={p['name']:p['sha256'] for p in ev['prediction_files']}; assert set(files)=={f'{s}_{l}.npz' for s in ('val','test') for l in LEADS}
            if not all(root+'/predictions/'+f in INV for f in files): raise Blocked('Incomplete prediction inventory')
            assert root+'/evaluation/results.csv' in INV
            key=(e['architecture'],e['training_strategy'],e['held_out_dataset'],int(e['seed']))
            r={'root':root,'key':key,'ev':ev,'exp':e,'config':c,'files':files}; RUNS[root]=r
            if root.startswith('extensions/augmentation'): AUG[key].append(r)
            elif e['architecture']=='xgboost':
                assert e['held_out_dataset'] not in XGB; XGB[e['held_out_dataset']]=r
            else:
                if key in CORE or key in AMBIG_CORE:
                    CORE.pop(key,None); AMBIG_CORE.add(key); raise RuntimeError('Duplicate frozen run identity '+str(key))
                CORE[key]=r
        except Exception as ex:
            log(f'Inventory exclusion {root}: {ex}'); LEDGER['inventory:'+root]={'task':'inventory','status':'BLOCKED' if isinstance(ex,Blocked) else 'FAIL','error':repr(ex)}
    log(f'Frozen deep runs={len(CORE)}, XGB={len(XGB)}, augmentation identities={len(AUG)}')
def rrefs(r,leads=LEADS,splits=('test',)):
    root=r['root']; return refs([root+'/evaluation/evaluation.json']+[root+f'/predictions/{s}_{l}.npz' for l in leads for s in splits])
def pred(r,l,split='test'):
    f=f'{split}_{l}.npz'; b=load_predictions(checked(r['root']+'/predictions/'+f,r['files'][f])); assert b['metadata']['experiment']==r['exp'] and b['metadata']['split']==split and b['metadata']['lead_count']==l
    return align_predictions(b,ROT[r['key'][2]])
def align(a,b):
    for k in ('record_key','label_mask','y_true'): assert np.array_equal(a[k],b[k],equal_nan=True) if k=='y_true' else np.array_equal(a[k],b[k]),k

def prior_audit_reuse():
    root='extensions/cpu_analysis_v11/independent_integrity_audit/summary/'
    names=[root+n for n in ('summary.json','COMPLETE.json','verified_calibration_brier_ece.csv','verified_error_diagnostic_summary.csv')]
    return {'audit_summary':read(names[0]),'artifacts':[dict(INV[n],sha256=sha(fetch(n))) for n in names],'note':'Prior V11 audited results referenced, not rerun. Existing V2 reliability and V3 shared-threshold results remain source evidence.'}

def dataset_shift():
    r=ROT['PTB-XL']; combos={}; out={}
    for s in SOURCES:
        t=r[r.dataset==s]; y=t[LABELS].to_numpy(dtype=int); code=y@np.array([8,4,2,1]); p=np.bincount(code,minlength=16)/len(t); combos[s]=p
        g=t.groupby('group_id').size(); out[s]={'n':len(t),'prevalence':dict(zip(LABELS,y.mean(0))),'cooccurrence_counts':y.T@y,'joint_label_pattern_probability':p,'groups':len(g),'multirecord_groups':int((g>1).sum()),'max_group_size':int(g.max()),'known_patient_records':int((t.patient_id!='').sum())}
    return {'sources':out,'pattern_order':[format(i,'04b') for i in range(16)],'jensen_shannon_divergence_bits':[{'a':a,'b':b,'jsd':jensenshannon(combos[a],combos[b],base=2)**2} for a,b in itertools.combinations(SOURCES,2)]}

def all_tables():
    if len(CORE)!=40: raise Blocked(f'Expected 40 unique frozen runs, found {len(CORE)}')
    frames=[]
    for r in CORE.values():
        d=table(r['root']+'/evaluation/results.csv'); e=r['exp']
        for k in ('architecture','training_strategy','held_out_dataset','seed','checkpoint_sha256','config_sha256'): assert (d[k]==e[k]).all(),(r['root'],k)
        frames.append(d)
    d=pd.concat(frames,ignore_index=True); d=d[(d.evaluation_split=='test')&d.metric.isin(['auroc','auprc','f1'])].copy()
    ids=['architecture','training_strategy','held_out_dataset','seed','lead_count','diagnosis','metric']; assert not d.duplicated(ids).any(); assert len(d)==40*5*5*3
    return d

def table_sensitivity():
    d=all_tables(); ids=['architecture','held_out_dataset','seed','lead_count','diagnosis','metric']; p=d.pivot(index=ids,columns='training_strategy',values='value').reset_index(); p['gain']=p.structured_lead_dropout-p.standard
    group=['architecture','lead_count','diagnosis','metric']; rows=[]
    for excluded_type,excluded in [('none',None)]+[('source',s) for s in SOURCES]+[('seed',int(s)) for s in sorted(p.seed.unique())]:
        t=p if excluded is None else p[p.held_out_dataset!=excluded] if excluded_type=='source' else p[p.seed!=excluded]
        for key,g in t.groupby(group):
            rows.append(dict(zip(group,key),excluded_type=excluded_type,excluded=excluded,run_mean=g.gain.mean(),source_balanced_mean=g.groupby('held_out_dataset').gain.mean().mean(),n=len(g),positive=int((g.gain>0).sum()),minimum=g.gain.min(),maximum=g.gain.max()))
    idx=['architecture','training_strategy','held_out_dataset','seed','diagnosis','metric']; wide=d.pivot(index=idx,columns='lead_count',values='value').reset_index(); nonmono=[]
    for l,h in zip(LEADS[1:],LEADS[:-1]):
        t=wide[wide[l]>wide[h]].copy(); t['from_leads']=h;t['to_leads']=l;t['gain']=t[l]-t[h]; nonmono.extend(t[idx+['from_leads','to_leads','gain']].to_dict('records'))
    worst=d.loc[d.groupby(['architecture','training_strategy','lead_count','diagnosis','metric']).value.idxmin()]
    arch=d.pivot(index=['training_strategy','held_out_dataset','seed','lead_count','diagnosis','metric'],columns='architecture',values='value').reset_index(); arch['transformer_minus_cnn']=arch.waveform_transformer-arch.rescnn
    prevalence=[]
    rot=ROT.get('PTB-XL')
    if rot is not None:
        for source,g in rot.groupby('dataset'):
            for label in LABELS:
                q=d[(d.held_out_dataset==source)&(d.diagnosis==label)&(d.metric.isin(['auroc','auprc']))]
                for key,h in q.groupby(['architecture','training_strategy','lead_count','metric']):
                    prevalence.append(dict(zip(['architecture','training_strategy','lead_count','metric'],key),source=source,diagnosis=label,prevalence=float(g[label].astype(float).mean()),mean_value=float(h.value.mean()),n_seeds=len(h)))
    return {'source_prevalence_performance':prevalence,'strategy_sensitivity':rows,'matched_strategy':p.to_dict('records'),'architecture_gap':arch.to_dict('records'),'nonmonotonic':nonmono,'worst_diagnosis':worst.to_dict('records'),'balanced_seed42_43':p[p.seed.isin([42,43])].groupby(group).gain.agg(['mean','min','max','count']).reset_index().to_dict('records'),'architecture_strategy_interaction':arch.pivot(index=['held_out_dataset','seed','lead_count','diagnosis','metric'],columns='training_strategy',values='transformer_minus_cnn').assign(interaction=lambda f:f.structured_lead_dropout-f.standard).reset_index().to_dict('records'),'note':'Mask identity changes as well as cardinality; descriptive fixed runs.'}

def rank_scores(y,p):
    return {'auroc':roc_auc_score(y,p),'auprc':average_precision_score(y,p)} if len(np.unique(y))==2 else {'auroc':None,'auprc':None}
def diagnostic(r,l):
    a=pred(r,l); v=pred(r,l,'val'); y=a['y_true']; p=a['y_prob']; m=a['label_mask']; t=np.array(r['ev']['thresholds'][str(l)]); rows=[]
    from src.evaluation.metrics import select_f1_thresholds
    np.testing.assert_allclose(select_f1_thresholds(v['y_true'],v['y_prob'],v['label_mask']),t,rtol=0,atol=1e-12)
    for j,label in enumerate(LABELS):
        z=y[m[:,j],j]; q=p[m[:,j],j]; dec=q>=t[j]; confidence=np.abs(q-t[j]); order=np.argsort(-confidence,kind='stable'); risk=[]
        for coverage in (.1,.25,.5,.75,1.):
            n=max(1,int(np.ceil(coverage*len(z)))); boundary=confidence[order[n-1]]; keep=confidence>=boundary; risk.append({'coverage':keep.mean(),'error':(dec[keep]!=z[keep]).mean()})
        # Exact finite-sample binned Brier identity for bin-mean probabilities, plus residual.
        bins=np.minimum((q*10).astype(int),9); rel=res=0.; mean=z.mean(); binned=np.empty_like(q)
        for b in np.unique(bins):
            k=bins==b; w=k.mean(); o=z[k].mean(); f=q[k].mean(); rel+=w*(f-o)**2; res+=w*(o-mean)**2; binned[k]=f
        unc=mean*(1-mean); bs=np.mean((q-z)**2); bbs=np.mean((binned-z)**2); assert abs(bbs-(rel-res+unc))<1e-10
        vv=v['label_mask'][:,j]; val=rank_scores(v['y_true'][vv,j],v['y_prob'][vv,j]); test=rank_scores(z,q)
        rows.append({'diagnosis':label,'n':len(z),'prevalence':mean,'risk_coverage':risk,'confidence_quantiles':np.quantile(confidence,[0,.1,.25,.5,.75,.9,1]),'brier':bs,'binned_brier':bbs,'reliability':rel,'resolution':res,'uncertainty':unc,'within_bin_residual':bs-bbs,'validation':val,'test':test,'validation_minus_test':{k:val[k]-test[k] if val[k] is not None and test[k] is not None else None for k in val}})
    w=np.array([x['prevalence']*x['n'] for x in rows]); micro=rank_scores(y[m],p[m]); weighted={k:np.average([x['test'][k] for x in rows],weights=w) for k in ('auroc','auprc')}
    return {'identity':r['key'],'lead':l,'diagnoses':rows,'micro':micro,'positive_support_weighted':weighted,'confidence_definition':'absolute distance to frozen validation threshold; ties included; descriptive, not tuned policy'}

def pair_errors(a,b,l):
    x=pred(a,l); z=pred(b,l); align(x,z); rows=[]
    for j,label in enumerate(LABELS):
        m=x['label_mask'][:,j]; y=x['y_true'][m,j]; p=x['y_prob'][m,j]; q=z['y_prob'][m,j]; u=(p>=a['ev']['thresholds'][str(l)][j])!=y; v=(q>=b['ev']['thresholds'][str(l)][j])!=y
        rows.append({'diagnosis':label,'n':len(y),'both_correct':int((~u&~v).sum()),'a_only_wrong':int((u&~v).sum()),'b_only_wrong':int((~u&v).sum()),'both_wrong':int((u&v).sum()),'decision_disagreement':(u!=v).mean(),'mean_abs_probability_difference':np.abs(p-q).mean(),'spearman':spearmanr(p,q).statistic})
    return {'a':a['key'],'b':b['key'],'a_checkpoint':a['exp']['checkpoint_sha256'],'b_checkpoint':b['exp']['checkpoint_sha256'],'lead':l,'rows':rows}

def hard_cases(source,l):
    runs=[r for r in CORE.values() if r['key'][2]==source]; first=None; errors=[]
    for r in runs:
        a=pred(r,l)
        if first is None: first=a
        else: align(first,a)
        errors.append((a['y_prob']>=np.array(r['ev']['thresholds'][str(l)]))!=a['y_true'])
    err=np.stack(errors); out=[]
    for j,label in enumerate(LABELS):
        m=first['label_mask'][:,j]; counts=err[:,m,j].sum(0); out.append({'diagnosis':label,'n':int(m.sum()),'error_count_distribution':np.bincount(counts,minlength=len(runs)+1),'persistent_error_count':int((counts==len(runs)).sum()),'persistent_error_positive':int(((counts==len(runs))&(first['y_true'][m,j]==1)).sum())})
    return {'source':source,'lead':l,'n_runs':len(runs),'checkpoints':[r['exp']['checkpoint_sha256'] for r in runs],'rows':out,'note':'Aggregate only; no individual patient or record IDs exported.'}

def feature_probe(source,l):
    root=f'extensions/cpu_analysis_v1/xgboost/{SLUG[source]}/features'; marker=read(root+'/COMPLETE.json'); progress_path=checked(root+'/progress.json',marker['progress_sha256']); state=json.loads(progress_path.read_text()); assert state['stage']=='complete' and state['workflow']=='xgboost-extraction'
    meta_path=checked(root+'/cache.json',state['artifacts']['cache.json']); meta=json.loads(meta_path.read_text()); assert meta==cache_metadata(source,False) and state['provenance']['cache_metadata']==meta
    x={}; a={}; labels={}; rot=ROT[source]
    for s in ('train','val'):
        name=f'{s}_{l}.npz'; x[s],a[s]=read_features(checked(root+'/'+name,state['artifacts'][name]),rot,meta,split=s,lead_count=l); labels[s]=a[s]['y_true']; assert source not in set(a[s]['dataset_id'])
    classes=sorted(set(a['train']['dataset_id'])); assert len(classes)==3 and set(a['val']['dataset_id'])==set(classes); targets={s:np.searchsorted(classes,a[s]['dataset_id']) for s in x}
    def fit(t,v):
        budget(); scaler=StandardScaler(); t=scaler.fit_transform(t); v=scaler.transform(v); m=LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1e-4,random_state=42)
        with warnings.catch_warnings(): warnings.simplefilter('error',ConvergenceWarning); m.fit(t,targets['train'])
        p=m.predict(v); return {'accuracy':accuracy_score(targets['val'],p),'balanced_accuracy':balanced_accuracy_score(targets['val'],p),'macro_f1':f1_score(targets['val'],p,average='macro'),'confusion':confusion_matrix(targets['val'],p,labels=[0,1,2]),'coef':m.coef_,'iterations':m.n_iter_}
    features=fit(x['train'],x['val']); combined=fit(np.column_stack([x['train'],labels['train']]),np.column_stack([x['val'],labels['val']]))
    # Conditional centering by diagnosis pattern, learned on development train only.
    patt={s:labels[s].astype(int)@np.array([8,4,2,1]) for s in x}; mean=x['train'].mean(0); centers={k:x['train'][patt['train']==k].mean(0) for k in np.unique(patt['train'])}; residual={s:x[s]-np.stack([centers.get(k,mean) for k in patt[s]]) for s in x}; control=fit(residual['train'],residual['val'])
    distributions=[]
    for j,f in enumerate(feature_names()):
        for c in classes:
            a1=x['val'][targets['val']==classes.index(c),j]; distributions.append({'source':c,'feature':f,'mean':a1.mean(),'std':a1.std(),'quantiles':np.quantile(a1,[.05,.25,.5,.75,.95])})
    distances=[]
    scale=x['train'].std(0); scale[scale==0]=1
    for c,d in itertools.combinations(classes,2):
        v1=x['val'][targets['val']==classes.index(c)];v2=x['val'][targets['val']==classes.index(d)]; distances.append({'a':c,'b':d,'standardized_wasserstein':{f:wasserstein_distance(v1[:,j],v2[:,j])/scale[j] for j,f in enumerate(feature_names())}})
    return {'holdout':source,'lead':l,'classes':classes,'n_train':len(x['train']),'n_val':len(x['val']),'features_only':features,'features_plus_diagnoses':combined,'diagnosis_pattern_centered_features':control,'distribution':distributions,'distances':distances,'feature_names':feature_names(),'note':'Development-only fixed linear probes. Pattern centering is exploratory, not proof of removal of label confounding.'}

def history(r):
    h=read(r['root']+'/history.json'); s=read(r['root']+'/run_summary.json'); assert h and [a['epoch'] for a in h]==list(range(1,len(h)+1)); best=max(h,key=lambda a:a['monitor_value']); assert best['epoch']==s['best_epoch']; assert abs(best['monitor_value']-s['best_mean_macro_auroc'])<1e-10
    return {'identity':r['key'],'epochs':len(h),'best_epoch':best['epoch'],'best_monitor':best['monitor_value'],'last_monitor':h[-1]['monitor_value'],'epoch_seconds_median':np.median([x['epoch_seconds'] for x in h]),'sum_epoch_seconds':sum(x['epoch_seconds'] for x in h),'history':h,'device':r['config'].get('runtime',{}).get('device'),'workers':r['config'].get('runtime',{}).get('num_workers'),'note':'Wall-clock epoch times reflect runtime differences, not controlled architecture speed comparisons.'}

def metadata_audit():
    path=REPO/'manifests/data/dataset_manifest.csv.gz'
    if not path.is_file(): raise Blocked('Raw audit metadata manifest absent')
    lm=json.loads((REPO/'manifests/labels/label_map.json').read_text()); expected=lm['upstream']['a_manifest_gzip_sha256']; assert sha(path)==expected
    d=pd.read_csv(path,dtype=str,keep_default_na=False); r=ROT['PTB-XL']; assert {'dataset','record_id'}.issubset(d); assert not d.duplicated(['dataset','record_id']).any()
    t=r[['dataset','record_id']].merge(d,on=['dataset','record_id'],how='left',validate='one_to_one',indicator=True); assert (t._merge=='both').all()
    cols=[c for c in ('sample_rate_hz','n_samples','duration_seconds','age','sex','gender','age_years') if c in t]; rows=[]
    for source,g in t.groupby('dataset'):
        for col in cols:
            raw=g[col]; n=pd.to_numeric(raw,errors='coerce'); valid=n[np.isfinite(n)]; item={'source':source,'field':col,'n':len(g),'blank':int((raw=='').sum()),'numeric_valid':len(valid)}
            if col in ('sex','gender'): item['category_counts']=raw.value_counts().to_dict()
            else: item['quantiles']=valid.quantile([0,.05,.25,.5,.75,.95,1]).to_dict() if len(valid) else {}
            rows.append(item)
    return {'manifest_sha256':sha(path),'available_columns':list(d.columns),'summaries':rows,'note':'Raw field availability, not validated clinical demographic subgroup definitions.'}

def metadata_source_probe(source):
    path=REPO/'manifests/data/dataset_manifest.csv.gz'
    if not path.is_file(): raise Blocked('Raw audit metadata manifest absent')
    lm=json.loads((REPO/'manifests/labels/label_map.json').read_text()); assert sha(path)==lm['upstream']['a_manifest_gzip_sha256']
    raw=pd.read_csv(path,dtype=str,keep_default_na=False); assert not raw.duplicated(['dataset','record_id']).any()
    fields=[f for f in ('sample_rate_hz','n_samples','duration_seconds') if f in raw]
    if not fields: raise Blocked('No verified acquisition fields present')
    # No held-out rows or source-identifying IDs in predictor features.
    r=ROT[source]; r=r[r.split.isin(['train','val'])][['dataset','record_id','split']]
    d=r.merge(raw[['dataset','record_id']+fields],on=['dataset','record_id'],how='left',validate='one_to_one',indicator=True); assert (d._merge=='both').all() and source not in set(d.dataset)
    t=d[d.split=='train']; v=d[d.split=='val']; classes=sorted(t.dataset.unique()); assert len(classes)==3 and set(v.dataset)==set(classes)
    tr=[]; va=[]; used=[]
    for f in fields:
        a=pd.to_numeric(t[f],errors='coerce').to_numpy(float); b=pd.to_numeric(v[f],errors='coerce').to_numpy(float)
        ma=~np.isfinite(a); mb=~np.isfinite(b)
        if ma.all(): continue
        fill=np.median(a[~ma]); tr.extend([np.where(ma,fill,a),ma.astype(float)]); va.extend([np.where(mb,fill,b),mb.astype(float)]); used.extend([f,f+'_missing'])
    if not used: raise Blocked('No finite training metadata')
    scaler=StandardScaler(); x=scaler.fit_transform(np.column_stack(tr)); z=scaler.transform(np.column_stack(va)); y=np.searchsorted(classes,t.dataset); w=np.searchsorted(classes,v.dataset)
    model=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-4,random_state=42)
    with warnings.catch_warnings(): warnings.simplefilter('error',ConvergenceWarning); model.fit(x,y)
    p=model.predict(z)
    return {'holdout':source,'classes':classes,'fields':used,'n_train':len(y),'n_val':len(w),'accuracy':accuracy_score(w,p),'balanced_accuracy':balanced_accuracy_score(w,p),'macro_f1':f1_score(w,p,average='macro'),'confusion':confusion_matrix(w,p,labels=[0,1,2]),'note':'Acquisition-only source probe; training-only median imputation and scaling. No demographics or identifiers.'}

def v16_claim_checks():
    # Exact expectations are copied from the supplied V16 claim-evidence matrix.
    d=all_tables(); x=d[(d.diagnosis=='macro')&(d.metric=='auroc')]; p=x.pivot(index=['architecture','held_out_dataset','seed','lead_count'],columns='training_strategy',values='value').reset_index(); p['gain']=p.structured_lead_dropout-p.standard
    rows=[]
    def check(claim,actual,expected,tolerance=0.):
        rows.append({'claim_id':claim,'actual':actual,'expected':expected,'tolerance':tolerance,'status':'PASS' if abs(actual-expected)<=tolerance else 'MISMATCH'})
    check('C01 run count',len(CORE),40)
    for seed,n in ((42,16),(43,16),(44,8)): check(f'C01 seed {seed}',sum(r['key'][3]==seed for r in CORE.values()),n)
    a=p[p.lead_count==2]; check('C06 seed42 positive',int((a[a.seed==42].gain>0).sum()),8);check('C06 seed42 mean',a[a.seed==42].gain.mean(),.1199,.00005); check('C06 all positive',int((a.gain>0).sum()),20);check('C06 all mean',a.gain.mean(),.1379,.00005)
    for l,expected,n in zip(LEADS,[.0063,.0801,.0849,.0872,.1379],[11,19,20,20,20]):
        z=p[p.lead_count==l];check(f'C08 mean L{l}',z.gain.mean(),expected,.00005);check(f'C08 positive L{l}',int((z.gain>0).sum()),n)
    w=x.pivot(index=['architecture','training_strategy','held_out_dataset','seed'],columns='lead_count',values='value'); loss=(w[12]-w[2]).groupby(level=[0,1]).mean()
    for a,s,e in [('rescnn','standard',.06810),('rescnn','structured_lead_dropout',.00408),('waveform_transformer','standard',.20669),('waveform_transformer','structured_lead_dropout',.00746)]:check(f'C10 {a} {s}',loss.loc[a,s],e,.000005)
    dd=d[(d.metric=='auroc')&(d.lead_count==2)&(d.diagnosis!='macro')].pivot(index=['architecture','held_out_dataset','seed','diagnosis'],columns='training_strategy',values='value').reset_index()
    for label,n in zip(LABELS,[20,19,19,20]):
        q=dd[dd.diagnosis==label];check(f'C11 {label}',int((q.structured_lead_dropout>q.standard).sum()),n)
    return {'checks':rows,'n_pass':sum(r['status']=='PASS' for r in rows),'n_mismatch':sum(r['status']=='MISMATCH' for r in rows),'scope':'Selected numerical V16 evidence-matrix claims C01,C06,C08,C10,C11 only; not full PDF or citation audit.'}

def importance():
    names=[n for n in INV if n.startswith('extensions/cpu_analysis_v6/xgboost_importance_v1/') and n.endswith('/importance.csv')]
    if not names: raise Blocked('No importance tables')
    d=pd.concat([table(n) for n in names],ignore_index=True); ids=['dataset','lead_count','diagnosis','feature']; assert not d.duplicated(ids).any()
    z=d.groupby(['dataset','lead_count','diagnosis','signal_lead']).total_gain_fraction.sum().reset_index(); return {'lead_gain_fractions':z.to_dict('records'),'top_features':d.sort_values('total_gain_fraction',ascending=False).groupby(['dataset','lead_count','diagnosis']).head(10).to_dict('records'),'note':'Native tree importance; not causal or comparable to neural attribution.'}

def provenance():
    out=[]
    for r in RUNS.values():
        e=r['exp']; root=r['root']; out.append({'root':root,'identity':r['key'],'checkpoint_sha256':e['checkpoint_sha256'],'config_sha256':e['config_sha256'],'runtime':r['config'].get('runtime'),'augmentation':r['config'].get('augmentation'),'complete_marker':root+'/COMPLETE.json' in INV,'incomplete_marker':root+'/INCOMPLETE' in INV,'prediction_files':r['files']})
    return {'runs':out,'duplicate_augmentation':{str(k):[{'root':r['root'],'checkpoint':r['exp']['checkpoint_sha256'],'config':r['exp']['config_sha256']} for r in v] for k,v in AUG.items() if len(v)>1},'note':'No checkpoint selected among ambiguous aliases; no new conclusions inferred from markers alone.'}

def record_boot(a,b,l,existing):
    x=pred(a,l); z=pred(b,l); align(x,z); table0=table(existing); assert len(table0)==10 and (table0.n_bootstrap==N_BOOTSTRAP).all() and (table0.bootstrap_seed==SEED).all() and (table0.resample_unit=='group').all(); assert (table0.reference_checkpoint_sha256==a['exp']['checkpoint_sha256']).all() and (table0.candidate_checkpoint_sha256==b['exp']['checkpoint_sha256']).all()
    # Reuse existing group bootstrap; record resampling uses exact repository implementation, each record its own group.
    # Deadline checked inside each replicate through explicit loop.
    from src.evaluation.bootstrap import _scores, resample_units, draw_indices
    y=x['y_true']; m=x['label_mask']; p=x['y_prob']; q=z['y_prob']; keys=x['record_key']; groups=np.full(len(keys),''); order,starts,sizes=resample_units(keys,groups); rng=np.random.Generator(np.random.PCG64(SEED)); point=_scores(y,q,m,LABELS)-_scores(y,p,m,LABELS); reps=np.empty((N_BOOTSTRAP,len(point)))
    for i in range(N_BOOTSTRAP):
        budget(); idx=draw_indices(rng,order,starts,sizes); reps[i]=_scores(y[idx],q[idx],m[idx],LABELS)-_scores(y[idx],p[idx],m[idx],LABELS)
        if (i+1)%250==0: log(f'Record bootstrap {i+1}/{N_BOOTSTRAP}')
    assert np.isfinite(reps).all(); out=[]
    for j,(label,metric) in enumerate(_scopes(LABELS)):
        g=table0[(table0.diagnosis==label)&(table0.metric==metric)]; assert len(g)==1; g=g.iloc[0]; assert abs(point[j]-g.delta)<1e-10
        lo,hi=np.quantile(reps[:,j],[.025,.975]); out.append({'diagnosis':label,'metric':metric,'delta':point[j],'record_ci':[lo,hi],'group_ci':[g.delta_ci_low,g.delta_ci_high],'record_se':reps[:,j].std(ddof=1),'group_se':g.delta_se,'n_groups':int(g.n_resample_units),'n_records':len(keys)})
    return {'rows':out,'n_bootstrap':N_BOOTSTRAP,'note':'Record bootstrap deliberately ignores clustering; sensitivity only. Group interval is primary.'}

def bootstrap_names():
    prefixes=('extensions/cpu_analysis_v1/bootstrap/n2000_bootstrap2026/','extensions/cpu_analysis_v4/architecture_bootstrap_n2000_seed2026/','extensions/cpu_analysis_v7/lead_degradation_12_to_2_n2000_seed2026/','extensions/cpu_analysis_v8/lead_degradation_remaining_n2000_seed2026/')
    return sorted(n for n in INV if n.startswith(prefixes) and n.endswith('/bootstrap.csv'))
def bootstrap_synthesis():
    names=bootstrap_names(); assert len(names)==360
    d=pd.concat([table(n) for n in names],ignore_index=True); assert len(d)==3600 and (d.n_bootstrap==2000).all(); d['ci_positive']=d.delta_ci_low>0; d['ci_negative']=d.delta_ci_high<0
    g=d.groupby(['comparison_kind','diagnosis','metric','candidate_lead_count']).agg(n=('delta','size'),mean=('delta','mean'),median=('delta','median'),positive=('ci_positive','sum'),negative=('ci_negative','sum')).reset_index()
    return {'summary':g.to_dict('records'),'note':'Existing verified intervals reused, no new bootstrap or multiple-comparison inference.'}

def export_summary_tables():
    # Derived presentation tables; underlying item artifacts remain authoritative.
    outputs=[]; frames=defaultdict(list)
    for k,v in RESULTS.items():
        family=LEDGER[k]['task']
        if family=='feature_source_probe':
            for variant in ('features_only','features_plus_diagnoses','diagnosis_pattern_centered_features'):
                q=v[variant];frames['source_probes'].append({'holdout':v['holdout'],'lead':v['lead'],'variant':variant,'balanced_accuracy':q['balanced_accuracy'],'accuracy':q['accuracy'],'macro_f1':q['macro_f1'],'item_key':k})
        elif family=='core_risk_and_aggregation':
            arch,strategy,source,seed=v['identity']
            for q in v['diagnoses']:
                frames['risk_calibration'].append({'architecture':arch,'strategy':strategy,'source':source,'seed':seed,'lead':v['lead'],'diagnosis':q['diagnosis'],'brier':q['brier'],'reliability':q['reliability'],'resolution':q['resolution'],'uncertainty':q['uncertainty'],'within_bin_residual':q['within_bin_residual'],'val_auroc':q['validation']['auroc'],'test_auroc':q['test']['auroc'],'item_key':k})
        elif family=='training_dynamics':
            arch,strategy,source,seed=v['identity'];frames['training_dynamics'].append({'architecture':arch,'strategy':strategy,'source':source,'seed':seed,'epochs':v['epochs'],'best_epoch':v['best_epoch'],'best_monitor':v['best_monitor'],'epoch_seconds_median':v['epoch_seconds_median'],'item_key':k})
        elif family=='selected_v16_claim_audit': frames['v16_claim_checks'].extend(v['checks'])
        elif family=='table_sensitivity':
            for name in ('strategy_sensitivity','balanced_seed42_43','architecture_strategy_interaction','worst_diagnosis','nonmonotonic','source_prevalence_performance'):frames[name].extend(v[name])
        elif family=='record_bootstrap_sensitivity':
            for q in v['rows']:frames['record_bootstrap_sensitivity'].append(dict(q,item_key=k))
    for name,rows in frames.items():
        if rows: outputs.append(put(f'sessions/{SESSION}/tables/{name}.csv',pd.DataFrame(rows).to_csv(index=False).encode()))
    if frames.get('source_probes'):
        try:
            import matplotlib.pyplot as plt
            f=pd.DataFrame(frames['source_probes']); f=f[(f.lead==2)&(f.variant=='features_only')].sort_values('holdout')
            if len(f):
                fig,ax=plt.subplots(figsize=(7,3.8)); ax.bar(f.holdout,f.balanced_accuracy); ax.axhline(1/3,linestyle='--',color='gray',label='3-source chance'); ax.set_ylim(0,1); ax.set_ylabel('Development validation balanced accuracy'); ax.set_title('Two-lead engineered-feature source probe'); ax.tick_params(axis='x',rotation=15); ax.legend(); fig.tight_layout(); buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=220); plt.close(fig); outputs.append(put(f'sessions/{SESSION}/figures/two_lead_feature_source_probe.png',buf.getvalue()))
        except Exception as ex: log('Optional figure issue: '+repr(ex))
    return outputs

# Scheduler: finite, prioritized, independent; no waiting for CPU A/B or GPU.
log('CPU C V14 start'); put(f'sessions/{SESSION}/environment.json',jb(dict(ENV,code=CODE_SHA,utc=utc())))
worker_issue=None
try:
    inventory(); discover()
    add('prior_verified_work_index',refs([n for n in INV if n.startswith('extensions/cpu_analysis_v11/independent_integrity_audit/summary/')]),prior_audit_reuse)
    add('dataset_shift',MANIFESTS,dataset_shift)
    add('metadata_availability',{'manifest':MANIFESTS,'raw_audit':sha(REPO/'manifests/data/dataset_manifest.csv.gz') if (REPO/'manifests/data/dataset_manifest.csv.gz').is_file() else None},metadata_audit)
    add('lineage',refs([r['root']+'/evaluation/evaluation.json' for r in RUNS.values()]),provenance)
    table_refs=refs([r['root']+'/evaluation/results.csv' for r in CORE.values()]+[r['root']+'/evaluation/evaluation.json' for r in CORE.values()])
    add('table_sensitivity',table_refs,table_sensitivity)
    add('selected_v16_claim_audit',table_refs,v16_claim_checks)
    for source in SOURCES:
        add('acquisition_source_probe',{'source':source,'manifest':MANIFESTS[source],'raw_audit':sha(REPO/'manifests/data/dataset_manifest.csv.gz') if (REPO/'manifests/data/dataset_manifest.csv.gz').is_file() else None},lambda s=source:metadata_source_probe(s))
    add('xgb_importance',refs([n for n in INV if n.startswith('extensions/cpu_analysis_v6/xgboost_importance_v1/') and n.endswith('/importance.csv')]),importance)
    add('existing_bootstrap_synthesis',refs(bootstrap_names()),bootstrap_synthesis)
    # Controls already executed by CPU B are deliberately not repeated.
    for l in (2,12,3,4,6):
        for s in SOURCES:
            root=f'extensions/cpu_analysis_v1/xgboost/{SLUG[s]}/features'; names=[root+'/'+f for f in ('COMPLETE.json','progress.json','cache.json',f'train_{l}.npz',f'val_{l}.npz')]; add('feature_source_probe',refs(names),lambda s=s,l=l:feature_probe(s,l))
    for r in CORE.values():
        add('training_dynamics',refs([r['root']+'/'+f for f in ('history.json','run_summary.json','evaluation/evaluation.json')]),lambda r=r:history(r))
    for l in (2,12,3,4,6):
        for r in CORE.values(): add('core_risk_and_aggregation',rrefs(r,[l],('val','test')),lambda r=r,l=l:diagnostic(r,l))
        for source in SOURCES:
            rr=[r for r in CORE.values() if r['key'][2]==source]; add('persistent_errors',sum([rrefs(r,[l]) for r in rr],[]),lambda s=source,l=l:hard_cases(s,l))
            for a,b in itertools.combinations(rr,2):
                ka,kb=a['key'],b['key']; cross_arch=ka[0]!=kb[0] and ka[1]==kb[1] and ka[3]==kb[3]; cross_seed=ka[:3]==kb[:3] and ka[3]!=kb[3]
                if cross_arch or cross_seed: add('cross_model_or_seed_errors',rrefs(a,[l])+rrefs(b,[l]),lambda a=a,b=b,l=l:pair_errors(a,b,l))
            if source in XGB:
                for r in rr:
                    if r['key'][3]==42: add('xgb_error_complementarity',rrefs(XGB[source],[l])+rrefs(r,[l]),lambda a=XGB[source],b=r,l=l:pair_errors(a,b,l))
    # Most useful record-vs-group sensitivity: PTB-XL seed 42, both architectures, 2/12 leads.
    for l in (2,12):
        for arch in ('rescnn','waveform_transformer'):
            a=CORE.get((arch,'standard','PTB-XL',42)); b=CORE.get((arch,'structured_lead_dropout','PTB-XL',42)); name=f'extensions/cpu_analysis_v1/bootstrap/n2000_bootstrap2026/strategy/seed42/ptbxl/{arch}_structured/lead{l}/bootstrap.csv'
            if a and b: add('record_bootstrap_sensitivity',rrefs(a,[l])+rrefs(b,[l])+refs([name]),lambda a=a,b=b,l=l,n=name:record_boot(a,b,l,n))
    # Optional report and other deferred work are explicitly not claimed as completed.
    log(f'Finite independent queue: {len(TASKS)} tasks')
    put(f'sessions/{SESSION}/queue.json',jb([{'task':n,'inputs':i} for n,i,_ in TASKS]))
    for idx,(name,inputs,fn) in enumerate(TASKS):
        if time.monotonic()>DEADLINE-90:
            log(f'Budget reached: {len(TASKS)-idx} unattempted tasks'); break
        log(f'Queue {idx+1}/{len(TASKS)}'); task(name,inputs,fn)
    else: idx=len(TASKS)
    if time.monotonic()<DEADLINE-180:
        live=[{'name':b.name,'generation':int(b.generation),'size':int(b.size or 0),'crc32c':b.crc32c} for b in client.list_blobs(BUCKET,prefix='extensions/augmentation_mild_v1/') if b.name.endswith('/evaluation/evaluation.json')]
        put(f'sessions/{SESSION}/augmentation_end_inventory.json',jb({'utc':utc(),'evaluations':live,'note':'Read-only discovery; augmentation scientific analysis is assigned to CPU A.'}))
except Exception as ex:
    worker_issue=repr(ex); log('Worker issue: '+worker_issue)
    put(f'sessions/{SESSION}/worker_issue.json',jb({'error':worker_issue,'traceback':traceback.format_exc()}))
finally:
    exports=[]
    try:
        exports=export_summary_tables()
    except Exception as ex: log('Summary table export issue: '+repr(ex))
    summary={'session':SESSION,'utc':utc(),'code':CODE_SHA,'summary_tables':exports,'outcomes':dict(Counter(x['status'] for x in LEDGER.values())),'ledger':LEDGER,'queued':len(TASKS),'unattempted':max(0,len(TASKS)-sum(1 for k in LEDGER if not k.startswith('inventory:'))),'worker_issue':worker_issue,'elapsed_hours':(time.monotonic()-START)/3600,'not_implemented':['full manuscript/PDF claim audit (only selected V16 evidence-matrix claims checked)','new held-out inference','demographic performance (metadata semantic validation required)','multiplicity-adjusted tests (no predeclared p-values)','additional augmentation analysis assigned CPU A','deep embedding analyses assigned CPU B'],'no_raw_waveform_download':True,'no_neural_training':True,'no_waiting_for_other_workers':True}
    out=put(f'sessions/{SESSION}/FINAL_HANDOFF.json',jb(summary)); log(f'CPU C FINISHED {summary["outcomes"]}'); log('gs://'+BUCKET+'/'+out['name']); log('SHA256 '+out['sha256'])
