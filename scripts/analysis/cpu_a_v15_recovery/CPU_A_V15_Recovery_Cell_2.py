CODE_SHA = 'bb8933443306ceb9834b72de8e12555f16b88b388df144839289045f7729c873'
# CPU A V15 — Cell 2. Finite resumable RQ1 statistics + missing augmentation.
# No waveform inference, training, or modifications to prior artifacts.
assert PLAN['version']=='cpu_a_v15_snapshot_20261125'
# CODE_SHA is embedded at build time and identifies this exact worker body.
METHOD={'worker_code_sha256':CODE_SHA,**ENV,'method':'paired group PCG64 weighted rank v1; same draws per cohort; percentile 95% CI'}
MASKS={'I_V2':['I','V2'],'II_V2':['II','V2'],'I_II_V3':['I','II','V3'],'I_II_V2_V5':['I','II','V2','V5']}

def existing(rel):
    name=PREFIX+'/'+rel; b=bucket.get_blob(name)
    if b is None:return None
    r={'name':name,'generation':int(b.generation),'bytes':int(b.size),'crc32c':b.crc32c,'md5_hash':b.md5_hash}
    # Output reads deliberately not deadline-gated so final handoff can always be written.
    raw=bucket.blob(name,generation=r['generation']).download_as_bytes(if_generation_match=r['generation'],raw_download=True,checksum='auto',timeout=90)
    assert len(raw)==r['bytes']; c=google_crc32c.Checksum();c.update(raw);assert base64.b64encode(c.digest()).decode()==r['crc32c']
    return raw

def put(rel,raw):
    name=PREFIX+'/'+rel;b=bucket.blob(name)
    try:b.upload_from_string(raw,content_type='application/json' if rel.endswith('.json') else 'application/octet-stream',if_generation_match=0,checksum='auto',timeout=90)
    except PreconditionFailed:
        assert existing(rel)==raw,f'Immutable conflict: {name}'
    assert existing(rel)==raw,f'Readback mismatch: {name}'
    return {'name':name,'bytes':len(raw),'sha256':sha(raw)}

def putj(rel,obj):return put(rel,jb(obj))
def rows(source,split):return ROT[source][ROT[source].split==split].reset_index(drop=True)
def y_for(source,split):return rows(source,split)[LABELS].to_numpy(dtype=float)
def validate_prob(p,n):
    p=np.asarray(p,dtype=np.float64); assert p.shape==(n,4) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p

def close(a,b,msg,tol=1e-10):
    assert np.allclose(a,b,rtol=tol,atol=tol,equal_nan=False),f'{msg}: mismatch {np.max(np.abs(np.asarray(a)-np.asarray(b)))}'

@lru_cache(maxsize=64)
def evaluation(path):
    r=PLAN['runs'][path]; ev=get_json(r['evaluation']);cfg=get_json(r['config']); e=ev['experiment']; ident=r['identity']
    assert [e['architecture'],e['training_strategy'],e['held_out_dataset'],int(e['seed'])]==ident and not e['smoke']
    assert e['checkpoint_sha256']==r['checkpoint_sha256'] and e['config_sha256']==r['config_sha256']==r['config']['sha256']
    assert ev['manifest_sha256']==r['manifest_sha256']==MH[ident[2]]==cfg['runtime']['manifest_sha256']
    assert ev['label_map_sha256']==LH==cfg['runtime']['label_map_sha256'] and ev['label_names']==LABELS
    assert ev['threshold_policy']=='per-lead' and ev['threshold_source']=='development validation only'
    assert bool(cfg.get('augmentation'))==(r['condition']=='augmented')
    return ev

@lru_cache(maxsize=32)
def official(path,lead,split):
    r=PLAN['runs'][path]; ev=evaluation(path); source=r['identity'][2]; ref=r['predictions'][f'{split}_{lead}']
    assert ref['sha256']=={p['name']:p['sha256'] for p in ev['prediction_files']}[f'{split}_{lead}.npz']
    raw=read_ref(ref)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'saved.npz';p.write_bytes(raw); bundle=load_predictions(p)
    assert bundle['metadata']['experiment']==ev['experiment'] and bundle['metadata']['split']==split and bundle['metadata']['lead_count']==lead
    a=align_predictions(bundle,ROT[source]);rr=rows(source,split)
    assert np.array_equal(a['record_key'],rr.record_key.to_numpy()) and np.array_equal(a['y_true'],y_for(source,split)) and a['label_mask'].all()
    return validate_prob(a['y_prob'],len(rr))

@lru_cache(maxsize=64)
def official_threshold(path,lead):
    ev=evaluation(path);source=PLAN['runs'][path]['identity'][2]; t=np.asarray(ev['thresholds'][str(lead)],float)
    assert t.shape==(4,) and np.isfinite(t).all();val=official(path,lead,'val');yv=y_for(source,'val')
    close(select_f1_thresholds(yv,val,None),t,'saved official validation thresholds',1e-10)
    return t

def gpu_run_check(r,path):
    p=PLAN['runs'][path];assert r['path']==path and r['key']==p['identity'] and r['checkpoint_sha256']==p['checkpoint_sha256'] and r['config_sha256']==p['config_sha256'] and r['evaluation_sha256']==p['evaluation']['sha256'] and r['manifest_sha256']==p['manifest_sha256'] and r['augmented']==(p['condition']=='augmented')
def cpu_run_check(r,path):
    p=PLAN['runs'][path];assert r['directory']==path and r['checkpoint_sha256']==p['checkpoint_sha256'] and r['config_sha256']==p['config_sha256'] and r['manifest_sha256']==p['manifest_sha256']

def decode_cpu(a,n,expected_keys):
    # CPU B uses a separate NPZ format. Accept only an unambiguous keyed
    # probability array; reject extra competing vectors or score matrices.
    keys=[k for k in a.files if a[k].ndim==1 and a[k].shape==(n,) and a[k].dtype.kind in 'US' and np.array_equal(a[k].astype(str),expected_keys)]
    vals=[k for k in a.files if a[k].shape==(n,4) and a[k].dtype.kind=='f']
    assert len(keys)==1 and len(vals)==1,f'CPU B NPZ schema ambiguous: {a.files}, keys={keys}, scores={vals}'
    return validate_prob(a[vals[0]],n)

def reconstruct(t,records,split):
    source=PLAN['runs'][t['runs'][0]]['identity'][2]; rr=rows(source,split); keyvec=rr.record_key.to_numpy(str); out=[]
    gpu=t['backend']=='GPU_V8'; manifests=t['manifest_refs'][split]
    for i,mref in enumerate(manifests):
        m=get_json(mref); chunks=m['chunks']; assert m['n_records']==len(rr) and chunks
        if gpu:
            spec=records[0]['result']['spec']; o=records[0]['result']['outputs']; a=o[split]
            assert a['name']==mref['name'] and a['sha256']==mref['sha256'] and a['generation']==mref['generation'] and a['bytes']==mref['bytes']
            assert m['spec']==spec and m['job']==records[0]['result']['job']==fp(spec) and m['split']==split and m['record_keys_sha256']==fp(keyvec.tolist())
            assert m['fields']=={'m0_clean':[len(rr),4],'m1_clean':[len(rr),4]}
        else:
            rec=records[i]; inp=m['inputs'];job=rec['result']['validation_job' if split=='val' else 'test_job']
            assert m['job']==job and inp['split']==split and inp['condition']==t['condition'] and inp['perturbation'] is None and not inp['representation'] and inp['protocol_sha256']==rec['inputs']['protocol_sha256']
            assert m['shape']==[len(rr),4];cpu_run_check(inp['run'],t['runs'][i])
        pos=0
        for c in chunks:
            assert c['start']==pos and pos<c['stop']<=len(rr) and c['job']==m['job']
            if gpu:assert c['split']==split
            else:assert c['inputs']==m['inputs'] and c['sha256']==c['artifact']['sha256']
            pos=c['stop']
        assert pos==len(rr)
        def load_chunk(c):
            a0,b0=c['start'],c['stop'];n=b0-a0; expected=keyvec[a0:b0];raw=read_ref(c['artifact'])
            with np.load(io.BytesIO(raw),allow_pickle=False) as a:
                if gpu:
                    assert set(a.files)=={'keys','metadata','m0_clean','m1_clean'} and np.array_equal(a['keys'],expected)
                    assert json.loads(str(a['metadata'].item()))=={'job':m['job'],'split':split,'start':a0,'stop':b0}
                    return [validate_prob(a[f'm{j}_clean'],n) for j in range(2)]
                return [decode_cpu(a,n,expected)]
        with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as pool: parts=list(pool.map(load_chunk,chunks))
        out.extend(np.concatenate([p[j] for p in parts]) for j in range(2 if gpu else 1))
    assert len(out)==2
    return out

def named_inputs(t):
    rec=[get_json(r) for r in t['record_refs']];source=PLAN['runs'][t['runs'][0]]['identity'][2];gpu=t['backend']=='GPU_V8'
    assert all(r['status']=='PASS' for r in rec)
    if gpu:
        q=rec[0];spec=q['result']['spec'];o=q['result']['outputs'];assert q['task']==spec['task'] and q['task']['kind']=='unseen' and q['task']['condition']==t['condition'] and q['task']['runs']==t['runs'] and spec['backend']=='A100' and spec['protocol_sha256']=='7546aab730ab981952a333433865bb481527aba28b6309a9543d3c27a4d940d8'
        for r,path in zip(spec['runs'],t['runs']):gpu_run_check(r,path)
        assert o['lead_names']==MASKS[t['condition']] and o['threshold_source']=='development validation only';thresholds=o['thresholds']; saved=o['metrics']
    else:
        for r,path in zip(rec,t['runs']):
            assert r['task']=='unseen_named_mask' and r['inputs']['condition']==t['condition'] and r['inputs']['perturbation'] is None and r['inputs']['protocol_sha256']=='e50233023d7b524fa3845b736f5db6b7b809e8a10b444b75e3c87ba2a84c4a20';cpu_run_check(r['inputs']['run'],path)
            assert r['result']['lead_names']==MASKS[t['condition']] and r['result']['threshold_source']=='development validation only'
        thresholds=[r['result']['thresholds'] for r in rec];saved=[r['result']['metrics'] for r in rec]
    val=reconstruct(t,rec,'val');yv=y_for(source,'val');test=reconstruct(t,rec,'test');y=y_for(source,'test')
    for p,v,h,s in zip(test,val,thresholds,saved):
        close(select_f1_thresholds(yv,v,None),h,'named validation-only thresholds')
        actual=compute_metrics(y,p,None,thresholds=np.asarray(h,float),label_names=LABELS)
        for diagnosis,metric in SCOPES:
            k=f'macro_{metric}' if diagnosis=='macro' else f'{diagnosis}/{metric}';close(actual[k],s[k],f'saved named {k}')
        for diagnosis in [*LABELS,'macro']:
            k='macro_f1' if diagnosis=='macro' else f'{diagnosis}/f1';close(actual[k],s[k],f'saved named {k}')
    log('Named test arrays, validation thresholds and saved component metrics verified')
    return test,[np.asarray(h,float) for h in thresholds]

# Exact weighted rank implementation of repeated-record AUROC and average precision.
# Groups are resampled in repository first-appearance order, with PCG64 seed 2026.
# Sorting once per model/label avoids repeatedly sorting identical probabilities.
class Rank:
    def __init__(self,y,p):
        self.order=np.argsort(-p,kind='stable');v=p[self.order];self.start=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1];self.pos=y[self.order].astype(np.int64)
    def score(self,w):
        sw=w[self.order]; a=np.add.reduceat(sw*self.pos,self.start).astype(float); b=np.add.reduceat(sw*(1-self.pos),self.start).astype(float)
        P=a.sum();N=b.sum()
        if P==0 or N==0:return np.nan,np.nan
        tp=np.cumsum(a);fp_=np.cumsum(b);den=tp+fp_;precision=np.divide(tp,den,out=np.zeros_like(tp),where=den>0)
        return float(np.sum(a*(N-fp_+0.5*b))/(P*N)),float(np.sum(a*precision)/P)
def rank_vector(ranks,w):
    x=np.asarray([r.score(w) for r in ranks]);return np.r_[x[:,0],np.mean(x[:,0]),x[:,1],np.mean(x[:,1])]
def cohort(rr):
    order,starts,sizes=resample_units(rr.record_key.to_numpy(str),rr.group_id.to_numpy(str));unit=np.empty(len(rr),np.int64);unit[order]=np.repeat(np.arange(len(sizes)),sizes);return order,starts,sizes,unit

def numerical_test():
    rng=np.random.default_rng(314);n=96;y=(rng.random((n,4))<0.35).astype(float);p=np.round(rng.random((n,4)),1);keys=np.array([f'k{i}' for i in range(n)]);groups=np.array([f'g{i//3}' if i%7 else '' for i in range(n)]);order,starts,sizes=resample_units(keys,groups);unit=np.empty(n,np.int64);unit[order]=np.repeat(np.arange(len(sizes)),sizes)
    r=[Rank(y[:,j],p[:,j]) for j in range(4)];a=np.random.Generator(np.random.PCG64(BOOT_SEED));b=np.random.Generator(np.random.PCG64(BOOT_SEED))
    for _ in range(40):
        idx=draw_indices(a,order,starts,sizes);g=b.integers(0,len(sizes),size=len(sizes));w=np.bincount(g,minlength=len(sizes))[unit];assert np.array_equal(np.bincount(idx,minlength=n),w)
        close(rank_vector(r,w),_scores(y[idx],p[idx],np.ones_like(y[idx],bool),LABELS),'weighted versus actual replicated rows',1e-12)
    close(rank_vector(r,np.ones(n,np.int64)),_scores(y,p,np.ones_like(y,bool),LABELS),'point metric',1e-12)
    log('Numerical acceptance PASS: tied scores and unequal clusters; 40 exact PCG64 draws versus repository metrics')

def npy_bytes(a):
    b=io.BytesIO();np.save(b,a,allow_pickle=False);return b.getvalue()
def arrhash(a):return sha(npy_bytes(np.asarray(a,dtype=np.float64)))

def score_replicates(source,p):
    rr=rows(source,'test');y=y_for(source,'test');order,starts,sizes,unit=cohort(rr);ranks=[Rank(y[:,j],p[:,j]) for j in range(4)]
    point=rank_vector(ranks,np.ones(len(rr),np.int64));close(point,_scores(y,p,np.ones_like(y,bool),LABELS),'full cohort rank acceptance',1e-12)
    cache_method=OLD_HANDOFF['method'] if {k:v for k,v in METHOD.items() if k!='worker_code_sha256'}=={k:v for k,v in OLD_HANDOFF['method'].items() if k!='worker_code_sha256'} else METHOD
    ident={'method':cache_method,'source':source,'manifest_sha256':MH[source],'keys_sha256':fp(rr.record_key.tolist()),'probability_sha256':arrhash(p)};key=fp(ident)
    path=f'score_cache/{key}';putj(path+'/protocol.json',ident)
    rng=np.random.Generator(np.random.PCG64(BOOT_SEED));allblocks=[]
    for start in range(0,N_BOOTSTRAP,BLOCK):
        check_time();stop=min(start+BLOCK,N_BOOTSTRAP);rel=f'{path}/{start:04d}.npy';old=existing(rel)
        if old is not None:
            arr=np.load(io.BytesIO(old),allow_pickle=False);assert arr.shape==(stop-start,10) and arr.dtype==np.float64 and np.isfinite(arr).all()
            # Advance the very same stream even when the block is reused.
            for _ in range(start,stop):rng.integers(0,len(sizes),size=len(sizes))
        else:
            arr=np.empty((stop-start,10),np.float64)
            for k in range(stop-start):
                if k%25==0:check_time()
                draws=rng.integers(0,len(sizes),size=len(sizes));w=np.bincount(draws,minlength=len(sizes))[unit];arr[k]=rank_vector(ranks,w)
            assert np.isfinite(arr).all(),'Degenerate resample; do not silently change macro denominator'
            put(rel,npy_bytes(arr))
        allblocks.append(arr)
    return point,np.concatenate(allblocks),key,int(len(sizes))

def diag(y,p,t):
    d=compute_metrics(y,p,None,thresholds=t,label_names=LABELS); rows_=[]
    for j,name in enumerate(LABELS):
        z=p[:,j];truth=y[:,j];bins=np.minimum((z*10).astype(int),9);n=np.bincount(bins,minlength=10);psum=np.bincount(bins,weights=z,minlength=10);ysum=np.bincount(bins,weights=truth,minlength=10)
        rows_.append({'diagnosis':name,'brier':float(np.mean((z-truth)**2)),'ece10':float(np.abs(psum-ysum).sum()/len(z)),'f1':float(d[name+'/f1']),'auroc':float(d[name+'/auroc']),'auprc':float(d[name+'/auprc']),'threshold':float(t[j]),'n_positive':int(truth.sum()),'n_records':len(z),'bins':[{'bin':i,'n':int(n[i]),'mean_p':float(psum[i]/n[i]) if n[i] else None,'prevalence':float(ysum[i]/n[i]) if n[i] else None} for i in range(10)]})
    rows_.append({'diagnosis':'macro',**{k:float(np.mean([r[k] for r in rows_])) for k in ('brier','ece10','f1','auroc','auprc')}})
    return rows_
def transitions(y,a,b,ta,tb):
    a=a>=ta;b=b>=tb;ya=a==y;yb=b==y;return [{'diagnosis':name,'both_correct':int(np.sum(ya[:,j]&yb[:,j])),'both_wrong':int(np.sum(~ya[:,j]&~yb[:,j])),'corrected':int(np.sum(~ya[:,j]&yb[:,j])),'new_error':int(np.sum(ya[:,j]&~yb[:,j])),'decision_disagreement':float(np.mean(a[:,j]!=b[:,j]))} for j,name in enumerate(LABELS)]

def run_task(t):
    paths=t['runs'];source=PLAN['runs'][paths[0]]['identity'][2];lead=t['lead'];y=y_for(source,'test');ev=[evaluation(p) for p in paths]
    if t['kind']=='unseen':
        named,nt=named_inputs(t);same=[official(p,lead,'test') for p in paths];st=[official_threshold(p,lead) for p in paths];full=[official(p,12,'test') for p in paths];ft=[official_threshold(p,12) for p in paths]
        probs=named+same+full;thresholds=nt+st+ft;roles=['unseen_standard','unseen_structured','official_standard','official_structured','full_standard','full_structured']
        # Each vector is applied to identical cluster draws; signs explicit.
        contrasts={'unseen_strategy':[-1,1,0,0,0,0],'standard_unseen_minus_official':[1,0,-1,0,0,0],'structured_unseen_minus_official':[0,1,0,-1,0,0],'strategy_by_unseen_mask':[-1,1,1,-1,0,0],'standard_unseen_minus_full':[1,0,0,0,-1,0],'structured_unseen_minus_full':[0,1,0,0,0,-1],'robustness_interaction_vs_full':[-1,1,0,0,1,-1]}
        pairs=[(0,1),(2,0),(3,1),(4,0),(5,1)]
        caveat='Unseen inference and saved official/full references may differ by backend/precision despite acceptance; cross-condition contrasts are saved-reference comparisons.'
    else:
        probs=[official(p,lead,'test') for p in paths];thresholds=[official_threshold(p,lead) for p in paths];roles=['original','augmented'];contrasts={'augmentation_associated_delta':[-1,1]};pairs=[(0,1)];caveat='Augmentation-associated contrast, not a fully controlled causal effect; training implementation and worker settings differ.'
    point=[];reps=[];cache_keys=[];n_groups=None
    for role,p in zip(roles,probs):
        log(f'  scoring {role}');v,r,k,n=score_replicates(source,p);point.append(v);reps.append(r);cache_keys.append(k)
        if n_groups is None:n_groups=n
        assert n_groups==n
    point=np.asarray(point);reps=np.asarray(reps); result_rows=[]
    for name,co in contrasts.items():
        c=np.asarray(co,float);v=c@point;d=np.einsum('m,mbs->bs',c,reps);assert np.isfinite(d).all()
        for j,(diagnosis,metric) in enumerate(SCOPES):
            lo,hi=np.quantile(d[:,j],[.025,.975]);result_rows.append({'contrast':name,'diagnosis':diagnosis,'metric':metric,'delta':float(v[j]),'ci_low':float(lo),'ci_high':float(hi),'se':float(np.std(d[:,j],ddof=1)),'n_valid':N_BOOTSTRAP,'n_bootstrap':N_BOOTSTRAP})
    return {'rows':result_rows,'point_metrics':{role:[{'diagnosis':d,'metric':m,'value':float(point[i,j])} for j,(d,m) in enumerate(SCOPES)] for i,role in enumerate(roles)},'calibration':{role:diag(y,p,h) for role,p,h in zip(roles,probs,thresholds)},'transitions':[{'reference':roles[i],'candidate':roles[j],'rows':transitions(y,probs[i],probs[j],thresholds[i],thresholds[j])} for i,j in pairs],'score_cache_keys':cache_keys,'roles':roles,'contrasts':contrasts,'n_records':len(y),'n_groups':n_groups,'interpretation':caveat+' Intervals quantify fixed-checkpoint test-sample uncertainty; no training-seed or hospital-level uncertainty; unadjusted for multiplicity.'}

# Scheduler: one finite pass; no polling, no rerun of V14 or GPU.
numerical_test();log('CPU A V15 recovery worker started (four groups only)');putj(f'sessions/{SESSION}/environment.json',{'method':METHOD,'plan_sha256':PLAN_SHA,'recovery_only':True,'previous_handoff':RECOVERY_HANDOFF_REF,'started_utc':utc(),'cores':CORES,'max_hours':MAX_HOURS})
OUT=[];ROWS=[];last=None
for i,target in enumerate(RECOVERY_TARGETS):
    t=target['task']
    ident={'task':t,'runs':[PLAN['runs'][p] for p in t['runs']],'method':METHOD};key=fp(ident);family=t['kind'];rel=f'items/{family}/{key}.json';last=i
    meta={'kind':family,'backend':t['backend'],'condition':t['condition'],'lead':t['lead'],'architecture':PLAN['runs'][t['runs'][0]]['identity'][0],'held_out_dataset':PLAN['runs'][t['runs'][0]]['identity'][2],'seed':PLAN['runs'][t['runs'][0]]['identity'][3],'model_condition':PLAN['runs'][t['runs'][0]]['condition'],'supersedes_failed_fingerprint':target['old_fingerprint']}
    try:
        check_time();old=existing(rel)
        if old is not None:
            obj=json.loads(old);assert obj['fingerprint']==key and obj['inputs']==ident and obj['status']=='PASS' and obj['result_sha256']==fp(obj['result']);status='REUSED';result=obj['result']
        else:
            log(f'{i+1}/4 START {meta}');result=run_task(t);obj={'status':'PASS','task_id':family,'fingerprint':key,'inputs':ident,'result':result,'result_sha256':fp(result)};putj(rel,obj);status='PASS'
        OUT.append({'fingerprint':key,'status':status,'path':PREFIX+'/'+rel,'sha256':sha(jb(obj)),**meta});ROWS.extend([{**meta,'fingerprint':key,**r} for r in result['rows']]);log(f'{i+1}/4 {status} | {dict(Counter(x["status"] for x in OUT))}')
    except DeadlineStop as ex:
        OUT.append({'fingerprint':key,'status':'DEFERRED','reason':str(ex),**meta});break
    except Exception as ex:
        failure={'status':'FAIL','fingerprint':key,'inputs':ident,'error':repr(ex),'traceback':traceback.format_exc(),'utc':utc()};ref=putj(f'attempts/{SESSION}/{family}/{key}_{uuid.uuid4().hex[:8]}.json',failure);OUT.append({'fingerprint':key,'status':'FAIL','attempt':ref,**meta});log(f'{i+1}/4 FAIL {ex!r}')
# Persist summary even when the cooperative deadline is reached.
summary_refs=[]
if ROWS:
    df=pd.DataFrame(ROWS);summary_refs.append(put(f'sessions/{SESSION}/contrast_rows.csv',df.to_csv(index=False).encode()))
    macro=df[df.diagnosis=='macro'].copy();macro['positive']=macro.delta>0;macro['ci_positive']=macro.ci_low>0;macro['ci_negative']=macro.ci_high<0
    cols=['kind','model_condition','architecture','contrast','metric'];s=macro.groupby(cols).agg(n=('delta','size'),mean=('delta','mean'),worst=('delta','min'),positive=('positive','sum'),ci_positive=('ci_positive','sum'),ci_negative=('ci_negative','sum')).reset_index();summary_refs.append(put(f'sessions/{SESSION}/descriptive_summary.csv',s.to_csv(index=False).encode()))
    sc=macro.groupby(cols+['held_out_dataset']).delta.mean().reset_index();bal=sc.groupby(cols).agg(equal_observed_source_mean=('delta','mean'),n_sources=('held_out_dataset','nunique')).reset_index();summary_refs.append(put(f'sessions/{SESSION}/equal_source_descriptive.csv',bal.to_csv(index=False).encode()))

counts=dict(Counter(x['status'] for x in OUT));handoff={'session':SESSION,'finished_utc':utc(),'method':METHOD,'plan_sha256':PLAN_SHA,'previous_handoff':RECOVERY_HANDOFF_REF,'prior_pass_count':105,'recovery_only':True,'planned_groups':len(RECOVERY_TARGETS),'unvisited_groups':len(RECOVERY_TARGETS)-len(OUT),'outcomes':counts,'items':OUT,'summary_artifacts':summary_refs,'limitations':['No extra inference or training. Missing CNN masks and ambiguous Chapman augmentation aliases are not filled or selected.','Intervals are paired fixed-checkpoint group bootstrap, nominal 95%, no multiplicity adjustment.','Source and seed summaries descriptive; incomplete coverage and different inference backends retained explicitly.','Five missing augmentation groups combine one bootstrap and one diagnostic each; do not count them as ten independent experiments.']}
h=putj(f'sessions/{SESSION}/FINAL_HANDOFF.json',handoff);log(f'CPU A V15 RECOVERY FINISHED {counts}; unvisited={handoff["unvisited_groups"]}');print('gs://'+BUCKET+'/'+h['name']);print('SHA256',h['sha256']);print('No idle polling. No prior GCS artifacts modified.')
