CODE_SHA = '928af95bc02bda6bdc565dca480c0d4acc2af5428683d786c6e294eb94d9b1b4'
# CPU C V15 — finite, resumable RQ3 analysis. No waveform inference or deep training.
assert PLAN['version']=='cpu_c_v15_snapshot_20261125'
METHOD={'worker_code_sha256':CODE_SHA,**ENV,'method':'paired group PCG64 weighted rank v1; same draws per cohort; percentile CI','primary':'augmentation-associated robustness interaction; fresh same-GPU clean/corrupted predictions; saved validation cutoffs'}
PERT=PLAN['perturbations']; assert PERT==['baseline_wander','gain','gaussian_noise','lead_corruption','time_shift']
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
    ident={'method':METHOD,'source':source,'manifest_sha256':MH[source],'keys_sha256':fp(rr.record_key.tolist()),'probability_sha256':arrhash(p)};key=fp(ident)
    path=f'score_cache/{key}';putj(path+'/protocol.json',ident)
    rng=np.random.Generator(np.random.PCG64(BOOT_SEED));allblocks=[]
    for start in range(0,N_BOOTSTRAP,BLOCK):
        check_time();stop=min(start+BLOCK,N_BOOTSTRAP);rel=f'{path}/{start:04d}.npy';marker=rel+'.json';old=existing(marker)
        if old is not None:
            meta=json.loads(old);assert meta['cache_key']==key and meta['start']==start and meta['stop']==stop
            raw=existing(rel);assert raw is not None and sha(raw)==meta['sha256'] and len(raw)==meta['bytes']
            arr=np.load(io.BytesIO(raw),allow_pickle=False);assert arr.shape==(stop-start,10) and arr.dtype==np.float64 and np.isfinite(arr).all()
            for _ in range(start,stop):rng.integers(0,len(sizes),size=len(sizes))
        else:
            arr=np.empty((stop-start,10),np.float64)
            for k in range(stop-start):
                if k%25==0:check_time()
                draws=rng.integers(0,len(sizes),size=len(sizes));w=np.bincount(draws,minlength=len(sizes))[unit];arr[k]=rank_vector(ranks,w)
            assert np.isfinite(arr).all(),'Degenerate resample; do not silently change macro denominator'
            raw=npy_bytes(arr);put(rel,raw);putj(marker,{'cache_key':key,'start':start,'stop':stop,'sha256':sha(raw),'bytes':len(raw)})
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


# Five contrasts, all oriented explicitly. Roles: original clean, original
# corrupted, augmented clean, augmented corrupted. Positive interaction =
# augmentation-associated reduction in corruption-induced performance loss.
ROLES=['original_clean','original_corrupted','augmented_clean','augmented_corrupted']
CONTRASTS={'original_corrupted_minus_clean':[-1,1,0,0],'augmented_corrupted_minus_clean':[0,0,-1,1],'augmented_minus_original_corrupted':[0,-1,0,1],'augmented_minus_original_clean':[-1,0,1,0],'augmentation_robustness_interaction':[1,-1,-1,1]}
SECONDARY_EFFECTS=['original_corrupted_minus_clean','augmented_corrupted_minus_clean','augmentation_robustness_interaction']
G={g['group_id']:g for g in PLAN['groups']}

def check_metric_dict(actual,saved,label):
    assert set(actual)==set(saved),f'{label}: metric fields differ'
    for k in actual:
        a,b=actual[k],saved[k]
        if b is None:assert not np.isfinite(a),f'{label}: {k}'
        else:close(a,b,label+' '+k,1e-10)

def scalar_metrics(y,p,t):return compute_metrics(y,p,np.ones_like(y,bool),thresholds=t,label_names=LABELS)

@lru_cache(maxsize=1)
def reconstruct_group(group_id):
    g=G[group_id]; paths=g['runs']; lead=g['lead']; source=g['identity'][2];rr=rows(source,'test');y=y_for(source,'test'); keys=rr.record_key.to_numpy(str)
    r=get_json(g['record_ref']); result=r['result']; spec=result['spec']; o=result['outputs']; m=get_json(g['manifest_ref'])
    assert r['status']==result['status']=='PASS' and r['result_sha256']==fp(result)
    assert r['task']==spec['task'] and r['task']['kind']=='corruption' and r['task']['rq']=='RQ3' and r['task']['condition']==lead and r['task']['runs']==paths
    assert spec['backend']=='A100' and spec['precision']==g['precision'] and spec['precision'] in ('fp32','historical_cuda') and spec['protocol_sha256']=='7546aab730ab981952a333433865bb481527aba28b6309a9543d3c27a4d940d8'
    assert result['job']==g['job']==fp(spec)==m['job'] and m['spec']==spec and m['split']=='test' and m['record_keys_sha256']==fp(keys.tolist())
    assert o['lead_count']==lead and o['n_test']==m['n_records']==len(rr)
    assert all(g['manifest_ref'][k]==v for k,v in o['test'].items())
    assert m['fields']=={f'm{i}_{k}':[len(rr),4] for i in range(2) for k in ['clean']+PERT}
    assert len(paths)==len(spec['runs'])==2 and PLAN['runs'][paths[0]]['identity']==PLAN['runs'][paths[1]]['identity']==g['identity']
    assert [PLAN['runs'][p]['condition'] for p in paths]==['original','augmented']
    for run,p in zip(spec['runs'],paths):gpu_run_check(run,p);evaluation(p)
    cfg=get_json(PLAN['runs'][paths[1]]['config']);aug=cfg['augmentation']
    assert aug['seed']==2026 and aug['config_sha256']=='08c03781a0774d58d69ea7198ffc46378ef57dd16b26af52144501f83dc6943c'
    assert sha((REPO/'configs/augmentation_mild.yaml').read_bytes())==aug['config_sha256'] and aug['perturbations']==GPU_PROTOCOL['perturbations'] and set(aug['perturbations'])==set(PERT)
    thresholds=[official_threshold(p,lead) for p in paths]
    for t,s in zip(thresholds,o['metrics']):close(t,s['thresholds'],'saved clean validation thresholds',1e-12)
    chunks=m['chunks'];pos=0
    for c in chunks:
        assert c['start']==pos and pos<c['stop']<=len(rr) and c['job']==m['job'] and c['split']=='test';pos=c['stop']
    assert pos==len(rr)
    fields=sorted(m['fields'])
    def load_chunk(c):
        a,b=c['start'],c['stop']; raw=read_ref(c['artifact'])
        with np.load(io.BytesIO(raw),allow_pickle=False) as ar:
            assert set(ar.files)==set(fields)|{'keys','metadata'} and np.array_equal(ar['keys'],keys[a:b])
            assert json.loads(str(ar['metadata'].item()))=={'job':m['job'],'split':'test','start':a,'stop':b}
            return {k:validate_prob(ar[k],b-a) for k in fields}
    with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as pool:parts=list(pool.map(load_chunk,chunks))
    probs={k:np.concatenate([p[k] for p in parts]) for k in fields}
    # Independently reproduce every saved component metric, including clean
    # reference offsets, before computing any confidence interval.
    for i,p in enumerate(paths):
        saved=o['metrics'][i]; clean=probs[f'm{i}_clean']; t=thresholds[i]
        ref=official(p,lead,'test');refm=scalar_metrics(y,ref,t);cleanm=scalar_metrics(y,clean,t)
        check_metric_dict(refm,saved['clean_saved_reference'],'official reference')
        check_metric_dict(cleanm,saved['clean'],'fresh GPU clean')
        check_metric_dict({k:cleanm[k]-refm[k] for k in cleanm},saved['clean_minus_reference'],'clean minus saved reference')
        err=np.abs(clean-ref);close(err.max(),saved['clean_reference_probability_max_abs'],'clean max absolute difference',1e-10);close(err.mean(),saved['clean_reference_probability_mean_abs'],'clean mean absolute difference',1e-10)
        for pert in PERT:
            cor=scalar_metrics(y,probs[f'm{i}_{pert}'],t);check_metric_dict(cor,saved['corrupted'][pert],pert)
            check_metric_dict({k:cleanm[k]-cor[k] for k in cleanm},saved['degradation'][pert],'degradation '+pert)
    for pert in PERT:
        a,b=o['metrics'];check_metric_dict({k:a['degradation'][pert][k]-b['degradation'][pert][k] for k in a['degradation'][pert]},o['augmentation_robustness_interaction'][pert],'interaction '+pert)
    log(f'{group_id}: verified {len(chunks)} chunks, {len(rr):,} records, all 12 prediction arrays, thresholds and saved metrics')
    return probs,thresholds,o

def stat_rows(name,v,d,adjusted=False):
    assert d.shape==(N_BOOTSTRAP,len(SCOPES)) and np.isfinite(d).all() and np.isfinite(v).all()
    out=[]
    for j,(diagnosis,metric) in enumerate(SCOPES):
        lo,hi=np.quantile(d[:,j],[.025,.975]); r={'contrast':name,'diagnosis':diagnosis,'metric':metric,'delta':float(v[j]),'ci_low':float(lo),'ci_high':float(hi),'se':float(np.std(d[:,j],ddof=1)),'n_valid':N_BOOTSTRAP,'n_bootstrap':N_BOOTSTRAP}
        # Five perturbations within a fixed model pair / lead / metric / diagnosis.
        # This is a within-family Bonferroni percentile sensitivity, NOT global FWER.
        if adjusted:
            l,h=np.quantile(d[:,j],[.005,.995]);r.update(ci99_low=float(l),ci99_high=float(h),multiplicity_family='five perturbations, fixed model pair/lead/metric/diagnosis; Bonferroni nominal 99%')
        out.append(r)
    return out

def primary_ident(t):return {'task':t,'runs':[PLAN['runs'][p] for p in t['runs']],'method':METHOD}

def task_rel(t):return f'items/corruption/{fp(primary_ident(t))}.json'

MEM_GROUP=None;MEM_SCORES={}
def run_primary(t):
    global MEM_GROUP
    if MEM_GROUP!=t['group_id']:MEM_SCORES.clear();MEM_GROUP=t['group_id']
    source=t['identity'][2];pert=t['perturbation'];y=y_for(source,'test');probs,th,o=reconstruct_group(t['group_id'])
    ps=[probs['m0_clean'],probs['m0_'+pert],probs['m1_clean'],probs['m1_'+pert]];thresholds=[th[0],th[0],th[1],th[1]]
    points=[];reps=[];cache_keys=[];ng=None
    for role,p in zip(ROLES,ps):
        log(f'  {t["group_id"]} {pert} {role}');ah=arrhash(p)
        if ah not in MEM_SCORES:MEM_SCORES[ah]=score_replicates(source,p)
        v,r,k,n=MEM_SCORES[ah];points.append(v);reps.append(r);cache_keys.append(k)
        if ng is None:ng=n
        assert n==ng
    points=np.asarray(points);reps=np.asarray(reps);rr=[];secondary=[]
    for name,coeff in CONTRASTS.items():
        c=np.asarray(coeff,float);v=c@points;d=np.einsum('m,mbs->bs',c,reps);rr.extend(stat_rows(name,v,d,name=='augmentation_robustness_interaction'))
        if name in SECONDARY_EFFECTS:secondary.append(d)
        if name=='augmentation_robustness_interaction':
            for j,(diagnosis,metric) in enumerate(SCOPES):
                k=f'macro_{metric}' if diagnosis=='macro' else f'{diagnosis}/{metric}';close(v[j],o['augmentation_robustness_interaction'][pert][k],'point interaction reproduced',1e-12)
    diagrows={role:diag(y,p,h) for role,p,h in zip(ROLES,ps,thresholds)}
    # For loss-like calibration quantities, positive improvement = original
    # increase under corruption minus augmented increase under corruption.
    diag_interactions=[]
    for j,d in enumerate([*LABELS,'macro']):
        for metric in ('brier','ece10','f1'):
            oc,ox,ac,ax=[diagrows[r][j][metric] for r in ROLES]
            val=(ox-oc)-(ax-ac) if metric in ('brier','ece10') else (oc-ox)-(ac-ax)
            diag_interactions.append({'diagnosis':d,'metric':metric,'interaction_positive_favors_augmentation':float(val),'original_clean':oc,'original_corrupted':ox,'augmented_clean':ac,'augmented_corrupted':ax})
    # Secondary cross-model analysis only needs the two within-model effects and
    # their four-way interaction. Persist exact replicate arrays, not CI endpoints.
    arr=np.stack(secondary);assert arr.shape==(3,N_BOOTSTRAP,10) and np.isfinite(arr).all();key=fp(primary_ident(t));repref=put(f'contrast_replicates/{key}.npy',npy_bytes(arr))
    return {'rows':rr,'point_metrics':{role:[{'diagnosis':d,'metric':m,'value':float(points[i,j])} for j,(d,m) in enumerate(SCOPES)] for i,role in enumerate(ROLES)},'calibration':diagrows,'calibration_f1_interactions':diag_interactions,'transitions':[{'reference':ROLES[i],'candidate':ROLES[j],'rows':transitions(y,ps[i],ps[j],thresholds[i],thresholds[j])} for i,j in [(0,1),(2,3),(1,3),(0,2)]],'score_cache_keys':cache_keys,'replicate_artifact':repref,'replicate_effect_order':SECONDARY_EFFECTS,'roles':ROLES,'contrasts':CONTRASTS,'n_records':len(y),'n_groups':ng,'precision':t['precision'],'clean_reference_offsets':[{'max_abs':r['clean_reference_probability_max_abs'],'mean_abs':r['clean_reference_probability_mean_abs'],'metrics':r['clean_minus_reference']} for r in o['metrics']],'interpretation':'Same-GPU clean/corrupt within model; augmentation-associated comparison, not randomized training effect. Fixed-checkpoint group-bootstrap uncertainty, fixed perturbation realization per record. F1/calibration descriptive; nominal 95% CI and within-five-perturbation 99% sensitivity for threshold-free interaction.'}

T={(t['group_id'],t['perturbation']):t for t in PLAN['tasks']}

def get_primary(t):
    raw=existing(task_rel(t))
    if raw is None:return None
    obj=json.loads(raw);ident=primary_ident(t);assert obj['fingerprint']==fp(ident) and obj['inputs']==ident and obj['status']=='PASS' and obj['result_sha256']==fp(obj['result']);return obj

def load_reps(result):
    ref=result['replicate_artifact'];assert ref['name'].startswith(PREFIX+'/') and result['replicate_effect_order']==SECONDARY_EFFECTS
    raw=existing(ref['name'].removeprefix(PREFIX+'/'));assert raw is not None and len(raw)==ref['bytes'] and sha(raw)==ref['sha256']
    a=np.load(io.BytesIO(raw),allow_pickle=False);assert a.dtype==np.float64 and a.shape==(3,N_BOOTSTRAP,10) and np.isfinite(a).all();return a

def matched_secondary(pair):
    # Same source, same exact cohort, same ordered group-bootstrap stream.
    # Reference and candidate may use different accepted GPU numerical modes.
    results=[];deps=[]
    for pert in PERT:
        a,b=[get_primary(T[(pair[x],pert)]) for x in ('reference','candidate')]
        if a is None or b is None:continue
        ra,rb=a['result'],b['result'];assert a['inputs']['task']['identity'][2]==b['inputs']['task']['identity'][2]==pair['source'];assert ra['n_groups']==rb['n_groups'] and ra['n_records']==rb['n_records'];assert a['inputs']['method']==b['inputs']['method']==METHOD
        va,vb=load_reps(ra),load_reps(rb)
        deps.append({'perturbation':pert,'reference':a['fingerprint'],'reference_result_sha256':a['result_sha256'],'candidate':b['fingerprint'],'candidate_result_sha256':b['result_sha256']})
        for j,e in enumerate(SECONDARY_EFFECTS):
            def points(r):
                d={(x['diagnosis'],x['metric']):x['delta'] for x in r['rows'] if x['contrast']==e};return np.array([d[s] for s in SCOPES])
            for row in stat_rows('candidate_minus_reference_'+e,points(rb)-points(ra),vb[j]-va[j]):results.append({'perturbation':pert,**row})
    return {'rows':results,'dependencies':deps,'n_perturbations':len(deps),'pair':pair,'interpretation':'Matched descriptive comparison of fixed-checkpoint effects. Different accepted precision modes flagged; no inference over training seeds, source populations or independently drawn perturbations.'}

# Finite scheduler with unique attempt identities and immutable task outputs.
numerical_test();log('CPU C V15 worker started');putj(f'sessions/{SESSION}/environment.json',{'method':METHOD,'plan_sha256':PLAN_SHA,'started_utc':utc(),'cores':CORES,'max_hours':MAX_HOURS})
OUT=[];ROWS=[];DIAG=[];TRANS=[];SECOND=[];SECOND_OUT=[];stopped=False
for i,t in enumerate(PLAN['tasks']):
    ident=primary_ident(t);key=fp(ident);rel=task_rel(t);arch,strategy,source,seed=t['identity'];meta={'group_id':t['group_id'],'perturbation':t['perturbation'],'lead':t['lead'],'architecture':arch,'training_strategy':strategy,'held_out_dataset':source,'seed':seed,'precision':t['precision']}
    try:
        check_time();obj=get_primary(t)
        if obj is not None:
            result=obj['result'];load_reps(result);status='REUSED'
        else:
            log(f'{i+1}/140 START {meta}');result=run_primary(t);obj={'status':'PASS','task_id':'corruption','fingerprint':key,'inputs':ident,'result':result,'result_sha256':fp(result)};putj(rel,obj);status='PASS'
        OUT.append({'fingerprint':key,'status':status,'path':PREFIX+'/'+rel,'sha256':sha(jb(obj)),**meta});ROWS.extend([{**meta,'fingerprint':key,**r} for r in result['rows']]);DIAG.extend([{**meta,**r} for r in result['calibration_f1_interactions']]);TRANS.extend([{**meta,'reference':r['reference'],'candidate':r['candidate'],**x} for r in result['transitions'] for x in r['rows']]);log(f'{i+1}/140 {status} | {dict(Counter(x["status"] for x in OUT))}')
    except DeadlineStop as ex:
        OUT.append({'fingerprint':key,'status':'DEFERRED','reason':str(ex),**meta});stopped=True;break
    except Exception as ex:
        ref=putj(f'attempts/{SESSION}/corruption/{key}_{uuid.uuid4().hex[:8]}.json',{'status':'FAIL','fingerprint':key,'inputs':ident,'error':repr(ex),'traceback':traceback.format_exc(),'utc':utc()});OUT.append({'fingerprint':key,'status':'FAIL','attempt':ref,**meta});log(f'{i+1}/140 FAIL {ex!r}')
# Lower-priority matched comparisons; only completed primary artifacts are used.
if not stopped:
    for i,pair in enumerate(PLAN['secondary_pairs']):
        try:
            check_time();deps=[]
            for pert in PERT:
                a,b=[get_primary(T[(pair[x],pert)]) for x in ('reference','candidate')]
                if a is not None and b is not None:deps.append([pert,a['result_sha256'],b['result_sha256']])
            if len(deps)!=len(PERT):SECOND_OUT.append({'pair':pair,'status':'BLOCKED_INCOMPLETE_PRIMARY','available_perturbations':len(deps)});continue
            ident={'pair':pair,'dependencies':deps,'method':METHOD};key=fp(ident);rel=f'items/matched_{pair["kind"]}/{key}.json';old=existing(rel)
            if old is not None:
                obj=json.loads(old);assert obj['inputs']==ident and obj['fingerprint']==key and obj['status']=='PASS' and obj['result_sha256']==fp(obj['result']);status='REUSED'
            else:
                result=matched_secondary(pair);assert result['n_perturbations']==5;obj={'status':'PASS','task_id':'matched_'+pair['kind'],'fingerprint':key,'inputs':ident,'result':result,'result_sha256':fp(result)};putj(rel,obj);status='PASS'
            SECOND_OUT.append({'status':status,'pair':pair,'fingerprint':key,'path':PREFIX+'/'+rel,'sha256':sha(jb(obj))});SECOND.extend([{**pair,**r} for r in obj['result']['rows']]);log(f'Secondary {i+1}/{len(PLAN["secondary_pairs"])} {status}: {pair["kind"]}')
        except DeadlineStop:break
        except Exception as ex:
            ref=putj(f'attempts/{SESSION}/secondary/{uuid.uuid4().hex}.json',{'status':'FAIL','pair':pair,'error':repr(ex),'traceback':traceback.format_exc(),'utc':utc()});SECOND_OUT.append({'status':'FAIL','pair':pair,'attempt':ref});log(f'Secondary FAIL {ex!r}')
# Synthesis: point estimates and nominal intervals, grouped without treating
# model/perturbation comparisons as independent experiments.
summary_refs=[]
def csvout(name,frame):summary_refs.append(put(f'sessions/{SESSION}/{name}.csv',frame.to_csv(index=False).encode()))
if ROWS:
    df=pd.DataFrame(ROWS);csvout('contrast_rows',df);inter=df[df.contrast=='augmentation_robustness_interaction'].copy();inter['positive']=inter.delta>0;inter['ci_positive']=inter.ci_low>0;inter['ci_negative']=inter.ci_high<0;inter['ci99_positive']=inter.ci99_low>0;inter['ci99_negative']=inter.ci99_high<0
    for name,cols in [('interaction_overall',['diagnosis','metric']),('interaction_by_perturbation',['lead','perturbation','diagnosis','metric']),('interaction_by_architecture',['architecture','training_strategy','lead','perturbation','diagnosis','metric']),('interaction_by_source',['held_out_dataset','lead','perturbation','diagnosis','metric'])]:
        s=inter.groupby(cols).agg(n=('delta','size'),mean=('delta','mean'),median=('delta','median'),min=('delta','min'),max=('delta','max'),positive=('positive','sum'),ci_positive=('ci_positive','sum'),ci_negative=('ci_negative','sum'),ci99_positive=('ci99_positive','sum'),ci99_negative=('ci99_negative','sum')).reset_index();csvout(name,s)
    cols=['lead','perturbation','diagnosis','metric'];s=inter.groupby(cols+['held_out_dataset']).delta.mean().reset_index().groupby(cols).agg(equal_observed_source_mean=('delta','mean'),n_sources=('held_out_dataset','nunique')).reset_index();csvout('equal_source_descriptive',s)
    csvout('calibration_f1_interactions',pd.DataFrame(DIAG));csvout('prediction_transitions',pd.DataFrame(TRANS))
if SECOND:csvout('matched_secondary_contrasts',pd.DataFrame(SECOND))
counts=dict(Counter(x['status'] for x in OUT));scounts=dict(Counter(x['status'] for x in SECOND_OUT));complete_groups=sum(all(any(x['group_id']==g['group_id'] and x['perturbation']==p and x['status'] in ('PASS','REUSED') for x in OUT) for p in PERT) for g in PLAN['groups'])
handoff={'session':SESSION,'finished_utc':utc(),'method':METHOD,'plan_sha256':PLAN_SHA,'planned_primary_groups':28,'complete_primary_groups':complete_groups,'planned_primary_tasks':140,'unvisited_primary_tasks':140-len(OUT),'primary_outcomes':counts,'planned_secondary_groups':len(PLAN['secondary_pairs']),'secondary_outcomes':scounts,'unvisited_secondary_groups':len(PLAN['secondary_pairs'])-len(SECOND_OUT),'items':OUT,'secondary_items':SECOND_OUT,'summary_artifacts':summary_refs,'limitations':['Two ambiguous Chapman augmented CNN identities excluded; no checkpoint chosen by held-out metrics.','Fresh GPU clean reference used for primary corruption comparisons; saved clean reference only for numerical audit.','Saved per-lead validation cutoffs unchanged under corruption. No test threshold fitting.','Fixed mild perturbation realization per record; intervals exclude perturbation realization variance, training variance and hospital-level uncertainty.','Within-family 99% sensitivity addresses five perturbations per model pair/lead/diagnosis/metric only; not global multiplicity adjustment.','Augmentation-associated differences include possible training implementation/worker confounds. No retraining, inference or raw waveform download.']}
h=putj(f'sessions/{SESSION}/FINAL_HANDOFF.json',handoff);log(f'CPU C V15 FINISHED {counts}; complete groups={complete_groups}/28; secondary={scounts}; unvisited={handoff["unvisited_primary_tasks"]}');print('gs://'+BUCKET+'/'+h['name']);print('SHA256',h['sha256']);print('No idle polling. No prior GCS artifacts modified.')
