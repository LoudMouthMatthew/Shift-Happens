CODE_SHA = 'e94185b7457f1d03ea07b977bf5c24bcb07778ccf022ee514ad2fe2c6dd10531'
# CPU B V15 — finite RQ2 development-only source probes and representation analysis.
# Run after Cell 1. No raw ECG, GPU, backbone training, or held-out inference.
import itertools
from sklearn.decomposition import PCA
from src.evaluation.bootstrap import resample_units, draw_indices
assert len(PLAN['conditions']) == 56
# Keep BLAS bounded on standard CPU runtimes, without oversubscribing downloads.
threadpool_limits(limits=min(4,CORES))
METHOD={'version':'rq2_v15_20261125_v1','plan_sha256':PLAN_SHA,'worker_code_sha256':CODE_SHA,**ENV,'probe_seed':42,'bootstrap_seed':2026,'n_bootstrap':2000,'protocol':'canonical development train to validation; no held-out embeddings; fixed linear probes'}
CACHE=ROOT/'validation_cache';CACHE.mkdir(exist_ok=True)
LEDGER={}; RESULTS={}; CONTROLS={}; GROUPS={}

def existing(rel):
    name=PREFIX+'/'+rel; b=bucket.get_blob(name)
    if b is None:return None
    raw=bucket.blob(name,generation=int(b.generation)).download_as_bytes(if_generation_match=int(b.generation),raw_download=True,checksum='auto',timeout=90)
    c=google_crc32c.Checksum();c.update(raw)
    assert len(raw)==int(b.size) and base64.b64encode(c.digest()).decode()==b.crc32c,name
    return raw

def put(rel,obj):
    raw=jb(obj);name=PREFIX+'/'+rel;b=bucket.blob(name)
    try:b.upload_from_string(raw,content_type='application/json',if_generation_match=0,checksum='auto',timeout=90)
    except PreconditionFailed:
        assert existing(rel)==raw,'Immutable conflict: '+name
    assert existing(rel)==raw,name
    return {'name':name,'sha256':sha(raw),'bytes':len(raw)}

def task(family,inputs,func):
    spec={'method':METHOD,'family':family,'inputs':inputs};key=fp(spec);rel=f'items/{family}/{key}.json'
    try:
        check_time();old=existing(rel)
        if old is not None:
            record=json.loads(old);assert record['status']=='PASS' and record['spec']==spec and record['result_sha256']==fp(record['result']);status='REUSED'
        else:
            result=func();record={'status':'PASS','task':family,'key':key,'spec':spec,'result':result,'result_sha256':fp(result),'completed_utc':utc()};put(rel,record);status='PASS'
        LEDGER[key]={'family':family,'status':status,'path':PREFIX+'/'+rel,'inputs':inputs};log(f'{status} {family} | {str(inputs)[:220]}');return record['result']
    except DeadlineStop:raise
    except Exception as e:
        LEDGER[key]={'family':family,'status':'FAIL','inputs':inputs,'error':repr(e)}
        put(f'attempts/{SESSION}/{family}/{key}_{uuid.uuid4().hex}.json',{'status':'FAIL','spec':spec,'key':key,'error':repr(e),'traceback':traceback.format_exc(),'utc':utc()});log(f'FAIL {family}: {e}');return None

def rows(source,split,sorted_keys=False):
    assert split in ('train','val');r=ROT[source][ROT[source].split==split]
    if sorted_keys:r=r.sort_values('record_key',kind='stable')
    return r.reset_index(drop=True)

@lru_cache(maxsize=4)
def classes_for(source):return _validate_rotation(ROT[source],source)[1]
def labels_for(r,classes):return np.asarray([classes.index(s) for s in r.dataset],dtype=np.int64)
def patterns(r):return r[LABELS].to_numpy(dtype=np.int64) @ (2**np.arange(4))
def scores(y,p,classes):
    p=np.asarray(p,dtype=int);assert p.shape==y.shape and np.isin(p,np.arange(3)).all()
    cm=confusion_matrix(y,p,labels=np.arange(3));assert (cm.sum(1)>0).all()
    recall=cm.diagonal()/cm.sum(1)
    return {'balanced_accuracy':float(recall.mean()),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=np.arange(3),average='macro',zero_division=0)),'confusion_matrix':cm.tolist(),'per_source_recall':dict(zip(classes,map(float,recall)))}

def fit_linear(a,b,y,z,classes):
    check_time();assert np.isfinite(a).all() and np.isfinite(b).all()
    scaler=StandardScaler();a=scaler.fit_transform(a);b=scaler.transform(b)
    model=LogisticRegression(**PARAMETERS,random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning);model.fit(a,y)
    p=model.predict(b);pr=model.predict_proba(b);assert np.isfinite(pr).all() and np.allclose(pr.sum(1),1)
    return scores(z,p,classes),p,{'iterations':model.n_iter_.tolist(),'coef':model.coef_.tolist(),'intercept':model.intercept_.tolist(),'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist()}

def group_ci(r,y,predictions,contrasts):
    # Same PCG64 cluster draws as the frozen bootstrap. Resample source-specific
    # denominators too: BA is mean recall, not overall accuracy.
    order,starts,sizes=resample_units(r.record_key.to_numpy(str),r.group_id.to_numpy(str));rng=np.random.Generator(np.random.PCG64(2026))
    counts=np.zeros((len(sizes),3),dtype=np.int32);good=np.zeros((len(sizes),len(predictions),3),dtype=np.int32)
    unit=np.empty(len(r),dtype=int);unit[order]=np.repeat(np.arange(len(sizes)),sizes)
    np.add.at(counts,(unit,y),1)
    for j,p in enumerate(predictions):np.add.at(good[:,j,:],(unit,y),(np.asarray(p)==y).astype(np.int32))
    vals=np.empty((2000,len(predictions)));valid=np.ones(2000,dtype=bool)
    for b in range(2000):
        if b%250==0:check_time()
        draw=rng.integers(0,len(sizes),size=len(sizes));w=np.bincount(draw,minlength=len(sizes));den=w@counts
        if (den==0).any():valid[b]=False;vals[b]=np.nan;continue
        vals[b]=(np.einsum('g,gkc->kc',w,good,optimize=False)/den).mean(1)
    assert valid.all(),'Undefined source recall in bootstrap replicate'
    point=np.asarray([np.mean([np.mean(np.asarray(p)[y==j]==j) for j in range(3)]) for p in predictions]);out={}
    for name,coef in contrasts.items():
        c=np.asarray(coef,float);dist=vals@c;lo,hi=np.quantile(dist,[.025,.975]);out[name]={'point':float(point@c),'ci_low':float(lo),'ci_high':float(hi),'se':float(dist.std(ddof=1)),'n_valid':int(valid.sum())}
    return {'n_groups':len(sizes),'intervals':out,'interpretation':'Fixed-backbone, fixed-fitted-probe development validation sampling uncertainty only; not adjusted for multiplicity.'}

def get_control(source):
    if source in CONTROLS:return CONTROLS[source]
    classes=classes_for(source);tr=rows(source,'train',True);va=rows(source,'val',True);y=labels_for(tr,classes);z=labels_for(va,classes)
    def compute():
        m,p,fit=fit_linear(tr[LABELS].to_numpy(float),va[LABELS].to_numpy(float),y,z,classes)
        return {'classes':classes,'metrics':m,'predicted':p.tolist(),'fit':fit,'val_keys_sha256':fp(va.record_key.tolist()),'chance_balanced_accuracy':1/3,'bootstrap':group_ci(va,z,[p],{'label_only':[1]})}
    result=task('diagnosis_only_control',{'source':source,'manifest_sha256':MH[source]},compute)
    if result is not None:CONTROLS[source]=result
    return result

def checked_group(i):
    if i in GROUPS:return GROUPS[i]
    g=PLAN['groups'][i];d=get_json(g['record']);r=d['result'];gpu=g['backend']=='GPU_V8'
    expected_hash=fp(r) if gpu else sha(json.dumps(r,sort_keys=True,indent=2,allow_nan=False).encode())
    assert d['status']=='PASS' and d['result_sha256']==expected_hash
    for j,cid in enumerate(g['ids']):
        c=PLAN['conditions'][cid];meta=c['meta'];path=c['path'];run=PLAN['runs'][path];ev=get_json(run['evaluation']);cfg=get_json(run['config']);e=ev['experiment']
        assert [e['architecture'],e['training_strategy'],e['held_out_dataset'],int(e['seed'])]==c['identity'] and not e['smoke']
        assert e['checkpoint_sha256']==meta['checkpoint_sha256'] and e['config_sha256']==meta['config_sha256']==run['config']['sha256']
        assert sha(meta['config_text'].encode())==meta['config_sha256'] and json.loads(meta['config_text'])==cfg
        assert meta['manifest_sha256']==ev['manifest_sha256']==MH[c['identity'][2]] and meta['label_map_sha256']==ev['label_map_sha256']==LH
        assert meta['source_commit']==COMMIT and meta['representation']=='pooled_pre_dropout_v1' and meta['lead_count']==c['lead']
        assert meta['lead_names']==(['I','II'] if c['lead']==2 else ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6'])
        assert bool(cfg.get('augmentation'))==(c['condition']=='augmented')
        if gpu:
            assert r['outputs']['bundle_metadata'][j]==meta and r['spec']['runs'][j]['path']==path and r['spec']['runs'][j]['checkpoint_sha256']==meta['checkpoint_sha256'] and r['spec']['runs'][j]['config_sha256']==meta['config_sha256'] and r['spec']['runs'][j]['evaluation_sha256']==run['evaluation']['sha256']
        else:assert r['report']['provenance']==meta and d['inputs']['run']['directory']==path
    GROUPS[i]=d;return d

def decode_cpu(a,n,width,expected_keys):
    keys=[k for k in a.files if a[k].ndim==1 and a[k].shape==(n,) and a[k].dtype.kind in 'US' and np.array_equal(a[k].astype(str),expected_keys)]
    vals=[k for k in a.files if a[k].shape==(n,width) and a[k].dtype.kind=='f']
    assert len(keys)==1 and len(vals)==1,f'CPU B NPZ schema ambiguous: {a.files}, keys={keys}, values={vals}'
    return a[vals[0]]

def reconstruct(i,split):
    g=PLAN['groups'][i];d=checked_group(i);r=d['result'];gpu=g['backend']=='GPU_V8';cs=[PLAN['conditions'][k] for k in g['ids']];source=cs[0]['identity'][2];rr=rows(source,split);keys=rr.record_key.to_numpy(str);mref=g['manifests'][split];m=get_json(mref)
    assert m['n_records']==len(rr) and m['chunks']
    if gpu:
        a=r['outputs']['manifests'][split];assert all(a[k]==mref[k] for k in ('name','generation','bytes','sha256'))
        assert m['spec']==r['spec'] and m['job']==r['job']==fp(r['spec']) and m['split']==split and m['record_keys_sha256']==fp(keys.tolist())
        assert m['fields']=={f'm{j}_clean':[len(rr),c['meta']['feature_dim']] for j,c in enumerate(cs)}
    else:
        inp=m['inputs'];c=cs[0];assert m['job']==r['embedding_jobs'][split] and inp['split']==split and inp['condition']==c['lead'] and inp['representation'] is True and inp['perturbation'] is None
        assert inp['run']==d['inputs']['run'] and inp['protocol_sha256']==d['inputs']['protocol_sha256'];assert m['shape']==[len(rr),c['meta']['feature_dim']]
    pos=0
    for ch in m['chunks']:
        assert ch['start']==pos and pos<ch['stop']<=len(rr) and ch['job']==m['job'];pos=ch['stop']
        if gpu:assert ch['split']==split
        else:assert ch['inputs']==m['inputs'] and ch['sha256']==ch['artifact']['sha256']
    assert pos==len(rr)
    def chunk(ch):
        start,stop=ch['start'],ch['stop'];n=stop-start;expected=keys[start:stop];raw=read_ref(ch['artifact'])
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:
            if gpu:
                assert set(a.files)=={'keys','metadata',*[f'm{j}_clean' for j in range(len(cs))]} and np.array_equal(a['keys'],expected)
                assert json.loads(str(a['metadata'].item()))=={'job':m['job'],'split':split,'start':start,'stop':stop}
                vals=[a[f'm{j}_clean'] for j in range(len(cs))]
            else:vals=[decode_cpu(a,n,cs[0]['meta']['feature_dim'],expected)]
            for v,c in zip(vals,cs):assert v.shape==(n,c['meta']['feature_dim']) and v.dtype.kind=='f' and np.isfinite(v).all()
            return vals
    with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as pool:parts=list(pool.map(chunk,m['chunks']))
    return {cid:np.concatenate([p[j] for p in parts]) for j,cid in enumerate(g['ids'])}

def centered(a,b,pt,pv):
    # Means estimated on train only; diagnosis pattern is used for diagnostic
    # conditioning, not a deployable feature or a proof of source invariance.
    a=a.astype(np.float64,copy=True);b=b.astype(np.float64,copy=True);overall=a.mean(0);unknown=0
    for k in np.union1d(pt,pv):
        t=pt==k;v=pv==k;mu=a[t].mean(0) if t.any() else overall
        if not t.any():unknown+=int(v.sum())
        a[t]-=mu;b[v]-=mu
    return a,b,unknown

def geometry(a,b,y,z,classes):
    # Fit PCA on development train only. Raw covariance spectrum; validation
    # projections do not influence the learned axes.
    check_time();pca=PCA(svd_solver='covariance_eigh');pca.fit(a);s=pca.explained_variance_;assert np.isfinite(s).all() and s.sum()>0
    q=s/s.sum();nz=q[q>0];proj=pca.transform(b);means={c:proj[z==j,:2].mean(0).tolist() for j,c in enumerate(classes)}
    return {'effective_rank':float(np.exp(-np.sum(nz*np.log(nz)))),'participation_ratio':float(1/(q@q)),'explained_variance_ratio':q.tolist(),'components_for_90pct':int(np.searchsorted(np.cumsum(q),.9)+1),'val_projected_variance_first2':proj[:,:2].var(0,ddof=1).tolist(),'val_source_centroids_first2':means,'feature_dim':a.shape[1]}

def store_val(cid,b):
    # Local cache only; source data remain immutable in GCS. Re-read on fresh runtime.
    path=CACHE/(fp(cid)+'.npy');tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.save(f,b,allow_pickle=False)
    tmp.replace(path);return path

def probe(cid,a,b):
    c=PLAN['conditions'][cid];source=c['identity'][2];meta=c['meta'];classes=classes_for(source);tr=rows(source,'train');va=rows(source,'val');trs=rows(source,'train',True);vas=rows(source,'val',True)
    control=get_control(source);assert control is not None and control['classes']==classes and control['val_keys_sha256']==fp(vas.record_key.tolist())
    tb=EmbeddingBundle(a,tuple(tr.record_key),dict(meta,split='train'));vb=EmbeddingBundle(b,tuple(va.record_key),dict(meta,split='val'))
    check_time();primary=fit_source_probe(tb,vb,ROT[source],seed=42);assert list(primary.record_keys)==vas.record_key.tolist() and primary.report['source_classes']==classes
    ti=np.argsort(tr.record_key.to_numpy(str),kind='stable');vi=np.argsort(va.record_key.to_numpy(str),kind='stable');a=a[ti];b=b[vi];y=labels_for(trs,classes);z=labels_for(vas,classes);assert np.array_equal(z,primary.y_true)
    verified=scores(z,primary.y_pred,classes);assert verified['confusion_matrix']==primary.report['metrics']['confusion_matrix']
    for metric in ('balanced_accuracy','accuracy','macro_f1'):assert np.isclose(verified[metric],primary.report['metrics'][metric],rtol=0,atol=1e-12)
    dy=trs[LABELS].to_numpy(float);dz=vas[LABELS].to_numpy(float)
    combined,p_comb,fit_comb=fit_linear(np.column_stack([a,dy]),np.column_stack([b,dz]),y,z,classes)
    ac,bc,unknown=centered(a,b,patterns(trs),patterns(vas));center,p_center,fit_center=fit_linear(ac,bc,y,z,classes);del ac,bc
    p0=np.asarray(control['predicted']);p1=primary.y_pred
    boot=group_ci(vas,z,[p0,p1,p_comb,p_center],{'label_only':[1,0,0,0],'neural_only':[0,1,0,0],'neural_plus_diagnoses':[0,0,1,0],'pattern_centered':[0,0,0,1],'neural_minus_label_only':[-1,1,0,0],'combined_minus_label_only':[-1,0,1,0],'centered_minus_neural':[0,-1,0,1]})
    base=get_json(PLAN['baselines'][f'{source}:{c["lead"]}'])['result'];assert base['holdout']==source and base['lead']==c['lead'] and set(base['classes'])==set(classes) and base['n_train']==len(y) and base['n_val']==len(z)
    prior=None
    if c['backend']=='CPU_B_V14':
        old=checked_group(c['group'])['result']['report'];prior={'old_balanced_accuracy':old['metrics']['balanced_accuracy'],'new_balanced_accuracy':primary.report['metrics']['balanced_accuracy'],'delta':primary.report['metrics']['balanced_accuracy']-old['metrics']['balanced_accuracy'],'exact_confusion_match':old['metrics']['confusion_matrix']==primary.report['metrics']['confusion_matrix']}
    store_val(cid,b)
    return {'id':cid,'condition':c['condition'],'identity':c['identity'],'lead':c['lead'],'backend':c['backend'],'metadata':meta,'primary_report':primary.report,'label_only':control['metrics'],'combined':combined,'centered':center,'combined_fit':fit_comb,'centered_fit':fit_center,'unseen_diagnosis_pattern_val_records':unknown,'bootstrap':boot,'predicted':{'neural':p1.tolist(),'combined':p_comb.tolist(),'centered':p_center.tolist()},'val_keys_sha256':fp(vas.record_key.tolist()),'val_embedding_sha256':sha(np.ascontiguousarray(b).tobytes()),'val_embedding_dtype':str(b.dtype),'geometry':geometry(a,b,y,z,classes),'engineered_baselines':{k:base[k]['balanced_accuracy'] for k in ['features_only','features_plus_diagnoses','diagnosis_pattern_centered_features']},'prior_cpu_b_reproduction':prior,'interpretation':'Source identifiability, not memorization or causality. Diagnosis conditioning is descriptive. Development validation was used for backbone selection.'}

def val_for(cid):
    r=RESULTS[cid];c=PLAN['conditions'][cid];path=CACHE/(fp(cid)+'.npy')
    def verify(b):
        assert str(b.dtype)==r['val_embedding_dtype'] and sha(np.ascontiguousarray(b).tobytes())==r['val_embedding_sha256'];return b
    if path.exists():
        try:return verify(np.load(path,allow_pickle=False))
        except (AssertionError,ValueError,OSError):path.unlink()
    arrays=reconstruct(c['group'],'val');source=c['identity'][2];order=np.argsort(rows(source,'val').record_key.to_numpy(str),kind='stable')
    for k,b in arrays.items():
        if k in RESULTS:store_val(k,b[order])
    return verify(np.load(path,allow_pickle=False))

def cka(a,b):
    a=a.astype(float)-a.mean(0,dtype=float);b=b.astype(float)-b.mean(0,dtype=float);cross=np.linalg.norm(a.T@b,'fro')**2;den=np.linalg.norm(a.T@a,'fro')*np.linalg.norm(b.T@b,'fro');assert den>0
    v=float(cross/den);assert -1e-12<=v<=1+1e-12;return min(1,max(0,v))

def pair_kind(a,b):
    ia,ib=a['identity'],b['identity'];same_arch=ia[0]==ib[0];same_strategy=ia[1]==ib[1];same_source=ia[2:]==ib[2:];same_lead=a['lead']==b['lead'];same_cond=a['condition']==b['condition']
    if not same_source:return None
    if same_arch and not same_strategy and same_lead and same_cond:return 'strategy' if ia[1]=='standard' else None
    if same_arch and same_strategy and not same_lead and same_cond:return 'lead' if a['lead']==12 else None
    if same_arch and same_strategy and same_lead and not same_cond:return 'augmentation' if a['condition']=='original' else None
    if not same_arch and same_strategy and same_lead and same_cond:return 'architecture' if ia[0]=='rescnn' else None
    return None

def pair(a,b,kind):
    ra,rb=RESULTS[a],RESULTS[b];ca,cb=PLAN['conditions'][a],PLAN['conditions'][b];source=ca['identity'][2];rr=rows(source,'val',True);classes=classes_for(source);y=labels_for(rr,classes);assert ra['val_keys_sha256']==rb['val_keys_sha256']==fp(rr.record_key.tolist())
    pred=[np.asarray(r['predicted'][mode]) for mode in ('neural','combined','centered') for r in (ra,rb)];contrasts={mode+'_candidate_minus_reference':[(-1 if j==2*i else 1 if j==2*i+1 else 0) for j in range(6)] for i,mode in enumerate(('neural','combined','centered'))}
    boot=group_ci(rr,y,pred,contrasts);check_time();similarity=cka(val_for(a),val_for(b))
    return {'kind':kind,'reference':a,'candidate':b,'same_extraction_backend':ca['backend']==cb['backend'],'bootstrap':boot,'linear_cka_validation':similarity,'interpretation':'Descriptive paired fixed-probe comparison; cross-backend contrasts flagged; augmentation contrasts are not fully controlled causal estimates.'}

# Acceptance checks before any research computation or writes.
rng=np.random.default_rng(42);a=rng.normal(size=(12,4));q,_=np.linalg.qr(rng.normal(size=(4,4)));assert abs(cka(a,a@q)-1)<1e-12
pt=np.array([0,0,1]);pv=np.array([0,2]);a0=np.array([[1.,2.],[3.,4.],[8.,10.]]);b0=np.array([[5.,6.],[1.,2.]]);ac,bc,n=centered(a0,b0,pt,pv);assert np.allclose(ac[:2].mean(0),0) and np.allclose(bc[0],[3,3]) and n==1
# CPU B keyed-array acceptance with synthetic fixture.
fixture=io.BytesIO();np.savez(fixture,keys=np.array(['d/a','d/b']),emb=np.ones((2,3)));fixture.seek(0)
with np.load(fixture,allow_pickle=False) as a:assert decode_cpu(a,2,3,np.array(['d/a','d/b'])).shape==(2,3)
# Small group bootstrap fixture with each source represented in every group.
rr=pd.DataFrame({'record_key':[f'd/{j}' for j in range(12)],'group_id':np.repeat(['g1','g2','g3','g4'],3)});yy=np.tile(np.arange(3),4);assert group_ci(rr,yy,[yy,yy],{'delta':[-1,1]})['intervals']['delta']['ci_low']==0
log('RQ2 acceptance tests PASS')

# Primary work first. Completed condition results are individually reusable.
error=None;pair_results=[];planned_pairs=[]
for a,b in itertools.permutations(sorted(PLAN['conditions']),2):
    k=pair_kind(PLAN['conditions'][a],PLAN['conditions'][b]);
    if k:planned_pairs.append((a,b,k))
try:
    for source in sorted(ROT):get_control(source)
    order=sorted(range(len(PLAN['groups'])),key=lambda i:(PLAN['conditions'][PLAN['groups'][i]['ids'][0]]['condition']!='original',PLAN['conditions'][PLAN['groups'][i]['ids'][0]]['lead']!=2,i))
    for i in order:
        check_time();g=PLAN['groups'][i];arrays={}
        for cid in g['ids']:
            c=PLAN['conditions'][cid];inp={'id':cid,'task_record':g['record'],'manifests':g['manifests'],'engineered_baseline':PLAN['baselines'][f'{c["identity"][2]}:{c["lead"]}']}
            def compute(cid=cid):
                if not arrays:
                    arrays['train']=reconstruct(i,'train');arrays['val']=reconstruct(i,'val')
                return probe(cid,arrays['train'][cid],arrays['val'][cid])
            result=task('source_probe_condition',inp,compute)
            if result is not None:RESULTS[cid]=result
        del arrays
        log(f'Primary conditions committed/reused: {len(RESULTS)}/56')
    # Secondary paired analyses after all available primary probes.
    for a,b,k in sorted(planned_pairs,key=lambda x:({'strategy':0,'lead':1,'augmentation':2,'architecture':3}[x[2]],x[0],x[1])):
        check_time()
        if a not in RESULTS or b not in RESULTS:continue
        inp={'reference':a,'candidate':b,'kind':k,'reference_result_sha256':fp(RESULTS[a]),'candidate_result_sha256':fp(RESULTS[b])}
        p=task('matched_representation_comparison',inp,lambda a=a,b=b,k=k:pair(a,b,k))
        if p is not None:pair_results.append(p)
except DeadlineStop as e:log(str(e));error=str(e)
except Exception as e:error=repr(e);log(f'Worker-level error: {e}');traceback.print_exc()
finally:
    # Keep all per-condition evidence and report exact missing coverage.
    summary_rows=[]
    for cid,r in sorted(RESULTS.items()):
        summary_rows.append({'id':cid,'identity':r['identity'],'condition':r['condition'],'lead':r['lead'],'backend':r['backend'],'neural_balanced_accuracy':r['primary_report']['metrics']['balanced_accuracy'],'label_only_balanced_accuracy':r['label_only']['balanced_accuracy'],'combined_balanced_accuracy':r['combined']['balanced_accuracy'],'centered_balanced_accuracy':r['centered']['balanced_accuracy'],'engineered_baselines':r['engineered_baselines'],'effective_rank':r['geometry']['effective_rank'],'bootstrap':r['bootstrap'],'prior_cpu_b_reproduction':r['prior_cpu_b_reproduction']})
    summary={'session':SESSION,'method':METHOD,'finished_utc':utc(),'elapsed_hours':(time.monotonic()-START)/3600,'outcomes':dict(Counter(v['status'] for v in LEDGER.values())),'primary_conditions_completed':len(RESULTS),'primary_conditions_planned':56,'missing_conditions':sorted(set(PLAN['conditions'])-set(RESULTS)),'controls_completed':len(CONTROLS),'matched_comparisons_completed':len(pair_results),'matched_comparisons_planned':len(planned_pairs),'comparison_counts':dict(Counter(x['kind'] for x in pair_results)),'missing_pairs':[list(x) for x in planned_pairs if x not in {(r['reference'],r['candidate'],r['kind']) for r in pair_results}],'summary_rows':summary_rows,'matched_comparisons':pair_results,'task_ledger':LEDGER,'worker_error':error,'limitations':['No held-out source embeddings used.','Backbone trained on development train, selected on development validation.','Source identifiability is not proof of memorization or causal dataset dependence.','Pattern centering is descriptive and does not establish conditional independence.','Intervals quantify validation-sample uncertainty for fixed trained backbone and fitted probe only; no training-seed uncertainty or multiplicity adjustment.','Mixed extraction backend pairs are flagged.','Missing original CNN 12-lead conditions and ambiguous Chapman augmentation aliases are not imputed.','No model training, waveform inference, raw ECG download or prior artifact writes.']}
    handoff=put(f'sessions/{SESSION}/FINAL_HANDOFF.json',summary);log(f'CPU B V15 FINISHED {summary["outcomes"]}');print('Primary conditions:',len(RESULTS),'/56 | matched comparisons:',len(pair_results),'/',len(planned_pairs));print('gs://'+BUCKET+'/'+handoff['name']);print('SHA256',handoff['sha256'])
